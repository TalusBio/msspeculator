use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::panic::resume_unwind;
use std::path::Path;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use msspeculator_core::peptide::{
    IsotopeLabels, ModSpec, ModSpecError, Peptide, PeptideError, Site,
};
use msspeculator_core::proforma::{
    parse_library_rule, LibraryRule, ModificationRule, ModificationTarget, ProformaError,
};
use msspeculator_core::{
    predict_precursors, Artifact, Precursor, PredictError, Prediction, PreparedContext,
};

use crate::decoy::{reorder_peptide, DecoyOrders};
use crate::diann::DiannSink;
use crate::error::{LibraryError, StreamError, WriteError};
use crate::mzspeclib::{check_representable, MzSpecLibSink};
use crate::peptide_library::{run_list, List};
use crate::progress::{Phase, Reporter};
use crate::proteome::{Digest, FastaError, ProteinGroup, Proteins};
use crate::provenance::{resolve_provenance, write_sidecar, LibraryProvenance, Output};
use crate::request::{
    Decoys, Digestion, LibraryRequest, Modifications, PrecursorRules, PredictionSettings, Source,
};

const CCS_IM_COEF: f64 = 1059.62245;
const IM_GAS_MASS: f64 = 28.0;
const INFERENCE_BATCH_SIZE: usize = 64;

/// Bounds that are not a range of m/z.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
pub enum MzRangeError {
    #[error("precursor m/z range minimum must be finite and positive, got {value}")]
    Minimum { value: f64 },
    #[error("precursor m/z range maximum must be finite and positive, got {value}")]
    Maximum { value: f64 },
    #[error("precursor m/z range is reversed: {min}..={max}")]
    Reversed { min: f64, max: f64 },
}

/// Which precursors a library keeps: those whose monoisotopic m/z lies in `mz_min..=mz_max`.
///
/// Fields are private and checked once, in the constructor, so a range that exists is a range
/// that makes sense: [`LibraryRequest::validate`] has nothing left to refuse about it.
///
/// ```
/// use msspeculator_inference::library::PrecursorMzRange;
///
/// let range = PrecursorMzRange::new(400.0, 1000.0).unwrap();
/// assert!(range.contains(400.0));
/// assert!(range.contains(1000.0));
/// assert!(!range.contains(399.9));
/// assert!(PrecursorMzRange::new(1000.0, 400.0).is_err());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct PrecursorMzRange {
    mz_min: f64,
    mz_max: f64,
}

impl PrecursorMzRange {
    /// # Errors
    ///
    /// When either bound is non-finite or not positive, or `mz_max < mz_min`.
    pub fn new(mz_min: f64, mz_max: f64) -> Result<Self, MzRangeError> {
        if !mz_min.is_finite() || mz_min <= 0.0 {
            return Err(MzRangeError::Minimum { value: mz_min });
        }
        if !mz_max.is_finite() || mz_max <= 0.0 {
            return Err(MzRangeError::Maximum { value: mz_max });
        }
        if mz_max < mz_min {
            return Err(MzRangeError::Reversed {
                min: mz_min,
                max: mz_max,
            });
        }
        Ok(Self { mz_min, mz_max })
    }

    /// Whether a precursor with monoisotopic m/z `precursor_mz` is kept. Both ends inclusive.
    pub fn contains(&self, precursor_mz: f64) -> bool {
        self.mz_min <= precursor_mz && precursor_mz <= self.mz_max
    }

    pub fn mz_min(&self) -> f64 {
        self.mz_min
    }

    pub fn mz_max(&self) -> f64 {
        self.mz_max
    }
}

/// Where [`write_library`] puts a library. The path picks the format and the compression.
pub struct LibraryFile<'a> {
    pub out: &'a Path,
    /// Where to write the resolved-configuration sidecar, or `None` to skip it.
    pub config_out: Option<&'a Path>,
    /// Called once with the provenance about to be written, after everything that can fail on
    /// the way in has run and before `out` is created or truncated.
    ///
    /// The hook a caller needs to say anything about the file it is replacing, and the only point
    /// where both halves of that sentence are in hand: the settings are resolved and the old file
    /// is still there. Deliberately not a check of its own, so this module stays ignorant of what
    /// a caller wants to compare; [`check_against`](crate::check_against) is what the
    /// command-line interface passes these settings to.
    pub before_writing: Option<&'a dyn Fn(&LibraryProvenance)>,
}

/// An activation function the model code does not have.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("unsupported activation {name:?}; expected gelu, gelu_tanh, relu, or leaky_relu")]
pub struct UnsupportedActivation {
    pub name: String,
}

/// Apply a runtime activation override used for controlled inference benchmarks.
/// The artifact remains unchanged on disk; only this loaded instance is modified.
pub fn apply_activation_override(
    artifact: &mut Artifact,
    activation: Option<&str>,
) -> Result<(), UnsupportedActivation> {
    if let Some(activation) = activation {
        match activation {
            "gelu" | "gelu_tanh" | "relu" | "leaky_relu" => {}
            other => {
                return Err(UnsupportedActivation {
                    name: other.to_string(),
                })
            }
        }
        artifact.meta.config.activation = activation.to_string();
    }
    Ok(())
}

/// The model as the settings ask for it, and the contexts resolved against it.
pub(crate) struct LoadedModel {
    pub artifact: Artifact,
    pub digest: String,
    pub context: PreparedContext,
    pub elapsed: Duration,
}

pub(crate) fn load_model(
    settings: &PredictionSettings<'_>,
    reporter: &Reporter<'_>,
) -> Result<LoadedModel, LibraryError> {
    // Reading an artifact reports nothing on the way, so there is no total to give.
    reporter.at(Phase::Loading, 0, 0);
    let started = Instant::now();
    let model = msspeculator_core::load_source(settings.model.clone())?;
    let mut artifact = model.artifact;
    apply_activation_override(&mut artifact, settings.activation)?;
    let context = PreparedContext::new(&artifact, settings.ms_context, settings.chrom_context)?;
    Ok(LoadedModel {
        artifact,
        digest: model.digest,
        context,
        elapsed: started.elapsed(),
    })
}

/// Which serialization the library is written in.
///
/// Chosen from the output path rather than a flag of its own. The path already decides
/// compression (`.gz`), and a format flag that can disagree with the extension is a defect
/// waiting for a caller: `library.mzspeclib.txt` holding DIA-NN TSV is worse than no option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LibraryFormat {
    DiannTsv,
    MzSpecLib,
}

impl LibraryFormat {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::DiannTsv => "diann-tsv",
            Self::MzSpecLib => "mzspeclib-text",
        }
    }
}

/// Both things the output path decides: which writer, and whether to compress.
///
/// One function because they are one question about one suffix; answering them separately let
/// `.gz` be detected two ways that disagreed on `--out .gz`. Read lossily rather than requiring
/// UTF-8: the suffixes are ASCII, and lossy replacement only ever touches bytes above 0x7f, so a
/// suffix match on the lossy form is correct for any path the OS will accept.
pub(crate) fn output_spelling(path: &Path) -> (LibraryFormat, bool) {
    let text = path.to_string_lossy();
    let compressed = text.ends_with(".gz");
    let stem = text.strip_suffix(".gz").unwrap_or(&text);
    let format = if stem.ends_with(".mzspeclib.txt") || stem.ends_with(".mzspeclib") {
        LibraryFormat::MzSpecLib
    } else {
        LibraryFormat::DiannTsv
    };
    (format, compressed)
}

/// Open a library for reading, decompressing it if the path says it is compressed.
///
/// The mirror of the `.gz` decision [`write_library`] makes when it builds its sink, and here
/// beside it so the two cannot come to different answers about one suffix.
pub(crate) fn open_library(path: &Path) -> std::io::Result<Box<dyn BufRead>> {
    let file = File::open(path)?;
    let (_, compressed) = output_spelling(path);
    Ok(if compressed {
        Box::new(BufReader::new(flate2::read::GzDecoder::new(file)))
    } else {
        Box::new(BufReader::new(file))
    })
}

/// One kept transition, borrowed from the prediction it came out of.
pub struct Peak<'a> {
    pub mz: f64,
    pub intensity: f64,
    pub ion: &'a str,
    pub ordinal: i64,
    pub charge: i64,
}

/// One validated precursor, ready for any serialization.
///
/// Every field is already checked to be physical and the transition list is already capped, so a
/// sink's only job is spelling: no sink can disagree with another about what the library contains.
pub struct SpectrumRow<'a> {
    /// The peptide's residues, unmodified: those of [`Self::peptide`].
    pub stripped: &'a str,
    /// The proteins whose digest produced this peptide, as a list. DIA-NN's `;` separator is a
    /// property of that format alone, so its writer joins them and nothing else has to know.
    pub proteins: ProteinGroup<'a>,
    /// The peptidoform: residues plus normalized modification sites. Both output formats derive
    /// their own spelling from it, so the row carries neither one's.
    pub peptide: &'a Peptide,
    /// ProForma spelling of the same peptidoform, e.g. `PEPC[UNIMOD:4]IDER`, as the model
    /// returned it.
    pub proforma: &'a str,
    /// Whether this spectrum belongs to the generated decoy set.
    pub decoy: bool,
    /// Stable numeric competition group: one per target peptidoform and charge. The target keeps
    /// its group when the decoy is collision-skipped, and a decoy supplied alone has its own.
    /// Absent from a FASTA build when decoys are disabled.
    pub decoy_group: Option<usize>,
    pub charge: i64,
    pub precursor_mz: f64,
    /// Monoisotopic mass of the neutral peptidoform, which is what a library states about an
    /// analyte; the m/z above is the charged species this entry was predicted for.
    pub neutral_mass: f64,
    /// Retention as the requested context reports it: a dataset's gradient time in minutes with
    /// `--chrom-context`, otherwise the context-free index.
    pub rt: f32,
    /// The context-free index, present only when `rt` is a gradient time instead. Its presence is
    /// what tells a sink which quantity it holds, so there is no second flag to disagree with.
    pub irt: Option<f32>,
    pub mobility: f64,
    pub peaks: Vec<Peak<'a>>,
}

/// A library serialization: one header, then one entry per precursor, in no specified order.
///
/// `Send` because prediction and serialization run on separate threads: workers predict while the
/// sink writes, so the sink is moved into the writer thread. A sink that cannot cross that move
/// would serialize the two halves of the job against each other.
///
/// An error ends the build, and the sink is not finished. After its own error, which
/// [`stream_library`] returns as [`StreamError::Sink`], it is not called again; after another, it
/// can still get spectra that were already predicted.
pub trait LibrarySink: Send {
    /// [`Infallible`](std::convert::Infallible) for a sink that cannot fail.
    type Error: std::error::Error + Send + 'static;

    /// Called once, before any spectrum, with what produced this library. A format that has
    /// nowhere to record provenance ignores the argument; one that does can embed it whole.
    fn header(&mut self, provenance: &LibraryProvenance) -> Result<(), Self::Error>;
    fn spectrum(&mut self, row: &SpectrumRow<'_>) -> Result<(), Self::Error>;
    /// Flush the stream. Called once, after the last spectrum: a buffered library that is never
    /// flushed is a truncated library.
    fn finish(&mut self) -> Result<(), Self::Error>;
}

#[derive(Clone, Debug, Default)]
pub struct LibraryStats {
    pub proteins: usize,
    pub peptides: usize,
    pub precursors: usize,
    pub fragments: usize,
    /// Number of decoy precursor spectra written.
    pub decoys: usize,
    /// Precursors never predicted because the precursor m/z range excludes them, decoys
    /// included: what `precursors` would have grown by without the range. Zero without one.
    pub precursors_outside_mz_range: usize,
    /// Wall time spent reading and digesting the FASTA.
    ///
    /// Split from the rest because the two halves scale on different things: digestion grows
    /// with the proteome, prediction with the precursor count and the model. A build that got
    /// slower is a different problem depending on which number moved.
    pub digest: Duration,
    /// Wall time spent reading the model and preparing its context.
    ///
    /// Its own number rather than part of `predict`, because it scales on neither of the things
    /// the other two scale on — it scales on the artifact and on whether the page cache is cold.
    /// Folded into `predict`, a rebuild that got four minutes slower could not say whether the
    /// model took longer to load or longer to run.
    pub load: Duration,
    /// Wall time from the end of loading to the last spectrum handed to the sink.
    pub predict: Duration,
}

fn rule_sites(sequence: &str, rule: &ModificationRule) -> Vec<Site> {
    match &rule.target {
        ModificationTarget::Residues(targets) => sequence
            .chars()
            .enumerate()
            .filter_map(|(i, aa)| targets.contains(&aa).then_some(Site::Residue(i)))
            .collect(),
        ModificationTarget::PeptideNTerm => vec![Site::NTerm],
        ModificationTarget::PeptideCTerm => vec![Site::CTerm],
    }
}

fn target_overlap(a: &ModificationTarget, b: &ModificationTarget) -> bool {
    match (a, b) {
        (ModificationTarget::Residues(a), ModificationTarget::Residues(b)) => !a.is_disjoint(b),
        (ModificationTarget::PeptideNTerm, ModificationTarget::PeptideNTerm)
        | (ModificationTarget::PeptideCTerm, ModificationTarget::PeptideCTerm) => true,
        _ => false,
    }
}

/// The charges at which this peptidoform is a precursor the range keeps, in request order.
///
/// Tested on the m/z the model will report for it, computed the same way from the same residue
/// masses, so a kept precursor's row is inside the range to the last bit.
fn precursor_charges(
    peptide: &Peptide,
    charges: &[i64],
    range: Option<PrecursorMzRange>,
) -> Result<Vec<i64>, PeptideError> {
    let Some(range) = range else {
        return Ok(charges.to_vec());
    };
    let residue_masses = peptide.residue_masses()?;
    let kept: Vec<i64> = charges
        .iter()
        .copied()
        .filter(|&charge| {
            range.contains(msspeculator_core::chem::precursor_mz(
                &residue_masses,
                charge,
            ))
        })
        .collect();
    assert!(kept.len() <= charges.len());
    Ok(kept)
}

/// A decoy shares its target's charge list, which is only right while it shares its mass.
///
/// The tolerance is for the rounding of the same sum in another order. It follows the largest
/// partial sum, which mass deltas of opposite signs take far past the total.
fn assert_same_mass(target: &Peptide, decoy: &Peptide) -> Result<(), PeptideError> {
    let masses = target.residue_masses()?;
    let target_mass: f64 = masses.iter().sum();
    let largest: f64 = masses.iter().map(|mass| mass.abs()).sum();
    let decoy_mass: f64 = decoy.residue_masses()?.iter().sum();
    assert!(
        (target_mass - decoy_mass).abs() <= 1e-9 * largest,
        "decoy {} ({decoy_mass}) does not weigh what its target {} ({target_mass}) does",
        decoy.modified_sequence(),
        target.modified_sequence()
    );
    Ok(())
}

/// Why the modification rules of a library cannot be applied.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum RuleError {
    #[error(transparent)]
    Notation(#[from] ProformaError),
    #[error(
        "variable label rule {rule:?} repeats a fixed label ({fixed}); a label is either fixed \
         or variable"
    )]
    LabelAlreadyFixed { rule: String, fixed: String },
    #[error("variable label rule {rule:?} is given twice")]
    LabelRepeated { rule: String },
    #[error(
        "fixed and variable modification rules overlap ({fixed:?} and {variable:?}); use \
         --no-fixed-mods or choose disjoint targets"
    )]
    Overlap {
        fixed: ModificationTarget,
        variable: ModificationTarget,
    },
    #[error("modification [{modification}] cannot be combined with the global label {label}")]
    LabelOnModification {
        modification: String,
        label: String,
        source: ModSpecError,
    },
}

/// The `--fixed-mod` and `--variable-mod` rules, split by kind as the digest applies them.
struct LibraryRules {
    fixed: Vec<ModificationRule>,
    variable: Vec<ModificationRule>,
    /// The label states every modified form is emitted in: the fixed labels first, then the
    /// fixed labels plus each variable label rule. A single state without variable labels.
    label_states: Vec<IsotopeLabels>,
}

fn library_rules(
    fixed_mods: &[String],
    variable_mods: &[String],
) -> Result<LibraryRules, RuleError> {
    let mut fixed = Vec::with_capacity(fixed_mods.len());
    let mut fixed_labels = IsotopeLabels::NATURAL;
    for rule in fixed_mods {
        match parse_library_rule(rule)? {
            LibraryRule::Site(site) => fixed.push(site),
            LibraryRule::Labels(labels) => fixed_labels = fixed_labels.union(labels),
        }
    }
    let mut variable = Vec::with_capacity(variable_mods.len());
    let mut label_states = Vec::with_capacity(1 + variable_mods.len());
    label_states.push(fixed_labels);
    for rule in variable_mods {
        match parse_library_rule(rule)? {
            LibraryRule::Site(site) => variable.push(site),
            LibraryRule::Labels(labels) => {
                if labels.intersects(fixed_labels) {
                    return Err(RuleError::LabelAlreadyFixed {
                        rule: rule.clone(),
                        fixed: fixed_labels.render(),
                    });
                }
                let state = fixed_labels.union(labels);
                if label_states.contains(&state) {
                    return Err(RuleError::LabelRepeated { rule: rule.clone() });
                }
                label_states.push(state);
            }
        }
    }
    for fixed_rule in &fixed {
        for variable_rule in &variable {
            if target_overlap(&fixed_rule.target, &variable_rule.target) {
                return Err(RuleError::Overlap {
                    fixed: fixed_rule.target.clone(),
                    variable: variable_rule.target.clone(),
                });
            }
        }
    }
    // Refused before digesting: a label must count every atom of its element, and a mass-only
    // delta has no atoms to count, so no peptide carrying both has a correct mass.
    for labels in &label_states {
        for label in labels.iter() {
            for site in fixed.iter().chain(&variable) {
                let counted = site.spec.element_count(label.element());
                counted.map_err(|source| RuleError::LabelOnModification {
                    modification: site.spec.render(),
                    label: label.render().to_string(),
                    source,
                })?;
            }
        }
    }
    assert!(!label_states.is_empty());
    Ok(LibraryRules {
        fixed,
        variable,
        label_states,
    })
}

/// Every modified form of `sequence`, each in every label state.
///
/// Label states multiply the forms rather than spending `max_variable`: a variable label is one
/// on/off choice for the whole peptide, not a placement competing with site modifications.
fn modified_forms(
    sequence: &str,
    rules: &LibraryRules,
    max_variable: usize,
) -> Result<Vec<Peptide>, PeptideError> {
    let LibraryRules {
        fixed: fixed_rules,
        variable: variable_rules,
        label_states,
    } = rules;
    assert!(!label_states.is_empty());
    let mut fixed = Vec::new();
    for rule in fixed_rules {
        fixed.extend(
            rule_sites(sequence, rule)
                .into_iter()
                .map(|site| (site, rule.spec.clone())),
        );
    }
    let candidates: Vec<(Site, ModSpec)> = variable_rules
        .iter()
        .flat_map(|rule| {
            rule_sites(sequence, rule)
                .into_iter()
                .map(|site| (site, rule.spec.clone()))
        })
        .collect();

    fn choose(
        candidates: &[(Site, ModSpec)],
        start: usize,
        left: usize,
        picked: &mut Vec<(Site, ModSpec)>,
        out: &mut Vec<Vec<(Site, ModSpec)>>,
    ) {
        if left == 0 {
            out.push(picked.clone());
            return;
        }
        for i in start..=candidates.len().saturating_sub(left) {
            if picked.iter().any(|(site, _)| *site == candidates[i].0) {
                continue;
            }
            picked.push(candidates[i].clone());
            choose(candidates, i + 1, left - 1, picked, out);
            picked.pop();
        }
    }

    let mut variable_forms = vec![Vec::new()];
    for n in 1..=max_variable.min(candidates.len()) {
        choose(&candidates, 0, n, &mut Vec::new(), &mut variable_forms);
    }
    let mut forms = Vec::with_capacity(variable_forms.len() * label_states.len());
    for variable in variable_forms {
        let peptide = Peptide::new(
            sequence.to_string(),
            fixed.iter().cloned().chain(variable).collect(),
        );
        peptide.validate_mod_specs()?;
        for &labels in label_states {
            forms.push(peptide.clone().with_labels(labels));
        }
    }
    Ok(forms)
}

fn ccs_to_bruker_mobility(ccs: f64, charge: i64, precursor_mz: f64) -> f64 {
    let mass = precursor_mz * charge as f64;
    let reduced_mass = mass * IM_GAS_MASS / (mass + IM_GAS_MASS);
    ccs * reduced_mass.sqrt() / charge as f64 / CCS_IM_COEF
}

/// One peptidoform a source asks for.
pub(crate) struct Entry<'a> {
    pub peptide: Cow<'a, Peptide>,
    pub charges: &'a [i64],
    pub proteins: Proteins<'a>,
    /// The first of its decoy groups, one per charge. `None` to have them numbered here.
    pub group: Option<usize>,
    pub role: Role,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    /// Gets a decoy when the request asks for them.
    Target,
    /// Its decoy is an entry of its own.
    PairedTarget,
    Decoy,
}

/// What the prediction path has to know of a source besides its entries.
pub(crate) struct Supply<'a> {
    /// Proteins, peptides and digestion time.
    pub stats: LibraryStats,
    pub mz_range: Option<PrecursorMzRange>,
    /// Whether the first sequence, a target's, may not have the second as its decoy.
    pub taken: &'a dyn Fn(&str, &str) -> bool,
    /// Listed precursors, which no generated decoy may repeat.
    pub listed: &'a HashSet<(String, i64)>,
}

/// Takes one entry, and says whether to go on.
pub(crate) type Emit<'e, 'a> = &'e mut dyn FnMut(Entry<'a>) -> Result<bool, LibraryError>;

/// One peptidoform on its way to a worker, and from there to the writer.
struct Queued<'a> {
    peptide: Cow<'a, Peptide>,
    /// Never empty.
    charges: Vec<i64>,
    proteins: Proteins<'a>,
    decoy: bool,
    generated: bool,
    /// The group of the first charge; the others follow. A target and its decoy have the same.
    group: Option<usize>,
}

type Predicted<'a> = (Queued<'a>, Vec<Prediction>);

/// The model predicted a number no spectrum can have.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum SpectrumError {
    #[error(
        "non-physical precursor prediction for {peptide} charge {charge}: mz={mz}, rt={rt}, \
         ccs={ccs}"
    )]
    Precursor {
        peptide: String,
        charge: i64,
        mz: f64,
        rt: f32,
        ccs: f32,
    },
    #[error("non-physical mobility for {peptide} charge {charge}: {mobility}")]
    Mobility {
        peptide: String,
        charge: i64,
        mobility: f64,
    },
    #[error(
        "invalid fragment for {peptide} charge {charge} at index {index}: mz={mz}, \
         intensity={intensity}"
    )]
    Fragment {
        peptide: String,
        charge: i64,
        index: usize,
        mz: f64,
        intensity: f64,
    },
}

/// Validate one prediction and cap its transition list.
fn spectrum_row<'a>(
    item: &'a Queued<'_>,
    charge_index: usize,
    prediction: &'a Prediction,
    max_fragments: Option<usize>,
) -> Result<SpectrumRow<'a>, SpectrumError> {
    // The identifier every refusal below names. ProForma rather than a format's own spelling, so
    // an error message does not speak DIA-NN at someone writing mzSpecLib.
    let proforma = prediction.peptide.as_str();
    let charge = prediction.charge;
    if !prediction.precursor_mz.is_finite()
        || !prediction.rt.is_finite()
        || !prediction.ccs.is_finite()
        || prediction.precursor_mz <= 0.0
        || prediction.ccs <= 0.0
    {
        return Err(SpectrumError::Precursor {
            peptide: proforma.to_string(),
            charge,
            mz: prediction.precursor_mz,
            rt: prediction.rt,
            ccs: prediction.ccs,
        });
    }
    let mobility = ccs_to_bruker_mobility(prediction.ccs as f64, charge, prediction.precursor_mz);
    if !mobility.is_finite() || mobility <= 0.0 {
        return Err(SpectrumError::Mobility {
            peptide: proforma.to_string(),
            charge,
            mobility,
        });
    }
    // Rank by intensity and keep the strongest `max_fragments`. Validation still runs over every
    // fragment below, including discarded ones: a non-physical m/z that happens to rank 16th is a
    // model or chemistry fault either way, and letting the cap hide it would make the error
    // depend on how many transitions the caller asked for.
    let mut keep = vec![true; prediction.fragments.mz.len()];
    if let Some(limit) = max_fragments {
        if keep.len() > limit {
            let mut order: Vec<usize> = (0..keep.len()).collect();
            order.sort_by(|a, b| {
                prediction.fragments.rel[*b]
                    .total_cmp(&prediction.fragments.rel[*a])
                    // Ties broken by index so a regenerated shard keeps the same peaks.
                    .then(a.cmp(b))
            });
            keep = vec![false; keep.len()];
            for index in &order[..limit] {
                keep[*index] = true;
            }
        }
    }
    let mut peaks = Vec::new();
    #[allow(clippy::needless_range_loop)] // `i` indexes four parallel fragment columns, not one
    for i in 0..prediction.fragments.mz.len() {
        let fragment_mz = prediction.fragments.mz[i];
        let intensity = prediction.fragments.rel[i];
        if !fragment_mz.is_finite()
            || fragment_mz <= 0.0
            || !intensity.is_finite()
            || !(0.0..=1.0).contains(&intensity)
        {
            return Err(SpectrumError::Fragment {
                peptide: proforma.to_string(),
                charge,
                index: i,
                mz: fragment_mz,
                intensity,
            });
        }
        // Validated above, but outside the strongest `max_fragments`.
        if !keep[i] {
            continue;
        }
        peaks.push(Peak {
            mz: fragment_mz,
            intensity,
            ion: prediction.fragments.ion[i].as_str(),
            ordinal: prediction.fragments.ord[i],
            charge: prediction.fragments.z[i],
        });
    }
    Ok(SpectrumRow {
        stripped: &item.peptide.sequence,
        proteins: ProteinGroup::new(&item.proteins, item.generated),
        peptide: &item.peptide,
        proforma,
        decoy: item.decoy,
        decoy_group: item.group.map(|group| group + charge_index),
        charge,
        precursor_mz: prediction.precursor_mz,
        neutral_mass: (prediction.precursor_mz - msspeculator_core::chem::PROTON) * charge as f64,
        rt: prediction.rt,
        irt: prediction.irt,
        mobility,
        peaks,
    })
}

fn predict_batch<'a>(
    artifact: &Artifact,
    context: &PreparedContext,
    min_intensity: f64,
    batch: Vec<Queued<'a>>,
) -> Result<Vec<Predicted<'a>>, PredictError> {
    // Each peptidoform's charges are listed together, so the predictor encodes it once.
    let precursor_count = batch.iter().map(|item| item.charges.len()).sum();
    let mut precursors: Vec<Precursor<'_>> = Vec::with_capacity(precursor_count);
    for item in &batch {
        for &charge in &item.charges {
            precursors.push(Precursor {
                peptide: &item.peptide,
                charge,
            });
        }
    }
    let predictions = predict_precursors(artifact, &precursors, context, min_intensity)?;
    assert_eq!(predictions.len(), precursor_count);
    // In the order asked for, so each peptidoform takes the next `charges.len()` of them.
    let mut predictions = predictions.into_iter();
    let predicted = batch
        .into_iter()
        .map(|item| {
            let own = predictions.by_ref().take(item.charges.len()).collect();
            (item, own)
        })
        .collect();
    assert!(predictions.next().is_none());
    Ok(predicted)
}

fn write_predicted_batch<S: LibrarySink>(
    sink: &mut S,
    stats: &mut LibraryStats,
    batch: &[Predicted<'_>],
    max_fragments: Option<usize>,
    precursor_mz_range: Option<PrecursorMzRange>,
) -> Result<(), StreamError<S::Error>> {
    for (item, predictions) in batch {
        for (charge_index, prediction) in predictions.iter().enumerate() {
            let row = spectrum_row(item, charge_index, prediction, max_fragments)
                .map_err(LibraryError::from)?;
            // Targets only: a decoy sums the same residues in another order, so its m/z can differ
            // from its target's in the last bit.
            if let Some(range) = precursor_mz_range {
                if !row.decoy {
                    assert!(
                        range.contains(row.precursor_mz),
                        "precursor {} charge {} at m/z {} escaped {range:?}",
                        row.proforma,
                        row.charge,
                        row.precursor_mz
                    );
                }
            }
            stats.precursors += 1;
            stats.decoys += usize::from(row.decoy);
            stats.fragments += row.peaks.len();
            sink.spectrum(&row).map_err(StreamError::Sink)?;
        }
    }
    Ok(())
}

/// Peptidoforms waiting for a full batch of their length.
struct Queue<'a> {
    pending: BTreeMap<usize, Vec<Queued<'a>>>,
    work_tx: mpsc::SyncSender<Vec<Queued<'a>>>,
}

impl<'a> Queue<'a> {
    /// `false` when every worker has gone, which happens once the writer has failed. Its error is
    /// the one to report, so this is none.
    fn push(&mut self, item: Queued<'a>) -> bool {
        let bucket = self.pending.entry(item.peptide.sequence.len()).or_default();
        bucket.push(item);
        bucket.len() < INFERENCE_BATCH_SIZE || self.work_tx.send(std::mem::take(bucket)).is_ok()
    }

    fn flush(self) {
        for batch in self.pending.into_values().filter(|batch| !batch.is_empty()) {
            if self.work_tx.send(batch).is_err() {
                break;
            }
        }
    }
}

/// Precursors that were not predicted.
#[derive(Default)]
struct Left {
    outside_mz_range: usize,
    without_decoy: usize,
}

/// Give every target its decoy and queue both.
fn queue_entries<'a>(
    decoys: Decoys,
    supply: &Supply<'_>,
    feed: impl FnOnce(Emit<'_, 'a>) -> Result<(), LibraryError>,
    work_tx: mpsc::SyncSender<Vec<Queued<'a>>>,
) -> Result<Left, LibraryError> {
    let mut queue = Queue {
        pending: BTreeMap::new(),
        work_tx,
    };
    let mut orders = DecoyOrders::new(decoys, supply.stats.peptides, supply.taken);
    let mut next_group = 1;
    let mut left = Left::default();
    feed(&mut |entry| {
        let wants_decoy = entry.role == Role::Target && decoys != Decoys::None;
        let order = wants_decoy
            .then(|| orders.find(&entry.peptide.sequence))
            .flatten();
        // Shared with the decoy, which has the same mass.
        let charges = precursor_charges(&entry.peptide, entry.charges, supply.mz_range)?;
        left.outside_mz_range +=
            (entry.charges.len() - charges.len()) * (1 + usize::from(order.is_some()));
        if charges.is_empty() {
            return Ok(true);
        }
        // Numbered even when the target gets no decoy, so it differs from one in a library
        // without decoys.
        let group = entry.group.or_else(|| {
            (decoys != Decoys::None).then(|| {
                next_group += charges.len();
                next_group - charges.len()
            })
        });
        let is_listed = |decoy: &Peptide| {
            !supply.listed.is_empty()
                && charges.iter().any(|&charge| {
                    let precursor = (decoy.modified_sequence(), charge);
                    supply.listed.contains(&precursor)
                })
        };
        let decoy = order
            .map(|order| reorder_peptide(&entry.peptide, order))
            .filter(|decoy| !is_listed(decoy));
        if wants_decoy && decoy.is_none() {
            left.without_decoy += charges.len();
        }
        if let (Some(decoy), Some(_)) = (&decoy, supply.mz_range) {
            assert_same_mass(&entry.peptide, decoy)?;
        }
        let decoy = decoy.map(|decoy| Queued {
            peptide: Cow::Owned(decoy),
            charges: charges.clone(),
            proteins: entry.proteins,
            decoy: true,
            generated: true,
            group,
        });
        let target = Queued {
            peptide: entry.peptide,
            charges,
            proteins: entry.proteins,
            decoy: entry.role == Role::Decoy,
            generated: false,
            group,
        };
        Ok(queue.push(target) && decoy.is_none_or(|decoy| queue.push(decoy)))
    })?;
    queue.flush();
    Ok(left)
}

/// Generate a library and hand every spectrum to `sink`.
///
/// The counterpart to [`write_library`] for a caller that has somewhere better to put the rows
/// than a file it would immediately parse back. The sink sees the same [`SpectrumRow`] values the
/// bundled DIA-NN and mzSpecLib writers see, already validated and capped, and its `header`
/// receives the provenance, so a caller keeps it without the sidecar.
///
/// # Errors
///
/// [`StreamError::Sink`] holds what the sink returned, and [`StreamError::Library`] everything
/// else. A length or charge outside the model's limits is reported before the sink is first called.
///
/// # Panics
///
/// When the sink does.
pub fn stream_library<S: LibrarySink>(
    request: &LibraryRequest<'_>,
    sink: S,
) -> Result<LibraryStats, StreamError<S::Error>> {
    run_library(request, None, |_| Ok(sink)).map(|(stats, _)| stats)
}

/// A library file, compressed when its path ends in `.gz`.
enum FileWriter<W: Write> {
    Plain(W),
    Gzip(flate2::write::GzEncoder<W>),
}

impl<W: Write> FileWriter<W> {
    /// Write what ends the file. Dropping the encoder writes it too, but hides a failure.
    fn finish(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(_) => Ok(()),
            Self::Gzip(encoder) => encoder.try_finish(),
        }
    }
}

impl<W: Write> Write for FileWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(file) => file.write(bytes),
            Self::Gzip(encoder) => encoder.write(bytes),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(file) => file.flush(),
            Self::Gzip(encoder) => encoder.flush(),
        }
    }
}

/// The writer of whichever format the output path asks for.
enum FileSink<W: Write> {
    Diann(DiannSink<BufWriter<FileWriter<W>>>),
    MzSpecLib(MzSpecLibSink<BufWriter<FileWriter<W>>>),
}

impl<W: Write + Send> LibrarySink for FileSink<W> {
    type Error = WriteError;

    fn header(&mut self, provenance: &LibraryProvenance) -> Result<(), WriteError> {
        match self {
            Self::Diann(sink) => Ok(sink.header(provenance)?),
            Self::MzSpecLib(sink) => Ok(sink.header(provenance)?),
        }
    }

    fn spectrum(&mut self, row: &SpectrumRow<'_>) -> Result<(), WriteError> {
        match self {
            Self::Diann(sink) => Ok(sink.spectrum(row)?),
            Self::MzSpecLib(sink) => Ok(sink.spectrum(row)?),
        }
    }

    fn finish(&mut self) -> Result<(), WriteError> {
        let writer = match self {
            Self::Diann(sink) => {
                sink.finish()?;
                &mut sink.writer
            }
            Self::MzSpecLib(sink) => {
                sink.finish()?;
                &mut sink.writer
            }
        };
        Ok(writer.get_mut().finish()?)
    }
}

/// Generate a library and write it to `file.out`, picking the format from the path.
///
/// # Errors
///
/// A build that fails before `file.out` is created leaves the old library as it is. One that fails
/// later leaves a partial library, beside the sidecar of the old one. [`WriteError::Sidecar`]
/// leaves a complete library, and the sidecar missing, partial or still the old one.
pub fn write_library(
    request: &LibraryRequest<'_>,
    file: &LibraryFile<'_>,
) -> Result<LibraryStats, WriteError> {
    if file.config_out == Some(file.out) {
        return Err(WriteError::SamePath {
            path: file.out.to_path_buf(),
        });
    }
    let (format, compressed) = output_spelling(file.out);
    if format == LibraryFormat::DiannTsv {
        match &request.source {
            // DIA-NN's modified-peptide spelling has no global isotope label, so a labelled
            // library written as DIA-NN TSV would be read back unlabelled. Refused before the
            // file is created.
            Source::Fasta { modifications, .. } => {
                for rule in modifications.fixed.iter().chain(modifications.variable) {
                    let parsed = parse_library_rule(rule)
                        .map_err(|error| LibraryError::Rules(error.into()))?;
                    if matches!(parsed, LibraryRule::Labels(_)) {
                        return Err(WriteError::LabelNeedsMzSpecLib { rule: rule.clone() });
                    }
                }
            }
            Source::Table(_) | Source::Peptides(_) => {
                return Err(WriteError::PeptidesNeedMzSpecLib)
            }
        }
    }
    let out_path = file.out.to_path_buf();
    let before_writing = file.before_writing;
    // Passed as a thunk rather than a ready-made sink: creating the file truncates it, and every
    // check in `run_library` happens before this runs. A typo in a regeneration command must not
    // destroy the library it was meant to replace.
    let make_sink = move |provenance: &LibraryProvenance| {
        // Asked before the file is created, because `File::create` truncates and a provenance
        // this format cannot carry is a run that fails either way. The sink asks again; this is
        // the copy that runs while the old library still exists.
        if format == LibraryFormat::MzSpecLib {
            check_representable(provenance)?;
        }
        // Last look at the old file. Anything the caller wants to say about what it is replacing
        // has to be said here, one statement before it stops existing.
        if let Some(report) = before_writing {
            report(provenance);
        }
        let file = File::create(&out_path).map_err(|source| WriteError::Create {
            path: out_path.clone(),
            source,
        })?;
        // A `.gz` suffix compresses in the writer thread rather than in a second pass, so the
        // uncompressed library never exists on disk; which is the whole point when a shard is
        // gigabytes and the scratch volume is not.
        let writer = BufWriter::new(if compressed {
            let level = flate2::Compression::default();
            FileWriter::Gzip(flate2::write::GzEncoder::new(file, level))
        } else {
            FileWriter::Plain(file)
        });
        Ok(match format {
            LibraryFormat::DiannTsv => FileSink::Diann(DiannSink { writer }),
            LibraryFormat::MzSpecLib => FileSink::MzSpecLib(MzSpecLibSink::new(writer, &out_path)),
        })
    };
    let output = Output {
        path: file.out.display().to_string(),
        format: format.name(),
        compressed,
        counts: None,
        timing: None,
    };
    let (stats, provenance) = run_library(request, Some(output), make_sink)?;
    if let Some(path) = file.config_out {
        write_sidecar(path, &provenance, &stats).map_err(|source| WriteError::Sidecar {
            path: path.to_path_buf(),
            source,
        })?;
    }
    Ok(stats)
}

/// The whole job, with the output half optional.
fn run_library<S: LibrarySink>(
    request: &LibraryRequest<'_>,
    output: Option<Output>,
    make_sink: impl FnOnce(&LibraryProvenance) -> Result<S, S::Error>,
) -> Result<(LibraryStats, LibraryProvenance), StreamError<S::Error>> {
    request.validate().map_err(LibraryError::from)?;
    match &request.source {
        Source::Fasta {
            path,
            digestion,
            modifications,
            precursors,
        } => run_fasta(
            request,
            path,
            digestion,
            modifications,
            precursors,
            output,
            make_sink,
        ),
        Source::Table(path) => run_list(request, List::Table(path), output, make_sink),
        Source::Peptides(groups) => run_list(request, List::Groups(groups), output, make_sink),
    }
}

fn run_fasta<S: LibrarySink>(
    request: &LibraryRequest<'_>,
    fasta: &Path,
    digestion: &Digestion,
    modifications: &Modifications<'_>,
    precursors: &PrecursorRules,
    output: Option<Output>,
    make_sink: impl FnOnce(&LibraryProvenance) -> Result<S, S::Error>,
) -> Result<(LibraryStats, LibraryProvenance), StreamError<S::Error>> {
    let rules =
        library_rules(modifications.fixed, modifications.variable).map_err(LibraryError::from)?;
    let reporter = Reporter::new(request.progress);
    let started = Instant::now();
    let digest = Digest::read(fasta, digestion, &reporter).map_err(LibraryError::from)?;
    let longest = digest
        .longest()
        .ok_or(LibraryError::Fasta(FastaError::NoPeptides))?;
    let stats = LibraryStats {
        proteins: digest.proteins(),
        peptides: digest.len(),
        digest: started.elapsed(),
        ..LibraryStats::default()
    };
    let model = load_model(&request.prediction, &reporter)?;
    let limits = &model.artifact.meta.config;
    limits
        .check_charge(precursors.max_charge)
        .map_err(LibraryError::MaxCharge)?;
    limits
        .check_length(longest.len())
        .map_err(|source| LibraryError::LongestPeptide {
            peptide: longest.to_string(),
            source,
        })?;
    let charges: Vec<i64> = (precursors.min_charge..=precursors.max_charge).collect();
    let supply = Supply {
        stats,
        mz_range: precursors.mz_range,
        taken: &|_, decoy| digest.contains(decoy),
        listed: &HashSet::new(),
    };
    run_supply(
        request,
        supply,
        model,
        &reporter,
        output,
        make_sink,
        |emit| {
            for (done, (sequence, proteins)) in digest.peptides().enumerate() {
                reporter.at(Phase::Predicting, done as u64, digest.len() as u64);
                for peptide in modified_forms(sequence, &rules, modifications.max_variable)? {
                    let entry = Entry {
                        peptide: Cow::Owned(peptide),
                        charges: &charges,
                        proteins,
                        group: None,
                        role: Role::Target,
                    };
                    if !emit(entry)? {
                        return Ok(());
                    }
                }
            }
            Ok(())
        },
    )
}

/// Predict and write what `feed` emits, with its decoys. Entries of one stripped sequence have to
/// come together. `make_sink` runs once everything that can refuse the input has.
///
/// This thread feeds the workers, and they feed the writer. The bounded queues keep a FASTA's
/// peptidoforms from piling up.
pub(crate) fn run_supply<'a, S: LibrarySink>(
    request: &LibraryRequest<'_>,
    supply: Supply<'_>,
    model: LoadedModel,
    reporter: &Reporter<'_>,
    output: Option<Output>,
    make_sink: impl FnOnce(&LibraryProvenance) -> Result<S, S::Error>,
    feed: impl FnOnce(Emit<'_, 'a>) -> Result<(), LibraryError>,
) -> Result<(LibraryStats, LibraryProvenance), StreamError<S::Error>> {
    let started = Instant::now();
    let total = supply.stats.peptides as u64;
    reporter.at(Phase::Predicting, 0, total);
    let provenance = resolve_provenance(request, output, &model.artifact, &model.digest)?;
    let mut sink = make_sink(&provenance).map_err(StreamError::Sink)?;
    sink.header(&provenance).map_err(StreamError::Sink)?;

    let worker_count = worker_count();
    let (work_tx, work_rx) = mpsc::sync_channel::<Vec<Queued<'a>>>(worker_count * 2);
    let work_rx = Arc::new(Mutex::new(work_rx));
    let (result_tx, result_rx) = mpsc::sync_channel(worker_count * 2);
    let PredictionSettings {
        min_intensity,
        max_fragments,
        ..
    } = request.prediction;
    let mz_range = supply.mz_range;
    let mut stats = supply.stats.clone();
    let (mut sink, mut stats, left) = thread::scope(|scope| {
        let writer = scope.spawn(move || {
            for batch in result_rx {
                let batch: Result<Vec<Predicted<'_>>, PredictError> = batch;
                let batch = batch.map_err(LibraryError::from)?;
                write_predicted_batch(&mut sink, &mut stats, &batch, max_fragments, mz_range)?;
            }
            Ok((sink, stats))
        });
        let workers: Vec<_> = (0..worker_count)
            .map(|_| {
                let work_rx = Arc::clone(&work_rx);
                let result_tx = result_tx.clone();
                let (artifact, context) = (&model.artifact, &model.context);
                scope.spawn(move || loop {
                    let work = work_rx.lock().expect("work queue mutex poisoned").recv();
                    let Ok(batch) = work else { break };
                    let predicted = predict_batch(artifact, context, min_intensity, batch);
                    if result_tx.send(predicted).is_err() {
                        break;
                    }
                })
            })
            .collect();
        // With a receiver left here, `send` would never report that the workers have gone, and a
        // failed writer would leave this thread blocked on a full queue.
        drop(work_rx);
        drop(result_tx);
        let left = queue_entries(request.decoys, &supply, feed, work_tx);
        for worker in workers {
            worker.join().unwrap_or_else(|panic| resume_unwind(panic));
        }
        let written: Result<(S, LibraryStats), StreamError<S::Error>> =
            writer.join().unwrap_or_else(|panic| resume_unwind(panic));
        let (sink, stats) = written?;
        Ok::<_, StreamError<S::Error>>((sink, stats, left?))
    })?;
    sink.finish().map_err(StreamError::Sink)?;
    if left.without_decoy > 0 {
        eprintln!(
            "warning: skipped {} generated decoys with no collision-free {} candidate; targets remain in the library",
            left.without_decoy,
            request.decoys.method()
        );
    }
    stats.precursors_outside_mz_range = left.outside_mz_range;
    stats.load = model.elapsed;
    stats.predict = started.elapsed();
    // Only now, since this thread runs ahead of the workers and the writer.
    reporter.at(Phase::Predicting, total, total);
    Ok((stats, provenance))
}

fn worker_count() -> usize {
    std::env::var("PEPDISTILL_WORKERS")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&value| value > 0)
        .or_else(|| {
            let cores = thread::available_parallelism().ok()?;
            Some(cores.get().saturating_sub(1).max(1))
        })
        .unwrap_or(1)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::progress::Progress;
    use crate::request::RequestError;
    use crate::scratch::Scratch;
    use msspeculator_core::artifact::LimitError;
    use msspeculator_core::proforma::parse_modification_rule;
    use msspeculator_core::{BuiltinModel, ModelSource};
    use std::convert::Infallible;

    /// What an embedding caller looks like: keeps the rows, writes nothing.
    ///
    /// Rows borrow from the prediction they came out of, so anything retained past `spectrum`
    /// has to be copied. Shared behind a mutex rather than a channel: the sink is moved onto the
    /// writer thread, so this exercises the `Send` bound either way, and the test does not have
    /// to keep receivers alive to stop the sink panicking mid-run.
    #[derive(Default)]
    struct Collected {
        rows: Vec<(String, i64, usize)>,
        /// Proforma, charge, decoy flag and group ID, for the decoy tests.
        pairs: Vec<(String, i64, bool, Option<usize>)>,
        proteins: Vec<String>,
        model: Option<String>,
        output_present: Option<bool>,
        finished: usize,
    }

    struct CollectingSink(Arc<Mutex<Collected>>);

    impl LibrarySink for CollectingSink {
        type Error = Infallible;

        fn header(&mut self, provenance: &LibraryProvenance) -> Result<(), Infallible> {
            let mut collected = self.0.lock().expect("collector mutex poisoned");
            // Asserted through the typed provenance, not through JSON: reaching back through a
            // `Value` here would be reaching past the interface this whole split exists to give.
            collected.model = Some(provenance.settings.inputs.model.clone());
            collected.output_present = Some(provenance.output.is_some());
            Ok(())
        }

        fn spectrum(&mut self, row: &SpectrumRow<'_>) -> Result<(), Infallible> {
            let mut collected = self.0.lock().expect("collector mutex poisoned");
            collected
                .rows
                .push((row.proforma.to_string(), row.charge, row.peaks.len()));
            collected.pairs.push((
                row.proforma.to_string(),
                row.charge,
                row.decoy,
                row.decoy_group,
            ));
            collected.proteins.clear();
            row.proteins
                .each(|id| collected.proteins.push(id.to_string()));
            Ok(())
        }

        fn finish(&mut self) -> Result<(), Infallible> {
            self.0.lock().expect("collector mutex poisoned").finished += 1;
            Ok(())
        }
    }

    fn tiny_fasta() -> Scratch {
        let scratch = Scratch::new("tiny.fasta");
        std::fs::write(scratch.path(), ">protein_one description\nPEPTIDEMR\n").unwrap();
        scratch
    }

    pub(crate) fn fasta_request(path: &Path) -> LibraryRequest<'_> {
        LibraryRequest {
            source: Source::Fasta {
                path,
                digestion: Digestion {
                    missed_cleavages: 0,
                    min_length: 9,
                    max_length: 9,
                },
                modifications: Modifications {
                    fixed: &[],
                    variable: &[],
                    max_variable: 0,
                },
                precursors: PrecursorRules {
                    min_charge: 2,
                    max_charge: 2,
                    mz_range: None,
                },
            },
            decoys: Decoys::None,
            prediction: PredictionSettings {
                model: ModelSource::Builtin(BuiltinModel::SmallV0),
                activation: None,
                ms_context: None,
                chrom_context: None,
                min_intensity: 0.01,
                max_fragments: None,
            },
            progress: None,
        }
    }

    /// Proforma, charge, decoy flag and group ID of everything the request gives, sorted.
    pub(crate) fn pairs(request: &LibraryRequest<'_>) -> Vec<(String, i64, bool, Option<usize>)> {
        let collected = Arc::new(Mutex::new(Collected::default()));
        stream_library(request, CollectingSink(Arc::clone(&collected))).unwrap();
        let mut pairs = std::mem::take(&mut collected.lock().unwrap().pairs);
        pairs.sort();
        pairs
    }

    pub(crate) fn file(out: &Path) -> LibraryFile<'_> {
        LibraryFile {
            out,
            config_out: None,
            before_writing: None,
        }
    }

    /// A FASTA big enough that both phases report while they run rather than only at their close.
    ///
    /// Sized past the reporter's stride on purpose: with a handful of peptides every intermediate
    /// update is suppressed, and a progress test that only ever sees a closing update cannot fail
    /// for the reason it exists.
    fn several_proteins() -> Scratch {
        let scratch = Scratch::new("several.fasta");
        let mut text = String::new();
        // Each digests to itself at the fixture's fixed length of 9: no internal cleavage site,
        // so a protein contributes exactly one peptide and the totals stay readable.
        for i in 0..300u32 {
            let sequence: String = format!("{i:04}")
                .bytes()
                .map(|digit| b"GASPVTCLIN"[usize::from(digit - b'0')] as char)
                .chain("PTIDR".chars())
                .collect();
            text.push_str(&format!(">protein_{i} description\n{sequence}\n"));
        }
        std::fs::write(scratch.path(), text).unwrap();
        scratch
    }

    /// What a caller needs from the callback: the phases in order, each one monotone, and a
    /// closing update that only lands once the library really is finished.
    #[test]
    fn progress_walks_the_phases_in_order_and_ends_at_the_total() {
        let fasta = several_proteins();
        let seen = Mutex::new(Vec::new());
        let report = |progress: Progress| seen.lock().unwrap().push(progress);
        let mut request = fasta_request(fasta.path());
        request.progress = Some(&report);

        let stats = stream_library(
            &request,
            CollectingSink(Arc::new(Mutex::new(Collected::default()))),
        )
        .unwrap();

        let seen = seen.into_inner().unwrap();
        let order: Vec<Phase> = seen.iter().map(|p| p.phase).collect();
        let first = |phase: Phase| order.iter().position(|&p| p == phase).unwrap();
        assert!(first(Phase::Digesting) < first(Phase::Loading));
        assert!(first(Phase::Loading) < first(Phase::Predicting));

        for phase in [Phase::Digesting, Phase::Loading, Phase::Predicting] {
            let updates: Vec<&Progress> = seen.iter().filter(|p| p.phase == phase).collect();
            assert!(!updates.is_empty(), "{phase:?} never reported");
            // The opening end. Without it a bar first appears partway along, or — for a phase
            // short enough to finish inside one report interval — goes from invisible to 100%.
            assert_eq!(updates[0].done, 0, "{phase:?} did not report its start");
            assert!(
                updates.windows(2).all(|w| w[0].done <= w[1].done),
                "{phase:?} went backwards"
            );
            let last = updates.last().unwrap();
            assert_eq!(last.done, last.total, "{phase:?} did not finish");
        }

        // Digestion is billed in bytes of the file it read, prediction in the peptides that came
        // out of it, so the totals are checkable against something other than themselves.
        let digesting = seen.iter().find(|p| p.phase == Phase::Digesting).unwrap();
        assert_eq!(
            digesting.total,
            std::fs::metadata(fasta.path()).unwrap().len()
        );
        let predicting: Vec<&Progress> = seen
            .iter()
            .filter(|p| p.phase == Phase::Predicting)
            .collect();
        assert_eq!(predicting[0].total, stats.peptides as u64);
        // The point of the phase, and what a single closing update would not prove: it reports
        // while the build runs.
        assert!(
            predicting.len() > 1,
            "predicting reported only its closing update"
        );
        // Pins the claim that the closing update lands after the writer joins rather than when
        // enumeration ended, which is otherwise only a comment.
        assert!(
            predicting[..predicting.len() - 1]
                .iter()
                .all(|p| p.done < p.total),
            "an update claimed completion before the writer joined"
        );
        // Loading measures nothing, so it says so rather than inventing a denominator.
        let loading = seen.iter().find(|p| p.phase == Phase::Loading).unwrap();
        assert_eq!((loading.done, loading.total), (0, 0));
    }

    #[test]
    fn a_build_records_how_long_each_phase_took() {
        let fasta = tiny_fasta();
        let stats = stream_library(
            &fasta_request(fasta.path()),
            CollectingSink(Arc::new(Mutex::new(Collected::default()))),
        )
        .unwrap();
        assert!(stats.predict > std::time::Duration::ZERO);
        // Reading an artifact is the phase that exists to explain a pause, so it is the one whose
        // duration has to be its own number rather than folded into prediction's.
        assert!(stats.load > std::time::Duration::ZERO);
        assert!(stats.load < stats.load + stats.predict);
        // Digesting one nine-residue protein can land inside a clock tick, so the claim is that
        // the three are recorded separately, not that any of them is large.
        assert!(stats.digest < stats.digest + stats.load + stats.predict);
    }

    /// A failing sink has to surface as an error, not as a hang.
    ///
    /// When the writer thread fails it drops the result channel, every worker breaks, and nothing
    /// drains the work queue. If the producer still held a receiver, its `send` would never report
    /// the disconnect and it would block on a full channel forever — a build stuck silently with
    /// the real error already in hand. The fixture has to outrun the queue for that to bite, which
    /// is why the small ones miss it.
    #[test]
    fn a_sink_that_fails_stops_the_build_instead_of_hanging_it() {
        struct FailingSink {
            rows: usize,
        }

        #[derive(Debug, thiserror::Error)]
        #[error("no space left on device")]
        struct Full {
            rows: usize,
        }

        impl LibrarySink for FailingSink {
            type Error = Full;

            fn header(&mut self, _: &LibraryProvenance) -> Result<(), Full> {
                Ok(())
            }

            fn spectrum(&mut self, _: &SpectrumRow<'_>) -> Result<(), Full> {
                if self.rows == 100 {
                    return Err(Full { rows: self.rows });
                }
                self.rows += 1;
                Ok(())
            }

            fn finish(&mut self) -> Result<(), Full> {
                panic!("a sink that failed is not finished")
            }
        }

        let scratch = Scratch::new("crowded.fasta");
        let mut text = String::new();
        for i in 0..6000u32 {
            let sequence: String = format!("{i:05}")
                .bytes()
                .map(|digit| b"GASPVTCLIN"[usize::from(digit - b'0')] as char)
                .chain("PTIDR".chars())
                .collect();
            text.push_str(&format!(">protein_{i} d\n{sequence}\n"));
        }
        std::fs::write(scratch.path(), text).unwrap();

        let mut request = fasta_request(scratch.path());
        let (digestion, _, _) = request.fasta_mut();
        digestion.min_length = 10;
        digestion.max_length = 10;
        let error = stream_library(&request, FailingSink { rows: 0 }).unwrap_err();
        assert!(
            matches!(error, StreamError::Sink(Full { rows: 100 })),
            "the sink's own error should survive: {error}"
        );

        request.fasta_mut().2.max_charge = 12;
        let error = stream_library(&request, FailingSink { rows: 0 }).unwrap_err();
        assert!(
            matches!(error, StreamError::Library(LibraryError::MaxCharge(_))),
            "{error}"
        );
    }

    /// The modification takes more carbon than a residue has, which only the labelled mass shows.
    #[test]
    fn a_build_that_fails_does_not_finish_its_sink() {
        struct Unfinished;

        impl LibrarySink for Unfinished {
            type Error = std::convert::Infallible;

            fn header(&mut self, _: &LibraryProvenance) -> Result<(), Self::Error> {
                Ok(())
            }

            fn spectrum(&mut self, _: &SpectrumRow<'_>) -> Result<(), Self::Error> {
                Ok(())
            }

            fn finish(&mut self) -> Result<(), Self::Error> {
                panic!("a library that is not complete is not finished")
            }
        }

        let scratch = Scratch::holding("lost-carbon.fasta", ">protein d\nPEPTIDELK\n");
        let fixed = ["<13C>".to_string(), "K[Formula:C-50]".to_string()];
        let mut request = fasta_request(scratch.path());
        let (_, modifications, precursors) = request.fasta_mut();
        modifications.fixed = &fixed;
        // Makes the thread that feeds the workers weigh the peptide.
        precursors.mz_range = Some(PrecursorMzRange::new(400.0, 1000.0).unwrap());
        let error = stream_library(&request, Unfinished).unwrap_err();
        assert!(
            matches!(
                error,
                StreamError::Library(LibraryError::Peptide(PeptideError::NegativeAtoms { .. }))
            ),
            "{error:?}"
        );
    }

    #[test]
    fn opposite_mass_deltas_far_above_a_peptide_do_not_fail_the_decoy_check() {
        let target = Peptide::parse("GA[+1000000000000000000]C[-1000000000000000000]DK").unwrap();
        let decoy = Peptide::parse("GDC[-1000000000000000000]A[+1000000000000000000]K").unwrap();
        assert_same_mass(&target, &decoy).unwrap();
    }

    /// A disk that fills up on the last bytes.
    #[test]
    fn a_gzip_library_without_its_footer_is_an_error() {
        struct Disk<'a> {
            size: usize,
            used: &'a Mutex<usize>,
        }

        impl Write for Disk<'_> {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                let mut used = self.used.lock().unwrap();
                if *used + bytes.len() > self.size {
                    return Err(std::io::ErrorKind::StorageFull.into());
                }
                *used += bytes.len();
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        // The result, and the size of the file once everything is dropped.
        let write = |size| {
            let used = Mutex::new(0);
            let disk = Disk { size, used: &used };
            let encoder = flate2::write::GzEncoder::new(disk, flate2::Compression::default());
            let writer = BufWriter::new(FileWriter::Gzip(encoder));
            let mut sink = FileSink::Diann(DiannSink { writer });
            sink.header(&crate::provenance::tests::sample()).unwrap();
            let finished = sink.finish();
            drop(sink);
            (finished, used.into_inner().unwrap())
        };
        let (finished, size) = write(usize::MAX);
        finished.unwrap();
        assert!(matches!(write(size - 1).0, Err(WriteError::Write(_))));
    }

    /// A FASTA identifier is free to contain a semicolon, and DIA-NN's separator is a property of
    /// that one format. Nothing but its writer may assume otherwise.
    #[test]
    fn a_semicolon_in_an_identifier_survives_to_a_sink() {
        let scratch = Scratch::new("semicolon.fasta");
        std::fs::write(scratch.path(), ">weird;name desc\nPEPTIDEMR\n").unwrap();
        let collected = Arc::new(Mutex::new(Collected::default()));
        stream_library(
            &fasta_request(scratch.path()),
            CollectingSink(Arc::clone(&collected)),
        )
        .unwrap();
        assert_eq!(collected.lock().unwrap().proteins, vec!["weird;name"]);
    }

    /// The point of the split: a library reaches a caller's own sink with no file anywhere, and
    /// the two entry points do not drift into producing different libraries.
    #[test]
    fn streaming_and_writing_produce_the_same_library() {
        let fasta = tiny_fasta();
        let collected = Arc::new(Mutex::new(Collected::default()));

        let streamed = stream_library(
            &fasta_request(fasta.path()),
            CollectingSink(Arc::clone(&collected)),
        )
        .unwrap();

        let out = Scratch::new("library.tsv");
        let written = write_library(&fasta_request(fasta.path()), &file(out.path())).unwrap();

        let collected = collected.lock().unwrap();
        assert_eq!(collected.rows.len(), streamed.precursors);
        assert_eq!(collected.rows[0].0, "PEPTIDEMR");
        assert_eq!(collected.rows[0].1, 2);
        assert!(collected.rows[0].2 > 0, "a spectrum with no peaks");
        assert_eq!(
            streamed.fragments,
            collected.rows.iter().map(|row| row.2).sum::<usize>()
        );
        // The sink is told the stream ended, exactly once, or a buffering consumer never commits
        // its last batch.
        assert_eq!(collected.finished, 1);
        assert_eq!(collected.model.as_deref(), Some("builtin:small-v0"));
        // No file, so nothing to say about one.
        assert_eq!(collected.output_present, Some(false));

        assert_eq!(streamed.precursors, written.precursors);
        assert_eq!(streamed.fragments, written.fragments);
        assert_eq!(streamed.peptides, written.peptides);
        let text = std::fs::read_to_string(out.path()).unwrap();
        assert!(text.starts_with("ModifiedPeptide\t"), "{text:.80}");
        assert_eq!(text.lines().count(), 1 + written.fragments);
    }

    /// A run that fails validation must not touch an existing library. `write_library` opens the
    /// output before it can know the settings are usable, so the file is created by a thunk that
    /// only runs once everything else has passed.
    #[test]
    fn a_rejected_run_leaves_the_existing_output_alone() {
        let fasta = tiny_fasta();
        let out = Scratch::new("precious.tsv");
        std::fs::write(out.path(), "EXISTING LIBRARY\n").unwrap();

        let long = format!(">P1\nPEPTIDEMR{}K\n", "A".repeat(80));
        std::fs::write(fasta.path(), long).unwrap();
        let mut unusable = fasta_request(fasta.path());
        unusable.prediction.min_intensity = 5.0;
        let mut too_charged = fasta_request(fasta.path());
        too_charged.fasta_mut().2.max_charge = 12;
        let mut too_long = fasta_request(fasta.path());
        too_long.fasta_mut().0.max_length = 100;
        let refusal = |request| {
            let error = write_library(request, &file(out.path())).unwrap_err();
            let kept = std::fs::read_to_string(out.path()).unwrap();
            assert_eq!(kept, "EXISTING LIBRARY\n");
            match error {
                WriteError::Library(error) => error,
                other => panic!("{other}"),
            }
        };
        assert!(matches!(
            refusal(&unusable),
            LibraryError::Request(RequestError::MinIntensity { .. })
        ));
        assert!(matches!(
            refusal(&too_charged),
            LibraryError::MaxCharge(LimitError::Charge { charge: 12, .. })
        ));
        let LibraryError::LongestPeptide { source, .. } = refusal(&too_long) else {
            panic!("the peptide was not refused")
        };
        assert!(matches!(source, LimitError::Length { residues: 81, .. }));
    }

    /// Unlike a reversal, a shuffle can give two peptides one decoy. `GAAMK` and `GAMAK` leave a
    /// single free order between them, so exactly one of the two may have a decoy.
    #[test]
    fn shuffled_decoys_are_unique_and_shared_by_every_form_and_charge() {
        let fasta = Scratch::holding("anagrams.fasta", ">P1\nGAAMKSEMDLVK\n>P2\nGAMAKSLDMEVK\n");
        let variable = ["M[UNIMOD:35]".to_string()];
        let build = || {
            let mut request = ranged_request(fasta.path(), &variable, None);
            request.decoys = Decoys::Shuffle { seed: 7 };
            request.fasta_mut().0.min_length = 5;
            pairs(&request)
        };
        let rows = build();
        assert_eq!(rows, build());

        let stripped = |proforma: &str| Peptide::parse(proforma).unwrap().sequence;
        let (decoys, targets): (Vec<_>, Vec<_>) = rows.iter().partition(|row| row.2);
        assert_eq!((targets.len(), decoys.len()), (16, 12));
        let mut decoy_of = BTreeMap::new();
        for (proforma, charge, _, group) in decoys {
            let target = targets.iter().find(|row| row.3 == *group).unwrap();
            assert_eq!(target.1, *charge);
            let decoy = stripped(proforma);
            assert!(targets.iter().all(|target| stripped(&target.0) != decoy));
            let shared = decoy_of.entry(stripped(&target.0)).or_insert(decoy.clone());
            assert_eq!(*shared, decoy);
        }
        let distinct: std::collections::HashSet<_> = decoy_of.values().collect();
        assert_eq!((decoy_of.len(), distinct.len()), (3, 3));
    }

    /// A group ID names one precursor pair, so a peptide's modified forms and charge states each
    /// get their own. The fixture is one peptide with an oxidizable methionine at two charges:
    /// four target precursors, four decoys, four pairs.
    #[test]
    fn decoy_groups_are_per_modified_form_and_charge() {
        let fasta = tiny_fasta();
        let collected = Arc::new(Mutex::new(Collected::default()));
        let variable = vec!["M[UNIMOD:35]".to_string()];
        let mut request = fasta_request(fasta.path());
        request.decoys = Decoys::PseudoReverse;
        let (_, modifications, precursors) = request.fasta_mut();
        precursors.max_charge = 3;
        modifications.variable = &variable;
        modifications.max_variable = 1;

        stream_library(&request, CollectingSink(Arc::clone(&collected))).unwrap();

        let pairs = collected.lock().unwrap().pairs.clone();
        assert_eq!(pairs.len(), 8, "{pairs:?}");
        let mut by_id: BTreeMap<usize, Vec<(String, i64, bool)>> = BTreeMap::new();
        for (proforma, charge, decoy, group_id) in pairs {
            let group_id = group_id.expect("decoys are on, so every row carries a group ID");
            by_id
                .entry(group_id)
                .or_default()
                .push((proforma, charge, decoy));
        }
        assert_eq!(by_id.len(), 4, "{by_id:?}");
        for (group_id, mut members) in by_id {
            members.sort();
            assert_eq!(members.len(), 2, "group {group_id}: {members:?}");
            // One target and one decoy compete at the same charge.
            assert_ne!(members[0].2, members[1].2, "group {group_id}: {members:?}");
            assert_eq!(members[0].1, members[1].1, "group {group_id}: {members:?}");
            assert_eq!(
                members[0].0.contains("[UNIMOD:35]"),
                members[1].0.contains("[UNIMOD:35]"),
                "group {group_id} crosses modified forms: {members:?}"
            );
        }
    }

    /// The targets and decoys a build of `tiny_fasta` (PEPTIDEMR, charge 2) writes, sorted.
    fn labelled_build(fixed: &[String], variable: &[String], max_variable: usize) -> Vec<String> {
        let fasta = tiny_fasta();
        let mut request = fasta_request(fasta.path());
        request.decoys = Decoys::PseudoReverse;
        *request.fasta_mut().1 = Modifications {
            fixed,
            variable,
            max_variable,
        };
        let mut rows: Vec<String> = pairs(&request)
            .iter()
            .map(|(proforma, _, decoy, _)| {
                format!("{proforma}{}", if *decoy { " decoy" } else { "" })
            })
            .collect();
        rows.sort();
        rows
    }

    #[test]
    fn a_fixed_label_rule_labels_every_digested_peptide_and_its_decoy() {
        let rows = labelled_build(&["<15N>".to_string()], &[], 0);
        assert_eq!(rows, ["<15N>PEPTIDEMR", "<15N>PMEDITPER decoy"]);
        let rows = labelled_build(&["<13C><15N>".to_string()], &[], 0);
        assert_eq!(rows, ["<13C><15N>PEPTIDEMR", "<13C><15N>PMEDITPER decoy"]);
    }

    /// A variable label emits every form twice, natural and labelled, and spends none of the
    /// variable-modification budget: it is one on/off choice per peptide, not a placement.
    #[test]
    fn a_variable_label_doubles_every_form_without_spending_the_variable_cap() {
        let variable = ["M[UNIMOD:35]".to_string(), "<15N>".to_string()];
        let rows = labelled_build(&[], &variable, 1);
        assert_eq!(
            rows,
            [
                "<15N>PEPTIDEMR",
                "<15N>PEPTIDEM[UNIMOD:35]R",
                "<15N>PMEDITPER decoy",
                "<15N>PM[UNIMOD:35]EDITPER decoy",
                "PEPTIDEMR",
                "PEPTIDEM[UNIMOD:35]R",
                "PMEDITPER decoy",
                "PM[UNIMOD:35]EDITPER decoy",
            ]
        );
        let rows = labelled_build(&[], &variable, 0);
        assert_eq!(
            rows,
            [
                "<15N>PEPTIDEMR",
                "<15N>PMEDITPER decoy",
                "PEPTIDEMR",
                "PMEDITPER decoy",
            ]
        );
    }

    #[test]
    fn label_rules_that_cannot_be_applied_are_refused_before_digesting() {
        let strings = |rules: &[&str]| rules.iter().map(ToString::to_string).collect::<Vec<_>>();
        // A mass-only delta has no atoms for the label to count.
        let error = library_rules(&strings(&["<15N>"]), &strings(&["M[+15.994915]"]))
            .err()
            .expect("label over a mass-only delta");
        assert!(
            matches!(&error, RuleError::LabelOnModification { label, .. } if label == "<15N>"),
            "{error}"
        );
        // A label is fixed or variable, not both; and a variable label is given once.
        assert!(library_rules(&strings(&["<15N>"]), &strings(&["<15N>"])).is_err());
        assert!(library_rules(&strings(&["<15N>"]), &strings(&["<13C><15N>"])).is_err());
        assert!(library_rules(&[], &strings(&["<15N>", "<15N>"])).is_err());
        assert!(library_rules(&strings(&["<2H>"]), &[]).is_err());
        // Fixed labels from several rules apply together; each variable rule is one more state.
        let rules =
            library_rules(&strings(&["<13C>", "<15N>"]), &strings(&["<D>", "<18O>"])).unwrap();
        let states: Vec<String> = rules.label_states.iter().map(|s| s.render()).collect();
        assert_eq!(states, ["<13C><15N>", "<13C><15N><D>", "<13C><15N><18O>"]);
    }

    /// The fixture the range tests share: one peptide, PEPTIDEMR, oxidized or not, at charges 2
    /// and 3, with decoys. Monoisotopic m/z is about 544 and 552 at charge 2, 363 and 369 at 3.
    fn ranged_request<'a>(
        fasta: &'a Path,
        variable: &'a [String],
        range: Option<PrecursorMzRange>,
    ) -> LibraryRequest<'a> {
        let mut request = fasta_request(fasta);
        request.decoys = Decoys::PseudoReverse;
        let (_, modifications, precursors) = request.fasta_mut();
        precursors.max_charge = 3;
        precursors.mz_range = range;
        modifications.variable = variable;
        modifications.max_variable = 1;
        request
    }

    /// An unset range is today's library. A range wide enough to keep everything walks the
    /// filtered path through the producer and has to land on the same bytes, decoy groups
    /// included, or the filter is changing something besides which precursors exist.
    #[test]
    fn a_range_that_keeps_everything_writes_the_unfiltered_library() {
        let fasta = tiny_fasta();
        let variable = vec!["M[UNIMOD:35]".to_string()];
        let write = |range: Option<PrecursorMzRange>, name: &str| {
            let out = Scratch::new(name);
            let request = ranged_request(fasta.path(), &variable, range);
            let stats = write_library(&request, &file(out.path())).unwrap();
            (std::fs::read(out.path()).unwrap(), stats)
        };
        let (unset, unset_stats) = write(None, "unset.tsv");
        let everything = PrecursorMzRange::new(1.0, 1.0e6).unwrap();
        let (wide, wide_stats) = write(Some(everything), "wide.tsv");
        assert_eq!(unset_stats.precursors, 8);
        assert_eq!(unset_stats.precursors_outside_mz_range, 0);
        assert_eq!(wide_stats.precursors_outside_mz_range, 0);
        assert!(unset == wide, "an all-inclusive range changed the library");
    }

    /// Charge 3 of either form falls below 400, so neither it nor its decoy is predicted; charge
    /// 2 of both forms stays, each still paired with its decoy under one group ID.
    #[test]
    fn a_range_drops_out_of_range_precursors_and_their_decoys() {
        let fasta = tiny_fasta();
        let variable = vec!["M[UNIMOD:35]".to_string()];
        let collected = Arc::new(Mutex::new(Collected::default()));
        let range = PrecursorMzRange::new(400.0, 1000.0).unwrap();
        let request = ranged_request(fasta.path(), &variable, Some(range));

        let stats = stream_library(&request, CollectingSink(Arc::clone(&collected))).unwrap();

        let pairs = collected.lock().unwrap().pairs.clone();
        assert_eq!(stats.precursors, 4, "{pairs:?}");
        assert_eq!(stats.decoys, 2, "{pairs:?}");
        assert_eq!(stats.precursors_outside_mz_range, 4);
        assert!(pairs.iter().all(|pair| pair.1 == 2), "{pairs:?}");
        let mut by_id: BTreeMap<usize, Vec<bool>> = BTreeMap::new();
        for (_, _, decoy, group_id) in pairs {
            by_id.entry(group_id.unwrap()).or_default().push(decoy);
        }
        assert_eq!(by_id.len(), 2, "{by_id:?}");
        for (group_id, mut members) in by_id {
            members.sort_unstable();
            assert_eq!(members, vec![false, true], "group {group_id}");
        }
    }

    /// The range is decided per modified form, not per peptide: at charge 3 the oxidized form
    /// sits above 365 and the unmodified one below, so only the oxidized form and its decoy stay.
    #[test]
    fn a_range_decides_each_modified_form_on_its_own_mass() {
        let fasta = tiny_fasta();
        let variable = vec!["M[UNIMOD:35]".to_string()];
        let collected = Arc::new(Mutex::new(Collected::default()));
        let range = PrecursorMzRange::new(365.0, 1000.0).unwrap();
        let request = ranged_request(fasta.path(), &variable, Some(range));

        stream_library(&request, CollectingSink(Arc::clone(&collected))).unwrap();

        let pairs = collected.lock().unwrap().pairs.clone();
        let charge_3: Vec<_> = pairs.iter().filter(|pair| pair.1 == 3).collect();
        assert_eq!(charge_3.len(), 2, "{pairs:?}");
        assert!(
            charge_3.iter().all(|pair| pair.0.contains("UNIMOD:35")),
            "{pairs:?}"
        );
        assert_eq!(
            charge_3.iter().filter(|pair| pair.2).count(),
            1,
            "{pairs:?}"
        );
    }

    /// The range is a setting: it reaches the mzSpecLib header and the sidecar, and a check
    /// against the same options finds the library it describes.
    #[test]
    fn the_range_round_trips_through_the_provenance() {
        let fasta = tiny_fasta();
        let variable = vec!["M[UNIMOD:35]".to_string()];
        let range = PrecursorMzRange::new(400.0, 1000.0).unwrap();
        let request = |range| ranged_request(fasta.path(), &variable, range);
        let out = Scratch::new("ranged.mzspeclib.txt");
        let sidecar = Scratch::new("ranged.config.json");
        write_library(&request(None), &file(out.path())).unwrap();
        // An unfiltered library has no key for the range at all.
        let unfiltered = std::fs::read_to_string(out.path()).unwrap();
        assert!(!unfiltered.contains("precursor_mz_range"));

        let with_sidecar = LibraryFile {
            config_out: Some(sidecar.path()),
            ..file(out.path())
        };
        write_library(&request(Some(range)), &with_sidecar).unwrap();
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(sidecar.path()).unwrap()).unwrap();
        let recorded = &json["digestion"]["precursor_mz_range"];
        assert_eq!(recorded["mz_min"], 400.0);
        assert_eq!(recorded["mz_max"], 1000.0);
        let header = std::fs::read_to_string(out.path()).unwrap();
        assert!(header.contains("digestion.precursor_mz_range.mz_min"));

        assert_eq!(
            crate::check_library(out.path(), None, &request(Some(range))).unwrap(),
            crate::LibraryCheck::Same
        );
        match crate::check_library(out.path(), None, &request(None)).unwrap() {
            crate::LibraryCheck::Different(differences) => assert_eq!(differences.len(), 2),
            other @ (crate::LibraryCheck::Same | crate::LibraryCheck::Unknown) => {
                panic!("{other:?}")
            }
        }
    }

    #[test]
    fn modifications_land_on_the_sites_they_target() {
        let rules = library_rules(&["C[UNIMOD:4]".into()], &["M[UNIMOD:35]".into()]).unwrap();
        let forms = modified_forms("ACDM", &rules, 1).unwrap();
        assert_eq!(forms[1].modified_sequence(), "AC[UNIMOD:4]DM[UNIMOD:35]");
        assert_eq!(
            crate::diann::modified_peptide(&forms[1]),
            "AC(UniMod:4)DM(UniMod:35)"
        );
        assert_eq!(forms[1].mods[1].0, Site::Residue(3));
    }

    #[test]
    fn enumerates_cyspat_phospho_and_oxidation_with_one_global_cap() {
        let variable = ["C[UNIMOD:2057]", "STY[UNIMOD:21]", "M[UNIMOD:35]"].map(String::from);
        let rules = library_rules(&[], &variable).unwrap();
        let forms = modified_forms("ACSM", &rules, 3).unwrap();
        // Three independently eligible sites -> C(3,0)+C(3,1)+C(3,2)+C(3,3).
        assert_eq!(forms.len(), 8);
        assert!(forms.iter().any(
            |peptide| peptide.modified_sequence() == "AC[UNIMOD:2057]S[UNIMOD:21]M[UNIMOD:35]"
        ));
    }

    #[test]
    fn overlapping_fixed_and_variable_targets_are_detectable() {
        let fixed = parse_modification_rule("C[UNIMOD:4]").unwrap();
        let variable = parse_modification_rule("C[UNIMOD:2057]").unwrap();
        assert!(target_overlap(&fixed.target, &variable.target));
    }

    #[test]
    fn output_suffix_picks_the_format_through_compression() {
        for path in ["lib.mzspeclib.txt", "lib.mzspeclib.txt.gz", "lib.mzspeclib"] {
            assert_eq!(
                output_spelling(Path::new(path)).0,
                LibraryFormat::MzSpecLib,
                "{path}"
            );
        }
        for path in ["lib.tsv", "lib.tsv.gz", "lib", "mzspeclib.tsv"] {
            assert_eq!(
                output_spelling(Path::new(path)).0,
                LibraryFormat::DiannTsv,
                "{path}"
            );
        }
    }

    /// Format and compression are one answer about one suffix. They used to be two, and disagreed
    /// on `.gz`, where `Path::extension` reads a leading dot as the stem and reports none.
    #[test]
    fn compression_is_decided_by_the_same_read_as_the_format() {
        for path in ["lib.tsv.gz", "lib.mzspeclib.txt.gz", ".gz"] {
            assert!(output_spelling(Path::new(path)).1, "{path}");
        }
        for path in ["lib.tsv", "lib.mzspeclib.txt", "lib.gzip"] {
            assert!(!output_spelling(Path::new(path)).1, "{path}");
        }
    }

    #[test]
    fn ccs_conversion_matches_alphabase_formula() {
        let mobility = ccs_to_bruker_mobility(400.0, 2, 500.0);
        assert!((mobility - 0.985056867).abs() < 1e-8, "{mobility}");
    }
}
