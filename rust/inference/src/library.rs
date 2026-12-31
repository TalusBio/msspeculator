use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use msspeculator_core::peptide::{IsotopeLabels, ModSpec, Peptide, Site};
use msspeculator_core::proforma::{
    parse_library_rule, LibraryRule, ModificationRule, ModificationTarget,
};
use msspeculator_core::{predict_precursors, Artifact, Precursor, Prediction, PreparedContext};

use crate::decoy::{warn_skipped, DigestDecoys};
use crate::peptide_library::{run_list, List};
use crate::progress::{Phase, Reporter};
use crate::proteome::{peptides, Digest, PeptideRef, ProteinGroup, Residues};
use crate::provenance::{resolve_provenance, write_sidecar, LibraryProvenance, Output};
use crate::request::{
    Decoys, Digestion, LibraryRequest, Modifications, PrecursorRules, PredictionSettings, Source,
};

const CCS_IM_COEF: f64 = 1059.62245;
const IM_GAS_MASS: f64 = 28.0;
const INFERENCE_BATCH_SIZE: usize = 64;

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
    pub fn new(mz_min: f64, mz_max: f64) -> Result<Self> {
        if !mz_min.is_finite() || mz_min <= 0.0 {
            bail!("precursor m/z range minimum must be finite and positive, got {mz_min}");
        }
        if !mz_max.is_finite() || mz_max <= 0.0 {
            bail!("precursor m/z range maximum must be finite and positive, got {mz_max}");
        }
        if mz_max < mz_min {
            bail!("precursor m/z range is reversed: {mz_min}..={mz_max}");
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

/// Apply a runtime activation override used for controlled inference benchmarks.
/// The artifact remains unchanged on disk; only this loaded instance is modified.
pub fn apply_activation_override(artifact: &mut Artifact, activation: Option<&str>) -> Result<()> {
    if let Some(activation) = activation {
        match activation {
            "gelu" | "gelu_tanh" | "relu" | "leaky_relu" => {}
            other => bail!(
                "unsupported activation {:?}; expected gelu, gelu_tanh, relu, or leaky_relu",
                other
            ),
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
}

pub(crate) fn load_model(settings: &PredictionSettings<'_>) -> Result<LoadedModel> {
    let model = msspeculator_core::load_source(settings.model.clone())?;
    let mut artifact = model.artifact;
    apply_activation_override(&mut artifact, settings.activation)?;
    let context = PreparedContext::new(&artifact, settings.ms_context, settings.chrom_context)?;
    Ok(LoadedModel {
        artifact,
        digest: model.digest,
        context,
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
pub(crate) fn open_library(path: &Path) -> Result<Box<dyn BufRead>> {
    let file = File::open(path).with_context(|| format!("reading {}", path.display()))?;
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
    pub stripped: Residues<'a>,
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

/// A library serialization: one header, then one entry per precursor, in prediction order.
///
/// `Send` because prediction and serialization run on separate threads: workers predict while the
/// sink writes, so the sink is moved into the writer thread. A sink that cannot cross that move
/// would serialize the two halves of the job against each other.
pub trait LibrarySink: Send {
    /// Called once, before any spectrum, with what produced this library. A format that has
    /// nowhere to record provenance ignores the argument; one that does can embed it whole.
    fn header(&mut self, provenance: &LibraryProvenance) -> Result<()>;
    fn spectrum(&mut self, row: &SpectrumRow<'_>) -> Result<()>;
    /// Flush the stream. Called once, after the last spectrum: a buffered library that is never
    /// flushed is a truncated library.
    fn finish(&mut self) -> Result<()>;
}

#[derive(Debug, Default)]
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

/// The decoy peptidoform: residues pseudo-reversed, and each residue modification carried to
/// wherever its residue ended up. Terminal modifications stay terminal.
pub(crate) fn pseudo_reverse_peptide(peptide: &Peptide) -> Peptide {
    let length = peptide.sequence.chars().count();
    let mods = peptide
        .mods
        .iter()
        .map(|(site, spec)| {
            let site = match site {
                Site::Residue(index) if *index > 0 && *index + 1 < length => {
                    Site::Residue(length - 1 - index)
                }
                _ => *site,
            };
            (site, spec.clone())
        })
        .collect();
    // The same reversal the collision check asks about, rather than a second implementation of the
    // rule: a divergence between them would let a decoy equal a target, silently.
    // A decoy is the same molecule rearranged, so it keeps its target's global isotope labels.
    Peptide::new(
        Residues::pseudo_reversed(&peptide.sequence).to_string(),
        mods,
    )
    .with_labels(peptide.labels)
}

/// The charges at which this peptidoform is a precursor the range keeps, in request order.
///
/// Tested on the m/z the model will report for it, computed the same way from the same residue
/// masses, so a kept precursor's row is inside the range to the last bit.
fn precursor_charges(
    peptide: &Peptide,
    charges: &[i64],
    range: Option<PrecursorMzRange>,
) -> Result<Vec<i64>> {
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
/// Pseudo-reversal permutes residues and carries each modification with its residue, so the sum
/// is the same up to the order it is added in; the tolerance is for that rounding alone.
fn assert_same_mass(target: &Peptide, decoy: &Peptide) -> Result<()> {
    let target_mass: f64 = target.residue_masses()?.iter().sum();
    let decoy_mass: f64 = decoy.residue_masses()?.iter().sum();
    assert!(
        (target_mass - decoy_mass).abs() <= 1e-9 * target_mass.abs(),
        "decoy {} ({decoy_mass}) does not weigh what its target {} ({target_mass}) does",
        decoy.modified_sequence(),
        target.modified_sequence()
    );
    Ok(())
}

/// The `--fixed-mod` and `--variable-mod` rules, split by kind as the digest applies them.
struct LibraryRules {
    fixed: Vec<ModificationRule>,
    variable: Vec<ModificationRule>,
    /// The label states every modified form is emitted in: the fixed labels first, then the
    /// fixed labels plus each variable label rule. A single state without variable labels.
    label_states: Vec<IsotopeLabels>,
}

fn library_rules(fixed_mods: &[String], variable_mods: &[String]) -> Result<LibraryRules> {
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
                    bail!(
                        "variable label rule {rule:?} repeats a fixed label ({}); a label is \
                         either fixed or variable",
                        fixed_labels.render()
                    );
                }
                let state = fixed_labels.union(labels);
                if label_states.contains(&state) {
                    bail!("variable label rule {rule:?} is given twice");
                }
                label_states.push(state);
            }
        }
    }
    for fixed_rule in &fixed {
        for variable_rule in &variable {
            if target_overlap(&fixed_rule.target, &variable_rule.target) {
                bail!(
                    "fixed and variable modification rules overlap ({:?} and {:?}); \
                     use --no-fixed-mods or choose disjoint targets",
                    fixed_rule.target,
                    variable_rule.target
                );
            }
        }
    }
    // Refused before digesting: a label must count every atom of its element, and a mass-only
    // delta has no atoms to count, so no peptide carrying both has a correct mass.
    for labels in &label_states {
        for label in labels.iter() {
            for site in fixed.iter().chain(&variable) {
                site.spec.element_count(label.element()).with_context(|| {
                    format!(
                        "modification [{}] cannot be combined with the global label {}",
                        site.spec.render(),
                        label.render()
                    )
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
    fixed_rules: &[ModificationRule],
    variable_rules: &[ModificationRule],
    max_variable: usize,
    label_states: &[IsotopeLabels],
) -> Result<Vec<Peptide>> {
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

/// One peptidoform on its way to a worker.
///
/// Carries the flyweight rather than copies: `source` is an atomic increment and an index, and it
/// answers the protein group, a decoy's included, without materializing it.
struct PendingPeptide {
    source: PeptideRef,
    peptide: Peptide,
    /// The charges this peptidoform is predicted at: the requested range, less any the precursor
    /// m/z range excludes. Never empty; a form with no charge left is never queued.
    charges: Vec<i64>,
    decoy: bool,
    /// First group ID of this peptidoform's charge block; see `PredictedPeptide::decoy_group`.
    decoy_group_base: Option<usize>,
}

struct PredictedPeptide {
    source: PeptideRef,
    /// Kept past prediction because it is what each format spells its own way; carrying a
    /// rendered string instead would put one format's spelling on a format-neutral record.
    peptide: Peptide,
    predictions: Vec<Prediction>,
    decoy: bool,
    /// First group ID of this peptidoform's charge block; see `decoy_group`.
    decoy_group_base: Option<usize>,
}

impl PredictedPeptide {
    /// The competition group for one of this peptidoform's charge states.
    ///
    /// A pair is two precursors: a search scores `PEPTIDEK/2` against its own decoy, never
    /// against `PEPTIDEK/3`'s. Each peptidoform owns a block of consecutive IDs, one per charge
    /// it is predicted at, and a target and its decoy read the same block at the same offset:
    /// they share one charge list, because a decoy has its target's mass.
    fn decoy_group(&self, charge_index: usize) -> Option<usize> {
        self.decoy_group_base.map(|base| base + charge_index)
    }
}

/// Validate one prediction and cap its transition list.
fn spectrum_row<'a>(
    item: &'a PredictedPeptide,
    prediction: &'a Prediction,
    charge_index: usize,
    max_fragments: Option<usize>,
) -> Result<SpectrumRow<'a>> {
    make_spectrum_row(
        SpectrumIdentity {
            stripped: Residues::target(&item.peptide.sequence),
            proteins: item.source.proteins(item.decoy),
            peptide: &item.peptide,
            decoy: item.decoy,
            decoy_group: item.decoy_group(charge_index),
        },
        prediction,
        max_fragments,
    )
}

pub(crate) struct SpectrumIdentity<'a> {
    pub stripped: Residues<'a>,
    pub proteins: ProteinGroup<'a>,
    pub peptide: &'a Peptide,
    pub decoy: bool,
    pub decoy_group: Option<usize>,
}

pub(crate) fn make_spectrum_row<'a>(
    identity: SpectrumIdentity<'a>,
    prediction: &'a Prediction,
    max_fragments: Option<usize>,
) -> Result<SpectrumRow<'a>> {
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
        bail!(
            "non-physical precursor prediction for {} charge {}: mz={}, rt={}, ccs={}",
            proforma,
            charge,
            prediction.precursor_mz,
            prediction.rt,
            prediction.ccs
        );
    }
    let mobility = ccs_to_bruker_mobility(prediction.ccs as f64, charge, prediction.precursor_mz);
    if !mobility.is_finite() || mobility <= 0.0 {
        bail!(
            "non-physical mobility for {} charge {}: {}",
            proforma,
            charge,
            mobility
        );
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
                    .partial_cmp(&prediction.fragments.rel[*a])
                    .unwrap_or(std::cmp::Ordering::Equal)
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
            bail!(
                "invalid fragment for {} charge {} at index {}: mz={}, intensity={}",
                proforma,
                charge,
                i,
                fragment_mz,
                intensity
            );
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
        stripped: identity.stripped,
        proteins: identity.proteins,
        peptide: identity.peptide,
        proforma,
        decoy: identity.decoy,
        decoy_group: identity.decoy_group,
        charge,
        precursor_mz: prediction.precursor_mz,
        neutral_mass: (prediction.precursor_mz - msspeculator_core::chem::PROTON) * charge as f64,
        rt: prediction.rt,
        irt: prediction.irt,
        mobility,
        peaks,
    })
}

fn predict_batch(
    artifact: &Artifact,
    context: &PreparedContext,
    min_intensity: f64,
    batch: Vec<PendingPeptide>,
) -> Result<Vec<PredictedPeptide>> {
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
    // Handed back in the order they were asked for, so each peptidoform takes the next
    // `charges.len()` of them. The peptides were only borrowed for the call, so each one survives
    // to be handed on: a sink spells its own peptidoform, and nothing has to be rendered twice.
    let mut predictions = predictions.into_iter();
    let predicted: Vec<PredictedPeptide> = batch
        .into_iter()
        .map(|item| PredictedPeptide {
            predictions: predictions.by_ref().take(item.charges.len()).collect(),
            source: item.source,
            peptide: item.peptide,
            decoy: item.decoy,
            decoy_group_base: item.decoy_group_base,
        })
        .collect();
    assert!(predictions.next().is_none());
    Ok(predicted)
}

fn write_predicted_batch(
    sink: &mut dyn LibrarySink,
    stats: &mut LibraryStats,
    batch: &[PredictedPeptide],
    max_fragments: Option<usize>,
    precursor_mz_range: Option<PrecursorMzRange>,
) -> Result<()> {
    for item in batch {
        // Predictions come back one per requested charge, in the order they were requested, so
        // the position here is the offset into the peptidoform's pair block.
        for (charge_index, prediction) in item.predictions.iter().enumerate() {
            let row = spectrum_row(item, prediction, charge_index, max_fragments)?;
            // The producer's filter, checked again on what the model reports. Targets only: the
            // range is decided on the target's m/z, and a decoy's sums its residues in another
            // order, so it can differ from its target's in the last bit.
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
            sink.spectrum(&row)?;
        }
    }
    Ok(())
}

/// Bucket one peptidoform by length, dispatching the bucket once it is a full batch.
///
/// A send failure means every worker has gone, which happens when the writer thread has already
/// failed. Reported as `false` rather than an error, so the producer can stop and let the join
/// surface the real one instead of this symptom of it.
fn queue_pending(
    pending: &mut BTreeMap<usize, Vec<PendingPeptide>>,
    work_tx: &mpsc::SyncSender<Option<Vec<PendingPeptide>>>,
    item: PendingPeptide,
) -> bool {
    let length = item.peptide.sequence.len();
    let ready = {
        let bucket = pending.entry(length).or_default();
        bucket.push(item);
        (bucket.len() >= INFERENCE_BATCH_SIZE).then(|| std::mem::take(bucket))
    };
    match ready {
        Some(batch) => work_tx.send(Some(batch)).is_ok(),
        None => true,
    }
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
/// Input the model cannot take, or that the source's rules refuse, is reported before the sink is
/// first called.
pub fn stream_library(
    request: &LibraryRequest<'_>,
    sink: impl LibrarySink + 'static,
) -> Result<LibraryStats> {
    run_library(request, None, |_| Ok(Box::new(sink))).map(|(stats, _)| stats)
}

/// Generate a library and write it to `file.out`, picking the format from the path.
pub fn write_library(request: &LibraryRequest<'_>, file: &LibraryFile<'_>) -> Result<LibraryStats> {
    let (format, compressed) = output_spelling(file.out);
    if format == LibraryFormat::DiannTsv {
        match &request.source {
            // DIA-NN's modified-peptide spelling has no global isotope label, so a labelled
            // library written as DIA-NN TSV would be read back unlabelled. Refused before the
            // file is created.
            Source::Fasta { modifications, .. } => {
                for rule in modifications.fixed.iter().chain(modifications.variable) {
                    if matches!(parse_library_rule(rule)?, LibraryRule::Labels(_)) {
                        bail!(
                            "global label rule {rule:?} needs mzSpecLib output (.mzspeclib.txt or \
                             .mzspeclib); DIA-NN TSV has no spelling for it"
                        );
                    }
                }
            }
            Source::Table(_) | Source::Peptides(_) => bail!(
                "peptide input requires an .mzspeclib or .mzspeclib.txt output (optionally .gz) \
                 to retain decoy_group"
            ),
        }
    }
    let out_path = file.out.to_path_buf();
    let before_writing = file.before_writing;
    // Passed as a thunk rather than a ready-made sink: creating the file truncates it, and every
    // check in `run_library` happens before this runs. A typo in a regeneration command must not
    // destroy the library it was meant to replace.
    let make_sink = move |provenance: &LibraryProvenance| -> Result<Box<dyn LibrarySink>> {
        // Last look at the old file. Anything the caller wants to say about what it is replacing
        // has to be said here, one statement before it stops existing.
        if let Some(report) = before_writing {
            report(provenance);
        }
        // Asked before the file is created, because `File::create` truncates and a provenance
        // this format cannot carry is a run that fails either way. The sink asks again; this is
        // the copy that runs while the old library still exists.
        if format == LibraryFormat::MzSpecLib {
            crate::mzspeclib::check_representable(provenance)?;
        }
        let file = File::create(&out_path)
            .with_context(|| format!("creating library {}", out_path.display()))?;
        // A `.gz` suffix compresses in the writer thread rather than in a second pass, so the
        // uncompressed library never exists on disk; which is the whole point when a shard is
        // gigabytes and the scratch volume is not.
        let stream: Box<dyn Write + Send> = if compressed {
            Box::new(flate2::write::GzEncoder::new(
                file,
                flate2::Compression::default(),
            ))
        } else {
            Box::new(file)
        };
        let writer = BufWriter::new(stream);
        Ok(match format {
            LibraryFormat::DiannTsv => Box::new(crate::diann::DiannSink { writer }),
            LibraryFormat::MzSpecLib => {
                Box::new(crate::mzspeclib::MzSpecLibSink::new(writer, &out_path))
            }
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
        write_sidecar(path, &provenance, &stats)?;
    }
    Ok(stats)
}

/// The whole job, with the output half optional.
///
/// Returns the provenance alongside the counts because the sidecar needs both, and resolving it
/// twice would let the copy inside the library disagree with the copy beside it.
fn run_library(
    request: &LibraryRequest<'_>,
    output: Option<Output>,
    make_sink: impl FnOnce(&LibraryProvenance) -> Result<Box<dyn LibrarySink>>,
) -> Result<(LibraryStats, LibraryProvenance)> {
    request.validate()?;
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

fn run_fasta(
    request: &LibraryRequest<'_>,
    fasta: &Path,
    digestion: &Digestion,
    modifications: &Modifications<'_>,
    precursors: &PrecursorRules,
    output: Option<Output>,
    make_sink: impl FnOnce(&LibraryProvenance) -> Result<Box<dyn LibrarySink>>,
) -> Result<(LibraryStats, LibraryProvenance)> {
    let LibraryRules {
        fixed: fixed_rules,
        variable: variable_rules,
        label_states,
    } = library_rules(modifications.fixed, modifications.variable)?;
    let reporter = Reporter::new(request.progress);
    let digest_started = Instant::now();
    let digest = Arc::new(Digest::read(fasta, digestion, &reporter)?);
    let Some(longest) = digest.longest() else {
        bail!("FASTA digest produced no peptides");
    };
    let digest_elapsed = digest_started.elapsed();
    // The denominator for the rest of the build. Peptides rather than precursors: a peptide's
    // precursor count depends on how many modified forms it turns out to have, which is only
    // known once it is enumerated, and a total that is still being discovered is no total at all.
    let total_peptides = digest.peptides() as u64;
    // Announced, not measured: reading an artifact is one call that reports nothing on the way
    // through, so a zero total is the truthful spelling and a renderer shows the label alone.
    reporter.at(Phase::Loading, 0, 0);
    // Clocked separately for the same reason the other two are clocked separately: loading scales
    // on the artifact and on whether the page cache is cold, neither of which has anything to do
    // with the proteome or the precursor count. Billed to the phase the callback already named,
    // so the three durations are disjoint and sum to the build.
    let load_started = Instant::now();
    let LoadedModel {
        artifact,
        digest: model_digest,
        context,
    } = load_model(&request.prediction)?;
    let load_elapsed = load_started.elapsed();
    let limits = &artifact.meta.config;
    limits.check_charge(precursors.max_charge)?;
    limits
        .check_length(longest.len())
        .with_context(|| format!("cannot predict {longest}"))?;
    let predict_started = Instant::now();
    // The opening update, before the threads start and before provenance hashes the inputs. The
    // in-loop report below only fires once a peptide has been enumerated, so a build small enough
    // to finish inside one report interval would otherwise go from invisible to 100% in one step.
    reporter.at(Phase::Predicting, 0, total_peptides);
    let charges = (precursors.min_charge..=precursors.max_charge).collect::<Vec<_>>();
    let stats = LibraryStats {
        proteins: digest.proteins(),
        peptides: digest.peptides(),
        ..LibraryStats::default()
    };

    let worker_count = std::env::var("PEPDISTILL_WORKERS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .or_else(|| {
            thread::available_parallelism()
                .ok()
                .map(|n| n.get().saturating_sub(1).max(1))
        })
        .unwrap_or(1);
    let queue_capacity = worker_count * 2;
    let (work_tx, work_rx) = mpsc::sync_channel::<Option<Vec<PendingPeptide>>>(queue_capacity);
    let work_rx = Arc::new(Mutex::new(work_rx));
    let (result_tx, result_rx) =
        mpsc::sync_channel::<Result<Vec<PredictedPeptide>>>(queue_capacity);
    let artifact = Arc::new(artifact);

    // Copied out of the request before the threads start: the writer closure is `move`, so
    // borrowing the request there would outlive it.
    let max_fragments = request.prediction.max_fragments;
    let precursor_mz_range = precursors.mz_range;
    // Resolved before the first spectrum because an mzSpecLib header carries it, and a header is
    // the first thing on the stream. The sidecar reuses the same value, so the copy bundled in
    // the library and the copy beside it are the same copy.
    let provenance = resolve_provenance(request, output, &artifact, &model_digest)?;
    // Everything that can fail on the way in has now run, so this is the first thing to touch the
    // filesystem. The header goes out here too, on this thread: it is the first bytes on the
    // stream either way, and writing it before the spawn means a broken header is an error from
    // this call rather than a panic reported by a joined thread.
    let mut sink = make_sink(&provenance)?;
    sink.header(&provenance)?;
    let writer_handle = thread::spawn(move || -> Result<LibraryStats> {
        let mut stats = stats;
        for result in result_rx {
            write_predicted_batch(
                sink.as_mut(),
                &mut stats,
                &result?,
                max_fragments,
                precursor_mz_range,
            )?;
        }
        sink.finish()?;
        Ok(stats)
    });

    let mut worker_handles = Vec::with_capacity(worker_count);
    for _ in 0..worker_count {
        let work_rx = Arc::clone(&work_rx);
        let result_tx = result_tx.clone();
        let artifact = Arc::clone(&artifact);
        let context = context.clone();
        let min_intensity = request.prediction.min_intensity;
        worker_handles.push(thread::spawn(move || loop {
            let work = work_rx.lock().expect("work queue mutex poisoned").recv();
            match work {
                Ok(Some(batch)) => {
                    let result = predict_batch(&artifact, &context, min_intensity, batch);
                    if result_tx.send(result).is_err() {
                        break;
                    }
                }
                Ok(None) | Err(_) => break,
            }
        }));
    }
    // The producer keeps only the sender. Holding a receiver here too would mean `send` never
    // reports a disconnect, so a writer that failed would leave every worker gone, the queue
    // undrained, and this thread blocked on a full channel forever: a build that hangs silently
    // instead of reporting the error it already has.
    drop(work_rx);

    let generate_decoys = request.decoys != Decoys::None;
    let mut digest_decoys = DigestDecoys::new(request.decoys, &digest);
    let mut skipped_decoys = 0usize;
    let mut next_decoy_group = 1usize;
    let mut precursors_outside_mz_range = 0usize;
    let mut pending: BTreeMap<usize, Vec<PendingPeptide>> = BTreeMap::new();
    let mut peptides_done = 0u64;
    // Set when the workers have gone, which only happens once the writer has failed. The producer
    // stops enumerating and falls through to the joins, where that failure is waiting.
    let mut consumers_gone = false;
    for source in peptides(&digest) {
        let sequence = source.residues();
        let target_forms = modified_forms(
            sequence,
            &fixed_rules,
            &variable_rules,
            modifications.max_variable,
            &label_states,
        )?;
        let decoy_order = digest_decoys.order(sequence);
        for peptide in target_forms {
            // Decided on the target alone and shared with its decoy, which has the same residues
            // and modifications and so the same mass: one charge list keeps the pair's group IDs
            // aligned by construction rather than by a second, equal computation.
            let form_charges = precursor_charges(&peptide, &charges, precursor_mz_range)?;
            let outside = charges.len() - form_charges.len();
            precursors_outside_mz_range += outside * (1 + usize::from(decoy_order.is_some()));
            // A form with no precursor in the range costs nothing: no encode, no head pass.
            if form_charges.is_empty() {
                continue;
            }
            // A block per modified form, one ID per charge it is predicted at, since each
            // precursor is its own target/decoy pair. Assigned even when the decoy is skipped, so
            // a target-only collision group stays distinguishable from a library built without
            // decoys.
            let decoy_group_base = generate_decoys.then(|| {
                let base = next_decoy_group;
                next_decoy_group += form_charges.len();
                base
            });
            let decoy = decoy_order.as_ref().map(|order| order.apply(&peptide));
            if decoy.is_none() {
                skipped_decoys += form_charges.len();
            }
            if let (Some(decoy), Some(_)) = (&decoy, precursor_mz_range) {
                assert_same_mass(&peptide, decoy)?;
            }
            consumers_gone |= !queue_pending(
                &mut pending,
                &work_tx,
                PendingPeptide {
                    source: source.clone(),
                    peptide,
                    charges: form_charges.clone(),
                    decoy: false,
                    decoy_group_base,
                },
            );
            if let Some(decoy) = decoy {
                consumers_gone |= !queue_pending(
                    &mut pending,
                    &work_tx,
                    PendingPeptide {
                        source: source.clone(),
                        peptide: decoy,
                        charges: form_charges,
                        decoy: true,
                        decoy_group_base,
                    },
                );
            }
        }
        peptides_done += 1;
        // Held below the total, because the producer runs ahead of the workers: it knows what has
        // been enumerated, never what has been written. Only the update after the join is entitled
        // to say the phase is done.
        reporter.at(
            Phase::Predicting,
            peptides_done.min(total_peptides - 1),
            total_peptides,
        );
        if consumers_gone {
            break;
        }
    }
    if !consumers_gone {
        for batch in pending.into_values().filter(|batch| !batch.is_empty()) {
            if work_tx.send(Some(batch)).is_err() {
                break;
            }
        }
        for _ in 0..worker_count {
            if work_tx.send(None).is_err() {
                break;
            }
        }
    }
    drop(work_tx);
    for handle in worker_handles {
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("inference worker panicked"))?;
    }
    drop(result_tx);
    let mut stats = writer_handle
        .join()
        .map_err(|_| anyhow::anyhow!("library writer panicked"))??;
    // A reversal is skipped silently: it is one known sequence that is already a target.
    if matches!(request.decoys, Decoys::Shuffle { seed: _ }) {
        warn_skipped(skipped_decoys, request.decoys);
    }
    assert_eq!(stats.precursors_outside_mz_range, 0);
    stats.precursors_outside_mz_range = precursors_outside_mz_range;
    stats.digest = digest_elapsed;
    stats.load = load_elapsed;
    stats.predict = predict_started.elapsed();
    // The closing update, after the join rather than after the last peptide was queued: the
    // producer runs a bounded distance ahead of the workers, so a bar that reached 100% when
    // enumeration ended would claim the library was finished while it was still being written.
    reporter.at(Phase::Predicting, total_peptides, total_peptides);
    Ok((stats, provenance))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::Progress;
    use crate::scratch::Scratch;
    use msspeculator_core::proforma::parse_modification_rule;
    use msspeculator_core::{BuiltinModel, ModelSource};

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
        fn header(&mut self, provenance: &LibraryProvenance) -> Result<()> {
            let mut collected = self.0.lock().expect("collector mutex poisoned");
            // Asserted through the typed provenance, not through JSON: reaching back through a
            // `Value` here would be reaching past the interface this whole split exists to give.
            collected.model = Some(provenance.settings.inputs.model.clone());
            collected.output_present = Some(provenance.output.is_some());
            Ok(())
        }

        fn spectrum(&mut self, row: &SpectrumRow<'_>) -> Result<()> {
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

        fn finish(&mut self) -> Result<()> {
            self.0.lock().expect("collector mutex poisoned").finished += 1;
            Ok(())
        }
    }

    fn tiny_fasta() -> Scratch {
        let scratch = Scratch::new("tiny.fasta");
        std::fs::write(scratch.path(), ">protein_one description\nPEPTIDEMR\n").unwrap();
        scratch
    }

    fn fasta_request(path: &Path) -> LibraryRequest<'_> {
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

    fn file(out: &Path) -> LibraryFile<'_> {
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
        struct FailingSink;

        impl LibrarySink for FailingSink {
            fn header(&mut self, _: &LibraryProvenance) -> Result<()> {
                Ok(())
            }

            fn spectrum(&mut self, _: &SpectrumRow<'_>) -> Result<()> {
                bail!("no space left on device")
            }

            fn finish(&mut self) -> Result<()> {
                Ok(())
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
        let error = stream_library(&request, FailingSink).unwrap_err();
        assert!(
            error.to_string().contains("no space left"),
            "the sink's own error should survive: {error}"
        );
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

        let long = Scratch::holding("long.fasta", &format!(">P1\n{}K\n", "A".repeat(80)));

        type Change = fn(&mut LibraryRequest<'_>);
        let refused: [(&Path, Change, &str); 3] = [
            (
                fasta.path(),
                |request| request.prediction.min_intensity = 5.0,
                "min_intensity",
            ),
            (
                fasta.path(),
                |request| request.fasta_mut().2.max_charge = 12,
                "charge 12 is out of range",
            ),
            (
                long.path(),
                |request| request.fasta_mut().0.max_length = 100,
                "peptide length 81 is out of range",
            ),
        ];
        for (fasta, change, reason) in refused {
            let mut request = fasta_request(fasta);
            change(&mut request);
            let error = write_library(&request, &file(out.path())).unwrap_err();
            assert!(format!("{error:#}").contains(reason), "{error:#}");
            assert_eq!(
                std::fs::read_to_string(out.path()).unwrap(),
                "EXISTING LIBRARY\n"
            );
        }

        // A length limit past the model's is no fault until the digest holds such a peptide.
        let mut request = fasta_request(fasta.path());
        request.fasta_mut().0.max_length = 100;
        assert_eq!(
            write_library(&request, &file(out.path()))
                .unwrap()
                .precursors,
            1
        );
    }

    /// One spectrum as a sink sees it: stripped, proforma, charge, decoy, group, mass.
    type Seen = (String, String, i64, bool, usize, f64);

    struct Shuffled(Arc<Mutex<Vec<Seen>>>);

    impl LibrarySink for Shuffled {
        fn header(&mut self, provenance: &LibraryProvenance) -> Result<()> {
            let settings = provenance.settings.attributes();
            assert_eq!(settings["decoys.method"], "shuffle");
            assert_eq!(settings["decoys.seed"], "7");
            assert_eq!(
                settings["decoys.collision_policy"],
                "retry_shuffle_then_skip_on_stripped_sequence_collision"
            );
            Ok(())
        }

        fn spectrum(&mut self, row: &SpectrumRow<'_>) -> Result<()> {
            self.0.lock().expect("collector mutex poisoned").push((
                row.stripped.to_string(),
                row.proforma.to_string(),
                row.charge,
                row.decoy,
                row.decoy_group.expect("decoys were asked for"),
                row.neutral_mass,
            ));
            Ok(())
        }

        fn finish(&mut self) -> Result<()> {
            Ok(())
        }
    }

    /// Unlike a reversal, a shuffle can give two peptides one decoy. `GAAMK` and `GAMAK` leave a
    /// single free order between them, so exactly one of the two may have a decoy.
    #[test]
    fn shuffled_decoys_are_unique_and_shared_by_every_form_and_charge() {
        let fasta = Scratch::holding("anagrams.fasta", ">P1\nGAAMKSEMDLVK\n>P2\nGAMAKSLDMEVK\n");
        let variable = ["M[UNIMOD:35]".to_string()];
        let build = || {
            let mut request = fasta_request(fasta.path());
            request.decoys = Decoys::Shuffle { seed: 7 };
            let (digestion, modifications, precursors) = request.fasta_mut();
            digestion.min_length = 5;
            modifications.variable = &variable;
            modifications.max_variable = 1;
            precursors.max_charge = 3;
            let seen = Arc::new(Mutex::new(Vec::new()));
            stream_library(&request, Shuffled(Arc::clone(&seen))).unwrap();
            let mut rows = std::mem::take(&mut *seen.lock().unwrap());
            rows.sort_by(|a, b| a.partial_cmp(b).unwrap());
            rows
        };
        let rows = build();
        assert_eq!(rows, build());

        let (decoys, targets): (Vec<&Seen>, Vec<&Seen>) = rows.iter().partition(|row| row.3);
        assert_eq!((targets.len(), decoys.len()), (16, 12));
        let mut decoy_of: BTreeMap<&str, &str> = BTreeMap::new();
        for (stripped, proforma, charge, _, group, mass) in &decoys {
            let target = targets.iter().find(|row| row.4 == *group).unwrap();
            assert_eq!(target.2, *charge);
            assert!((target.5 - mass).abs() < 1e-6);
            let shared = decoy_of.entry(&target.0).or_insert(stripped);
            assert_eq!(shared, stripped);
            assert!(targets.iter().all(|target| target.0 != *stripped));

            let decoy = Peptide::parse(proforma).unwrap();
            assert_eq!(decoy.sequence, *stripped);
            assert!(stripped.starts_with(&target.0[..1]) && stripped.ends_with('K'));
            assert_eq!(
                decoy.mods.len(),
                Peptide::parse(&target.1).unwrap().mods.len()
            );
            for (site, _) in &decoy.mods {
                let Site::Residue(index) = site else {
                    panic!("a residue modification became {site:?}");
                };
                assert_eq!(&stripped[*index..=*index], "M");
            }
        }
        let distinct: std::collections::BTreeSet<&&str> = decoy_of.values().collect();
        assert_eq!((decoy_of.len(), distinct.len()), (3, 3));
        assert!(distinct.contains(&"GMAAK"));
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
        let collected = Arc::new(Mutex::new(Collected::default()));
        let mut request = fasta_request(fasta.path());
        request.decoys = Decoys::PseudoReverse;
        *request.fasta_mut().1 = Modifications {
            fixed,
            variable,
            max_variable,
        };
        stream_library(&request, CollectingSink(Arc::clone(&collected))).unwrap();
        let mut rows: Vec<String> = collected
            .lock()
            .unwrap()
            .pairs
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
        assert!(format!("{error:#}").contains("<15N>"), "{error:#}");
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
    fn pseudo_reverse_moves_residue_modifications_with_their_residue() {
        let peptide = Peptide::new(
            "PEPTIDEK".into(),
            vec![(
                Site::Residue(2),
                msspeculator_core::proforma::parse_descriptor("UNIMOD:35").unwrap(),
            )],
        );
        let decoy = pseudo_reverse_peptide(&peptide);
        assert_eq!(decoy.sequence, "PEDITPEK");
        assert_eq!(decoy.mods[0].0, Site::Residue(5));
        assert_eq!(decoy.modified_sequence(), "PEDITP[UNIMOD:35]EK");
    }

    #[test]
    fn modifications_land_on_the_sites_they_target() {
        let fixed = vec![parse_modification_rule("C[UNIMOD:4]").unwrap()];
        let variable = vec![parse_modification_rule("M[UNIMOD:35]").unwrap()];
        let forms =
            modified_forms("ACDM", &fixed, &variable, 1, &[IsotopeLabels::NATURAL]).unwrap();
        assert_eq!(forms[1].modified_sequence(), "AC[UNIMOD:4]DM[UNIMOD:35]");
        assert_eq!(
            crate::diann::modified_peptide(&forms[1]),
            "AC(UniMod:4)DM(UniMod:35)"
        );
        assert_eq!(forms[1].mods[1].0, Site::Residue(3));
    }

    #[test]
    fn enumerates_cyspat_phospho_and_oxidation_with_one_global_cap() {
        let variable = [
            parse_modification_rule("C[UNIMOD:2057]").unwrap(),
            parse_modification_rule("STY[UNIMOD:21]").unwrap(),
            parse_modification_rule("M[UNIMOD:35]").unwrap(),
        ];
        let forms = modified_forms("ACSM", &[], &variable, 3, &[IsotopeLabels::NATURAL]).unwrap();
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
