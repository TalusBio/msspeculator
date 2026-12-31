//! Predict a library from charged, modified peptide rows without digestion or modification rules.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use msspeculator_core::builtin::digest_bytes;
use msspeculator_core::peptide::Peptide;
use msspeculator_core::{predict_precursors, ModelSource, MsContext, Precursor, PreparedContext};

use crate::library::{
    make_spectrum_row, output_spelling, LibraryFormat, LibrarySink, LibraryStats, SpectrumIdentity,
};
use crate::mzspeclib::{check_representable, MzSpecLibSink};
use crate::progress::{Phase, ProgressFn, Reporter};
use crate::proteome::{ProteinGroup, Residues};
use crate::provenance::{
    resolve_peptide_provenance, write_sidecar, LibraryProvenance, Output, SequenceInput,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecoyMethod {
    PseudoReverse,
    Shuffle,
}

impl DecoyMethod {
    pub fn name(self) -> &'static str {
        match self {
            Self::PseudoReverse => "pseudo-reverse",
            Self::Shuffle => "shuffle",
        }
    }
}

/// How to predict a list of peptides, whichever way the list arrives.
pub struct PeptideStreamOptions<'a> {
    pub model: ModelSource,
    pub ms_context: Option<&'a MsContext>,
    pub min_intensity: f64,
    pub max_fragments: Option<usize>,
    /// Add a decoy for every target that was given none.
    pub generate_decoys: bool,
    pub decoy_method: DecoyMethod,
    pub decoy_seed: u64,
    pub progress: Option<&'a ProgressFn<'a>>,
}

/// Predicting a peptide TSV and writing the library to a file.
pub struct PeptideLibraryOptions<'a> {
    pub stream: PeptideStreamOptions<'a>,
    pub peptides: &'a Path,
    pub out: &'a Path,
    pub config_out: Option<&'a Path>,
    pub before_writing: Option<&'a dyn Fn(&LibraryProvenance)>,
}

/// A peptidoform and the proteins it came from, whose IDs reach the library as given. The list
/// is empty when they are unknown.
#[derive(Clone, Debug)]
pub struct PeptideEntry {
    pub peptide: Peptide,
    pub proteins: Vec<String>,
}

/// The entries that compete with each other, all predicted at one charge.
#[derive(Clone, Debug)]
pub struct PeptideGroup {
    pub charge: i64,
    pub members: GroupMembers,
}

#[derive(Clone, Debug)]
pub enum GroupMembers {
    /// Gets a decoy when [`PeptideStreamOptions::generate_decoys`] is set.
    Target(PeptideEntry),
    /// A decoy whose target is not in the library.
    Decoy(PeptideEntry),
    Pair {
        target: PeptideEntry,
        decoy: PeptideEntry,
    },
}

struct Row {
    peptide: Peptide,
    charge: i64,
    proteins: Vec<String>,
    members: Vec<u32>,
    decoy: bool,
    group: usize,
    generated: bool,
}

impl Row {
    fn supplied(entry: PeptideEntry, charge: i64, decoy: bool, group: usize) -> Result<Self> {
        let PeptideEntry { peptide, proteins } = entry;
        // Whatever has no mass has no prediction, and is refused while the output is untouched.
        peptide
            .residue_masses()
            .with_context(|| format!("unsupported peptide {}", peptide.modified_sequence()))?;
        let members = (0..proteins.len()).map(|i| i as u32).collect();
        Ok(Self {
            peptide,
            charge,
            proteins,
            members,
            decoy,
            group,
            generated: false,
        })
    }
}

/// Groups are numbered from 1 in the order given, a target before its decoy.
fn group_rows(groups: Vec<PeptideGroup>) -> Result<Vec<Row>> {
    let mut rows = Vec::with_capacity(groups.len());
    for (index, PeptideGroup { charge, members }) in groups.into_iter().enumerate() {
        let group = index + 1;
        let mut push = |entry: PeptideEntry, decoy| -> Result<()> {
            if entry.proteins.iter().any(String::is_empty) {
                bail!("peptide group {group}: empty protein ID");
            }
            let row = Row::supplied(entry, charge, decoy, group)
                .with_context(|| format!("peptide group {group}"))?;
            rows.push(row);
            Ok(())
        };
        match members {
            GroupMembers::Target(target) => push(target, false)?,
            GroupMembers::Decoy(decoy) => push(decoy, true)?,
            GroupMembers::Pair { target, decoy } => {
                push(target, false)?;
                push(decoy, true)?;
            }
        }
    }
    if rows.is_empty() {
        bail!("no peptides to predict");
    }
    reject_duplicates(&rows)?;
    Ok(rows)
}

/// The identity of a list that has no file to hash: one JSON line per row, in order.
fn digest_rows(rows: &[Row]) -> Result<String> {
    let mut listing = Vec::new();
    for row in rows {
        let sequence = row.peptide.modified_sequence();
        let identity = (sequence, row.charge, &row.proteins, row.decoy, row.group);
        serde_json::to_writer(&mut listing, &identity)?;
        listing.push(b'\n');
    }
    Ok(digest_bytes(&listing))
}

fn read_rows(path: &Path) -> Result<Vec<Row>> {
    let file = File::open(path).with_context(|| format!("opening peptides {}", path.display()))?;
    let mut lines = BufReader::new(file).lines();
    let header = lines.next().transpose()?.context("peptide TSV is empty")?;
    let columns: Vec<&str> = header.trim_end_matches('\r').split('\t').collect();
    let column = |name: &str| columns.iter().position(|value| *value == name);
    let proforma_col = column("proforma").context("peptide TSV needs proforma column")?;
    let proteins_col = column("protein_ids").context("peptide TSV needs protein_ids column")?;
    let decoy_col = column("decoy");
    let group_col = column("decoy_group");
    let mut rows = Vec::new();
    let mut ungrouped = Vec::new();
    let mut max_declared_group = 0usize;
    for (offset, line) in lines.enumerate() {
        let line_no = offset + 2;
        let line = line.with_context(|| format!("reading peptide TSV line {line_no}"))?;
        let fields: Vec<&str> = line.trim_end_matches('\r').split('\t').collect();
        if fields.len() != columns.len() {
            bail!(
                "peptide TSV line {line_no}: expected {} columns, got {}",
                columns.len(),
                fields.len()
            );
        }
        let notation = fields[proforma_col];
        let (sequence, charge) = notation.rsplit_once('/').with_context(|| {
            format!("peptide TSV line {line_no}: proforma must include charge, e.g. PEPTIDEK/2")
        })?;
        let charge: i64 = charge.parse().with_context(|| {
            format!("peptide TSV line {line_no}: invalid charge in {notation:?}")
        })?;
        let peptide = Peptide::parse(sequence).with_context(|| {
            format!("peptide TSV line {line_no}: invalid proforma {notation:?}")
        })?;
        let proteins: Vec<String> = fields[proteins_col]
            .split(';')
            .map(str::trim)
            .map(str::to_owned)
            .collect();
        if proteins.iter().any(String::is_empty) {
            bail!("peptide TSV line {line_no}: protein_ids must contain nonempty IDs separated by semicolons");
        }
        let decoy = match decoy_col.map(|i| fields[i].trim()).unwrap_or("") {
            "" | "0" | "false" => false,
            "1" | "true" => true,
            value => {
                bail!("peptide TSV line {line_no}: invalid decoy {value:?}; use true or false")
            }
        };
        let declared_group = group_col
            .map(|i| fields[i].trim())
            .filter(|value| !value.is_empty());
        if decoy && declared_group.is_none() {
            bail!("peptide TSV line {line_no}: a supplied decoy needs decoy_group");
        }
        let group = declared_group
            .map(|value| {
                value.parse::<usize>().with_context(|| {
                    format!("peptide TSV line {line_no}: decoy_group must be an integer")
                })
            })
            .transpose()?;
        if let Some(group) = group {
            max_declared_group = max_declared_group.max(group);
        } else {
            ungrouped.push(rows.len());
        }
        let entry = PeptideEntry { peptide, proteins };
        let row = Row::supplied(entry, charge, decoy, group.unwrap_or(0))
            .with_context(|| format!("peptide TSV line {line_no}"))?;
        rows.push(row);
    }
    if rows.is_empty() {
        bail!("peptide TSV has no rows");
    }
    for (offset, index) in ungrouped.into_iter().enumerate() {
        rows[index].group = max_declared_group
            .checked_add(offset + 1)
            .context("no numeric decoy_group IDs remain for ungrouped targets")?;
    }
    reject_duplicates(&rows)?;
    validate_groups(&rows)?;
    Ok(rows)
}

fn reject_duplicates(rows: &[Row]) -> Result<()> {
    let mut identities = HashSet::with_capacity(rows.len());
    for row in rows {
        let identity = (row.peptide.modified_sequence(), row.charge);
        if !identities.insert(identity) {
            bail!(
                "duplicate charged peptide in input: {}/{}",
                row.peptide.modified_sequence(),
                row.charge
            );
        }
    }
    Ok(())
}

/// A declared group without its target is a mistyped ID, so a TSV cannot hold a lone decoy.
fn validate_groups(rows: &[Row]) -> Result<()> {
    let mut groups: HashMap<usize, (usize, usize, i64)> = HashMap::new();
    for row in rows {
        let entry = groups.entry(row.group).or_insert((0, 0, row.charge));
        if entry.2 != row.charge {
            bail!("decoy_group {:?} mixes charge states", row.group);
        }
        if row.decoy {
            entry.1 += 1;
        } else {
            entry.0 += 1;
        }
    }
    for (group, (targets, decoys, _)) in groups {
        if targets != 1 || decoys > 1 {
            bail!("decoy_group {group:?} needs one target and at most one decoy; got {targets} targets and {decoys} decoys");
        }
    }
    Ok(())
}

fn seed_for(seed: u64, sequence: &str, charge: i64, attempt: u64) -> u64 {
    let mut state = seed ^ 0xcbf29ce484222325 ^ (charge as u64) ^ attempt;
    for byte in sequence.bytes() {
        state = (state ^ byte as u64).wrapping_mul(0x100000001b3);
    }
    state
}

fn shuffle_peptide(peptide: &Peptide, seed: u64) -> Peptide {
    // Shuffle interior residues and carry residue modifications with their residues.
    let length = peptide.sequence.len();
    if length < 4 {
        return peptide.clone();
    }
    let mut order: Vec<usize> = (0..length).collect();
    let mut state = seed;
    for i in (2..length - 1).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = 1 + (state as usize % i);
        order.swap(i, j);
    }
    reorder_peptide(peptide, &order)
}

fn reverse_interior(peptide: &Peptide, flank: usize) -> Peptide {
    let length = peptide.sequence.len();
    let mut order: Vec<usize> = (0..length).collect();
    order[flank..length - flank].reverse();
    reorder_peptide(peptide, &order)
}

fn reorder_peptide(peptide: &Peptide, order: &[usize]) -> Peptide {
    let length = peptide.sequence.len();
    let bytes = peptide.sequence.as_bytes();
    let sequence: String = order.iter().map(|&index| bytes[index] as char).collect();
    let mut inverse = vec![0; length];
    for (new, &old) in order.iter().enumerate() {
        inverse[old] = new;
    }
    let mods = peptide
        .mods
        .iter()
        .map(|(site, spec)| {
            let moved = match site {
                msspeculator_core::peptide::Site::Residue(index) => {
                    msspeculator_core::peptide::Site::Residue(inverse[*index])
                }
                other => *other,
            };
            (moved, spec.clone())
        })
        .collect();
    // A decoy is the same molecule rearranged, so it keeps its target's global isotope labels.
    Peptide::new(sequence, mods).with_labels(peptide.labels)
}

fn add_decoys(rows: &mut Vec<Row>, method: DecoyMethod, seed: u64) -> usize {
    // A decoy must not have the identity of any target, even when that target
    // was requested at another charge. Decoys remain charge-specific: the
    // same generated peptidoform can serve a target's /2 and /3 entries.
    let target_peptidoforms: HashSet<String> = rows
        .iter()
        .filter(|row| !row.decoy)
        .map(|row| row.peptide.modified_sequence())
        .collect();
    let mut occupied: HashSet<(String, i64)> = rows
        .iter()
        .map(|row| (row.peptide.modified_sequence(), row.charge))
        .collect();
    let supplied_groups: HashSet<usize> = rows
        .iter()
        .filter(|row| row.decoy)
        .map(|row| row.group)
        .collect();
    let mut generated = Vec::new();
    let mut skipped = 0;
    for row in rows
        .iter()
        .filter(|row| !row.decoy && !supplied_groups.contains(&row.group))
    {
        let mut found = false;
        let attempts = match method {
            DecoyMethod::PseudoReverse => row.peptide.sequence.len().saturating_sub(2) / 2,
            DecoyMethod::Shuffle => 32,
        };
        for attempt in 0..attempts {
            let candidate = match method {
                DecoyMethod::PseudoReverse => reverse_interior(&row.peptide, attempt + 1),
                DecoyMethod::Shuffle => shuffle_peptide(
                    &row.peptide,
                    seed_for(seed, &row.peptide.sequence, row.charge, attempt as u64),
                ),
            };
            let identity = candidate.modified_sequence();
            if !target_peptidoforms.contains(&identity) && occupied.insert((identity, row.charge)) {
                generated.push(Row {
                    peptide: candidate,
                    charge: row.charge,
                    proteins: row.proteins.clone(),
                    members: row.members.clone(),
                    decoy: true,
                    group: row.group,
                    generated: true,
                });
                found = true;
                break;
            }
        }
        if !found {
            skipped += 1;
        }
    }
    rows.extend(generated);
    skipped
}

/// Predict peptides already in memory and hand every spectrum to `sink`.
///
/// The counterpart to [`write_peptide_library`], as [`stream_library`](crate::stream_library) is
/// to [`write_library`](crate::write_library). Prediction runs on the calling thread, so the sink
/// may borrow from the caller. Groups are numbered from 1 in the order given; spectra arrive by
/// charge, then peptide length.
///
/// # Errors
///
/// On an empty list, an empty protein ID, a peptide without a mass, a peptidoform given twice at
/// one charge, or a length or charge the model does not take. The sink is not called until all of
/// these have passed.
pub fn stream_peptide_library(
    opts: &PeptideStreamOptions<'_>,
    peptides: Vec<PeptideGroup>,
    sink: impl LibrarySink,
) -> Result<LibraryStats> {
    let read = || {
        let rows = group_rows(peptides)?;
        let blake2b_256 = digest_rows(&rows)?;
        Ok((rows, SequenceInput::InMemoryPeptides { blake2b_256 }))
    };
    run_peptides(opts, read, None, |_| Ok(sink)).map(|(stats, _)| stats)
}

/// Predict exactly the supplied modified peptidoforms and charges. TSV columns are
/// `proforma`, `protein_ids`, and optionally `decoy`, `decoy_group`.
pub fn write_peptide_library(opts: &PeptideLibraryOptions<'_>) -> Result<LibraryStats> {
    let (format, compressed) = output_spelling(opts.out);
    if format != LibraryFormat::MzSpecLib {
        bail!("peptide input requires an .mzspeclib or .mzspeclib.txt output (optionally .gz) to retain decoy_group");
    }
    let read = || {
        let sequence = SequenceInput::Peptides {
            path: opts.peptides.display().to_string(),
            blake2b_256: msspeculator_core::digest_file(opts.peptides)?,
        };
        Ok((read_rows(opts.peptides)?, sequence))
    };
    let output = Output {
        path: opts.out.display().to_string(),
        format: format.name(),
        compressed,
        counts: None,
        timing: None,
    };
    // Runs after every input check, because creating the file truncates the library it replaces.
    let open = |provenance: &LibraryProvenance| {
        if let Some(report) = opts.before_writing {
            report(provenance);
        }
        check_representable(provenance)?;
        let file = File::create(opts.out)
            .with_context(|| format!("creating library {}", opts.out.display()))?;
        let writer: Box<dyn Write + Send> = if compressed {
            Box::new(flate2::write::GzEncoder::new(
                file,
                flate2::Compression::default(),
            ))
        } else {
            Box::new(file)
        };
        Ok(MzSpecLibSink::new(BufWriter::new(writer), opts.out))
    };
    let (stats, provenance) = run_peptides(&opts.stream, read, Some(output), open)?;
    if let Some(path) = opts.config_out {
        write_sidecar(path, &provenance, &stats)?;
    }
    Ok(stats)
}

/// The job both routes share. `open` runs once everything that can refuse the input has.
fn run_peptides<S: LibrarySink>(
    opts: &PeptideStreamOptions<'_>,
    read: impl FnOnce() -> Result<(Vec<Row>, SequenceInput)>,
    output: Option<Output>,
    open: impl FnOnce(&LibraryProvenance) -> Result<S>,
) -> Result<(LibraryStats, LibraryProvenance)> {
    if !(0.0..=1.0).contains(&opts.min_intensity) {
        bail!(
            "min_intensity must be in [0, 1], got {}",
            opts.min_intensity
        );
    }
    let reporter = Reporter::new(opts.progress);
    reporter.at(Phase::Digesting, 0, 0);
    let started = Instant::now();
    let (mut rows, sequence) = read()?;
    let unique_proteins: HashSet<&str> = rows
        .iter()
        .flat_map(|row| row.proteins.iter().map(String::as_str))
        .collect();
    let proteins = unique_proteins.len();
    let input_count = rows.len();
    if opts.generate_decoys {
        let skipped = add_decoys(&mut rows, opts.decoy_method, opts.decoy_seed);
        if skipped > 0 {
            eprintln!(
                "warning: skipped {skipped} generated decoys with no collision-free {} candidate; targets remain in the library",
                opts.decoy_method.name()
            );
        }
    }
    let read_elapsed = started.elapsed();
    reporter.at(Phase::Digesting, 1, 1);
    reporter.at(Phase::Loading, 0, 0);
    let load_started = Instant::now();
    let loaded = msspeculator_core::load_source(opts.model.clone())?;
    let context = PreparedContext::new(&loaded.artifact, opts.ms_context, None)?;
    let load_elapsed = load_started.elapsed();
    let config = &loaded.artifact.meta.config;
    for row in &rows {
        config.check_precursor(&row.peptide, row.charge)?;
    }
    let provenance =
        resolve_peptide_provenance(opts, sequence, output, &loaded.artifact, &loaded.digest)?;
    let mut sink = open(&provenance)?;
    sink.header(&provenance)?;
    let predict_started = Instant::now();
    reporter.at(Phase::Predicting, 0, rows.len() as u64);
    let mut stats = LibraryStats {
        proteins,
        peptides: input_count,
        ..LibraryStats::default()
    };
    // Grouped by (charge, length): the batch predictor needs one shared length, and grouping by
    // charge as well keeps the row order these libraries have always been written in.
    let mut batches: BTreeMap<(i64, usize), Vec<usize>> = BTreeMap::new();
    for (index, row) in rows.iter().enumerate() {
        batches
            .entry((row.charge, row.peptide.sequence.len()))
            .or_default()
            .push(index);
    }
    let mut done = 0;
    for indices in batches.into_values() {
        for chunk in indices.chunks(64) {
            let precursors: Vec<Precursor<'_>> = chunk
                .iter()
                .map(|&index| Precursor {
                    peptide: &rows[index].peptide,
                    charge: rows[index].charge,
                })
                .collect();
            let predictions =
                predict_precursors(&loaded.artifact, &precursors, &context, opts.min_intensity)?;
            assert_eq!(predictions.len(), chunk.len());
            for (&index, prediction) in chunk.iter().zip(predictions.iter()) {
                let row = &rows[index];
                let protein_group = ProteinGroup::new(&row.proteins, &row.members, row.generated);
                let spectrum = make_spectrum_row(
                    SpectrumIdentity {
                        stripped: Residues::target(&row.peptide.sequence),
                        proteins: protein_group,
                        peptide: &row.peptide,
                        decoy: row.decoy,
                        decoy_group: Some(row.group),
                    },
                    prediction,
                    opts.max_fragments,
                )?;
                stats.precursors += 1;
                stats.decoys += usize::from(row.decoy);
                stats.fragments += spectrum.peaks.len();
                sink.spectrum(&spectrum)?;
                done += 1;
            }
            reporter.at(Phase::Predicting, done, rows.len() as u64);
        }
    }
    sink.finish()?;
    stats.digest = read_elapsed;
    stats.load = load_elapsed;
    stats.predict = predict_started.elapsed();
    Ok((stats, provenance))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scratch::Scratch;
    use msspeculator_core::BuiltinModel;

    #[test]
    fn reads_exact_modifications_charges_and_supplied_groups() {
        let input = Scratch::holding(
            "peptides.tsv",
            "proforma\tprotein_ids\tdecoy\tdecoy_group\n\
             PEC[UNIMOD:4]TIDEK/2\tP1;P2\tfalse\t7\n\
             PECTIDEK/3\tP1\tfalse\t8\n\
             PEK[UNIMOD:259]TIDEK/2\tPRTC\tfalse\t9\n\
             PECTDIEK/3\tP1\ttrue\t8\n",
        );
        let rows = read_rows(input.path()).unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].peptide.modified_sequence(), "PEC[UNIMOD:4]TIDEK");
        assert_eq!(rows[1].charge, 3);
        assert_eq!(rows[2].peptide.modified_sequence(), "PEK[UNIMOD:259]TIDEK");
        assert!(rows[3].decoy);
        assert_eq!(rows[3].group, 8);
    }

    #[test]
    fn generated_decoys_keep_modification_identity_and_seeded_shuffle_is_stable() {
        let input = Scratch::holding(
            "cysteines.tsv",
            "proforma\tprotein_ids\nPEC[UNIMOD:4]TIDEK/2\tP1\nPECTIDEK/2\tP1\n",
        );
        let mut rows = read_rows(input.path()).unwrap();
        assert_eq!((rows[0].group, rows[1].group), (1, 2));
        assert_eq!(add_decoys(&mut rows, DecoyMethod::PseudoReverse, 42), 0);
        assert_eq!(rows.len(), 4);
        assert_ne!(
            rows[2].peptide.modified_sequence(),
            rows[3].peptide.modified_sequence()
        );
        assert!(rows[2].decoy && rows[3].decoy);
        assert_eq!(rows[2].group, rows[0].group);
        let a = shuffle_peptide(
            &rows[0].peptide,
            seed_for(42, &rows[0].peptide.sequence, 2, 0),
        );
        let b = shuffle_peptide(
            &rows[0].peptide,
            seed_for(42, &rows[0].peptide.sequence, 2, 0),
        );
        assert_eq!(a.modified_sequence(), b.modified_sequence());
    }

    #[test]
    fn supplied_groups_must_be_numeric_and_automatic_groups_avoid_them() {
        let invalid = Scratch::holding(
            "invalid-groups.tsv",
            "proforma\tprotein_ids\tdecoy_group\nPEPTIDEK/2\tP1\tpair-1\n",
        );
        assert!(read_rows(invalid.path())
            .err()
            .unwrap()
            .to_string()
            .contains("integer"));

        let input = Scratch::holding(
            "mixed-groups.tsv",
            "proforma\tprotein_ids\tdecoy_group\nPEPTIDEK/2\tP1\t42\nPECTIDEK/2\tP2\t\n",
        );
        let rows = read_rows(input.path()).unwrap();
        assert_eq!((rows[0].group, rows[1].group), (42, 43));
    }

    #[test]
    fn pseudo_reverse_narrows_its_interior_and_carries_modifications() {
        let peptide = Peptide::parse("PEPTIDEK").unwrap();
        assert_eq!(
            reverse_interior(&peptide, 1).modified_sequence(),
            "PEDITPEK"
        );
        assert_eq!(
            reverse_interior(&peptide, 2).modified_sequence(),
            "PEDITPEK"
        );
        assert_eq!(
            reverse_interior(&peptide, 3).modified_sequence(),
            "PEPITDEK"
        );

        let modified = Peptide::parse("PEC[UNIMOD:4]TIDEK").unwrap();
        assert_eq!(
            reverse_interior(&modified, 1).modified_sequence(),
            "PEDITC[UNIMOD:4]EK"
        );
        assert_eq!(
            reverse_interior(&modified, 3).modified_sequence(),
            "PEC[UNIMOD:4]ITDEK"
        );

        // A decoy keeps its target's global isotope labels, and so its mass.
        let labelled = Peptide::parse("<15N>PEC[UNIMOD:4]TIDEK").unwrap();
        for decoy in [
            reverse_interior(&labelled, 1),
            shuffle_peptide(&labelled, 7),
        ] {
            assert_eq!(decoy.labels, labelled.labels);
            let shift = decoy.mono_mass().unwrap() - labelled.mono_mass().unwrap();
            assert!(shift.abs() < 1e-9, "{shift}");
        }
        assert_eq!(
            crate::library::pseudo_reverse_peptide(&labelled).modified_sequence(),
            "<15N>PEDITC[UNIMOD:4]EK"
        );
    }

    #[test]
    fn a_target_at_another_charge_triggers_a_shorter_reversal() {
        let input = Scratch::holding(
            "colliding-targets.tsv",
            "proforma\tprotein_ids\nPEPTIDEK/2\tP1\nPEDITPEK/3\tP2\n",
        );
        let mut rows = read_rows(input.path()).unwrap();
        assert_eq!(add_decoys(&mut rows, DecoyMethod::PseudoReverse, 7), 0);
        assert_eq!(rows.len(), 4);
        let decoy = rows
            .iter()
            .find(|row| row.decoy && row.charge == 2)
            .unwrap();
        assert_eq!(decoy.peptide.modified_sequence(), "PEPITDEK");
        assert_eq!(decoy.group, rows[0].group);
    }

    #[test]
    fn a_target_can_remain_unpaired_when_every_reversal_collides() {
        let input = Scratch::holding("palindrome.tsv", "proforma\tprotein_ids\nPEEEEEEK/2\tP1\n");
        let mut rows = read_rows(input.path()).unwrap();
        assert_eq!(add_decoys(&mut rows, DecoyMethod::PseudoReverse, 7), 1);
        assert_eq!(rows.len(), 1);
        assert!(!rows[0].decoy);
    }

    #[test]
    fn charge_states_of_one_target_each_get_a_decoy() {
        let input = Scratch::holding(
            "two-charges.tsv",
            "proforma\tprotein_ids\nPEPTIDEK/2\tP1\nPEPTIDEK/3\tP1\n",
        );
        let mut rows = read_rows(input.path()).unwrap();
        assert_eq!(add_decoys(&mut rows, DecoyMethod::PseudoReverse, 7), 0);
        assert_eq!(rows.len(), 4);
        assert_eq!(
            rows[2].peptide.modified_sequence(),
            rows[3].peptide.modified_sequence()
        );
        assert_ne!(rows[2].charge, rows[3].charge);
    }

    #[test]
    fn shuffle_retries_when_its_first_candidate_is_a_target_at_another_charge() {
        let peptide = Peptide::parse("PEPTIDEK").unwrap();
        let first = shuffle_peptide(&peptide, seed_for(7, &peptide.sequence, 2, 0));
        let input = Scratch::holding(
            "shuffle-collision.tsv",
            &format!(
                "proforma\tprotein_ids\nPEPTIDEK/2\tP1\n{}/3\tP2\n",
                first.modified_sequence()
            ),
        );
        let mut rows = read_rows(input.path()).unwrap();
        assert_eq!(add_decoys(&mut rows, DecoyMethod::Shuffle, 7), 0);
        let decoy = rows
            .iter()
            .find(|row| row.decoy && row.charge == 2)
            .unwrap();
        assert_ne!(decoy.peptide.modified_sequence(), first.modified_sequence());
    }

    #[test]
    fn writes_supplied_peptidoforms_as_a_grouped_library() {
        let input = Scratch::holding(
            "input.tsv",
            "proforma\tprotein_ids\tdecoy\tdecoy_group\n\
             PECTIDEK/2\tP1\tfalse\t314159\n\
             PECTDIEK/2\tP1\ttrue\t314159\n",
        );
        let out = Scratch::new("output.mzspeclib.txt");
        let sidecar = Scratch::new("output.config.json");
        let setting = MsContext::Factors {
            instrument: String::new(),
            detector: "FTMS".into(),
            fragmentation: "HCD".into(),
            energy: Some(27.0),
        };
        let stats = write_peptide_library(&PeptideLibraryOptions {
            stream: PeptideStreamOptions {
                model: ModelSource::Builtin(BuiltinModel::SmallV0),
                ms_context: Some(&setting),
                min_intensity: 0.01,
                max_fragments: Some(4),
                generate_decoys: true,
                decoy_method: DecoyMethod::Shuffle,
                decoy_seed: 42,
                progress: None,
            },
            peptides: input.path(),
            out: out.path(),
            config_out: Some(sidecar.path()),
            before_writing: None,
        })
        .unwrap();
        assert_eq!(stats.precursors, 2);
        assert_eq!(stats.decoys, 1);
        let text = std::fs::read_to_string(out.path()).unwrap();
        assert!(text.contains("PECTIDEK/2"));
        assert!(text.contains("PECTDIEK/2"));
        assert_eq!(text.matches("msspeculator:decoy_group").count(), 2);
        assert_eq!(text.matches("other attribute value=314159").count(), 2);
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(sidecar.path()).unwrap()).unwrap();
        assert_eq!(
            config["inputs"]["sequence"]["path"],
            input.path().display().to_string()
        );
        assert_eq!(config["inputs"]["sequence"]["kind"], "peptides");
        assert!(config.get("digestion").is_none());
        assert_eq!(config["decoys"]["seed"], 42);
        assert_eq!(config["context"]["ms"]["energy"], 27.0);
    }

    fn entry(proforma: &str, proteins: &[&str]) -> PeptideEntry {
        PeptideEntry {
            peptide: Peptide::parse(proforma).unwrap(),
            proteins: proteins.iter().map(|id| id.to_string()).collect(),
        }
    }

    fn generating_decoys(decoy_method: DecoyMethod) -> PeptideStreamOptions<'static> {
        PeptideStreamOptions {
            model: ModelSource::Builtin(BuiltinModel::SmallV0),
            ms_context: None,
            min_intensity: 0.01,
            max_fragments: Some(4),
            generate_decoys: true,
            decoy_method,
            decoy_seed: 42,
            progress: None,
        }
    }

    #[test]
    fn peptides_in_memory_give_the_rows_their_tsv_gives() {
        let input = Scratch::holding(
            "same-peptides.tsv",
            "proforma\tprotein_ids\tdecoy\tdecoy_group\n\
             PEC[UNIMOD:4]TIDEK/2\tP1;P2\tfalse\t1\n\
             PECTIDEK/2\tP1\tfalse\t2\n\
             PECTDIEK/2\tP1\ttrue\t2\n\
             PEC[UNIMOD:4]TIDEK/3\tP1;P2\tfalse\t3\n\
             <15N>LVNELTEFAK/2\tP3\tfalse\t4\n",
        );
        let target = |charge, target| PeptideGroup {
            charge,
            members: GroupMembers::Target(target),
        };
        let peptides = vec![
            target(2, entry("PEC[UNIMOD:4]TIDEK", &["P1", "P2"])),
            PeptideGroup {
                charge: 2,
                members: GroupMembers::Pair {
                    target: entry("PECTIDEK", &["P1"]),
                    decoy: entry("PECTDIEK", &["P1"]),
                },
            },
            target(3, entry("PEC[UNIMOD:4]TIDEK", &["P1", "P2"])),
            target(2, entry("<15N>LVNELTEFAK", &["P3"])),
        ];
        for method in [DecoyMethod::PseudoReverse, DecoyMethod::Shuffle] {
            let out = Scratch::new("same-peptides.mzspeclib.txt");
            let from_tsv = write_peptide_library(&PeptideLibraryOptions {
                stream: generating_decoys(method),
                peptides: input.path(),
                out: out.path(),
                config_out: None,
                before_writing: None,
            })
            .unwrap();
            let mut streamed = Vec::new();
            let sink = MzSpecLibSink::new(&mut streamed, out.path());
            let from_memory =
                stream_peptide_library(&generating_decoys(method), peptides.clone(), sink).unwrap();
            assert_eq!((from_tsv.precursors, from_tsv.decoys), (8, 4));
            assert_eq!((from_memory.precursors, from_memory.decoys), (8, 4));

            let written = std::fs::read_to_string(out.path()).unwrap();
            let streamed = String::from_utf8(streamed).unwrap();
            let (_, written) = written.split_once("<AttributeSet").unwrap();
            let (header, streamed) = streamed.split_once("<AttributeSet").unwrap();
            assert_eq!(streamed, written);
            assert!(header.contains("value=in_memory_peptides\n"));
            assert!(!header.contains("inputs.sequence.path"));
        }
    }

    #[test]
    fn in_memory_groups_may_be_partial_and_refused_input_leaves_the_output_alone() {
        let group = |charge, members| PeptideGroup { charge, members };
        let options = generating_decoys(DecoyMethod::PseudoReverse);
        let mut library = Vec::new();
        stream_peptide_library(
            &options,
            vec![
                group(2, GroupMembers::Decoy(entry("PECTDIEK", &["P1"]))),
                group(2, GroupMembers::Target(entry("PEPTIDEK", &[]))),
            ],
            MzSpecLibSink::new(&mut library, Path::new("memory")),
        )
        .unwrap();
        let library = String::from_utf8(library).unwrap();
        let (_, spectra) = library.split_once("<Spectrum=1>").unwrap();
        let told: Vec<&str> = spectra
            .lines()
            .filter_map(|line| {
                [
                    "spectrum name=",
                    "set name=",
                    "attribute value=",
                    "accession=",
                ]
                .iter()
                .find_map(|key| line.split_once(key).map(|(_, value)| value))
            })
            .collect();
        let expected = [
            ["PECTDIEK/2", "Decoy", "1", "P1"].as_slice(),
            &["PEPTIDEK/2", "2"],
            &["PEDITPEK/2", "Decoy", "2"],
        ];
        assert_eq!(told, expected.concat());

        // A TSV refuses the same decoy, as a mistyped group.
        let long = format!("{}K", "A".repeat(80));
        for (proforma, decoy, reason) in [
            ("PECTDIEK/2", true, "needs one target"),
            (
                "PEPTIDEK/12",
                false,
                "cannot predict PEPTIDEK/12: charge 12",
            ),
            (&format!("{long}/3"), false, "peptide length 81"),
            ("K/1", false, "peptide length 1 "),
            ("AAXGEFK/2", false, "unsupported residue"),
        ] {
            let input = Scratch::holding(
                "refused.tsv",
                &format!("proforma\tprotein_ids\tdecoy\tdecoy_group\n{proforma}\tP1\t{decoy}\t1\n"),
            );
            let out = Scratch::holding("refused.mzspeclib.txt", "the previous library");
            let error = write_peptide_library(&PeptideLibraryOptions {
                stream: generating_decoys(DecoyMethod::PseudoReverse),
                peptides: input.path(),
                out: out.path(),
                config_out: None,
                before_writing: None,
            })
            .unwrap_err();
            assert!(format!("{error:#}").contains(reason), "{error:#}");
            let kept = std::fs::read_to_string(out.path()).unwrap();
            assert_eq!(kept, "the previous library");
        }

        let mut untouched = Vec::new();
        let sink = MzSpecLibSink::new(&mut untouched, Path::new("memory"));
        let peptides = vec![group(12, GroupMembers::Target(entry("PEPTIDEK", &[])))];
        assert!(stream_peptide_library(&options, peptides, sink).is_err());
        assert!(untouched.is_empty());
    }

    #[test]
    fn predicts_peptides_of_different_lengths_at_one_charge() {
        let input = Scratch::holding(
            "mixed-lengths.tsv",
            "proforma\tprotein_ids\nPEPTIDK/2\tP1\nPEPTIDEK/2\tP2\n",
        );
        let out = Scratch::new("mixed-lengths.mzspeclib.txt");
        let stats = write_peptide_library(&PeptideLibraryOptions {
            stream: PeptideStreamOptions {
                model: ModelSource::Builtin(BuiltinModel::SmallV0),
                ms_context: None,
                min_intensity: 0.01,
                max_fragments: Some(4),
                generate_decoys: false,
                decoy_method: DecoyMethod::Shuffle,
                decoy_seed: 42,
                progress: None,
            },
            peptides: input.path(),
            out: out.path(),
            config_out: None,
            before_writing: None,
        })
        .unwrap();
        assert_eq!(stats.precursors, 2);
        let text = std::fs::read_to_string(out.path()).unwrap();
        assert!(text.contains("PEPTIDK/2"));
        assert!(text.contains("PEPTIDEK/2"));
    }

    #[test]
    fn the_acquisition_setting_changes_the_predicted_peaks() {
        let input = Scratch::holding("setting.tsv", "proforma\tprotein_ids\nPEPTIDEK/2\tP1\n");
        let setting = MsContext::Factors {
            instrument: String::new(),
            detector: "FTMS".into(),
            fragmentation: "HCD".into(),
            energy: Some(27.0),
        };
        let peaks = |name: &str, ms_context: Option<&MsContext>| -> Vec<String> {
            let out = Scratch::new(name);
            write_peptide_library(&PeptideLibraryOptions {
                stream: PeptideStreamOptions {
                    model: ModelSource::Builtin(BuiltinModel::SmallV0),
                    ms_context,
                    min_intensity: 0.01,
                    max_fragments: None,
                    generate_decoys: false,
                    decoy_method: DecoyMethod::Shuffle,
                    decoy_seed: 42,
                    progress: None,
                },
                peptides: input.path(),
                out: out.path(),
                config_out: None,
                before_writing: None,
            })
            .unwrap();
            let text = std::fs::read_to_string(out.path()).unwrap();
            let (_, peaks) = text.split_once("<Peaks>").unwrap();
            peaks.lines().map(str::to_string).collect()
        };
        assert_ne!(
            peaks("without.mzspeclib.txt", None),
            peaks("with.mzspeclib.txt", Some(&setting))
        );
    }
}
