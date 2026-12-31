//! Build a library from a list of peptides, read from a TSV or already in memory.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use msspeculator_core::builtin::digest_bytes;
use msspeculator_core::peptide::Peptide;
use msspeculator_core::{predict_precursors, Precursor};

use crate::library::{
    load_model, make_spectrum_row, LibrarySink, LibraryStats, LoadedModel, SpectrumIdentity,
};
use crate::progress::{Phase, Reporter};
use crate::proteome::{ProteinGroup, ProteinNames, Residues};
use crate::provenance::{resolve_provenance, LibraryProvenance, Output};
use crate::request::{DecoyGroup, Decoys, LibraryRequest, PeptideEntry};

/// A source that lists its peptides, as opposed to a FASTA to digest.
pub(crate) enum List<'a> {
    Table(&'a Path),
    Groups(&'a [DecoyGroup<'a>]),
}

struct Row<'a> {
    /// Owned only for a generated decoy.
    peptide: Cow<'a, Peptide>,
    charge: i64,
    proteins: &'a dyn ProteinNames,
    decoy: bool,
    group: usize,
    generated: bool,
}

/// What has no mass has no prediction.
fn check_mass(peptide: &Peptide) -> Result<()> {
    peptide
        .residue_masses()
        .with_context(|| format!("unsupported peptide {}", peptide.modified_sequence()))?;
    Ok(())
}

/// Every supplied entry with its group's number and charge, and whether it is a decoy.
fn entries<'a>(
    groups: &'a [DecoyGroup<'a>],
) -> impl Iterator<Item = (usize, i64, PeptideEntry<'a>, bool)> {
    groups.iter().enumerate().flat_map(|(index, group)| {
        let members = group.members.entries();
        members.map(move |(entry, decoy)| (index + 1, group.charge, entry, decoy))
    })
}

fn group_rows<'a>(groups: &'a [DecoyGroup<'a>]) -> Result<Vec<Row<'a>>> {
    if groups.is_empty() {
        bail!("no peptides to predict");
    }
    let mut rows = Vec::with_capacity(groups.len());
    for (group, charge, PeptideEntry { peptide, proteins }, decoy) in entries(groups) {
        check_mass(peptide).with_context(|| format!("peptide group {group}"))?;
        let mut unnamed = false;
        proteins.each(&mut |name| unnamed |= name.is_empty());
        if unnamed {
            bail!("peptide group {group}: empty protein name");
        }
        rows.push(Row {
            peptide: Cow::Borrowed(peptide),
            charge,
            proteins,
            decoy,
            group,
            generated: false,
        });
    }
    reject_duplicates(&rows)?;
    Ok(rows)
}

/// The identity of a list that has no file to hash: one JSON line per entry, in order.
pub(crate) fn digest_groups(groups: &[DecoyGroup<'_>]) -> Result<String> {
    let mut listing = Vec::new();
    for (group, charge, PeptideEntry { peptide, proteins }, decoy) in entries(groups) {
        let mut names = Vec::new();
        proteins.each(&mut |name| names.push(name.to_string()));
        let identity = (peptide.modified_sequence(), charge, names, decoy, group);
        serde_json::to_writer(&mut listing, &identity)?;
        listing.push(b'\n');
    }
    Ok(digest_bytes(&listing))
}

struct TableRow {
    peptide: Peptide,
    charge: i64,
    proteins: Vec<String>,
    decoy: bool,
    group: usize,
}

/// The rows a table lists, once its duplicates and groups have been checked.
fn table_rows(table: &[TableRow]) -> Result<Vec<Row<'_>>> {
    let rows: Vec<Row<'_>> = table
        .iter()
        .map(|row| Row {
            peptide: Cow::Borrowed(&row.peptide),
            charge: row.charge,
            proteins: &row.proteins,
            decoy: row.decoy,
            group: row.group,
            generated: false,
        })
        .collect();
    reject_duplicates(&rows)?;
    validate_groups(&rows)?;
    Ok(rows)
}

fn read_table(path: &Path) -> Result<Vec<TableRow>> {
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
        check_mass(&peptide).with_context(|| format!("peptide TSV line {line_no}"))?;
        rows.push(TableRow {
            peptide,
            charge,
            proteins,
            decoy,
            group: group.unwrap_or(0),
        });
    }
    if rows.is_empty() {
        bail!("peptide TSV has no rows");
    }
    for (offset, index) in ungrouped.into_iter().enumerate() {
        rows[index].group = max_declared_group
            .checked_add(offset + 1)
            .context("no numeric decoy_group IDs remain for ungrouped targets")?;
    }
    Ok(rows)
}

fn reject_duplicates(rows: &[Row<'_>]) -> Result<()> {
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
fn validate_groups(rows: &[Row<'_>]) -> Result<()> {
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

/// Add a decoy for every target without one, and count the targets that have to stay unpaired.
fn add_decoys(rows: &mut Vec<Row<'_>>, decoys: Decoys) -> usize {
    type Candidate<'c> = &'c dyn Fn(&Row<'_>, usize) -> Option<Peptide>;
    let candidate: Candidate<'_> = match decoys {
        Decoys::None => return 0,
        Decoys::PseudoReverse => &|row, attempt| {
            let attempts = row.peptide.sequence.len().saturating_sub(2) / 2;
            (attempt < attempts).then(|| reverse_interior(&row.peptide, attempt + 1))
        },
        Decoys::Shuffle { seed } => &move |row, attempt| {
            let sequence = &row.peptide.sequence;
            let seed = seed_for(seed, sequence, row.charge, attempt as u64);
            (attempt < 32).then(|| shuffle_peptide(&row.peptide, seed))
        },
    };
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
        for candidate in (0..).map_while(|attempt| candidate(row, attempt)) {
            let identity = candidate.modified_sequence();
            if !target_peptidoforms.contains(&identity) && occupied.insert((identity, row.charge)) {
                generated.push(Row {
                    peptide: Cow::Owned(candidate),
                    charge: row.charge,
                    proteins: row.proteins,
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

/// Predict exactly the listed peptides, plus the decoys asked for. `make_sink` runs once
/// everything that can refuse the input has.
pub(crate) fn run_list(
    request: &LibraryRequest<'_>,
    list: List<'_>,
    output: Option<Output>,
    make_sink: impl FnOnce(&LibraryProvenance) -> Result<Box<dyn LibrarySink>>,
) -> Result<(LibraryStats, LibraryProvenance)> {
    let settings = &request.prediction;
    let reporter = Reporter::new(request.progress);
    reporter.at(Phase::Digesting, 0, 0);
    let started = Instant::now();
    let table;
    let mut rows = match list {
        List::Table(path) => {
            table = read_table(path)?;
            table_rows(&table)?
        }
        List::Groups(groups) => group_rows(groups)?,
    };
    let mut proteins: HashSet<String> = HashSet::new();
    for row in &rows {
        row.proteins.each(&mut |name| {
            if !proteins.contains(name) {
                proteins.insert(name.to_string());
            }
        });
    }
    let input_count = rows.len();
    let skipped = add_decoys(&mut rows, request.decoys);
    if skipped > 0 {
        eprintln!(
            "warning: skipped {skipped} generated decoys with no collision-free {} candidate; targets remain in the library",
            request.decoys.method()
        );
    }
    let read_elapsed = started.elapsed();
    reporter.at(Phase::Digesting, 1, 1);
    reporter.at(Phase::Loading, 0, 0);
    let load_started = Instant::now();
    let LoadedModel {
        artifact,
        digest,
        context,
    } = load_model(settings)?;
    let load_elapsed = load_started.elapsed();
    for row in &rows {
        let limits = &artifact.meta.config;
        limits.check_precursor(&row.peptide, row.charge)?;
    }
    let provenance = resolve_provenance(request, output, &artifact, &digest)?;
    let mut sink = make_sink(&provenance)?;
    sink.header(&provenance)?;
    let predict_started = Instant::now();
    reporter.at(Phase::Predicting, 0, rows.len() as u64);
    let mut stats = LibraryStats {
        proteins: proteins.len(),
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
                predict_precursors(&artifact, &precursors, &context, settings.min_intensity)?;
            assert_eq!(predictions.len(), chunk.len());
            for (&index, prediction) in chunk.iter().zip(predictions.iter()) {
                let row = &rows[index];
                let spectrum = make_spectrum_row(
                    SpectrumIdentity {
                        stripped: Residues::target(&row.peptide.sequence),
                        proteins: ProteinGroup::new(row.proteins, row.generated),
                        peptide: &row.peptide,
                        decoy: row.decoy,
                        decoy_group: Some(row.group),
                    },
                    prediction,
                    settings.max_fragments,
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
    use crate::library::{write_library, LibraryFile};
    use crate::request::{GroupMembers, PredictionSettings, Source};
    use crate::scratch::Scratch;
    use msspeculator_core::{BuiltinModel, ModelSource, MsContext};

    fn request(source: Source<'_>, decoys: Decoys) -> LibraryRequest<'_> {
        LibraryRequest {
            source,
            decoys,
            prediction: PredictionSettings {
                model: ModelSource::Builtin(BuiltinModel::SmallV0),
                activation: None,
                ms_context: None,
                chrom_context: None,
                min_intensity: 0.01,
                max_fragments: Some(4),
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
        let table = read_table(input.path()).unwrap();
        let rows = table_rows(&table).unwrap();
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
        let table = read_table(input.path()).unwrap();
        let mut rows = table_rows(&table).unwrap();
        assert_eq!((rows[0].group, rows[1].group), (1, 2));
        assert_eq!(add_decoys(&mut rows, Decoys::PseudoReverse), 0);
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
        assert!(read_table(invalid.path())
            .err()
            .unwrap()
            .to_string()
            .contains("integer"));

        let input = Scratch::holding(
            "mixed-groups.tsv",
            "proforma\tprotein_ids\tdecoy_group\nPEPTIDEK/2\tP1\t42\nPECTIDEK/2\tP2\t\n",
        );
        let table = read_table(input.path()).unwrap();
        let rows = table_rows(&table).unwrap();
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
        let table = read_table(input.path()).unwrap();
        let mut rows = table_rows(&table).unwrap();
        assert_eq!(add_decoys(&mut rows, Decoys::PseudoReverse), 0);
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
        let table = read_table(input.path()).unwrap();
        let mut rows = table_rows(&table).unwrap();
        assert_eq!(add_decoys(&mut rows, Decoys::PseudoReverse), 1);
        assert_eq!(rows.len(), 1);
        assert!(!rows[0].decoy);
    }

    #[test]
    fn charge_states_of_one_target_each_get_a_decoy() {
        let input = Scratch::holding(
            "two-charges.tsv",
            "proforma\tprotein_ids\nPEPTIDEK/2\tP1\nPEPTIDEK/3\tP1\n",
        );
        let table = read_table(input.path()).unwrap();
        let mut rows = table_rows(&table).unwrap();
        assert_eq!(add_decoys(&mut rows, Decoys::PseudoReverse), 0);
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
        let table = read_table(input.path()).unwrap();
        let mut rows = table_rows(&table).unwrap();
        assert_eq!(add_decoys(&mut rows, Decoys::Shuffle { seed: 7 }), 0);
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
        let shuffle = Decoys::Shuffle { seed: 42 };
        let mut request = request(Source::Table(input.path()), shuffle);
        request.prediction.ms_context = Some(&setting);
        let with_sidecar = LibraryFile {
            config_out: Some(sidecar.path()),
            ..file(out.path())
        };
        let stats = write_library(&request, &with_sidecar).unwrap();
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
        let peptides = [
            "PEC[UNIMOD:4]TIDEK",
            "PECTIDEK",
            "PECTDIEK",
            "<15N>LVNELTEFAK",
        ]
        .map(|proforma| Peptide::parse(proforma).unwrap());
        let entry = |index: usize, proteins| PeptideEntry {
            peptide: &peptides[index],
            proteins,
        };
        let group = |charge, members| DecoyGroup { charge, members };
        let both = vec!["P1".to_string(), "P2".to_string()];
        let groups = [
            group(2, GroupMembers::Target(entry(0, &both))),
            group(
                2,
                GroupMembers::Pair {
                    target: entry(1, &["P1"]),
                    decoy: entry(2, &["P1"]),
                },
            ),
            group(3, GroupMembers::Target(entry(0, &both))),
            group(2, GroupMembers::Target(entry(3, &["P3"]))),
        ];
        for decoys in [Decoys::PseudoReverse, Decoys::Shuffle { seed: 42 }] {
            let written = [Source::Table(input.path()), Source::Peptides(&groups)].map(|source| {
                let out = Scratch::new("same-peptides.mzspeclib.txt");
                let stats = write_library(&request(source, decoys), &file(out.path())).unwrap();
                assert_eq!((stats.proteins, stats.peptides), (3, 5));
                assert_eq!((stats.precursors, stats.decoys), (8, 4));
                std::fs::read_to_string(out.path()).unwrap()
            });
            let [table, memory] = &written;
            let (_, table) = table.split_once("<AttributeSet").unwrap();
            let (header, memory) = memory.split_once("<AttributeSet").unwrap();
            assert_eq!(memory, table);
            assert!(header.contains("value=in_memory_peptides\n"));
            assert!(!header.contains("inputs.sequence.path"));
            // Only a shuffle has a seed to record.
            let shuffled = decoys != Decoys::PseudoReverse;
            assert_eq!(header.contains("decoys.seed"), shuffled);
        }
    }

    #[test]
    fn in_memory_groups_may_be_partial_and_refused_input_leaves_the_output_alone() {
        let peptides = ["PECTDIEK", "PEPTIDEK"].map(|proforma| Peptide::parse(proforma).unwrap());
        let nameless: [&str; 0] = [];
        let lone_decoy = GroupMembers::Decoy(PeptideEntry {
            peptide: &peptides[0],
            proteins: &["P1"],
        });
        let target = |proteins| {
            GroupMembers::Target(PeptideEntry {
                peptide: &peptides[1],
                proteins,
            })
        };
        let group = |charge, members| DecoyGroup { charge, members };
        let out = Scratch::new("partial.mzspeclib.txt");
        let groups = [group(2, lone_decoy), group(2, target(&nameless))];
        write_library(
            &request(Source::Peptides(&groups), Decoys::PseudoReverse),
            &file(out.path()),
        )
        .unwrap();
        let library = std::fs::read_to_string(out.path()).unwrap();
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

        let refuse = |source: Source<'_>, reason: &str| {
            let out = Scratch::holding("refused.mzspeclib.txt", "the previous library");
            let request = request(source, Decoys::PseudoReverse);
            let error = write_library(&request, &file(out.path())).unwrap_err();
            assert!(format!("{error:#}").contains(reason), "{error:#}");
            let kept = std::fs::read_to_string(out.path()).unwrap();
            assert_eq!(kept, "the previous library");
        };
        let too_charged = [group(12, target(&nameless))];
        refuse(Source::Peptides(&too_charged), "charge 12 is out of range");
        let unnamed = [group(2, target(&["P1", ""]))];
        refuse(Source::Peptides(&unnamed), "empty protein name");
        refuse(Source::Peptides(&[]), "no peptides");
        // A TSV refuses the lone decoy, as a mistyped group.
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
            refuse(Source::Table(input.path()), reason);
        }
    }

    #[test]
    fn predicts_peptides_of_different_lengths_at_one_charge() {
        let input = Scratch::holding(
            "mixed-lengths.tsv",
            "proforma\tprotein_ids\nPEPTIDK/2\tP1\nPEPTIDEK/2\tP2\n",
        );
        let out = Scratch::new("mixed-lengths.mzspeclib.txt");
        let request = request(Source::Table(input.path()), Decoys::None);
        let stats = write_library(&request, &file(out.path())).unwrap();
        assert_eq!(stats.precursors, 2);
        let text = std::fs::read_to_string(out.path()).unwrap();
        assert!(text.contains("PEPTIDK/2"));
        assert!(text.contains("PEPTIDEK/2"));
    }

    #[test]
    fn a_list_honours_every_prediction_setting() {
        let input = Scratch::holding("setting.tsv", "proforma\tprotein_ids\nPEPTIDEK/2\tP1\n");
        let setting = MsContext::Factors {
            instrument: String::new(),
            detector: "FTMS".into(),
            fragmentation: "HCD".into(),
            energy: Some(27.0),
        };
        let spectrum = |ms_context, activation, chrom_context| {
            let out = Scratch::new("setting.mzspeclib.txt");
            let mut request = request(Source::Table(input.path()), Decoys::None);
            request.prediction.ms_context = ms_context;
            request.prediction.activation = activation;
            request.prediction.chrom_context = chrom_context;
            write_library(&request, &file(out.path())).unwrap();
            let text = std::fs::read_to_string(out.path()).unwrap();
            text.split_once("<Spectrum=1>").unwrap().1.to_string()
        };
        let peaks = |spectrum: &str| spectrum.split_once("<Peaks>").unwrap().1.to_string();
        let plain = spectrum(None, None, None);
        let with_setting = spectrum(Some(&setting), None, None);
        let activated = spectrum(None, Some("relu"), None);
        let gradient = spectrum(None, None, Some("prospect_tum_first_pool"));
        assert_ne!(peaks(&plain), peaks(&with_setting));
        assert_ne!(peaks(&plain), peaks(&activated));
        assert!(!plain.contains("MS:1000894|retention time="));
        assert!(gradient.contains("MS:1000894|retention time="));
    }
}
