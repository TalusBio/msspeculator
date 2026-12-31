//! Build a library from a list of peptides, read from a TSV or already in memory.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use msspeculator_core::builtin::digest_bytes;
use msspeculator_core::peptide::Peptide;

use crate::library::{load_model, run_supply, Entry, LibrarySink, LibraryStats, Role, Supply};
use crate::progress::{Phase, Reporter};
use crate::proteome::{ProteinIndex, Span};
use crate::provenance::{LibraryProvenance, Output};
use crate::request::{DecoyGroup, LibraryRequest, PeptideEntry};

/// A source that lists its peptides, as opposed to a FASTA to digest.
pub(crate) enum List<'a> {
    Table(&'a Path),
    Groups(&'a [DecoyGroup<'a>]),
}

struct Row<'a> {
    peptide: Cow<'a, Peptide>,
    charge: i64,
    proteins: Span,
    decoy: bool,
    group: usize,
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

fn group_rows<'a>(groups: &'a [DecoyGroup<'a>], names: &mut ProteinIndex) -> Result<Vec<Row<'a>>> {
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
            proteins: names.list(proteins)?,
            decoy,
            group,
        });
    }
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

fn read_table(path: &Path, names: &mut ProteinIndex) -> Result<Vec<Row<'static>>> {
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
        let proteins: Vec<&str> = fields[proteins_col].split(';').map(str::trim).collect();
        if proteins.contains(&"") {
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
        rows.push(Row {
            peptide: Cow::Owned(peptide),
            charge,
            proteins: names.list(&proteins)?,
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
    validate_groups(&rows)?;
    Ok(rows)
}

/// Every listed peptidoform and charge, none of them twice.
fn listed_precursors(rows: &[Row<'_>]) -> Result<HashSet<(String, i64)>> {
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
    Ok(identities)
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

/// The sequences that are not free to become a decoy, each with the one target sequence that may
/// have it nonetheless: the target of a supplied decoy, at another charge or in another form.
/// Nobody may have the sequence of a target. Sorted.
fn reserved_sequences<'r>(rows: &'r [Row<'_>]) -> Vec<(&'r str, Option<&'r str>)> {
    let targets: HashMap<usize, &str> = rows
        .iter()
        .filter(|row| !row.decoy)
        .map(|row| (row.group, row.peptide.sequence.as_str()))
        .collect();
    let mut reserved: Vec<_> = rows
        .iter()
        .filter_map(|row| {
            let sequence = row.peptide.sequence.as_str();
            match (row.decoy, targets.get(&row.group)) {
                (false, _) => Some((sequence, None)),
                (true, Some(&target)) => Some((sequence, Some(target))),
                // Supplied alone, so whose decoy it is is not known.
                (true, None) => None,
            }
        })
        .collect();
    reserved.sort_unstable();
    reserved.dedup();
    reserved
}

/// Predict exactly the listed peptides, plus the decoys asked for.
pub(crate) fn run_list(
    request: &LibraryRequest<'_>,
    list: List<'_>,
    output: Option<Output>,
    make_sink: impl FnOnce(&LibraryProvenance) -> Result<Box<dyn LibrarySink>>,
) -> Result<(LibraryStats, LibraryProvenance)> {
    let reporter = Reporter::new(request.progress);
    reporter.at(Phase::Digesting, 0, 0);
    let started = Instant::now();
    let mut names = ProteinIndex::default();
    let mut rows = match list {
        List::Table(path) => read_table(path, &mut names)?,
        List::Groups(groups) => group_rows(groups, &mut names)?,
    };
    let listed = listed_precursors(&rows)?;
    rows.sort_by(|a, b| a.peptide.sequence.cmp(&b.peptide.sequence));
    let names = names.finish();
    let reserved = reserved_sequences(&rows);
    let taken = |target: &str, decoy: &str| {
        let first = reserved.partition_point(|(sequence, _)| *sequence < decoy);
        reserved[first..]
            .iter()
            .take_while(|(sequence, _)| *sequence == decoy)
            .any(|(_, owner)| *owner != Some(target))
    };
    let decoys = rows.iter().filter(|row| row.decoy);
    let paired: HashSet<usize> = decoys.map(|row| row.group).collect();
    let stats = LibraryStats {
        proteins: names.len(),
        peptides: rows.len(),
        digest: started.elapsed(),
        ..LibraryStats::default()
    };
    reporter.at(Phase::Digesting, 1, 1);
    let model = load_model(&request.prediction, &reporter)?;
    for row in &rows {
        let limits = &model.artifact.meta.config;
        limits.check_precursor(&row.peptide, row.charge)?;
    }
    let supply = Supply {
        stats,
        mz_range: None,
        taken: &taken,
        listed: &listed,
    };
    run_supply(
        request,
        supply,
        model,
        &reporter,
        output,
        make_sink,
        |emit| {
            for (done, row) in rows.iter().enumerate() {
                reporter.at(Phase::Predicting, done as u64, rows.len() as u64);
                let entry = Entry {
                    peptide: Cow::Borrowed(&*row.peptide),
                    charges: std::slice::from_ref(&row.charge),
                    proteins: names.at(row.proteins),
                    group: Some(row.group),
                    role: match (row.decoy, paired.contains(&row.group)) {
                        (true, _) => Role::Decoy,
                        (false, true) => Role::PairedTarget,
                        (false, false) => Role::Target,
                    },
                };
                if !emit(entry)? {
                    break;
                }
            }
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::tests::{fasta_request, file, pairs};
    use crate::library::{write_library, LibraryFile};
    use crate::request::{Decoys, GroupMembers, Source};
    use crate::scratch::Scratch;
    use msspeculator_core::MsContext;

    fn request(source: Source<'_>, decoys: Decoys) -> LibraryRequest<'_> {
        LibraryRequest {
            source,
            decoys,
            ..fasta_request(Path::new("unused"))
        }
    }

    fn table(rows: &str) -> Scratch {
        let header = "proforma\tprotein_ids\tdecoy\tdecoy_group";
        Scratch::holding("list.tsv", &format!("{header}\n{rows}"))
    }

    /// Every target of the request, each with the decoy of its group.
    fn decoys_of(request: &LibraryRequest<'_>) -> Vec<(String, i64, Option<String>)> {
        let rows = pairs(request);
        let (decoys, targets): (Vec<_>, Vec<_>) = rows.into_iter().partition(|row| row.2);
        let decoy_of = |group, charge| {
            let mut own = decoys.iter().filter(|decoy| decoy.3 == group);
            let decoy = own.next().map(|decoy| decoy.0.clone());
            assert!(own.all(|_| false), "two decoys in group {group:?}");
            assert!(decoys.iter().all(|d| d.3 != group || d.1 == charge));
            decoy
        };
        let targets = targets.into_iter();
        targets
            .map(|(target, charge, _, group)| (target, charge, decoy_of(group, charge)))
            .collect()
    }

    /// `PEPTIDEMR` and `PMEDITPER` are each other's reversal; `GAAMK` and `GAMAK` compete for one
    /// free shuffle.
    #[test]
    fn a_list_gets_the_decoys_a_fasta_with_its_targets_gets() {
        let fasta = Scratch::holding(
            "same-targets.fasta",
            ">P1\nGAAMKSEMDLVK\n>P2\nGAMAKSLDMEVK\n>P3\nPEPTIDEMR\n>P4\nPMEDITPER\n",
        );
        let variable = ["M[UNIMOD:35]".to_string()];
        for decoys in [Decoys::PseudoReverse, Decoys::Shuffle { seed: 7 }] {
            let mut digested = fasta_request(fasta.path());
            digested.decoys = decoys;
            let (digestion, modifications, precursors) = digested.fasta_mut();
            (digestion.min_length, digestion.max_length) = (5, 20);
            (modifications.variable, modifications.max_variable) = (&variable, 1);
            precursors.max_charge = 3;
            let expected = decoys_of(&digested);
            assert!(expected.iter().any(|(_, _, decoy)| decoy.is_none()));
            assert!(expected.iter().any(|(_, _, decoy)| decoy.is_some()));

            // Backwards, so nothing depends on the order of the rows.
            let targets = expected.iter().rev();
            let rows: String = targets
                .map(|(target, charge, _)| format!("{target}/{charge}\tP\t\t\n"))
                .collect();
            let input = table(&rows);
            let listed = decoys_of(&request(Source::Table(input.path()), decoys));
            assert_eq!(listed, expected);
        }
    }

    #[test]
    fn a_supplied_decoy_leaves_its_sequence_to_the_other_precursors_of_its_target() {
        let input = table(
            "PEPTIDEK/2\tP1\tfalse\t1\n\
             PEDITPEK/2\tP1\ttrue\t1\n\
             PEPTIDEK/3\tP1\tfalse\t2\n\
             PEPT[UNIMOD:21]IDEK/2\tP1\tfalse\t3\n\
             LMNSTVWK/2\tP2\tfalse\t4\n\
             LSAMPGEK/2\tP2\ttrue\t4\n\
             LEGPMASK/2\tP3\tfalse\t5\n",
        );
        let reversed = decoys_of(&request(Source::Table(input.path()), Decoys::PseudoReverse));
        let expected = [
            // Its reversal is the supplied decoy of another target.
            ("LEGPMASK", 2, None),
            ("LMNSTVWK", 2, Some("LSAMPGEK")),
            ("PEPTIDEK", 2, Some("PEDITPEK")),
            ("PEPTIDEK", 3, Some("PEDITPEK")),
            ("PEPT[UNIMOD:21]IDEK", 2, Some("PEDIT[UNIMOD:21]PEK")),
        ]
        .map(|(target, charge, decoy)| (target.to_string(), charge, decoy.map(String::from)));
        assert_eq!(reversed, expected);
    }

    /// A program that completes a library supplies the decoys it has without their targets.
    #[test]
    fn a_generated_decoy_never_repeats_a_listed_precursor() {
        let [target, decoy] = ["PEPTIDEK", "PEDITPEK"].map(|text| Peptide::parse(text).unwrap());
        let entry = |peptide| PeptideEntry {
            peptide,
            proteins: &["P1"],
        };
        let group = |charge, members| DecoyGroup { charge, members };
        let groups = [
            group(2, GroupMembers::Decoy(entry(&decoy))),
            group(2, GroupMembers::Target(entry(&target))),
            group(3, GroupMembers::Target(entry(&target))),
        ];
        let rows = pairs(&request(Source::Peptides(&groups), Decoys::PseudoReverse));
        let expected = [
            ("PEDITPEK", 2, true, Some(1)),
            ("PEDITPEK", 3, true, Some(3)),
            ("PEPTIDEK", 2, false, Some(2)),
            ("PEPTIDEK", 3, false, Some(3)),
        ]
        .map(|(proforma, charge, decoy, group)| (proforma.to_string(), charge, decoy, group));
        assert_eq!(rows, expected);
    }

    #[test]
    fn targets_without_a_group_get_one_past_the_declared_ones() {
        let input = table("PEPTIDEK/2\tP1\t\t42\nPECTIDEK/2\tP2\t\t\n");
        let rows = pairs(&request(Source::Table(input.path()), Decoys::None));
        let groups: Vec<_> = rows.iter().map(|row| (row.0.as_str(), row.3)).collect();
        assert_eq!(groups, [("PECTIDEK", Some(43)), ("PEPTIDEK", Some(42))]);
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
        let [table, memory] = [Source::Table(input.path()), Source::Peptides(&groups)]
            .map(|source| pairs(&request(source, Decoys::Shuffle { seed: 42 })));
        assert_eq!(memory.len(), 8);
        assert_eq!(memory, table);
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

        let too_charged = [group(12, target(&nameless))];
        // A TSV refuses the lone decoy, as a mistyped group.
        let lone = table("PECTDIEK/2\tP1\ttrue\t1\n");
        let massless = table("AAXGEFK/2\tP1\tfalse\t1\n");
        let misnumbered = table("PEPTIDEK/2\tP1\tfalse\tpair-1\n");
        for (source, reason) in [
            (Source::Peptides(&too_charged), "charge 12 is out of range"),
            (Source::Table(lone.path()), "needs one target"),
            (Source::Table(massless.path()), "unsupported residue"),
            (Source::Table(misnumbered.path()), "integer"),
        ] {
            let out = Scratch::holding("refused.mzspeclib.txt", "the previous library");
            let request = request(source, Decoys::PseudoReverse);
            let error = write_library(&request, &file(out.path())).unwrap_err();
            assert!(format!("{error:#}").contains(reason), "{error:#}");
            let kept = std::fs::read_to_string(out.path()).unwrap();
            assert_eq!(kept, "the previous library");
        }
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
