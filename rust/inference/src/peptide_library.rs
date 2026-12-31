//! Build a library from a list of peptides, read from a TSV or already in memory.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::num::ParseIntError;
use std::path::{Path, PathBuf};
use std::time::Instant;

use msspeculator_core::artifact::UnsupportedPrecursor;
use msspeculator_core::builtin::digest_bytes;
use msspeculator_core::peptide::{Peptide, PeptideError};
use msspeculator_core::proforma::ProformaError;

use crate::error::{LibraryError, StreamError};
use crate::library::{load_model, run_supply, Entry, LibrarySink, LibraryStats, Role, Supply};
use crate::progress::{Phase, Reporter};
use crate::proteome::{ProteinIndex, Span, TooManyProteins};
use crate::provenance::{LibraryProvenance, Output};
use crate::request::{DecoyGroup, LibraryRequest, PeptideEntry};

/// Why a list of peptides cannot be predicted.
#[derive(Debug, thiserror::Error)]
pub enum PeptideListError {
    #[error("opening peptides {}", path.display())]
    Open {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("peptide TSV is empty")]
    EmptyTable,
    #[error("peptide TSV needs {column} column")]
    MissingColumn { column: &'static str },
    #[error("peptide TSV line {line}")]
    Line {
        line: usize,
        source: Box<PeptideRowError>,
    },
    /// Counted from 1, like the decoy groups in the library.
    #[error("peptide group {group}")]
    Group {
        group: usize,
        source: Box<PeptideRowError>,
    },
    #[error("no peptides to predict")]
    NoPeptides,
    #[error("no numeric decoy_group IDs remain for ungrouped targets")]
    NoGroupIdsLeft,
    #[error("duplicate charged peptide in input: {peptide}/{charge}")]
    Duplicate { peptide: String, charge: i64 },
    #[error("decoy_group {group} mixes charge states")]
    MixedCharges { group: usize },
    #[error(
        "decoy_group {group} needs one target and at most one decoy; got {targets} targets and \
         {decoys} decoys"
    )]
    GroupMembers {
        group: usize,
        targets: usize,
        decoys: usize,
    },
    #[error(transparent)]
    TooManyProteins(#[from] TooManyProteins),
    #[error(transparent)]
    Unsupported(#[from] UnsupportedPrecursor),
}

/// What is wrong with one listed peptide.
#[derive(Debug, thiserror::Error)]
pub enum PeptideRowError {
    #[error(transparent)]
    Read(#[from] std::io::Error),
    #[error("expected {expected} columns, got {found}")]
    Columns { expected: usize, found: usize },
    #[error("proforma must include charge, e.g. PEPTIDEK/2")]
    NoCharge,
    #[error("invalid charge in {notation:?}")]
    Charge {
        notation: String,
        source: ParseIntError,
    },
    #[error(transparent)]
    Proforma(#[from] ProformaError),
    #[error("empty protein name; protein_ids lists names separated by semicolons")]
    EmptyProtein,
    #[error("invalid decoy {value:?}; use true or false")]
    Decoy { value: String },
    #[error("a supplied decoy needs decoy_group")]
    DecoyWithoutGroup,
    #[error("decoy_group {value:?} must be an integer")]
    GroupId {
        value: String,
        source: ParseIntError,
    },
    #[error("unsupported peptide {peptide}")]
    Unsupported {
        peptide: String,
        source: PeptideError,
    },
}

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
fn check_mass(peptide: &Peptide) -> Result<(), PeptideRowError> {
    match peptide.residue_masses() {
        Ok(_) => Ok(()),
        Err(source) => Err(PeptideRowError::Unsupported {
            peptide: peptide.modified_sequence(),
            source,
        }),
    }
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

fn group_rows<'a>(
    groups: &'a [DecoyGroup<'a>],
    names: &mut ProteinIndex,
) -> Result<Vec<Row<'a>>, PeptideListError> {
    if groups.is_empty() {
        return Err(PeptideListError::NoPeptides);
    }
    let mut rows = Vec::with_capacity(groups.len());
    for (group, charge, PeptideEntry { peptide, proteins }, decoy) in entries(groups) {
        let refused = |source| PeptideListError::Group {
            group,
            source: Box::new(source),
        };
        check_mass(peptide).map_err(refused)?;
        let mut unnamed = false;
        proteins.each(&mut |name| unnamed |= name.is_empty());
        if unnamed {
            return Err(refused(PeptideRowError::EmptyProtein));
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
pub(crate) fn digest_groups(groups: &[DecoyGroup<'_>]) -> String {
    let mut listing = Vec::new();
    for (group, charge, PeptideEntry { peptide, proteins }, decoy) in entries(groups) {
        let mut names = Vec::new();
        proteins.each(&mut |name| names.push(name.to_string()));
        let identity = (peptide.modified_sequence(), charge, names, decoy, group);
        serde_json::to_writer(&mut listing, &identity).expect("strings and numbers are JSON");
        listing.push(b'\n');
    }
    digest_bytes(&listing)
}

/// Where a table has its columns.
struct Columns {
    count: usize,
    proforma: usize,
    proteins: usize,
    decoy: Option<usize>,
    group: Option<usize>,
}

impl Columns {
    fn find(header: &str) -> Result<Self, PeptideListError> {
        let columns: Vec<&str> = header.trim_end_matches('\r').split('\t').collect();
        let find = |column: &str| columns.iter().position(|name| *name == column);
        let need = |column| find(column).ok_or(PeptideListError::MissingColumn { column });
        Ok(Self {
            count: columns.len(),
            proforma: need("proforma")?,
            proteins: need("protein_ids")?,
            decoy: find("decoy"),
            group: find("decoy_group"),
        })
    }
}

/// One line of a table.
struct Listed<'l> {
    peptide: Peptide,
    charge: i64,
    proteins: Vec<&'l str>,
    decoy: bool,
    group: Option<usize>,
}

fn parse_line<'l>(line: &'l str, columns: &Columns) -> Result<Listed<'l>, PeptideRowError> {
    let fields: Vec<&str> = line.trim_end_matches('\r').split('\t').collect();
    if fields.len() != columns.count {
        return Err(PeptideRowError::Columns {
            expected: columns.count,
            found: fields.len(),
        });
    }
    let notation = fields[columns.proforma];
    let (sequence, charge) = notation.rsplit_once('/').ok_or(PeptideRowError::NoCharge)?;
    let charge = charge.parse().map_err(|source| PeptideRowError::Charge {
        notation: notation.to_string(),
        source,
    })?;
    let peptide = Peptide::parse(sequence)?;
    let proteins: Vec<&str> = fields[columns.proteins].split(';').map(str::trim).collect();
    if proteins.contains(&"") {
        return Err(PeptideRowError::EmptyProtein);
    }
    let decoy = match columns.decoy.map_or("", |i| fields[i].trim()) {
        "" | "0" | "false" => false,
        "1" | "true" => true,
        value => {
            return Err(PeptideRowError::Decoy {
                value: value.to_string(),
            })
        }
    };
    let group = match columns.group.map_or("", |i| fields[i].trim()) {
        "" if decoy => return Err(PeptideRowError::DecoyWithoutGroup),
        "" => None,
        value => Some(value.parse().map_err(|source| PeptideRowError::GroupId {
            value: value.to_string(),
            source,
        })?),
    };
    check_mass(&peptide)?;
    Ok(Listed {
        peptide,
        charge,
        proteins,
        decoy,
        group,
    })
}

fn read_table(
    path: &Path,
    names: &mut ProteinIndex,
) -> Result<Vec<Row<'static>>, PeptideListError> {
    let file = File::open(path).map_err(|source| PeptideListError::Open {
        path: path.to_path_buf(),
        source,
    })?;
    let mut lines = (1..).zip(BufReader::new(file).lines());
    let refused = |line, source| PeptideListError::Line {
        line,
        source: Box::new(source),
    };
    let (line_no, header) = lines.next().ok_or(PeptideListError::EmptyTable)?;
    let header = header.map_err(|source| refused(line_no, source.into()))?;
    let columns = Columns::find(&header)?;
    let mut rows = Vec::new();
    let mut ungrouped = Vec::new();
    let mut max_declared_group = 0usize;
    for (line_no, line) in lines {
        let line = line.map_err(|source| refused(line_no, source.into()))?;
        let Listed {
            peptide,
            charge,
            proteins,
            decoy,
            group,
        } = parse_line(&line, &columns).map_err(|source| refused(line_no, source))?;
        if let Some(group) = group {
            max_declared_group = max_declared_group.max(group);
        } else {
            ungrouped.push(rows.len());
        }
        rows.push(Row {
            peptide: Cow::Owned(peptide),
            charge,
            proteins: names.list(&proteins)?,
            decoy,
            group: group.unwrap_or(0),
        });
    }
    if rows.is_empty() {
        return Err(PeptideListError::NoPeptides);
    }
    for (offset, index) in ungrouped.into_iter().enumerate() {
        rows[index].group = max_declared_group
            .checked_add(offset + 1)
            .ok_or(PeptideListError::NoGroupIdsLeft)?;
    }
    validate_groups(&rows)?;
    Ok(rows)
}

/// Every listed peptidoform and charge, none of them twice.
fn listed_precursors(rows: &[Row<'_>]) -> Result<HashSet<(String, i64)>, PeptideListError> {
    let mut identities = HashSet::with_capacity(rows.len());
    for row in rows {
        let identity = (row.peptide.modified_sequence(), row.charge);
        if !identities.insert(identity) {
            return Err(PeptideListError::Duplicate {
                peptide: row.peptide.modified_sequence(),
                charge: row.charge,
            });
        }
    }
    Ok(identities)
}

/// A declared group without its target is a mistyped ID, so a TSV cannot hold a lone decoy.
fn validate_groups(rows: &[Row<'_>]) -> Result<(), PeptideListError> {
    let mut groups: HashMap<usize, (usize, usize, i64)> = HashMap::new();
    for row in rows {
        let entry = groups.entry(row.group).or_insert((0, 0, row.charge));
        if entry.2 != row.charge {
            return Err(PeptideListError::MixedCharges { group: row.group });
        }
        if row.decoy {
            entry.1 += 1;
        } else {
            entry.0 += 1;
        }
    }
    for (group, (targets, decoys, _)) in groups {
        if targets != 1 || decoys > 1 {
            return Err(PeptideListError::GroupMembers {
                group,
                targets,
                decoys,
            });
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
pub(crate) fn run_list<S: LibrarySink>(
    request: &LibraryRequest<'_>,
    list: List<'_>,
    output: Option<Output>,
    make_sink: impl FnOnce(&LibraryProvenance) -> Result<S, S::Error>,
) -> Result<(LibraryStats, LibraryProvenance), StreamError<S::Error>> {
    let reporter = Reporter::new(request.progress);
    reporter.at(Phase::Digesting, 0, 0);
    let started = Instant::now();
    let mut names = ProteinIndex::default();
    let rows = match list {
        List::Table(path) => read_table(path, &mut names),
        List::Groups(groups) => group_rows(groups, &mut names),
    };
    let mut rows = rows.map_err(LibraryError::from)?;
    let listed = listed_precursors(&rows).map_err(LibraryError::from)?;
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
        limits
            .check_precursor(&row.peptide, row.charge)
            .map_err(|error| LibraryError::Peptides(error.into()))?;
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
    use crate::error::WriteError;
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

        fn refusal(source: Source<'_>) -> PeptideListError {
            let out = Scratch::holding("refused.mzspeclib.txt", "the previous library");
            let request = request(source, Decoys::PseudoReverse);
            let error = write_library(&request, &file(out.path())).unwrap_err();
            let kept = std::fs::read_to_string(out.path()).unwrap();
            assert_eq!(kept, "the previous library");
            match error {
                WriteError::Library(LibraryError::Peptides(error)) => error,
                other => panic!("{other}"),
            }
        }
        let refused_row = |row| match refusal(Source::Table(table(row).path())) {
            PeptideListError::Line { line: 2, source } => *source,
            other => panic!("{other}"),
        };
        let too_charged = [group(12, target(&nameless))];
        assert!(matches!(
            refusal(Source::Peptides(&too_charged)),
            PeptideListError::Unsupported(UnsupportedPrecursor { charge: 12, .. })
        ));
        // A TSV refuses the lone decoy, as a mistyped group.
        let lone = table("PECTDIEK/2\tP1\ttrue\t1\n");
        assert!(matches!(
            refusal(Source::Table(lone.path())),
            PeptideListError::GroupMembers { targets: 0, .. }
        ));
        assert!(matches!(
            refused_row("AAXGEFK/2\tP1\tfalse\t1\n"),
            PeptideRowError::Unsupported { .. }
        ));
        assert!(matches!(
            refused_row("PEPTIDEK/2\tP1\tfalse\tpair-1\n"),
            PeptideRowError::GroupId { .. }
        ));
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
