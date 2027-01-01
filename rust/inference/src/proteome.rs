//! The FASTA and the peptides it digests to, stored as one blob and a table of locations.
//!
//! A tryptic digest of a proteome produces far more peptides than the proteome has residues, and
//! almost every one of them is a substring of something already in memory. Storing each as its
//! own `String`, mapped to a set of owned accession strings, spends hundreds of megabytes
//! restating bytes the FASTA already holds. Here a peptide is two `u32` offsets into one shared
//! blob, and its proteins are `u32` indices into one shared table.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::progress::{Phase, Reporter};
use crate::request::Digestion;

const VALID_AA: &str = "GASPVTCLINDQKEMHFRYW";

/// Why a FASTA has no digest.
#[derive(Debug, thiserror::Error)]
pub enum FastaError {
    #[error("opening FASTA {}", path.display())]
    Open {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("reading {}:{line}", path.display())]
    Read {
        path: PathBuf,
        line: usize,
        source: std::io::Error,
    },
    #[error("{}:{line} has an empty FASTA header", path.display())]
    EmptyHeader { path: PathBuf, line: usize },
    #[error("{}:{line} has sequence before the first FASTA header", path.display())]
    SequenceBeforeHeader { path: PathBuf, line: usize },
    #[error("FASTA {} contains no records", path.display())]
    NoRecords { path: PathBuf },
    #[error("FASTA digest produced no peptides")]
    NoPeptides,
    #[error(
        "FASTA holds more than {} residues, which is more than this digest can address",
        u32::MAX
    )]
    TooManyResidues,
    #[error(transparent)]
    TooManyProteins(#[from] TooManyProteins),
}

/// More proteins, or memberships of peptides in them, than fit the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "the input lists more than {} proteins, which is more than one library can address",
    u32::MAX
)]
pub struct TooManyProteins;

/// Prefixed onto every protein of a decoy spectrum, which is the convention every search engine
/// reads. Never stored: it is applied when a [`FastaId`] is written.
pub(crate) const DECOY_PREFIX: &str = "DECOY_";

/// One protein as the FASTA identified it: the first whitespace-delimited token of a description
/// line, unparsed.
///
/// Deliberately not called an accession, a name, or a symbol. For a UniProt FASTA this holds
/// `sp|P00001|A_HUMAN`, which is a database, an accession and an entry name run together; calling
/// that any one of them would be wrong, and the four candidate meanings collide badly enough
/// already. Whatever the header said is what a consumer gets back.
///
/// Borrows rather than owns, and applies the decoy prefix while writing rather than while
/// storing, so a peptide in ten proteins costs no allocation at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastaId<'a> {
    prefix: &'static str,
    id: &'a str,
}

impl std::fmt::Display for FastaId<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.prefix)?;
        f.write_str(self.id)
    }
}

/// The names of the proteins one peptide came from.
///
/// Anything that can be iterated by reference for strings is one: an array, a `Vec<String>`, or a
/// caller's own type.
///
/// ```
/// use msspeculator_inference::ProteinNames;
///
/// /// Indices into a table the caller shares between peptides.
/// struct Picked<'t> {
///     table: &'t [String],
///     members: Vec<usize>,
/// }
///
/// impl<'x> IntoIterator for &'x Picked<'_> {
///     type Item = &'x String;
///     type IntoIter = Box<dyn Iterator<Item = &'x String> + 'x>;
///     fn into_iter(self) -> Self::IntoIter {
///         Box::new(self.members.iter().map(|&member| &self.table[member]))
///     }
/// }
///
/// let table = ["P1", "P2", "P3"].map(String::from);
/// let picked = Picked { table: &table, members: vec![0, 2] };
/// let proteins: &dyn ProteinNames = &picked;
/// let mut names = Vec::new();
/// proteins.each(&mut |name| names.push(name.to_string()));
/// assert_eq!(names, ["P1", "P3"]);
/// ```
///
/// The names are only copied into the library: they do not affect prediction, decoy groups or
/// which decoys are generated. There may be none, but an empty string is refused. They may be
/// walked more than once, and must be the same each time. A generated decoy carries its target's
/// names, each prefixed with `DECOY_`.
pub trait ProteinNames {
    fn each(&self, visit: &mut dyn FnMut(&str));
}

impl<T> ProteinNames for T
where
    for<'x> &'x T: IntoIterator,
    for<'x> <&'x T as IntoIterator>::Item: AsRef<str>,
{
    fn each(&self, visit: &mut dyn FnMut(&str)) {
        for name in self {
            visit(name.as_ref());
        }
    }
}

/// The proteins of one spectrum, with the decoy prefix where it applies.
///
/// A list rather than a joined string. DIA-NN's `;` separator is a property of that one format,
/// so only its writer should have to know about it; a group that arrives pre-joined has to be
/// split apart again by everything else, on a delimiter a FASTA identifier is free to contain.
#[derive(Clone, Copy)]
pub struct ProteinGroup<'a> {
    names: &'a dyn ProteinNames,
    prefix: &'static str,
}

impl<'a> ProteinGroup<'a> {
    /// Build a group, for a caller assembling a [`SpectrumRow`](crate::SpectrumRow) itself.
    /// `decoy` prefixes every name with `DECOY_`.
    pub fn new(names: &'a dyn ProteinNames, decoy: bool) -> Self {
        Self {
            names,
            prefix: if decoy { DECOY_PREFIX } else { "" },
        }
    }

    /// Visit the proteins in the order given. A FASTA build orders them by identifier.
    pub fn each(self, mut visit: impl FnMut(FastaId<'_>)) {
        self.names.each(&mut |id| {
            visit(FastaId {
                prefix: self.prefix,
                id,
            });
        });
    }
}

/// A half-open range of residues, as offsets into [`Proteome::residues`].
///
/// `u32` rather than `usize`, which halves the table and caps a run at four billion residues:
/// about four hundred times the human proteome, and checked rather than wrapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    start: u32,
    end: u32,
}

/// Every protein sequence in one allocation.
struct Proteome {
    /// All residues concatenated, uppercased, with no separators between proteins.
    residues: String,
}

impl Proteome {
    fn slice(&self, span: Span) -> &str {
        &self.residues[span.start as usize..span.end as usize]
    }
}

/// Protein names, each held once, and the lists of them peptides refer to.
#[derive(Default)]
pub(crate) struct ProteinTable {
    names: Vec<String>,
    /// Every peptide's protein indices, concatenated: one allocation, not one per peptide.
    memberships: Vec<u32>,
}

impl ProteinTable {
    pub(crate) fn len(&self) -> usize {
        self.names.len()
    }

    /// The names of the list at `span`.
    pub(crate) fn at(&self, span: Span) -> Proteins<'_> {
        Proteins { table: self, span }
    }
}

/// One peptide's proteins in a shared table.
#[derive(Clone, Copy)]
pub(crate) struct Proteins<'a> {
    table: &'a ProteinTable,
    span: Span,
}

impl ProteinNames for Proteins<'_> {
    fn each(&self, visit: &mut dyn FnMut(&str)) {
        for &member in &self.table.memberships[self.span.start as usize..self.span.end as usize] {
            visit(&self.table.names[member as usize]);
        }
    }
}

/// A [`ProteinTable`] being filled, one index per distinct name.
#[derive(Default)]
pub(crate) struct ProteinIndex {
    table: ProteinTable,
    by_name: HashMap<String, u32>,
}

impl ProteinIndex {
    fn index(&mut self, name: &str) -> Result<u32, TooManyProteins> {
        if let Some(&protein) = self.by_name.get(name) {
            return Ok(protein);
        }
        let protein = u32::try_from(self.table.names.len()).map_err(|_| TooManyProteins)?;
        self.by_name.insert(name.to_string(), protein);
        self.table.names.push(name.to_string());
        Ok(protein)
    }

    /// Add one peptide's list of names.
    pub(crate) fn list(&mut self, names: &dyn ProteinNames) -> Result<Span, TooManyProteins> {
        let position = |table: &ProteinTable| {
            u32::try_from(table.memberships.len()).map_err(|_| TooManyProteins)
        };
        let start = position(&self.table)?;
        let mut added = Ok(());
        names.each(&mut |name| {
            if added.is_ok() {
                added = self
                    .index(name)
                    .map(|protein| self.table.memberships.push(protein));
            }
        });
        added?;
        let end = position(&self.table)?;
        Ok(Span { start, end })
    }

    pub(crate) fn finish(self) -> ProteinTable {
        self.table
    }
}

/// One distinct peptide sequence and the proteins it came from.
struct DigestedPeptide {
    /// Where the residues are, in [`Proteome::residues`].
    residues: Span,
    /// Where this peptide's protein indices are, in [`ProteinTable::memberships`].
    proteins: Span,
}

/// A FASTA and its tryptic digest.
pub(crate) struct Digest {
    proteome: Proteome,
    /// FASTA records read, which a repeated identifier makes larger than the identifier table.
    records: usize,
    /// One entry per distinct peptide sequence, ordered by residues. The order is what makes a
    /// rerun assign the same decoy pair ids to the same peptides.
    peptides: Vec<DigestedPeptide>,
    proteins: ProteinTable,
}

impl Digest {
    /// Read a FASTA and digest it, reporting bytes consumed as it goes.
    ///
    /// Digesting during the read rather than after it means the file is never held twice: a
    /// record's residues go straight into the blob, and the peptides it yields are recorded as
    /// spans before the next record is read. Grouping the spans by sequence happens once at the
    /// end, on a table that holds no strings at all.
    pub(crate) fn read(
        path: &Path,
        rules: &Digestion,
        reporter: &Reporter<'_>,
    ) -> Result<Self, FastaError> {
        let file = File::open(path).map_err(|source| FastaError::Open {
            path: path.to_path_buf(),
            source,
        })?;
        // The progress denominator, read once. A file whose length will not come back still
        // digests; it reports against zero, which `Progress::fraction` answers as 0.0.
        let total = file.metadata().map(|meta| meta.len()).unwrap_or(0);
        // The opening update, before a byte is read. The in-loop report only fires when a header
        // closes the previous protein, so without this one the first thing a caller hears is the
        // sixty-fourth protein and its bar appears partway along.
        reporter.at(Phase::Digesting, 0, total);
        let mut reader = BufReader::new(file);

        let mut builder = Builder::new(rules);
        let mut id: Option<String> = None;
        let mut seq = String::new();
        let mut consumed = 0u64;
        let mut line_no = 0usize;
        let mut line = String::new();
        // `read_line` rather than `lines()`, so `consumed` counts the bytes the file holds rather
        // than the bytes left over after a split has discarded every line ending.
        loop {
            line.clear();
            let read = reader
                .read_line(&mut line)
                .map_err(|source| FastaError::Read {
                    path: path.to_path_buf(),
                    line: line_no + 1,
                    source,
                })?;
            if read == 0 {
                break;
            }
            consumed += read as u64;
            line_no += 1;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(header) = trimmed.strip_prefix('>') {
                let accession = header
                    .split_whitespace()
                    .next()
                    .ok_or_else(|| FastaError::EmptyHeader {
                        path: path.to_path_buf(),
                        line: line_no,
                    })?
                    .to_string();
                if let Some(previous) = id.replace(accession) {
                    builder.protein(&previous, &seq)?;
                    seq.clear();
                    reporter.at(Phase::Digesting, consumed, total);
                }
            } else {
                if id.is_none() {
                    return Err(FastaError::SequenceBeforeHeader {
                        path: path.to_path_buf(),
                        line: line_no,
                    });
                }
                seq.push_str(&trimmed.to_ascii_uppercase());
            }
        }
        if let Some(id) = id {
            builder.protein(&id, &seq)?;
        }
        let digest = builder.finish(path)?;
        reporter.at(Phase::Digesting, total, total);
        Ok(digest)
    }

    pub(crate) fn proteins(&self) -> usize {
        self.records
    }

    /// Distinct peptide sequences.
    pub(crate) fn len(&self) -> usize {
        self.peptides.len()
    }

    /// Every peptide sequence and its proteins, ordered by sequence.
    pub(crate) fn peptides(&self) -> impl Iterator<Item = (&str, Proteins<'_>)> {
        self.peptides.iter().map(|peptide| {
            (
                self.proteome.slice(peptide.residues),
                self.proteins.at(peptide.proteins),
            )
        })
    }

    /// The longest peptide, or `None` for a digest that produced none.
    pub(crate) fn longest(&self) -> Option<&str> {
        let length = |peptide: &&DigestedPeptide| peptide.residues.end - peptide.residues.start;
        let longest = self.peptides.iter().max_by_key(length)?;
        Some(self.proteome.slice(longest.residues))
    }

    /// Whether the digest produced this exact sequence.
    pub(crate) fn contains(&self, sequence: &str) -> bool {
        self.peptides
            .binary_search_by(|peptide| self.proteome.slice(peptide.residues).cmp(sequence))
            .is_ok()
    }
}

/// Accumulates the blob and the ungrouped peptide table while the FASTA is being read.
struct Builder<'a> {
    rules: &'a Digestion,
    proteome: Proteome,
    /// Every tryptic peptide the digest found, with the protein it came from, before grouping.
    /// Duplicates are expected: grouping them is what discovers a shared peptide.
    found: Vec<(Span, u32)>,
    /// One entry per identifier, so a FASTA that repeats one does not list it twice for a peptide.
    proteins: ProteinIndex,
    /// Records read, repeated identifiers included.
    records: usize,
}

impl<'a> Builder<'a> {
    fn new(rules: &'a Digestion) -> Self {
        Self {
            rules,
            proteome: Proteome {
                residues: String::new(),
            },
            found: Vec::new(),
            proteins: ProteinIndex::default(),
            records: 0,
        }
    }

    fn protein(&mut self, accession: &str, sequence: &str) -> Result<(), FastaError> {
        let start =
            u32::try_from(self.proteome.residues.len()).map_err(|_| FastaError::TooManyResidues)?;
        self.proteome.residues.push_str(sequence);
        let end =
            u32::try_from(self.proteome.residues.len()).map_err(|_| FastaError::TooManyResidues)?;
        let protein = self.proteins.index(accession)?;
        self.records += 1;
        for peptide in tryptic_spans(
            &self.proteome.residues[start as usize..end as usize],
            start,
            self.rules,
        ) {
            self.found.push((peptide, protein));
        }
        Ok(())
    }

    /// Group the found peptides by their residues, which is what discovers that one peptide came
    /// from several proteins.
    fn finish(mut self, path: &Path) -> Result<Digest, FastaError> {
        if self.records == 0 {
            return Err(FastaError::NoRecords {
                path: path.to_path_buf(),
            });
        }
        let proteome = self.proteome;
        let records = self.records;
        let ProteinTable {
            names,
            mut memberships,
        } = self.proteins.finish();
        // Ordered by residues, then by identifier text rather than by table index, so a group
        // reads alphabetically however the FASTA happened to list its records. The identifier
        // comparison only runs when two peptides are the same, which is rare.
        self.found.sort_unstable_by(|a, b| {
            proteome
                .slice(a.0)
                .cmp(proteome.slice(b.0))
                .then_with(|| names[a.1 as usize].cmp(&names[b.1 as usize]))
        });

        let end =
            |memberships: &[u32]| u32::try_from(memberships.len()).map_err(|_| TooManyProteins);
        let mut peptides = Vec::new();
        for (span, protein) in self.found {
            let residues = proteome.slice(span);
            let same_peptide = peptides
                .last()
                .is_some_and(|last: &DigestedPeptide| proteome.slice(last.residues) == residues);
            if same_peptide {
                let last = peptides.last_mut().expect("just checked");
                // Identifiers are interned, so one identifier is one index and the sort above
                // puts every repeat of it next to itself: a protein reached twice for the same
                // peptide is listed once.
                if memberships.last() != Some(&protein) {
                    memberships.push(protein);
                    last.proteins.end = end(&memberships)?;
                }
                continue;
            }
            let start = end(&memberships)?;
            memberships.push(protein);
            peptides.push(DigestedPeptide {
                residues: span,
                proteins: Span {
                    start,
                    end: end(&memberships)?,
                },
            });
        }
        Ok(Digest {
            proteome,
            records,
            peptides,
            proteins: ProteinTable { names, memberships },
        })
    }
}

/// Tryptic peptides of one protein, as spans offset by where that protein sits in the blob.
fn tryptic_spans(sequence: &str, base: u32, rules: &Digestion) -> Vec<Span> {
    let bytes = sequence.as_bytes();
    let mut sites = vec![0usize];
    for (i, &aa) in bytes.iter().enumerate() {
        if (aa == b'K' || aa == b'R') && bytes.get(i + 1) != Some(&b'P') {
            sites.push(i + 1);
        }
    }
    if sites.last().copied() != Some(bytes.len()) {
        sites.push(bytes.len());
    }
    let mut out = Vec::new();
    for start in 0..sites.len().saturating_sub(1) {
        for mc in 0..=rules.missed_cleavages {
            let end = start + mc + 1;
            if end >= sites.len() {
                break;
            }
            let peptide = &sequence[sites[start]..sites[end]];
            if (rules.min_length..=rules.max_length).contains(&peptide.len())
                && peptide.bytes().all(|aa| VALID_AA.as_bytes().contains(&aa))
            {
                out.push(Span {
                    start: base + sites[start] as u32,
                    end: base + sites[end] as u32,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::scratch::Scratch;

    fn rules(missed: usize, min: usize, max: usize) -> Digestion {
        Digestion {
            missed_cleavages: missed,
            min_length: min,
            max_length: max,
        }
    }

    fn digest(contents: &str, rules: Digestion) -> Digest {
        let scratch = Scratch::holding("digest.fasta", contents);
        Digest::read(scratch.path(), &rules, &Reporter::new(None)).unwrap()
    }

    /// `unwrap_err` would need `Digest: Debug`, and a `Debug` that prints a whole proteome is a
    /// worse failure message than none.
    fn read_err(path: &Path) -> FastaError {
        match Digest::read(path, &rules(0, 5, 30), &Reporter::new(None)) {
            Err(error) => error,
            Ok(digest) => panic!("expected a refusal, got {} peptides", digest.len()),
        }
    }

    /// The proteins of one digested peptide, as a target or as a decoy names them.
    fn group(digest: &Digest, sequence: &str, decoy: bool) -> Vec<String> {
        let mut peptides = digest.peptides();
        let (_, proteins) = peptides.find(|(found, _)| *found == sequence).unwrap();
        let mut names = Vec::new();
        ProteinGroup::new(&proteins, decoy).each(|id| names.push(id.to_string()));
        names
    }

    fn sequences(digest: &Digest) -> Vec<&str> {
        digest.peptides().map(|(sequence, _)| sequence).collect()
    }

    #[test]
    fn tryptic_digest_honors_proline_and_missed_cleavages() {
        let digest = digest(">p desc\nAAAKPLLLRCCCK\n", rules(1, 3, 30));
        // `KP` is not a cleavage site, so the first peptide runs through it.
        assert_eq!(
            sequences(&digest),
            vec!["AAAKPLLLR", "AAAKPLLLRCCCK", "CCCK"]
        );
    }

    #[test]
    fn a_peptide_in_two_proteins_lists_both_once() {
        let digest = digest(
            ">first d\nSAMPLEPEPTIDEKLNQAEDNTER\n>second d\nSAMPLEPEPTIDEKMTHEDTAILR\n",
            rules(0, 5, 30),
        );
        let shared = "SAMPLEPEPTIDEK";
        assert_eq!(group(&digest, shared, false), ["first", "second"]);
        // A decoy belongs to the same proteins and differs only in the prefix, which is applied
        // per member rather than to a joined string.
        assert_eq!(
            group(&digest, shared, true),
            ["DECOY_first", "DECOY_second"]
        );
        assert_eq!(group(&digest, "LNQAEDNTER", false), ["first"]);
    }

    /// A self-concatenated database, or one carrying a protein under a name it already used, must
    /// not put that name in a group twice: a search engine counting protein evidence would count
    /// it twice too.
    #[test]
    fn a_repeated_identifier_is_one_member_of_a_group() {
        let digest = digest(
            ">dup d\nPEPTIDEKSAMPLERTAILR\n>dup d\nPEPTIDEKSAMPLERTAILR\n>bbb d\nPEPTIDEKQQQQQR\n",
            rules(0, 5, 30),
        );
        // Three records, two distinct identifiers.
        assert_eq!(digest.proteins(), 3);
        assert_eq!(group(&digest, "PEPTIDEK", false), ["bbb", "dup"]);
    }

    /// Alphabetical, not FASTA order, so a regenerated library does not diff against an older one
    /// on every shared peptide just because the records were reordered.
    #[test]
    fn a_group_is_ordered_by_identifier_not_by_position() {
        let digest = digest(
            ">zzz d\nPEPTIDEKQQQQQR\n>aaa d\nPEPTIDEKWWWWWR\n",
            rules(0, 5, 30),
        );
        assert_eq!(group(&digest, "PEPTIDEK", false), ["aaa", "zzz"]);
    }

    #[test]
    fn peptides_come_out_sorted_so_a_rerun_numbers_them_the_same_way() {
        let digest = digest(">p d\nYYYYKAAAAKMMMMK\n", rules(0, 4, 30));
        let listed = sequences(&digest);
        assert_eq!(listed, vec!["AAAAK", "MMMMK", "YYYYK"]);
    }

    /// The digest reads bytes rather than lines, so the line endings and the missing final
    /// newline a real FASTA arrives with have to leave the same peptides behind.
    #[test]
    fn digestion_survives_crlf_and_a_missing_final_newline() {
        let digest = digest(
            ">protein_one d\r\nPEPTIDEMR\r\n\r\n>protein_two d\r\nSAMPLETID",
            rules(0, 9, 9),
        );
        assert_eq!(digest.proteins(), 2);
        assert_eq!(sequences(&digest), vec!["PEPTIDEMR", "SAMPLETID"]);
    }

    #[test]
    fn a_sequence_that_was_never_digested_is_not_reported_as_a_target() {
        let digest = digest(">p d\nPEPTIDEKSAMPLER\n", rules(0, 5, 30));
        assert!(digest.contains("PEPTIDEK"));
        assert!(!digest.contains("PEPTIDE"));
        assert!(!digest.contains("PEDITPEK"));
    }

    #[test]
    fn a_fasta_with_no_records_is_refused() {
        let scratch = Scratch::holding("empty.fasta", "\n\n");
        let error = read_err(scratch.path());
        assert!(matches!(error, FastaError::NoRecords { .. }), "{error}");
    }

    #[test]
    fn residues_before_a_header_are_refused_with_the_line() {
        let scratch = Scratch::holding("headerless.fasta", "PEPTIDEK\n>p d\nSAMPLER\n");
        let error = read_err(scratch.path());
        assert!(
            matches!(error, FastaError::SequenceBeforeHeader { line: 1, .. }),
            "{error}"
        );
    }
}
