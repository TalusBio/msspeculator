//! What a caller asks for: where the peptides come from, and how to predict them.

use std::path::Path;

use msspeculator_core::peptide::Peptide;
use msspeculator_core::{ModelSource, MsContext};

use crate::library::PrecursorMzRange;
use crate::progress::ProgressFn;
use crate::proteome::ProteinNames;

/// A request that makes no library, whatever its source holds.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
pub enum RequestError {
    #[error("min_intensity must be in [0, 1], got {value}")]
    MinIntensity { value: f64 },
    #[error("invalid charge range {min}..={max}")]
    ChargeRange { min: i64, max: i64 },
    #[error("invalid peptide length range {min}..={max}")]
    LengthRange { min: usize, max: usize },
}

/// Everything that decides what a library contains.
///
/// Where it goes is separate: a [`LibrarySink`](crate::LibrarySink) for
/// [`stream_library`](crate::stream_library), a [`LibraryFile`](crate::LibraryFile) for
/// [`write_library`](crate::write_library).
pub struct LibraryRequest<'a> {
    pub source: Source<'a>,
    pub decoys: Decoys,
    pub prediction: PredictionSettings<'a>,
    /// Called as the build advances, or `None` to report nothing.
    ///
    /// Bounded, but not tied to any clock: a build reports thousands of times rather than
    /// millions, and each phase reports both of its ends. A callback that writes a log line wants
    /// its own throttle. [`Progress`](crate::Progress) says what each phase counts.
    pub progress: Option<&'a ProgressFn<'a>>,
}

/// Where the peptides come from.
pub enum Source<'a> {
    /// Every tryptic peptide of a proteome, in every modified form and charge the rules allow.
    Fasta {
        path: &'a Path,
        digestion: Digestion,
        modifications: Modifications<'a>,
        precursors: PrecursorRules,
    },
    /// Exactly the peptides of a TSV with columns `proforma` and `protein_ids`, and optionally
    /// `decoy` and `decoy_group`.
    Table(&'a Path),
    /// Exactly these peptides. Groups are numbered from 1 in the order given.
    Peptides(&'a [DecoyGroup<'a>]),
}

/// Tryptic digestion of a FASTA.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Digestion {
    pub missed_cleavages: usize,
    pub min_length: usize,
    pub max_length: usize,
}

/// The modification rules applied to every digested peptide.
#[derive(Clone, Copy, Debug)]
pub struct Modifications<'a> {
    /// Site modifications (`C[UNIMOD:4]`) or global isotope labels (`<15N>`), which label every
    /// peptide.
    pub fixed: &'a [String],
    /// Same syntax. A variable global label emits each peptide both unlabelled and labelled, and
    /// does not count toward `max_variable`.
    pub variable: &'a [String],
    /// Maximum variable site placements per peptide; global labels are not placements.
    pub max_variable: usize,
}

/// Which precursors to predict for each modified form.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrecursorRules {
    pub min_charge: i64,
    pub max_charge: i64,
    /// Emit only the precursors this range keeps, or every precursor when `None`.
    ///
    /// Applied before prediction: a precursor outside the range is never predicted, and a
    /// modified form with no charge inside it is never queued, target or decoy.
    pub mz_range: Option<PrecursorMzRange>,
}

/// The decoys to add for targets that came without one.
///
/// Internal residues move and take their modifications along; the first and last stay. All modified
/// forms and charges of a target sequence share one order. The sequence of a decoy is never that of
/// a target or of another target's decoy; a target left without one keeps its group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decoys {
    None,
    /// The interior read backwards.
    PseudoReverse,
    /// A random order, the same for the same seed and input. Up to 32 are tried.
    Shuffle {
        seed: u64,
    },
}

impl Decoys {
    /// The method a library records. One without decoys has always recorded the default method.
    pub(crate) fn method(self) -> &'static str {
        match self {
            Self::None | Self::PseudoReverse => "pseudo-reverse",
            Self::Shuffle { seed: _ } => "shuffle",
        }
    }
}

/// How to predict, whatever the source.
pub struct PredictionSettings<'a> {
    pub model: ModelSource,
    /// Replaces the activation the model was exported with, for a controlled benchmark.
    pub activation: Option<&'a str>,
    pub ms_context: Option<&'a MsContext>,
    /// A dataset the model knows. Retention is then its gradient time in minutes.
    pub chrom_context: Option<&'a str>,
    /// Drop fragments below this fraction of the base peak.
    pub min_intensity: f64,
    /// Emit at most this many of the strongest fragments per precursor, or all of them when
    /// `None`. Applied after `min_intensity`, so both bound the transition list independently.
    pub max_fragments: Option<usize>,
}

/// The entries that compete with each other, all predicted at one charge.
#[derive(Clone, Copy)]
pub struct DecoyGroup<'a> {
    pub charge: i64,
    pub members: GroupMembers<'a>,
}

#[derive(Clone, Copy)]
pub enum GroupMembers<'a> {
    /// Gets a decoy unless [`LibraryRequest::decoys`] is [`Decoys::None`].
    Target(PeptideEntry<'a>),
    /// A decoy whose target is not in the library.
    Decoy(PeptideEntry<'a>),
    Pair {
        target: PeptideEntry<'a>,
        decoy: PeptideEntry<'a>,
    },
}

/// A peptidoform and the proteins it came from.
#[derive(Clone, Copy)]
pub struct PeptideEntry<'a> {
    pub peptide: &'a Peptide,
    pub proteins: &'a dyn ProteinNames,
}

impl<'a> GroupMembers<'a> {
    /// Each entry and whether it is a decoy, the target first.
    pub(crate) fn entries(self) -> impl Iterator<Item = (PeptideEntry<'a>, bool)> {
        let (target, decoy) = match self {
            Self::Target(target) => (Some(target), None),
            Self::Decoy(decoy) => (None, Some(decoy)),
            Self::Pair { target, decoy } => (Some(target), Some(decoy)),
        };
        let target = target.map(|entry| (entry, false));
        target.into_iter().chain(decoy.map(|entry| (entry, true)))
    }
}

impl LibraryRequest<'_> {
    /// The settings that can be refused without reading anything, so a caller can ask before
    /// committing to a run.
    pub fn validate(&self) -> Result<(), RequestError> {
        let min_intensity = self.prediction.min_intensity;
        if !(0.0..=1.0).contains(&min_intensity) {
            return Err(RequestError::MinIntensity {
                value: min_intensity,
            });
        }
        let Source::Fasta {
            path: _,
            digestion,
            modifications: _,
            precursors,
        } = &self.source
        else {
            return Ok(());
        };
        if precursors.min_charge < 1 || precursors.max_charge < precursors.min_charge {
            return Err(RequestError::ChargeRange {
                min: precursors.min_charge,
                max: precursors.max_charge,
            });
        }
        if digestion.min_length < 2 || digestion.max_length < digestion.min_length {
            return Err(RequestError::LengthRange {
                min: digestion.min_length,
                max: digestion.max_length,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
impl<'a> LibraryRequest<'a> {
    /// The rules of a FASTA request, for a test to change.
    pub(crate) fn fasta_mut(
        &mut self,
    ) -> (&mut Digestion, &mut Modifications<'a>, &mut PrecursorRules) {
        match &mut self.source {
            Source::Fasta {
                path: _,
                digestion,
                modifications,
                precursors,
            } => (digestion, modifications, precursors),
            Source::Table(_) | Source::Peptides(_) => panic!("not a FASTA request"),
        }
    }
}
