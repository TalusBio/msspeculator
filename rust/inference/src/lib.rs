//! High-throughput inference orchestration shared by the CLI and Rust applications.
//!
//! This crate owns FASTA digestion, modification enumeration, bounded producer/worker queues,
//! and output sinks. The model and peptide math remain in [`msspeculator_core`].

#[cfg(test)]
mod scratch;

pub mod check;
mod decoy;
mod diann;
pub mod error;
pub mod library;
pub mod mzspeclib;
mod peptide_library;
pub mod progress;
mod proteome;
pub mod provenance;
pub mod request;
pub mod settings;

pub use check::{check_against, check_library, Difference, LibraryCheck};
pub use error::{LibraryError, StreamError, WriteError};
pub use library::{
    stream_library, write_library, LibraryFile, LibrarySink, LibraryStats, MzRangeError, Peak,
    PrecursorMzRange, RuleError, SpectrumError, SpectrumRow,
};
pub use msspeculator_core::artifact::UnsupportedActivation;
pub use msspeculator_core::{
    Artifact, BuiltinModel, ModelSource, MsContext, Prediction, PreparedContext,
};
pub use mzspeclib::{MzSpecLibError, UnrepresentableValue};
pub use peptide_library::{PeptideListError, PeptideRowError};
pub use progress::{Exactness, Phase, Progress, ProgressFn};
pub use proteome::{FastaError, FastaId, ProteinGroup, ProteinNames, TooManyProteins};
pub use provenance::{sidecar_path, LibraryProvenance, Settings};
pub use request::{
    DecoyGroup, Decoys, Digestion, GroupMembers, LibraryRequest, Modifications, PeptideEntry,
    PrecursorRules, PredictionSettings, RequestError, Source,
};
pub use settings::{
    DecoyMethod, DigestOptions, LibrarySettings, PredictionOptions, ResolvedDigest,
    ResolvedPrediction, SettingsError,
};
