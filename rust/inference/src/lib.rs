//! High-throughput inference orchestration shared by the CLI and Rust applications.
//!
//! This crate owns FASTA digestion, modification enumeration, bounded producer/worker queues,
//! and output sinks. The model and peptide math remain in [`msspeculator_core`].

#[cfg(test)]
mod scratch;

pub mod check;
mod diann;
pub mod library;
pub mod mzspeclib;
pub mod peptide_library;
pub mod progress;
mod proteome;
pub mod provenance;

pub use check::{check_against, check_library, Difference, LibraryCheck};
pub use library::{
    stream_library, write_library, LibraryOptions, LibrarySink, LibraryStats, Peak,
    PrecursorMzRange, SpectrumRow, StreamOptions,
};
pub use msspeculator_core::{
    Artifact, BuiltinModel, ModelSource, MsContext, Prediction, PreparedContext,
};
pub use peptide_library::{
    stream_peptide_library, write_peptide_library, DecoyMethod, GroupMembers, PeptideEntry,
    PeptideGroup, PeptideLibraryOptions, PeptideStreamOptions,
};
pub use progress::{Exactness, Phase, Progress, ProgressFn};
pub use proteome::{FastaId, ProteinGroup, Residues};
pub use provenance::{sidecar_path, LibraryProvenance, Settings};
