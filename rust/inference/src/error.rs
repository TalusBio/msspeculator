//! What stops a whole library build. What can go wrong in one part of it is defined beside that part.

use std::path::PathBuf;

use msspeculator_core::artifact::{ArtifactError, LimitError, UnsupportedActivation};
use msspeculator_core::builtin::HashFileError;
use msspeculator_core::landmarks::LandmarkError;
use msspeculator_core::peptide::PeptideError;
use msspeculator_core::{ContextError, PredictError};

use crate::library::{RuleError, SpectrumError};
use crate::mzspeclib::{MzSpecLibError, UnrepresentableValue};
use crate::peptide_library::PeptideListError;
use crate::proteome::FastaError;
use crate::request::RequestError;

/// Why a library cannot be made, whatever becomes of its spectra.
#[derive(Debug, thiserror::Error)]
pub enum LibraryError {
    #[error(transparent)]
    Request(#[from] RequestError),
    #[error(transparent)]
    Rules(#[from] RuleError),
    #[error(transparent)]
    Fasta(#[from] FastaError),
    #[error(transparent)]
    Peptides(#[from] PeptideListError),
    #[error(transparent)]
    Model(#[from] ArtifactError),
    #[error(transparent)]
    Activation(#[from] UnsupportedActivation),
    #[error(transparent)]
    Context(#[from] ContextError),
    /// The highest charge asked for is one the model does not take.
    #[error(transparent)]
    MaxCharge(LimitError),
    /// The longest peptide of the FASTA is one the model does not take.
    #[error("cannot predict {peptide}")]
    LongestPeptide { peptide: String, source: LimitError },
    #[error(transparent)]
    Hash(#[from] HashFileError),
    #[error(transparent)]
    Landmarks(#[from] LandmarkError),
    #[error(transparent)]
    Peptide(#[from] PeptideError),
    #[error(transparent)]
    Predict(#[from] PredictError),
    #[error(transparent)]
    Spectrum(#[from] SpectrumError),
}

/// Why [`stream_library`](crate::stream_library) stopped: its own work, or the caller's sink.
#[derive(Debug, thiserror::Error)]
pub enum StreamError<E: std::error::Error + 'static> {
    #[error(transparent)]
    Library(#[from] LibraryError),
    /// What the sink returned.
    #[error(transparent)]
    Sink(E),
}

/// Why [`write_library`](crate::write_library) stopped.
#[derive(Debug, thiserror::Error)]
pub enum WriteError {
    #[error(transparent)]
    Library(#[from] LibraryError),
    #[error(
        "global label rule {rule:?} needs mzSpecLib output (.mzspeclib.txt or .mzspeclib); \
         DIA-NN TSV has no spelling for it"
    )]
    LabelNeedsMzSpecLib { rule: String },
    #[error(
        "peptide input requires an .mzspeclib or .mzspeclib.txt output (optionally .gz) to \
         retain decoy_group"
    )]
    PeptidesNeedMzSpecLib,
    #[error(transparent)]
    Unrepresentable(#[from] UnrepresentableValue),
    #[error("the library and its settings cannot both be written to {}", path.display())]
    SamePath { path: PathBuf },
    #[error("creating library {}", path.display())]
    Create {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(transparent)]
    Write(#[from] std::io::Error),
    #[error("renaming {} to {}", part.display(), path.display())]
    Rename {
        part: PathBuf,
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("writing {}", path.display())]
    Sidecar {
        path: PathBuf,
        source: std::io::Error,
    },
}

impl From<MzSpecLibError> for WriteError {
    fn from(error: MzSpecLibError) -> Self {
        match error {
            MzSpecLibError::Write(source) => Self::Write(source),
            MzSpecLibError::Unrepresentable(value) => Self::Unrepresentable(value),
        }
    }
}

impl From<StreamError<WriteError>> for WriteError {
    fn from(error: StreamError<WriteError>) -> Self {
        match error {
            StreamError::Library(error) => Self::Library(error),
            StreamError::Sink(error) => error,
        }
    }
}
