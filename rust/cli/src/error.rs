//! What a command can fail with, and how it is shown.

use std::error::Error;
use std::fmt;

use msspeculator_core::artifact::{ArtifactWriteError, SetMsContextError};
use msspeculator_core::builtin::ModelLoadError;
use msspeculator_core::fit::FitError;
use msspeculator_core::speclib::SpeclibError;
use msspeculator_core::PredictError;
use msspeculator_inference::{SettingsError, UnsupportedActivation, WriteError};

use crate::diagnostics::DoctorError;

#[derive(Debug, thiserror::Error)]
pub enum CliError {
    #[error(transparent)]
    Settings(#[from] SettingsError),
    #[error(transparent)]
    Library(#[from] WriteError),
    #[error(transparent)]
    Model(#[from] ModelLoadError),
    #[error(transparent)]
    Activation(#[from] UnsupportedActivation),
    #[error(transparent)]
    Predict(#[from] PredictError),
    #[error(transparent)]
    Doctor(#[from] DoctorError),
    #[error(transparent)]
    Speclib(#[from] SpeclibError),
    #[error(
        "library contains mass shifts no --add-unimod explains: {}. Declare each one, with its \
         spelled mass if the file rounds it.",
        masses.join(", ")
    )]
    UnmappedMasses { masses: Vec<String> },
    #[error(transparent)]
    Fit(#[from] FitError),
    #[error(transparent)]
    SetContext(#[from] SetMsContextError),
    #[error(transparent)]
    Save(#[from] ArtifactWriteError),
}

/// An error, and below it every cause, numbered when there are several.
pub struct Report<'e>(pub &'e dyn Error);

impl fmt::Display for Report<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)?;
        let Some(first) = self.0.source() else {
            return Ok(());
        };
        f.write_str("\n\nCaused by:")?;
        let numbered = first.source().is_some();
        let causes = std::iter::successors(Some(first), |&cause| cause.source());
        for (index, cause) in causes.enumerate() {
            // A cause can have several lines, such as the position of a syntax error.
            let text = cause.to_string();
            if numbered {
                write!(f, "\n{index:>5}: {}", text.replace('\n', "\n       "))?;
            } else {
                write!(f, "\n    {}", text.replace('\n', "\n    "))?;
            }
        }
        Ok(())
    }
}
