//! The library settings a user can choose, shared by every program that builds libraries.
//!
//! ```
//! use msspeculator_inference::{DigestOptions, LibrarySettings, PredictionOptions};
//!
//! // `--max-charge 3`, over a configuration file, over what this program wants different.
//! let flags = LibrarySettings {
//!     digest: DigestOptions { max_charge: Some(3), ..Default::default() },
//!     ..Default::default()
//! };
//! let file: LibrarySettings = serde_json::from_str(r#"{"digest": {"max_charge": 5, "min_length": 8}}"#)?;
//! let program = LibrarySettings {
//!     prediction: PredictionOptions { decoys: Some(true), ..Default::default() },
//!     ..Default::default()
//! };
//!
//! let settings = flags.or(file).or(program);
//! let (digest, prediction) = (settings.digest.resolve()?, settings.prediction.resolve()?);
//! assert_eq!(digest.precursors.max_charge, 3);
//! assert_eq!(digest.digestion.min_length, 8);
//! let request = prediction.request(digest.fasta("proteome.fasta".as_ref()));
//! # Ok::<(), anyhow::Error>(())
//! ```

use std::path::Path;

use anyhow::{bail, Result};
use msspeculator_core::ModelSource;
use serde::{Deserialize, Serialize};

use crate::library::PrecursorMzRange;
use crate::request::{
    Decoys, Digestion, LibraryRequest, Modifications, PrecursorRules, PredictionSettings, Source,
};

/// What a user chose, on a command line or in a configuration file. `None` was not chosen.
///
/// A program that takes a list of peptides needs only [`PredictionOptions`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, clap::Args)]
#[serde(default, deny_unknown_fields)]
pub struct LibrarySettings {
    #[command(flatten)]
    pub digest: DigestOptions,
    #[command(flatten)]
    pub prediction: PredictionOptions,
}

/// Which precursors to make of a FASTA.
///
/// The text of each field is its `--help`, where `show_default` adds the default.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, clap::Args)]
#[serde(default, deny_unknown_fields)]
#[command(arg(
    clap::Arg::new("no_fixed_mods")
        .long("no-fixed-mods")
        .help("Use no fixed modifications, not even the default")
        .action(clap::ArgAction::SetTrue)
        .conflicts_with("fixed_mods")
))]
pub struct DigestOptions {
    /// Missed cleavages a peptide may have.
    #[arg(long, value_name = "N")]
    pub missed_cleavages: Option<usize>,
    /// Shortest peptide to digest.
    #[arg(long, value_name = "N")]
    pub min_length: Option<usize>,
    /// Longest peptide to digest.
    #[arg(long, value_name = "N")]
    pub max_length: Option<usize>,
    /// Lowest precursor charge.
    #[arg(long, value_name = "Z")]
    pub min_charge: Option<i64>,
    /// Highest precursor charge.
    #[arg(long, value_name = "Z")]
    pub max_charge: Option<i64>,
    /// Keep only precursors whose monoisotopic m/z is at least this (inclusive), so precursors
    /// outside the acquisition's range are never predicted. Requires `--max-precursor-mz`. FASTA
    /// input only.
    #[arg(long, value_name = "MZ")]
    pub min_precursor_mz: Option<f64>,
    /// Keep only precursors whose monoisotopic m/z is at most this (inclusive). Requires
    /// `--min-precursor-mz`. FASTA input only.
    #[arg(long, value_name = "MZ")]
    pub max_precursor_mz: Option<f64>,
    /// Fixed modification rule, `C[UNIMOD:4]`, or global isotope label, `<15N>`. Repeatable.
    ///
    /// A site rule is `TARGETS[MOD]` (`C[UNIMOD:4]`, `STY[UNIMOD:21]`), `[MOD]-` for the peptide
    /// N-terminus or `-[MOD]` for the C-terminus; MOD is `UNIMOD:N`, `Formula:...` or a signed
    /// mass delta. A global label rule has no target and labels every peptide: `<13C>`, `<15N>`,
    /// `<18O>`, `<D>`, or several together (`<13C><15N>`). Giving any `--fixed-mod` replaces
    /// the default, so keep it with `--fixed-mod 'C[UNIMOD:4]' --fixed-mod '<15N>'`.
    #[arg(
        long = "fixed-mod",
        value_name = "RULE",
        default_values_if("no_fixed_mods", "true", NO_RULES)
    )]
    pub fixed_mods: Option<Vec<String>>,
    /// Variable modification rule, `M[UNIMOD:35]`, or global isotope label, `<15N>`. Repeatable.
    ///
    /// Same rule syntax as `--fixed-mod`. A variable global label emits every peptide both
    /// unlabelled and labelled, e.g. `--variable-mod '<15N>'`; labels: `<13C>`, `<15N>`,
    /// `<18O>`, `<D>`, or several applied together (`<13C><15N>`). A label does not count toward
    /// `--max-variable-mods`: it is one on/off choice per peptide, and it combines with every
    /// variable site form. Giving any `--variable-mod` replaces the default, so keep it with
    /// `--variable-mod 'M[UNIMOD:35]' --variable-mod '<15N>'`.
    #[arg(long = "variable-mod", value_name = "RULE")]
    pub variable_mods: Option<Vec<String>>,
    /// Maximum total number of variable modification placements per peptide. Variable global
    /// labels do not count toward it.
    #[arg(long, value_name = "N")]
    pub max_variable_mods: Option<usize>,
}

const NO_RULES: [&str; 0] = [];

/// How to predict any precursors, and their decoys.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, clap::Args)]
#[serde(default, deny_unknown_fields)]
#[command(arg(
    clap::Arg::new("no_decoys")
        .long("no-decoys")
        .help("Add no decoys")
        .action(clap::ArgAction::SetTrue)
        .overrides_with("decoys")
        .conflicts_with_all(["decoy_method", "decoy_seed"])
))]
pub struct PredictionOptions {
    /// The model: a path to a .safetensors artifact, or `builtin:NAME` for one compiled in.
    #[arg(long)]
    pub model: Option<String>,
    /// Drop fragments below this base-peak-relative intensity.
    #[arg(long, value_name = "FRACTION")]
    pub min_intensity: Option<f64>,
    /// Keep at most this many of the strongest fragments per precursor. Applied after
    /// `--min-intensity`, so a precursor with fewer surviving peaks keeps all of them.
    #[arg(long, value_name = "N")]
    pub max_fragments: Option<usize>,
    /// Give each target a decoy, made by `--decoy-method`.
    #[arg(
        long,
        num_args = 0,
        default_missing_value = "true",
        default_value_if("no_decoys", "true", "false"),
        overrides_with = "no_decoys"
    )]
    pub decoys: Option<bool>,
    /// How decoys are made.
    #[arg(long, value_enum)]
    pub decoy_method: Option<DecoyMethod>,
    /// Seed for shuffled decoys.
    #[arg(long, value_name = "N")]
    pub decoy_seed: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum DecoyMethod {
    PseudoReverse,
    Shuffle,
}

/// Every [`DigestOptions`] with its value.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedDigest {
    pub digestion: Digestion,
    pub fixed_mods: Vec<String>,
    pub variable_mods: Vec<String>,
    pub max_variable_mods: usize,
    pub precursors: PrecursorRules,
}

/// Every [`PredictionOptions`] with its value.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedPrediction {
    pub model: ModelSource,
    pub min_intensity: f64,
    /// `None` keeps them all.
    pub max_fragments: Option<usize>,
    pub decoys: Decoys,
}

impl LibrarySettings {
    /// These settings, and those of `fallback` where nothing was chosen.
    pub fn or(self, fallback: Self) -> Self {
        Self {
            digest: self.digest.or(fallback.digest),
            prediction: self.prediction.or(fallback.prediction),
        }
    }

    /// These settings, with the default of everything that was not chosen. For a record of what a
    /// program used.
    pub fn filled(self) -> Self {
        Self {
            digest: self.digest.filled(),
            prediction: self.prediction.filled(),
        }
    }

    /// Add its default to the help of `arg`: from `self`, what the program wants different, or
    /// from this crate. For `#[command(mut_args(...))]` on the program's arguments.
    pub fn show_default(self, arg: clap::Arg) -> clap::Arg {
        use clap::builder::StyledStr;
        use serde_json::Value;

        let defaults = self.or(Self {
            digest: DigestOptions::defaults(),
            prediction: PredictionOptions::defaults(),
        });
        let defaults = serde_json::to_value(defaults).expect("settings are plain values");
        let id = arg.get_id().as_str();
        let default = match [&defaults["digest"][id], &defaults["prediction"][id]] {
            [Value::Null, Value::Null] => return arg,
            [Value::Null, default] | [default, _] => default,
        };
        let default = match default {
            Value::Bool(true) => "on".into(),
            Value::Bool(false) => "off".into(),
            Value::String(text) => text.clone(),
            Value::Array(rules) => {
                let rules: Vec<_> = rules.iter().filter_map(Value::as_str).collect();
                rules.join(" ")
            }
            other => other.to_string(),
        };
        let with_default = |help: &StyledStr| format!("{help} [default: {default}]");
        let help = arg.get_help().map(with_default).unwrap_or_default();
        match arg.get_long_help().map(with_default) {
            Some(long_help) => arg.help(help).long_help(long_help),
            None => arg.help(help),
        }
    }
}

impl DigestOptions {
    /// These options, and those of `fallback` where nothing was chosen.
    pub fn or(self, fallback: Self) -> Self {
        Self {
            missed_cleavages: self.missed_cleavages.or(fallback.missed_cleavages),
            min_length: self.min_length.or(fallback.min_length),
            max_length: self.max_length.or(fallback.max_length),
            min_charge: self.min_charge.or(fallback.min_charge),
            max_charge: self.max_charge.or(fallback.max_charge),
            min_precursor_mz: self.min_precursor_mz.or(fallback.min_precursor_mz),
            max_precursor_mz: self.max_precursor_mz.or(fallback.max_precursor_mz),
            fixed_mods: self.fixed_mods.or(fallback.fixed_mods),
            variable_mods: self.variable_mods.or(fallback.variable_mods),
            max_variable_mods: self.max_variable_mods.or(fallback.max_variable_mods),
        }
    }

    /// These options, with the default of everything that was not chosen.
    pub fn filled(self) -> Self {
        self.or(Self::defaults())
    }

    /// What applies when nobody chooses. No limit on the precursor m/z.
    fn defaults() -> Self {
        Self {
            missed_cleavages: Some(2),
            min_length: Some(7),
            max_length: Some(30),
            min_charge: Some(2),
            max_charge: Some(4),
            min_precursor_mz: None,
            max_precursor_mz: None,
            fixed_mods: Some(vec!["C[UNIMOD:4]".into()]),
            variable_mods: Some(vec!["M[UNIMOD:35]".into()]),
            max_variable_mods: Some(1),
        }
    }

    /// Fill in the default of everything that was not chosen.
    ///
    /// # Errors
    ///
    /// Half a precursor m/z range.
    pub fn resolve(self) -> Result<ResolvedDigest> {
        let Self {
            missed_cleavages: Some(missed_cleavages),
            min_length: Some(min_length),
            max_length: Some(max_length),
            min_charge: Some(min_charge),
            max_charge: Some(max_charge),
            min_precursor_mz,
            max_precursor_mz,
            fixed_mods: Some(fixed_mods),
            variable_mods: Some(variable_mods),
            max_variable_mods: Some(max_variable_mods),
        } = self.filled()
        else {
            unreachable!("these have defaults");
        };
        let mz_range = match (min_precursor_mz, max_precursor_mz) {
            (Some(min), Some(max)) => Some(PrecursorMzRange::new(min, max)?),
            (None, None) => None,
            (Some(_), None) | (None, Some(_)) => {
                bail!("a precursor m/z range needs both its minimum and its maximum")
            }
        };
        Ok(ResolvedDigest {
            digestion: Digestion {
                missed_cleavages,
                min_length,
                max_length,
            },
            fixed_mods,
            variable_mods,
            max_variable_mods,
            precursors: PrecursorRules {
                min_charge,
                max_charge,
                mz_range,
            },
        })
    }
}

impl PredictionOptions {
    /// These options, and those of `fallback` where nothing was chosen.
    pub fn or(self, fallback: Self) -> Self {
        Self {
            model: self.model.or(fallback.model),
            min_intensity: self.min_intensity.or(fallback.min_intensity),
            max_fragments: self.max_fragments.or(fallback.max_fragments),
            decoys: self.decoys.or(fallback.decoys),
            decoy_method: self.decoy_method.or(fallback.decoy_method),
            decoy_seed: match self.decoy_method {
                // A seed below was for the method this one replaces.
                Some(DecoyMethod::PseudoReverse) => self.decoy_seed,
                Some(DecoyMethod::Shuffle) | None => self.decoy_seed.or(fallback.decoy_seed),
            },
        }
    }

    /// These options, with the default of everything that was not chosen.
    pub fn filled(self) -> Self {
        let mut filled = self.or(Self::defaults());
        if filled.decoy_method != Some(DecoyMethod::Shuffle) {
            filled.decoy_seed = None;
        }
        filled
    }

    /// What applies when nobody chooses. No limit on the fragments.
    fn defaults() -> Self {
        Self {
            model: Some("builtin:small-v0".into()),
            min_intensity: Some(0.01),
            max_fragments: None,
            decoys: Some(false),
            decoy_method: Some(DecoyMethod::PseudoReverse),
            decoy_seed: Some(42),
        }
    }

    /// Fill in the default of everything that was not chosen.
    ///
    /// # Errors
    ///
    /// An unknown built-in model, or a decoy setting that nothing would use.
    pub fn resolve(self) -> Result<ResolvedPrediction> {
        if self.decoys.is_none() && (self.decoy_method.is_some() || self.decoy_seed.is_some()) {
            bail!("a decoy method or seed needs decoys to be on");
        }
        if self.decoy_seed.is_some() && self.decoy_method != Some(DecoyMethod::Shuffle) {
            bail!("a decoy seed needs the shuffle decoy method");
        }
        let Self {
            model: Some(model),
            min_intensity: Some(min_intensity),
            max_fragments,
            decoys: Some(decoys),
            decoy_method: Some(decoy_method),
            decoy_seed,
        } = self.filled()
        else {
            unreachable!("these have defaults");
        };
        let decoys = match (decoys, decoy_method, decoy_seed) {
            (false, _, _) => Decoys::None,
            (true, DecoyMethod::PseudoReverse, _) => Decoys::PseudoReverse,
            (true, DecoyMethod::Shuffle, Some(seed)) => Decoys::Shuffle { seed },
            (true, DecoyMethod::Shuffle, None) => unreachable!("a seed has a default"),
        };
        Ok(ResolvedPrediction {
            model: ModelSource::from_spec(&model)?,
            min_intensity,
            max_fragments,
            decoys,
        })
    }
}

impl ResolvedDigest {
    /// The peptides these settings make of a FASTA.
    pub fn fasta<'a>(&'a self, path: &'a Path) -> Source<'a> {
        Source::Fasta {
            path,
            digestion: self.digestion,
            modifications: Modifications {
                fixed: &self.fixed_mods,
                variable: &self.variable_mods,
                max_variable: self.max_variable_mods,
            },
            precursors: self.precursors,
        }
    }
}

impl ResolvedPrediction {
    /// Predict `source` with no activation override, context or progress report. The caller sets
    /// those it has.
    pub fn request<'a>(&self, source: Source<'a>) -> LibraryRequest<'a> {
        LibraryRequest {
            source,
            decoys: self.decoys,
            prediction: PredictionSettings {
                model: self.model.clone(),
                activation: None,
                ms_context: None,
                chrom_context: None,
                min_intensity: self.min_intensity,
                max_fragments: self.max_fragments,
            },
            progress: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    fn ours() -> LibrarySettings {
        LibrarySettings {
            digest: DigestOptions {
                max_length: Some(25),
                ..Default::default()
            },
            prediction: PredictionOptions {
                max_fragments: Some(12),
                ..Default::default()
            },
        }
    }

    #[derive(Parser)]
    #[command(mut_args(|arg| ours().show_default(arg)))]
    struct Program {
        #[command(flatten)]
        library: LibrarySettings,
    }

    fn flags(argv: &[&str]) -> LibrarySettings {
        let argv = ["program"].iter().chain(argv);
        Program::try_parse_from(argv).unwrap().library
    }

    #[test]
    fn a_flag_beats_the_file_which_beats_the_program_which_beats_the_default() {
        let file: LibrarySettings = serde_json::from_str(
            r#"{"digest": {"fixed_mods": ["K[UNIMOD:737]"], "min_length": 8, "max_length": 20},
                "prediction": {"decoys": true, "decoy_method": "shuffle", "decoy_seed": 7}}"#,
        )
        .unwrap();
        let resolve = |argv: &[&str]| {
            let layers = flags(argv).or(file.clone()).or(ours());
            let resolve = |layers: LibrarySettings| {
                let digest = layers.digest.resolve().unwrap();
                (digest, layers.prediction.resolve().unwrap())
            };
            let resolved = resolve(layers.clone());
            assert_eq!(resolve(layers.filled()), resolved);
            resolved
        };

        let (digest, prediction) = resolve(&["--min-length", "9"]);
        assert_eq!(digest.digestion.min_length, 9);
        assert_eq!(digest.digestion.max_length, 20);
        assert_eq!(digest.digestion.missed_cleavages, 2);
        assert_eq!(digest.fixed_mods, ["K[UNIMOD:737]"]);
        assert_eq!(prediction.max_fragments, Some(12));
        assert_eq!(prediction.decoys, Decoys::Shuffle { seed: 7 });

        let (_, reversed) = resolve(&["--decoy-method", "pseudo-reverse"]);
        assert_eq!(reversed.decoys, Decoys::PseudoReverse);
        let (digest, prediction) = resolve(&["--no-decoys", "--no-fixed-mods"]);
        assert_eq!(prediction.decoys, Decoys::None);
        assert!(digest.fixed_mods.is_empty());

        let decoys = |argv| flags(argv).prediction.decoys;
        assert_eq!(decoys(&[]), None);
        assert_eq!(decoys(&["--no-decoys", "--decoys"]), Some(true));
        assert_eq!(decoys(&["--decoys", "--no-decoys"]), Some(false));
        assert_eq!(flags(&[]).digest.fixed_mods, None);
    }

    /// A setting under the wrong section would otherwise be ignored in silence.
    #[test]
    fn a_setting_outside_its_section_is_an_unknown_field() {
        for file in [
            r#"{"min_length": 8}"#,
            r#"{"digest": {"decoys": true}}"#,
            r#"{"prediction": {"min_length": 8}}"#,
        ] {
            let error = serde_json::from_str::<LibrarySettings>(file).unwrap_err();
            assert!(error.to_string().contains("unknown field"), "{error}");
        }
    }

    #[test]
    fn help_shows_the_defaults_of_the_program() {
        let help = <Program as clap::CommandFactory>::command()
            .render_help()
            .to_string();
        for (flag, default) in [
            ("--min-length", "7"),
            ("--max-length", "25"),
            ("--max-fragments", "12"),
            ("--fixed-mod", "C[UNIMOD:4]"),
            ("--decoys", "off"),
        ] {
            let line = help.lines().find(|line| line.contains(flag)).unwrap();
            assert!(line.contains(&format!("[default: {default}]")), "{line}");
        }
    }

    #[test]
    fn a_setting_that_nothing_would_use_is_refused() {
        for argv in [
            &["--decoy-method", "shuffle"][..],
            &["--decoys", "--decoy-seed", "7"],
            &["--min-precursor-mz", "400"],
            &["--model", "builtin:unknown"],
        ] {
            let LibrarySettings { digest, prediction } = flags(argv);
            let refused = digest.resolve().is_err() || prediction.resolve().is_err();
            assert!(refused, "{argv:?}");
        }
    }
}
