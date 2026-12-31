//! The library settings a user can choose, shared by every program that builds libraries.
//!
//! ```
//! use msspeculator_inference::LibrarySettings;
//!
//! // `--max-charge 3`, over a configuration file, over what this program wants different.
//! let flags = LibrarySettings { max_charge: Some(3), ..Default::default() };
//! let file = LibrarySettings { max_charge: Some(5), min_length: Some(8), ..Default::default() };
//! let program = LibrarySettings { decoys: Some(true), ..Default::default() };
//!
//! let resolved = flags.or(file).or(program).resolve()?;
//! assert_eq!(resolved.precursors.max_charge, 3);
//! assert_eq!(resolved.digestion.min_length, 8);
//! let request = resolved.request(resolved.fasta("proteome.fasta".as_ref()));
//! # Ok::<(), anyhow::Error>(())
//! ```

use std::path::Path;
#[cfg(feature = "clap")]
use std::path::PathBuf;

use anyhow::{bail, Result};
use msspeculator_core::ModelSource;
use serde::{Deserialize, Serialize};

use crate::library::PrecursorMzRange;
use crate::request::{
    Decoys, Digestion, LibraryRequest, Modifications, PrecursorRules, PredictionSettings, Source,
};

/// What a user chose, on a command line or in a configuration file. `None` was not chosen.
///
/// The text of each field is its `--help`, where [`Self::show_default`] adds the default.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[cfg_attr(feature = "clap", derive(clap::Args))]
pub struct LibrarySettings {
    /// The model: a path to a .safetensors artifact, or `builtin:NAME` for one compiled in.
    #[cfg_attr(feature = "clap", arg(long))]
    pub model: Option<String>,
    /// Missed cleavages a peptide may have.
    #[cfg_attr(
        feature = "clap",
        arg(long, value_name = "N", conflicts_with = "peptides")
    )]
    pub missed_cleavages: Option<usize>,
    /// Shortest peptide to digest.
    #[cfg_attr(
        feature = "clap",
        arg(long, value_name = "N", conflicts_with = "peptides")
    )]
    pub min_length: Option<usize>,
    /// Longest peptide to digest.
    #[cfg_attr(
        feature = "clap",
        arg(long, value_name = "N", conflicts_with = "peptides")
    )]
    pub max_length: Option<usize>,
    /// Lowest precursor charge.
    #[cfg_attr(
        feature = "clap",
        arg(long, value_name = "Z", conflicts_with = "peptides")
    )]
    pub min_charge: Option<i64>,
    /// Highest precursor charge.
    #[cfg_attr(
        feature = "clap",
        arg(long, value_name = "Z", conflicts_with = "peptides")
    )]
    pub max_charge: Option<i64>,
    /// Keep only precursors whose monoisotopic m/z is at least this (inclusive), so precursors
    /// outside the acquisition's range are never predicted. Requires `--max-precursor-mz`. FASTA
    /// input only.
    #[cfg_attr(
        feature = "clap",
        arg(long, value_name = "MZ", conflicts_with = "peptides")
    )]
    pub min_precursor_mz: Option<f64>,
    /// Keep only precursors whose monoisotopic m/z is at most this (inclusive). Requires
    /// `--min-precursor-mz`. FASTA input only.
    #[cfg_attr(
        feature = "clap",
        arg(long, value_name = "MZ", conflicts_with = "peptides")
    )]
    pub max_precursor_mz: Option<f64>,
    /// Fixed modification rule, `C[UNIMOD:4]`, or global isotope label, `<15N>`. Repeatable.
    ///
    /// A site rule is `TARGETS[MOD]` (`C[UNIMOD:4]`, `STY[UNIMOD:21]`), `[MOD]-` for the peptide
    /// N-terminus or `-[MOD]` for the C-terminus; MOD is `UNIMOD:N`, `Formula:...` or a signed
    /// mass delta. A global label rule has no target and labels every peptide: `<13C>`, `<15N>`,
    /// `<18O>`, `<D>`, or several together (`<13C><15N>`). Giving any `--fixed-mod` replaces
    /// the default, so keep it with `--fixed-mod 'C[UNIMOD:4]'
    /// --fixed-mod '<15N>'`.
    #[cfg_attr(
        feature = "clap",
        arg(long = "fixed-mod", value_name = "RULE", conflicts_with = "peptides")
    )]
    pub fixed_mods: Option<Vec<String>>,
    /// Variable modification rule, `M[UNIMOD:35]`, or global isotope label, `<15N>`. Repeatable.
    ///
    /// Same rule syntax as `--fixed-mod`. A variable global label emits every peptide both
    /// unlabelled and labelled, e.g. `--variable-mod '<15N>'`; labels: `<13C>`, `<15N>`,
    /// `<18O>`, `<D>`, or several applied together (`<13C><15N>`). A label does not count toward
    /// `--max-variable-mods`: it is one on/off choice per peptide, and it combines with every
    /// variable site form. Giving any `--variable-mod` replaces the default, so keep it with `--variable-mod 'M[UNIMOD:35]' --variable-mod '<15N>'`.
    #[cfg_attr(
        feature = "clap",
        arg(
            long = "variable-mod",
            value_name = "RULE",
            conflicts_with = "peptides"
        )
    )]
    pub variable_mods: Option<Vec<String>>,
    /// Maximum total number of variable modification placements per peptide. Variable global
    /// labels do not count toward it.
    #[cfg_attr(
        feature = "clap",
        arg(long, value_name = "N", conflicts_with = "peptides")
    )]
    pub max_variable_mods: Option<usize>,
    /// Drop fragments below this base-peak-relative intensity.
    #[cfg_attr(feature = "clap", arg(long, value_name = "FRACTION"))]
    pub min_intensity: Option<f64>,
    /// Keep at most this many of the strongest fragments per precursor. Applied after
    /// `--min-intensity`, so a precursor with fewer surviving peaks keeps all of them.
    #[cfg_attr(feature = "clap", arg(long, value_name = "N"))]
    pub max_fragments: Option<usize>,
    /// Give each target a decoy, made by `--decoy-method`.
    #[cfg_attr(
        feature = "clap",
        arg(
            long,
            num_args = 0,
            default_missing_value = "true",
            overrides_with = "no_decoys"
        )
    )]
    pub decoys: Option<bool>,
    /// How decoys are made.
    #[cfg_attr(feature = "clap", arg(long, value_enum))]
    pub decoy_method: Option<DecoyMethod>,
    /// Seed for shuffled decoys.
    #[cfg_attr(feature = "clap", arg(long, value_name = "N"))]
    pub decoy_seed: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
pub enum DecoyMethod {
    PseudoReverse,
    Shuffle,
}

/// The flags of a command that builds a library, for its arguments to `#[command(flatten)]`.
/// Not [`LibrarySettings`] by itself: some of its flags conflict with `--peptides`.
#[cfg(feature = "clap")]
#[derive(Clone, Debug, clap::Args)]
#[command(group(clap::ArgGroup::new("sequence_source").required(true).args(["fasta", "peptides"])))]
pub struct LibraryFlags {
    /// FASTA to digest.
    #[arg(long, value_name = "PATH")]
    pub fasta: Option<PathBuf>,
    /// TSV with columns `proforma`, which includes the charge (`PEPC[UNIMOD:4]IDEK/2`), and
    /// `protein_ids`; optionally `decoy` and `decoy_group`. Requires mzSpecLib output.
    #[arg(long, value_name = "PATH")]
    pub peptides: Option<PathBuf>,
    #[command(flatten)]
    chosen: LibrarySettings,
    /// Use no fixed modifications, not even the default.
    #[arg(long, conflicts_with_all = ["fixed_mods", "peptides"])]
    no_fixed_mods: bool,
    /// Add no decoys.
    #[arg(long, overrides_with = "decoys", conflicts_with_all = ["decoy_method", "decoy_seed"])]
    no_decoys: bool,
}

#[cfg(feature = "clap")]
impl LibraryFlags {
    pub fn settings(&self) -> LibrarySettings {
        let mut settings = self.chosen.clone();
        if self.no_fixed_mods {
            settings.fixed_mods = Some(Vec::new());
        }
        if self.no_decoys {
            settings.decoys = Some(false);
        }
        settings
    }
}

/// Every setting with its value.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedSettings {
    pub model: ModelSource,
    pub digestion: Digestion,
    pub fixed_mods: Vec<String>,
    pub variable_mods: Vec<String>,
    pub max_variable_mods: usize,
    pub precursors: PrecursorRules,
    pub min_intensity: f64,
    /// `None` keeps them all.
    pub max_fragments: Option<usize>,
    pub decoys: Decoys,
}

impl LibrarySettings {
    /// These settings, and those of `fallback` where nothing was chosen.
    pub fn or(self, fallback: Self) -> Self {
        Self {
            model: self.model.or(fallback.model),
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

    /// What applies when nobody chooses. No limit on the fragments, nor on the precursor m/z.
    pub fn defaults() -> Self {
        Self {
            model: Some("builtin:small-v0".into()),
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
            min_intensity: Some(0.01),
            max_fragments: None,
            decoys: Some(false),
            decoy_method: Some(DecoyMethod::PseudoReverse),
            decoy_seed: Some(42),
        }
    }

    /// Add its default to the help of `arg`: from `self`, what the program wants different, or
    /// from [`Self::defaults`]. For `#[command(mut_args(...))]` on the program's arguments.
    #[cfg(feature = "clap")]
    pub fn show_default(self, arg: clap::Arg) -> clap::Arg {
        use clap::builder::StyledStr;
        use serde_json::Value;

        let defaults = serde_json::to_value(self.or(Self::defaults()));
        let defaults = defaults.expect("settings are plain values");
        let default = match &defaults[arg.get_id().as_str()] {
            Value::Null => return arg,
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

    /// Fill in the default of everything that was not chosen.
    ///
    /// # Errors
    ///
    /// An unknown built-in model, half a precursor m/z range, or a decoy setting that nothing
    /// would use.
    pub fn resolve(self) -> Result<ResolvedSettings> {
        if self.decoys.is_none() && (self.decoy_method.is_some() || self.decoy_seed.is_some()) {
            bail!("a decoy method or seed needs decoys to be on");
        }
        if self.decoy_seed.is_some() && self.decoy_method != Some(DecoyMethod::Shuffle) {
            bail!("a decoy seed needs the shuffle decoy method");
        }
        let Self {
            model: Some(model),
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
            min_intensity: Some(min_intensity),
            max_fragments,
            decoys: Some(decoys),
            decoy_method: Some(decoy_method),
            decoy_seed,
        } = self.or(Self::defaults())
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
        let decoys = match (decoys, decoy_method, decoy_seed) {
            (false, _, _) => Decoys::None,
            (true, DecoyMethod::PseudoReverse, _) => Decoys::PseudoReverse,
            (true, DecoyMethod::Shuffle, Some(seed)) => Decoys::Shuffle { seed },
            (true, DecoyMethod::Shuffle, None) => unreachable!("a seed has a default"),
        };
        Ok(ResolvedSettings {
            model: ModelSource::from_spec(&model)?,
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
            min_intensity,
            max_fragments,
            decoys,
        })
    }
}

impl ResolvedSettings {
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

/// As a configuration file would spell them, to record what a program used.
impl From<ResolvedSettings> for LibrarySettings {
    fn from(resolved: ResolvedSettings) -> Self {
        let mz_range = resolved.precursors.mz_range;
        let (decoy_method, decoy_seed) = match resolved.decoys {
            Decoys::None => (None, None),
            Decoys::PseudoReverse => (Some(DecoyMethod::PseudoReverse), None),
            Decoys::Shuffle { seed } => (Some(DecoyMethod::Shuffle), Some(seed)),
        };
        Self {
            model: Some(resolved.model.spec()),
            missed_cleavages: Some(resolved.digestion.missed_cleavages),
            min_length: Some(resolved.digestion.min_length),
            max_length: Some(resolved.digestion.max_length),
            min_charge: Some(resolved.precursors.min_charge),
            max_charge: Some(resolved.precursors.max_charge),
            min_precursor_mz: mz_range.map(|range| range.mz_min()),
            max_precursor_mz: mz_range.map(|range| range.mz_max()),
            fixed_mods: Some(resolved.fixed_mods),
            variable_mods: Some(resolved.variable_mods),
            max_variable_mods: Some(resolved.max_variable_mods),
            min_intensity: Some(resolved.min_intensity),
            max_fragments: resolved.max_fragments,
            decoys: Some(resolved.decoys != Decoys::None),
            decoy_method,
            decoy_seed,
        }
    }
}

#[cfg(all(test, feature = "clap"))]
mod tests {
    use clap::Parser;

    use super::*;

    fn ours() -> LibrarySettings {
        LibrarySettings {
            max_length: Some(25),
            max_fragments: Some(12),
            ..Default::default()
        }
    }

    #[derive(Parser)]
    #[command(mut_args(|arg| ours().show_default(arg)))]
    struct Program {
        #[command(flatten)]
        library: LibraryFlags,
    }

    fn flags(argv: &[&str]) -> LibrarySettings {
        let argv = ["program", "--fasta", "p.fasta"].iter().chain(argv);
        Program::try_parse_from(argv).unwrap().library.settings()
    }

    #[test]
    fn a_flag_beats_the_file_which_beats_the_program_which_beats_the_default() {
        let file: LibrarySettings = serde_json::from_str(
            r#"{"decoys": true, "decoy_method": "shuffle", "decoy_seed": 7, "fixed_mods": ["K[UNIMOD:737]"],
                "min_length": 8, "max_length": 20}"#,
        )
        .unwrap();
        let resolve = |argv: &[&str]| {
            let layers = flags(argv).or(file.clone()).or(ours());
            layers.resolve().unwrap()
        };

        let plain = resolve(&["--min-length", "9"]);
        assert_eq!(plain.digestion.min_length, 9);
        assert_eq!(plain.digestion.max_length, 20);
        assert_eq!(plain.max_fragments, Some(12));
        assert_eq!(plain.digestion.missed_cleavages, 2);
        assert_eq!(plain.fixed_mods, ["K[UNIMOD:737]"]);
        assert_eq!(plain.decoys, Decoys::Shuffle { seed: 7 });
        let recorded = LibrarySettings::from(plain.clone());
        assert_eq!(recorded.resolve().unwrap(), plain);

        let reversed = resolve(&["--decoy-method", "pseudo-reverse"]);
        assert_eq!(reversed.decoys, Decoys::PseudoReverse);
        let off = resolve(&["--no-decoys", "--no-fixed-mods"]);
        assert_eq!(off.decoys, Decoys::None);
        assert!(off.fixed_mods.is_empty());
        assert_eq!(flags(&["--no-decoys", "--decoys"]).decoys, Some(true));
        assert_eq!(flags(&["--decoys", "--no-decoys"]).decoys, Some(false));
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
            assert!(flags(argv).resolve().is_err(), "{argv:?}");
        }
        for argv in [
            &["program"][..],
            &["program", "--fasta", "p.fasta", "--peptides", "p.tsv"],
            &["program", "--peptides", "p.tsv", "--min-length", "7"],
            &[
                "program",
                "--fasta",
                "p.fasta",
                "--no-decoys",
                "--decoy-seed",
                "7",
            ],
        ] {
            assert!(Program::try_parse_from(argv).is_err(), "{argv:?}");
        }
        assert!(serde_json::from_str::<LibrarySettings>(r#"{"min_lenght": 7}"#).is_err());
    }
}
