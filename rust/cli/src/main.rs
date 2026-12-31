//! msspeculator Rust inference CLI: FASTA libraries, peptide prediction, and model diagnostics.

use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use msspeculator_core::{builtin, fit, predict, speclib, ModelSource, MsContext, Prediction};
use serde_json::json;

mod diagnostics;
mod progress;
use msspeculator_inference::{
    check_against, library, sidecar_path, write_peptide_library, DecoyMethod, LibraryCheck,
    LibraryProvenance, PeptideLibraryOptions, PeptideStreamOptions, Settings,
};

#[derive(Parser)]
#[command(
    name = "msspeculator-cli",
    about = "Generate libraries, predict peptides, or render model diagnostics."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Predict one peptide and print one JSON object.
    Predict(PredictArgs),
    /// Build a spectral library from a FASTA or charged peptide TSV.
    ///
    /// Boxed because it carries far more options than any other command, and an enum is as
    /// large as its largest variant.
    Library(Box<LibraryArgs>),
    /// Run a built-in model health panel and write diagnostic artifacts.
    RunDoctor(DoctorArgs),
    /// Fit the acquisition context that best explains a published spectral library.
    FitContext(FitContextArgs),
}

/// `--add-unimod ACCESSION[:MASS]`: a modification the library contains.
///
/// The mass is optional and only needed when the file spells a shift more coarsely than the
/// automatic tolerance accepts, DIA-NN writes 6C-CysPAT as `+221.082`, which is 3e-4 from the
/// table. Stating it is a declaration that the rounding is intended, not a widening of the
/// tolerance for every modification.
#[derive(Clone)]
struct AddUnimod {
    accession: u32,
    observed_mass: Option<f64>,
}

impl FromStr for AddUnimod {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let (accession, mass) = match value.split_once(':') {
            Some((accession, mass)) => (accession, Some(mass)),
            None => (value, None),
        };
        Ok(Self {
            accession: accession
                .trim()
                .parse()
                .map_err(|_| format!("{accession:?} is not a UNIMOD accession"))?,
            observed_mass: match mass {
                Some(mass) => Some(
                    mass.trim()
                        .parse()
                        .map_err(|_| format!("{mass:?} is not a mass"))?,
                ),
                None => None,
            },
        })
    }
}

#[derive(clap::Args)]
struct ArtifactArgs {
    /// The model: a path to a .safetensors artifact (from `msspeculator export-rust`), or
    /// `builtin:NAME` for one compiled into this binary. Defaults to the bundled model, so a
    /// fresh build predicts without staging anything.
    #[arg(long, default_value = "builtin:small-v0")]
    model: String,
    /// Override the artifact activation for a controlled inference benchmark.
    #[arg(long, value_name = "ACTIVATION")]
    activation: Option<String>,
}

/// A parsed `--ms-context`, keeping the text the user wrote so the report echoes their words
/// rather than a re-rendering of them.
#[derive(Clone)]
struct MsContextArg {
    raw: String,
    resolved: MsContext,
}

impl FromStr for MsContextArg {
    type Err = String;

    /// Four `::`-separated acquisition factors, or a bare name for a setup fitted into the
    /// artifact. The separator is what distinguishes them: a library's setup name is a label,
    /// and nothing about it parses as a factor list, so there is no ambiguity to resolve.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let raw = value.to_string();
        if !value.contains("::") {
            if value.trim().is_empty() {
                return Err(
                    "expected a setup name or INSTRUMENT::DETECTOR::FRAGMENTATION::ENERGY"
                        .to_string(),
                );
            }
            return Ok(Self {
                raw,
                resolved: MsContext::Named(value.to_string()),
            });
        }
        let parts: Vec<&str> = value.split("::").collect();
        if parts.len() != 4 {
            return Err("expected INSTRUMENT::DETECTOR::FRAGMENTATION::ENERGY".to_string());
        }
        let energy = parts[3]
            .parse()
            .map_err(|_| format!("energy {:?} is not a number", parts[3]))?;
        Ok(Self {
            raw,
            resolved: MsContext::Factors {
                instrument: parts[0].to_string(),
                detector: parts[1].to_string(),
                fragmentation: parts[2].to_string(),
                energy: Some(energy),
            },
        })
    }
}

#[derive(clap::Args)]
struct ContextArgs {
    /// Acquisition context: a named setup fitted with `fit-context`, or the factors spelled out
    /// as "INSTRUMENT::DETECTOR::FRAGMENTATION::ENERGY".
    #[arg(long, conflicts_with = "nce")]
    ms_context: Option<MsContextArg>,
    /// Shorthand: collision energy only (unknown instrument/detector/fragmentation).
    #[arg(long, conflicts_with = "ms_context")]
    nce: Option<f32>,
    /// Named chromatography context (dataset) for raw RT; absent means context-free iRT.
    #[arg(long)]
    chrom_context: Option<String>,
}

impl ContextArgs {
    fn ms_context(&self) -> Option<MsContext> {
        self.ms_context
            .as_ref()
            .map(|context| context.resolved.clone())
            .or_else(|| {
                self.nce.map(|energy| MsContext::Factors {
                    instrument: String::new(),
                    detector: String::new(),
                    fragmentation: String::new(),
                    energy: Some(energy),
                })
            })
    }
}

#[derive(clap::Args)]
struct PredictArgs {
    #[command(flatten)]
    artifact: ArtifactArgs,
    /// Peptide in the supported ProForma subset, for example `PEPC[UNIMOD:4]IDER`, optionally
    /// with global isotope labels (`<13C>`, `<15N>`, `<18O>`, `<D>`): `<15N>PEPTIDEK`.
    #[arg(long)]
    peptide: String,
    /// Precursor charge.
    #[arg(long)]
    charge: i64,
    #[command(flatten)]
    context: ContextArgs,
    /// Drop fragments below this base-peak-relative intensity.
    #[arg(long, default_value_t = 0.01)]
    min_intensity: f64,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum CliDecoyMethod {
    PseudoReverse,
    Shuffle,
}

impl From<CliDecoyMethod> for DecoyMethod {
    fn from(value: CliDecoyMethod) -> Self {
        match value {
            CliDecoyMethod::PseudoReverse => Self::PseudoReverse,
            CliDecoyMethod::Shuffle => Self::Shuffle,
        }
    }
}

#[derive(clap::Args)]
#[command(group(clap::ArgGroup::new("sequence_source").required(true).args(["fasta", "peptides"])))]
struct LibraryArgs {
    #[command(flatten)]
    artifact: ArtifactArgs,
    /// FASTA to digest.
    #[arg(long)]
    fasta: Option<PathBuf>,
    /// TSV with charged ProForma and protein IDs. Requires mzSpecLib output.
    #[arg(long)]
    peptides: Option<PathBuf>,
    /// Output path. Peptide TSV input requires `.mzspeclib.txt` or `.mzspeclib` (optionally `.gz`).
    /// FASTA input also supports DIA-NN TSV for other suffixes.
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 2, conflicts_with = "peptides")]
    missed_cleavages: usize,
    #[arg(long, default_value_t = 7, conflicts_with = "peptides")]
    min_length: usize,
    #[arg(long, default_value_t = 30, conflicts_with = "peptides")]
    max_length: usize,
    #[arg(long, default_value_t = 2, conflicts_with = "peptides")]
    min_charge: i64,
    #[arg(long, default_value_t = 4, conflicts_with = "peptides")]
    max_charge: i64,
    /// Keep only precursors whose monoisotopic m/z is at least this (inclusive), so precursors
    /// outside the acquisition's range are never predicted. Requires `--max-precursor-mz`. FASTA
    /// input only.
    #[arg(
        long,
        value_name = "MZ",
        requires = "max_precursor_mz",
        conflicts_with = "peptides"
    )]
    min_precursor_mz: Option<f64>,
    /// Keep only precursors whose monoisotopic m/z is at most this (inclusive). Requires
    /// `--min-precursor-mz`. FASTA input only.
    #[arg(
        long,
        value_name = "MZ",
        requires = "min_precursor_mz",
        conflicts_with = "peptides"
    )]
    max_precursor_mz: Option<f64>,
    /// Fixed modification rule, `C[UNIMOD:4]`, or global isotope label, `<15N>`. Repeatable.
    ///
    /// A site rule is `TARGETS[MOD]` (`C[UNIMOD:4]`, `STY[UNIMOD:21]`), `[MOD]-` for the peptide
    /// N-terminus or `-[MOD]` for the C-terminus; MOD is `UNIMOD:N`, `Formula:...` or a signed
    /// mass delta. A global label rule has no target and labels every peptide: `<13C>`, `<15N>`,
    /// `<18O>`, `<D>`, or several together (`<13C><15N>`). Defaults to `C[UNIMOD:4]`; giving
    /// any `--fixed-mod` replaces the default, so keep it with `--fixed-mod 'C[UNIMOD:4]'
    /// --fixed-mod '<15N>'`.
    #[arg(long, value_name = "RULE", action = clap::ArgAction::Append, conflicts_with = "peptides")]
    fixed_mod: Vec<String>,
    /// Disable the default fixed `C[UNIMOD:4]` rule.
    #[arg(long, conflicts_with_all = ["fixed_mod", "peptides"])]
    no_fixed_mods: bool,
    /// Variable modification rule, `M[UNIMOD:35]`, or global isotope label, `<15N>`. Repeatable.
    ///
    /// Same rule syntax as `--fixed-mod`. A variable global label emits every peptide both
    /// unlabelled and labelled, e.g. `--variable-mod '<15N>'`; labels: `<13C>`, `<15N>`,
    /// `<18O>`, `<D>`, or several applied together (`<13C><15N>`). A label does not count toward
    /// `--max-variable-mods`: it is one on/off choice per peptide, and it combines with every
    /// variable site form. Defaults to `M[UNIMOD:35]`; giving any `--variable-mod` replaces the
    /// default, so keep it with `--variable-mod 'M[UNIMOD:35]' --variable-mod '<15N>'`.
    #[arg(long, value_name = "RULE", action = clap::ArgAction::Append, conflicts_with = "peptides")]
    variable_mod: Vec<String>,
    /// Maximum total number of variable modification placements per peptide. Variable global
    /// labels do not count toward it.
    #[arg(long, default_value_t = 1, conflicts_with = "peptides")]
    max_variable_mods: usize,
    #[command(flatten)]
    context: ContextArgs,
    /// Drop fragments below this base-peak-relative intensity.
    #[arg(long, default_value_t = 0.01)]
    min_intensity: f64,
    /// Keep at most this many of the strongest fragments per precursor. Applied after
    /// `--min-intensity`, so a precursor with fewer surviving peaks keeps all of them.
    #[arg(long, value_name = "N")]
    max_fragments: Option<usize>,
    /// Where to write the resolved-configuration sidecar. Defaults to `<out>.config.json`.
    #[arg(long, value_name = "PATH", conflicts_with = "no_config_out")]
    config_out: Option<PathBuf>,
    /// Skip the resolved-configuration sidecar.
    #[arg(long)]
    no_config_out: bool,
    /// Generate decoys. FASTA uses pseudo-reverse; peptide TSV uses --decoy-method.
    #[arg(long)]
    decoys: bool,
    /// Decoy method for peptide TSV builds.
    #[arg(long, value_enum, requires = "peptides")]
    decoy_method: Option<CliDecoyMethod>,
    /// Seed for shuffled peptide TSV decoys.
    #[arg(long, requires = "peptides")]
    decoy_seed: Option<u64>,
    /// Suppress the progress line. It already goes quiet when stderr is not a terminal, so this
    /// is for a log that should carry only the summary.
    #[arg(long)]
    no_progress: bool,
}

#[derive(clap::Args)]
struct DoctorArgs {
    #[command(flatten)]
    artifact: ArtifactArgs,
    /// Directory for diagnostic artifacts.
    #[arg(long, default_value = "model-doctor")]
    out: PathBuf,
}

#[derive(clap::Args)]
struct FitContextArgs {
    #[command(flatten)]
    artifact: ArtifactArgs,
    /// Local path to a Spectronaut or DIA-NN TSV library. Remote libraries are downloaded first:
    /// this reads the file directly and has no object-store client.
    #[arg(long)]
    library: PathBuf,
    /// Modification present in the library, as ACCESSION or ACCESSION:MASS. Repeatable.
    #[arg(long = "add-unimod", value_name = "ACCESSION[:MASS]")]
    add_unimod: Vec<AddUnimod>,
    /// Acquisition factors the library was measured with. Omitted names resolve to the neutral
    /// row, so a library from an unrecorded setup still fits.
    #[arg(long, default_value = "")]
    instrument: String,
    #[arg(long, default_value = "")]
    detector: String,
    #[arg(long, default_value = "")]
    fragmentation: String,
    /// Maximum passes over the training precursors. Held-out agreement is checked after each and
    /// the best-scoring context is returned, so raising this cannot make the answer worse.
    #[arg(long, default_value_t = 12)]
    epochs: usize,
    /// Act on DIA-NN's `ExcludeFromAssay`. Off by default: it marks transitions skipped for
    /// quantification, not wrong ones, and honouring it can cut a library's depth by two thirds.
    #[arg(long)]
    drop_excluded: bool,
    /// Store the fitted context in the artifact under this name, addressable afterwards as
    /// `--ms-context NAME`. Requires `--out`; refitting an existing name replaces its row.
    #[arg(long, value_name = "NAME", requires = "out")]
    save_as: Option<String>,
    /// Where to write the artifact carrying the fitted row. Never in place: the input artifact
    /// is the reference point a fit is judged against.
    #[arg(long, requires = "save_as")]
    out: Option<PathBuf>,
}

fn run_fit_context(args: FitContextArgs) -> Result<()> {
    let mut artifact = builtin::load_model(&args.artifact.model)?.artifact;
    library::apply_activation_override(&mut artifact, args.artifact.activation.as_deref())?;

    let spec = speclib::LibrarySpec {
        context: args.library.display().to_string(),
        instrument: args.instrument.clone(),
        detector: args.detector.clone(),
        fragmentation: args.fragmentation.clone(),
        aliases: args
            .add_unimod
            .iter()
            .map(|declared| speclib::ModAlias {
                accession: declared.accession,
                observed_mass: declared.observed_mass,
            })
            .collect(),
        retention: speclib::RetentionSource::Normalized,
        drop_excluded: args.drop_excluded,
    };
    let (precursors, stats) = speclib::read_speclib(&args.library, &spec)?;
    if !stats.unmapped_masses.is_empty() {
        anyhow::bail!(
            "library contains mass shifts no --add-unimod explains: {}. Declare each one, with \
             its spelled mass if the file rounds it.",
            stats.unmapped_masses.join(", ")
        );
    }

    let config = fit::FitConfig {
        epochs: args.epochs,
        ..fit::FitConfig::default()
    };
    let report = fit::fit_ms_context(&artifact, &precursors, &config)?;
    let mut saved = serde_json::Value::Null;
    if let (Some(name), Some(out)) = (&args.save_as, &args.out) {
        let row = artifact.set_ms_context(name, &report.context)?;
        artifact.save(out)?;
        saved = serde_json::json!({"setup": name, "row": row, "artifact": out});
    }
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "library": args.library.display().to_string(),
            "stats": {
                "rows": stats.rows,
                "decoys": stats.decoys,
                "excluded": stats.excluded,
                "precursors": stats.precursors,
                "precursors_without_fragments": stats.precursors_without_fragments,
                "fragments_dropped": stats.fragments_dropped,
            },
            "split": {
                "salt": config.split.salt,
                "train": report.train,
                "val": report.val,
                "test": report.test,
            },
            "fit": {
                "context_dim": report.context_dim,
                "spectral_angle_before": report.spectral_angle_before,
                "spectral_angle_after": report.spectral_angle_after,
                "context": report.context,
            },
            "objective": report.objective,
            "held_out": report.held_out,
            "saved": saved,
        }))?
    );
    Ok(())
}

fn to_json(
    prediction: &Prediction,
    ms_context: Option<&String>,
    chrom_context: Option<&String>,
) -> serde_json::Value {
    json!({
        "peptide": prediction.peptide,
        "charge": prediction.charge,
        "precursor_mz": prediction.precursor_mz,
        "rt": prediction.rt,
        // Only present with a chromatography context, where `rt` is that dataset's gradient time
        // and this is the context-free index the same peptide sits at.
        "irt": prediction.irt,
        "ccs": prediction.ccs,
        "ms_context": ms_context,
        "chrom_context": chrom_context,
        "fragments": {
            "ion": prediction.fragments.ion,
            "ord": prediction.fragments.ord,
            "z": prediction.fragments.z,
            "mz": prediction.fragments.mz,
            "rel": prediction.fragments.rel,
        }
    })
}

fn run_predict(args: PredictArgs) -> Result<()> {
    let mut artifact = builtin::load_model(&args.artifact.model)?.artifact;
    library::apply_activation_override(&mut artifact, args.artifact.activation.as_deref())?;
    let ms_context = args.context.ms_context();
    let prediction = predict(
        &artifact,
        &args.peptide,
        args.charge,
        ms_context.as_ref(),
        args.context.chrom_context.as_deref(),
        args.min_intensity,
    )?;
    let raw_ms_context = args.context.ms_context.as_ref().map(|context| &context.raw);
    println!(
        "{}",
        serde_json::to_string(&to_json(
            &prediction,
            raw_ms_context,
            args.context.chrom_context.as_ref(),
        ))?
    );
    Ok(())
}

impl LibraryArgs {
    /// Written by default: a library whose settings live only in a shell history cannot be
    /// regenerated. `--no-config-out` is the explicit opt out, and clap already refuses it
    /// together with `--config-out`.
    fn sidecar_path(&self) -> Option<PathBuf> {
        if self.no_config_out {
            return None;
        }
        Some(
            self.config_out
                .clone()
                .unwrap_or_else(|| sidecar_path(&self.out)),
        )
    }
}

/// Say what a rebuild is about to replace, before it truncates anything.
///
/// A warning and not a refusal, and one that cannot fail the build either: regenerating a library
/// in place is the ordinary case, and the only thing the old file knew that nothing else does is
/// what it was built from.
///
/// Given the settings the run has already resolved, so the comparison is against exactly what is
/// about to be written and neither the FASTA nor the model is read a second time to ask. Silent
/// unless there is a file there, since there is nothing to replace otherwise.
fn report_overwrite(path: &Path, sidecar: Option<&Path>, expected: &Settings) {
    if !path.exists() {
        return;
    }
    let out = path.display();
    match check_against(path, sidecar, expected) {
        LibraryCheck::Same => {
            eprintln!("{out} was already built with these settings; rebuilding it")
        }
        LibraryCheck::Different(differences) => {
            eprintln!("overwriting {out}, built with different settings:");
            for difference in differences {
                eprintln!("  {difference}");
            }
        }
        LibraryCheck::Unknown => eprintln!("overwriting {out}, which carries no provenance"),
    }
}

fn run_library(args: LibraryArgs) -> Result<()> {
    let config_out = args.sidecar_path();
    let line = progress::ProgressLine::for_stderr(!args.no_progress);
    let report = |progress| line.update(progress);
    // Runs inside the build, at the moment everything has been resolved and nothing has been
    // truncated. That is the only point where the settings about to be written and the file about
    // to be replaced both exist.
    let overwrite = |provenance: &LibraryProvenance| {
        report_overwrite(&args.out, config_out.as_deref(), &provenance.settings);
    };
    let model = ModelSource::from_spec(&args.artifact.model)?;
    let stats = if let Some(peptides) = &args.peptides {
        if args.artifact.activation.is_some() || args.context.chrom_context.is_some() {
            bail!(
                "peptide TSV builds do not support activation or chromatography context overrides"
            );
        }
        let ms_context = args.context.ms_context();
        write_peptide_library(&PeptideLibraryOptions {
            stream: PeptideStreamOptions {
                model,
                ms_context: ms_context.as_ref(),
                min_intensity: args.min_intensity,
                max_fragments: args.max_fragments,
                generate_decoys: args.decoys,
                decoy_method: args
                    .decoy_method
                    .unwrap_or(CliDecoyMethod::PseudoReverse)
                    .into(),
                decoy_seed: args.decoy_seed.unwrap_or(42),
                progress: Some(&report),
            },
            peptides,
            out: &args.out,
            config_out: config_out.as_deref(),
            before_writing: Some(&overwrite),
        })?
    } else {
        let ms_context = args.context.ms_context();
        let default_fixed = ["C[UNIMOD:4]".to_string()];
        let default_variable = ["M[UNIMOD:35]".to_string()];
        let fixed_mods: &[String] = if args.no_fixed_mods {
            &[]
        } else if args.fixed_mod.is_empty() {
            &default_fixed
        } else {
            &args.fixed_mod
        };
        let variable_mods: &[String] = if args.variable_mod.is_empty() {
            &default_variable
        } else {
            &args.variable_mod
        };
        let precursor_mz_range = match (args.min_precursor_mz, args.max_precursor_mz) {
            (Some(mz_min), Some(mz_max)) => Some(library::PrecursorMzRange::new(mz_min, mz_max)?),
            (None, None) => None,
            (Some(_), None) | (None, Some(_)) => {
                unreachable!("clap requires both precursor m/z bounds together")
            }
        };
        let stream = library::StreamOptions {
            model,
            fasta: args
                .fasta
                .as_deref()
                .expect("clap requires a sequence source"),
            activation: args.artifact.activation.as_deref(),
            ms_context: ms_context.as_ref(),
            chrom_context: args.context.chrom_context.as_deref(),
            min_intensity: args.min_intensity,
            missed_cleavages: args.missed_cleavages,
            min_length: args.min_length,
            max_length: args.max_length,
            min_charge: args.min_charge,
            max_charge: args.max_charge,
            precursor_mz_range,
            fixed_mods,
            variable_mods,
            max_variable_mods: args.max_variable_mods,
            max_fragments: args.max_fragments,
            generate_decoys: args.decoys,
            progress: Some(&report),
        };
        library::write_library(&library::LibraryOptions {
            out: &args.out,
            config_out: config_out.as_deref(),
            stream,
            before_writing: Some(&overwrite),
        })?
    };
    // No explicit wipe: `ProgressLine`'s `Drop` restores the terminal on the error path too,
    // which is the path that has it drawn.
    drop(line);
    eprintln!(
        "{} proteins -> {} peptides -> {} precursors ({} decoys) -> {} fragments -> {} in {:.1}s ({:.1}s digesting, {:.1}s loading the model)",
        stats.proteins,
        stats.peptides,
        stats.precursors,
        stats.decoys,
        stats.fragments,
        args.out.display(),
        (stats.digest + stats.load + stats.predict).as_secs_f64(),
        stats.digest.as_secs_f64(),
        stats.load.as_secs_f64(),
    );
    if stats.precursors_outside_mz_range > 0 {
        eprintln!(
            "{} precursors outside the precursor m/z range were not predicted",
            stats.precursors_outside_mz_range
        );
    }
    Ok(())
}

fn run_doctor(args: DoctorArgs) -> Result<()> {
    let mut artifact = builtin::load_model(&args.artifact.model)?.artifact;
    library::apply_activation_override(&mut artifact, args.artifact.activation.as_deref())?;
    let report = diagnostics::run_doctor(&artifact, &args.out)?;
    println!("{}", report.terminal_plot);
    eprintln!(
        "{} iRT standards -> {}, {}, {} (slope={:.4}, intercept={:.4}, R2={:.4}, MAE={:.4})",
        report.summary.n,
        report.svg_path.display(),
        report.report_path.display(),
        report.predictions_path.display(),
        report.summary.slope,
        report.summary.intercept,
        report.summary.r_squared,
        report.summary.mae
    );
    // Retention says whether the model is on the right scale; this says whether it predicts the
    // spectrum, which is the part a search engine actually consumes.
    for score in &report.spectra {
        eprintln!(
            "{:<26} {:<26} z={} spectral_angle={:.4}",
            score.dataset, score.proforma, score.charge, score.spectral_angle
        );
    }
    eprintln!(
        "{} reference spectra -> mean spectral angle {:.4}",
        report.spectra.len(),
        report.mean_spectral_angle()
    );
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Predict(args) => run_predict(args),
        Command::Library(args) => run_library(*args),
        Command::RunDoctor(args) => run_doctor(args),
        Command::FitContext(args) => run_fit_context(args),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_accepts_one_sequence_source_and_peptide_decoy_options() {
        let parsed = Cli::try_parse_from([
            "msspeculator-cli",
            "library",
            "--peptides",
            "peptides.tsv",
            "--out",
            "library.mzspeclib.txt",
            "--decoys",
            "--decoy-method",
            "shuffle",
            "--decoy-seed",
            "7",
        ])
        .unwrap();
        let Command::Library(args) = parsed.command else {
            panic!("expected library command");
        };
        assert_eq!(args.peptides.as_deref(), Some(Path::new("peptides.tsv")));
        assert!(matches!(args.decoy_method, Some(CliDecoyMethod::Shuffle)));
        assert_eq!(args.decoy_seed, Some(7));

        for extra in ["--fasta", "--min-length"] {
            let mut argv = vec![
                "msspeculator-cli",
                "library",
                "--peptides",
                "peptides.tsv",
                "--out",
                "library.mzspeclib.txt",
                extra,
            ];
            argv.push(if extra == "--fasta" {
                "proteome.fasta"
            } else {
                "7"
            });
            assert!(Cli::try_parse_from(argv).is_err());
        }
    }

    /// A range is both bounds or neither: half a range would have to invent the other end.
    #[test]
    fn a_precursor_mz_range_needs_both_bounds() {
        let library = |extra: &[&'static str]| {
            let mut argv = vec![
                "msspeculator-cli",
                "library",
                "--fasta",
                "proteome.fasta",
                "--out",
                "library.tsv",
            ];
            argv.extend_from_slice(extra);
            Cli::try_parse_from(argv)
        };
        let parsed = library(&["--min-precursor-mz", "400", "--max-precursor-mz", "1000"]).unwrap();
        let Command::Library(args) = parsed.command else {
            panic!("expected library command");
        };
        assert_eq!(args.min_precursor_mz, Some(400.0));
        assert_eq!(args.max_precursor_mz, Some(1000.0));

        assert!(library(&["--min-precursor-mz", "400"]).is_err());
        assert!(library(&["--max-precursor-mz", "1000"]).is_err());
    }

    #[test]
    fn ms_context_reads_a_bare_name_as_a_setup_and_four_parts_as_factors() {
        let factors: MsContextArg = "Lumos::FTMS::HCD::28".parse().unwrap();
        match factors.resolved {
            MsContext::Factors {
                instrument, energy, ..
            } => {
                assert_eq!(instrument, "Lumos");
                assert_eq!(energy, Some(28.0));
            }
            MsContext::Named(name) => panic!("read a factor list as the setup {name:?}"),
        }

        let named: MsContextArg = "Evosep60SPD_heron".parse().unwrap();
        match named.resolved {
            MsContext::Named(name) => assert_eq!(name, "Evosep60SPD_heron"),
            MsContext::Factors { .. } => panic!("read a setup name as factors"),
        }
    }

    #[test]
    fn a_half_written_factor_list_is_an_error_rather_than_a_setup_name() {
        // The failure this guards: silently treating "Lumos::FTMS::HCD" as a setup name would
        // report an unknown setup, sending the user looking for the wrong mistake.
        assert!("Lumos::FTMS::HCD".parse::<MsContextArg>().is_err());
        assert!("".parse::<MsContextArg>().is_err());
    }

    /// `predict` takes a ProForma global isotope label the way it takes any peptide.
    #[test]
    fn predict_accepts_a_globally_labelled_peptide() {
        let parsed = Cli::try_parse_from([
            "msspeculator-cli",
            "predict",
            "--peptide",
            "<15N>PEPTIDEK",
            "--charge",
            "2",
        ])
        .unwrap();
        let Command::Predict(args) = parsed.command else {
            panic!("expected predict command");
        };
        run_predict(args).unwrap();
    }

    /// The global-label form is discoverable from `library --help`, not only from the README.
    #[test]
    fn library_help_shows_global_label_rules() {
        use clap::CommandFactory;
        let mut command = Cli::command();
        let library = command
            .find_subcommand_mut("library")
            .expect("library subcommand");
        let help = library.render_long_help().to_string();
        for expected in [
            "--variable-mod '<15N>'",
            "`<13C>`, `<15N>`, `<18O>`, `<D>`",
            "does not count toward `--max-variable-mods`",
            "Variable global labels do not count toward it",
        ] {
            assert!(
                help.contains(expected),
                "{expected:?} missing from:\n{help}"
            );
        }
    }
}
