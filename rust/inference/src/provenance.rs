//! What produced a library, recorded so it can be regenerated.
//!
//! Serialized into an mzSpecLib header and into the sidecar beside a written library. Its own
//! module because it shares no data and no vocabulary with digestion, batching, or thread
//! orchestration, which is the rest of [`crate::library`].

use std::collections::BTreeMap;
use std::path::Path;

use msspeculator_core::builtin::HashFileError;
use msspeculator_core::Artifact;
use serde_json::Value;

use crate::error::LibraryError;
use crate::library::{LibraryStats, PrecursorMzRange};
use crate::peptide_library::digest_groups;
use crate::request::{Decoys, LibraryRequest, Source};

/// What produced a library, and from what.
///
/// Serialized whole into an mzSpecLib header and into the sidecar beside a written library, so
/// the copy inside the file and the copy next to it cannot disagree. Field names are the JSON
/// keys; renaming one changes published output, which `sidecar_keys_are_stable` pins.
///
/// Two ways of saying a value is absent, and they mean different things:
///
/// - **`null`** is a knob nobody set. `context.ms`, `context.chrom`, `retention.raw`,
///   `fragments.max_fragments` and `output` all serialize this way, so a reader can see the
///   question was considered and declined.
/// - **omitted** is not known yet. Only `output.counts`, which exists once the last spectrum has
///   been written.
///
/// A new field picks one of those two deliberately.
#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct LibraryProvenance {
    pub generator: Generator,
    /// Everything the options decided, flattened so `digestion`, `context` and the rest sit at
    /// the top of the document where they always have.
    #[serde(flatten)]
    pub settings: Settings,
    pub retention: Retention,
    /// Absent when a caller supplied its own sink: there is then no path, no suffix-chosen
    /// format, and no compression, and inventing values for them would put claims in the
    /// provenance that nothing produced.
    pub output: Option<Output>,
}

/// Everything that determines what a library contains.
///
/// The question this answers is not "were the same arguments typed" but "would the same library
/// be generated", and that is the test for whether a field belongs here: does changing it change
/// a byte of the output? Everything that does is in, including the constants — a library built
/// when `decoys.collision_policy` meant something else is a different library, so those strings
/// are published values rather than documentation. Everything that does not is out, which is why
/// nothing here needs a loaded artifact, a written file, or the version of the tool that did the
/// writing; those live on [`LibraryProvenance`] beside it.
///
/// `every_option_that_changes_the_library_changes_the_settings` is that rule as a test. It is the
/// check worth keeping green: a knob missing from here is a knob two libraries can differ by and
/// still compare equal, which is the one way [`crate::check`] can give a wrong answer rather than
/// no answer.
///
/// The one thing it cannot promise is equivalence across releases. Two builds of this tool from
/// different commits can generate different libraries from identical settings, and comparing
/// `generator.*` would flag every upgrade; so the claim is scoped to what a settings document can
/// support, and a reader wanting more has the commit recorded beside it.
///
/// Flattened into the published document, so these are top-level keys and moving a field between
/// here and `LibraryProvenance` renames nothing.
#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct Settings {
    pub inputs: Inputs,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub digestion: Option<Digestion>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modifications: Option<Modifications>,
    pub context: Contexts,
    pub fragments: FragmentPolicy,
    pub decoys: DecoyPolicy,
}

/// Which build of which tool wrote this.
#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct Generator {
    pub tool: &'static str,
    pub version: &'static str,
    pub commit: &'static str,
}

/// The two inputs, each with the digest of the bytes actually read.
#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct Inputs {
    /// The spec as asked for, which for a bundled model is a name rather than a path. A temp path
    /// is not an identity; the digest is, and it is computed from the loaded bytes either way.
    pub model: String,
    pub model_blake2b_256: String,
    /// The `--activation` override, or `None` where the artifact's own activation was used.
    ///
    /// Beside the model because it is a change to the model: it rewrites the artifact's
    /// activation, so it changes every predicted spectrum while leaving the digest alone. Two
    /// libraries that differ only by this differ in every peak, which is why it is recorded and
    /// not left to the bench notebook it was added for.
    pub activation_override: Option<String>,
    pub sequence: SequenceInput,
}

/// One sequence source. The tag makes the sources mutually exclusive in the published
/// provenance, and keeps a file's path and digest together.
#[derive(Clone, Debug, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SequenceInput {
    Fasta {
        path: String,
        blake2b_256: String,
    },
    Peptides {
        path: String,
        blake2b_256: String,
    },
    /// Peptides the caller held. The digest is over one JSON line per supplied peptide, in order:
    /// `[proforma, charge, [protein, ..], decoy, group]`.
    InMemoryPeptides {
        blake2b_256: String,
    },
}

#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct Digestion {
    pub enzyme: &'static str,
    pub missed_cleavages: usize,
    pub min_length: usize,
    pub max_length: usize,
    pub min_charge: i64,
    pub max_charge: i64,
    /// Which of those precursors the library kept: monoisotopic m/z in `mz_min..=mz_max`.
    ///
    /// Omitted rather than null when unset, against the rule above: libraries built before this
    /// knob existed have no such key, and a null would make every one of them differ from a
    /// rebuild with the same settings. Omitted reads the same as an old library, which is what an
    /// unset range produces.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub precursor_mz_range: Option<PrecursorMzRange>,
}

#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct Modifications {
    pub fixed: Vec<String>,
    pub variable: Vec<String>,
    pub max_variable_mods: usize,
}

#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct Contexts {
    pub ms: Option<MsContextProvenance>,
    pub chrom: Option<String>,
}

/// The acquisition context as requested: a fitted setup by name, or factors spelled out.
#[derive(Clone, Debug, serde::Serialize)]
#[serde(untagged)]
pub enum MsContextProvenance {
    Named {
        setup: String,
    },
    Factors {
        instrument: String,
        detector: String,
        fragmentation: String,
        energy: Option<f32>,
    },
}

impl From<&msspeculator_core::MsContext> for MsContextProvenance {
    fn from(context: &msspeculator_core::MsContext) -> Self {
        match context {
            msspeculator_core::MsContext::Named(name) => Self::Named {
                setup: name.clone(),
            },
            msspeculator_core::MsContext::Factors {
                instrument,
                detector,
                fragmentation,
                energy,
            } => Self::Factors {
                instrument: instrument.clone(),
                detector: detector.clone(),
                fragmentation: fragmentation.clone(),
                energy: *energy,
            },
        }
    }
}

/// What the retention numbers in this library actually are.
#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct Retention {
    pub normalized: NormalizedRetention,
    /// Present only under a chromatography context, where `rt` is a duration instead of an index.
    pub raw: Option<RawRetention>,
}

/// The normalized value is an index, not a duration, even though the vocabulary makes us declare
/// it in minutes; so the file says so in plain text rather than leaving a reader to infer it from
/// a unit that cannot be right.
#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct NormalizedRetention {
    pub term: &'static str,
    pub kind: &'static str,
    pub scale: &'static str,
    pub anchor_check: AnchorCheck,
}

/// Which index is a property of the corpus the model trained on, so the scale is stated as the
/// convention that defines it and then checked: predicting the two anchors says whether this
/// artifact is on that scale. An artifact from another corpus reports `on_scale: false` and its
/// own numbers rather than inheriting a claim that happens to be true of ours.
#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct AnchorCheck {
    pub on_scale: bool,
    pub max_abs_error: f64,
    pub anchors: Vec<Anchor>,
}

#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct Anchor {
    pub peptide: String,
    pub expected: f64,
    pub predicted: f64,
}

#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct RawRetention {
    pub term: &'static str,
    pub unit: &'static str,
    pub chrom_context: String,
}

#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct FragmentPolicy {
    pub min_intensity: f64,
    pub max_fragments: Option<usize>,
}

#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct DecoyPolicy {
    pub enabled: bool,
    pub method: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub protein_prefix: &'static str,
    pub collision_policy: &'static str,
}

/// Where the library went.
#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct Output {
    pub path: String,
    pub format: &'static str,
    pub compressed: bool,
    /// Absent until the last spectrum is written, since that is when they are known. Flattened,
    /// so they sit beside `path` in the document rather than under a nested key.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub counts: Option<Counts>,
    /// Absent until the run finishes, for the same reason as the counts and flattened the same
    /// way.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub timing: Option<Timing>,
}

/// What the run produced. One struct rather than four `Option` fields set together, so "counts
/// exist only after the last spectrum" is stated once instead of four times.
#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct Counts {
    pub proteins: usize,
    pub peptides: usize,
    pub precursors: usize,
    pub fragments: usize,
    pub decoys: usize,
}

/// How long the run took, one number per phase the build reported.
///
/// Recorded beside the counts because a progress bar showing it is gone the moment the terminal
/// scrolls, and "this build took 70 seconds, the last one took 700" is a question asked weeks
/// later. Rounded to milliseconds: nothing downstream can act on a finer number, and full `f64`
/// seconds would churn the sidecar's text on every rebuild.
///
/// One field per phase rather than two, because the three scale on unrelated things: digestion on
/// the proteome, prediction on the precursor count and the model, loading on the artifact and on
/// whether the page cache is cold. The three are disjoint and sum to the build.
#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct Timing {
    pub seconds_digesting: f64,
    pub seconds_loading: f64,
    pub seconds_predicting: f64,
}

fn seconds(duration: std::time::Duration) -> f64 {
    (duration.as_secs_f64() * 1000.0).round() / 1000.0
}

impl From<&LibraryStats> for Timing {
    fn from(stats: &LibraryStats) -> Self {
        Self {
            seconds_digesting: seconds(stats.digest),
            seconds_loading: seconds(stats.load),
            seconds_predicting: seconds(stats.predict),
        }
    }
}

impl From<&LibraryStats> for Counts {
    fn from(stats: &LibraryStats) -> Self {
        Self {
            proteins: stats.proteins,
            peptides: stats.peptides,
            precursors: stats.precursors,
            fragments: stats.fragments,
            decoys: stats.decoys,
        }
    }
}

impl LibraryProvenance {
    /// Flatten to JSON, which is how both the mzSpecLib header and the sidecar carry it.
    ///
    /// The `Value` round trip is load-bearing, not an intermediate to optimize away: a
    /// `serde_json::Value` map is a `BTreeMap`, so this emits keys sorted. Serializing the struct
    /// straight to a string would emit declaration order and silently rewrite the key order of
    /// every published sidecar and mzSpecLib header.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("provenance is plain data and always serializes")
    }
}

impl Settings {
    /// Resolve every knob as it applied, not as it was typed: defaults are recorded explicitly.
    ///
    /// Nothing here loads a model — a [`ModelSource`](msspeculator_core::ModelSource) reports its
    /// own digest — but the source is hashed, which is a full read of a file.
    pub(crate) fn resolve(
        request: &LibraryRequest<'_>,
        model_digest: &str,
    ) -> Result<Self, HashFileError> {
        let prediction = &request.prediction;
        let file = |path: &Path| -> Result<(String, String), HashFileError> {
            let digest = msspeculator_core::digest_file(path)?;
            Ok((path.display().to_string(), digest))
        };
        let list_collisions = match request.decoys {
            Decoys::None | Decoys::PseudoReverse => {
                "skip_if_stripped_sequence_is_a_target_or_conflicts_with_a_supplied_decoy"
            }
            Decoys::Shuffle { seed: _ } => {
                "retry_shuffle_then_skip_on_stripped_sequence_collision_or_supplied_precursor"
            }
        };
        let (sequence, digestion, modifications, collision_policy) = match &request.source {
            Source::Fasta {
                path,
                digestion,
                modifications,
                precursors,
            } => {
                let (path, blake2b_256) = file(path)?;
                (
                    SequenceInput::Fasta { path, blake2b_256 },
                    Some(Digestion {
                        enzyme: "trypsin",
                        missed_cleavages: digestion.missed_cleavages,
                        min_length: digestion.min_length,
                        max_length: digestion.max_length,
                        min_charge: precursors.min_charge,
                        max_charge: precursors.max_charge,
                        precursor_mz_range: precursors.mz_range,
                    }),
                    Some(Modifications {
                        fixed: modifications.fixed.to_vec(),
                        variable: modifications.variable.to_vec(),
                        max_variable_mods: modifications.max_variable,
                    }),
                    match request.decoys {
                        Decoys::None | Decoys::PseudoReverse => {
                            "skip_if_stripped_sequence_is_a_target"
                        }
                        Decoys::Shuffle { seed: _ } => {
                            "retry_shuffle_then_skip_on_stripped_sequence_collision"
                        }
                    },
                )
            }
            Source::Table(path) => {
                let (path, blake2b_256) = file(path)?;
                let sequence = SequenceInput::Peptides { path, blake2b_256 };
                (sequence, None, None, list_collisions)
            }
            Source::Peptides(groups) => {
                let blake2b_256 = digest_groups(groups);
                let sequence = SequenceInput::InMemoryPeptides { blake2b_256 };
                (sequence, None, None, list_collisions)
            }
        };
        Ok(Self {
            inputs: Inputs {
                model: prediction.model.spec(),
                model_blake2b_256: model_digest.to_string(),
                activation_override: prediction.activation.map(str::to_string),
                sequence,
            },
            digestion,
            modifications,
            context: Contexts {
                ms: prediction.ms_context.map(MsContextProvenance::from),
                chrom: prediction.chrom_context.map(str::to_string),
            },
            fragments: FragmentPolicy {
                min_intensity: prediction.min_intensity,
                max_fragments: prediction.max_fragments,
            },
            decoys: DecoyPolicy {
                enabled: request.decoys != Decoys::None,
                method: request.decoys.method(),
                seed: match request.decoys {
                    Decoys::None | Decoys::PseudoReverse => None,
                    Decoys::Shuffle { seed } => Some(seed),
                },
                protein_prefix: "DECOY_",
                collision_policy,
            },
        })
    }

    /// The settings as dotted `key -> value` pairs, which is how a check compares two of them.
    pub(crate) fn attributes(&self) -> BTreeMap<String, String> {
        flatten(&serde_json::to_value(self).expect("settings are plain data"))
    }
}

/// Resolve everything that determined the library's bytes.
///
/// The settings, plus what only a build knows: which release wrote it, where it went, and how
/// this artifact's retention anchors actually measured. Counts are not here; they are only known
/// once the library is written, so [`write_sidecar`] appends them. A library whose provenance
/// lives only in a shell history is one nobody can regenerate or trust, which is why this value
/// is both embedded (mzSpecLib) and written beside the library (sidecar) rather than reassembled
/// per format.
pub(crate) fn resolve_provenance(
    request: &LibraryRequest<'_>,
    output: Option<Output>,
    artifact: &Artifact,
    model_digest: &str,
) -> Result<LibraryProvenance, LibraryError> {
    let settings = Settings::resolve(request, model_digest)?;
    let anchors = msspeculator_core::landmarks::check_retention_scale(artifact)?;
    Ok(LibraryProvenance {
        generator: Generator {
            tool: "msspeculator-cli library",
            version: env!("CARGO_PKG_VERSION"),
            commit: env!("MSSPECULATOR_GIT_COMMIT"),
        },
        settings,
        retention: Retention {
            normalized: NormalizedRetention {
                term: "MS:1000896|normalized retention time",
                kind: "dimensionless index, minutes-like",
                scale: msspeculator_core::landmarks::SCALE_DESCRIPTION,
                anchor_check: AnchorCheck {
                    on_scale: anchors.on_scale(),
                    max_abs_error: anchors.max_abs_error,
                    anchors: anchors
                        .anchors
                        .iter()
                        .map(|(peptide, expected, predicted)| Anchor {
                            peptide: peptide.to_string(),
                            expected: *expected,
                            predicted: *predicted,
                        })
                        .collect(),
                },
            },
            raw: request.prediction.chrom_context.map(|name| RawRetention {
                term: "MS:1000894|retention time",
                unit: "minute",
                chrom_context: name.to_string(),
            }),
        },
        output,
    })
}

/// Flatten a provenance document into dotted `key -> value` pairs, dropping nulls.
///
/// Objects recurse; anything else is a leaf. Arrays stay JSON text: `["C[UNIMOD:2057]", ...]`
/// reads as what was passed on the command line, which is the point of recording it. A knob that
/// was not set says nothing a reader can use, and the sidecar keeps the explicit null for anyone
/// who wants to see that it was considered.
///
/// Keyed, and the key order is the order the mzSpecLib header writes its attributes in: a
/// depth-first walk of a [`serde_json::Value`] visits sorted siblings, and that is the same
/// sequence as sorting the dotted keys, because `.` sorts below every letter.
/// `sidecar_keys_are_stable` pins it.
pub(crate) fn flatten(config: &Value) -> BTreeMap<String, String> {
    fn walk(prefix: &str, value: &Value, out: &mut BTreeMap<String, String>) {
        match value {
            Value::Object(fields) => {
                for (key, value) in fields {
                    let key = if prefix.is_empty() {
                        key.clone()
                    } else {
                        format!("{prefix}.{key}")
                    };
                    walk(&key, value, out);
                }
            }
            Value::Null => {}
            Value::String(text) => {
                out.insert(prefix.to_string(), text.clone());
            }
            leaf => {
                out.insert(prefix.to_string(), leaf.to_string());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk("", config, &mut out);
    out
}

/// Where the sidecar for a library goes by default: `lib.tsv` -> `lib.tsv.config.json`.
///
/// Appended to the whole name rather than replacing the extension, which
/// `Path::with_extension` would do: `lib.mzspeclib.config.json` has lost which format the
/// sidecar describes. Built as an OS string, since a path need not be UTF-8.
///
/// Public because it is the convention that lets [`crate::check_library`] find the provenance of
/// a library whose format has no header to carry it.
pub fn sidecar_path(library: &Path) -> std::path::PathBuf {
    let mut name = library.to_path_buf().into_os_string();
    name.push(".config.json");
    std::path::PathBuf::from(name)
}

/// Write the provenance, plus the counts that came out, beside the library.
pub(crate) fn write_sidecar(
    path: &Path,
    provenance: &LibraryProvenance,
    stats: &LibraryStats,
) -> std::io::Result<()> {
    // The counts are only known once the last spectrum is written, so they are filled in here
    // rather than left as a second document a reader has to join against the first.
    let mut provenance = provenance.clone();
    if let Some(output) = provenance.output.as_mut() {
        output.counts = Some(stats.into());
        output.timing = Some(stats.into());
    }
    std::fs::write(path, format!("{:#}\n", provenance.to_json()))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn sample() -> LibraryProvenance {
        LibraryProvenance {
            generator: Generator {
                tool: "msspeculator-cli library",
                version: "0.1.0",
                commit: "abc123",
            },
            settings: Settings {
                inputs: Inputs {
                    model: "builtin:small-v0".into(),
                    model_blake2b_256: "0".repeat(64),
                    activation_override: None,
                    sequence: SequenceInput::Fasta {
                        path: "proteome.fasta".into(),
                        blake2b_256: "1".repeat(64),
                    },
                },
                digestion: Some(Digestion {
                    enzyme: "trypsin",
                    missed_cleavages: 2,
                    min_length: 7,
                    max_length: 30,
                    min_charge: 2,
                    max_charge: 4,
                    precursor_mz_range: Some(PrecursorMzRange::new(400.0, 1000.0).unwrap()),
                }),
                modifications: Some(Modifications {
                    fixed: vec!["C[UNIMOD:4]".into()],
                    variable: vec!["M[UNIMOD:35]".into()],
                    max_variable_mods: 1,
                }),
                context: Contexts {
                    ms: Some(MsContextProvenance::Factors {
                        instrument: "Lumos".into(),
                        detector: "FTMS".into(),
                        fragmentation: "HCD".into(),
                        energy: Some(27.0),
                    }),
                    chrom: Some("dsA".into()),
                },
                fragments: FragmentPolicy {
                    min_intensity: 0.01,
                    max_fragments: Some(15),
                },
                decoys: DecoyPolicy {
                    enabled: true,
                    method: "pseudo-reverse",
                    seed: None,
                    protein_prefix: "DECOY_",
                    collision_policy: "skip",
                },
            },
            retention: Retention {
                normalized: NormalizedRetention {
                    term: "MS:1000896|normalized retention time",
                    kind: "dimensionless index, minutes-like",
                    scale: "anchored",
                    anchor_check: AnchorCheck {
                        on_scale: true,
                        max_abs_error: 0.5,
                        anchors: vec![Anchor {
                            peptide: "TFAHTESHISK".into(),
                            expected: 0.0,
                            predicted: 0.1,
                        }],
                    },
                },
                raw: Some(RawRetention {
                    term: "MS:1000894|retention time",
                    unit: "minute",
                    chrom_context: "dsA".into(),
                }),
            },
            output: Some(Output {
                path: "library.tsv".into(),
                format: "diann-tsv",
                compressed: false,
                counts: None,
                timing: None,
            }),
        }
    }

    /// Every dotted key of a fully populated provenance, in the order it is published.
    fn keys(value: &serde_json::Value, prefix: &str, out: &mut Vec<String>) {
        match value {
            serde_json::Value::Object(fields) => {
                for (key, value) in fields {
                    let path = if prefix.is_empty() {
                        key.clone()
                    } else {
                        format!("{prefix}.{key}")
                    };
                    keys(value, &path, out);
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    keys(item, &format!("{prefix}[]"), out);
                }
            }
            _ => out.push(prefix.to_string()),
        }
    }

    /// These names are published: they land in every sidecar and in every mzSpecLib header, where
    /// a reader matches on them. Renaming a struct field silently rewrites them, so the list is
    /// written out once here rather than left implicit in thirteen struct definitions.
    ///
    /// Sorted, because `to_json` goes through a `serde_json::Value`, whose map is a `BTreeMap`.
    /// A change to declaration order must not move a key.
    #[test]
    fn sidecar_keys_are_stable() {
        let mut found = Vec::new();
        keys(&sample().to_json(), "", &mut found);
        assert_eq!(
            found,
            vec![
                "context.chrom",
                "context.ms.detector",
                "context.ms.energy",
                "context.ms.fragmentation",
                "context.ms.instrument",
                "decoys.collision_policy",
                "decoys.enabled",
                "decoys.method",
                "decoys.protein_prefix",
                "digestion.enzyme",
                "digestion.max_charge",
                "digestion.max_length",
                "digestion.min_charge",
                "digestion.min_length",
                "digestion.missed_cleavages",
                "digestion.precursor_mz_range.mz_max",
                "digestion.precursor_mz_range.mz_min",
                "fragments.max_fragments",
                "fragments.min_intensity",
                "generator.commit",
                "generator.tool",
                "generator.version",
                "inputs.activation_override",
                "inputs.model",
                "inputs.model_blake2b_256",
                "inputs.sequence.blake2b_256",
                "inputs.sequence.kind",
                "inputs.sequence.path",
                "modifications.fixed[]",
                "modifications.max_variable_mods",
                "modifications.variable[]",
                "output.compressed",
                "output.format",
                "output.path",
                "retention.normalized.anchor_check.anchors[].expected",
                "retention.normalized.anchor_check.anchors[].peptide",
                "retention.normalized.anchor_check.anchors[].predicted",
                "retention.normalized.anchor_check.max_abs_error",
                "retention.normalized.anchor_check.on_scale",
                "retention.normalized.kind",
                "retention.normalized.scale",
                "retention.normalized.term",
                "retention.raw.chrom_context",
                "retention.raw.term",
                "retention.raw.unit",
            ]
        );
    }

    /// `Settings` is flattened into the document, so which struct a field lives on is not
    /// published and moving one between here and [`LibraryProvenance`] renames nothing. What is
    /// published is the split itself: the settings own every key an option decided, and none of
    /// the keys only a build can fill.
    #[test]
    fn the_settings_are_the_options_half_of_the_document() {
        let provenance = sample();
        let published = flatten(&provenance.to_json());
        let settings = provenance.settings.attributes();
        for (key, value) in &settings {
            assert_eq!(published.get(key), Some(value), "{key}");
        }
        for key in ["inputs.sequence.blake2b_256", "digestion.missed_cleavages"] {
            assert!(settings.contains_key(key), "{key}");
        }
        for key in [
            "generator.version",
            "output.path",
            "retention.normalized.anchor_check.on_scale",
            "retention.raw.chrom_context",
        ] {
            assert!(published.contains_key(key), "{key} left the document");
            assert!(!settings.contains_key(key), "{key} is not an option");
        }
    }

    /// A knob nobody set is null; something not known yet is omitted. Both are absent to a reader
    /// scanning for a value, and they are not the same claim.
    #[test]
    fn unset_knobs_are_null_and_unknown_counts_are_omitted() {
        let mut bare = sample();
        bare.settings.context = Contexts {
            ms: None,
            chrom: None,
        };
        bare.retention.raw = None;
        bare.settings.fragments.max_fragments = None;
        bare.settings
            .digestion
            .as_mut()
            .expect("the sample digests")
            .precursor_mz_range = None;
        let json = bare.to_json();
        for key in ["/context/ms", "/context/chrom", "/retention/raw"] {
            assert_eq!(json.pointer(key), Some(&serde_json::Value::Null), "{key}");
        }
        assert_eq!(
            json.pointer("/fragments/max_fragments"),
            Some(&serde_json::Value::Null)
        );
        // The one omitted knob: libraries from before the range existed have no key for it, and an
        // unset range must read the same as they do.
        assert!(json.pointer("/digestion/precursor_mz_range").is_none());
        // Counts are absent entirely, not null: they are not a question anyone declined.
        assert!(json.pointer("/output/precursors").is_none());

        // And a caller-supplied sink has no output block at all.
        let mut streamed = sample();
        streamed.output = None;
        assert_eq!(
            streamed.to_json().pointer("/output"),
            Some(&serde_json::Value::Null)
        );
    }

    #[test]
    fn the_sidecar_reports_every_count_including_decoys() {
        let stats = LibraryStats {
            proteins: 1,
            peptides: 2,
            precursors: 3,
            fragments: 4,
            decoys: 5,
            ..LibraryStats::default()
        };
        let counts = Counts::from(&stats);
        let json = serde_json::to_value(&counts).unwrap();
        for (key, expected) in [
            ("proteins", 1),
            ("peptides", 2),
            ("precursors", 3),
            ("fragments", 4),
            ("decoys", 5),
        ] {
            assert_eq!(json[key], expected, "{key}");
        }
    }

    /// The durable half of what a progress bar showed: the bar is gone when the terminal
    /// scrolls, and "this build took 70 seconds, the last one took 700" gets asked weeks later.
    #[test]
    fn the_sidecar_records_each_phase_to_the_millisecond() {
        let stats = LibraryStats {
            digest: std::time::Duration::from_micros(1_500_400),
            load: std::time::Duration::from_micros(12_300_500),
            predict: std::time::Duration::from_micros(70_000_999),
            ..LibraryStats::default()
        };
        let json = serde_json::to_value(Timing::from(&stats)).unwrap();
        assert_eq!(json["seconds_digesting"], 1.5);
        // The phase that exists to explain a pause is the one whose duration answers "did the
        // rebuild get slower loading the model, or running it?".
        assert_eq!(json["seconds_loading"], 12.301);
        assert_eq!(json["seconds_predicting"], 70.001);
    }
}
