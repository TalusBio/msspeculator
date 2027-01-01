//! Load a msspeculator `.safetensors` artifact: f32 tensors by name + the JSON metadata blob.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use ndarray::{ArrayView1, ArrayView2};
use safetensors::{SafeTensorError, SafeTensors};
use serde::Deserialize;

use crate::chem::ION_TYPES;
use crate::composition::N_ELEMENTS;
use crate::peptide::Peptide;
use crate::tokenize::N_TOKENS;

/// Artifact schema this build reads.
///
/// v2 replaced the single scaled `mod_proj` scalar with the two-encoder (`comp_enc` /
/// `mass_enc`) modification representation and made the N/C-term tokens mandatory, so a v1
/// artifact's tensors mean something different.
///
/// v3 added the ChromRunbook's per-dataset RT output affine (`runbook.log_scale.weight`,
/// `runbook.shift.weight`). A v2 artifact simply lacks those tensors. Treating their absence
/// as identity would be a plausible guess, but it is still a guess about what a file means.
/// A v2 checkpoint cannot load into the current runbook anyway. Reject and re-export.
///
/// Named acquisition setups (`enc.setup_emb.weight` + `ms_context_index`) were added WITHOUT a
/// bump, and the difference from v3 is the whole rule: a missing affine left the reader
/// guessing what a dataset row meant, while a missing setup index says something exact. No
/// setup was ever named. Since the version check is strict equality, bumping would force every
/// published artifact to be re-exported to buy nothing.
pub const FORMAT_VERSION: u32 = 3;

/// Why some bytes are not an artifact this build reads.
#[derive(Debug, thiserror::Error)]
pub enum ArtifactFormatError {
    /// Its text has its own causes in it, so it is the end of the chain.
    #[error("reading the safetensors container: {0}")]
    Container(SafeTensorError),
    #[error("artifact has no __metadata__")]
    NoMetadata,
    #[error("__metadata__ missing 'msspeculator' key")]
    NoModelKey,
    #[error("reading msspeculator metadata")]
    Metadata(#[from] serde_json::Error),
    #[error(
        "artifact format_version {found} is not supported (this build reads {FORMAT_VERSION}); \
         v1 predates the composition mod encoding and v2 predates the per-dataset RT affine, so \
         their tensors do not mean what this build expects. Re-export from a retrained checkpoint"
    )]
    FormatVersion { found: u32 },
    #[error("only the transformer backbone is supported (got {found:?})")]
    Backbone { found: String },
    #[error("tensor {tensor} is not f32")]
    NotF32 { tensor: String },
    #[error("d_model {d_model} does not split into {n_heads} heads")]
    Heads { d_model: usize, n_heads: usize },
    #[error(transparent)]
    Activation(#[from] UnsupportedActivation),
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

/// An activation function the model code does not have.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("unsupported activation {name:?}; expected gelu, gelu_tanh, relu, or leaky_relu")]
pub struct UnsupportedActivation {
    pub name: String,
}

/// Whether the model code has the activation function `name`.
pub fn check_activation(name: &str) -> Result<(), UnsupportedActivation> {
    match name {
        "gelu" | "gelu_tanh" | "relu" | "leaky_relu" => Ok(()),
        other => Err(UnsupportedActivation {
            name: other.to_string(),
        }),
    }
}

/// Why an artifact file cannot be loaded.
#[derive(Debug, thiserror::Error)]
pub enum ArtifactError {
    #[error("reading {}", path.display())]
    Read {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("loading {}", path.display())]
    Format {
        path: PathBuf,
        source: ArtifactFormatError,
    },
}

/// The text of `error` has its own causes in it, so it is the end of the chain.
#[derive(Debug, thiserror::Error)]
#[error("writing {}: {error}", path.display())]
pub struct ArtifactWriteError {
    pub path: PathBuf,
    pub error: SafeTensorError,
}

/// A tensor is not there, or is not what the model's metadata says.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum TensorError {
    #[error("missing tensor {tensor}")]
    Missing { tensor: String },
    #[error("tensor {tensor} is {shape:?}, expected {expected}-D")]
    Rank {
        tensor: String,
        shape: Vec<usize>,
        expected: usize,
    },
    #[error("tensor {tensor} is {shape:?}, expected {expected:?}")]
    Shape {
        tensor: String,
        shape: Vec<usize>,
        expected: Vec<usize>,
    },
    #[error("{name:?} names row {row} of tensor {tensor}, which has {rows}; row 0 is unnamed")]
    NoRow {
        tensor: String,
        name: String,
        row: i64,
        rows: usize,
    },
    #[error("the acquisition context has {width} values, and this model takes {expected}")]
    ContextWidth { width: usize, expected: usize },
    #[error("tensor {tensor} is {shape:?}, which is too large to address")]
    TooLarge {
        tensor: String,
        shape: Vec<usize>,
        source: ndarray::ShapeError,
    },
}

/// A length or charge outside what the model takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LimitError {
    #[error("peptide length {residues} is out of range; this model takes 2..={max}")]
    Length { residues: usize, max: usize },
    #[error("charge {charge} is out of range; this model takes 1..={max}")]
    Charge { charge: i64, max: usize },
}

/// A precursor outside what the model takes.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("cannot predict {peptide}/{charge}")]
pub struct UnsupportedPrecursor {
    pub peptide: String,
    pub charge: i64,
    pub source: LimitError,
}

#[derive(Debug, Deserialize)]
pub struct Config {
    pub backbone: String,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ff_mult: usize,
    pub activation: String,
    pub max_len: usize,
    pub max_charge: usize,
    pub n_ion: usize,
    pub context_dim: usize,
}

impl Config {
    /// Whether the model takes this precursor. Reached as `artifact.meta.config`, so a caller can
    /// ask before it commits to a prediction.
    ///
    /// # Errors
    ///
    /// Naming the peptide and the limit it breaks.
    pub fn check_precursor(
        &self,
        peptide: &Peptide,
        charge: i64,
    ) -> Result<(), UnsupportedPrecursor> {
        self.check_length(peptide.length())
            .and_then(|()| self.check_charge(charge))
            .map_err(|source| UnsupportedPrecursor {
                peptide: peptide.modified_sequence(),
                charge,
                source,
            })
    }

    /// A fragment needs two residues; the terminal tokens take two of the `max_len` positions.
    pub fn check_length(&self, residues: usize) -> Result<(), LimitError> {
        let max = self.max_len.saturating_sub(2);
        if !(2..=max).contains(&residues) {
            return Err(LimitError::Length { residues, max });
        }
        Ok(())
    }

    pub fn check_charge(&self, charge: i64) -> Result<(), LimitError> {
        let max = self.max_charge;
        if charge < 1 || charge as usize > max {
            return Err(LimitError::Charge { charge, max });
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
pub struct Norm {
    pub rt_mean: f32,
    pub rt_std: f32,
    pub ccs_mean: f32,
    pub ccs_std: f32,
}

#[derive(Debug, Deserialize)]
pub struct Vocab {
    pub instruments: Vec<String>,
    pub detectors: Vec<String>,
    pub fragmentations: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct Meta {
    pub format_version: u32,
    pub config: Config,
    pub norm: Norm,
    #[serde(default)]
    pub has_encoder: bool,
    #[serde(default)]
    pub has_runbook: bool,
    #[serde(default)]
    pub vocab: Option<Vocab>,
    #[serde(default)]
    pub dataset_index: Option<HashMap<String, i64>>,
    /// Setup name -> `enc.setup_emb.weight` row, for a context fitted against a source that
    /// records no acquisition factors. Absent means none was ever named.
    #[serde(default)]
    pub ms_context_index: Option<HashMap<String, i64>>,
}

/// A loaded artifact: raw f32 tensors keyed by name + parsed metadata.
pub struct Artifact {
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
    /// The metadata blob exactly as the file carried it. Kept beside the parsed `meta` so that
    /// writing an artifact back preserves keys this build does not model, instead of dropping
    /// them through a round trip of the structs above.
    raw_meta: serde_json::Value,
    pub meta: Meta,
}

/// One f32 tensor, borrowed, for the safetensors writer.
struct F32View<'a> {
    shape: &'a [usize],
    data: &'a [f32],
}

impl safetensors::View for F32View<'_> {
    fn dtype(&self) -> safetensors::Dtype {
        safetensors::Dtype::F32
    }

    fn shape(&self) -> &[usize] {
        self.shape
    }

    fn data(&self) -> std::borrow::Cow<'_, [u8]> {
        let mut bytes = Vec::with_capacity(self.data.len() * 4);
        for value in self.data {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::borrow::Cow::Owned(bytes)
    }

    fn data_len(&self) -> usize {
        self.data.len() * 4
    }
}

/// The values of an f32 tensor, whose size safetensors has checked against its shape.
fn le_f32(bytes: &[u8]) -> Vec<f32> {
    let (words, remainder) = bytes.as_chunks::<4>();
    assert!(remainder.is_empty(), "{} bytes of f32", bytes.len());
    words.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

impl Artifact {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ArtifactError> {
        let path = path.as_ref();
        let buf = std::fs::read(path).map_err(|source| ArtifactError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&buf).map_err(|source| ArtifactError::Format {
            path: path.to_path_buf(),
            source,
        })
    }

    /// Read an artifact already in memory, which is how a bundled one arrives: `include_bytes!`
    /// hands over a `&'static [u8]` that was never a file on the machine doing the reading.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, ArtifactFormatError> {
        let (_, header) =
            SafeTensors::read_metadata(buf).map_err(ArtifactFormatError::Container)?;
        let map = header
            .metadata()
            .as_ref()
            .ok_or(ArtifactFormatError::NoMetadata)?;
        let blob = map
            .get("msspeculator")
            .or_else(|| map.get("pepdistill"))
            .ok_or(ArtifactFormatError::NoModelKey)?;
        let raw_meta: serde_json::Value = serde_json::from_str(blob)?;
        let meta: Meta = serde_json::from_value(raw_meta.clone())?;
        if meta.format_version != FORMAT_VERSION {
            return Err(ArtifactFormatError::FormatVersion {
                found: meta.format_version,
            });
        }
        if meta.config.backbone != "transformer" {
            return Err(ArtifactFormatError::Backbone {
                found: meta.config.backbone,
            });
        }

        let st = SafeTensors::deserialize(buf).map_err(ArtifactFormatError::Container)?;
        let mut tensors = HashMap::new();
        for name in st.names() {
            let view = st.tensor(name).expect("the container lists this name");
            if view.dtype() != safetensors::Dtype::F32 {
                return Err(ArtifactFormatError::NotF32 {
                    tensor: name.to_string(),
                });
            }
            let data = le_f32(view.data());
            tensors.insert(name.to_string(), (view.shape().to_vec(), data));
        }
        let artifact = Self {
            tensors,
            raw_meta,
            meta,
        };
        artifact.check()?;
        Ok(artifact)
    }

    /// Check the activation, and every tensor against the metadata, so that prediction can rely on
    /// both.
    fn check(&self) -> Result<(), ArtifactFormatError> {
        let Meta { config, vocab, .. } = &self.meta;
        let (d, heads, context) = (config.d_model, config.n_heads, config.context_dim);
        if d == 0 || d.checked_rem(heads) != Some(0) {
            return Err(ArtifactFormatError::Heads {
                d_model: d,
                n_heads: heads,
            });
        }
        check_activation(&config.activation)?;
        self.check_shape("model.token_emb.weight", &[N_TOKENS as usize, d])?;
        self.check_shape("model.pos_emb.weight", &[config.max_len, d])?;
        let charges = config.max_charge.saturating_add(1);
        self.check_shape("model.charge_emb.weight", &[charges, d])?;
        self.check_linear("model.comp_enc", d, N_ELEMENTS)?;
        let frequencies = self.get1("model.mass_enc.0.freq")?.len();
        self.check_linear("model.mass_enc.1", d, 2 * frequencies)?;
        self.check_linear("model.mass_enc.3", d, d)?;
        for layer in 0..config.n_layers {
            let layer = format!("model.backbone.net.layers.{layer}");
            let qkv = d.saturating_mul(3);
            self.check_shape(&format!("{layer}.self_attn.in_proj_weight"), &[qkv, d])?;
            self.check_shape(&format!("{layer}.self_attn.in_proj_bias"), &[qkv])?;
            self.check_linear(&format!("{layer}.self_attn.out_proj"), d, d)?;
            let hidden = d.saturating_mul(config.ff_mult);
            self.check_linear(&format!("{layer}.linear1"), hidden, d)?;
            self.check_linear(&format!("{layer}.linear2"), d, hidden)?;
            for norm in ["norm1", "norm2"] {
                self.check_shape(&format!("{layer}.{norm}.weight"), &[d])?;
                self.check_shape(&format!("{layer}.{norm}.bias"), &[d])?;
            }
        }
        for (head, inputs, outputs) in [
            ("model.ms2_head", d, config.n_ion),
            ("model.ms2_head", d, ION_TYPES.len()),
            ("model.rt_head", d, 1),
            ("model.ccs_head", d.saturating_mul(2), 1),
        ] {
            self.check_linear(&format!("{head}.0"), d, inputs)?;
            self.check_linear(&format!("{head}.2"), outputs, d)?;
        }
        for projection in ["model.ms_to_frag", "model.chrom_to_rt"] {
            if context != 0 || self.has(&format!("{projection}.weight")) {
                self.check_linear(projection, d, context)?;
            }
        }
        if let Some(vocab) = vocab {
            for (table, names) in [
                ("enc.inst_emb.weight", &vocab.instruments),
                ("enc.det_emb.weight", &vocab.detectors),
                ("enc.frag_emb.weight", &vocab.fragmentations),
            ] {
                self.check_shape(table, &[names.len(), context])?;
            }
            self.check_linear("enc.energy_mlp.0", context, 1)?;
            self.check_linear("enc.energy_mlp.2", context, context)?;
        }
        if self.has(SETUP_TABLE) || self.meta.ms_context_index.is_some() {
            self.check_table(SETUP_TABLE, context, self.meta.ms_context_index.as_ref())?;
        }
        let runbook = [
            ("runbook.emb.weight", context),
            ("runbook.log_scale.weight", 1),
            ("runbook.shift.weight", 1),
        ];
        if self.meta.has_runbook || runbook.iter().any(|(table, _)| self.has(table)) {
            for (table, width) in runbook {
                self.check_table(table, width, self.meta.dataset_index.as_ref())?;
            }
        }
        Ok(())
    }

    fn check_shape(&self, name: &str, expected: &[usize]) -> Result<(), TensorError> {
        let (shape, _) = self.raw(name)?;
        if shape != expected {
            return Err(TensorError::Shape {
                tensor: name.to_string(),
                shape: shape.clone(),
                expected: expected.to_vec(),
            });
        }
        Ok(())
    }

    fn check_linear(&self, name: &str, outputs: usize, inputs: usize) -> Result<(), TensorError> {
        self.check_shape(&format!("{name}.weight"), &[outputs, inputs])?;
        self.check_shape(&format!("{name}.bias"), &[outputs])
    }

    /// A table of any number of rows after the unnamed row 0, and the names of its rows.
    fn check_table(
        &self,
        name: &str,
        width: usize,
        index: Option<&HashMap<String, i64>>,
    ) -> Result<(), TensorError> {
        let (shape, _) = self.raw(name)?;
        let rows = shape.first().map_or(1, |rows| (*rows).max(1));
        self.check_shape(name, &[rows, width])?;
        for (row_name, &row) in index.into_iter().flatten() {
            if row < 1 || row as usize >= rows {
                return Err(TensorError::NoRow {
                    tensor: name.to_string(),
                    name: row_name.clone(),
                    row,
                    rows,
                });
            }
        }
        Ok(())
    }

    /// Write this artifact, tensors and metadata, to `path`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), ArtifactWriteError> {
        let views: Vec<(&String, F32View<'_>)> = self
            .tensors
            .iter()
            .map(|(name, (shape, data))| (name, F32View { shape, data }))
            .collect();
        let info = HashMap::from([("msspeculator".to_string(), self.raw_meta.to_string())]);
        let path = path.as_ref();
        safetensors::serialize_to_file(views, Some(info), path).map_err(|error| {
            ArtifactWriteError {
                path: path.to_path_buf(),
                error,
            }
        })
    }

    /// Store `context` as the named acquisition setup `name` and return the row it occupies.
    ///
    /// A name already present is overwritten in place, so re-fitting a setup cannot leave the
    /// artifact holding two rows under one name. A new name appends, so a row already fitted
    /// keeps both its index and its weights.
    pub fn set_ms_context(&mut self, name: &str, context: &[f32]) -> Result<i64, TensorError> {
        let width = match self.tensors.get(SETUP_TABLE) {
            Some((shape, _)) => shape[1],
            None => self.meta.config.context_dim,
        };
        check_context(context.len(), width)?;
        let mut index = self.meta.ms_context_index.clone().unwrap_or_default();
        // Row 0 is the unnamed setup and must stay zero: it is what an unnamed source gets, and
        // the Python encoder pins it with `padding_idx=0`.
        let (shape, data) = self
            .tensors
            .entry(SETUP_TABLE.to_string())
            .or_insert_with(|| (vec![1, context.len()], vec![0.0; context.len()]));
        let row = match index.get(name) {
            Some(row) => *row as usize,
            None => shape[0],
        };
        if row >= shape[0] {
            data.resize((row + 1) * context.len(), 0.0);
            shape[0] = row + 1;
        }
        data[row * context.len()..(row + 1) * context.len()].copy_from_slice(context);
        index.insert(name.to_string(), row as i64);
        self.raw_meta["ms_context_index"] =
            serde_json::to_value(&index).expect("a map of names to integers is JSON");
        self.meta.ms_context_index = Some(index);
        Ok(row as i64)
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn raw(&self, name: &str) -> Result<&(Vec<usize>, Vec<f32>), TensorError> {
        self.tensors.get(name).ok_or_else(|| TensorError::Missing {
            tensor: name.to_string(),
        })
    }

    pub fn get1(&self, name: &str) -> Result<ArrayView1<'_, f32>, TensorError> {
        let (shape, data) = self.raw(name)?;
        if shape.len() != 1 {
            return Err(rank_error(name, shape, 1));
        }
        Ok(ArrayView1::from(data.as_slice()))
    }

    pub fn get2(&self, name: &str) -> Result<ArrayView2<'_, f32>, TensorError> {
        let (shape, data) = self.raw(name)?;
        if shape.len() != 2 {
            return Err(rank_error(name, shape, 2));
        }
        let view = ArrayView2::from_shape((shape[0], shape[1]), data.as_slice());
        // An empty tensor can name a side of any length.
        view.map_err(|source| TensorError::TooLarge {
            tensor: name.to_string(),
            shape: shape.clone(),
            source,
        })
    }
}

/// The values of an acquisition context come from a caller.
pub(crate) fn check_context(width: usize, expected: usize) -> Result<(), TensorError> {
    if width != expected {
        return Err(TensorError::ContextWidth { width, expected });
    }
    Ok(())
}

/// One row per named acquisition setup.
const SETUP_TABLE: &str = "enc.setup_emb.weight";

fn rank_error(name: &str, shape: &[usize], expected: usize) -> TensorError {
    TensorError::Rank {
        tensor: name.to_string(),
        shape: shape.to_vec(),
        expected,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtin::{load_builtin, BuiltinModel};
    use crate::Predictor;

    fn bundled() -> Artifact {
        load_builtin(BuiltinModel::SmallV0).artifact
    }

    #[test]
    fn a_named_setup_survives_a_write_and_read() {
        let mut art = bundled();
        let context: Vec<f32> = (0..16u8).map(f32::from).collect();
        assert_eq!(
            art.set_ms_context("Evosep60SPD_heron", &context).unwrap(),
            1
        );

        let out = std::env::temp_dir().join("msspeculator-named-setup-out.safetensors");
        art.save(&out).expect("writing");
        let reloaded = Artifact::load(&out).expect("reloading");

        let index = reloaded.meta.ms_context_index.as_ref().expect("index");
        assert_eq!(index["Evosep60SPD_heron"], 1);
        let table = reloaded.get2("enc.setup_emb.weight").unwrap();
        assert_eq!(table.shape(), [2, 16]);
        // Row 0 stays the unnamed setup, and a metadata key this build ignores stays put.
        assert_eq!(table.row(0).to_vec(), vec![0.0; 16]);
        assert_eq!(table.row(1).to_vec(), context);
        assert!(reloaded.raw_meta["provenance"].is_object());
    }

    #[test]
    fn refitting_a_setup_replaces_its_row_rather_than_adding_one() {
        let mut art = bundled();
        art.set_ms_context("heron", &[1.0; 16]).unwrap();
        art.set_ms_context("cyspat", &[2.0; 16]).unwrap();

        assert_eq!(art.set_ms_context("heron", &[9.0; 16]).unwrap(), 1);
        let table = art.get2("enc.setup_emb.weight").unwrap();
        assert_eq!(table.shape(), [3, 16]);
        assert_eq!(table.row(1).to_vec(), vec![9.0; 16]);
        assert_eq!(table.row(2).to_vec(), vec![2.0; 16]); // untouched by the refit
    }

    #[test]
    fn a_context_of_the_wrong_width_is_refused() {
        let mut art = bundled();
        let refused = TensorError::ContextWidth {
            width: 2,
            expected: 16,
        };
        assert_eq!(
            art.set_ms_context("cyspat", &[1.0, 1.0]),
            Err(refused.clone())
        );
        let context = ndarray::Array1::zeros(2);
        let shift = Predictor::new(&art).context_shift(context.view());
        assert_eq!(shift, Err(refused));
    }

    /// The container format accepts it, since it holds no bytes.
    #[test]
    fn an_empty_tensor_too_large_to_address_is_refused() {
        let mut art = bundled();
        let empty = (vec![0, usize::MAX], Vec::new());
        art.tensors.insert("w".to_string(), empty);
        assert!(matches!(art.get2("w"), Err(TensorError::TooLarge { .. })));
    }

    /// Predictions and fits use these without a check of their own.
    #[test]
    fn a_model_that_cannot_run_as_its_metadata_says_is_refused() {
        let reload = |name: &str, art: Artifact| {
            let path = std::env::temp_dir().join(format!("msspeculator-{name}.safetensors"));
            art.save(&path).expect("writing the fixture");
            match Artifact::load(&path) {
                Ok(_) => panic!("{name} loads"),
                Err(ArtifactError::Format { source, .. }) => source,
                Err(error) => panic!("{name}: {error}"),
            }
        };

        for (name, tensor, shape) in [
            ("charges", "model.charge_emb.weight", vec![2, 64]),
            ("affine", "runbook.log_scale.weight", vec![42, 0]),
            ("rt-head", "model.rt_head.2.weight", vec![0, 64]),
        ] {
            let mut art = bundled();
            let values = vec![0.0; shape.iter().product()];
            art.tensors.insert(tensor.to_string(), (shape, values));
            let ArtifactFormatError::Tensor(error) = reload(name, art) else {
                panic!("{name}");
            };
            assert!(
                matches!(&error, TensorError::Shape { tensor: t, .. } if t == tensor),
                "{error}"
            );
        }

        for (name, index) in [("ms_context_index", -1), ("dataset_index", 42)] {
            let mut art = bundled();
            art.raw_meta[name] = serde_json::json!({ "heron": index });
            let ArtifactFormatError::Tensor(error) = reload(name, art) else {
                panic!("{name}");
            };
            assert!(
                matches!(error, TensorError::NoRow { row, .. } if row == index),
                "{error}"
            );
        }

        let mut art = bundled();
        art.raw_meta["config"]["n_heads"] = 0.into();
        let error = reload("heads", art);
        assert!(matches!(
            error,
            ArtifactFormatError::Heads { n_heads: 0, .. }
        ));

        let mut art = bundled();
        art.raw_meta["config"]["activation"] = "swish".into();
        let error = reload("activation", art);
        assert!(
            matches!(error, ArtifactFormatError::Activation(refused) if refused.name == "swish")
        );
    }

    /// What a layer one unit wide projects comes out in column order.
    #[test]
    fn a_layer_one_unit_wide_batches_like_single_peptides() {
        let mut art = bundled();
        let d = art.meta.config.d_model;
        let layer = "model.backbone.net.layers.0";
        for (name, shape) in [
            ("linear1.weight", vec![1, d]),
            ("linear1.bias", vec![1]),
            ("linear2.weight", vec![d, 1]),
        ] {
            let values = vec![0.1; shape.iter().product()];
            art.tensors
                .insert(format!("{layer}.{name}"), (shape, values));
        }
        let peptide = Peptide::new("PEPTIDEK".to_string(), Vec::new());
        let predictor = Predictor::new(&art);
        let batch = predictor.encode_batch(&[&peptide, &peptide]).unwrap();
        let batched = predictor.predict_rt_batch(&batch, None, None).unwrap()[1];
        let encoded = predictor.encode(&peptide).unwrap();
        let single = predictor.predict_rt(&encoded, None, None).unwrap();
        assert!((batched - single).abs() < 1e-4, "{batched} {single}");
    }
}
