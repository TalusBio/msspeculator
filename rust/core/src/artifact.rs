//! Load a msspeculator `.safetensors` artifact: f32 tensors by name + the JSON metadata blob.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use ndarray::{ArrayView1, ArrayView2, Axis};
use safetensors::{SafeTensorError, SafeTensors};
use serde::Deserialize;

use crate::peptide::Peptide;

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

/// A tensor the model needs is not there, or not of the shape it is used with.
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
    #[error("tensor {tensor} is {width} wide, expected {expected}")]
    Width {
        tensor: String,
        width: usize,
        expected: usize,
    },
    /// The metadata names, or its limits allow, a row the table does not have.
    #[error("tensor {tensor} has {rows} rows, and none for index {row}")]
    NoRow {
        tensor: String,
        row: i64,
        rows: usize,
    },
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
        Ok(Self {
            tensors,
            raw_meta,
            meta,
        })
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
        let mut index = self.meta.ms_context_index.clone().unwrap_or_default();
        // Row 0 is the unnamed setup and must stay zero: it is what an unnamed source gets, and
        // the Python encoder pins it with `padding_idx=0`.
        let rows = match self.tensors.get(SETUP_TABLE) {
            Some((shape, _)) if shape.len() != 2 => return Err(rank_error(SETUP_TABLE, shape, 2)),
            Some((shape, _)) if shape[1] != context.len() => {
                return Err(TensorError::Width {
                    tensor: SETUP_TABLE.to_string(),
                    width: shape[1],
                    expected: context.len(),
                })
            }
            Some((shape, _)) => shape[0],
            None => 1,
        };
        let row = match index.get(name) {
            Some(row) => *row as usize,
            None => rows,
        };
        let (shape, data) = self
            .tensors
            .entry(SETUP_TABLE.to_string())
            .or_insert_with(|| (vec![1, context.len()], vec![0.0; context.len()]));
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

    /// One row of a table, by an index that comes from the metadata.
    pub(crate) fn row(&self, name: &str, row: i64) -> Result<ArrayView1<'_, f32>, TensorError> {
        table_row(self.get2(name)?, name, row)
    }
}

/// [`Artifact::row`] of a table already at hand.
pub(crate) fn table_row<'t>(
    table: ArrayView2<'t, f32>,
    name: &str,
    row: i64,
) -> Result<ArrayView1<'t, f32>, TensorError> {
    let rows = table.nrows();
    match usize::try_from(row) {
        Ok(index) if index < rows => Ok(table.index_axis_move(Axis(0), index)),
        _ => Err(TensorError::NoRow {
            tensor: name.to_string(),
            row,
            rows,
        }),
    }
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
    use crate::{predict, predict_precursors, Precursor, Predictor, PreparedContext};

    /// The smallest file `load` accepts: the version and backbone gates, and one tensor so the
    /// file is not empty. Named-setup behaviour is about the metadata and one table, so the rest
    /// of a real artifact would only be noise here.
    fn minimal(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("msspeculator-{name}.safetensors"));
        let meta = serde_json::json!({
            "format_version": FORMAT_VERSION,
            "config": {"backbone": "transformer", "d_model": 4, "n_layers": 1, "n_heads": 1,
                       "ff_mult": 2, "activation": "gelu", "max_len": 8, "max_charge": 4,
                       "n_ion": 4, "context_dim": 3},
            "norm": {"rt_mean": 0.0, "rt_std": 1.0, "ccs_mean": 0.0, "ccs_std": 1.0},
            // A key this build does not model, to prove a write does not drop it.
            "provenance": "test",
        });
        let info = HashMap::from([("msspeculator".to_string(), meta.to_string())]);
        let data = vec![0.0f32; 4];
        let view = F32View {
            shape: &[4],
            data: &data,
        };
        safetensors::serialize_to_file([("model.rt_head.0.bias", view)], Some(info), &path)
            .expect("writing the fixture");
        path
    }

    #[test]
    fn a_named_setup_survives_a_write_and_read() {
        let path = minimal("named-setup");
        let mut art = Artifact::load(&path).expect("loading the fixture");
        assert_eq!(
            art.set_ms_context("Evosep60SPD_heron", &[1.0, 2.0, 3.0])
                .unwrap(),
            1
        );

        let out = std::env::temp_dir().join("msspeculator-named-setup-out.safetensors");
        art.save(&out).expect("writing");
        let reloaded = Artifact::load(&out).expect("reloading");

        let index = reloaded.meta.ms_context_index.as_ref().expect("index");
        assert_eq!(index["Evosep60SPD_heron"], 1);
        let table = reloaded.get2("enc.setup_emb.weight").unwrap();
        assert_eq!(table.shape(), [2, 3]);
        // Row 0 stays the unnamed setup, and a metadata key this build ignores stays put.
        assert_eq!(table.row(0).to_vec(), vec![0.0, 0.0, 0.0]);
        assert_eq!(table.row(1).to_vec(), vec![1.0, 2.0, 3.0]);
        assert_eq!(reloaded.raw_meta["provenance"], "test");
    }

    #[test]
    fn refitting_a_setup_replaces_its_row_rather_than_adding_one() {
        let path = minimal("refit-setup");
        let mut art = Artifact::load(&path).unwrap();
        art.set_ms_context("heron", &[1.0, 1.0, 1.0]).unwrap();
        art.set_ms_context("cyspat", &[2.0, 2.0, 2.0]).unwrap();

        assert_eq!(art.set_ms_context("heron", &[9.0, 9.0, 9.0]).unwrap(), 1);
        let table = art.get2("enc.setup_emb.weight").unwrap();
        assert_eq!(table.shape(), [3, 3]);
        assert_eq!(table.row(1).to_vec(), vec![9.0, 9.0, 9.0]);
        assert_eq!(table.row(2).to_vec(), vec![2.0, 2.0, 2.0]); // untouched by the refit
    }

    #[test]
    fn a_context_of_the_wrong_width_is_refused() {
        let path = minimal("wrong-width");
        let mut art = Artifact::load(&path).unwrap();
        art.set_ms_context("heron", &[1.0, 1.0, 1.0]).unwrap();
        let refused = TensorError::Width {
            tensor: SETUP_TABLE.to_string(),
            width: 3,
            expected: 2,
        };
        assert_eq!(art.set_ms_context("cyspat", &[1.0, 1.0]), Err(refused));
    }

    /// The container format accepts it, since it holds no bytes.
    #[test]
    fn an_empty_tensor_too_large_to_address_is_refused() {
        let mut art = Artifact::load(minimal("too-large")).unwrap();
        let empty = (vec![0, usize::MAX], Vec::new());
        art.tensors.insert("w".to_string(), empty);
        assert!(matches!(art.get2("w"), Err(TensorError::TooLarge { .. })));
    }

    #[test]
    fn a_row_the_table_does_not_have_is_an_error() {
        let mut art = load_builtin(BuiltinModel::SmallV0).artifact;
        let (shape, data) = art.tensors.get_mut("model.charge_emb.weight").unwrap();
        shape[0] = 2;
        data.truncate(2 * shape[1]);
        let refused = |row| TensorError::NoRow {
            tensor: "model.charge_emb.weight".to_string(),
            row,
            rows: 2,
        };
        // A library build goes through the batched path, one prediction through the other.
        let peptide = Peptide::new("PEPTIDEK".to_string(), Vec::new());
        let context = PreparedContext::new(&art, None, None).unwrap();
        let precursors = [Precursor {
            peptide: &peptide,
            charge: 3,
        }];
        let batched = predict_precursors(&art, &precursors, &context, 0.0).err();
        assert_eq!(batched, Some(refused(3).into()));
        let single = predict(&art, "PEPTIDEK", 3, None, None, 0.0).err();
        assert_eq!(single, Some(refused(3).into()));
        assert_eq!(art.row("model.charge_emb.weight", -1), Err(refused(-1)));
    }

    /// What a layer one unit wide projects comes out in column order.
    #[test]
    fn a_layer_one_unit_wide_batches_like_single_peptides() {
        let mut art = load_builtin(BuiltinModel::SmallV0).artifact;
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
