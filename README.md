# msspeculator

[![CI](https://github.com/TalusBio/msspeculator/actions/workflows/ci.yml/badge.svg)](https://github.com/TalusBio/msspeculator/actions/workflows/ci.yml)

`msspeculator` predicts peptide retention time, ion mobility, and MS2 spectra, then writes
spectral libraries for search. Use the Python commands for quick inference or the Rust path for
high-throughput library generation.

## Install

From a checkout:

```bash
uv sync --locked --no-dev
```

This installs the Python package and its Rust extension. A Rust toolchain with `cargo` must be on
`PATH` for the first sync.

## Generate a library

The Rust CLI includes a small built-in model, so no checkpoint is needed for a first run:

```bash
cargo run --manifest-path rust/Cargo.toml --release -p msspeculator-cli -- \
  library --model builtin:small-v0 \
  --fasta proteome.fasta --out library.tsv
```

Add `--decoys` for pseudo-reversed target-decoy entries. The CLI skips a decoy when its stripped
sequence collides with a target sequence. `--decoy-method shuffle --decoy-seed 42` shuffles instead,
and retries when a decoy equals a target or another decoy.

For an isotope-labelled proteome, pass a global label as a modification rule. `--fixed-mod '<15N>'`
labels every peptide; `--variable-mod '<15N>'` emits each peptide both unlabelled and labelled,
without counting toward `--max-variable-mods`. Supported labels are `<13C>`, `<15N>`, `<18O>` and
`<D>`, and one rule may apply several together (`<13C><15N>`). Any `--fixed-mod` or `--variable-mod`
replaces that option's default, so restate the default to keep it. Labelled libraries need mzSpecLib
output; DIA-NN TSV has no spelling for a global label:

```bash
cargo run --manifest-path rust/Cargo.toml --release -p msspeculator-cli -- \
  library --fasta yeast.fasta --out yeast-15n.mzspeclib.txt \
  --fixed-mod 'C[UNIMOD:4]' --fixed-mod '<15N>'
```

To predict an explicit list, pass a tab-separated file with `proforma` and `protein_ids` columns:

```tsv
proforma	protein_ids
PEC[UNIMOD:4]TIDEK/2	P1;P2
PECTIDEK/2	P1
PEK[UNIMOD:259]TIDEK/3	PRTC
<15N>PEPTIDEK/2	P3
```

Each `proforma` value includes the modification and charge to predict. The builder preserves both
in the library, so modified, unmodified, and heavy peptides can coexist. Protein IDs are separated
by semicolons. To supply a decoy, add `decoy` and `decoy_group` columns; mark the decoy `true` and
give it the same integer group ID and charge as its target. A group contains one target and at most
one decoy, so targets may be unpaired. Targets without a group ID get unique numeric IDs.

A peptide may open with ProForma 2 global isotope labels: `<13C>`, `<15N>`, `<18O>` and `<D>`, alone
or together (`<13C><15N>PEPTIDEK`). A label makes every atom of its element heavy, modification atoms
of unspecified isotope included, and shifts the precursor and fragment m/z; the model predicts the
unlabelled peptide. `<D>` labels every hydrogen, exchangeable ones too, although those back-exchange
with the solvent in practice.

```bash
cargo run --manifest-path rust/Cargo.toml --release -p msspeculator-cli -- \
  library --model builtin:small-v0 \
  --peptides peptides.tsv --out library.mzspeclib.txt \
  --decoys --decoy-method pseudo-reverse
```

Peptide TSV output must be mzSpecLib so decoy groups survive. `--decoys` generates decoys for
targets without supplied decoys; omit it to keep only the supplied rows. Use
`--decoy-method shuffle` for seeded shuffling. The decoys are those of a FASTA build with the same
targets: one residue order per sequence, for all its modified forms and charges, and none that is the
sequence of a target or of another target's decoy. A reversal that is not free leaves the target
without a decoy; a shuffle is tried again. The builder prints how many targets got none.

Add `--ms-context INSTRUMENT::DETECTOR::FRAGMENTATION::ENERGY`, or `--nce` for the energy alone, to
predict fragments for an acquisition setting, as in a FASTA build. Without either, the setting counts
as unknown.

Use an exported checkpoint instead:

```bash
uv run msspeculator export-rust --model model.ckpt -o model.safetensors
cargo run --manifest-path rust/Cargo.toml --release -p msspeculator-cli -- \
  library --model model.safetensors \
  --fasta proteome.fasta --out library.tsv
```

FASTA builds write DIA-NN TSV by default. Use a `.mzspeclib.txt` suffix for mzSpecLib text and add
`.gz` to compress either format. The CLI also supports single-peptide JSON prediction. Run
`cargo run --manifest-path rust/Cargo.toml -p msspeculator-cli -- --help` for all options.

## Checking a model

`run-doctor` asks two questions of a set of weights and needs no corpus, no network, and no
Python:

```bash
cargo run --manifest-path rust/Cargo.toml --release -p msspeculator-cli -- run-doctor --model model.safetensors --out doctor
```

Retention is scored against the Biognosys iRT standards (slope, intercept, R², MAE). Fragmentation
is scored against three vendored experimental spectra, reported as a spectral angle per spectrum;
see [the panel's provenance](data/reference_peptides/README.md). A model that is not trained shows
a flat retention slope and a low spectral angle, so the report distinguishes "wrong scale" from
"wrong spectrum".

Rust applications can call the same length-batched, queued inference path without spawning a
process. See the [Rust API guide](docs/rust-api.md).

## From a training checkpoint

Training writes a `.ckpt`, which the Rust CLI cannot read. Export it to portable weights first:

```bash
uv sync --locked --no-dev --extra torch-cpu
uv run msspeculator export-rust --model model.ckpt -o model.safetensors
cargo run --manifest-path rust/Cargo.toml --release -p msspeculator-cli -- \
  library --model model.safetensors --fasta proteome.fasta --out library.tsv
```

There is no Python prediction command. Inference is Rust so it can run where a Python runtime
cannot; see [ADR 0001](docs/adr/0001-inference-targets-portable-rust.md).

## More

- [Training guide](docs/training.md): teacher distillation, prepared experimental data, and
  context-aware fine-tuning.
- [Development guide](docs/development.md): contributor setup, tests, linting, and CI.
- [Local runbook](docs/runbook-full-run.md): a complete local workflow.
- [Talus infrastructure](docs/talus-infrastructure.md): corpus preparation and production jobs.
- [Documentation index](docs/README.md): design notes, model details, reports, and roadmap.

## License

Apache License 2.0. See [LICENSE](LICENSE).
