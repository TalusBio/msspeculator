# Rust API

The workspace exposes two library crates:

- `msspeculator-core` loads artifacts and predicts peptides or batches.
- `msspeculator-inference` builds libraries from a FASTA or a list of peptides.

The CLI is a thin argument-parsing wrapper around the inference crate. An application can use the
same bounded queues, length buckets, worker threads, and writers without spawning a process.

## Add the crates

The crates are currently consumed from a checkout:

```toml
[dependencies]
msspeculator-core = { path = "../msspeculator/rust/core" }
msspeculator-inference = { path = "../msspeculator/rust/inference" }
```

Pin a Git revision when building a service. The artifact reader checks its format version, but a
floating branch can still change prediction behavior.

## Load a model and predict

Built-in model selection is typed. External artifacts use `ModelSource::File`:

```rust,no_run
use msspeculator_core::{load_source, predict, BuiltinModel, ModelSource};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let loaded = load_source(ModelSource::Builtin(BuiltinModel::SmallV0))?;
    let result = predict(
        &loaded.artifact,
        "PEPC[UNIMOD:4]IDER",
        2,
        None,
        None,
        0.01,
    )?;
    println!("{} {}", result.peptide, result.precursor_mz);
    Ok(())
}
```

`predict` returns precursor values and a struct-of-arrays fragment table. `min_intensity` is
relative to the base peak. Set it to `0.0` to retain every positive fragment.

## Reuse context and batch work

Resolve an acquisition context once for repeated calls. A batch is a flat list of precursors, and
returns one prediction per precursor in the same order. Their peptidoforms must share a sequence
length; grouping by length is the caller's responsibility when using core directly. List a
peptidoform's charges consecutively so it is encoded once.

```rust,no_run
use msspeculator_core::{
    predict_precursors, Artifact, MsContext, Precursor, PredictError, PreparedContext,
};
use msspeculator_core::peptide::Peptide;

fn run(artifact: &Artifact) -> Result<(), PredictError> {
    let ms = MsContext::Named("Evosep60SPD_heron".into());
    let context = PreparedContext::new(artifact, Some(&ms), None)?;
    let peptider = Peptide::parse("PEPTIDER")?;
    let peptidek = Peptide::parse("PEPTIDEK")?;
    let precursors = [
        Precursor { peptide: &peptider, charge: 2 },
        Precursor { peptide: &peptider, charge: 3 },
        Precursor { peptide: &peptidek, charge: 2 },
    ];
    let predictions = predict_precursors(artifact, &precursors, &context, 0.01)?;
    println!("{}", predictions.len());
    Ok(())
}
```

`MsContext::Factors` accepts instrument, detector, fragmentation, and collision energy. A named
context must exist in the artifact. Unknown contexts, unsupported charges, malformed peptides,
and unreadable artifact versions return errors.

## Generate a library

`msspeculator-inference::write_library` takes a `LibraryRequest`, which says what the library
contains, and a `LibraryFile`, which says where it goes. With `Source::Fasta` it reads the FASTA,
digests and enumerates precursors, batches equal-length peptides, runs the bounded producer and
worker queues, and writes DIA-NN TSV or mzSpecLib output. `LibraryStats` reports counts for
proteins, peptides, precursors, fragments, and decoy precursors.

```rust,no_run
use std::path::Path;

use msspeculator_core::{BuiltinModel, ModelSource};
use msspeculator_inference::{
    write_library, Decoys, Digestion, LibraryFile, LibraryRequest, Modifications, PrecursorRules,
    PredictionSettings, Source, WriteError,
};

fn run() -> Result<(), WriteError> {
    let fixed = vec!["C[UNIMOD:4]".to_string()];
    let variable = vec!["M[UNIMOD:35]".to_string()];
    let request = LibraryRequest {
        source: Source::Fasta {
            path: Path::new("proteome.fasta"),
            digestion: Digestion {
                missed_cleavages: 2,
                min_length: 7,
                max_length: 40,
            },
            modifications: Modifications {
                fixed: &fixed,
                variable: &variable,
                max_variable: 1,
            },
            precursors: PrecursorRules {
                min_charge: 2,
                max_charge: 4,
                mz_range: None,
            },
        },
        decoys: Decoys::None,
        prediction: PredictionSettings {
            model: ModelSource::Builtin(BuiltinModel::SmallV0),
            activation: None,
            ms_context: None,
            chrom_context: None,
            min_intensity: 0.01,
            max_fragments: None,
        },
        progress: None,
    };
    let file = LibraryFile {
        out: Path::new("library.tsv"),
        config_out: Some(Path::new("library.tsv.config.json")),
        before_writing: None,
    };
    let stats = write_library(&request, &file)?;
    println!("{} precursors", stats.precursors);
    Ok(())
}
```

The output suffix chooses the writer. `.mzspeclib.txt` and `.mzspeclib` select mzSpecLib text;
other suffixes select DIA-NN TSV, which only a FASTA build can write. Add `.gz` to compress either
stream. Spectra come in no specified order because workers finish independently. The writer validates
and caps each precursor before serialization. The generated provenance records the package version
and source commit, along with the resolved model, source, and settings.

A length or charge outside the model's range is refused before the output is touched. To ask about
one peptide first, load the model and call `artifact.meta.config.check_precursor(&peptide, charge)`.

### Take the settings from a user

`LibrarySettings` holds what a user can choose, each field optional, in two groups: `digest`, how to
make precursors of a FASTA, and `prediction`, how to predict any precursors and their decoys. Each
group is a section of a configuration file, read with serde, and a set of command-line flags, those
of `msspeculator-cli library`. `or` puts one source of settings over another, and `resolve` fills in
the defaults:

```rust,ignore
/// What this program wants different.
fn ours() -> LibrarySettings {
    LibrarySettings {
        prediction: PredictionOptions { decoys: Some(true), ..Default::default() },
        ..Default::default()
    }
}

#[derive(clap::Parser)]
#[command(mut_args(|arg| ours().show_default(arg)))]
struct Args {
    fasta: PathBuf,
    #[command(flatten)]
    library: LibrarySettings,
}

let settings = args.library.or(config_file).or(ours());
let digest = settings.digest.resolve()?;
let request = settings.prediction.resolve()?.request(digest.fasta(&args.fasta));
```

A command that takes a list of peptides flattens `PredictionOptions` alone.

## Check what a library was built from

A search reading a library someone else built can ask whether it matches the settings it is about
to search with. `check_library` compares the provenance the library carries against the `Settings`
a `LibraryRequest` resolves to.

```rust
use msspeculator_inference::{check_library, LibraryCheck};

// `None` for the sidecar looks beside the library, at `sidecar_path(&library_path)`. Pass a path
// to name another place to look first; the conventional one is tried either way.
match check_library(&library_path, None, &request)? {
    LibraryCheck::Same => {}
    LibraryCheck::Different(differences) => {
        for difference in differences {
            eprintln!("{difference}");
        }
    }
    LibraryCheck::Unknown => eprintln!("no msspeculator provenance to compare against"),
}
```

Warn and proceed rather than refuse: a mismatch says the library answers a different question,
not that searching it is invalid. `Unknown` covers every library this cannot read a provenance
from, including a missing or unreadable one, and it is not a mismatch. The request is not
validated, since a check is read-only and an inverted charge range says nothing about the file
on disk.

A library is read to the end of its header and no further, so it costs one open whatever its
size. A DIA-NN TSV has no header, so the sidecar is its only copy. Neither side loads a model.

Resolving the expected side is the whole cost: it hashes the source file, which is a full read of it,
and a file-backed model. A caller that already holds the settings it is about to write should
call `check_against(&library_path, None, &settings)` and pay for neither. That is what
`write_library`'s `before_writing` hook is for, and what the command-line interface uses: it
receives the `LibraryProvenance` about to be written, after everything that can refuse the options has run and
before the output file is created, so a rebuild compares against exactly its own settings without
reading anything twice.

What is compared is exactly what `Settings` holds, and the question it answers is "would the same
library be generated", not "were the same arguments typed" — so a knob belongs in it when
changing that knob changes a byte of the output. A key only one side records is a difference,
since an unset knob is dropped from a header rather than written as a null: `--max-fragments`
dropped from a rebuild is as much a change as one given a new value. That holds for keys this
build has never heard of too, so a library written by a later release reports its new settings
rather than comparing equal without them. Equivalence across releases is the one thing it cannot
claim; `generator.commit` is recorded beside the settings for a reader who needs that.

## Report progress

Set `progress` to watch a build that takes minutes. The callback receives a `Progress` carrying
the `Phase`, `done` and `total`; what those count and how far to trust them are properties of the
phase, through `Phase::unit` and `Phase::exactness`.

```rust,no_run
use msspeculator_inference::Progress;

fn watch(progress: Progress) {
    println!(
        "{}: {}/{} {}",
        progress.phase.label(),
        progress.done,
        progress.total,
        progress.phase.unit(),
    );
}
```

The phases run in order and never interleave. `Digesting` counts FASTA bytes consumed and
`Predicting` counts digested peptides; `Loading` reports `0/0`, because reading an artifact is a
single call that measures nothing, and a renderer should show its label alone. Prediction is
`Approximate` because the producer enumerates ahead of the workers by the depth of the work
queue; only the closing update lands after the last spectrum reaches the sink, so 100% means
written rather than queued.

Updates are bounded — thousands over a build, not millions, and both ends of every phase always
arrive, so a phase's first update has `done == 0` — but they are not tied to any clock. A callback
that moves a bar needs nothing else; one that writes a log line should throttle on its own.

Two things about drawing the bar are yours to get right, and neither is about the update rate.
A terminal and a redirected stream need two renderers rather than one narrowed: `\r` into a file
produces a single enormous line, so when the stream is not a terminal, trade the bar for one
appended line per interval. And close the bar — whatever draws it leaves the cursor on its own
line, so the next thing written continues it (`] 57/57 (0s)2 proteins -> ...`), and the next thing
written is often the error that ended the build. Close it on drop rather than at the end of the
happy path, which is the case that does not have it drawn. `msspeculator`'s own CLI does both in
`rust/cli/src/progress.rs`.

`LibraryStats` reports `digest`, `load` and `predict` as `Duration`s once the build finishes —
three disjoint numbers that sum to the build, because loading the model scales on the artifact and
the page cache rather than on the proteome or the precursor count. `write_library` records them in
the sidecar as `seconds_digesting`, `seconds_loading` and `seconds_predicting`.

## Receive rows without writing a file

To keep the spectra in your own process instead, implement `LibrarySink` and call
`stream_library`, which takes the same `LibraryRequest`.

```rust,no_run
use std::convert::Infallible;

use msspeculator_inference::{stream_library, LibraryProvenance, LibrarySink, SpectrumRow};

struct Indexer {
    precursors: usize,
}

impl LibrarySink for Indexer {
    // Your own error type, for a sink that can fail.
    type Error = Infallible;

    fn header(&mut self, provenance: &LibraryProvenance) -> Result<(), Infallible> {
        // The same provenance a written library carries, so an in-memory index can
        // record what produced it without a sidecar.
        println!("model {}", provenance.settings.inputs.model);
        Ok(())
    }

    fn spectrum(&mut self, row: &SpectrumRow<'_>) -> Result<(), Infallible> {
        // `row` borrows from the prediction it came out of; copy anything you keep.
        // `row.proteins` is a list, not a joined string: each `FastaId` displays with the
        // `DECOY_` prefix already applied when the spectrum is a generated decoy.
        row.proteins.each(|protein| println!("{protein}"));
        self.precursors += 1;
        Ok(())
    }

    fn finish(&mut self) -> Result<(), Infallible> {
        Ok(())
    }
}
```

An error of the sink ends the build. `stream_library` returns it unchanged in `StreamError::Sink`;
`StreamError::Library` holds everything else, from the settings to the model. The errors of these
crates are types to match on. A message leaves out a cause that `source()` returns.

The sink is moved onto the writer thread while workers predict, which is why `LibrarySink`
requires `Send`. `provenance.output` is `None` here: there is no path, no suffix-chosen format,
and no compression to report.

A peptide from several proteins carries them all. `SpectrumRow.proteins` is a `ProteinGroup`, whose
`each` visits `FastaId` values borrowed from the digest, so a peptide in ten proteins allocates
nothing. In a FASTA build a `FastaId` is the first whitespace-delimited token of the FASTA
description line, unparsed: for a UniProt FASTA that is `sp|P00001|A_HUMAN`, which is a database, an
accession and an entry name run together, so it is deliberately not called an accession. Identifiers
are deduplicated, so a FASTA listing a protein twice under one name contributes one member, and a
group is ordered by identifier rather than by position in the file. DIA-NN output joins the group
with `;` because its format has one protein column; mzSpecLib writes one `MS:1000885|protein
accession` line per member, which is the form a reader can take apart again.

`SpectrumRow` likewise carries `peptide: &Peptide` and `stripped: &str` rather than either
format's spelling of them: DIA-NN's writer renders `PEPC(UniMod:4)IDER`, mzSpecLib uses the
ProForma string in `proforma`.

Set `decoys: Decoys::PseudoReverse` to add pseudo-reversed decoys. Internal residues are reversed
while the first and last residues stay fixed, so `PEPTIDEK` becomes `PEDITPEK`. A decoy is skipped
when that stripped sequence is already a target; two decoys cannot collide with each other, because
reversing twice returns the original and the map is therefore injective.

`Decoys::Shuffle { seed }` shuffles the internal residues instead. All modified forms and charges of
a peptide share one order. A shuffle that equals a target or an earlier decoy is retried, up to 32
times; then the target stays without a decoy. The build prints how many decoys were skipped.

DIA-NN rows use `Decoy=1` and a `DECOY_` protein prefix. mzSpecLib entries claim a `Decoy` spectrum
attribute set and use the PSI-MS [`unnatural peptidoform decoy spectrum`](https://github.com/HUPO-PSI/psi-ms-CV/blob/master/psi-ms.obo)
origin term.
The `shuffle-and-reposition decoy spectrum` term is for rearranging peaks from an existing
spectrum, which this predicted-decoy path does not do.
For mzSpecLib output, each accepted target/decoy precursor pair shares a project-defined
numeric `msspeculator:decoy_group` attribute: one ID per target peptidoform and charge, so a peptide's
modified forms and charge states are separate pairs. Collision-skipped pairs retain the ID on the
target only; IDs are absent when decoys are off.

## Predict a list of peptides

`Source::Peptides` predicts exactly the peptides the application already holds, and
`Source::Table` those of a TSV. Both work with either entry point; a file must be mzSpecLib.

```rust,no_run
use msspeculator_core::peptide::Peptide;
use msspeculator_inference::{
    stream_library, BuiltinModel, DecoyGroup, Decoys, GroupMembers, LibraryRequest, LibrarySink,
    ModelSource, PeptideEntry, PredictionSettings, Source,
};

fn run(sink: impl LibrarySink) -> Result<(), Box<dyn std::error::Error>> {
    let found = Peptide::parse("PEC[UNIMOD:4]TIDEK")?;
    let found_proteins = vec!["P1".to_string(), "P2".to_string()];
    let decoy = Peptide::parse("LVNELTEFAK")?;
    let peptides = [
        // Two spectra: this target, and a new decoy PEDITC[UNIMOD:4]EK/2 of DECOY_P1 and DECOY_P2.
        DecoyGroup {
            charge: 2,
            members: GroupMembers::Target(PeptideEntry {
                peptide: &found,
                proteins: &found_proteins,
            }),
        },
        // One spectrum: this decoy, of P3 as given. Its target is not added.
        DecoyGroup {
            charge: 3,
            members: GroupMembers::Decoy(PeptideEntry {
                peptide: &decoy,
                proteins: &["P3"],
            }),
        },
    ];
    let request = LibraryRequest {
        source: Source::Peptides(&peptides),
        decoys: Decoys::PseudoReverse,
        prediction: PredictionSettings {
            model: ModelSource::Builtin(BuiltinModel::SmallV0),
            activation: None,
            ms_context: None,
            chrom_context: None,
            min_intensity: 0.01,
            max_fragments: None,
        },
        progress: None,
    };
    let stats = stream_library(&request, sink)?;
    println!("{} precursors", stats.precursors);
    Ok(())
}
```

A `DecoyGroup` is a target, a target with its decoy, or a decoy alone, at one charge. Groups are
numbered from 1 in the order given, and that number is `SpectrumRow.decoy_group`. A TSV refuses a
decoy whose group has no target, because there it means a mistyped group ID.

`decoys` adds a decoy to each group that holds only a target, by the same rule as in a FASTA build. A
supplied decoy keeps its sequence for its own target: that target's other charges and modified forms
may get the same sequence, other targets may not. No peptidoform is written twice at one charge, so a
generated decoy that is already listed is skipped.

`proteins` takes anything that iterates by reference over strings, such as an array, a
`Vec<String>`, or the application's own table; see `ProteinNames`. The names are only copied into
the library. The list may be empty, where a TSV requires at least one name.

The provenance records the input as `in_memory_peptides`, identified by a digest of the list.

Use the CLI when its defaults and file formats are sufficient. Use the inference crate when
the application needs the same throughput with its own model source, paths, or surrounding
workflow. Use core when it owns batching and output itself.
