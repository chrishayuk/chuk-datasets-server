# chuk-datasets-hf-tokenize-rust

Rust-native tokenized derived dataset job. Reads the already-local HF
TinyStories arrow cache (the same files registered as
`tiny-model/tinystories-raw`), tokenizes with
[`v11-core`](../../../v-tokenizers/v11/core) (pure Rust, no Python), and
registers the result as a new derived dataset:
`tiny-model/v11-rust-tokenized-phase1` / `-phase3`.

Not a bit-reproduction attempt of the legacy A0 dump -- `v11-core` is
documented byte-identical to `transformers.AutoTokenizer`, a different
reference implementation than the legacy `sentencepiece` library the
original dump used. Confirmed empirically (see
`jobs/hf-ingest-rust/examples/compare_encode.rs`): token *counts* match per
sample, but the actual token *ids* differ -- an independently-built vocab
assignment, not a bug. Different bytes here are expected, tagged in the
envelope (`tokenizer_impl: v11-core-rust`), not silently conflated with the
legacy stream.

## Usage

```sh
CHUK_DATASETS_TOKEN=<write-scoped bearer key> \
TINYSTORIES_RAW_CONTENT_SHA=<content_sha of tiny-model/tinystories-raw> \
cargo run --release
```

Not a Cargo workspace member (own `[workspace]` root) -- see the comment in
`Cargo.toml` for why: recipe artifacts (spec P4) live outside the
Rust-first-gated CI build regardless of language, and this crate has a
cross-repo path dependency on `v-tokenizers` that CI (checks out only this
repo) can't resolve.
