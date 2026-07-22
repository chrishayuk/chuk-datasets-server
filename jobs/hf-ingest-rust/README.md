# chuk-datasets-hf-ingest-rust

A Rust-native attempt at replacing `jobs/hf-ingest/`'s Python pipeline. Ships
a from-scratch, independently-verified port of NumPy's `default_rng` stack
(`SeedSequence` entropy mixing, PCG64, the bounded-Lemire draw
`Generator.integers()` uses, and the masked-rejection draw
`Generator.shuffle()` uses -- two genuinely different algorithms, not
interchangeable) in `src/numpy_rng.rs`, then replicates
`corpus-atlas/a0_dump_stream.py`'s buffered-shuffle + tokenize + chunk
recipe end to end in `src/main.rs`.

## Verification methodology

Every constant and algorithm step was pulled from NumPy's actual source
(`bit_generator.pyx`, `_pcg64.pyx`, `src/pcg64/pcg64.{c,h}`,
`src/distributions/distributions.c`) and then independently checked against
a real `numpy==2.4.6` install (`jobs/hf-ingest/.venv`) -- not just trusted
from reading the source. `src/numpy_rng.rs`'s unit tests pin the resulting
golden vectors in-tree (same convention as `chuk-mlx-token-budget`'s CPython
MT19937 tests): `cargo test`.

## Result

Runs cleanly and deterministically, but does **not** byte-match the
cataloged A0 dumps (`tiny-model/v11-pretrain-phase1`/`-phase3`) -- and per
the plan this was built against, that's not treated as a failure requiring
further work. Diagnosed, not just asserted: `stories_consumed` differs
slightly from the original (61,826 / 30,778 vs. 60,191 / 30,452), and
`examples/compare_encode.rs` confirms directly that `v11-core` and the
legacy `sentencepiece` tokenizer produce matching token *counts* but
different token *ids* for the same text -- an independently-built vocab
assignment, not an RNG bug. The RNG port itself is the part proven correct
(golden-vector tests, plus `integers()`/`shuffle()` both matching real numpy
output in sequence on the same stream).

Does **not** auto-register anything to the catalog -- an unexplained
mismatch shouldn't land as if it were verified. That's a follow-up decision.

## Usage

```sh
cargo test              # RNG golden-vector tests
cargo run --release     # full pipeline + comparison report
cargo run --release --example compare_encode   # tokenizer-divergence check
```

Not a Cargo workspace member -- see `jobs/hf-tokenize-rust/README.md` for
why (same reasoning applies here).
