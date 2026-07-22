# chuk-datasets-hf-ingest

Pinned-env HF ingest job (spec `docs/chuk-datasets-spec.md` section 7.1, design
principles P4/P5). Ingest jobs are the one sanctioned exception to Rust-first
(PIN-2): they run once, at ingest, from a locked environment, and freeze bytes
into the catalog -- never a runtime dependency of training.

## Why this exists

v11's original TinyStories pretrain never pinned a `datasets` library revision
(the "A0 residual"): `roneneldan/TinyStories` was streamed live, so the exact
training-time document set couldn't be reconstructed after the fact. This job
closes that gap: it re-runs the same dump recipe as
`cell80/experiments/corpus-atlas/a0_dump_stream.py` with one change --
`revision=HUB_SHA` pinned on the `load_dataset` call -- twice (`verified-2run`,
spec section 5), and compares the result against the already-cataloged A0 dumps
(spec section 10, Gate G0).

## Usage

```sh
uv run --project . ingest_tinystories.py --tag run1
uv run --project . ingest_tinystories.py --tag run2
uv run --project . verify_and_promote.py run1 run2
```

`sweep.py` deletes `staging/<job_id>/` directories older than 7 days with no
corresponding promoted version in the catalog:

```sh
uv run --project . sweep.py [--dry-run]
```

## Tokenizer dependency

Requires the original v11 SentencePiece tokenizer
(`chris-experiments/compilation/15_v11_model/v11_tokenizer/v11.model`, sha256
`4ffbfc8713db306a4b155f54c828002492527046fa567a2ef35eeb277c1dc8e6`) to
bit-reproduce the A0 dump. `v-tokenizers/v11/` is a newer pure-Rust
reimplementation with a different serialization format -- it will not produce
identical token ids and must not be substituted here.
