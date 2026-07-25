# chuk-datasets-register-files

Register file-backed datasets in the catalog, and — the part that earns its
keep — **verify from CI that what a repo has on disk still matches what the
catalog says it has**.

Registration jobs are the sanctioned exception to Rust-first (spec §7.1,
PIN-2): they run at ingest, freeze bytes into the catalog, and are never a
runtime dependency of training.

## Usage

```sh
uv run register.py verify   <spec.json>              # read-only, no credentials
uv run register.py register <spec.json>              # needs CHUK_DATASETS_API_KEY (write)
uv run register.py register <spec.json> --dry-run    # compute and print, send nothing
```

`--server` or `$CHUK_DATASETS_URL` override the spec's `server` field.

## The spec file

Lives in the repo that owns the data, next to it. Paths in `root` resolve
relative to the spec file, so `verify` works from any working directory.

```json
{
  "server": "https://chuk-datasets.fly.dev",
  "datasets": [
    {
      "name": "v11/corpus",
      "class": "raw-source",
      "description": "…",
      "version_id": "v1",
      "root": "v11/corpus",
      "envelope": { "format": "text-files" },
      "provenance": { "source": "local", "…": "…" }
    }
  ]
}
```

`class` is the spec's enum: `pretrain-stream | eval-set | probe-corpus |
midtrain-corpus | raw-source`. Optional per-dataset keys: `derived_from`,
`tokenizer_sha`, `verification`.

## Why CI runs `verify`

A gate corpus and the catalog's record of that gate corpus must not drift apart
quietly. In `v-tokenizers`, CI measures the tokenizer round-trip gate against
`v11/corpus` and reports "0 UNK, 32/32 pass" — a claim that means nothing if the
corpus the catalog holds is a different one. `verify` recomputes every
`content_sha` from disk and fails the build when the catalog has no version
matching it.

Reads are open on the deployed server, so this needs **no secret** and runs
identically on fork PRs. Only `register` needs a write-scoped key.

## Identity

Must match `chuk-datasets-core` exactly (spec §4.0/§4.1):

```
manifest_core = {"schema": "chuk-manifest-core-1",
                 "shards": [{"sha256": …, "size": …, "offset": …}]}
content_sha   = sha256(JCS(manifest_core))
```

One shard per file, ordered by path relative to the dataset root; `size` is the
byte length and `offset` the cumulative byte offset, both decimal **strings**
(§4.0 — anything that can exceed 2^53−1 is never a JSON number).

This is a Python reimplementation of a Rust identity function, which is only
safe because it is pinned from both ends:

1. `SELF_TEST` — a fixed vector with a known sha, checked on every run before
   anything touches the catalog. Catches a change to separators, key order,
   `ensure_ascii`, or the decimal-string rule.
2. `register` always sends `content_sha` as a claim, and the server recomputes
   it from `manifest_core` and returns **400** on mismatch (P1). Every write is
   therefore checked against the real Rust implementation.
3. `verify` passing for an already-registered dataset re-proves agreement on
   every CI run.

Originally validated by reproducing the live registered sha of `v11/corpus`
(`96573f3d…`, 32 files) on 2026-07-25.

## Minting a write key

`register` needs a write-scoped bearer token. Keys are minted with an admin
token or by a signed-in user up to their role ceiling (spec §7.5) — there is no
local-dev free pass on credential creation. A key that 401s on a read that
succeeds *unauthenticated* is a stale or wrong-instance key; the tool says so
rather than retrying.
