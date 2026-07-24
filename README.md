# chuk-datasets

Dataset & batching catalog for the rig: named, versioned, immutable,
content-addressed datasets; fingerprinted batch plans; locations & lifecycle.
Spec: [docs/chuk-datasets-spec.md](docs/chuk-datasets-spec.md).

Rust-first (the only sanctioned exception is the MCP adapter on
chuk-mcp-server). Sibling of
[gpu-training-harness](../gpu-training-harness) (chuk-train) and
[chuk-experiments-server](../chuk-experiments-server).

## Layout

- `crates/chuk-datasets-core` — frozen identity forms: RFC 8785
  canonicalization (§4.0 house rules), manifest core, plan params,
  collections, length caches, the normative batch-order fingerprint. Linked
  by the control plane, the worker client, and the batching algorithms.
- `crates/chuk-datasets-batchplan` — batching algorithms:
  `chuk-mlx-token-budget@1.0.0` (bit-for-bit chuk-mlx parity, CPython MT19937)
  and `shuffle-shard-pack@1.0.0`; materialize-and-compare gate; determinism
  proof harness ([docs/determinism.md](docs/determinism.md)).
- `crates/chuk-datasets-client` — worker client (linked by the harness's
  `chuk-compute-worker` and `chuk-train-controlplane`): resolve → fetch →
  verify → cache → refuse. `fetchable_location`/`shard_url` are public so a
  dispatcher (the harness control plane) can pre-warm fetch URLs without
  duplicating the location-picking policy.
- `crates/chuk-datasets-controlplane` — axum HTTP API (`/v1/…`, `resolve`),
  scoped bearer-key auth, and the store adapter seam:
  - `store/sqlite/` — local dev & tests (`sqlite::memory:` / `sqlite:file.db`)
  - `store/postgres/` — production (Neon), schema applies at boot
- `scripts/` — `prove_determinism.sh` (N-runs unique-count proof),
  `check_coverage.py` (per-file gate), `gen_determinism_battery.py`
  (regenerates the chuk-mlx cross-language fixture — only if the battery
  design changes, never to make a mismatch pass).
- `deploy/` — Fly.io (`fly.toml` + `Dockerfile`); deploy = migration.
- `.github/workflows/ci.yml` — clippy (`-D warnings`) · tests · Postgres
  adapter + schema against a throwaway service (`pg_live`) · determinism
  proof (`scripts/prove_determinism.sh`) · **per-file coverage gate** (every
  file ≥90% lines, `scripts/check_coverage.py`; exclusions carry a stated
  reason in the script) · Fly deploy on main.

## Coverage

```sh
cargo llvm-cov --no-report --workspace
CHUK_DATASETS_STORE=postgresql://… \
  cargo llvm-cov --no-report -p chuk-datasets-controlplane --test store_roundtrip -- --ignored
cargo llvm-cov report --json | python3 scripts/check_coverage.py
```

## Run locally

```sh
CHUK_DATASETS_STORE=sqlite:dev.db \
CHUK_DATASETS_BOOTSTRAP_ADMIN_TOKEN=dev-admin \
cargo run -p chuk-datasets-controlplane
```

## Test

```sh
cargo test --workspace                     # sqlite in-process
CHUK_DATASETS_STORE=postgresql://… \
cargo test -p chuk-datasets-controlplane pg_live -- --ignored   # real Postgres
```
