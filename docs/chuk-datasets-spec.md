# chuk-datasets — Dataset & Batching Catalog

**Spec v0.3 — DRAFT** · 2026-07-22 · status: for review, nothing committed

---

## Changelog

**v0.4** (2026-07-22) — batch determinism grounded in chuk-mlx:

- §4.3: `plan_params` gains an algorithm-owned `params` object (replacing the
  fixed `seq_len`/`batch_size`/`packing` fields — pre-release schema revision);
  `chuk-mlx-token-budget@1.0.0` becomes the primary algorithm, a bit-for-bit
  port of chuk-mlx's `TokenBudgetBatchSampler` including CPython-compatible
  MT19937, with parity proven against chuk-mlx's own output;
  `shuffle-shard-pack@1.0.0` retained for fixed-length u32 streams.
- §5: batch-invariance rationale (Thinking Machines) — batch composition is
  numerics; the catalog freezes the data half of bitwise reproducibility.
  Determinism testing defined as invariance testing: replay, resume, shard,
  iteration path, input-order sensitivity, cross-implementation parity.
- Noted: the sample-order/length-cache artifact is itself identity and must be
  content-addressed (chuk-mlx dict-insertion-order contract made explicit) —
  then shipped as `chuk-length-cache-1` (§4.2): `/v1/length-caches`,
  `lengths_sha` on versions, planset validation against the real cache.
- Worker client shipped as `chuk-datasets-client` (crate, per §6): resolve →
  fetch → verify → cache → refuse, with verify-on-read self-evicting cache and
  an end-to-end test running the full worker path against a live in-process
  control plane, including structural refusal of tampered bytes.

**v0.3** (2026-07-22) — grounded against the sibling codebases (`gpu-training-harness`, `chuk-experiments-server`):

- §6/§7.3 rewritten against the harness's real seams: `TrainSpec` + dormant `ArtifactKind::Dataset`, dispatch-time resolution in `assemble_train_job`, the sha-verifying `wire::InputArtifact` staging path, `CheckpointMeta`'s existing `tokenizer_hash` and never-populated `datasets` field, and the `CHUK_*` script-env contract.
- PIN-2 rationale corrected: the harness is already a 4-crate Rust workspace with a static-musl worker — Rust matches the compute side; the sibling *server* framework is chuk-mcp-server (Starlette-based), not FastAPI, and the MCP surface keeps matching it. The worker client becomes a crate the existing worker links, not a separate binary.
- §7.2 corrected against reality: the experiments server has **no** live-reference query, **no** retire/delete capability, and **no** locations model today. These are named as required sibling-side changes; `retire` is structurally disabled until the live-reference query ships there. A concrete cross-boundary reference convention is specified (`kind='dataset'` artifact rows + `run.config` keys).
- PIN-6 leaning strengthened: the harness already has run-scoped grants + presign-first blob URLs with workers holding no long-lived credentials; dataset auth rides that machinery. Formal close still at harness E2.
- Adopted sibling house conventions (new §7.5): per-service R2 bucket, sortable ID format, additive idempotent migrations, read/write/admin scope model mapped onto the MCP tiers.
- Added teams & credential issuance (§6): Google OAuth via shared `chuk-mcp-stage` client, `team`/`app_user` model, sha256-stored API keys with role-ceiling self-minting, caller-token forwarding on the MCP surface — mirroring the experiments/train servers.
- Added worked example (§4.4): v11 TinyStories as the reference dataset through every object and gate.
- Added hierarchy & collections (§4.6): path-like dataset names (organizational only, identity untouched), and Collections — a hashed, immutable, ordered member list giving a pretrain+midtrain+eval mix a single `collection_sha`; retire is transitive through membership; cross-programme reuse of the same `content_sha` made explicit.
- Web UI (§6): built by borrowing the sibling dashboards — chuk-train's embed-in-the-Rust-crate static-dash serving model + the experiments server's vanilla-JS tab/router structure and status-color conventions; all three dashboards stay look-alike siblings.

**v0.2** (2026-07-22) — review fixes applied to v0.1:

- Pinned canonicalization for all hashed JSON (RFC 8785 / JCS); seeds encoded as decimal strings (§4.3).
- Split plan identity from run extent: `epochs / token_budget` moved out of `plan_sha`; prefix-compatibility stated as a required algorithm property (§4.3).
- Defined `content_sha` over a frozen *manifest core*; manifest format versioning moved outside the hash (§4.1).
- Made many-versions-to-one-content dedup explicit (§4.1).
- Replaced cross-system reference *counts* with a synchronous fail-closed check at retire time; counts demoted to advisory cache with reconciliation (§4.5, §7.2).
- Added staging-prefix ingest with atomic promotion and an orphan sweeper (§5).
- Worker client contract now includes `resolve` as a callable-anytime operation with a lease credential; dispatch pre-warms rather than being the sole resolution point (§6).
- Tiered the MCP surface; lifecycle operations gated behind a separate credential and confirmation (§6).
- G0 gains an explicit failure branch; G2's batch-order fingerprint is defined in-spec (§10).
- PINs resolved: PIN-2 (build in Rust; MCP surface on chuk-mcp-server), PIN-3 (structured span format), PIN-4 (packing lives in the plan), PIN-7 (direct resolution), PIN-8 (class-dependent derived verification). PIN-6 leaning updated. PIN-1, PIN-5 remain open.

---

## 1. What this is

A **catalog and control plane** for datasets and batch plans across the rig:

- **What datasets we have** — named, versioned, immutable, content-addressed.
- **Where they're published** — canonical store, public mirrors, cold archive, per artifact.
- **Seeding / determinism** — provenance sufficient to re-derive any stream bit-for-bit.
- **Batching** — seed, algorithm, plan as first-class fingerprinted objects that enter run lineage.

Sibling of the experiments server: DB + web UI + HTTP API + MCP, bytes in object storage.

### What this is NOT

- **Not a byte proxy.** Training data never streams *through* the server. Workers resolve refs, then fetch from object storage directly. The server is never in a data-loader hot path.
- **Not the system of record for runs.** The experiments server keeps ownership of run lineage, artifacts-of-runs, and pins. This server owns **dataset and plan identity**. Runs reference across the boundary by sha.
- **Not a tokenizer trainer or benchmarker.** Tokenizer artifacts are cataloged and joined by sha (tokbench scheme); training and evaluating them lives elsewhere.
- **Not a live/dynamic data service.** Curriculum, RL replay, and dynamic batching are explicitly out of scope until a consumer exists (see §9).

## 2. Motivation

1. **The A0 lesson, productized.** The v11 pretrain did not exist as a file — it was an HF streaming recipe whose reproduction required forensic reconstruction and a disclosed residual (training-time `datasets` version unrecorded). Under this server, a run can only reference a cataloged, sha-pinned dataset version, so that failure mode becomes structurally impossible.
2. **The hardening campaign.** The TinyStories sweep programme (TOK gates, PE-0 factorial ×seeds, dimension sweeps) has many ephemeral workers pulling the same streams under different tokenizers and seeds. That demands one identity for the corpus, derived tokenized views with lineage, and reproducible batch order per (seed, config).
3. **Closing the reproducibility loop.** With code, config, and probe plans already pinned, data + batch order is the last unpinned input. Once runs resolve `dataset@sha + plan@sha`, a registry record becomes sufficient to *re-run*, not merely recall.
4. **Retention.** Checkpoints, logs, and corpora grow without bound. A tiered location model makes "delete the useless, archive the useful" a catalog operation with lineage preserved, instead of ad-hoc disk hygiene.

## 3. Design principles

- **P1 — Content addressing everywhere.** Every artifact is identified by sha256 (shard-level + manifest-level). Consumers verify on fetch and **structurally refuse** on mismatch — same posture as the atlas query path (tokenizer-hash refusal) and introspect C5.
- **P2 — External sources at ingest only.** HuggingFace, the web, local dumps: consulted once, at ingest, by a rig workload that freezes bytes into the canonical store. Never a runtime dependency of training. Corollary: leased workers never hold HF credentials.
- **P3 — Immutable versions, mutable locations.** A dataset version's *content* never changes after ingest. Its *locations* (where the bytes live) change through lifecycle operations that always preserve sha and lineage.
- **P4 — Recipes are artifacts.** Ingest scripts, env pins, seeds, and batching algorithms are versioned and hashed like data. Determinism claims are only as good as the pinned recipe.
- **P5 — Server orchestrates and records; workloads move bytes.** Ingest, publish, archive, and materialize are jobs (rig workloads or control-plane tasks). The server schedules them and records outcomes.
- **P6 — Hashed forms are frozen forms.** Anything that feeds a sha (manifest core, plan params) has a pinned canonicalization (RFC 8785 JCS) and a schema that never changes after first release. Everything evolvable lives *outside* the hash. Identity must not shift under unchanged content.

## 4. Object model

### 4.0 Canonicalization (applies to every hashed object)

All content identities in this spec are `sha256(JCS(obj))` where JCS is RFC 8785 JSON Canonicalization. House rules on top of JCS:

- **No raw large integers.** Any field that can exceed 2^53 − 1 (seeds, token counts, byte offsets) is encoded as a **decimal string** (`"seed": "18446744073709551615"`). JSON numbers are reserved for values provably within float-exact integer range. This protects identity from silent precision loss in JavaScript-side tooling (the web UI is a first-party consumer).
- **No floats in hashed objects.** Ratios and rates live outside hashed cores or are encoded as strings with a stated fixed precision.
- **Self-describing schema tag.** Every hashed object carries a `schema` field naming its frozen form (e.g. `"chuk-manifest-core-1"`, `"chuk-plan-params-1"`). A new schema tag is a new identity space, never a mutation of an old one.

### 4.1 Dataset → Version → Manifest

- **Dataset** — a name and description (`tinystories`, `cn7-corpus`, `lab-std-v1`), with a *class*: `pretrain-stream | eval-set | probe-corpus | midtrain-corpus | raw-source`.
- **Version** — immutable. Fields:
  - `version_id` (human tag) and `content_sha` (manifest-core hash — the canonical identity)
  - **provenance**: source kind (`hf | url | local | derived`), and for HF: repo id, **commit revision** (never just a branch name), `datasets` library version, streaming/config args, dump seed, dump script ref + env lock. *The A0 residual is a mandatory field here, not an apology in a report.*
  - **verification tier**: `verified-2run | verified-sampled | single-dump` (see §5)
  - splits, token/byte counts, seq-length policy, symbol width (the u32 lesson), sentinel policy
- **Manifest** — two layers with a hard line between them:
  - **Manifest core** (hashed, schema `chuk-manifest-core-1`, frozen forever): ordered shard list with per-shard sha256, sizes, and offsets — nothing else. `content_sha = sha256(JCS(manifest_core))`. Because the core schema is frozen, identical bytes always produce an identical `content_sha` regardless of when or by what tool they were ingested. Format evolution happens by introducing `chuk-manifest-core-2` as a *new identity space*, never by amending `-1`; existing shas are never re-derived.
  - **Manifest envelope** (unhashed, versioned freely): everything else — provenance, verification tier, split metadata, counts, display fields. The envelope can grow fields for the life of the project without touching identity.
- **Identity is content, not registration.** Two ingests — different dataset names, different provenances, different dates — that produce the same bytes produce the same `content_sha`, and that is a **dedup feature, not a conflict**. The data model is many `(dataset, version_id)` records → one content record → one set of locations. Storage, verification tier (highest wins), and lifecycle are properties of the content record; naming and provenance are properties of the version records.

### 4.2 Derived artifacts

A derived version records `derived_from: content_sha` plus the transform:

- **Tokenized shard sets** — keyed `(source content_sha × tokenizer_sha)`, one per TOK candidate. Lineage: raw stream → tokenizer → shards.
- **Filtered/sliced sets** — held-out slices, blind confirmation sets, band shards. Freeze events (e.g. §8-style blind sets) are just derived versions with the exposure appendix attached as metadata.
- **Length caches** (schema `chuk-length-cache-1`) — the ordered `sample_id → length` artifact the token-budget algorithm consumes. Row order is identity (§5 determinism tests prove permuting rows permutes batches), so the ordered pair list is the hashed form, with the tokenizer sha pinned inside it. Registered via `/v1/length-caches`; a dataset version pins one via `lengths_sha`; `resolve` surfaces it so workers fetch it like any content; planset registration validates token-budget base params against the real cache (tokenizer join, skip-filter non-emptiness).

Tokenizer sha follows the tokbench join-key convention (checkpoint `tokenizer_hash` = bench `tokenizer_sha`), so datasets, benches, and checkpoints all join on one scheme.

### 4.3 BatchPlan

A **BatchPlan** is a fingerprinted contract (ProbePlan philosophy) determining exact batch order and packing for a run.

**Identity vs. extent.** Plan identity covers everything that determines *order*; how *much* of that order a run consumes is run configuration, not plan identity:

```
plan_params = {                      # schema: chuk-plan-params-1 (frozen)
  schema: "chuk-plan-params-1",
  dataset: content_sha,              # tokenized derived version
  tokenizer: tokenizer_sha,          # redundant with dataset lineage; kept for joins
  algorithm: "chuk-mlx-token-budget@1.0.0",  # name@semver, exact
  seed: "<u64 as decimal string>",   # §4.0 house rule
  params: { ... }                    # algorithm-specific knobs, hashed; shape
}                                    #   owned by the named algorithm version
plan_sha = sha256(JCS(plan_params))

run_extent = { epochs consumed }     # recorded on the run, outside plan_sha
```

**Cataloged algorithms** (one Rust reference implementation each, shared by
plan-cutting, the gate, and the loader):

- **`chuk-mlx-token-budget@1.0.0`** — *the primary algorithm: it does exactly
  what chuk-mlx does.* A bit-for-bit port of chuk-mlx's
  `TokenBudgetBatchSampler` + `BucketSpec`: samples assigned to length buckets
  in first-seen (length-cache row) order; per epoch, CPython-compatible
  `random.Random(seed + epoch)` (MT19937 with `_randbelow` rejection sampling
  — the RNG is part of the frozen contract) shuffles each bucket; greedy
  token-budget batch formation using bucket-max accounting with `drop_last`;
  emission either bucket-sorted ("predictable") or round-robin interleaved
  with a per-round shuffle ("throughput"). `params`: `token_budget`,
  `bucket_edges`, `overflow_max`, `min_length`, `drop_last`, `interleave`
  (defaults = chuk-mlx's `BatchingConfig`). Parity is *proven, not claimed*:
  the test suite replays a fixture generated by running chuk-mlx's actual
  Python sampler and compares batch-for-batch.
  Corollary: **sample row order is identity** — the length-cache/sample-order
  artifact the plan reads must itself be content-addressed and pinned by the
  dataset version, since permuting rows permutes batches.
- **`shuffle-shard-pack@1.0.0`** — fixed-length u32 pretrain streams (no
  per-sample lengths): splitmix64 Fisher–Yates, epoch order a pure function
  of `(seed, epoch)`, geometry derived from the manifest core. `params`:
  `seq_len`, `batch_size`, `packing` (`"none"` in v1).

- **The batch sequence is unbounded.** A plan defines a deterministic, effectively infinite sequence of batches; `run_extent` is a truncation point. **Prefix-compatibility is a required property of every cataloged algorithm**: for fixed `plan_params`, batch `i` is identical no matter how far the sequence is ultimately consumed. Consequences: an early-stopped run and a full run under the same `plan_sha` are directly comparable over the shared prefix, and "same order, longer run" does not mint a new identity. Multi-epoch traversal is covered by the same claim — epoch `e`'s order must be a pure function of `(seed, e)`, defined in the algorithm spec, so the unbounded sequence includes all reshuffles.
- **Recipe-first**: the plan is a pure function of `plan_params`; workers regenerate it locally from the pinned algorithm. `plan_sha` is stamped into checkpoint metadata and mirrored into run lineage next to `tokenizer_hash`, alongside the consumed extent.
- **Materialize-and-compare gate**: any *new algorithm version* or *new implementation* (e.g. Python trainer vs future Rust loader) must materialize the index for a reference `plan_params` and byte-compare against the pinned reference artifact before it may serve registered runs. Two-routes discipline applied to batching.
- **Materialization format** (PIN-3, resolved): **structured span format** — an ordered list of packed-document spans per batch, not a flat u32 index. Packing decisions are span-shaped; when the gate's byte-compare fails, spans localize the divergence (which batch, which document boundary) where a flat index array yields only "bytes differ at offset k." A flat-index *export* can be derived from spans for consumers that want it.
- **Batch-order fingerprint** (normative, shared with G2): `fingerprint_N = sha256(le32(batch_0) ‖ le32(batch_1) ‖ … ‖ le32(batch_{N−1}))` where `le32(b)` is the batch's token ids as little-endian u32 in order, and **N = 64** unless a plan overrides it explicitly. This definition lives in the spec, not any implementation — it is a cross-implementation comparison point with the same status as `plan_sha` itself.
- Sweep ergonomics: a **PlanSet** expands a factorial (`seeds: [0,1,2] × arms: [...]`) into member plans, so PE-0's ~13 runs are one catalog object with 13 resolvable plan shas.

### 4.4 Worked example: v11 TinyStories

The v11 TinyStories dataset — the corpus behind the A0 lesson and the hardening campaign — is the spec's reference example and the first dataset through every gate (§8, §10). End-to-end it exercises the whole object model:

```yaml
dataset: tinystories                    # class: pretrain-stream
version:
  version_id: v11
  content_sha: <sha256 of manifest core>          # identity
  provenance:
    source: hf
    repo: roneneldan/TinyStories
    revision: <commit sha>              # never a branch name
    datasets_version: "<pinned>"        # the A0 residual, now mandatory
    streaming_args: {split: train, streaming: true}
    dump_seed: "<seed>"
    script: <ingest script ref>
    env_lock: <uv lock / container digest>
  verification: verified-2run           # G0
derived:
  - tok-<sha8>: {derived_from: <content_sha>, tokenizer: <tokenizer_sha>}   # per TOK candidate
plan:                                    # one PE-0 PlanSet member
  dataset: <tok derived content_sha>
  algorithm: shuffle-shard-pack@1.0.0
  seed: "0"
  seq_len: 512
  batch_size: 64
  packing: {policy: greedy-pack}
  # → plan_sha; run extent (token budget) lives on the run
```

Today this corpus is an unpinned string in run config (`"roneneldan/TinyStories"`, HF-streamed inside the trainer, §7.3); after G0/G1 it is `tinystories/tok-<sha8>@<sha>` + `plan_sha` in the jobspec `data:` block, sha-verified on the worker. The examples below use it throughout.

### 4.5 Locations & lifecycle

Per `content_sha`, a set of location records:

| role | backend | purpose |
|---|---|---|
| `canonical` | R2 | what workers fetch; exactly one |
| `mirror` | HF Hub (`chrishayuk/...`), others | public distribution; catalog holds the sha↔repo mapping |
| `archive` | Google Drive / Dropbox | cold storage |

Lifecycle operations (`publish`, `demote-to-archive`, `restore`, `retire`) are jobs that move bytes, then update location records atomically.

**Retire is fail-closed.** Retire is the one irreversible operation, so it does not trust cached state. At decision time the server makes a **synchronous query to the experiments server** for live run references to the `content_sha`; if any exist, or if the experiments server is unreachable, retire **refuses**. Reverse-reference counts are kept only as an **advisory cache** for the UI ("safe to retire?" hints), refreshed by a nightly reconciliation job that also flags drift between the cache and ground truth. Retire keeps the manifest (core + envelope) forever — identity survives byte deletion.

The location layer is designed as an extractable library — the experiments server adopts it for checkpoint/log retention (§7.2), including the fail-closed retire discipline.

### 4.6 Hierarchy & collections

- **Hierarchical names.** Dataset names are path-like (`tinystories`, `tinystories/tok-<sha8>`, `cn7/band-shards`, `lab/std-v1`), and the UI browses them as a tree. Hierarchy is **organizational only**: identity is always `content_sha`, so renaming or re-parenting a dataset never touches identity, lineage, or any run reference — it's a catalog-metadata edit.
- **Collections (composite datasets).** A training programme's data is rarely one corpus — it's a pretrain stream plus midtrain corpora plus eval sets. A **Collection** gives that whole a single identity:

  ```yaml
  collection: v12-training-data            # schema: chuk-collection-1 (frozen, hashed per §4.0)
  members:
    - {role: pretrain, dataset: <content_sha>}      # tinystories/tok-<sha8>
    - {role: midtrain, dataset: <content_sha>}      # cn7-corpus
    - {role: midtrain, dataset: <content_sha>}      # cn8-shards
    - {role: eval,     dataset: <content_sha>}      # atlas-eval-24m
  collection_sha: sha256(JCS(ordered member list))
  ```

  - Members are **pinned by `content_sha`** — never floating refs — and must already be cataloged. Member order is part of the hash (order is content, §5).
  - A collection is an **identity and lineage object, not a serving construct**: workers still resolve and fetch member datasets individually; a jobspec may say `data: {collection: <collection_sha>, role: midtrain[1], plan: <plan_sha>}` and dispatch expands it to the concrete member sha before the worker sees it. *When* to switch phases (curriculum) stays out of scope per §1/§9 — a collection records *what* the phases are, not the schedule.
  - **Retire is transitive through collections**: the §4.5 live-reference check treats a run referencing a collection as referencing every member. Collections themselves are immutable and their member lists are kept forever, like manifests — a "new mix" is a new collection with a new sha.
  - BatchPlans stay per-member (a plan binds one tokenized dataset); a collection plus its per-phase plans is the natural unit a PlanSet or programme references.
- **Reuse across programmes is the point of content addressing.** The same `content_sha` can be a member of any number of collections and referenced by any number of programmes — one set of bytes in one canonical location, never copied per programme. Two programmes that include the same corpus share its storage, its verification tier, and its lineage automatically (many-versions-to-one-content, §4.1). The catalog answers the reverse question — "which collections, programmes, and runs use this dataset" — via the same reference machinery retire depends on (§4.5, §7.2), and the retention rule follows: bytes live as long as *any* programme references them, and a corpus retired from one programme's view remains untouched for every other.

## 5. Determinism & gates

- **Ingest gate (A0-style).** Default for anything feeding a registered experiment: **dump twice, sha-compare per shard and per manifest** (`verified-2run`). `single-dump` is permitted for scratch-tier data and is visibly flagged in the UI and in run lineage.
- **Derived-artifact gate** (PIN-8, resolved — class-dependent):
  - Deterministic transforms (tokenization, slicing) feeding registered runs: `verified-sampled` — transform recipe hash recorded, plus re-derive-and-compare of a **seeded 5% shard sample** (seed recorded, so the spot-check itself is reproducible).
  - Anything feeding an adoption gate run (G0–G2 or successors): full `verified-2run`.
  - Scratch tier: `single-dump`, flagged as above.
- **Env pinning.** Ingest jobs run from a locked environment (uv lock / container digest) recorded in provenance.
- **Order is content.** Shard order and intra-shard sequence order are part of the sha — no "same data, different order" ambiguity.
- **Staging and atomic promotion.** Ingest and derive jobs never write into the canonical prefix. Bytes land under `staging/<job_id>/…`; **promotion** — registering the manifest core and flipping the location record to canonical — is the single atomic step that makes content exist. A job that dies mid-way leaves only staging objects and no catalog entry. A **sweeper** deletes staging prefixes with no promoted manifest after 7 days (age from object metadata, logged before deletion).
- **Algorithm gate.** Batching algorithms enter the catalog only through the materialize-and-compare gate (§4.3).
- **Why batch determinism is the point (batch-invariance).** The Thinking Machines determinism work showed that *batch composition is numerics*: kernel reductions depend on what else is in the batch, so two runs on "the same data" diverge bitwise the moment batch membership or order differs. The catalog's contribution is to make the data side a closed identity — batch membership *and* order a pure function of `plan_sha` — so any remaining divergence is attributable to kernels, not data. Batch-invariant kernels are the trainer's half of the contract; frozen batches are ours.
- **Determinism tests are invariance tests** (Thinking-Machines style, not run-twice-and-compare). The batchplan suite must cover, per algorithm: **replay** (fresh state → identical stream), **resume** (enumerating from batch *k* equals the full stream's suffix), **shard** (ordered union of all ranks reconstructs the plan; ranks disjoint and order-preserving; chuk-mlx `i % world == rank` semantics), **iteration path** (random access ≡ streaming), **input-order sensitivity** (permuting sample rows changes the plan — deterministically; documents that row order is identity), and **cross-implementation parity** (replaying a fixture generated by the reference *other-language* implementation — for `chuk-mlx-token-budget`, chuk-mlx's own Python sampler). Golden RNG vectors (CPython MT19937, splitmix64) are pinned in-tree; a vector mismatch is a broken build, never a vector update.

## 6. Serving surface

- **HTTP API** — CRUD on datasets/versions/plans; **resolve**: `(dataset ref | content_sha, plan ref)` → manifest + fetch URLs (signed where the backend supports it). **Resolve is callable at any time by workers holding a lease credential**, not only at dispatch: signed URLs expire, and long runs and mid-run restarts outlive them. The worker client's contract is `resolve(content_sha) → fresh URLs`; dispatch-time resolution (below) merely pre-warms this so the common case never blocks on the server.
- **Worker client** — a **Rust crate linked by the existing harness worker** (`chuk-compute-worker`, already a static musl binary; Python is not assumed on workers), not a separate vendored program. The worker already has fetch → sha256-verify → unpack machinery for staged inputs (`inputs.rs` / `wire::InputArtifact`); the crate adds the two missing pieces: the **hash-keyed local cache** (a `CHUK_TRAIN_CACHE` constant is reserved in `chuk-train-proto` but unused today) and the **re-resolve path**. Contract: `resolve → fetch → verify → cache → refuse`, cache keyed by `content_sha`, so repeat runs on the same lease (sweep members) hit disk, not R2. On URL expiry the client re-resolves with its run-scoped grant; the server being down mid-run degrades to "cache + unexpired URLs only," never to serving unverified bytes.
- **Jobspec integration.** The harness's `TrainSpec` (Rust source of truth in `chuk-train-proto`; Python mirror in `chuk_train_mcp`) gains a `data` field:
  ```yaml
  data:
    dataset: tinystories/tok-<sha8>@<sha>
    plan: <plan_sha>        # or planset member ref
  ```
  The seams for this already exist and are mostly dormant: `ArtifactKind::Dataset` and `TrainSpec.artifacts_in` are declared but never staged by `jobspec.rs`; dispatch-time resolution slots into `assemble_train_job`, exactly where code units and resume checkpoints are already resolved into presigned URLs at assign time; staged shards ride the existing `wire::InputArtifact { uri, dest, sha256, unpack }` contract, which verifies sha256 on fetch. The script-env contract gains `CHUK_DATASET` / `CHUK_PLAN` beside `CHUK_SEED`. The worker receives concrete shas (plus pre-warmed URLs and a grant for re-resolve).
- **MCP server** — built on **chuk-mcp-server**, as a thin adapter over the HTTP API (no catalog logic of its own — every MCP operation maps to an API call, so the tiering below is enforced at the API layer, not the adapter). Tiered by consequence:
  - **Tier 0 (read):** search the catalog, inspect versions, lineage, locations, plan usage. Freely available.
  - **Tier 1 (additive):** register versions, cut plans/plansets, trigger ingest jobs. Available to agents; every operation is additive and content-addressed, so the worst case is clutter, not loss.
  - **Tier 2 (lifecycle):** `publish`, `demote-to-archive`, `restore` — require a separate lifecycle credential and explicit per-operation confirmation.
  - **`retire`** sits above Tier 2: lifecycle credential, confirmation, *and* the fail-closed live-reference check of §4.5. No agent path bypasses the check.
- **Web UI** — browse datasets, versions, lineage graphs, locations, collections, and plan usage ("which runs used this corpus"). The corpora answer to the experiments UI. Surfaces verification-tier flags and the advisory retire-safety hints from §4.5. **Built by borrowing the sibling dashboards' code**, which makes this cheap — both siblings use the same pattern: small, dependency-free vanilla-JS static dashboards with no framework and no build step. The experiments server has ~600 lines of per-tab `app-*.js` modules with shared `app-core.js` helpers and a router; **chuk-train has the exact precedent we need** — its ~875-line dashboard (`index.html` + `app.js` + `dash.css`) lives inside the Rust control-plane crate (`src/dash/`) and is served by the Rust server directly. Fork that arrangement: chuk-train's embed-in-the-crate serving model, the experiments server's tab/router structure, the shared status-color conventions, and its git/HF external-ref chip rendering (which the mirror-location views reuse directly), with tabs swapped for datasets/versions/plans/collections. All three dashboards stay look-alike siblings.
- **Teams, users & credential issuance** — same model as the experiments and train servers, not a new design:
  - **Teams & members**: `team` / `app_user` tables; members sign in to the dashboard via **Google OAuth** using the shared `chuk-mcp-stage` OAuth client (one sign-in story across the rig). Privileged members add/remove team members from the UI.
  - **API keys**: bearer tokens; only the **sha256 hash** is stored, plaintext shown once at mint. Scopes `read | write | admin` per §7.5. Signed-in members **self-mint keys ceiling-capped by their role** (the experiments server's `ROLE_SCOPE_CEILING` pattern); minting always requires a real admin token or a privileged signed-in user — **no local-dev free pass on credential creation**, even though local-dev read access is open.
  - **MCP credentials**: agents talk to the MCP surface with these same bearer keys, and the chuk-mcp-server adapter **forwards the caller's own token** to the HTTP API (no ambient service credential), so an agent's reach is exactly its key's scope — the pattern the experiments server's tools already use. This is the primary issuance path in practice: mint a scoped key per agent/MCP client, revoke per key.
  - **Dashboard sessions are read-only**; writes and lifecycle always require a bearer key of the right scope.
  - **Distinct from worker credentials**: run-scoped grants (§6 worker client, PIN-6) are machine credentials minted at dispatch with TTL and path scope — never team API keys. Humans and agents get keys; leased workers get grants.

## 7. Integrations

### 7.1 HuggingFace
- **Ingest**: revision-pinned pulls per §4.1; the `datasets` version and streaming args recorded always. *Rust-first caveat (flagged, not decided):* reproducing an HF streaming order bit-for-bit may inherently require running the pinned Python `datasets` version — the A0 residual is exactly that library's behavior. If so, HF ingest stays a pinned-env Python *job* (a recipe artifact per P4, not a server component); the Rust-first rule (PIN-2) governs the server and clients, and ingest jobs are already outside it by P5.
- **Publish**: mirror role pushes derived corpora, tokenizers, and eventually checkpoints to Hub repos; catalog maps sha ↔ (repo, revision).
- **Formats**: `tokenizers` JSON as tokenizer interchange; optional HF-datasets-format export job for one-line public loading. Internally the catalog stays format-agnostic (raw u32 streams remain first-class).

### 7.2 Experiments server
- Boundary: **they** own run lineage/artifacts/pins; **we** own dataset/plan identity. Runs store `dataset_sha + plan_sha` (+ consumed extent); this server stores nothing authoritative about runs.
- **Reference convention** (uses their existing machinery, no schema change on their side): each registered run attaches a `kind='dataset'` artifact row with `name = <dataset name>`, `sha256 = content_sha`, `role = 'used'` — `dataset` is already a first-class artifact kind there with `(name, sha256)` dedup, so lineage grouping and pins work unchanged — and records `dataset_sha` / `plan_sha` / consumed extent as `run.config` JSONB keys (the same way `model` is threaded today).
- **Required sibling-side change, blocking for retire:** the experiments server currently has *no* query answering "which live runs reference sha X" (its lineage query is name-scoped) and *no* delete/retire capability of any kind. The **live-reference query** (`content_sha → referencing runs`; near-trivial to index once the reference convention above is in place) must ship there before retire can operate here. Until it does, `retire` is **structurally disabled** in this server — not merely refusing, but absent from the credential surface. When it lands, it is called synchronously at retire time per §4.5, and their convention says gate the destructive side at ADMIN scope. The advisory reference cache exists only for UI hints and is reconciled nightly.
- **The location library flows one way.** They model exactly one URI per artifact row — no locations/mirrors table exists there today (multi-location is only implied by dedup rows). The §4.5 location layer is net-new here and later extracted *to* them for checkpoint/log retention (archive to Drive, retire with identity preserved); there is nothing to reuse from them now.

### 7.3 Training harness & introspect
- **Checkpoint meta.** `CheckpointMeta` (in `chuk-train-proto`) already carries `tokenizer_hash`, and already declares a `datasets: Vec<String>` field intended for `name@sha256:` refs — but nothing populates it today: trainers write only a partial sidecar, and the harness's `complete_meta` step fills lineage fields while skipping `datasets`. Change: add `dataset_sha` and `plan_sha` fields (plus the Python mirror in `chuk_train_mcp`), populate them **and** the dormant `datasets` field in `complete_meta`, sourced from the resolved `data:` block rather than trusting the trainer. The loader's existing verify-on-load of `tokenizer_hash` is the pattern `dataset_sha` mirrors.
- **Batching today lives in the trainer** (HF streaming + `.shuffle(seed, buffer)` + greedy packing inside the code unit, invisible to the harness) — the BatchPlan replaces exactly this, and the closest prior art in the rig is introspect's `ProbePlan` fingerprint + `DeterminismSpec`, which is the pattern §4.3 generalizes.
- Probe corpora (lab-std-v1) are catalog entries of class `probe-corpus`; ProbePlan's `CorpusSpec` already carries `{id, sha256}` — those shas become catalog `content_sha`s, closing introspect's corpus-distribution requirement with the same fetch-verify client.

### 7.4 corpus-atlas
- The 24M eval stream, phase dumps, midtrain shards, and frozen blind sets become cataloged versions (their shas already exist — ingest is registration, not re-derivation). Atlas fingerprint checks continue unchanged; the catalog is where those shas *live*.

### 7.5 House conventions adopted from siblings

- **Own R2 bucket**: `chuk-datasets`, matching the deliberate `chuk-train` / `chuk-experiments` bucket isolation.
- **Sortable IDs**: `{PREFIX}-{YYYYMMDD}-{HHMMSS}-{seq}` (e.g. `DS-…` datasets, `DSV-…` versions, `PLAN-…` plans), the format shared by the harness and experiments server. Content identity remains the sha; these are row ids.
- **Migrations**: hand-written idempotent `NNN_name.sql`, re-run every deploy, additive-only — the experiments server discipline.
- **Auth**: bearer API keys stored as sha256 hashes, scopes `read`/`write`/`admin` — MCP Tier 0 → `read`, Tier 1 → `write`, Tier 2 and retire → `admin` (+ the separate lifecycle credential and fail-closed check of §4.5/§6). Dashboard sessions are read-only, as there.
- **Env naming**: `CHUK_DATASETS_*`, mirroring `CHUK_TRAIN_*` / `CHUK_EXPERIMENTS_*`.
- **Store adapter** (the chuk-train pattern, adopted verbatim): per-domain store traits with `store/sqlite/` (local dev & tests) and `store/postgres/` (production — **Neon** serverless Postgres) backends, selected by `CHUK_DATASETS_STORE` URL scheme. Each backend applies its idempotent schema at boot, so **a deploy is the migration**.
- **CI/CD** (chuk-train's, adopted verbatim): GitHub Actions — clippy + tests (SQLite in-process), the Postgres adapter exercised against a throwaway CI Postgres service (`pg_live`), a coverage gate (≥90% lines; per-file target), and **Fly.io deploy on push to main** with `CHUK_DATASETS_STORE` (Neon) injected via fly secrets.

## 8. Sequencing

**Now (serves the hardening campaign directly):**
1. Schema + DB + resolve API; register existing artifacts (v11 phase dumps, atlas eval stream, CN-7/CN-8 shards, lab-std-v1) — registration only, shas already known. *Prerequisites settled in this spec: canonicalization (§4.0), manifest core/envelope split (§4.1), staging layout (§5) — these are baked into identity and storage and must not be retrofitted.*
2. HF ingest job with `verified-2run` gate; re-ingest TinyStories as the reference case.
3. BatchPlan recipe + `shuffle-shard-pack@1.0.0` + materialize-and-compare reference; PlanSet for PE-0.
4. Worker client + jobspec `data:` block in the harness; checkpoint meta fields.
5. Minimal UI (list/detail/lineage).

**Soon after:** tokenized-derived job for TOK candidates; HF publish role; MCP server (Tier 0/1 first; Tier 2 with the lifecycle jobs it gates).

**Deferred until a consumer exists:** Drive/Dropbox archive jobs (design now, build when retention pressure is real); location-library extraction for the experiments server; any live/dynamic serving (RL, curriculum).

## 9. Open PINs

**Resolved in v0.2** (recorded here with rationale; reopen only with new evidence):

- **PIN-3 Plan materialization format — RESOLVED: structured span format.** Packing decisions are span-shaped; spans localize gate-failure diagnostics to (batch, document boundary) where a flat u32 index yields only a byte offset. Flat-index export derivable for consumers that want it. (§4.3)
- **PIN-4 Packing ownership — RESOLVED: packing lives in the plan.** It is the only option the materialize-and-compare gate fully covers, and recipe-first means heavy plans cost nothing at rest — only reference materializations are stored. (§4.3)
- **PIN-2 Language — RESOLVED: Rust-first, apart from chuk-mcp-server.** Everything is Rust — control plane, worker-client crate, batching algorithms, static-dashboard hosting — with exactly one sanctioned exception: the MCP surface on chuk-mcp-server. This *matches* the compute side of the rig rather than diverging from it: the harness is already a 4-crate Rust workspace (`chuk-compute-wire`, `chuk-train-proto`, `chuk-train-controlplane`, `chuk-compute-worker`) whose worker is a static musl binary distributed via a checksum-verified installer, with Python nowhere assumed on workers. Consequences: the **worker client is a crate** the existing worker links (§6), not a new binary or a vendored script; the control plane is a Rust service (axum or similar). The batching algorithm gets one reference implementation in Rust shared by plan-cutting, the materialize-and-compare gate, and the loader — collapsing the Python-trainer-vs-Rust-loader parity question into "the trainer binding calls the same crate"; the gate (§4.3) still applies to every *new* implementation or binding, including the Python trainer's. One caveat: the sibling *servers* are Python on **chuk-mcp-server** (Starlette-based — not FastAPI, contrary to v0.1's assumption), so the Rust control plane is a deliberate departure on the server side; the **MCP surface stays on chuk-mcp-server** (§6) as a thin adapter over the HTTP API, so agent-facing conventions match the siblings and no catalog logic lives outside Rust.
- **PIN-7 Resolution path — RESOLVED: harness calls this server directly.** The dispatch dependency is real but mitigated by design: resolution results ride in the jobspec, so a down server blocks *new* dispatch, not running work (which re-resolves only on URL expiry and degrades to cache otherwise). Routing through the experiments server would smuggle run-concerns into the identity boundary. (§6)
- **PIN-8 Verification default for derived artifacts — RESOLVED: class-dependent.** `verified-sampled` (recipe hash + seeded 5% shard re-derive) for deterministic transforms feeding registered runs; full `verified-2run` for anything feeding an adoption gate; `single-dump` for scratch. (§5)

**Still open:**

- **PIN-1 Repo/name** — `chuk-datasets` proposed; own repo vs monorepo with harness undecided.
- **PIN-5 Archive backend first** — Drive vs Dropbox (Dropbox already holds manual backoffs); pick when §8-deferred work starts.
- **PIN-6 Auth for fetch URLs** — **leaning strengthened: signed R2 URLs authorized by the existing run-scoped grant.** The harness already has exactly the right machinery: workers never hold storage or API credentials; at assign time the control plane mints a run-scoped grant (`grant-<uuid>`, TTL, path-scoped) that the worker presents to fetch presigned blob URLs. Dataset auth rides this — extend the grant's read scope to cover the run's resolved `content_sha`s, and `resolve` accepts the grant and returns fresh presigned R2 URLs. No long-lived read token in join tokens (the credential you regret when a worker transcript leaks), and no new credential type. Formal close still lands with harness E2 (the teardown-verification milestone that proves the Vast provider path), which shares the credential story.

## 10. Gates for adoption

- **G0**: TinyStories re-ingested `verified-2run`; shas compared against the existing A0 dumps.
  - **Match** → doubles as a third independent A0 replication; the re-ingest env lock becomes the pinned reference environment.
  - **Mismatch** → *defined failure branch, not a gate failure of the design*: the A0 residual (training-time `datasets` version unrecorded) makes divergence a foreseen outcome. Procedure: bisect candidate `datasets` versions against the A0 shas; if a matching version is found, pin it and pass G0. If none matches, the new `verified-2run` dump becomes canonical, the divergence is recorded as a provenance note on both versions (old shas keep their identity and history), and downstream consumers re-verify against the new shas. Either way G0 exits with a pinned, recorded environment.
- **G1**: one harness run trains end-to-end with `data:` resolution, worker verify, and `dataset_sha/plan_sha` in checkpoint meta + registry.
- **G2**: PE-0 PlanSet dispatched; two members with the same `plan_sha` on different workers produce identical batch-order fingerprints, where the fingerprint is the normative `fingerprint_N` of §4.3 (N = 64, sha256 over little-endian u32 token ids of the first N batches), logged via introspect pulse.

*Nothing above is committed; open PINs stay open until their decision point.*
