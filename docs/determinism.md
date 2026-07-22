# Determinism: claims, method, proof

*2026-07-22 · applies to `chuk-datasets-batchplan` @ this tree*

## Framing (per the Thinking Machines determinism work)

["Defeating Nondeterminism in LLM Inference"](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
(Horace He et al.) establishes two orthogonal properties and a proof style we
adopt:

- **Run-to-run determinism** — same inputs, same outputs, every time.
- **Invariance** — outputs must not depend on conditions the caller doesn't
  control. In inference that's batch composition (their matmul example:
  extracting row 1 from a batched matmul differs from computing row 1 alone
  by 1669.25; kernels pick different reduction orders per batch size). Their
  proof method is falsification at scale: 1000 identical temperature-0
  requests produced **80 unique completions** on stock kernels (first
  divergence at token 103) and **exactly 1** with batch-invariant kernels.
- **Training implication**: numerics differences silently turn on-policy RL
  off-policy; with bitwise-identical numerics, sampler/trainer KL is flat 0.

**Division of labor:** batch *composition and order* are numerics — if batch
membership shifts, results shift even with perfect kernels. The catalog's
half of bitwise reproducibility is making the data side a closed identity:
batch membership and order a pure function of `plan_sha`. Kernel batch
invariance is the trainer's half. This document proves our half.

## Claims

For the cataloged algorithms (`chuk-mlx-token-budget@1.0.0`,
`shuffle-shard-pack@1.0.0`), the batch stream is a pure function of
`plan_params` — invariant to: process, environment, working directory,
codegen/opt level, threads, iteration path, resume point, sharding, and
implementation language.

## Proof

### 1. N-runs unique-count (TM's 1000-completions test, applied to plans)

`scripts/prove_determinism.sh`: materialize the full multi-epoch stream,
hash it, repeat under hostile conditions, count unique hashes.
Per configuration: 100 fresh OS processes (release build), 40 runs under
perturbed environments (grown env blocks shifting initial stack layout,
`LANG=C` vs `en_US.UTF-8`, `TZ=UTC` vs `Asia/Tokyo`), 1 run from a different
working directory, 1 debug-build run (opt-level invariance).

Result (2026-07-22, Darwin arm64):

| configuration | runs | unique hashes |
|---|---|---|
| token-budget seed=42 epochs=3 n=200 interleave | 142 | **1** (`fc08062d…`) |
| token-budget seed=42 epochs=3 n=200 predictable+drop_last | 142 | **1** (`e8804f33…`) |
| token-budget seed=7 epochs=2 n=50 interleave+drop_last | 142 | **1** (`67322019…`) |
| shuffle-shard-pack seed=42 epochs=3 n=200 | 142 | **1** (`41bf2135…`) |

CI re-executes this harness on every push (Linux x86_64), so the proof also
covers OS/arch portability over time.

### 2. Cross-implementation battery (implementation invariance)

`tests/chuk_mlx_battery.rs`: 25 meta-seeded random configurations (seeds up
to 2³², token budgets 256–4096, four bucket-edge schemes, min-length
filters, both emission modes, 5–200 samples, 2 epochs) were run through
**chuk-mlx's actual CPython `TokenBudgetBatchSampler`** and recorded. The
Rust implementation replays all of them: **2212/2212 batches identical**
(sample ids, order, bucket, max_length, token_count). A single hand-picked
fixture can pass by luck; a randomized battery exercising the MT19937
rejection-sampling paths and bucket boundaries cannot.

RNG substrate pinned independently: CPython MT19937 golden vectors
(`init_by_array` seeding incl. multi-word seeds, `getrandbits`, `shuffle`
state continuity) and splitmix64 reference vectors live in the unit tests.

### 3. Invariance suite (`tests/determinism.rs`)

- **Replay**: fresh sampler state → identical stream, both modes, 3 epochs.
- **Resume**: enumerating from batch *k* ≡ full stream's suffix, ∀k probed.
- **Shard**: chuk-mlx `i % world == rank`; for world ∈ {1,2,3,4,7}: ranks
  disjoint, ordered union reconstructs the plan, per-rank order preserved.
- **Iteration path**: random access `batch(i)` ≡ streaming iterator.
- **Concurrency**: 8 threads × 50 generations ≡ serial (no hidden shared
  state).
- **Input-order sensitivity**: permuting sample rows changes the plan
  deterministically — row order is *identity*, the CPython
  dict-insertion-order contract made explicit. Consequence: the
  length-cache/sample-order artifact must be content-addressed and pinned
  by the dataset version.

## What this does NOT prove

- **Kernel batch invariance** — trainer-side, out of catalog scope. Until
  the trainer uses batch-invariant kernels, bitwise loss-curve equality
  across differently-sharded runs is not implied; *batch content* equality
  is.
- **Token-content fingerprints (G2)** — `fingerprint_64` hashes token ids at
  load time; proving it end-to-end needs real shards + the worker client
  (roadmap stage 4).
- Byte-identical materialization on non-IEEE platforms — moot: the
  algorithms are integer-only by construction (no float enters any path).

## Rules

Golden vectors and fixtures are **frozen**. A mismatch — including after a
chuk-mlx upgrade — is a real divergence: mint a new algorithm version and
take it through the materialize-and-compare gate. Never regenerate a fixture
to make a test pass.
