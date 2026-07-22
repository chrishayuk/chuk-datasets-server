//! chuk-datasets batching algorithms (spec §4.3, §5).
//!
//! One reference implementation, shared by plan-cutting (control plane), the
//! materialize-and-compare gate, and the loader (worker client) — the PIN-2
//! rationale made concrete. Two cataloged algorithms:
//!
//! - **`chuk-mlx-token-budget@1.0.0`** ([`token_budget`]) — the primary
//!   algorithm: a bit-for-bit port of chuk-mlx's `TokenBudgetBatchSampler`
//!   (length buckets, CPython `random.Random(seed+epoch)`, token-budget
//!   formation, predictable/throughput emission), verified against chuk-mlx's
//!   actual output (tests/fixtures/chuk_mlx_reference.json).
//! - **`shuffle-shard-pack@1.0.0`** ([`shuffle`]) — fixed-length u32
//!   pretrain streams (no per-sample lengths), splitmix64 Fisher–Yates.
//!
//! Everything here is FROZEN per algorithm id: behavioral change means a new
//! version string and a pass through the gate.

pub mod gate;
pub mod planset;
pub mod pyrandom;
pub mod rng;
pub mod shard;
pub mod shuffle;
pub mod token_budget;

pub use gate::{compare_materialization, materialize_index, plan_index_sha, GateVerdict};
pub use planset::expand_seeds;
pub use shard::shard_batches;
pub use shuffle::{PlanError, ShuffleShardPack, ALGORITHM_ID, BYTES_PER_TOKEN};
pub use token_budget::{
    BatchSpec, BucketSpec, TokenBudgetError, TokenBudgetParams, TokenBudgetSampler,
    TOKEN_BUDGET_ALGORITHM_ID,
};
