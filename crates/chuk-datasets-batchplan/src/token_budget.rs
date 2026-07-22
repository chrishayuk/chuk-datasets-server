//! `chuk-mlx-token-budget@1.0.0` — bit-for-bit port of chuk-mlx's
//! `TokenBudgetBatchSampler` (chuk_lazarus.data.batching.core.sampler) +
//! `BucketSpec` (core.buckets). This IS what chuk-mlx does:
//!
//! - samples (`sample_id → length`) assigned to length buckets in
//!   **first-seen order** (CPython dict insertion order — load-bearing);
//! - per epoch: `random.Random(seed + epoch)` (see [`crate::pyrandom`])
//!   shuffles each bucket in first-seen bucket order;
//! - greedy batch formation per bucket: budget accounting uses the **bucket
//!   max length** per sample (not true length), capped by
//!   `token_budget // max_length` samples; `drop_last` keeps/drops the
//!   trailing partial batch (kept only if exactly full when dropping);
//! - emission: `interleave=false` (chuk-mlx "predictable") walks buckets in
//!   sorted id order, no further RNG; `interleave=true` ("throughput")
//!   round-robins with `rng.shuffle(active)` once per round, removing
//!   exhausted buckets after each round.
//!
//! Verified against chuk-mlx itself: tests/fixtures/chuk_mlx_reference.json
//! is the sampler's actual output, and the cross-check test replays it.

use serde_json::Value;

use chuk_datasets_core::{LengthCacheCore, PlanParams};

use crate::pyrandom::PyRandom;

pub const TOKEN_BUDGET_ALGORITHM_ID: &str = "chuk-mlx-token-budget@1.0.0";

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum TokenBudgetError {
    #[error("algorithm mismatch: this module implements {TOKEN_BUDGET_ALGORITHM_ID}, plan says {0}")]
    AlgorithmMismatch(String),
    #[error("invalid params field {field}: {reason}")]
    InvalidField { field: &'static str, reason: String },
    #[error("bucket edges must be strictly ascending")]
    EdgesNotAscending,
    #[error("overflow_max must be > last edge")]
    OverflowTooSmall,
    #[error("tokenizer mismatch: plan says {plan}, length cache says {cache} — refusing (P1)")]
    TokenizerMismatch { plan: String, cache: String },
    #[error("length cache leaves no usable samples (all {n} skipped by bucket_spec)")]
    AllSamplesSkipped { n: usize },
    #[error("sample '{id}' length {len} exceeds u32")]
    LengthOverflow { id: String, len: u64 },
}

/// chuk-mlx `BucketSpec` (defaults: edges 128/256/512/1024, overflow 2048,
/// min_length 1).
#[derive(Debug, Clone, PartialEq)]
pub struct BucketSpec {
    pub edges: Vec<u32>,
    pub overflow_max: u32,
    pub min_length: u32,
}

impl Default for BucketSpec {
    fn default() -> Self {
        Self { edges: vec![128, 256, 512, 1024], overflow_max: 2048, min_length: 1 }
    }
}

impl BucketSpec {
    pub fn validate(&self) -> Result<(), TokenBudgetError> {
        if self.edges.windows(2).any(|w| w[1] <= w[0]) {
            return Err(TokenBudgetError::EdgesNotAscending);
        }
        if let Some(last) = self.edges.last() {
            if self.overflow_max <= *last {
                return Err(TokenBudgetError::OverflowTooSmall);
            }
        }
        Ok(())
    }

    pub fn should_skip(&self, length: u32) -> bool {
        length < self.min_length || length > self.overflow_max
    }

    pub fn bucket_id(&self, length: u32) -> usize {
        for (i, edge) in self.edges.iter().enumerate() {
            if length <= *edge {
                return i;
            }
        }
        self.edges.len() // overflow bucket
    }

    pub fn bucket_max_length(&self, bucket_id: usize) -> u32 {
        if bucket_id < self.edges.len() {
            self.edges[bucket_id]
        } else {
            self.overflow_max
        }
    }
}

/// The algorithm-specific knobs, parsed from `PlanParams.params`.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenBudgetParams {
    pub token_budget: u64,
    pub bucket_spec: BucketSpec,
    pub drop_last: bool,
    pub interleave: bool,
}

impl TokenBudgetParams {
    /// Parse from a validated plan. Unknown algorithm or malformed params
    /// fail closed. Defaults mirror chuk-mlx's `BatchingConfig`.
    pub fn from_plan(plan: &PlanParams) -> Result<Self, TokenBudgetError> {
        if plan.algorithm != TOKEN_BUDGET_ALGORITHM_ID {
            return Err(TokenBudgetError::AlgorithmMismatch(plan.algorithm.clone()));
        }
        Self::from_value(&plan.params)
    }

    pub fn from_value(v: &Value) -> Result<Self, TokenBudgetError> {
        let obj = v.as_object().ok_or(TokenBudgetError::InvalidField {
            field: "params",
            reason: "must be an object".into(),
        })?;
        let get_u64 = |key: &'static str, default: u64| -> Result<u64, TokenBudgetError> {
            match obj.get(key) {
                None => Ok(default),
                Some(x) => x.as_u64().ok_or(TokenBudgetError::InvalidField {
                    field: key,
                    reason: format!("{x} is not a non-negative integer"),
                }),
            }
        };
        let get_bool = |key: &'static str, default: bool| -> Result<bool, TokenBudgetError> {
            match obj.get(key) {
                None => Ok(default),
                Some(x) => x.as_bool().ok_or(TokenBudgetError::InvalidField {
                    field: key,
                    reason: format!("{x} is not a bool"),
                }),
            }
        };
        let edges = match obj.get("bucket_edges") {
            None => BucketSpec::default().edges,
            Some(x) => x
                .as_array()
                .and_then(|a| a.iter().map(|e| e.as_u64().map(|v| v as u32)).collect())
                .ok_or(TokenBudgetError::InvalidField {
                    field: "bucket_edges",
                    reason: "must be an array of integers".into(),
                })?,
        };
        let bucket_spec = BucketSpec {
            edges,
            overflow_max: get_u64("overflow_max", 2048)? as u32,
            min_length: get_u64("min_length", 1)? as u32,
        };
        bucket_spec.validate()?;
        let token_budget = get_u64("token_budget", 4096)?;
        if token_budget == 0 {
            return Err(TokenBudgetError::InvalidField {
                field: "token_budget",
                reason: "must be > 0".into(),
            });
        }
        Ok(Self {
            token_budget,
            bucket_spec,
            drop_last: get_bool("drop_last", false)?,
            interleave: get_bool("interleave", true)?,
        })
    }
}

/// One planned batch (chuk-mlx `BatchSpec`).
#[derive(Debug, Clone, PartialEq)]
pub struct BatchSpec {
    pub sample_ids: Vec<String>,
    pub bucket_id: usize,
    pub max_length: u32,
    pub token_count: u64,
}

/// The sampler. `samples` order is the length-cache row order — it defines
/// bucket first-seen order and within-bucket pre-shuffle order, exactly as
/// CPython dict insertion order does in chuk-mlx.
pub struct TokenBudgetSampler {
    params: TokenBudgetParams,
    seed: u64,
    /// (bucket_id, sample_ids) in bucket first-seen order.
    buckets: Vec<(usize, Vec<(String, u32)>)>,
    pub skipped: Vec<String>,
}

impl TokenBudgetSampler {
    /// The catalog path: build from a validated plan + its dataset version's
    /// length cache. Refuses on tokenizer mismatch (the plan's `tokenizer`
    /// and the cache's must join), a bad seed, length overflow, or a cache
    /// the bucket spec would empty out entirely.
    pub fn from_plan_and_cache(
        plan: &PlanParams,
        cache: &LengthCacheCore,
    ) -> Result<Self, TokenBudgetError> {
        let params = TokenBudgetParams::from_plan(plan)?;
        if plan.tokenizer != cache.tokenizer {
            return Err(TokenBudgetError::TokenizerMismatch {
                plan: plan.tokenizer.clone(),
                cache: cache.tokenizer.clone(),
            });
        }
        let seed: u64 = plan.seed.parse().map_err(|_| TokenBudgetError::InvalidField {
            field: "seed",
            reason: plan.seed.clone(),
        })?;
        let samples: Vec<(String, u32)> = cache
            .samples
            .iter()
            .map(|(id, len)| {
                u32::try_from(*len)
                    .map(|l| (id.clone(), l))
                    .map_err(|_| TokenBudgetError::LengthOverflow { id: id.clone(), len: *len })
            })
            .collect::<Result<_, _>>()?;
        let sampler = Self::new(params, seed, &samples);
        if sampler.buckets.is_empty() {
            return Err(TokenBudgetError::AllSamplesSkipped { n: samples.len() });
        }
        Ok(sampler)
    }

    pub fn new(params: TokenBudgetParams, seed: u64, samples: &[(String, u32)]) -> Self {
        let mut buckets: Vec<(usize, Vec<(String, u32)>)> = Vec::new();
        let mut skipped = Vec::new();
        for (id, len) in samples {
            if params.bucket_spec.should_skip(*len) {
                skipped.push(id.clone());
                continue;
            }
            let bid = params.bucket_spec.bucket_id(*len);
            match buckets.iter_mut().find(|(b, _)| *b == bid) {
                Some((_, v)) => v.push((id.clone(), *len)),
                None => buckets.push((bid, vec![(id.clone(), *len)])),
            }
        }
        Self { params, seed, buckets, skipped }
    }

    /// All batches for one epoch, in emission order.
    pub fn epoch_batches(&self, epoch: u64) -> Vec<BatchSpec> {
        let mut rng = PyRandom::new(self.seed + epoch);

        // (1) Shuffle within each bucket, in first-seen bucket order.
        let mut shuffled: Vec<(usize, Vec<(String, u32)>)> = self
            .buckets
            .iter()
            .map(|(bid, samples)| (*bid, samples.clone()))
            .collect();
        for (_, samples) in shuffled.iter_mut() {
            rng.shuffle(samples);
        }

        // (2) Form batches per bucket (no RNG).
        let mut bucket_batches: Vec<(usize, Vec<BatchSpec>)> = Vec::new();
        for (bid, samples) in &shuffled {
            let batches = self.form_batches(*bid, samples);
            if !batches.is_empty() {
                bucket_batches.push((*bid, batches));
            }
        }

        // (3) Emit.
        if self.params.interleave {
            self.interleave(bucket_batches, &mut rng)
        } else {
            bucket_batches.sort_by_key(|(bid, _)| *bid);
            bucket_batches.into_iter().flat_map(|(_, b)| b).collect()
        }
    }

    fn form_batches(&self, bucket_id: usize, samples: &[(String, u32)]) -> Vec<BatchSpec> {
        let max_length = u64::from(self.params.bucket_spec.bucket_max_length(bucket_id));
        let mut max_samples = self.params.token_budget / max_length;
        if max_samples == 0 {
            max_samples = 1;
        }
        let mut batches = Vec::new();
        let mut current: Vec<(String, u32)> = Vec::new();
        let mut current_tokens = 0u64;
        for (id, len) in samples {
            let would_exceed = current_tokens + max_length > self.params.token_budget
                || current.len() as u64 >= max_samples;
            if would_exceed && !current.is_empty() {
                batches.push(self.make_spec(std::mem::take(&mut current), bucket_id, max_length));
                current_tokens = 0;
            }
            current.push((id.clone(), *len));
            current_tokens += max_length;
        }
        if !current.is_empty()
            && (!self.params.drop_last || current.len() as u64 == max_samples)
        {
            batches.push(self.make_spec(current, bucket_id, max_length));
        }
        batches
    }

    fn make_spec(&self, samples: Vec<(String, u32)>, bucket_id: usize, max_length: u64) -> BatchSpec {
        let token_count = samples.iter().map(|(_, l)| u64::from(*l)).sum();
        BatchSpec {
            sample_ids: samples.into_iter().map(|(id, _)| id).collect(),
            bucket_id,
            max_length: max_length as u32,
            token_count,
        }
    }

    fn interleave(
        &self,
        bucket_batches: Vec<(usize, Vec<BatchSpec>)>,
        rng: &mut PyRandom,
    ) -> Vec<BatchSpec> {
        let mut out = Vec::new();
        let mut positions: Vec<usize> = vec![0; bucket_batches.len()];
        // Indices into bucket_batches, initially first-seen order.
        let mut active: Vec<usize> = (0..bucket_batches.len()).collect();
        while !active.is_empty() {
            rng.shuffle(&mut active);
            let mut exhausted = Vec::new();
            for &slot in active.iter() {
                let (_, batches) = &bucket_batches[slot];
                if positions[slot] < batches.len() {
                    out.push(batches[positions[slot]].clone());
                    positions[slot] += 1;
                } else {
                    exhausted.push(slot);
                }
            }
            active.retain(|s| !exhausted.contains(s));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples(n: usize) -> Vec<(String, u32)> {
        (0..n).map(|i| (format!("s{i:03}"), ((i * 37) % 300 + 20) as u32)).collect()
    }

    #[test]
    fn bucket_spec_matches_chuk_mlx_semantics() {
        let spec = BucketSpec::default();
        assert_eq!(spec.bucket_id(1), 0);
        assert_eq!(spec.bucket_id(128), 0);
        assert_eq!(spec.bucket_id(129), 1);
        assert_eq!(spec.bucket_id(1025), 4);
        assert_eq!(spec.bucket_max_length(4), 2048);
        assert!(spec.should_skip(0));
        assert!(spec.should_skip(2049));
        assert!(!spec.should_skip(2048));
        assert!(BucketSpec { edges: vec![10, 10], overflow_max: 20, min_length: 1 }
            .validate()
            .is_err());
        assert!(BucketSpec { edges: vec![10, 20], overflow_max: 20, min_length: 1 }
            .validate()
            .is_err());
    }

    #[test]
    fn params_parse_defaults_and_rejects() {
        let p = TokenBudgetParams::from_value(&serde_json::json!({})).unwrap();
        assert_eq!(p.token_budget, 4096);
        assert_eq!(p.bucket_spec, BucketSpec::default());
        assert!(!p.drop_last);
        assert!(p.interleave);
        assert!(TokenBudgetParams::from_value(&serde_json::json!({"token_budget": 0})).is_err());
        assert!(TokenBudgetParams::from_value(&serde_json::json!({"drop_last": "yes"})).is_err());
        assert!(TokenBudgetParams::from_value(&serde_json::json!([])).is_err());
    }

    #[test]
    fn deterministic_and_epoch_seeded() {
        let params = TokenBudgetParams::from_value(
            &serde_json::json!({"token_budget": 512, "drop_last": true, "interleave": false}),
        )
        .unwrap();
        let s = TokenBudgetSampler::new(params, 42, &samples(30));
        let e0a = s.epoch_batches(0);
        let e0b = s.epoch_batches(0);
        assert_eq!(e0a, e0b, "pure in (seed, epoch)");
        assert_ne!(e0a, s.epoch_batches(1), "epochs reshuffle");
    }

    #[test]
    fn drop_last_drops_partials_unless_exactly_full() {
        // 29 samples → bucket 1 (max 256, budget 512 → 2/batch) gets 11
        // samples: 5 full batches + a partial of 1, kept only without
        // drop_last (chuk-mlx: dropped unless exactly full).
        let mk = |drop_last| {
            TokenBudgetSampler::new(
                TokenBudgetParams::from_value(&serde_json::json!({
                    "token_budget": 512, "drop_last": drop_last, "interleave": false
                }))
                .unwrap(),
                42,
                &samples(29),
            )
        };
        let kept: Vec<_> =
            mk(false).epoch_batches(0).into_iter().filter(|b| b.bucket_id == 1).collect();
        let dropped: Vec<_> =
            mk(true).epoch_batches(0).into_iter().filter(|b| b.bucket_id == 1).collect();
        assert_eq!(kept.len(), 6);
        assert_eq!(dropped.len(), 5);
        assert!(dropped.iter().all(|b| b.sample_ids.len() == 2));
        assert_eq!(kept.iter().map(|b| b.sample_ids.len()).sum::<usize>(), 11);
    }

    #[test]
    fn from_plan_and_cache_joins_and_refuses() {
        use chuk_datasets_core::{LengthCacheCore, PlanParams, PLAN_PARAMS_SCHEMA};
        let tok = hex::encode([9u8; 32]);
        let plan = PlanParams {
            schema: PLAN_PARAMS_SCHEMA.into(),
            dataset: hex::encode([1u8; 32]),
            tokenizer: tok.clone(),
            algorithm: TOKEN_BUDGET_ALGORITHM_ID.into(),
            seed: "42".into(),
            params: serde_json::json!({ "token_budget": 512 }),
        };
        let cache = LengthCacheCore::new(tok.clone(), vec![("a".into(), 30), ("b".into(), 200)]);
        let s = TokenBudgetSampler::from_plan_and_cache(&plan, &cache).unwrap();
        assert_eq!(s.epoch_batches(0).iter().map(|b| b.sample_ids.len()).sum::<usize>(), 2);

        // Tokenizer mismatch refuses.
        let other = LengthCacheCore::new(hex::encode([8u8; 32]), vec![("a".into(), 30)]);
        assert!(matches!(
            TokenBudgetSampler::from_plan_and_cache(&plan, &other),
            Err(TokenBudgetError::TokenizerMismatch { .. })
        ));
        // All-skipped cache refuses.
        let tiny = LengthCacheCore::new(tok.clone(), vec![("a".into(), 999_999)]);
        assert!(matches!(
            TokenBudgetSampler::from_plan_and_cache(&plan, &tiny),
            Err(TokenBudgetError::AllSamplesSkipped { .. })
        ));
        // Length overflow refuses.
        let huge = LengthCacheCore::new(tok, vec![("a".into(), u64::from(u32::MAX) + 1)]);
        assert!(matches!(
            TokenBudgetSampler::from_plan_and_cache(&plan, &huge),
            Err(TokenBudgetError::LengthOverflow { .. })
        ));
    }

    #[test]
    fn skips_out_of_range_lengths() {
        let params = TokenBudgetParams::from_value(&serde_json::json!({"min_length": 50})).unwrap();
        let s = TokenBudgetSampler::new(
            params,
            42,
            &[("tiny".into(), 10), ("ok".into(), 100), ("huge".into(), 9999)],
        );
        assert_eq!(s.skipped, vec!["tiny".to_string(), "huge".to_string()]);
    }
}
