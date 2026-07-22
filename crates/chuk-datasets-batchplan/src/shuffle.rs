//! `shuffle-shard-pack@1.0.0` (spec §4.3).
//!
//! FROZEN semantics:
//! - The dataset is `n_sequences` fixed-length sequences (u32 symbols,
//!   `seq_len` tokens each), derived from the manifest: total bytes / 4 /
//!   seq_len, floor.
//! - Epoch `e`'s order is a Fisher–Yates shuffle of `[0, n_sequences)` driven
//!   by the splitmix64 stream for `(seed, e)` — high-to-low, `j = bounded(i+1)`.
//! - The batch stream is the concatenation of epoch orders; each epoch yields
//!   `floor(n_sequences / batch_size)` full batches, remainder dropped.
//! - The stream is unbounded (epochs advance forever): run extent is a
//!   truncation, never part of identity — prefix-compatibility by construction.
//! - Packing policy `none` only in v1: sequences are pre-packed at tokenize
//!   time. `greedy-pack` arrives with the doc-span shard format (PIN-3).

use chuk_datasets_core::{ManifestCore, PlanParams};

use crate::rng::Stream;

pub const ALGORITHM_ID: &str = "shuffle-shard-pack@1.0.0";

/// u32 symbols: the token width every stream in the rig uses (the u32 lesson).
pub const BYTES_PER_TOKEN: u64 = 4;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum PlanError {
    #[error("algorithm mismatch: this crate implements {ALGORITHM_ID}, plan says {0}")]
    AlgorithmMismatch(String),
    #[error("packing policy '{0}' is not supported by {ALGORITHM_ID} v1 (only 'none')")]
    UnsupportedPacking(String),
    #[error("invalid plan field {field}: {reason}")]
    InvalidField { field: &'static str, reason: String },
    #[error("dataset too small: {n_sequences} sequences < batch_size {batch_size}")]
    TooSmall { n_sequences: u64, batch_size: u64 },
}

/// A fully-resolved plan: everything needed to enumerate batches.
#[derive(Debug, Clone, PartialEq)]
pub struct ShuffleShardPack {
    pub n_sequences: u64,
    pub batch_size: u64,
    pub seed: u64,
}

impl ShuffleShardPack {
    /// Build from plan params + the manifest core of the tokenized dataset
    /// the plan binds. Algorithm knobs live in `params.params`:
    /// `{ seq_len, batch_size, packing: "none" }`. Fails closed on anything
    /// this version doesn't define.
    pub fn from_params(params: &PlanParams, manifest: &ManifestCore) -> Result<Self, PlanError> {
        if params.algorithm != ALGORITHM_ID {
            return Err(PlanError::AlgorithmMismatch(params.algorithm.clone()));
        }
        let obj = params.params.as_object().ok_or(PlanError::InvalidField {
            field: "params",
            reason: "must be an object".into(),
        })?;
        let packing = obj.get("packing").and_then(|v| v.as_str()).unwrap_or("none");
        if packing != "none" {
            return Err(PlanError::UnsupportedPacking(packing.to_string()));
        }
        let get_u64 = |field: &'static str| -> Result<u64, PlanError> {
            obj.get(field).and_then(|v| v.as_u64()).ok_or(PlanError::InvalidField {
                field,
                reason: "required non-negative integer".into(),
            })
        };
        let seq_len = get_u64("seq_len")?;
        let batch_size = get_u64("batch_size")?;
        let seed: u64 = params
            .seed
            .parse()
            .map_err(|_| PlanError::InvalidField { field: "seed", reason: params.seed.clone() })?;
        let total_bytes: u64 = manifest
            .shards
            .iter()
            .map(|s| {
                s.size.parse::<u64>().map_err(|_| PlanError::InvalidField {
                    field: "manifest.shards[].size",
                    reason: s.size.clone(),
                })
            })
            .sum::<Result<u64, _>>()?;
        if seq_len == 0 || batch_size == 0 {
            return Err(PlanError::InvalidField {
                field: "seq_len/batch_size",
                reason: "must be > 0".into(),
            });
        }
        let n_sequences = total_bytes / BYTES_PER_TOKEN / seq_len;
        if n_sequences < batch_size {
            return Err(PlanError::TooSmall { n_sequences, batch_size });
        }
        Ok(Self { n_sequences, batch_size, seed })
    }

    pub fn batches_per_epoch(&self) -> u64 {
        self.n_sequences / self.batch_size
    }

    /// Epoch `e`'s full permutation of `[0, n_sequences)`. FROZEN.
    pub fn epoch_order(&self, epoch: u64) -> Vec<u64> {
        let n = self.n_sequences;
        let mut order: Vec<u64> = (0..n).collect();
        let mut stream = Stream::for_epoch(self.seed, epoch);
        for i in (1..n).rev() {
            let j = stream.bounded(i + 1);
            order.swap(i as usize, j as usize);
        }
        order
    }

    /// Global batch `index` (0-based, unbounded) → sequence ids.
    pub fn batch(&self, index: u64) -> Vec<u64> {
        let bpe = self.batches_per_epoch();
        let epoch = index / bpe;
        let offset = ((index % bpe) * self.batch_size) as usize;
        let order = self.epoch_order(epoch);
        order[offset..offset + self.batch_size as usize].to_vec()
    }

    /// Iterate batches from 0. Caches one epoch's permutation at a time.
    pub fn iter(&self) -> BatchIter<'_> {
        BatchIter { plan: self, next_index: 0, cached_epoch: None }
    }
}

pub struct BatchIter<'a> {
    plan: &'a ShuffleShardPack,
    next_index: u64,
    cached_epoch: Option<(u64, Vec<u64>)>,
}

impl Iterator for BatchIter<'_> {
    type Item = Vec<u64>;

    fn next(&mut self) -> Option<Self::Item> {
        let bpe = self.plan.batches_per_epoch();
        let epoch = self.next_index / bpe;
        if self.cached_epoch.as_ref().map(|(e, _)| *e) != Some(epoch) {
            self.cached_epoch = Some((epoch, self.plan.epoch_order(epoch)));
        }
        let (_, order) = self.cached_epoch.as_ref().unwrap();
        let offset = ((self.next_index % bpe) * self.plan.batch_size) as usize;
        let batch = order[offset..offset + self.plan.batch_size as usize].to_vec();
        self.next_index += 1;
        Some(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chuk_datasets_core::{ShardEntry, PLAN_PARAMS_SCHEMA};

    fn params(seed: &str, seq_len: u32, batch_size: u32) -> PlanParams {
        PlanParams {
            schema: PLAN_PARAMS_SCHEMA.into(),
            dataset: hex::encode([1u8; 32]),
            tokenizer: hex::encode([2u8; 32]),
            algorithm: ALGORITHM_ID.into(),
            seed: seed.into(),
            params: serde_json::json!({
                "seq_len": seq_len, "batch_size": batch_size, "packing": "none"
            }),
        }
    }

    fn manifest(total_tokens: u64) -> ManifestCore {
        ManifestCore::new(vec![ShardEntry {
            sha256: hex::encode([3u8; 32]),
            size: (total_tokens * BYTES_PER_TOKEN).to_string(),
            offset: "0".into(),
        }])
    }

    #[test]
    fn derives_geometry_from_manifest() {
        // 1000 tokens, seq_len 10 → 100 sequences; batch 8 → 12 batches/epoch.
        let p = ShuffleShardPack::from_params(&params("0", 10, 8), &manifest(1000)).unwrap();
        assert_eq!(p.n_sequences, 100);
        assert_eq!(p.batches_per_epoch(), 12);
    }

    #[test]
    fn refuses_what_v1_does_not_define() {
        let mut bad = params("0", 10, 8);
        bad.algorithm = "shuffle-shard-pack@2.0.0".into();
        assert!(matches!(
            ShuffleShardPack::from_params(&bad, &manifest(1000)),
            Err(PlanError::AlgorithmMismatch(_))
        ));
        let mut bad = params("0", 10, 8);
        bad.params["packing"] = serde_json::json!("greedy-pack");
        assert!(matches!(
            ShuffleShardPack::from_params(&bad, &manifest(1000)),
            Err(PlanError::UnsupportedPacking(_))
        ));
        assert!(matches!(
            ShuffleShardPack::from_params(&params("0", 10, 8), &manifest(50)),
            Err(PlanError::TooSmall { .. })
        ));
    }

    #[test]
    fn epoch_order_is_a_permutation_and_seed_epoch_pure() {
        let p = ShuffleShardPack { n_sequences: 100, batch_size: 8, seed: 42 };
        let e0 = p.epoch_order(0);
        let mut sorted = e0.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..100).collect::<Vec<_>>());
        assert_eq!(e0, p.epoch_order(0), "pure in (seed, epoch)");
        assert_ne!(e0, p.epoch_order(1), "epochs reshuffle");
        let q = ShuffleShardPack { seed: 43, ..p.clone() };
        assert_ne!(e0, q.epoch_order(0), "seed changes order");
    }

    #[test]
    fn batch_matches_iter_and_crosses_epochs() {
        let p = ShuffleShardPack { n_sequences: 20, batch_size: 8, seed: 7 };
        // 2 batches/epoch (4 dropped per epoch).
        assert_eq!(p.batches_per_epoch(), 2);
        let from_iter: Vec<Vec<u64>> = p.iter().take(5).collect();
        for (i, b) in from_iter.iter().enumerate() {
            assert_eq!(*b, p.batch(i as u64), "batch {i}");
            assert_eq!(b.len(), 8);
        }
        // Batch 2 is epoch 1's first batch — different order than epoch 0's.
        assert_ne!(from_iter[0], from_iter[2]);
    }

    #[test]
    fn prefix_compatibility_by_construction() {
        // "Two plans identical except budget share every prefix batch" — here
        // budget isn't even an input; assert the stream is stable under
        // re-enumeration to different depths.
        let p = ShuffleShardPack { n_sequences: 64, batch_size: 8, seed: 9 };
        let short: Vec<Vec<u64>> = p.iter().take(3).collect();
        let long: Vec<Vec<u64>> = p.iter().take(10).collect();
        assert_eq!(short[..], long[..3]);
    }

    #[test]
    fn frozen_known_answer() {
        // Golden vector: any change to the RNG, shuffle, or batching breaks
        // this — that is the point. Do not update casually; a change here is
        // a new algorithm version.
        let p = ShuffleShardPack { n_sequences: 10, batch_size: 4, seed: 0 };
        assert_eq!(p.batch(0), vec![1, 7, 6, 2]);
        assert_eq!(p.batch(1), vec![0, 9, 8, 4]);
    }
}
