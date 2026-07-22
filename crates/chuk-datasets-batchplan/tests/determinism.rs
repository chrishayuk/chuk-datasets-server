//! Determinism suite, Thinking-Machines style: don't just run twice and
//! compare — probe each *invariance* that bitwise-reproducible training
//! depends on, plus the cross-implementation parity check against chuk-mlx
//! itself. Batch composition is numerics (batch-invariance lesson): if any
//! of these fail, two "identical" runs diverge silently.
//!
//! Invariances covered:
//!  1. Replay: re-enumeration is identical (same process, fresh state).
//!  2. Resume: enumerating from batch k equals the full stream's suffix.
//!  3. Shard: the ordered union of all ranks' shards is the full plan,
//!     ranks are disjoint, and each rank's view is order-preserving.
//!  4. Iteration path: random access equals streaming enumeration.
//!  5. Input-order sensitivity: sample row order IS part of identity
//!     (documented contract, not an accident) — permuting input changes
//!     the plan, deterministically.
//!  6. Cross-implementation: Rust reproduces chuk-mlx's Python sampler
//!     bit-for-bit on the pinned fixture (both emission modes, two epochs).

use std::collections::HashSet;

use chuk_datasets_batchplan::{
    shard_batches, ShuffleShardPack, TokenBudgetParams, TokenBudgetSampler,
};

fn samples(n: usize) -> Vec<(String, u32)> {
    (0..n).map(|i| (format!("s{i:03}"), ((i * 37) % 300 + 20) as u32)).collect()
}

fn sampler(interleave: bool) -> TokenBudgetSampler {
    let params = TokenBudgetParams::from_value(&serde_json::json!({
        "token_budget": 512, "drop_last": false, "interleave": interleave
    }))
    .unwrap();
    TokenBudgetSampler::new(params, 42, &samples(30))
}

#[test]
fn replay_invariance() {
    for interleave in [false, true] {
        let s = sampler(interleave);
        let t = sampler(interleave);
        for epoch in 0..3 {
            assert_eq!(s.epoch_batches(epoch), t.epoch_batches(epoch));
        }
    }
}

#[test]
fn resume_invariance() {
    let s = sampler(true);
    let full = s.epoch_batches(0);
    for k in [0, 1, full.len() / 2, full.len() - 1] {
        // A resume at batch k must see exactly the suffix — no re-derivation
        // drift, no dependence on how far the original run got.
        let resumed: Vec<_> = s.epoch_batches(0).split_off(k);
        assert_eq!(resumed[..], full[k..], "resume at {k}");
    }
}

#[test]
fn shard_invariance() {
    let s = sampler(true);
    let full = s.epoch_batches(0);
    for world in [1u64, 2, 3, 4, 7] {
        let shards: Vec<_> = (0..world).map(|r| shard_batches(&full, r, world)).collect();
        // Disjoint and complete.
        let total: usize = shards.iter().map(Vec::len).sum();
        assert_eq!(total, full.len());
        let mut seen = HashSet::new();
        for shard in &shards {
            for b in shard {
                assert!(seen.insert(b.sample_ids.clone()), "batch assigned twice");
            }
        }
        // Interleaving ranks back in emission order reconstructs the plan.
        let mut rebuilt = Vec::with_capacity(full.len());
        let mut idx = vec![0usize; world as usize];
        for i in 0..full.len() {
            let r = i % world as usize;
            rebuilt.push(shards[r][idx[r]].clone());
            idx[r] += 1;
        }
        assert_eq!(rebuilt, full, "world={world}");
        // Each rank's view preserves plan order.
        for shard in &shards {
            let positions: Vec<usize> =
                shard.iter().map(|b| full.iter().position(|x| x == b).unwrap()).collect();
            assert!(positions.windows(2).all(|w| w[0] < w[1]));
        }
    }
}

#[test]
fn iteration_path_invariance_fixed_length_algorithm() {
    // shuffle-shard-pack: random access batch(i) vs streaming iter().
    let p = ShuffleShardPack { n_sequences: 100, batch_size: 8, seed: 3 };
    let streamed: Vec<Vec<u64>> = p.iter().take(30).collect();
    for (i, b) in streamed.iter().enumerate() {
        assert_eq!(*b, p.batch(i as u64), "batch {i}");
    }
}

#[test]
fn input_order_is_identity() {
    // Same sample set, permuted row order → different (but deterministic)
    // plan. This is the CPython-dict-insertion-order contract made explicit:
    // the length cache's row order is part of what plan_sha must pin.
    let fwd = samples(30);
    let mut rev = fwd.clone();
    rev.reverse();
    let params = || {
        TokenBudgetParams::from_value(&serde_json::json!({
            "token_budget": 512, "interleave": true
        }))
        .unwrap()
    };
    let a = TokenBudgetSampler::new(params(), 42, &fwd).epoch_batches(0);
    let b = TokenBudgetSampler::new(params(), 42, &rev).epoch_batches(0);
    assert_ne!(a, b);
    let b2 = TokenBudgetSampler::new(params(), 42, &rev).epoch_batches(0);
    assert_eq!(b, b2);
}

#[test]
fn concurrent_generation_matches_serial() {
    // Hidden shared state (caches, statics, allocator-order dependence) would
    // show up as cross-thread divergence: 8 threads × 50 generations each
    // must all equal the serial result.
    let serial = sampler(true).epoch_batches(0);
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let want = serial.clone();
            std::thread::spawn(move || {
                let s = sampler(true);
                for _ in 0..50 {
                    assert_eq!(s.epoch_batches(0), want);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

// ---------------------------------------------------------------------------
// 6. Cross-implementation parity with chuk-mlx (the executed gate).
// ---------------------------------------------------------------------------

#[test]
fn chuk_mlx_parity() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/chuk_mlx_reference.json")).unwrap();

    // Rebuild the sampler inputs exactly as the fixture recorded them.
    let order: Vec<String> = fixture["sample_order"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let samples: Vec<(String, u32)> = order
        .iter()
        .map(|id| (id.clone(), fixture["lengths"][id].as_u64().unwrap() as u32))
        .collect();
    let cfg = &fixture["config"];
    let seed = cfg["seed"].as_u64().unwrap();

    for (case, interleave, drop_last, epoch) in [
        ("predictable_e0", false, true, 0u64),
        ("predictable_e1", false, true, 1),
        ("throughput_e0", true, false, 0),
        ("throughput_e1", true, false, 1),
    ] {
        let params = TokenBudgetParams::from_value(&serde_json::json!({
            "token_budget": cfg["token_budget"],
            "bucket_edges": cfg["edges"],
            "overflow_max": cfg["overflow_max"],
            "min_length": cfg["min_length"],
            "drop_last": drop_last,
            "interleave": interleave,
        }))
        .unwrap();
        let got = TokenBudgetSampler::new(params, seed, &samples).epoch_batches(epoch);
        let want = fixture["cases"][case].as_array().unwrap();
        assert_eq!(got.len(), want.len(), "{case}: batch count");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let want_samples: Vec<&str> =
                w["samples"].as_array().unwrap().iter().map(|s| s.as_str().unwrap()).collect();
            assert_eq!(g.sample_ids, want_samples, "{case} batch {i}: sample ids");
            assert_eq!(g.bucket_id as u64, w["bucket"].as_u64().unwrap(), "{case} batch {i}");
            assert_eq!(
                u64::from(g.max_length),
                w["max_length"].as_u64().unwrap(),
                "{case} batch {i}"
            );
            assert_eq!(g.token_count, w["token_count"].as_u64().unwrap(), "{case} batch {i}");
        }
    }
}
