//! Determinism-proof probe: materialize a plan and print one sha256 over the
//! entire multi-epoch batch stream. The proof harness (scripts/
//! prove_determinism.sh) runs this many times across fresh OS processes,
//! perturbed environments, and opt levels, then counts unique hashes — the
//! Thinking-Machines "N identical requests → how many unique outputs" test
//! applied to the plan layer. Expected unique count: 1.
//!
//! Usage: plan_hash <algorithm> <seed> <epochs> <n_samples> [interleave] [drop_last]
//!   algorithm: token-budget | shuffle
//!
//! Sample lengths are derived from a fixed formula (same as the test suites),
//! so the only inputs are the CLI args — no files, no environment.

use chuk_datasets_batchplan::{
    ShuffleShardPack, TokenBudgetParams, TokenBudgetSampler,
};
use sha2::{Digest, Sha256};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: plan_hash <token-budget|shuffle> <seed> <epochs> <n_samples> [interleave] [drop_last]");
        std::process::exit(2);
    }
    let algorithm = args[1].as_str();
    let seed: u64 = args[2].parse().expect("seed");
    let epochs: u64 = args[3].parse().expect("epochs");
    let n_samples: usize = args[4].parse().expect("n_samples");
    let interleave = args.get(5).map(|s| s == "true").unwrap_or(true);
    let drop_last = args.get(6).map(|s| s == "true").unwrap_or(false);

    let mut hasher = Sha256::new();
    match algorithm {
        "token-budget" => {
            let samples: Vec<(String, u32)> = (0..n_samples)
                .map(|i| (format!("s{i:05}"), ((i * 37) % 300 + 20) as u32))
                .collect();
            let params = TokenBudgetParams::from_value(&serde_json::json!({
                "token_budget": 512, "interleave": interleave, "drop_last": drop_last
            }))
            .expect("params");
            let sampler = TokenBudgetSampler::new(params, seed, &samples);
            for epoch in 0..epochs {
                for batch in sampler.epoch_batches(epoch) {
                    hasher.update(batch.bucket_id.to_le_bytes());
                    hasher.update((batch.sample_ids.len() as u64).to_le_bytes());
                    for id in &batch.sample_ids {
                        hasher.update(id.as_bytes());
                        hasher.update([0u8]);
                    }
                }
            }
        }
        "shuffle" => {
            let plan = ShuffleShardPack { n_sequences: n_samples as u64, batch_size: 8, seed };
            let n_batches = epochs * plan.batches_per_epoch();
            for batch in plan.iter().take(n_batches as usize) {
                for seq in batch {
                    hasher.update(seq.to_le_bytes());
                }
            }
        }
        other => {
            eprintln!("unknown algorithm {other}");
            std::process::exit(2);
        }
    }
    println!("{}", hex::encode(hasher.finalize()));
}
