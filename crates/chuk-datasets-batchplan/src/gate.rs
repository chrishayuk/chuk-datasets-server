//! The materialize-and-compare gate (spec §4.3, §5).
//!
//! A new algorithm version or new implementation materializes the index for a
//! reference `plan_params` and byte-compares against the pinned reference
//! before it may serve registered runs. The canonical materialization is the
//! batch stream's sequence ids as little-endian u64, batch-major — and
//! `plan_index_sha` is its sha256, the reference artifact's identity.
//!
//! (Distinct from the G2 `fingerprint_N`, which hashes token *contents* at
//! load time; this hashes the *index*, so it needs no dataset bytes.)

use sha2::{Digest, Sha256};

use crate::shuffle::ShuffleShardPack;

/// Canonical bytes of the first `n_batches` of the plan's index stream.
pub fn materialize_index(plan: &ShuffleShardPack, n_batches: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity((n_batches * plan.batch_size * 8) as usize);
    for batch in plan.iter().take(n_batches as usize) {
        for seq in batch {
            out.extend_from_slice(&seq.to_le_bytes());
        }
    }
    out
}

/// sha256 of the canonical materialization — the gate's comparison key.
pub fn plan_index_sha(plan: &ShuffleShardPack, n_batches: u64) -> String {
    hex::encode(Sha256::digest(materialize_index(plan, n_batches)))
}

/// Gate verdict for a candidate implementation's materialization bytes.
pub fn compare_materialization(reference: &[u8], candidate: &[u8]) -> GateVerdict {
    if reference == candidate {
        return GateVerdict::Pass;
    }
    // Spans localize the divergence (PIN-3 rationale): report the first
    // differing u64 slot rather than a bare byte offset.
    let slot = reference
        .chunks_exact(8)
        .zip(candidate.chunks_exact(8))
        .position(|(a, b)| a != b)
        .map(|p| p as u64);
    GateVerdict::Fail {
        first_divergent_slot: slot,
        reference_len: reference.len() as u64,
        candidate_len: candidate.len() as u64,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum GateVerdict {
    Pass,
    Fail {
        /// Index of the first differing u64 (sequence-id slot), if the
        /// divergence is in the common prefix; `None` means one stream is a
        /// strict prefix of the other (length mismatch only).
        first_divergent_slot: Option<u64>,
        reference_len: u64,
        candidate_len: u64,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> ShuffleShardPack {
        ShuffleShardPack { n_sequences: 32, batch_size: 8, seed: 5 }
    }

    #[test]
    fn materialization_is_stable_and_sized() {
        let p = plan();
        let a = materialize_index(&p, 6);
        let b = materialize_index(&p, 6);
        assert_eq!(a, b);
        assert_eq!(a.len(), 6 * 8 * 8);
        assert_eq!(plan_index_sha(&p, 6), plan_index_sha(&p, 6));
    }

    #[test]
    fn gate_passes_identical_and_localizes_divergence() {
        let p = plan();
        let reference = materialize_index(&p, 4);
        assert_eq!(compare_materialization(&reference, &reference), GateVerdict::Pass);

        // A different seed is a different stream: the gate fails and points
        // at the first divergent slot.
        let wrong = materialize_index(&ShuffleShardPack { seed: 6, ..p }, 4);
        match compare_materialization(&reference, &wrong) {
            GateVerdict::Fail { first_divergent_slot: Some(_), .. } => {}
            v => panic!("expected localized failure, got {v:?}"),
        }

        // Truncated candidate: strict prefix → length mismatch, no slot.
        let short = &reference[..reference.len() - 8];
        match compare_materialization(&reference, short) {
            GateVerdict::Fail { first_divergent_slot: None, reference_len, candidate_len } => {
                assert_eq!(reference_len - candidate_len, 8);
            }
            v => panic!("expected length-mismatch failure, got {v:?}"),
        }
    }
}
