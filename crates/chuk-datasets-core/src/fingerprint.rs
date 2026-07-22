//! The normative batch-order fingerprint of spec §4.3 / gate G2:
//! `fingerprint_N = sha256(le32(batch_0) ‖ … ‖ le32(batch_{N−1}))` where
//! `le32(b)` is the batch's token ids as little-endian u32 in order.
//!
//! This definition is a cross-implementation comparison point with the same
//! status as plan_sha itself: any loader, any language, must reproduce it.

use sha2::{Digest, Sha256};

/// N for the standard fingerprint unless a plan explicitly overrides it.
pub const DEFAULT_FINGERPRINT_BATCHES: usize = 64;

/// Fingerprint the first `n` batches. Returns `None` if fewer than `n`
/// batches were supplied — a short fingerprint would silently compare
/// unequal streams as equal-length ones, so refuse instead.
pub fn batch_order_fingerprint<'a, I>(batches: I, n: usize) -> Option<String>
where
    I: IntoIterator<Item = &'a [u32]>,
{
    let mut hasher = Sha256::new();
    let mut seen = 0usize;
    for batch in batches.into_iter().take(n) {
        for token in batch {
            hasher.update(token.to_le_bytes());
        }
        seen += 1;
    }
    if seen < n {
        return None;
    }
    Some(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_answer() {
        // fingerprint_2 over batches [0,1] and [2,3] is the sha256 of the
        // 16 bytes 00.. 01.. 02.. 03.. (little-endian u32s).
        let batches: Vec<Vec<u32>> = vec![vec![0, 1], vec![2, 3]];
        let fp = batch_order_fingerprint(batches.iter().map(|b| b.as_slice()), 2).unwrap();
        let mut bytes = Vec::new();
        for t in [0u32, 1, 2, 3] {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        assert_eq!(fp, hex::encode(sha2::Sha256::digest(&bytes)));
    }

    #[test]
    fn order_sensitive() {
        let a: Vec<Vec<u32>> = vec![vec![1, 2], vec![3, 4]];
        let b: Vec<Vec<u32>> = vec![vec![3, 4], vec![1, 2]];
        assert_ne!(
            batch_order_fingerprint(a.iter().map(|x| x.as_slice()), 2),
            batch_order_fingerprint(b.iter().map(|x| x.as_slice()), 2),
        );
    }

    #[test]
    fn refuses_short_streams() {
        let a: Vec<Vec<u32>> = vec![vec![1]];
        assert_eq!(batch_order_fingerprint(a.iter().map(|x| x.as_slice()), 2), None);
    }
}
