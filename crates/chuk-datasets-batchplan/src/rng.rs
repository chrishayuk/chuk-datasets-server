//! The deterministic RNG of `shuffle-shard-pack@1.0.0`.
//!
//! FROZEN: this exact construction is part of the algorithm's identity. Any
//! other implementation (Python trainer binding, future loaders) must
//! reproduce these bit-for-bit or fail the materialize-and-compare gate.
//!
//! - `splitmix64` is the reference constant set from Steele et al. /
//!   xorshift.di.unimi.it.
//! - The per-epoch stream seed is `splitmix64(splitmix64(seed) ^ epoch)`,
//!   making epoch order a pure function of `(seed, epoch)` (spec §4.3).
//! - Bounded draws use plain modulo. The bias (< n/2^64) is deliberate: it is
//!   deterministic, negligible at catalog scale, and trivial to reproduce in
//!   any language — reproducibility beats statistical purity here.

pub const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline]
pub fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(GOLDEN_GAMMA);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The stream seed for one epoch of one plan.
pub fn epoch_stream_seed(seed: u64, epoch: u64) -> u64 {
    let mut s = seed;
    let mixed = splitmix64_next(&mut s);
    let mut e = mixed ^ epoch;
    splitmix64_next(&mut e)
}

/// A splitmix64 stream.
pub struct Stream {
    state: u64,
}

impl Stream {
    pub fn for_epoch(seed: u64, epoch: u64) -> Self {
        Self { state: epoch_stream_seed(seed, epoch) }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        splitmix64_next(&mut self.state)
    }

    /// Uniform-ish draw in `[0, bound)` by modulo (see module docs).
    #[inline]
    pub fn bounded(&mut self, bound: u64) -> u64 {
        debug_assert!(bound > 0);
        self.next_u64() % bound
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_reference_vector() {
        // Known-answer: seeding splitmix64 with 0 must yield this sequence
        // (reference values from the published splitmix64 implementation).
        let mut s = 0u64;
        assert_eq!(splitmix64_next(&mut s), 0xE220_A839_7B1D_CDAF);
        assert_eq!(splitmix64_next(&mut s), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(splitmix64_next(&mut s), 0x06C4_5D18_8009_454F);
    }

    #[test]
    fn epoch_streams_differ_and_are_stable() {
        let a0 = epoch_stream_seed(42, 0);
        let a1 = epoch_stream_seed(42, 1);
        let b0 = epoch_stream_seed(43, 0);
        assert_ne!(a0, a1);
        assert_ne!(a0, b0);
        // Pure function: same inputs, same stream.
        assert_eq!(a0, epoch_stream_seed(42, 0));
        let mut s1 = Stream::for_epoch(42, 0);
        let mut s2 = Stream::for_epoch(42, 0);
        for _ in 0..10 {
            assert_eq!(s1.next_u64(), s2.next_u64());
        }
    }

    #[test]
    fn bounded_stays_in_range() {
        let mut s = Stream::for_epoch(7, 0);
        for _ in 0..1000 {
            assert!(s.bounded(10) < 10);
        }
    }
}
