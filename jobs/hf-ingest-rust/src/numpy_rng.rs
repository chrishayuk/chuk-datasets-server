//! A from-scratch, bit-for-bit port of NumPy's `default_rng` stack --
//! `SeedSequence` entropy mixing, the PCG64 bit generator (XSL-RR output),
//! `Generator.integers()`'s bounded-Lemire draw, and `Generator.shuffle()`'s
//! masked-rejection draw (`random_interval` -- a *different*, simpler
//! algorithm than the Lemire path `integers()` uses; the two are not
//! interchangeable, confirmed by their outputs diverging until each is
//! ported correctly).
//!
//! Every constant and algorithm step here was pulled from NumPy's actual
//! source (`numpy/random/bit_generator.pyx`, `_pcg64.pyx`,
//! `src/pcg64/pcg64.{c,h}`, `src/distributions/distributions.c`) and then
//! independently verified against a real `numpy==2.4.6` installation
//! (`jobs/hf-ingest/.venv`) -- not just trusted from the source reading.
//! The golden vectors in the tests below are exact output captured from
//! that installation for `np.random.default_rng(42)`.

const MASK32: u64 = 0xFFFF_FFFF;
const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

const PCG_MULT: u128 = (2549297995355413924u128 << 64) | 4865540595714422341u128;

fn hashmix(mut value: u32, hash_const: &mut u32) -> u32 {
    value ^= *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^= value >> XSHIFT;
    value
}

fn mix(x: u32, y: u32) -> u32 {
    let mut result = (MIX_MULT_L.wrapping_mul(x)).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^= result >> XSHIFT;
    result
}

/// SeedSequence.generate_state(pool_size=4, n_words) for a single-u32-word
/// entropy input (i.e. `SeedSequence(seed)` for a plain integer seed that
/// fits in 32 bits, no spawn_key -- the only case this job needs).
fn seed_sequence_generate_state(seed: u32, n_words: usize) -> Vec<u32> {
    let pool_size = 4usize;
    let entropy = [seed];
    let mut mixer = vec![0u32; pool_size];
    let mut hash_const = INIT_A;
    for (i, m) in mixer.iter_mut().enumerate() {
        let e = if i < entropy.len() { entropy[i] } else { 0 };
        *m = hashmix(e, &mut hash_const);
    }
    for i_src in 0..pool_size {
        for i_dst in 0..pool_size {
            if i_src != i_dst {
                let hm = hashmix(mixer[i_src], &mut hash_const);
                mixer[i_dst] = mix(mixer[i_dst], hm);
            }
        }
    }
    // entropy.len() <= pool_size here (always exactly 1), so phase 3 (extra
    // entropy beyond pool_size) never runs for this job's seeds -- omitted.

    let mut hc = INIT_B;
    let mut out = Vec::with_capacity(n_words);
    let mut src = 0usize;
    for _ in 0..n_words {
        let mut val = mixer[src];
        val ^= hc;
        hc = hc.wrapping_mul(MULT_B);
        val = val.wrapping_mul(hc);
        val ^= val >> XSHIFT;
        out.push(val);
        src = (src + 1) % pool_size;
    }
    out
}

pub struct Pcg64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl Pcg64 {
    pub fn new(seed: u32) -> Self {
        let words32 = seed_sequence_generate_state(seed, 8);
        let w: Vec<u64> = (0..4)
            .map(|i| (words32[2 * i] as u64) | ((words32[2 * i + 1] as u64) << 32))
            .collect();
        let initstate = ((w[0] as u128) << 64) | (w[1] as u128);
        let initseq = ((w[2] as u128) << 64) | (w[3] as u128);
        let inc = (initseq << 1) | 1;
        let mut pcg = Pcg64 { state: 0, inc, has_uint32: false, uinteger: 0 };
        pcg.advance();
        pcg.state = pcg.state.wrapping_add(initstate);
        pcg.advance();
        pcg
    }

    fn advance(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.advance();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        let xored = hi ^ lo;
        let rot = (hi >> 58) & 63;
        xored.rotate_right(rot as u32)
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        (next & 0xFFFF_FFFF) as u32
    }

    /// `buffered_bounded_lemire_uint32` -- the path `Generator.integers()`
    /// takes for ranges that fit in 32 bits (our buffer_size=10000 case).
    fn bounded_lemire_u32(&mut self, rng: u32) -> u32 {
        let rng_excl = rng as u64 + 1;
        let mut m = self.next_u32() as u64 * rng_excl;
        let mut leftover = m & MASK32;
        if leftover < rng_excl {
            let threshold = (MASK32 - rng as u64) % rng_excl;
            while leftover < threshold {
                m = self.next_u32() as u64 * rng_excl;
                leftover = m & MASK32;
            }
        }
        (m >> 32) as u32
    }

    /// `Generator.integers(0, high, size=n)` -- the exact draw sequence
    /// `_iter_random_indices` uses for shuffle-buffer index picks.
    pub fn integers(&mut self, high: u32, n: usize) -> Vec<u32> {
        (0..n).map(|_| self.bounded_lemire_u32(high - 1)).collect()
    }

    /// `random_interval` -- masked rejection, NOT Lemire. This is what
    /// `Generator.shuffle()` actually uses (confirmed empirically; an
    /// earlier attempt using the Lemire path for shuffle did not match).
    // Unused by this job's actual pipeline (token budgets are reached while
    // still in the buffer's steady-state fill-and-swap phase, so the tail
    // `rng.shuffle(mem_buffer)` branch of BufferShuffledExamplesIterable
    // never runs -- see dump_phase in main.rs) but kept, tested, and public
    // for completeness and because a source stream that exhausts before the
    // token budget would need it.
    #[allow(dead_code)]
    fn random_interval(&mut self, max: u32) -> u32 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        loop {
            let value = self.next_u32() & mask;
            if value <= max {
                return value;
            }
        }
    }

    /// `Generator.shuffle()` on a 1-D sequence (Fisher-Yates via
    /// `random_interval`).
    #[allow(dead_code)]
    pub fn shuffle<T>(&mut self, arr: &mut [T]) {
        let n = arr.len();
        for i in (1..n).rev() {
            let j = self.random_interval(i as u32) as usize;
            arr.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Captured from a real numpy==2.4.6 `np.random.default_rng(42)`:
    // `rng.integers(0, 10000, size=20)` followed by `rng.shuffle(list(range(30)))`
    // on the *same* generator (continuous stream) -- both algorithms in
    // sequence, matching how ingest_tinystories.py's dump_phase actually
    // interleaves buffer-fill draws (Lemire) then a tail shuffle (masked
    // rejection) on the same rng.
    const EXPECTED_INTEGERS: [u32; 20] = [
        892, 7739, 6545, 4388, 4330, 8585, 859, 6973, 2014, 941, 5264, 9756, 7357, 7611, 7174,
        7860, 5132, 1281, 8397, 4503,
    ];
    const EXPECTED_SHUFFLE: [u32; 30] = [
        20, 19, 25, 28, 1, 4, 8, 23, 7, 29, 16, 5, 24, 12, 0, 14, 18, 27, 21, 2, 10, 3, 13, 22,
        17, 26, 6, 15, 11, 9,
    ];

    #[test]
    fn pcg64_seed_state_matches_numpy() {
        // rng.bit_generator.state for np.random.default_rng(42), pre-draw.
        let pcg = Pcg64::new(42);
        assert_eq!(pcg.state, 274674114334540486603088602300644985544u128);
        assert_eq!(pcg.inc, 332724090758049132448979897138935081983u128);
    }

    #[test]
    fn integers_matches_numpy() {
        let mut pcg = Pcg64::new(42);
        let got = pcg.integers(10000, 20);
        assert_eq!(got, EXPECTED_INTEGERS);
    }

    #[test]
    fn shuffle_matches_numpy_after_integers() {
        // Continuation of the SAME stream position integers() left at --
        // this is the exact interleaving dump_phase relies on.
        let mut pcg = Pcg64::new(42);
        let _ = pcg.integers(10000, 20);
        let mut arr: Vec<u32> = (0..30).collect();
        pcg.shuffle(&mut arr);
        assert_eq!(arr, EXPECTED_SHUFFLE);
    }
}
