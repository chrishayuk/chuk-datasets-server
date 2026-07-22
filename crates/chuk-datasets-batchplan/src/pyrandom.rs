//! CPython-compatible `random.Random`: MT19937 seeded via `init_by_array`
//! exactly as CPython's `_randommodule.c`, with `getrandbits`, `_randbelow`
//! (rejection sampling), and `shuffle` reproducing `Lib/random.py` bit-for-bit.
//!
//! FROZEN: `chuk-mlx-token-budget@1.0.0` batch order is defined in terms of
//! this RNG (chuk-mlx uses `random.Random(seed + epoch)`). Golden vectors
//! below were generated with CPython; a mismatch here is a broken build,
//! never something to "fix" by updating the vectors.

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_B0DF;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7FFF_FFFF;

pub struct PyRandom {
    mt: [u32; N],
    index: usize,
}

impl PyRandom {
    /// `random.Random(seed)` for a non-negative integer seed.
    pub fn new(seed: u64) -> Self {
        // CPython: key = abs(seed) as little-endian 32-bit words (>= 1 word).
        let key: Vec<u32> = if seed == 0 {
            vec![0]
        } else if seed <= u64::from(u32::MAX) {
            vec![seed as u32]
        } else {
            vec![seed as u32, (seed >> 32) as u32]
        };
        let mut rng = Self { mt: [0; N], index: N };
        rng.init_by_array(&key);
        rng
    }

    fn init_genrand(&mut self, s: u32) {
        self.mt[0] = s;
        for i in 1..N {
            self.mt[i] = 1_812_433_253u32
                .wrapping_mul(self.mt[i - 1] ^ (self.mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        self.index = N;
    }

    fn init_by_array(&mut self, key: &[u32]) {
        self.init_genrand(19_650_218);
        let (mut i, mut j) = (1usize, 0usize);
        let mut k = N.max(key.len());
        while k > 0 {
            self.mt[i] = (self.mt[i]
                ^ (self.mt[i - 1] ^ (self.mt[i - 1] >> 30)).wrapping_mul(1_664_525))
            .wrapping_add(key[j])
            .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
            k -= 1;
        }
        let mut k = N - 1;
        while k > 0 {
            self.mt[i] = (self.mt[i]
                ^ (self.mt[i - 1] ^ (self.mt[i - 1] >> 30)).wrapping_mul(1_566_083_941))
            .wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            k -= 1;
        }
        self.mt[0] = 0x8000_0000;
    }

    pub fn genrand_u32(&mut self) -> u32 {
        if self.index >= N {
            for i in 0..N {
                let y = (self.mt[i] & UPPER_MASK) | (self.mt[(i + 1) % N] & LOWER_MASK);
                let mut next = self.mt[(i + M) % N] ^ (y >> 1);
                if y & 1 != 0 {
                    next ^= MATRIX_A;
                }
                self.mt[i] = next;
            }
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^= y >> 18;
        y
    }

    /// `getrandbits(k)` for 1 ≤ k ≤ 64 (CPython fills 32-bit words low-first).
    pub fn getrandbits(&mut self, k: u32) -> u64 {
        assert!((1..=64).contains(&k), "getrandbits supports 1..=64 bits here");
        if k <= 32 {
            u64::from(self.genrand_u32() >> (32 - k))
        } else {
            let lo = u64::from(self.genrand_u32());
            let hi = u64::from(self.genrand_u32() >> (64 - k));
            lo | (hi << 32)
        }
    }

    /// CPython `Random._randbelow_with_getrandbits`.
    pub fn randbelow(&mut self, n: u64) -> u64 {
        debug_assert!(n > 0);
        let k = 64 - n.leading_zeros();
        let mut r = self.getrandbits(k);
        while r >= n {
            r = self.getrandbits(k);
        }
        r
    }

    /// CPython `random.shuffle`: Fisher–Yates, top-down, `_randbelow(i+1)`.
    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            let j = self.randbelow(i as u64 + 1) as usize;
            x.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // All expected values generated with CPython 3.x `random`.

    #[test]
    fn raw_stream_matches_cpython_seed_42() {
        let mut r = PyRandom::new(42);
        let got: Vec<u32> = (0..5).map(|_| r.genrand_u32()).collect();
        assert_eq!(got, vec![2746317213, 478163327, 107420369, 3184935163, 1181241943]);
    }

    #[test]
    fn getrandbits_matches_cpython_seed_7() {
        for (k, want) in [(1u32, 0u64), (3, 2), (16, 21222), (31, 695425564), (32, 1390851128)] {
            let mut r = PyRandom::new(7);
            assert_eq!(r.getrandbits(k), want, "k={k}");
        }
    }

    #[test]
    fn shuffle_matches_cpython() {
        // random.Random(42): shuffle(range(10)) then shuffle(range(7)) on the
        // SAME rng — exercises state continuity across shuffles.
        let mut r = PyRandom::new(42);
        let mut x: Vec<u64> = (0..10).collect();
        r.shuffle(&mut x);
        assert_eq!(x, vec![7, 3, 2, 8, 5, 6, 9, 4, 0, 1]);
        let mut y: Vec<u64> = (0..7).collect();
        r.shuffle(&mut y);
        assert_eq!(y, vec![1, 2, 5, 6, 0, 3, 4]);

        let mut r = PyRandom::new(43);
        let mut x: Vec<u64> = (0..10).collect();
        r.shuffle(&mut x);
        assert_eq!(x, vec![8, 1, 5, 6, 9, 7, 3, 2, 4, 0]);
    }

    #[test]
    fn multiword_seed_matches_cpython() {
        // random.Random(2**40 + 5): the seed key spans two 32-bit words.
        let mut r = PyRandom::new((1u64 << 40) + 5);
        let mut x: Vec<u64> = (0..12).collect();
        r.shuffle(&mut x);
        assert_eq!(x, vec![3, 5, 2, 9, 6, 7, 1, 10, 0, 4, 11, 8]);
    }
}
