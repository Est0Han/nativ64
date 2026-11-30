//! A small non-cryptographic hasher (the multiply-and-rotate of rustc's FxHash) for the maps
//! the replay and the shader translation hit per command or per value: the standard SipHash
//! costs several times more on a `u32` or a pair of integers, and none of these keys comes
//! from an untrusted party that could aim at collisions.

use std::hash::{BuildHasherDefault, Hasher};

const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

/// The hasher state: one word.
#[derive(Default, Clone, Copy)]
pub struct FxHasher {
    hash: u64,
}

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(SEED);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for w in words {
            self.add(u64::from_le_bytes(*w));
        }
        if !rest.is_empty() {
            let mut last = [0u8; 8];
            last[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(last) ^ ((rest.len() as u64) << 56));
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        // hashbrown takes the top 7 bits as tag and the low bits as index: fold the well mixed
        // high half down
        self.hash ^ (self.hash >> 32)
    }
}

pub type FxBuild = BuildHasherDefault<FxHasher>;
/// A `HashMap` with the fast hasher: build it with `default()`.
pub type HashMap<K, V> = std::collections::HashMap<K, V, FxBuild>;
/// A `HashSet` with the fast hasher: build it with `default()`.
pub type HashSet<K> = std::collections::HashSet<K, FxBuild>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::{BuildHasher, Hash};

    fn h<T: Hash>(v: T) -> u64 {
        FxBuild::default().hash_one(v)
    }

    #[test]
    fn equal_keys_hash_equal_and_neighbours_differ() {
        assert_eq!(h(7u32), h(7u32));
        assert_ne!(h(7u32), h(8u32));
        assert_ne!(h((1usize, 2usize)), h((2usize, 1usize)));
        assert_ne!(h(&b"ab"[..]), h(&b"ab\0"[..]));
    }

    #[test]
    fn sequential_keys_spread_over_low_bits() {
        let mut seen = std::collections::HashSet::new();
        for i in 0..1024u32 {
            seen.insert(h(i) & 1023);
        }
        assert!(seen.len() > 500, "{}", seen.len());
    }

    #[test]
    fn map_and_set_work() {
        let mut m: HashMap<u32, u32> = HashMap::default();
        for i in 0..1000 {
            m.insert(i, i * 2);
        }
        assert_eq!(m[&999], 1998);
        let s: HashSet<(usize, usize)> = [(1, 2), (1, 2), (3, 4)].into_iter().collect();
        assert_eq!(s.len(), 2);
    }
}
