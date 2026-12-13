//! Deterministic hashing, SplitMix64 PRNG, and IEEE CRC32 checksums.

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Computes a 64-bit FNV-1a hash of the input bytes.
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Computes a 64-bit FNV-1a hash with a custom domain seed.
#[inline]
pub fn fnv1a_64_seeded(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET_BASIS ^ seed;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// SplitMix64 finalizer / bijective 64-bit mixer.
#[inline]
pub fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Collision-resistant 128-bit entity key derived from an entity identifier string.
#[inline]
pub fn entity_key_128(entity_id: &str) -> u128 {
    let bytes = entity_id.as_bytes();
    let lo = mix64(fnv1a_64_seeded(0x243f_6a88_85a3_08d3, bytes));
    let hi = mix64(fnv1a_64_seeded(0x1319_8a2e_0370_7344, bytes) ^ (bytes.len() as u64));
    (u128::from(hi) << 64) | u128::from(lo)
}

/// Shard index (0..256) derived from the 128-bit entity key.
#[inline]
pub fn shard_for_key(key: u128) -> u8 {
    (key & 0xff) as u8
}

/// Deterministic uniform float in `[0.0, 1.0)` from a 64-bit seed.
#[inline]
pub fn uniform_f32(seed: u64) -> f32 {
    let bits = (mix64(seed) >> 40) as u32;
    (bits as f32) * (1.0 / 16_777_216.0)
}

/// Deterministic SplitMix64 PRNG for reproducible exploration and simulations.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / 16_777_216.0)
    }

    #[inline]
    pub fn next_usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0_u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            if (c & 1) != 0 {
                c = 0xedb8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            j += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// Computes standard IEEE 802.3 CRC32 checksum via compile-time 256-entry lookup table.
#[inline]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &byte in bytes {
        let idx = ((crc ^ u32::from(byte)) & 0xff) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_known_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn entity_key_distinct_and_deterministic() {
        let k1 = entity_key_128("user:alpha");
        let k2 = entity_key_128("user:alpha");
        let k3 = entity_key_128("user:beta");
        assert_eq!(k1, k2);
        assert_ne!(k1, k3);
    }
}
