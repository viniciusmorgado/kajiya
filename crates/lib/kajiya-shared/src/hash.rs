//! Integer hashes. All arithmetic wraps, like HLSL/SPIR-V integer math.
//!
//! Ported from kajiya's `hash.hlsl` (Embark Studios, MIT OR Apache-2.0).

use crate::glam::{UVec2, UVec3, UVec4, Vec3Swizzles, Vec4Swizzles};
use crate::math::frac;

pub fn hash1(mut x: u32) -> u32 {
    x = x.wrapping_add(x << 10);
    x ^= x >> 6;
    x = x.wrapping_add(x << 3);
    x ^= x >> 11;
    x = x.wrapping_add(x << 15);
    x
}

/// Returns the current state and advances it (HLSL `hash1_mut(inout h)`).
pub fn hash1_mut(h: &mut u32) -> u32 {
    let res = *h;
    *h = hash1(*h);
    res
}

pub fn hash_combine2(x: u32, y: u32) -> u32 {
    const M: u32 = 1_664_525;
    const C: u32 = 1_013_904_223;
    let mut seed = x
        .wrapping_mul(M)
        .wrapping_add(y)
        .wrapping_add(C)
        .wrapping_mul(M);
    // Tempering (Matsumoto).
    seed ^= seed >> 11;
    seed ^= (seed << 7) & 0x9d2c_5680;
    seed ^= (seed << 15) & 0xefc6_0000;
    seed ^= seed >> 18;
    seed
}

pub fn hash2(v: UVec2) -> u32 {
    hash_combine2(v.x, hash1(v.y))
}

pub fn hash3(v: UVec3) -> u32 {
    hash_combine2(v.x, hash2(v.yz()))
}

pub fn hash4(v: UVec4) -> u32 {
    hash_combine2(v.x, hash3(v.yzw()))
}

/// Jimenez 2014, "Next Generation Post Processing in Call of Duty".
pub fn interleaved_gradient_noise(px: UVec2) -> f32 {
    frac(52.982_918 * frac(0.067_110_56 * px.x as f32 + 0.005_837_15 * px.y as f32))
}

/// Maps a hash to [0, 1) through the mantissa bits.
pub fn uint_to_u01_float(h: u32) -> f32 {
    const MANTISSA_MASK: u32 = 0x007F_FFFF;
    const ONE: u32 = 0x3F80_0000;
    f32::from_bits((h & MANTISSA_MASK) | ONE) - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_wrap_instead_of_overflowing() {
        // Would panic in debug builds without wrapping arithmetic.
        let _ = hash3(UVec3::new(u32::MAX, u32::MAX, u32::MAX));
        let u = uint_to_u01_float(hash1(42));
        assert!((0.0..1.0).contains(&u));
        let _ = hash4(UVec4::MAX);
    }

    #[test]
    fn hash1_mut_returns_previous_state() {
        let mut h = 7;
        assert_eq!(hash1_mut(&mut h), 7);
        assert_eq!(h, hash1(7));
    }

    #[test]
    fn interleaved_gradient_noise_is_unit_range() {
        for i in 0..64 {
            let n = interleaved_gradient_noise(UVec2::new(i * 37, i * 11));
            assert!((0.0..1.0).contains(&n));
        }
    }
}
