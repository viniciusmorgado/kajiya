//! Bit packing used by the G-buffer, the vertex buffer and the radiance caches.
//!
//! Ported from kajiya's `pack_unpack.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).

use crate::glam::{Vec2, Vec3, Vec4};
use crate::math::{abs_f32, sqrt_vec3, step};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

/// Quantizes `val` (clamped to `[0, 1]`) to `bit_count` bits, rounding to
/// the nearest step like the HLSL original.
pub fn pack_unorm(val: f32, bit_count: u32) -> u32 {
    let max_val = (1u32 << bit_count) - 1;
    (val.clamp(0.0, 1.0) * max_val as f32 + 0.5) as u32
}

pub fn unpack_unorm(pckd: u32, bit_count: u32) -> f32 {
    let max_val = (1u32 << bit_count) - 1;
    (pckd & max_val) as f32 / max_val as f32
}

pub fn bitfield_extract(value: u32, offset: u32, bits: u32) -> u32 {
    let mask = (1u32 << bits) - 1;
    (value >> offset) & mask
}

pub fn pack_normal_11_10_11(n: Vec3) -> f32 {
    let mut pckd = 0;
    pckd += pack_unorm(n.x * 0.5 + 0.5, 11);
    pckd += pack_unorm(n.y * 0.5 + 0.5, 10) << 11;
    pckd += pack_unorm(n.z * 0.5 + 0.5, 11) << 21;
    f32::from_bits(pckd)
}

pub fn unpack_normal_11_10_11(pckd: f32) -> Vec3 {
    unpack_normal_11_10_11_no_normalize(pckd).normalize()
}

pub fn unpack_normal_11_10_11_no_normalize(pckd: f32) -> Vec3 {
    unpack_normal_11_10_11_uint_no_normalize(pckd.to_bits())
}

pub fn unpack_normal_11_10_11_uint_no_normalize(p: u32) -> Vec3 {
    Vec3::new(
        unpack_unorm(p, 11),
        unpack_unorm(p >> 11, 10),
        unpack_unorm(p >> 21, 11),
    ) * 2.0
        - Vec3::ONE
}

pub fn pack_unit_direction_11_10_11(x: f32, y: f32, z: f32) -> u32 {
    let x = ((x.clamp(-1.0, 1.0) * 0.5 + 0.5) * ((1u32 << 11) - 1) as f32) as u32;
    let y = ((y.clamp(-1.0, 1.0) * 0.5 + 0.5) * ((1u32 << 10) - 1) as f32) as u32;
    let z = ((z.clamp(-1.0, 1.0) * 0.5 + 0.5) * ((1u32 << 11) - 1) as f32) as u32;
    (z << 21) | (y << 11) | x
}

pub fn unpack_unit_direction_11_10_11(pck: u32) -> Vec3 {
    Vec3::new(
        (pck & ((1u32 << 11) - 1)) as f32 * (2.0 / ((1u32 << 11) - 1) as f32) - 1.0,
        ((pck >> 11) & ((1u32 << 10) - 1)) as f32 * (2.0 / ((1u32 << 10) - 1) as f32) - 1.0,
        (pck >> 21) as f32 * (2.0 / ((1u32 << 11) - 1) as f32) - 1.0,
    )
}

/// sRGB-ish (square root) 8:8:8 color.
pub fn pack_color_888(color: Vec3) -> u32 {
    let color = sqrt_vec3(color.max(Vec3::ZERO));
    pack_unorm(color.x, 8) | (pack_unorm(color.y, 8) << 8) | (pack_unorm(color.z, 8) << 16)
}

pub fn unpack_color_888(p: u32) -> Vec3 {
    let color = Vec3::new(
        unpack_unorm(p, 8),
        unpack_unorm(p >> 8, 8),
        unpack_unorm(p >> 16, 8),
    );
    color * color
}

pub fn unpack_u32_to_vec4(v: u32) -> Vec4 {
    Vec4::new(
        (v & 0xFF) as f32 / 255.0,
        ((v >> 8) & 0xFF) as f32 / 255.0,
        ((v >> 16) & 0xFF) as f32 / 255.0,
        ((v >> 24) & 0xFF) as f32 / 255.0,
    )
}

/// Wraps the lower hemisphere of an octahedral encoding.
pub fn octa_wrap(v: Vec2) -> Vec2 {
    (Vec2::ONE - Vec2::new(abs_f32(v.y), abs_f32(v.x)))
        * (Vec2::new(step(0.0, v.x), step(0.0, v.y)) * 2.0 - Vec2::ONE)
}

/// Octahedral encoding of a unit vector to `[0, 1]^2`.
pub fn octa_encode(n: Vec3) -> Vec2 {
    let n = n / (abs_f32(n.x) + abs_f32(n.y) + abs_f32(n.z));
    let mut xy = n.truncate();
    if n.z < 0.0 {
        xy = octa_wrap(xy);
    }
    xy * 0.5 + Vec2::splat(0.5)
}

/// Inverse of [`octa_encode`] (twitter.com/Stubbesaurus/status/937994790553227264).
pub fn octa_decode(f: Vec2) -> Vec3 {
    let f = f * 2.0 - Vec2::ONE;
    let mut n = Vec3::new(f.x, f.y, 1.0 - abs_f32(f.x) - abs_f32(f.y));
    let t = (-n.z).clamp(0.0, 1.0);
    n.x -= (step(0.0, n.x) * 2.0 - 1.0) * t;
    n.y -= (step(0.0, n.y) * 2.0 - 1.0) * t;
    n.normalize()
}

const RGB9E5_EXPONENT_BITS: u32 = 5;
const RGB9E5_MANTISSA_BITS: u32 = 9;
const RGB9E5_EXP_BIAS: u32 = 15;
const RGB9E5_MAX_VALID_BIASED_EXP: u32 = 31;
const MAX_RGB9E5_EXP: u32 = RGB9E5_MAX_VALID_BIASED_EXP - RGB9E5_EXP_BIAS;
const RGB9E5_MANTISSA_VALUES: u32 = 1 << RGB9E5_MANTISSA_BITS;
const MAX_RGB9E5_MANTISSA: u32 = RGB9E5_MANTISSA_VALUES - 1;
const MAX_RGB9E5: f32 =
    (MAX_RGB9E5_MANTISSA as f32 / RGB9E5_MANTISSA_VALUES as f32) * (1u32 << MAX_RGB9E5_EXP) as f32;

/// Largest value [`float3_to_rgb9e5`] can represent.
pub const MAX_RGB9E5_VALUE: f32 = MAX_RGB9E5;

pub fn clamp_range_for_rgb9e5(x: f32) -> f32 {
    x.clamp(0.0, MAX_RGB9E5)
}

/// `floor(log2(x))` read from the exponent bits.
pub fn floor_log2(x: f32) -> i32 {
    ((x.to_bits() & 0x7F80_0000) >> 23) as i32 - 127
}

fn floor_log2_positive(x: f32) -> i32 {
    floor_log2(x)
}

fn max_i32(a: i32, b: i32) -> i32 {
    if a >= b { a } else { b }
}

/// EXT_texture_shared_exponent encoding.
pub fn float3_to_rgb9e5(rgb: Vec3) -> u32 {
    let rc = rgb.x.clamp(0.0, MAX_RGB9E5);
    let gc = rgb.y.clamp(0.0, MAX_RGB9E5);
    let bc = rgb.z.clamp(0.0, MAX_RGB9E5);

    let maxrgb = rc.max(gc.max(bc));
    let mut exp_shared: i32 = max_i32(-(RGB9E5_EXP_BIAS as i32) - 1, floor_log2_positive(maxrgb))
        + 1
        + RGB9E5_EXP_BIAS as i32;
    let mut denom =
        ((exp_shared - RGB9E5_EXP_BIAS as i32 - RGB9E5_MANTISSA_BITS as i32) as f32).exp2();

    let maxm = (maxrgb / denom + 0.5).floor() as i32;
    if maxm == (MAX_RGB9E5_MANTISSA as i32 + 1) {
        denom *= 2.0;
        exp_shared += 1;
    }

    let rm = (rc / denom + 0.5).floor() as u32;
    let gm = (gc / denom + 0.5).floor() as u32;
    let bm = (bc / denom + 0.5).floor() as u32;

    (rm << (32 - 9)) | (gm << (32 - 9 * 2)) | (bm << (32 - 9 * 3)) | (exp_shared as u32)
}

pub fn rgb9e5_to_float3(v: u32) -> Vec3 {
    let exponent = bitfield_extract(v, 0, RGB9E5_EXPONENT_BITS) as i32
        - RGB9E5_EXP_BIAS as i32
        - RGB9E5_MANTISSA_BITS as i32;
    let scale = (exponent as f32).exp2();

    Vec3::new(
        bitfield_extract(v, 32 - RGB9E5_MANTISSA_BITS, RGB9E5_MANTISSA_BITS) as f32 * scale,
        bitfield_extract(v, 32 - RGB9E5_MANTISSA_BITS * 2, RGB9E5_MANTISSA_BITS) as f32 * scale,
        bitfield_extract(v, 32 - RGB9E5_MANTISSA_BITS * 3, RGB9E5_MANTISSA_BITS) as f32 * scale,
    )
}

/// IEEE half from f32 bits (round to nearest even), like HLSL `f32tof16`.
pub fn f32_to_f16(value: f32) -> u32 {
    #[cfg(target_arch = "spirv")]
    {
        spirv_std::float::f32_to_f16(value)
    }
    #[cfg(not(target_arch = "spirv"))]
    {
        let x = value.to_bits();
        let sign = (x >> 16) & 0x8000;
        let exp = ((x >> 23) & 0xff) as i32;
        let mant = x & 0x007f_ffff;
        if exp == 0xff {
            // Inf / NaN.
            return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
        }
        let e = exp - 127 + 15;
        if e >= 0x1f {
            return sign | 0x7c00;
        }
        if e <= 0 {
            if e < -10 {
                return sign;
            }
            let m = mant | 0x0080_0000;
            let shift = (14 - e) as u32;
            let half = m >> shift;
            let rem = m & ((1 << shift) - 1);
            let halfway = 1 << (shift - 1);
            let round = (rem > halfway || (rem == halfway && (half & 1) != 0)) as u32;
            return sign | (half + round);
        }
        let half = ((e as u32) << 10) | (mant >> 13);
        let rem = mant & 0x1fff;
        let round = (rem > 0x1000 || (rem == 0x1000 && (half & 1) != 0)) as u32;
        sign | (half + round)
    }
}

/// f32 from IEEE half bits, like HLSL `f16tof32`.
pub fn f16_to_f32(half: u32) -> f32 {
    #[cfg(target_arch = "spirv")]
    {
        spirv_std::float::f16_to_f32(half)
    }
    #[cfg(not(target_arch = "spirv"))]
    {
        let sign = (half & 0x8000) << 16;
        let exp = (half >> 10) & 0x1f;
        let mant = half & 0x3ff;
        let bits = if exp == 0 {
            // Zero or subnormal: mant * 2^-24 is exact in f32.
            let magnitude = mant as f32 * (1.0 / 16_777_216.0);
            sign | magnitude.to_bits()
        } else if exp == 0x1f {
            sign | 0x7f80_0000 | (mant << 13)
        } else {
            sign | ((exp + 127 - 15) << 23) | (mant << 13)
        };
        f32::from_bits(bits)
    }
}

/// HLSL `pack_2x16f_uint`; same as [`vec2_to_f16x2`].
pub fn pack_2x16f_uint(f: Vec2) -> u32 {
    vec2_to_f16x2(f)
}

/// HLSL `unpack_2x16f_uint`; same as [`f16x2_to_vec2`].
pub fn unpack_2x16f_uint(u: u32) -> Vec2 {
    f16x2_to_vec2(u)
}

/// Used before writing to a `B10G11R11_UFLOAT_PACK32` image: the GPU
/// truncates on conversion, which loses value and discolors; adding half an
/// ULP of the target format turns that truncation into rounding.
pub fn prequant_shift_11_11_10(v: Vec3) -> Vec3 {
    const MANTISSA_BITS: Vec3 = Vec3::new(6.0, 6.0, 5.0);
    let exponent = Vec3::new(v.x.log2().ceil(), v.y.log2().ceil(), v.z.log2().ceil());
    let e = exponent - MANTISSA_BITS - Vec3::splat(2.0);
    v + Vec3::new(e.x.exp2(), e.y.exp2(), e.z.exp2())
}

pub fn vec2_to_f16x2(v: Vec2) -> u32 {
    f32_to_f16(v.x) | (f32_to_f16(v.y) << 16)
}

pub fn f16x2_to_vec2(v: u32) -> Vec2 {
    Vec2::new(f16_to_f32(v & 0xffff), f16_to_f32(v >> 16))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_11_10_11_round_trip() {
        let n = Vec3::new(0.3, -0.5, 0.8).normalize();
        let back = unpack_normal_11_10_11(pack_normal_11_10_11(n));
        assert!(back.dot(n) > 0.999);
    }

    #[test]
    fn rgb9e5_round_trip() {
        let c = Vec3::new(0.25, 3.5, 100.0);
        let back = rgb9e5_to_float3(float3_to_rgb9e5(c));
        assert!(((back - c) / c).abs().max_element() < 0.01, "{back:?}");
    }

    #[test]
    fn half_round_trip() {
        for v in [0.0f32, 1.0, -2.5, 0.333, 65504.0, 1.0e-5] {
            let back = f16_to_f32(f32_to_f16(v));
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-7, "{v} -> {back}");
        }
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f16_to_f32(0xc000), -2.0);
    }

    #[test]
    fn color_888_round_trip() {
        let c = Vec3::new(0.2, 0.5, 0.9);
        assert!(
            (unpack_color_888(pack_color_888(c)) - c)
                .abs()
                .max_element()
                < 0.01
        );
        assert_eq!(pack_color_888(Vec3::ONE), 0x00ff_ffff);
    }

    #[test]
    fn unorm_rounds_to_nearest() {
        assert_eq!(pack_unorm(0.5 / 255.0 + 1e-4, 8), 1);
        assert_eq!(pack_unorm(1.0, 8), 255);
        assert_eq!(pack_unorm(-1.0, 8), 0);
    }

    #[test]
    fn octahedral_round_trip() {
        for n in [
            Vec3::X,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::new(0.3, -0.5, 0.8).normalize(),
            Vec3::new(-0.6, 0.2, -0.7).normalize(),
            Vec3::new(0.1, 0.9, -0.2).normalize(),
        ] {
            let e = octa_encode(n);
            assert!(e.cmpge(Vec2::ZERO).all() && e.cmple(Vec2::ONE).all());
            let back = octa_decode(e);
            assert!((back - n).length() < 1e-5, "{n:?} -> {back:?}");
        }
    }

    #[test]
    fn prequant_shift_is_small_and_positive() {
        let v = Vec3::new(0.3, 1.7, 42.0);
        let s = prequant_shift_11_11_10(v);
        assert!(s.cmpgt(v).all());
        assert!(((s - v) / v).max_element() < 1.0 / 64.0);
        assert_eq!(floor_log2(8.5), 3);
        assert_eq!(floor_log2(0.25), -2);
    }
}
