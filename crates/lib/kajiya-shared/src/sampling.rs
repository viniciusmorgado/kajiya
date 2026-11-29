//! Low-discrepancy sequences and direction sampling.
//!
//! Ported from kajiya's `quasi_random.hlsl` and the sampling functions of
//! `math.hlsl` (Embark Studios, MIT OR Apache-2.0).

use crate::glam::{Vec2, Vec3};
use crate::math::consts::M_PLASTIC;
use crate::math::{FloatExt, frac_vec2};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

// Plain shifts instead of `rotate_left`, which lowers to a funnel-shift
// intrinsic that SPIR-V has no instruction for.
#[allow(clippy::manual_rotate)]
pub fn radical_inverse_vdc(mut bits: u32) -> f32 {
    bits = (bits << 16) | (bits >> 16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    bits as f32 * 2.328_306_4e-10 // / 0x100000000
}

pub fn hammersley(i: u32, n: u32) -> Vec2 {
    let i = i.wrapping_add(1);
    Vec2::new(i as f32 / n as f32, radical_inverse_vdc(i))
}

/// The R2 sequence (Roberts 2018), offset by 0.5.
pub fn r2_sequence(i: u32) -> Vec2 {
    const A1: f32 = 1.0 / M_PLASTIC;
    const A2: f32 = 1.0 / (M_PLASTIC * M_PLASTIC);
    frac_vec2(Vec2::new(A1, A2) * i as f32 + Vec2::splat(0.5))
}

/// Uniform direction on the hemisphere around +Z.
pub fn uniform_sample_hemisphere(urand: Vec2) -> Vec3 {
    let phi = urand.y * core::f32::consts::TAU;
    let cos_theta = 1.0 - urand.x;
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    Vec3::new(phi.cos() * sin_theta, phi.sin() * sin_theta, cos_theta)
}

/// Direction in a cone around +Z.
pub fn uniform_sample_cone(urand: Vec2, cos_theta_max: f32) -> Vec3 {
    let cos_theta = (1.0 - urand.x) + urand.x * cos_theta_max;
    let sin_theta = (1.0 - cos_theta * cos_theta).saturate().sqrt();
    let phi = urand.y * core::f32::consts::TAU;
    Vec3::new(sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta)
}

/// Cosine-weighted direction around +Z.
pub fn sample_cosine_hemisphere(urand: Vec2) -> Vec3 {
    let r = urand.x.sqrt();
    let theta = core::f32::consts::TAU * urand.y;
    Vec3::new(
        r * theta.cos(),
        r * theta.sin(),
        (1.0 - urand.x).max(0.0).sqrt(),
    )
}

/// Uniform direction on the sphere.
pub fn uniform_sample_sphere(urand: Vec2) -> Vec3 {
    let z = 1.0 - 2.0 * urand.x;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = core::f32::consts::TAU * urand.y;
    Vec3::new(r * phi.cos(), r * phi.sin(), z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_are_unit_vectors() {
        let u = Vec2::new(0.3, 0.7);
        for d in [
            uniform_sample_cone(u, 0.5),
            sample_cosine_hemisphere(u),
            uniform_sample_sphere(u),
            uniform_sample_hemisphere(u),
        ] {
            assert!((d.length() - 1.0).abs() < 1e-5);
        }
        assert!(uniform_sample_cone(u, 0.5).z >= 0.5 - 1e-6);
        assert!(uniform_sample_hemisphere(u).z >= 0.0);
    }

    #[test]
    fn r2_sequence_is_well_spread() {
        let mut min_dist = f32::MAX;
        let points: Vec<Vec2> = (0..64).map(r2_sequence).collect();
        for (i, a) in points.iter().enumerate() {
            assert!(a.cmpge(Vec2::ZERO).all() && a.cmplt(Vec2::ONE).all());
            for b in &points[i + 1..] {
                min_dist = min_dist.min((*a - *b).length());
            }
        }
        // 64 jittered-grid points would be ~1/8 apart; R2 keeps a fair share.
        assert!(min_dist > 0.04, "{min_dist}");
    }
}
