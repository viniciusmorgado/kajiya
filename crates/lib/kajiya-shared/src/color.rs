//! Color space transforms.
//!
//! Ported from kajiya's `color.hlsl` and `color/*.hlsl` (Embark Studios,
//! MIT OR Apache-2.0; the `color/` headers come from Tomasz Stachowiak's
//! "notorious6" display transform experiments). The sRGB transfer functions
//! and matrices live here; other spaces are submodules.

use crate::glam::Vec3;
use crate::math::mat3_from_rows;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

pub mod bezold_brucke;
pub mod display_transform;
pub mod helmholtz_kohlrausch;
pub mod ictcp;
pub mod ipt;
pub mod lab;
pub mod luv;
pub mod oklab;
pub mod standard_observer;
pub mod xyz;
pub mod ycbcr;

/// Linear → sRGB opto-electronic transfer function, per channel.
pub fn srgb_oetf_scalar(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// sRGB → linear electro-optical transfer function, per channel.
pub fn srgb_eotf_scalar(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub fn srgb_oetf(c: Vec3) -> Vec3 {
    Vec3::new(
        srgb_oetf_scalar(c.x),
        srgb_oetf_scalar(c.y),
        srgb_oetf_scalar(c.z),
    )
}

pub fn srgb_eotf(c: Vec3) -> Vec3 {
    Vec3::new(
        srgb_eotf_scalar(c.x),
        srgb_eotf_scalar(c.y),
        srgb_eotf_scalar(c.z),
    )
}

/// Rec. 709 luminance (HLSL `sRGB_to_luminance`).
pub fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// Linear sRGB / Rec. 709 → CIE XYZ (D65), from brucelindbloom.com.
pub fn srgb_to_xyz(color: Vec3) -> Vec3 {
    const M: crate::glam::Mat3 = mat3_from_rows([
        0.412_456_4,
        0.357_576_1,
        0.180_437_5, //
        0.212_672_9,
        0.715_152_2,
        0.072_175, //
        0.019_333_9,
        0.119_192,
        0.950_304_1,
    ]);
    M * color
}

/// CIE XYZ (D65) → linear sRGB / Rec. 709.
pub fn xyz_to_srgb(color: Vec3) -> Vec3 {
    const M: crate::glam::Mat3 = mat3_from_rows([
        3.240_454_2,
        -1.537_138_5,
        -0.498_531_4, //
        -0.969_266,
        1.876_010_8,
        0.041_556, //
        0.055_643_4,
        -0.204_025_9,
        1.057_225_2,
    ]);
    M * color
}

/// Distinct debug color for an integer id.
pub fn uint_id_to_srgb(id: u32) -> Vec3 {
    Vec3::new((id % 11) as f32, (id % 29) as f32, (id % 7) as f32) / Vec3::new(10.0, 28.0, 6.0)
}

/// Approximate color of a black body at temperature `t` (Kelvin), in
/// normalized units (shadertoy.com/view/4tdGWM).
pub fn blackbody_radiation(t: f32) -> Vec3 {
    let planck = |f: f32| 10.0 * (f * f * f) / ((19e3 * f / t).exp() - 1.0);
    Vec3::new(planck(1.0), planck(1.5), planck(2.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_round_trip() {
        for i in 0..=20 {
            let c = i as f32 / 20.0;
            assert!((srgb_eotf_scalar(srgb_oetf_scalar(c)) - c).abs() < 1e-5);
        }
        assert!((srgb_oetf_scalar(0.5) - 0.7353569).abs() < 1e-5);
    }

    #[test]
    fn xyz_matrices_are_inverse() {
        let white = srgb_to_xyz(Vec3::ONE);
        // D65 white point, Y = 1.
        assert!(
            (white - Vec3::new(0.95047, 1.0, 1.08883))
                .abs()
                .max_element()
                < 1e-3
        );
        let c = Vec3::new(0.2, 0.7, 0.4);
        assert!((xyz_to_srgb(srgb_to_xyz(c)) - c).abs().max_element() < 1e-5);
        assert!((srgb_to_xyz(c).y - luminance(c)).abs() < 1e-4);
    }

    #[test]
    fn blackbody_gets_bluer_with_temperature() {
        let warm = blackbody_radiation(2000.0);
        let cold = blackbody_radiation(10000.0);
        assert!(warm.x > warm.z && cold.z / cold.x > warm.z / warm.x);
        assert!(uint_id_to_srgb(12345).max_element() <= 1.0);
    }
}
