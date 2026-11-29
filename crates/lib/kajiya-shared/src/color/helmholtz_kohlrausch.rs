//! Helmholtz-Kohlrausch effect: perceived brightness of chromatic stimuli.
//!
//! Based on Nayatani (1997), "Simple estimation methods for the
//! Helmholtz-Kohlrausch effect", via github.com/ilia3101/HKE. Only the
//! method the display transform uses (`HK_ADJUSTMENT_METHOD_CUSTOM_G0`) is
//! wired into [`srgb_to_equivalent_luminance`]; the plain Nayatani
//! multiplier is kept for experiments.

use crate::color::luv::{cie_xyy_xy_to_luv_uv, cie_xyz_to_luv_uv};
use crate::color::srgb_to_xyz;
use crate::color::xyz::WHITE_D65_XY;
use crate::curve::catmull_rom;
use crate::glam::{Vec2, Vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

/// Adapting luminance (cd/m²) used by Sanders and Wyszecki (1964).
pub const HK_ADAPTING_LUMINANCE: f32 = 20.0;

fn kbr(adapt_lum: f32) -> f32 {
    let p = adapt_lum.powf(0.4495);
    0.2717 * (6.469 + 6.362 * p) / (6.469 + p)
}

/// Nayatani's lightness multiplier for LUV `uv` (u'v') under adapting
/// luminance `adapt_lum`.
pub fn hk_lightness_adjustment_multiplier_nayatani(uv: Vec2, adapt_lum: f32) -> f32 {
    let uv = uv - cie_xyy_xy_to_luv_uv(WHITE_D65_XY);
    let theta = uv.y.atan2(uv.x);

    let q = -0.01585
        - 0.03016 * theta.cos()
        - 0.04556 * (2.0 * theta).cos()
        - 0.02667 * (3.0 * theta).cos()
        - 0.00295 * (4.0 * theta).cos()
        + 0.14592 * theta.sin()
        + 0.05084 * (2.0 * theta).sin()
        - 0.01900 * (3.0 * theta).sin()
        - 0.00764 * (4.0 * theta).sin();

    let suv = 13.0 * uv.length();
    1.0 + (-0.1340 * q + 0.0872 * kbr(adapt_lum)) * suv
}

const CUSTOM_G0_SAMPLE_COUNT: u32 = 16;
/// Hand-tuned `q` over hue, eyeballed to keep sRGB sweeps evenly grey.
const CUSTOM_G0_SAMPLES: [f32; CUSTOM_G0_SAMPLE_COUNT as usize] = [
    -0.006, // greenish cyan
    -0.021, // greenish cyan
    -0.033, // cyan
    -0.009, // cyan
    0.14,   // blue
    0.114,  // purplish-blue
    0.111,  // magenta
    0.1005, // magenta
    0.069,  // purplish-red
    0.0135, // red
    -0.045, // orange
    -0.075, // reddish-yellow
    -0.075, // yellow
    -0.03,  // yellowish-green
    0.006,  // green
    0.006,  // green
];

/// Luminance multiplier of the heavily modified Nayatani model.
pub fn xyz_to_hk_luminance_multiplier_custom_g0(xyz: Vec3) -> f32 {
    let uv = cie_xyz_to_luv_uv(xyz) - cie_xyy_xy_to_luv_uv(WHITE_D65_XY);
    let theta = uv.y.atan2(uv.x);

    const N: u32 = CUSTOM_G0_SAMPLE_COUNT;
    let t = (theta / core::f32::consts::PI) * 0.5 + 0.5;
    let i0 = ((t * N as f32).floor() as u32) % N;
    let i1 = (i0 + 1) % N;
    let q0 = CUSTOM_G0_SAMPLES[((i0 + N - 1) % N) as usize];
    let q1 = CUSTOM_G0_SAMPLES[i0 as usize];
    let q2 = CUSTOM_G0_SAMPLES[i1 as usize];
    let q3 = CUSTOM_G0_SAMPLES[((i1 + 1) % N) as usize];
    let interp = (t - i0 as f32 / N as f32) * N as f32;
    let q = catmull_rom(interp, q0, q1, q2, q3);

    let suv = 13.0 * uv.length();

    // Nayatani scales lightness, roughly the cube root of luminance, so the
    // luminance multiplier is its cube.
    let mult_cbrt = 1.0 + (q + 0.0872 * kbr(HK_ADAPTING_LUMINANCE)) * suv;
    mult_cbrt * mult_cbrt * mult_cbrt
}

/// Precomputed H-K adjustment of one chromaticity.
#[derive(Clone, Copy, Debug)]
pub struct HelmholtzKohlrauschEffect {
    pub mult: f32,
}

pub fn hk_from_srgb(stimulus: Vec3) -> HelmholtzKohlrauschEffect {
    HelmholtzKohlrauschEffect {
        mult: xyz_to_hk_luminance_multiplier_custom_g0(srgb_to_xyz(stimulus)),
    }
}

/// Luminance of an achromatic stimulus that looks as bright as `stimulus`.
pub fn srgb_to_equivalent_luminance(hk: HelmholtzKohlrauschEffect, stimulus: Vec3) -> f32 {
    hk.mult * srgb_to_xyz(stimulus).y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grey_is_unaffected_and_colors_look_brighter() {
        let grey = hk_from_srgb(Vec3::splat(0.5));
        assert!((grey.mult - 1.0).abs() < 1e-3, "{}", grey.mult);
        let blue = hk_from_srgb(Vec3::new(0.0, 0.0, 1.0));
        assert!(blue.mult > 1.5, "{}", blue.mult);
        let nayatani = hk_lightness_adjustment_multiplier_nayatani(
            cie_xyz_to_luv_uv(srgb_to_xyz(Vec3::new(1.0, 0.0, 0.0))),
            HK_ADAPTING_LUMINANCE,
        );
        assert!(nayatani > 1.0 && nayatani.is_finite());
    }
}
