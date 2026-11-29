//! "notorious6" sRGB display transform: hue-preserving brightness
//! compression with Helmholtz-Kohlrausch and Bezold-Brücke compensation.
//!
//! The configuration matches the HLSL defaults: Siragusano-Smith tone
//! curve, chroma attenuation in IPT, brightness-linear chroma attenuation,
//! long-tailed attenuation and the LUT-based Bezold-Brücke shift.

use crate::color::bezold_brucke::{
    bezold_brucke_shift_xyz_brute_force, bezold_brucke_shift_xyz_with_lut,
};
use crate::color::helmholtz_kohlrausch::{hk_from_srgb, srgb_to_equivalent_luminance};
use crate::color::ipt::{ipt_to_xyz, xyz_to_ipt};
use crate::color::{luminance, srgb_to_xyz, xyz_to_srgb};
use crate::glam::{Vec2, Vec3};
use crate::math::FloatExt;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

const BEZOLD_BRUCKE_SHIFT_RAMP: f32 = 5.0;
const CHROMA_ATTENUATION_BIAS: f32 = 1.03;

fn linear_to_perceptual(col: Vec3) -> Vec3 {
    xyz_to_ipt(srgb_to_xyz(col))
}

fn perceptual_to_linear(col: Vec3) -> Vec3 {
    xyz_to_srgb(ipt_to_xyz(col))
}

/// Maps linear brightness to `[0, 1]`: Reinhard with flare compensation
/// (Jed Smith, after Daniele Siragusano).
pub fn compress_luminance(v: f32) -> f32 {
    const SX: f32 = 1.0;
    const P: f32 = 1.2;
    const SY: f32 = 1.0205;
    (SY * (v / (v + SX)).powf(P)).saturate()
}

/// Display transform of a linear sRGB stimulus to display-referred linear
/// sRGB in `[0, 1]`; `sample_bb_lut` looks up the Bezold-Brücke LUT (see
/// [`bezold_brucke_shift_xyz_with_lut`]).
pub fn display_transform_srgb(input_stimulus: Vec3, sample_bb_lut: impl Fn(f32) -> Vec2) -> Vec3 {
    let shift_amount = bezold_brucke_shift_amount(input_stimulus);
    let shifted = xyz_to_srgb(bezold_brucke_shift_xyz_with_lut(
        srgb_to_xyz(input_stimulus),
        shift_amount,
        sample_bb_lut,
    ));
    display_transform_srgb_after_bb_shift(shifted)
}

/// [`display_transform_srgb`] computing the Bezold-Brücke shift by walking
/// the spectral locus instead of reading a LUT. Slow; for references and
/// LUT generation.
pub fn display_transform_srgb_brute_force(input_stimulus: Vec3) -> Vec3 {
    let shift_amount = bezold_brucke_shift_amount(input_stimulus);
    let shifted = xyz_to_srgb(bezold_brucke_shift_xyz_brute_force(
        srgb_to_xyz(input_stimulus),
        shift_amount,
    ));
    display_transform_srgb_after_bb_shift(shifted)
}

fn bezold_brucke_shift_amount(input_stimulus: Vec3) -> f32 {
    let t = luminance(input_stimulus) / BEZOLD_BRUCKE_SHIFT_RAMP;
    t / (t + 1.0)
}

fn display_transform_srgb_after_bb_shift(input_stimulus: Vec3) -> Vec3 {
    let hk = hk_from_srgb(input_stimulus);

    // Luminance of the input, adjusted by the Helmholtz-Kohlrausch effect.
    let input_equiv_lum = srgb_to_equivalent_luminance(hk, input_stimulus);

    // The brightest displayable stimulus with the input's chromaticity, and
    // its equivalent luminance.
    let max_intensity_rgb = input_stimulus / input_stimulus.max_element();
    let max_intensity_equiv_lum = srgb_to_equivalent_luminance(hk, max_intensity_rgb);

    const MAX_OUTPUT_SCALE: f32 = 1.0;

    // Compressed brightness, as a multiplier of the maximum achromatic
    // luminance; the chromatic stimulus is adjusted to match it.
    let compressed_achromatic_luminance =
        compress_luminance(input_equiv_lum / MAX_OUTPUT_SCALE) * MAX_OUTPUT_SCALE;

    // Matching brightness, but possibly out of gamut.
    let mut compressed_rgb =
        (max_intensity_rgb / max_intensity_equiv_lum) * compressed_achromatic_luminance;

    // Achromatic target, guaranteed to be in gamut. Out-of-gamut stimuli are
    // pulled towards it along a straight line in a hue-preserving space, to
    // avoid the Abney effect.
    let clamped_compressed_achromatic_luminance = compressed_achromatic_luminance.min(1.0);

    let perceptual = linear_to_perceptual(compressed_rgb);
    let perceptual_white =
        linear_to_perceptual(Vec3::splat(clamped_compressed_achromatic_luminance));

    // Stimuli lighter than "white" are in gamut already but look wrong
    // without the desaturation everything else gets, so the interpolation is
    // biased towards white at the top of the brightness range. (The HLSL
    // also computes a Lab chroma strength here, which only the disabled
    // short-tailed attenuation uses.)

    const CHROMA_ATTENUATION_START: f32 = 0.0;
    let clamped_max_equiv_lum = max_intensity_equiv_lum.min(1.0);
    let chroma_attenuation_t = ((compressed_achromatic_luminance
        - clamped_max_equiv_lum * CHROMA_ATTENUATION_START)
        / (CHROMA_ATTENUATION_BIAS * MAX_OUTPUT_SCALE
            - clamped_max_equiv_lum * CHROMA_ATTENUATION_START))
        .saturate();

    // Long-tailed chroma attenuation...
    let t3 = chroma_attenuation_t * chroma_attenuation_t * chroma_attenuation_t;
    let mut chroma_attenuation = t3.asin() / core::f32::consts::PI * 2.0;

    // ...windowed with a soft falloff.
    {
        let compressed_achromatic_luminance2 =
            compress_luminance(0.125 * input_equiv_lum / MAX_OUTPUT_SCALE) * MAX_OUTPUT_SCALE;
        let chroma_attenuation_t2 = ((compressed_achromatic_luminance2
            - clamped_max_equiv_lum * 0.5)
            / (MAX_OUTPUT_SCALE - clamped_max_equiv_lum * 0.5))
            .saturate();
        let t2_sq = chroma_attenuation_t2 * chroma_attenuation_t2;
        chroma_attenuation = chroma_attenuation.lerp(1.0, 1.0 - (1.0 - t2_sq * t2_sq).saturate());
    }

    {
        let perceptual_mid = perceptual.lerp(perceptual_white, chroma_attenuation);
        compressed_rgb = perceptual_to_linear(perceptual_mid);

        // Match the target brightness again after the chroma attenuation.
        let hk = hk_from_srgb(compressed_rgb);
        let mut i = 0;
        while i < 2 {
            let current_brightness = srgb_to_equivalent_luminance(hk, compressed_rgb);
            compressed_rgb *= compressed_achromatic_luminance / current_brightness.max(1e-10);
            i += 1;
        }
    }

    // Out-of-gamut colors remain: let the channels clip with a per-channel
    // roll-off, trading hue accuracy and brightness for saturation.
    compressed_rgb = compressed_rgb.max(Vec3::ZERO);

    const P: f32 = 12.0;
    let roll_off = |c: f32| c * (c.powf(P) + 1.0).powf(-1.0 / P);
    compressed_rgb = Vec3::new(
        roll_off(compressed_rgb.x),
        roll_off(compressed_rgb.y),
        roll_off(compressed_rgb.z),
    );

    let max_comp = compressed_rgb.max_element();
    let max_comp_dist = (max_comp - compressed_rgb.x)
        .max((max_comp - compressed_rgb.y).max(max_comp - compressed_rgb.z));

    // Rescale so 100% white is reachable, but not for very saturated colors,
    // which would reintroduce discontinuities.
    compressed_rgb / 0.5.lerp(1.0, max_comp_dist).powf(1.0 / P)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_transform_maps_to_display_range() {
        for c in [
            Vec3::new(0.18, 0.18, 0.18),
            Vec3::new(4.0, 0.5, 0.1),
            Vec3::new(0.0, 0.0, 30.0),
            Vec3::new(100.0, 100.0, 100.0),
            Vec3::new(0.01, 0.02, 0.005),
        ] {
            let lut = display_transform_srgb(c, |_| Vec2::ZERO);
            let brute = display_transform_srgb_brute_force(c);
            // The final white-reaching rescale can overshoot 1 slightly,
            // as in the original.
            for out in [lut, brute] {
                assert!(out.is_finite(), "{c:?} -> {out:?}");
                assert!(
                    out.min_element() >= 0.0 && out.max_element() <= 1.02,
                    "{c:?} -> {out:?}"
                );
            }
        }
        // Grey stays grey and brightness is monotonic.
        let g1 = display_transform_srgb(Vec3::splat(0.18), |_| Vec2::ZERO);
        let g2 = display_transform_srgb(Vec3::splat(1.0), |_| Vec2::ZERO);
        assert!((g1.x - g1.z).abs() < 1e-3 && g2.x > g1.x);
    }
}
