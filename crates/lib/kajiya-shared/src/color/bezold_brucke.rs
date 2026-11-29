//! Bezold-Brücke hue shift, loosely based on Pridmore (1999),
//! "Bezold-Brücke hue-shift as functions of luminance level, luminance
//! ratio, interstimulus interval and adapting white for aperture and object
//! colors", Vision Research 39(23).
//!
//! The LUT variant takes the LUT lookup as a closure, so this module stays
//! free of GPU resources; `kajiya-shaders` provides the bindless lookup.

use crate::color::standard_observer::{cie_xy_to_dominant_wavelength, wavelength_to_xyy};
use crate::color::xyz::{WHITE_D65_XY, cie_xyy_to_xyz, cie_xyz_to_xyy};
use crate::glam::{Vec2, Vec3};
use crate::math::{abs_f32, frac};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

/// Maps an xy offset from the white point to a 1D LUT coordinate, with the
/// "quad" mapping (the one kajiya uses). The result needs a `frac` unless
/// the LUT sampler repeats in U.
pub fn bb_xy_white_offset_to_lut_coord(offset: Vec2) -> f32 {
    let offset = offset / abs_f32(offset.x).max(abs_f32(offset.y));
    let sgn = if (offset.x + offset.y) > 0.0 {
        1.0
    } else {
        -1.0
    };
    sgn * (0.125 * (offset.x - offset.y) + 0.25)
}

/// Inverse of [`bb_xy_white_offset_to_lut_coord`]: a unit direction.
pub fn bb_lut_coord_to_xy_white_offset(coord: f32) -> Vec2 {
    let side = if coord < 0.5 { 1.0 } else { -1.0 };
    let t = frac(coord * 2.0);
    side * (Vec2::new(-1.0, 1.0).lerp(Vec2::new(1.0, -1.0), t)
        + Vec2::ZERO.lerp(Vec2::ONE, 1.0 - abs_f32(t - 0.5) * 2.0))
    .normalize()
}

const BB_SHIFT_SAMPLE_COUNT: usize = 26;
/// Piece-wise linear match to Pridmore's plot for 10:100 cd/m²:
/// (hue coordinate, shift in nm).
const BB_SHIFT_SAMPLES: [[f32; 2]; BB_SHIFT_SAMPLE_COUNT] = [
    [0.0, 0.0],
    [0.084, -5.0],
    [0.152, -5.0],
    [0.2055, -4.0],
    [0.25, 0.0],
    [0.265, 2.3],
    [0.291, 5.0],
    [0.31, 6.0],
    [0.3285, 6.5],
    [0.356, 5.4],
    [0.395, 4.4],
    [0.4445, 3.93],
    [0.551, -4.9],
    [0.585, -6.0],
    [0.6065, -6.0],
    [0.6133, -3.0],
    [0.621, 1.42],
    [0.6245, 1.9],
    [0.633, 2.55],
    // non-spectral gap
    [0.92495, 2.55],
    [0.92525, 3.35],
    [0.9267, 4.8],
    [0.93, 6.15],
    [0.934, 7.0],
    [0.942, 5.95],
    [0.956, 4.0],
];

/// Bezold-Brücke shift (nm) of the dominant wavelength of `xyz`.
pub fn xyz_to_bb_shift_nm(xyz: Vec3) -> f32 {
    let xy = cie_xyz_to_xyy(xyz).truncate();
    let white_offset = xy - WHITE_D65_XY;
    let theta = white_offset.y.atan2(white_offset.x);

    let t = frac((-theta / core::f32::consts::PI) * 0.5 + 0.61);

    let mut i = 0;
    while i < BB_SHIFT_SAMPLE_COUNT {
        let p0 = Vec2::from_array(BB_SHIFT_SAMPLES[i]);
        let p1 = Vec2::from_array(BB_SHIFT_SAMPLES[(i + 1) % BB_SHIFT_SAMPLE_COUNT]);
        let interp = (t - p0.x) / frac(p1.x - p0.x + 1.0);
        if t >= p0.x && interp <= 1.0 {
            return p0.y + (p1.y - p0.y) * interp;
        }
        i += 1;
    }

    0.0
}

/// Applies the Bezold-Brücke shift to `xyz` by walking the spectral locus.
pub fn bezold_brucke_shift_xyz_brute_force(xyz: Vec3, amount: f32) -> Vec3 {
    let xyy = cie_xyz_to_xyy(xyz);
    let white_offset_magnitude = (xyy.truncate() - WHITE_D65_XY).length();
    let bb_shift = xyz_to_bb_shift_nm(xyz);

    let dominant_wavelength = cie_xy_to_dominant_wavelength(xyy.truncate());
    if dominant_wavelength == -1.0 {
        // Non-spectral stimulus: near the purple line the wavelengths are so
        // compressed that the shift would be negligible anyway.
        return xyz;
    }

    let shifted_xyy = wavelength_to_xyy(dominant_wavelength + bb_shift * amount);
    let shifted_offset = shifted_xyy.truncate() - WHITE_D65_XY;
    let adjusted_xy =
        WHITE_D65_XY + shifted_offset * white_offset_magnitude / shifted_offset.length().max(1e-10);
    cie_xyy_to_xyz(adjusted_xy.extend(xyy.z))
}

/// Applies the Bezold-Brücke shift to `xyz` with a precomputed LUT:
/// `sample_lut(coord)` returns the xy shift per unit of white offset for
/// LUT coordinate `coord` (see [`bb_xy_white_offset_to_lut_coord`]).
pub fn bezold_brucke_shift_xyz_with_lut(
    xyz: Vec3,
    amount: f32,
    sample_lut: impl Fn(f32) -> Vec2,
) -> Vec3 {
    let xyy = cie_xyz_to_xyy(xyz);
    let offset = xyy.truncate() - WHITE_D65_XY;
    let lut_coord = bb_xy_white_offset_to_lut_coord(offset);
    let shifted_xy = xyy.truncate() + sample_lut(lut_coord) * offset.length() * amount;
    cie_xyy_to_xyz(shifted_xy.extend(xyy.z))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::srgb_to_xyz;

    #[test]
    fn lut_coord_mapping_round_trip() {
        for coord in [0.05f32, 0.2, 0.3, 0.45, 0.55, 0.7, 0.95] {
            let dir = bb_lut_coord_to_xy_white_offset(coord);
            let back = frac(bb_xy_white_offset_to_lut_coord(dir));
            assert!((back - coord).abs() < 1e-5, "{coord} -> {dir:?} -> {back}");
        }
    }

    #[test]
    fn shift_preserves_luminance_and_is_finite() {
        let xyz = srgb_to_xyz(Vec3::new(0.9, 0.5, 0.1));
        let shifted = bezold_brucke_shift_xyz_brute_force(xyz, 1.0);
        assert!(shifted.is_finite());
        assert!((shifted.y - xyz.y).abs() < 1e-5);
        assert!((bezold_brucke_shift_xyz_brute_force(xyz, 0.0) - xyz).length() < 1e-3);
        let lut = bezold_brucke_shift_xyz_with_lut(xyz, 1.0, |_| Vec2::ZERO);
        assert!((lut - xyz).length() < 1e-5);
        let shift = xyz_to_bb_shift_nm(xyz);
        assert!((-7.0..=7.0).contains(&shift), "{shift}");
    }
}
