//! CIE L*u*v* helpers.

use crate::glam::{Vec2, Vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

/// Relative luminance → L*.
pub fn luminance_to_luv_l(y: f32) -> f32 {
    if y <= 0.008_856_452 {
        y * 903.296_3
    } else {
        116.0 * y.max(0.0).powf(1.0 / 3.0) - 16.0
    }
}

/// L* → relative luminance.
pub fn luv_l_to_luminance(l: f32) -> f32 {
    if l <= 8.0 {
        l / 903.296_3
    } else {
        let t = (l + 16.0) / 116.0;
        t * t * t
    }
}

/// xy chromaticity → u'v'.
pub fn cie_xyy_xy_to_luv_uv(xy: Vec2) -> Vec2 {
    xy * Vec2::new(4.0, 9.0) / (-2.0 * xy.x + 12.0 * xy.y + 3.0)
}

/// XYZ → u'v'.
pub fn cie_xyz_to_luv_uv(xyz: Vec3) -> Vec2 {
    xyz.truncate() * Vec2::new(4.0, 9.0) / xyz.dot(Vec3::new(1.0, 15.0, 3.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::xyz::{WHITE_D65_XY, cie_xyy_to_xyz};

    #[test]
    fn luv_round_trip_and_consistency() {
        for y in [0.001, 0.05, 0.18, 1.0] {
            assert!((luv_l_to_luminance(luminance_to_luv_l(y)) - y).abs() < 1e-5);
        }
        let xyz = cie_xyy_to_xyz(WHITE_D65_XY.extend(0.7));
        assert!((cie_xyz_to_luv_uv(xyz) - cie_xyy_xy_to_luv_uv(WHITE_D65_XY)).length() < 1e-5);
    }
}
