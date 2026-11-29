//! CIE XYZ and xyY.

use crate::glam::{Vec2, Vec3};

/// Chromaticity of the D65 white point.
pub const WHITE_D65_XY: Vec2 = Vec2::new(0.31271, 0.32902);

/// xy chromaticity → xyz (with `z = 1 - x - y`).
pub fn cie_xyy_xy_to_xyz(xy: Vec2) -> Vec3 {
    xy.extend(1.0 - xy.x - xy.y)
}

pub fn cie_xyy_to_xyz(xyy: Vec3) -> Vec3 {
    let (x, y, big_y) = (xyy.x, xyy.y, xyy.z);
    Vec3::new((big_y / y) * x, big_y, (big_y / y) * (1.0 - x - y))
}

pub fn cie_xyz_to_xyy(xyz: Vec3) -> Vec3 {
    let n = xyz.x + xyz.y + xyz.z;
    Vec3::new(xyz.x / n, xyz.y / n, xyz.y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xyy_round_trip() {
        let xyz = Vec3::new(0.3, 0.5, 0.2);
        assert!(
            (cie_xyy_to_xyz(cie_xyz_to_xyy(xyz)) - xyz)
                .abs()
                .max_element()
                < 1e-6
        );
        let white = cie_xyz_to_xyy(crate::color::srgb_to_xyz(Vec3::ONE));
        assert!((white.truncate() - WHITE_D65_XY).abs().max_element() < 1e-3);
    }
}
