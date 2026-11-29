//! CIE L*a*b* and LCh (from alextardif.com/Lightness.html and
//! brucelindbloom.com).

use crate::glam::Vec3;
use crate::math::{abs_f32, radians_to_degrees};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

const D65_XYZ: Vec3 = Vec3::new(0.9504, 1.0, 1.0888);

fn lab_f(t: f32) -> f32 {
    if t > 0.008_856 {
        abs_f32(t).powf(1.0 / 3.0)
    } else {
        t * 7.787 + 16.0 / 116.0
    }
}

fn lab_f_inv(f: f32) -> f32 {
    if f > 0.206_893 {
        f * f * f
    } else {
        (116.0 * f - 16.0) / 903.3
    }
}

pub fn xyz_to_lab(xyz: Vec3) -> Vec3 {
    let xyz = xyz / D65_XYZ;
    let f = Vec3::new(lab_f(xyz.x), lab_f(xyz.y), lab_f(xyz.z));
    Vec3::new(116.0 * f.y - 16.0, 500.0 * (f.x - f.y), 200.0 * (f.y - f.z))
}

pub fn lab_to_xyz(lab: Vec3) -> Vec3 {
    let fy = (lab.x + 16.0) / 116.0;
    let fx = lab.y / 500.0 + fy;
    let fz = fy - lab.z / 200.0;
    D65_XYZ * Vec3::new(lab_f_inv(fx), lab_f_inv(fy), lab_f_inv(fz))
}

/// L*a*b* → (L, chroma, hue in degrees `[0, 360)`).
pub fn lab_to_lch(lab: Vec3) -> Vec3 {
    let c = (lab.y * lab.y + lab.z * lab.z).sqrt();
    let h = lab.z.atan2(lab.y);
    let h = if h >= 0.0 {
        radians_to_degrees(h)
    } else {
        radians_to_degrees(h) + 360.0
    };
    Vec3::new(lab.x, c, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lab_round_trip() {
        for xyz in [
            Vec3::new(0.3, 0.5, 0.2),
            Vec3::new(0.9, 1.0, 1.0),
            Vec3::splat(0.001),
        ] {
            let back = lab_to_xyz(xyz_to_lab(xyz));
            assert!(
                (back - xyz).abs().max_element() < 1e-3,
                "{xyz:?} -> {back:?}"
            );
        }
        let white = xyz_to_lab(D65_XYZ);
        assert!((white - Vec3::new(100.0, 0.0, 0.0)).abs().max_element() < 1e-3);
        let lch = lab_to_lch(Vec3::new(50.0, 0.0, -10.0));
        assert!((lch - Vec3::new(50.0, 10.0, 270.0)).abs().max_element() < 1e-3);
    }
}
