//! IPT color space (Ebner and Fairchild 1998).

use crate::glam::{Mat3, Vec3};
use crate::math::mat3_from_rows;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

const XYZ_TO_LMS: Mat3 = mat3_from_rows([
    0.4002, 0.7075, -0.0807, //
    -0.2280, 1.1500, 0.0612, //
    0.0, 0.0, 0.9184,
]);

const LMS_TO_IPT: Mat3 = mat3_from_rows([
    0.4000, 0.4000, 0.2000, //
    4.4550, -4.8510, 0.3960, //
    0.8056, 0.3572, -1.1628,
]);

const IPT_TO_LMS: Mat3 = mat3_from_rows([
    1.0, 0.0976, 0.2052, //
    1.0, -0.1139, 0.1332, //
    1.0, 0.0326, -0.6769,
]);

const LMS_TO_XYZ: Mat3 = mat3_from_rows([
    1.8501, -1.1383, 0.2385, //
    0.3668, 0.6439, -0.0107, //
    0.0, 0.0, 1.0889,
]);

fn signed_pow(x: f32, p: f32) -> f32 {
    if x >= 0.0 { x.powf(p) } else { -(-x).powf(p) }
}

fn signed_pow_vec3(v: Vec3, p: f32) -> Vec3 {
    Vec3::new(signed_pow(v.x, p), signed_pow(v.y, p), signed_pow(v.z, p))
}

pub fn xyz_to_ipt(xyz: Vec3) -> Vec3 {
    LMS_TO_IPT * signed_pow_vec3(XYZ_TO_LMS * xyz, 0.43)
}

pub fn ipt_to_xyz(ipt: Vec3) -> Vec3 {
    LMS_TO_XYZ * signed_pow_vec3(IPT_TO_LMS * ipt, 1.0 / 0.43)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipt_round_trip() {
        for xyz in [
            Vec3::new(0.3, 0.5, 0.2),
            Vec3::new(0.95, 1.0, 1.09),
            Vec3::new(0.1, 0.05, 0.4),
        ] {
            let back = ipt_to_xyz(xyz_to_ipt(xyz));
            // The published matrices are rounded to 4 digits.
            assert!(
                (back - xyz).abs().max_element() < 5e-3,
                "{xyz:?} -> {back:?}"
            );
        }
    }
}
