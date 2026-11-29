//! Rec. 709 Y'CbCr, applied to linear values.

use crate::glam::{Mat3, Vec3};
use crate::math::mat3_from_rows;

const SRGB_TO_YCBCR: Mat3 = mat3_from_rows([
    0.2126, 0.7152, 0.0722, //
    -0.1146, -0.3854, 0.5, //
    0.5, -0.4542, -0.0458,
]);

const YCBCR_TO_SRGB: Mat3 = mat3_from_rows([
    1.0, 0.0, 1.5748, //
    1.0, -0.1873, -0.4681, //
    1.0, 1.8556, 0.0,
]);

pub fn srgb_to_ycbcr(col: Vec3) -> Vec3 {
    SRGB_TO_YCBCR * col
}

/// Clamps negative results to zero, like the HLSL original.
pub fn ycbcr_to_srgb(col: Vec3) -> Vec3 {
    (YCBCR_TO_SRGB * col).max(Vec3::ZERO)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ycbcr_round_trip() {
        let c = Vec3::new(0.8, 0.3, 0.1);
        let y = srgb_to_ycbcr(c);
        assert!((y.x - crate::color::luminance(c)).abs() < 1e-6);
        assert!(srgb_to_ycbcr(Vec3::ONE).yz().abs().max_element() < 1e-4);
        assert!((ycbcr_to_srgb(y) - c).abs().max_element() < 1e-3);
    }

    use crate::glam::Vec3Swizzles;
}
