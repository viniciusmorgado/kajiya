//! ICtCp (Dolby) with the PQ transfer function (shadertoy.com/view/ldKcz3).

// Coefficients copied verbatim from the reference implementation.
#![allow(clippy::excessive_precision)]

use crate::glam::{Mat3, Vec3};
use crate::math::mat3_from_rows;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

pub const PQ_C1: f32 = 0.8359375; // 3424 / 4096
pub const PQ_C2: f32 = 18.8515625; // 2413 / 4096 * 32
pub const PQ_C3: f32 = 18.6875; // 2392 / 4096 * 32
pub const PQ_M1: f32 = 0.159301758125; // 2610 / 4096 / 4
pub const PQ_M2: f32 = 78.84375; // 2523 / 4096 * 128
/// Luminance (cd/m²) that PQ maps to 1.
pub const PQ_MAX: f32 = 10000.0;

/// PQ inverse EOTF of one value (no clamping, like the HLSL scalar overload).
pub fn linear_to_pq_scalar(linear_value: f32) -> f32 {
    let l = linear_value / PQ_MAX;
    let lm1 = l.powf(PQ_M1);
    let x = (PQ_C1 + PQ_C2 * lm1) / (1.0 + PQ_C3 * lm1);
    x.powf(PQ_M2)
}

fn linear_to_pq_clamped(linear_value: f32) -> f32 {
    let lm1 = (linear_value / PQ_MAX).max(0.0).powf(PQ_M1);
    let x = (PQ_C1 + PQ_C2 * lm1) / (1.0 + PQ_C3 * lm1);
    x.max(0.0).powf(PQ_M2)
}

pub fn linear_to_pq(linear_values: Vec3) -> Vec3 {
    Vec3::new(
        linear_to_pq_clamped(linear_values.x),
        linear_to_pq_clamped(linear_values.y),
        linear_to_pq_clamped(linear_values.z),
    )
}

/// PQ EOTF of one value (HLSL scalar overload).
pub fn pq_to_linear_scalar(pq_value: f32) -> f32 {
    let p = pq_value.max(0.0).powf(1.0 / PQ_M2);
    let m = PQ_C2 - PQ_C3 * p;
    let n = (p - PQ_C1).max(0.0);
    (n / m).powf(1.0 / PQ_M1) * PQ_MAX
}

fn pq_to_linear_clamped(pq_value: f32) -> f32 {
    let p = pq_value.max(0.0).powf(1.0 / PQ_M2);
    let m = PQ_C2 - PQ_C3 * p;
    let n = (p - PQ_C1).max(0.0);
    (n / m).max(0.0).powf(1.0 / PQ_M1) * PQ_MAX
}

pub fn pq_to_linear(pq_values: Vec3) -> Vec3 {
    Vec3::new(
        pq_to_linear_clamped(pq_values.x),
        pq_to_linear_clamped(pq_values.y),
        pq_to_linear_clamped(pq_values.z),
    )
}

const BT709_TO_BT2020: Mat3 = mat3_from_rows([
    0.6274, 0.3293, 0.0433, //
    0.0691, 0.9195, 0.0114, //
    0.0164, 0.0880, 0.8956,
]);

const BT2020_TO_BT709: Mat3 = mat3_from_rows([
    1.6605, -0.5877, -0.0728, //
    -0.1246, 1.1330, -0.0084, //
    -0.0182, -0.1006, 1.1187,
]);

const BT2020_TO_LMS: Mat3 = mat3_from_rows([
    0.4121093750000000,
    0.5239257812500000,
    0.0639648437500000, //
    0.1667480468750000,
    0.7204589843750000,
    0.1127929687500000, //
    0.0241699218750000,
    0.0754394531250000,
    0.9003906250000000,
]);

const LMS_TO_BT2020: Mat3 = mat3_from_rows([
    3.4366066943330793,
    -2.5064521186562705,
    0.0698454243231915, //
    -0.7913295555989289,
    1.9836004517922909,
    -0.1922708961933620, //
    -0.0259498996905927,
    -0.0989137147117265,
    1.1248636144023192,
]);

const PQ_LMS_TO_ICTCP: Mat3 = mat3_from_rows([
    0.5,
    0.5,
    0.0, //
    1.613769531250000,
    -3.323486328125000,
    1.709716796875000, //
    4.378173828125000,
    -4.245605468750000,
    -0.132568359375000,
]);

const ICTCP_TO_PQ_LMS: Mat3 = mat3_from_rows([
    1.0,
    0.00860903703793281,
    0.11102962500302593, //
    1.0,
    -0.00860903703793281,
    -0.11102962500302593, //
    1.0,
    0.56003133571067909,
    -0.32062717498731880,
]);

pub fn bt709_to_bt2020(linear_bt709: Vec3) -> Vec3 {
    BT709_TO_BT2020 * linear_bt709
}

pub fn bt2020_to_bt709(linear_bt2020: Vec3) -> Vec3 {
    BT2020_TO_BT709 * linear_bt2020
}

pub fn bt2020_to_lms(linear_bt2020: Vec3) -> Vec3 {
    BT2020_TO_LMS * linear_bt2020
}

pub fn lms_to_bt2020(linear_lms: Vec3) -> Vec3 {
    LMS_TO_BT2020 * linear_lms
}

pub fn pq_lms_to_ictcp(pq_lms: Vec3) -> Vec3 {
    PQ_LMS_TO_ICTCP * pq_lms
}

pub fn ictcp_to_pq_lms(ictcp: Vec3) -> Vec3 {
    ICTCP_TO_PQ_LMS * ictcp
}

pub fn bt2020_to_ictcp(linear_bt2020: Vec3) -> Vec3 {
    pq_lms_to_ictcp(linear_to_pq(bt2020_to_lms(linear_bt2020)))
}

pub fn ictcp_to_bt2020(ictcp: Vec3) -> Vec3 {
    lms_to_bt2020(pq_to_linear(ictcp_to_pq_lms(ictcp)))
}

pub fn bt709_to_ictcp(linear_bt709: Vec3) -> Vec3 {
    bt2020_to_ictcp(bt709_to_bt2020(linear_bt709))
}

pub fn ictcp_to_bt709(ictcp: Vec3) -> Vec3 {
    bt2020_to_bt709(ictcp_to_bt2020(ictcp))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_round_trip() {
        for v in [0.01f32, 1.0, 100.0, 1000.0, 10000.0] {
            assert!((pq_to_linear_scalar(linear_to_pq_scalar(v)) - v).abs() <= v * 1e-3);
        }
        assert!((linear_to_pq_scalar(PQ_MAX) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn ictcp_round_trip() {
        for c in [
            Vec3::new(0.2, 0.7, 0.4),
            Vec3::new(10.0, 1.0, 0.5),
            Vec3::splat(1.0),
        ] {
            let back = ictcp_to_bt709(bt709_to_ictcp(c));
            // The BT.709/BT.2020 matrices are rounded to 4 digits.
            assert!(
                ((back - c) / c).abs().max_element() < 2e-3,
                "{c:?} -> {back:?}"
            );
        }
        // Achromatic input has no chroma.
        let grey = bt2020_to_ictcp(Vec3::splat(0.5));
        assert!(grey.y.abs() < 1e-3 && grey.z.abs() < 1e-3, "{grey:?}");
    }
}
