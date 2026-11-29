//! Interpolation curves and reconstruction kernels.
//!
//! Ported from kajiya's `curve.hlsl`, `color/math.hlsl` and the kernels of
//! `unjitter_taa.hlsl` (Embark Studios, MIT OR Apache-2.0).

use crate::glam::Vec4;
use crate::math::abs_f32;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

/// Hermite blend of four samples with Catmull-Rom tangents; `t` in `[0, 1]`
/// goes from `b` to `c`.
pub fn cubic_hermite(a: Vec4, b: Vec4, c: Vec4, d: Vec4, t: f32) -> Vec4 {
    let t2 = t * t;
    let t3 = t * t * t;
    let aa = -a / 2.0 + (3.0 * b) / 2.0 - (3.0 * c) / 2.0 + d / 2.0;
    let bb = a - (5.0 * b) / 2.0 + 2.0 * c - d / 2.0;
    let cc = -a / 2.0 + c / 2.0;
    let dd = b;
    aa * t3 + bb * t2 + cc * t + dd
}

/// Scalar Catmull-Rom spline through `v1` (at `x = 0`) and `v2` (at `x = 1`).
pub fn catmull_rom(x: f32, v0: f32, v1: f32, v2: f32, v3: f32) -> f32 {
    let c2 = -0.5 * v0 + 0.5 * v2;
    let c3 = v0 + -2.5 * v1 + 2.0 * v2 + -0.5 * v3;
    let c4 = -0.5 * v0 + 1.5 * v1 + -1.5 * v2 + 0.5 * v3;
    ((c4 * x + c3) * x + c2) * x + v1
}

/// Mitchell-Netravali filter with B = C = 1/3.
pub fn mitchell_netravali(x: f32) -> f32 {
    const B: f32 = 1.0 / 3.0;
    const C: f32 = 1.0 / 3.0;

    let ax = abs_f32(x);
    if ax < 1.0 {
        ((12.0 - 9.0 * B - 6.0 * C) * ax * ax * ax
            + (-18.0 + 12.0 * B + 6.0 * C) * ax * ax
            + (6.0 - 2.0 * B))
            / 6.0
    } else if ax < 2.0 {
        ((-B - 6.0 * C) * ax * ax * ax
            + (6.0 * B + 30.0 * C) * ax * ax
            + (-12.0 * B - 48.0 * C) * ax
            + (8.0 * B + 24.0 * C))
            / 6.0
    } else {
        0.0
    }
}

/// Normalized sinc. Like the HLSL original, returns 1 for every `x < 1e-5`
/// (callers pass distances).
pub fn sinc(x: f32) -> f32 {
    if x < 1e-5 {
        1.0
    } else {
        let px = core::f32::consts::PI * x;
        px.sin() / px
    }
}

pub fn lanczos(x: f32, a: f32) -> f32 {
    if -a < x && x < a {
        sinc(x) * sinc(x / a)
    } else {
        0.0
    }
}

/// Smooth roll-off of `x` towards `max_val`; `p` controls the knee.
pub fn soft_shoulder(x: f32, max_val: f32, p: f32) -> f32 {
    x / ((x / max_val).powf(p) + 1.0).powf(1.0 / p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splines_interpolate_their_middle_points() {
        let (a, b, c, d) = (
            Vec4::splat(1.0),
            Vec4::splat(2.0),
            Vec4::splat(4.0),
            Vec4::splat(3.0),
        );
        assert_eq!(cubic_hermite(a, b, c, d, 0.0), b);
        assert!((cubic_hermite(a, b, c, d, 1.0) - c).abs().max_element() < 1e-6);
        assert_eq!(catmull_rom(0.0, 1.0, 2.0, 4.0, 3.0), 2.0);
        assert!((catmull_rom(1.0, 1.0, 2.0, 4.0, 3.0) - 4.0).abs() < 1e-6);
        // Both are the same Catmull-Rom spline.
        assert!(
            (catmull_rom(0.3, 1.0, 2.0, 4.0, 3.0) - cubic_hermite(a, b, c, d, 0.3).x).abs() < 1e-6
        );
    }

    #[test]
    fn kernels() {
        // Mitchell-Netravali is a partition of unity.
        for f in [0.0f32, 0.25, 0.5] {
            let sum: f32 = (-2..=2).map(|i| mitchell_netravali(i as f32 - f)).sum();
            assert!((sum - 1.0).abs() < 1e-5, "{f}: {sum}");
        }
        assert_eq!(mitchell_netravali(2.5), 0.0);
        assert!(sinc(1.0).abs() < 1e-6);
        assert_eq!(lanczos(0.0, 3.0), 1.0);
        assert_eq!(lanczos(3.0, 3.0), 0.0);
        assert!(soft_shoulder(1e6, 2.0, 4.0) < 2.0 + 1e-3);
    }
}
