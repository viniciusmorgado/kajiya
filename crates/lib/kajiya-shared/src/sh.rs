//! Order-1 (L0 + L1, four coefficients) real spherical harmonics.
//!
//! Ported from kajiya's `sh.hlsl` (Embark Studios, MIT OR Apache-2.0),
//! itself based on github.com/sebh/HLSL-Spherical-Harmonics. Coefficient
//! order is (L0, L1 y, L1 z, L1 x).

// Coefficients copied verbatim from the reference implementation.
#![allow(clippy::excessive_precision)]

use crate::glam::Vec3;
use crate::glam::Vec4;

/// SH basis functions evaluated in direction `dir`.
pub fn sh_eval(dir: Vec3) -> Vec4 {
    Vec4::new(
        0.28209479177387814347403972578039,
        -0.48860251190291992158638462283836 * dir.y,
        0.48860251190291992158638462283836 * dir.z,
        -0.48860251190291992158638462283836 * dir.x,
    )
}

/// SH projection of a clamped cosine lobe around `dir`.
pub fn sh_eval_cosine_lobe(dir: Vec3) -> Vec4 {
    Vec4::new(
        0.8862269254527580137,
        -1.0233267079464884885 * dir.y,
        1.0233267079464884885 * dir.z,
        -1.0233267079464884885 * dir.x,
    )
}

/// Convolves radiance SH with the clamped cosine lobe, giving irradiance.
pub fn sh_diffuse_convolution(sh: Vec4) -> Vec4 {
    Vec4::new(
        sh.x * core::f32::consts::PI,
        sh.y * 2.0943951023931954923,
        sh.z * 2.0943951023931954923,
        sh.w * 2.0943951023931954923,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic, roughly uniform directions (Fibonacci sphere).
    fn sphere_points(n: u32) -> impl Iterator<Item = Vec3> {
        (0..n).map(move |i| {
            let z = 1.0 - (2.0 * i as f32 + 1.0) / n as f32;
            let r = (1.0 - z * z).sqrt();
            let phi = i as f32 * crate::math::consts::GOLDEN_ANGLE;
            Vec3::new(r * phi.cos(), r * phi.sin(), z)
        })
    }

    fn project(f: impl Fn(Vec3) -> f32) -> Vec4 {
        const N: u32 = 4096;
        let weight = 4.0 * core::f32::consts::PI / N as f32;
        sphere_points(N).map(|d| sh_eval(d) * f(d) * weight).sum()
    }

    #[test]
    fn projection_round_trip_of_linear_function() {
        // A linear function of the direction lives entirely in L0 + L1.
        let f = |d: Vec3| 0.7 + d.dot(Vec3::new(0.2, -0.3, 0.5));
        let sh = project(f);
        for d in sphere_points(17) {
            assert!((sh.dot(sh_eval(d)) - f(d)).abs() < 1e-3, "{d:?}");
        }
    }

    #[test]
    fn cosine_lobe_and_convolution() {
        // Projecting max(0, cos) gives the analytic cosine lobe coefficients.
        let n = Vec3::new(0.3, 0.4, -0.5).normalize();
        let lobe = project(|d| d.dot(n).max(0.0));
        assert!(
            (lobe - sh_eval_cosine_lobe(n)).abs().max_element() < 2e-3,
            "{lobe:?}"
        );

        // Uniform radiance of 1 gives irradiance pi in every direction.
        let irradiance = sh_diffuse_convolution(project(|_| 1.0));
        for d in sphere_points(9) {
            assert!((irradiance.dot(sh_eval(d)) - core::f32::consts::PI).abs() < 1e-3);
        }

        // Convolution agrees with integrating radiance * cosine directly.
        let radiance = |d: Vec3| 0.5 + d.dot(Vec3::new(0.1, 0.4, -0.2));
        let conv = sh_diffuse_convolution(project(radiance));
        let direct: f32 = {
            const N: u32 = 4096;
            let w = 4.0 * core::f32::consts::PI / N as f32;
            sphere_points(N)
                .map(|d| radiance(d) * d.dot(n).max(0.0) * w)
                .sum()
        };
        assert!(
            (conv.dot(sh_eval(n)) - direct).abs() < 1e-2,
            "{} vs {direct}",
            conv.dot(sh_eval(n))
        );
    }
}
