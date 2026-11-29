//! The sun as seen through the atmosphere.
//!
//! Ported from kajiya's `sun.hlsl` (Embark Studios, MIT OR Apache-2.0).

use crate::atmosphere::{absorb, integrate_optical_depth};
use crate::frame_constants::FrameConstants;
use crate::glam::{Vec2, Vec3, Vec4Swizzles};
use crate::math::build_orthonormal_basis;
use crate::sampling::uniform_sample_cone;

/// Direction towards the sun (HLSL `SUN_DIRECTION`).
pub fn sun_direction(frame_constants: &FrameConstants) -> Vec3 {
    frame_constants.sun_direction.xyz()
}

/// Pre-exposed sun radiance arriving from `dir`, attenuated by the
/// atmosphere.
pub fn sun_color_in_direction(frame_constants: &FrameConstants, dir: Vec3) -> Vec3 {
    20.0 * frame_constants.sun_color_multiplier.xyz()
        * frame_constants.pre_exposure
        * absorb(integrate_optical_depth(Vec3::ZERO, dir))
}

/// HLSL `SUN_COLOR`.
pub fn sun_color(frame_constants: &FrameConstants) -> Vec3 {
    sun_color_in_direction(frame_constants, sun_direction(frame_constants))
}

/// A direction towards the sun disc; `soft` samples the disc uniformly,
/// otherwise (or for a zero-size sun) the center is returned.
pub fn sample_sun_direction(frame_constants: &FrameConstants, urand: Vec2, soft: bool) -> Vec3 {
    if soft && frame_constants.sun_angular_radius_cos < 1.0 {
        let basis = build_orthonormal_basis(sun_direction(frame_constants).normalize());
        return basis * uniform_sample_cone(urand, frame_constants.sun_angular_radius_cos);
    }

    sun_direction(frame_constants)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glam::Vec4;

    fn frame_constants() -> FrameConstants {
        let mut fc: FrameConstants = bytemuck::Zeroable::zeroed();
        fc.sun_direction = Vec4::new(0.2, 0.9, 0.1, 0.0).normalize();
        fc.sun_color_multiplier = Vec4::ONE;
        fc.pre_exposure = 1.0;
        fc.sun_angular_radius_cos = 0.999;
        fc
    }

    #[test]
    fn sun_color_and_samples() {
        let fc = frame_constants();
        let c = sun_color(&fc);
        assert!(c.is_finite() && c.min_element() > 0.0 && c.max_element() <= 20.0);

        let dir = sun_direction(&fc);
        let s = sample_sun_direction(&fc, Vec2::new(0.3, 0.6), true);
        assert!((s.length() - 1.0).abs() < 1e-5);
        assert!(s.dot(dir) >= 0.999 - 1e-5);
        assert_eq!(sample_sun_direction(&fc, Vec2::new(0.3, 0.6), false), dir);

        let fc_sky = crate::atmosphere::atmosphere_default(&fc, Vec3::Y, dir);
        assert!(fc_sky.is_finite());
    }
}
