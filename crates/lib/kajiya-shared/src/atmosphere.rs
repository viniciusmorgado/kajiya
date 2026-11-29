//! Single-scattering sky (Rayleigh, Mie and an ozone absorption layer) for
//! one directional light.
//!
//! Ported from kajiya's `atmosphere_felix.hlsl` (Copyright (c) 2021 Felix
//! Westin, MIT) and `atmosphere.hlsl` (Embark Studios, MIT OR Apache-2.0).
//! Units are meters; the planet surface passes through the origin with +Y
//! up.

use crate::frame_constants::FrameConstants;
use crate::glam::{Vec2, Vec3, Vec4Swizzles};
use crate::math::{FloatExt, abs_f32, exp_vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

pub const PLANET_RADIUS: f32 = 6_371_000.0;
pub const PLANET_CENTER: Vec3 = Vec3::new(0.0, -PLANET_RADIUS, 0.0);
pub const ATMOSPHERE_HEIGHT: f32 = 100_000.0;
pub const RAYLEIGH_HEIGHT: f32 = ATMOSPHERE_HEIGHT * 0.08;
pub const MIE_HEIGHT: f32 = ATMOSPHERE_HEIGHT * 0.012;

pub const C_RAYLEIGH: Vec3 = Vec3::new(5.802e-6, 13.558e-6, 33.100e-6);
pub const C_MIE: Vec3 = Vec3::new(3.996e-6, 3.996e-6, 3.996e-6);
pub const C_OZONE: Vec3 = Vec3::new(0.650e-6, 1.881e-6, 0.085e-6);

pub const ATMOSPHERE_DENSITY: f32 = 1.0;
pub const EXPOSURE: f32 = 20.0;

/// Both ray parameters of a ray-sphere intersection, or `(-1, -1)` on a
/// miss.
pub fn sphere_intersection(
    ray_start: Vec3,
    ray_dir: Vec3,
    sphere_center: Vec3,
    sphere_radius: f32,
) -> Vec2 {
    let ray_start = ray_start - sphere_center;
    let a = ray_dir.dot(ray_dir);
    let b = 2.0 * ray_start.dot(ray_dir);
    let c = ray_start.dot(ray_start) - (sphere_radius * sphere_radius);
    let d = b * b - 4.0 * a * c;
    if d < 0.0 {
        Vec2::splat(-1.0)
    } else {
        let d = d.sqrt();
        Vec2::new(-b - d, -b + d) / (2.0 * a)
    }
}

pub fn planet_intersection(ray_start: Vec3, ray_dir: Vec3) -> Vec2 {
    sphere_intersection(ray_start, ray_dir, PLANET_CENTER, PLANET_RADIUS)
}

pub fn atmosphere_intersection(ray_start: Vec3, ray_dir: Vec3) -> Vec2 {
    sphere_intersection(
        ray_start,
        ray_dir,
        PLANET_CENTER,
        PLANET_RADIUS + ATMOSPHERE_HEIGHT,
    )
}

pub fn phase_rayleigh(costh: f32) -> f32 {
    3.0 * (1.0 + costh * costh) / (16.0 * core::f32::consts::PI)
}

/// Cornette-Shanks-like Mie phase; the HLSL default for `g` is 0.85.
pub fn phase_mie(costh: f32, g: f32) -> f32 {
    let g = g.min(0.9381);
    let k = 1.55 * g - 0.55 * g * g * g;
    let kcosth = k * costh;
    (1.0 - k * k) / ((4.0 * core::f32::consts::PI) * (1.0 - kcosth) * (1.0 - kcosth))
}

pub fn atmosphere_height(position_ws: Vec3) -> f32 {
    position_ws.distance(PLANET_CENTER) - PLANET_RADIUS
}

pub fn density_rayleigh(h: f32) -> f32 {
    (-(h / RAYLEIGH_HEIGHT).max(0.0)).exp()
}

pub fn density_mie(h: f32) -> f32 {
    (-(h / MIE_HEIGHT).max(0.0)).exp()
}

/// Ozone: a 30 km wide tent centered at 25 km.
pub fn density_ozone(h: f32) -> f32 {
    (1.0 - abs_f32(h - 25_000.0) / 15_000.0).max(0.0)
}

/// (Rayleigh, Mie, ozone) densities at height `h`.
pub fn atmosphere_density(h: f32) -> Vec3 {
    Vec3::new(density_rayleigh(h), density_mie(h), density_ozone(h))
}

/// Optical depth (total density, for Rayleigh, Mie and ozone) from
/// `ray_start` to the top of the atmosphere along `ray_dir`.
pub fn integrate_optical_depth(ray_start: Vec3, ray_dir: Vec3) -> Vec3 {
    let intersection = atmosphere_intersection(ray_start, ray_dir);
    let ray_length = intersection.y;

    const SAMPLE_COUNT: u32 = 8;
    let step_size = ray_length / SAMPLE_COUNT as f32;

    let mut optical_depth = Vec3::ZERO;

    // A `while` loop: works around spirv-cross trouble with range loops
    // (rust-gpu#739).
    let mut i = 0;
    while i < SAMPLE_COUNT {
        let local_position = ray_start + ray_dir * (i as f32 + 0.5) * step_size;
        let local_height = atmosphere_height(local_position);
        optical_depth += atmosphere_density(local_height) * step_size;
        i += 1;
    }

    optical_depth
}

/// Transmittance for an optical depth. Mie absorbs about 10% more than it
/// scatters.
pub fn absorb(optical_depth: Vec3) -> Vec3 {
    exp_vec3(
        -(optical_depth.x * C_RAYLEIGH + optical_depth.y * C_MIE * 1.1 + optical_depth.z * C_OZONE)
            * ATMOSPHERE_DENSITY,
    )
}

/// In-scattered light along a ray for one directional light, and the
/// transmittance along the same ray.
pub fn integrate_scattering(
    mut ray_start: Vec3,
    ray_dir: Vec3,
    mut ray_length: f32,
    light_dir: Vec3,
    light_color: Vec3,
) -> (Vec3, Vec3) {
    // Samples are spaced exponentially closer to the camera, which
    // converges faster from the ground (but breaks views from space).
    const SAMPLE_DISTRIBUTION_EXPONENT: f32 = 5.0;

    let intersection = atmosphere_intersection(ray_start, ray_dir);
    ray_length = ray_length.min(intersection.y);
    if intersection.x > 0.0 {
        // Advance the ray to the atmosphere entry point.
        ray_start += ray_dir * intersection.x;
        ray_length -= intersection.x;
    }

    let costh = ray_dir.dot(light_dir);
    let phase_r = phase_rayleigh(costh);
    let phase_m = phase_mie(costh, 0.85);

    const SAMPLE_COUNT: u32 = 16;

    let mut optical_depth = Vec3::ZERO;
    let mut rayleigh = Vec3::ZERO;
    let mut mie = Vec3::ZERO;

    let mut prev_ray_time = 0.0f32;

    let mut i = 1;
    while i <= SAMPLE_COUNT {
        let ray_time =
            (i as f32 / SAMPLE_COUNT as f32).powf(SAMPLE_DISTRIBUTION_EXPONENT) * ray_length;
        // Exponentially distributed samples need a per-sample step size.
        let step_size = ray_time - prev_ray_time;

        let local_position = ray_start + ray_dir * prev_ray_time.lerp(ray_time, 0.5);
        let local_height = atmosphere_height(local_position);
        let local_density = atmosphere_density(local_height);

        optical_depth += local_density * step_size;

        // Transmittance from `ray_start` to `local_position`...
        let view_transmittance = absorb(optical_depth);
        // ...and of the light reaching `local_position`.
        let light_transmittance = absorb(integrate_optical_depth(local_position, light_dir));

        rayleigh +=
            view_transmittance * light_transmittance * phase_r * local_density.x * step_size;
        mie += view_transmittance * light_transmittance * phase_m * local_density.y * step_size;

        prev_ray_time = ray_time;
        i += 1;
    }

    let transmittance = absorb(optical_depth);
    let scattering = (rayleigh * C_RAYLEIGH + mie * C_MIE) * light_color * EXPOSURE;
    (scattering, transmittance)
}

/// The sky radiance in direction `wi` for a sun in `light_dir`, with the
/// frame's ambient term, sun color and pre-exposure applied.
pub fn atmosphere_default(frame_constants: &FrameConstants, wi: Vec3, light_dir: Vec3) -> Vec3 {
    let (scattering, _transmittance) =
        integrate_scattering(Vec3::ZERO, wi, f32::INFINITY, light_dir, Vec3::ONE);
    (frame_constants.sky_ambient.xyz() + frame_constants.sun_color_multiplier.xyz() * scattering)
        * frame_constants.pre_exposure
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sky_is_finite_and_blue() {
        let sun = Vec3::new(0.3, 0.8, 0.1).normalize();
        let (sky, transmittance) =
            integrate_scattering(Vec3::ZERO, Vec3::Y, f32::INFINITY, sun, Vec3::ONE);
        assert!(sky.is_finite() && sky.min_element() > 0.0, "{sky:?}");
        assert!(sky.z > sky.x, "zenith should be blue: {sky:?}");
        assert!(transmittance.cmple(Vec3::ONE).all() && transmittance.min_element() > 0.5);

        let horizon = integrate_scattering(Vec3::ZERO, Vec3::X, f32::INFINITY, sun, Vec3::ONE).0;
        assert!(horizon.is_finite());
        let below = integrate_scattering(Vec3::ZERO, Vec3::NEG_Y, f32::INFINITY, sun, Vec3::ONE).0;
        assert!(below.is_finite());
    }

    #[test]
    fn sun_transmittance_drops_towards_the_horizon() {
        let zenith = absorb(integrate_optical_depth(Vec3::ZERO, Vec3::Y));
        let low = absorb(integrate_optical_depth(
            Vec3::ZERO,
            Vec3::new(1.0, 0.05, 0.0).normalize(),
        ));
        assert!(zenith.is_finite() && low.is_finite());
        assert!(low.max_element() < zenith.min_element());
        // Red survives a long path better than blue.
        assert!(low.x > low.z);
    }
}
