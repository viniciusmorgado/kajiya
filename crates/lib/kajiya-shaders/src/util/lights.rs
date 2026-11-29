//! Triangle lights at secondary hits.
//!
//! The tracers pick one light per shading point and trace one shadow ray:
//! [`sample_triangle_lights`] and [`sample_one_triangle_light`] choose it by
//! resampled importance sampling
//! ([`select_triangle_light`](crate::shared::lights::select_triangle_light)),
//! so the cost does not grow with the number of lights.
//! [`sample_one_triangle_light_uniform`] draws it uniformly, for the
//! reference path tracer.

use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::{hash1_mut, uint_to_u01_float};
use crate::shared::layered_brdf::LayeredBrdf;
use crate::shared::lights::{TriangleLight, sample_triangle_light, select_triangle_light};
use crate::shared::prelude::*;
use crate::shared::rt::{RayDesc, ShadowRayPayload};
use crate::util::rt::rt_is_shadowed;
use spirv_std::ray_tracing::AccelerationStructure;

/// The light one triangle light sample brings to a shading point.
#[derive(Clone, Copy)]
pub struct TriangleLightSample {
    /// Unit direction towards the light sample.
    pub to_light_norm: Vec3,
    /// `Le * cos_surface * cos_light / distance²` over the probability of
    /// the sample, zero when shadowed: multiply by the BRDF.
    pub radiance: Vec3,
}

/// One triangle light, chosen by RIS among the first
/// `frame_constants.triangle_light_count` `triangle_lights`, and one shadow
/// ray from `position`, starting at `t_min` and stopping `t_max_offset`
/// before the light.
#[allow(clippy::too_many_arguments)]
pub fn sample_triangle_lights(
    acceleration_structure: &AccelerationStructure,
    shadow_payload: &mut ShadowRayPayload,
    frame_constants: &FrameConstants,
    triangle_lights: &[TriangleLight],
    position: Vec3,
    normal: Vec3,
    t_min: f32,
    t_max_offset: f32,
    rng: &mut u32,
) -> TriangleLightSample {
    let selection = select_triangle_light(
        triangle_lights,
        frame_constants.triangle_light_count,
        position,
        normal,
        rng,
    );

    let mut radiance = Vec3::ZERO;
    let t_max = selection.distance - t_max_offset;
    // Only valid rays: a light closer than the offsets (or any NaN) would make
    // `t_max < t_min`, which the ray tracing API does not allow.
    if selection.contribution.cmpgt(Vec3::ZERO).any()
        && t_max > t_min
        && selection.to_light_norm.is_finite()
    {
        let is_shadowed = rt_is_shadowed(
            acceleration_structure,
            RayDesc::new(position, selection.to_light_norm, t_min, t_max),
            shadow_payload,
        );
        if !is_shadowed {
            radiance = selection.contribution;
        }
    }

    TriangleLightSample {
        to_light_norm: selection.to_light_norm,
        radiance,
    }
}

/// The light arriving at `position` (with shading `normal`) from one
/// emissive triangle chosen by RIS, through `brdf`; zero without triangle
/// lights or when shadowed. `world_to_tangent` and `wo` are in the shading
/// frame of `normal`.
#[allow(clippy::too_many_arguments)]
pub fn sample_one_triangle_light(
    acceleration_structure: &AccelerationStructure,
    shadow_payload: &mut ShadowRayPayload,
    frame_constants: &FrameConstants,
    triangle_lights: &[TriangleLight],
    position: Vec3,
    normal: Vec3,
    world_to_tangent: Mat3,
    wo: Vec3,
    brdf: &LayeredBrdf,
    rng: &mut u32,
) -> Vec3 {
    let light = sample_triangle_lights(
        acceleration_structure,
        shadow_payload,
        frame_constants,
        triangle_lights,
        position,
        normal,
        1e-3,
        2e-3,
        rng,
    );
    if light.radiance.cmpgt(Vec3::ZERO).any() {
        light.radiance * brdf.evaluate(wo, world_to_tangent * light.to_light_norm)
    } else {
        Vec3::ZERO
    }
}

/// Like [`sample_one_triangle_light`], with the light drawn uniformly
/// (kajiya's original sampling), for the reference path tracer.
#[allow(clippy::too_many_arguments)]
pub fn sample_one_triangle_light_uniform(
    acceleration_structure: &AccelerationStructure,
    shadow_payload: &mut ShadowRayPayload,
    frame_constants: &FrameConstants,
    triangle_lights: &[TriangleLight],
    position: Vec3,
    normal: Vec3,
    world_to_tangent: Mat3,
    wo: Vec3,
    brdf: &LayeredBrdf,
    rng: &mut u32,
) -> Vec3 {
    let light_count = frame_constants.triangle_light_count;
    if light_count == 0 {
        return Vec3::ZERO;
    }

    let light_selection_pmf = 1.0 / light_count as f32;
    let light_idx = hash1_mut(rng) % light_count;
    let urand = Vec2::new(
        uint_to_u01_float(hash1_mut(rng)),
        uint_to_u01_float(hash1_mut(rng)),
    );

    let triangle_light = triangle_lights[light_idx as usize];
    let light_sample = sample_triangle_light(triangle_light.as_triangle(), urand);
    let to_light_ws = light_sample.pos - position;
    let dist_to_light2 = to_light_ws.dot(to_light_ws);
    let to_light_norm_ws = to_light_ws / dist_to_light2.sqrt();

    let to_psa_metric = to_light_norm_ws.dot(normal).max(0.0)
        * to_light_norm_ws.dot(-light_sample.normal).max(0.0)
        / dist_to_light2;

    if to_psa_metric > 0.0 {
        let wi = world_to_tangent * to_light_norm_ws;

        let is_shadowed = rt_is_shadowed(
            acceleration_structure,
            RayDesc::new(
                position,
                to_light_norm_ws,
                1e-3,
                dist_to_light2.sqrt() - 2e-3,
            ),
            shadow_payload,
        );

        if !is_shadowed {
            return triangle_light.radiance() * brdf.evaluate(wo, wi) / light_sample.pdf.value
                * to_psa_metric
                / light_selection_pmf;
        }
    }

    Vec3::ZERO
}
