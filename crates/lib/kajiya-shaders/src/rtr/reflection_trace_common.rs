//! The reflection ray tracer shared by `reflection_rgen` and
//! `reflection_validate_rgen`: traces one G-buffer ray and shades its hit
//! with the sun, the emissive term, the screen-space diffuse GI (when the
//! hit is on screen), the triangle lights and the irradiance cache; misses
//! return the sky.
//!
//! Ported from kajiya's `rtr/reflection_trace_common.inc.hlsl` (Embark
//! Studios, MIT OR Apache-2.0). kajiya's `USE_WORLD_RADIANCE_CACHE` is 0,
//! so the far-field query is dropped (a miss always samples the sky), and
//! so are the debug switches (`COLOR_CODE_GROUND_SKY_BLACK_WHITE`).

use crate::ircache::{IrcacheBuffers, IrcacheLookupParams};
use crate::rtr::{gbuffer_from_texel, load};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::{hash1_mut, uint_to_u01_float};
use crate::shared::lights::{TriangleLight, sample_triangle_light};
use crate::shared::math::consts::M_PI;
use crate::shared::math::{build_orthonormal_basis, cs_to_uv, inverse_depth_relative_diff};
use crate::shared::prelude::*;
use crate::shared::rt::{GbufferRayPayload, GbufferRaytrace, RayDesc, ShadowRayPayload};
use crate::shared::sun::{sample_sun_direction, sun_color};
use crate::sky::TexCube;
use crate::util::bindless::{BindlessTextures, layered_brdf_from_gbuffer_ndotv};
use crate::util::image::Tex2d;
use crate::util::rt::{rt_is_shadowed, trace_gbuffer};
use spirv_std::Sampler;
use spirv_std::ray_tracing::AccelerationStructure;

pub use crate::rtr::SKY_DIST;

const USE_SOFT_SHADOWS: bool = true;

/// Jitter the reflection rays over frames.
pub const USE_TEMPORAL_JITTER: bool = true;

/// Should be off when iterating on reflections, but is a good idea for
/// shipping anything. Turns on the aggressive secondary roughness bias and
/// the larger BRDF sampling bias below.
const USE_HEAVY_BIAS: bool = true;

/// Strongly reduces the roughness of secondary hits.
const USE_AGGRESSIVE_SECONDARY_ROUGHNESS_BIAS: bool = USE_HEAVY_BIAS;

/// BRDF sampling bias (towards the lobe center).
pub const SAMPLING_BIAS: f32 = if USE_HEAVY_BIAS { 0.15 } else { 0.05 };

const USE_IRCACHE: bool = true;

/// Should be off when using dedicated specular lighting passes in addition
/// to the reflections.
const USE_EMISSIVE: bool = true;
const USE_LIGHTS: bool = true;

const USE_SCREEN_GI_REPROJECTION: bool = true;

pub struct RtrTraceResult {
    pub total_radiance: Vec3,
    pub hit_t: f32,
    pub hit_normal_vs: Vec3,
}

/// Traces `outgoing_ray` from a surface of `roughness` and returns the
/// radiance coming back along it.
///
/// The resources are separate arguments: a struct holding references to
/// images is not valid SPIR-V for Vulkan.
pub fn trace_reflection(
    gbuffer_tex: &Tex2d,
    depth_tex: &Tex2d,
    rtdgi_tex: &Tex2d,
    sky_cube_tex: &TexCube,
    sampler_nnc: &Sampler,
    sampler_llr: &Sampler,
    sampler_lnc: &Sampler,
    bindless_textures: &BindlessTextures,
    triangle_lights: &[TriangleLight],
    frame_constants: &FrameConstants,
    acceleration_structure: &AccelerationStructure,
    gbuffer_tex_size: Vec4,
    ircache: &mut IrcacheBuffers<'_>,
    roughness: f32,
    rng: &mut u32,
    outgoing_ray: RayDesc,
    gbuffer_payload: &mut GbufferRayPayload,
    shadow_payload: &mut ShadowRayPayload,
) -> RtrTraceResult {
    let roughness_bias = if USE_AGGRESSIVE_SECONDARY_ROUGHNESS_BIAS {
        roughness
    } else {
        0.5 * roughness
    };

    // See the note in `resolve`.
    let reflected_cone_spread_angle = roughness.sqrt() * 0.05;

    let ray_cone = frame_constants
        .pixel_ray_cone_from_image_height(gbuffer_tex_size.y)
        .propagate(
            reflected_cone_spread_angle,
            (outgoing_ray.origin - frame_constants.eye_position()).length(),
        );

    let primary_hit = trace_gbuffer(
        &GbufferRaytrace::with_ray(outgoing_ray)
            .with_cone(ray_cone)
            .with_cull_back_faces(false)
            .with_path_length(1),
        acceleration_structure,
        gbuffer_payload,
    );

    if primary_hit.is_hit {
        let mut gbuffer = primary_hit.gbuffer_packed.unpack();
        gbuffer.roughness = gbuffer.roughness + (1.0 - gbuffer.roughness) * roughness_bias;
        let tangent_to_world = build_orthonormal_basis(gbuffer.normal);
        let world_to_tangent = tangent_to_world.transpose();
        let wo = world_to_tangent * -outgoing_ray.direction;
        let brdf = layered_brdf_from_gbuffer_ndotv(bindless_textures, sampler_lnc, &gbuffer, wo.z);

        // Project the hit into clip space, and check if it's on screen.
        let primary_hit_cs = frame_constants.position_world_to_sample(primary_hit.position);
        let primary_hit_uv = cs_to_uv(primary_hit_cs.xy());
        let depth_sample: Vec4 = depth_tex.sample_by_lod(*sampler_nnc, primary_hit_uv, 0.0);
        let primary_hit_screen_depth = depth_sample.x;
        let gbuffer_extent = IVec2::new(gbuffer_tex_size.x as i32, gbuffer_tex_size.y as i32);
        let screen_px = (primary_hit_uv * gbuffer_tex_size.xy()).as_ivec2();
        let primary_hit_screen_normal_ws =
            gbuffer_from_texel(load(gbuffer_tex, screen_px, gbuffer_extent)).unpack_normal();
        let is_on_screen = primary_hit_cs.x.abs() < 1.0
            && primary_hit_cs.y.abs() < 1.0
            && inverse_depth_relative_diff(primary_hit_cs.z, primary_hit_screen_depth) < 5e-3
            && primary_hit_screen_normal_ws.dot(-outgoing_ray.direction) > 0.0
            && primary_hit_screen_normal_ws.dot(gbuffer.normal) > 0.7;

        let mut total_radiance = Vec3::ZERO;

        // Sun
        {
            let urand = Vec2::new(
                uint_to_u01_float(hash1_mut(rng)),
                uint_to_u01_float(hash1_mut(rng)),
            );
            let to_light_norm = sample_sun_direction(frame_constants, urand, USE_SOFT_SHADOWS);

            let is_shadowed = rt_is_shadowed(
                acceleration_structure,
                RayDesc::new(primary_hit.position, to_light_norm, 1e-4, SKY_DIST),
                shadow_payload,
            );

            let wi = world_to_tangent * to_light_norm;
            let brdf_value = brdf.evaluate(wo, wi) * wi.z.max(0.0);
            let light_radiance = if is_shadowed {
                Vec3::ZERO
            } else {
                sun_color(frame_constants)
            };
            total_radiance += brdf_value * light_radiance;
        }

        let reflected_normal_vs = frame_constants.direction_world_to_view(gbuffer.normal);

        if USE_EMISSIVE {
            total_radiance += gbuffer.emissive;
        }

        if USE_SCREEN_GI_REPROJECTION && is_on_screen {
            let reprojected: Vec4 = rtdgi_tex.sample_by_lod(*sampler_nnc, primary_hit_uv, 0.0);
            let reprojected_radiance = reprojected.xyz() * frame_constants.pre_exposure_delta;
            total_radiance += reprojected_radiance * gbuffer.albedo;
        } else {
            if USE_LIGHTS {
                let urand = Vec2::new(
                    uint_to_u01_float(hash1_mut(rng)),
                    uint_to_u01_float(hash1_mut(rng)),
                );

                let mut light_idx = 0;
                while light_idx < frame_constants.triangle_light_count {
                    let triangle_light = triangle_lights[light_idx as usize];
                    let light_sample = sample_triangle_light(triangle_light.as_triangle(), urand);
                    let shadow_ray_origin = primary_hit.position;
                    let to_light_ws = light_sample.pos - shadow_ray_origin;
                    let dist_to_light2 = to_light_ws.dot(to_light_ws);
                    let to_light_norm_ws = to_light_ws / dist_to_light2.sqrt();

                    let to_psa_metric = to_light_norm_ws.dot(gbuffer.normal).max(0.0)
                        * to_light_norm_ws.dot(-light_sample.normal).max(0.0)
                        / dist_to_light2;

                    if to_psa_metric > 0.0 {
                        let is_shadowed = rt_is_shadowed(
                            acceleration_structure,
                            RayDesc::new(
                                shadow_ray_origin,
                                to_light_norm_ws,
                                1e-4,
                                dist_to_light2.sqrt() - 2e-4,
                            ),
                            shadow_payload,
                        );

                        // A diffuse approximation of the bounce (kajiya's
                        // `#if 1` branch; the BRDF evaluation is off there).
                        let bounce_albedo = gbuffer.albedo.lerp(Vec3::ONE, 0.04);
                        let brdf_value = bounce_albedo * to_psa_metric / M_PI;

                        if !is_shadowed {
                            total_radiance +=
                                triangle_light.radiance() * brdf_value / light_sample.pdf.value;
                        }
                    }
                    light_idx += 1;
                }
            }

            if USE_IRCACHE {
                let cone_width = ray_cone.propagate(0.0, primary_hit.ray_t).width;

                let gi = IrcacheLookupParams::create(
                    outgoing_ray.origin,
                    primary_hit.position,
                    gbuffer.normal,
                )
                .with_query_rank(1)
                .with_stochastic_interpolation(cone_width < 0.1)
                .lookup(ircache, frame_constants, rng);

                total_radiance += gi * gbuffer.albedo;
            }
        }

        return RtrTraceResult {
            total_radiance,
            hit_t: primary_hit.ray_t,
            hit_normal_vs: reflected_normal_vs,
        };
    }

    let far_gi: Vec4 = sky_cube_tex.sample_by_lod(*sampler_llr, outgoing_ray.direction, 0.0);

    RtrTraceResult {
        total_radiance: far_gi.xyz(),
        hit_t: SKY_DIST,
        hit_normal_vs: -frame_constants.direction_world_to_view(outgoing_ray.direction),
    }
}
