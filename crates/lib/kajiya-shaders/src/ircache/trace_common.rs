//! The path tracing shared by the irradiance cache's validation and trace
//! passes: one ray from a cache entry, lit by the sun, emissive surfaces,
//! one triangle light, and the cache itself at the hit point.
//!
//! Ported from kajiya's `ircache/ircache_trace_common.inc.hlsl` (Embark
//! Studios, MIT OR Apache-2.0). kajiya compiles it with
//! `USE_WORLD_RADIANCE_CACHE 0`, so the world radiance cache far field is
//! always a miss and its query is not ported here.

use crate::ircache::{IrcacheBuffers, IrcacheLookupParams};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::{hash1_mut, uint_to_u01_float};
use crate::shared::layered_brdf::LayeredBrdf;
use crate::shared::lights::{TriangleLight, sample_triangle_light};
use crate::shared::math::build_orthonormal_basis;
use crate::shared::math::consts::FLT_MAX;
use crate::shared::mesh::Vertex;
use crate::shared::passes::ircache::{SampleParams, ircache_entry_life_to_rank};
use crate::shared::prelude::*;
use crate::shared::ray_cone::RayCone;
use crate::shared::rt::{GbufferRayPayload, GbufferRaytrace, RayDesc, ShadowRayPayload};
use crate::shared::sun::{sun_color, sun_direction};
use crate::sky::TexCube;
use crate::util::bindless::{BindlessTextures, layered_brdf_from_gbuffer_ndotv};
use crate::util::rt::{rt_is_shadowed, trace_gbuffer};
use spirv_std::Sampler;
use spirv_std::ray_tracing::AccelerationStructure;

/// Reduces feedback loops due to the spherical traces (a hack: dims the
/// result a bit and adds variance; maybe unneeded with precise lookups).
pub const USE_SELF_LIGHTING_LIMITER: bool = true;

/// Rough-smooth-rough specular paths are a major source of fireflies: bias
/// the roughness of path vertices following rough reflections.
const FIREFLY_SUPPRESSION: bool = true;
const USE_LIGHTS: bool = true;
const USE_EMISSIVE: bool = true;
const SAMPLE_IRCACHE_AT_LAST_VERTEX: bool = true;
const MAX_PATH_LENGTH: u32 = 1;

fn pack_dist(x: f32) -> f32 {
    x.min(1.0)
}

/// The light arriving at `position` (with shading `normal`) from one
/// randomly selected emissive triangle, through `brdf`, divided by the
/// selection and area pdfs; zero without triangle lights or when shadowed.
/// `world_to_tangent` and `wo` are in the shading frame of `normal`.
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
    let shadow_ray_origin = position;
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
                shadow_ray_origin,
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

/// The resources [`ircache_trace`] reads. (Plain parameters: a struct
/// holding references to images, samplers or the TLAS is not valid
/// SPIR-V, unlike [`IrcacheBuffers`], which only holds buffers.)
#[derive(Clone, Copy)]
pub struct IrcacheTraceResources<'a> {
    pub frame_constants: &'a FrameConstants,
    pub triangle_lights: &'a [TriangleLight],
}

pub struct IrcacheTraceResult {
    pub incident_radiance: Vec3,
    pub direction: Vec3,
    pub hit_pos: Vec3,
}

fn sample_environment_light(sky_cube_tex: &TexCube, sampler_llr: &Sampler, dir: Vec3) -> Vec3 {
    let v: Vec4 = sky_cube_tex.sample_by_lod(*sampler_llr, dir, 0.0);
    v.xyz()
}

/// Traces the sample `sample_params` of the entry; the cache lookup at the
/// last vertex reads `aux_buf` (kajiya's `IRCACHE_LOOKUP_PRECISE`).
#[allow(clippy::too_many_arguments)]
pub fn ircache_trace(
    acceleration_structure: &AccelerationStructure,
    gbuffer_payload: &mut GbufferRayPayload,
    shadow_payload: &mut ShadowRayPayload,
    bindless_textures: &BindlessTextures,
    sampler_lnc: &Sampler,
    sampler_llr: &Sampler,
    sky_cube_tex: &TexCube,
    res: IrcacheTraceResources<'_>,
    bufs: &mut IrcacheBuffers<'_>,
    aux_buf: &[Vec4],
    entry: Vertex,
    sample_params: SampleParams,
    life: u32,
) -> IrcacheTraceResult {
    let frame_constants = res.frame_constants;
    let mut rng = sample_params.rng();

    let mut outgoing_ray = RayDesc::new(entry.position, sample_params.direction(), 0.0, FLT_MAX);

    let mut result = IrcacheTraceResult {
        incident_radiance: Vec3::ZERO,
        direction: outgoing_ray.direction,
        hit_pos: Vec3::ZERO,
    };

    // (The world radiance cache far field is compiled out: always a miss.)

    let mut throughput = Vec3::ONE;
    let mut roughness_bias = 0.5;

    let mut irradiance_sum = Vec3::ZERO;
    let mut hit_dist_wt = Vec2::ZERO;

    let mut path_length = 0;
    while path_length < MAX_PATH_LENGTH {
        let primary_hit = trace_gbuffer(
            &GbufferRaytrace::with_ray(outgoing_ray)
                .with_cone(RayCone::from_spread_angle(0.1))
                .with_cull_back_faces(false)
                .with_path_length(path_length + 1), // +1: this is indirect light
            acceleration_structure,
            gbuffer_payload,
        );

        if primary_hit.is_hit {
            if path_length == 0 {
                result.hit_pos = primary_hit.position;
            }

            let to_light_norm = sun_direction(frame_constants);

            let is_shadowed = rt_is_shadowed(
                acceleration_structure,
                RayDesc::new(primary_hit.position, to_light_norm, 1e-4, FLT_MAX),
                shadow_payload,
            );

            if path_length == 0 {
                hit_dist_wt += Vec2::new(pack_dist(primary_hit.ray_t), 1.0);
            }

            let gbuffer = primary_hit.gbuffer_packed.unpack();

            let tangent_to_world = build_orthonormal_basis(gbuffer.normal);
            let world_to_tangent = tangent_to_world.transpose();
            let wi = world_to_tangent * to_light_norm;

            let mut wo = world_to_tangent * -outgoing_ray.direction;

            // Shading normals facing away from the outgoing ray: flip the
            // ray along the normal, so the reflection's curvature
            // continues, if more slowly.
            if wo.z < 0.0 {
                wo.z *= -0.25;
                wo = wo.normalize();
            }

            let mut brdf =
                layered_brdf_from_gbuffer_ndotv(bindless_textures, sampler_lnc, &gbuffer, wo.z);

            if FIREFLY_SUPPRESSION {
                brdf.specular_brdf.roughness =
                    brdf.specular_brdf.roughness.lerp(1.0, roughness_bias);
            }

            let brdf_value = brdf.evaluate_directional_light(wo, wi);
            let light_radiance = if is_shadowed {
                Vec3::ZERO
            } else {
                sun_color(frame_constants)
            };
            irradiance_sum += throughput * brdf_value * light_radiance * wi.z.max(0.0);

            if USE_EMISSIVE {
                irradiance_sum += gbuffer.emissive * throughput;
            }

            if USE_LIGHTS {
                irradiance_sum += throughput
                    * sample_one_triangle_light(
                        acceleration_structure,
                        shadow_payload,
                        frame_constants,
                        res.triangle_lights,
                        primary_hit.position,
                        gbuffer.normal,
                        world_to_tangent,
                        wo,
                        &brdf,
                        &mut rng,
                    );
            }

            if SAMPLE_IRCACHE_AT_LAST_VERTEX && path_length + 1 == MAX_PATH_LENGTH {
                irradiance_sum += IrcacheLookupParams::create(
                    entry.position,
                    primary_hit.position,
                    gbuffer.normal,
                )
                .with_query_rank(1 + ircache_entry_life_to_rank(life))
                .lookup_precise(bufs, aux_buf, frame_constants, &mut rng)
                    * throughput
                    * gbuffer.albedo;
            }

            let urand = Vec3::new(
                uint_to_u01_float(hash1_mut(&mut rng)),
                uint_to_u01_float(hash1_mut(&mut rng)),
                uint_to_u01_float(hash1_mut(&mut rng)),
            );

            let brdf_sample = brdf.sample(wo, urand);

            // (kajiya: "TODO: investigate NaNs here".)
            if brdf_sample.is_valid() && !brdf_sample.value_over_pdf.x.is_nan() {
                roughness_bias = roughness_bias.lerp(1.0, 0.5 * brdf_sample.approx_roughness);
                outgoing_ray.origin = primary_hit.position;
                outgoing_ray.direction = tangent_to_world * brdf_sample.wi;
                outgoing_ray.t_min = 1e-4;
                throughput *= brdf_sample.value_over_pdf;
            } else {
                break;
            }
        } else {
            if path_length == 0 {
                result.hit_pos = outgoing_ray.origin + outgoing_ray.direction * 1000.0;
                hit_dist_wt += Vec2::new(pack_dist(1.0), 1.0);
            }

            irradiance_sum += throughput
                * sample_environment_light(sky_cube_tex, sampler_llr, outgoing_ray.direction);

            break;
        }
        path_length += 1;
    }

    // `hit_dist_wt` is unused, as in kajiya.
    let _ = hit_dist_wt;

    result.incident_radiance = irradiance_sum;
    result
}
