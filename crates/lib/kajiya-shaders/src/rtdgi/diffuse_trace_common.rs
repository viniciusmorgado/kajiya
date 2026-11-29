//! The diffuse ray tracing shared by `rtdgi::trace_diffuse` (new
//! candidates) and `rtdgi::diffuse_validate` (re-tracing the reservoir
//! picks), and the candidate ray direction.
//!
//! Ported from kajiya's `rtdgi/diffuse_trace_common.inc.hlsl` and
//! `rtdgi/candidate_ray_dir.hlsl` (Embark Studios, MIT OR Apache-2.0), with
//! its switches: no soft sun shadows, the irradiance cache on, the world
//! radiance cache off (so the far field is always a miss, and its query is
//! not ported), screen-space reprojection of the previous GI, emissive
//! surfaces, triangle lights and the sky cube.
//!
//! `USE_LIGHTS` samples every triangle light (`frame_constants.
//! triangle_light_count` of them, in `triangle_lights_dyn`) once from the
//! hit point, with one shadow ray each, when the hit is not on screen (on
//! screen, the reprojected GI already contains them).

use crate::ircache::{IrcacheBuffers, IrcacheLookupParams};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::{hash1_mut, uint_to_u01_float};
use crate::shared::lights::{TriangleLight, sample_triangle_light};
use crate::shared::math::consts::M_PI;
use crate::shared::math::{build_orthonormal_basis, cs_to_uv, inverse_depth_relative_diff};
use crate::shared::prelude::*;
use crate::shared::rt::{GbufferRayPayload, GbufferRaytrace, RayDesc, ShadowRayPayload};
use crate::shared::sampling::uniform_sample_hemisphere;
use crate::shared::sun::{sample_sun_direction, sun_color};
use crate::sky::TexCube;
use crate::util::bindless::{BindlessTextures, layered_brdf_from_gbuffer_ndotv};
use crate::util::blue_noise::blue_noise_for_pixel;
use crate::util::image::Tex2d;
use crate::util::rt::{rt_is_shadowed, trace_gbuffer};
use spirv_std::Sampler;
use spirv_std::ray_tracing::AccelerationStructure;

/// Should be on, but rarely matters for the diffuse bounce.
const USE_SOFT_SHADOWS: bool = false;
const USE_IRCACHE: bool = true;
const ROUGHNESS_BIAS: f32 = 0.5;
const USE_SCREEN_GI_REPROJECTION: bool = true;
const USE_EMISSIVE: bool = true;
const USE_LIGHTS: bool = true;

pub const SKY_DIST: f32 = 1e4;

pub struct TraceResult {
    pub out_value: Vec3,
    pub hit_normal_ws: Vec3,
    pub hit_t: f32,
    pub pdf: f32,
    pub is_hit: bool,
}

/// The radiance arriving at the ray's origin along the ray. (The
/// resources are separate arguments: Rust-GPU cannot put pointers to
/// images in structs.)
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn do_the_thing(
    // Full-resolution depth (to check whether a hit is on screen).
    depth_tex: &Tex2d,
    // Last frame's GI, reprojected to this frame.
    reprojected_gi_tex: &Tex2d,
    sky_cube_tex: &TexCube,
    sampler_llr: &Sampler,
    sampler_nnc: &Sampler,
    sampler_lnc: &Sampler,
    bindless_textures: &BindlessTextures,
    triangle_lights: &[TriangleLight],
    frame_constants: &FrameConstants,
    // Full-resolution G-buffer size, `(w, h, 1/w, 1/h)`.
    gbuffer_tex_size: Vec4,
    acceleration_structure: &AccelerationStructure,
    ircache: &mut IrcacheBuffers<'_>,
    gbuffer_payload: &mut GbufferRayPayload,
    shadow_payload: &mut ShadowRayPayload,
    px: UVec2,
    normal_ws: Vec3,
    rng: &mut u32,
    outgoing_ray: RayDesc,
) -> TraceResult {
    let mut total_radiance = Vec3::ZERO;
    let mut hit_normal_ws = -outgoing_ray.direction;

    // `USE_WORLD_RADIANCE_CACHE` is off: the far field always misses, so
    // the ray keeps its `t_max`.
    let mut hit_t = outgoing_ray.t_max;

    // Uniform hemisphere sampling (cosine-weighted would be 1 / pi).
    let pdf = (1.0 / (normal_ws.dot(outgoing_ray.direction) * 2.0 * M_PI)).max(0.0);

    let reflected_cone_spread_angle = 0.03;
    let ray_cone = frame_constants
        .pixel_ray_cone_from_image_height(gbuffer_tex_size.y * 0.5)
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
        hit_t = primary_hit.ray_t;
        let mut gbuffer = primary_hit.gbuffer_packed.unpack();
        hit_normal_ws = gbuffer.normal;

        // Project the hit into clip space, and check whether it is on screen.
        let primary_hit_cs = frame_constants.position_world_to_sample(primary_hit.position);
        let primary_hit_uv = cs_to_uv(primary_hit_cs.xy());
        let primary_hit_screen_depth: Vec4 =
            depth_tex.sample_by_lod(*sampler_nnc, primary_hit_uv, 0.0);
        let mut is_on_screen = primary_hit_cs.x.abs() < 1.0
            && primary_hit_cs.y.abs() < 1.0
            && inverse_depth_relative_diff(primary_hit_cs.z, primary_hit_screen_depth.x) < 5e-3;

        // If it is, try to use its reprojected radiance from the last frame.
        let mut reprojected_radiance = Vec4::ZERO;
        if is_on_screen {
            let v: Vec4 = reprojected_gi_tex.sample_by_lod(*sampler_nnc, primary_hit_uv, 0.0);
            reprojected_radiance = v * frame_constants.pre_exposure_delta;

            // Whether the temporal reprojection is valid.
            is_on_screen = reprojected_radiance.w > 0.0;
        }

        gbuffer.roughness = gbuffer.roughness.lerp(1.0, ROUGHNESS_BIAS);
        let tangent_to_world = build_orthonormal_basis(gbuffer.normal);
        let world_to_tangent = tangent_to_world.transpose();
        let wo = world_to_tangent * -outgoing_ray.direction;
        let brdf = layered_brdf_from_gbuffer_ndotv(bindless_textures, sampler_lnc, &gbuffer, wo.z);

        // Sun
        let sun_radiance = sun_color(frame_constants);
        if sun_radiance.cmpne(Vec3::ZERO).any() {
            let to_light_norm = sample_sun_direction(
                frame_constants,
                blue_noise_for_pixel(bindless_textures, px, *rng).xy(),
                USE_SOFT_SHADOWS,
            );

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
                sun_radiance
            };
            total_radiance += brdf_value * light_radiance;
        }

        if USE_EMISSIVE {
            total_radiance += gbuffer.emissive;
        }

        if USE_SCREEN_GI_REPROJECTION && is_on_screen {
            total_radiance += reprojected_radiance.xyz() * gbuffer.albedo;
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
                                1e-3,
                                dist_to_light2.sqrt() - 2e-3,
                            ),
                            shadow_payload,
                        );

                        // A Lambertian bounce (kajiya's alternative, the
                        // full layered BRDF, is disabled there too).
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
                let gi = IrcacheLookupParams::create(
                    outgoing_ray.origin,
                    primary_hit.position,
                    gbuffer.normal,
                )
                .with_query_rank(1)
                .lookup(ircache, frame_constants, rng);

                total_radiance += gi * gbuffer.albedo;
            }
        }
    } else {
        let v: Vec4 = sky_cube_tex.sample_by_lod(*sampler_llr, outgoing_ray.direction, 0.0);
        total_radiance += v.xyz();
    }

    TraceResult {
        out_value: total_radiance,
        hit_normal_ws,
        hit_t,
        pdf,
        is_hit: primary_hit.is_hit,
    }
}

/// The direction of this frame's candidate ray (uniform over the
/// hemisphere of `tangent_to_world`'s normal).
pub fn rtdgi_candidate_ray_dir(
    bindless_textures: &BindlessTextures,
    frame_constants: &FrameConstants,
    px: UVec2,
    tangent_to_world: Mat3,
) -> Vec3 {
    let urand = blue_noise_for_pixel(bindless_textures, px, frame_constants.frame_index).xy();
    let wi = uniform_sample_hemisphere(urand);
    tangent_to_world * wi
}
