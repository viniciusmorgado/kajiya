//! The reference path tracer: one path per pixel per frame, accumulated
//! into an RGBA32F image (rgb the mean radiance, a the sample count; the
//! accumulation stops at 1000 samples).
//!
//! Ported from kajiya's `rt/reference_path_trace.rgen.hlsl` (Embark
//! Studios, MIT OR Apache-2.0). kajiya's disabled debug switches (furnace
//! test, indirect only, albedo overrides, rolling accumulation...) are
//! not ported; their defaults are.
//!
//! Bindings: 0 the accumulation image (read and written).

use crate::shared::atmosphere::atmosphere_default;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::{hash_combine2, hash1, hash1_mut, uint_to_u01_float};
use crate::shared::lights::TriangleLight;
use crate::shared::math::consts::{FLT_MAX, M_PI};
use crate::shared::math::{build_orthonormal_basis, sign};
use crate::shared::prelude::*;
use crate::shared::rt::{GbufferRayPayload, GbufferRaytrace, RayDesc, ShadowRayPayload};
use crate::shared::sun::{sample_sun_direction, sun_color, sun_direction};
use crate::shared::view_ray::ViewRayContext;
use crate::util::bindless::{BindlessTextures, layered_brdf_from_gbuffer_ndotv};
use crate::util::lights::sample_one_triangle_light_uniform;
use crate::util::rt::{rt_is_shadowed, trace_gbuffer};
use spirv_std::ray_tracing::AccelerationStructure;
use spirv_std::{Image, Sampler, spirv};

/// Does not include the segment connecting to the sun.
const MAX_EYE_PATH_LENGTH: u32 = 16;
const RUSSIAN_ROULETTE_START_PATH_LENGTH: u32 = 3;
const MAX_RAY_LENGTH: f32 = FLT_MAX;

/// Rough-smooth-rough specular paths are a major source of fireflies: bias
/// the roughness of path vertices following rough reflections.
const FIREFLY_SUPPRESSION: bool = true;
const USE_PIXEL_FILTER: bool = true;
const USE_LIGHTS: bool = true;
const USE_EMISSIVE: bool = true;
/// Samples after which the accumulation stops.
const MAX_SAMPLE_COUNT: f32 = 1000.0;

fn sample_environment_light(frame_constants: &FrameConstants, dir: Vec3) -> Vec3 {
    atmosphere_default(frame_constants, dir, sun_direction(frame_constants))
}

/// Approximate Gaussian remap (<https://www.shadertoy.com/view/MlVSzw>).
fn inv_error_function(x: f32, truncation: f32) -> f32 {
    const ALPHA: f32 = 0.14;
    const INV_ALPHA: f32 = 1.0 / ALPHA;
    const K: f32 = 2.0 / (M_PI * ALPHA);

    let y = truncation.max(1.0 - x * x).ln();
    let z = K + 0.5 * y;
    ((z * z - y * INV_ALPHA).sqrt() - z).max(0.0).sqrt() * sign(x)
}

fn remap_unorm_to_gaussian(x: f32, truncation: f32) -> f32 {
    inv_error_function(x * 2.0 - 1.0, truncation)
}

#[spirv(ray_generation)]
pub fn reference_path_trace_rgen(
    #[spirv(descriptor_set = 0, binding = 0)] output_tex: &Image!(
        2D,
        format = rgba32f,
        sampled = false
    ),
    #[spirv(descriptor_set = 0, binding = 33)] sampler_lnc: &Sampler,
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(storage_buffer, descriptor_set = 2, binding = 2)]
    triangle_lights_dyn: &[TriangleLight],
    #[spirv(descriptor_set = 3, binding = 0)] acceleration_structure: &AccelerationStructure,
    #[spirv(launch_id)] launch_id: UVec3,
    #[spirv(launch_size)] launch_size: UVec3,
    #[spirv(ray_payload)] gbuffer_payload: &mut GbufferRayPayload,
    #[spirv(ray_payload)] shadow_payload: &mut ShadowRayPayload,
) {
    let px = launch_id.truncate();

    let prev: Vec4 = output_tex.read(px);

    if prev.w >= MAX_SAMPLE_COUNT {
        return;
    }

    let mut radiance_sample_count_packed = Vec4::ZERO;
    let mut rng = hash_combine2(
        hash_combine2(px.x, hash1(px.y)),
        frame_constants.frame_index,
    );

    let sample_count = 1;
    let mut sample_idx = 0;
    while sample_idx < sample_count {
        let mut px_off0 = 0.5;
        let mut px_off1 = 0.5;

        if USE_PIXEL_FILTER {
            let psf_scale = 0.4;
            px_off0 +=
                psf_scale * remap_unorm_to_gaussian(uint_to_u01_float(hash1_mut(&mut rng)), 1e-8);
            px_off1 +=
                psf_scale * remap_unorm_to_gaussian(uint_to_u01_float(hash1_mut(&mut rng)), 1e-8);
        }

        let pixel_center = px.as_vec2() + Vec2::new(px_off0, px_off1);
        let uv = pixel_center / launch_size.truncate().as_vec2();

        let mut outgoing_ray = {
            let view_ray_context = ViewRayContext::from_uv(uv, frame_constants);
            let ray_dir_ws = view_ray_context.ray_dir_ws();

            RayDesc::new(
                view_ray_context.ray_origin_ws(),
                ray_dir_ws.normalize(),
                0.0,
                FLT_MAX,
            )
        };

        let mut throughput = Vec3::ONE;
        let mut total_radiance = Vec3::ZERO;

        let mut roughness_bias = 0.0;

        let mut ray_cone = frame_constants.pixel_ray_cone_from_image_height(launch_size.y as f32);

        // Bias for texture sharpness.
        ray_cone.spread_angle *= 0.3;

        let mut path_length = 0;
        while path_length < MAX_EYE_PATH_LENGTH {
            if path_length == 1 {
                outgoing_ray.t_max = MAX_RAY_LENGTH;
            }

            let primary_hit = trace_gbuffer(
                &GbufferRaytrace::with_ray(outgoing_ray)
                    .with_cone(ray_cone)
                    .with_cull_back_faces(false)
                    .with_path_length(path_length),
                acceleration_structure,
                gbuffer_payload,
            );

            if !primary_hit.is_hit {
                total_radiance +=
                    throughput * sample_environment_light(frame_constants, outgoing_ray.direction);
                break;
            }

            // TODO (as kajiya): the surface spread angle.
            let surface_spread_angle = 0.0;
            ray_cone = ray_cone.propagate(surface_spread_angle, primary_hit.ray_t);

            let to_light_norm = sample_sun_direction(
                frame_constants,
                Vec2::new(
                    uint_to_u01_float(hash1_mut(&mut rng)),
                    uint_to_u01_float(hash1_mut(&mut rng)),
                ),
                true,
            );

            let is_shadowed = rt_is_shadowed(
                acceleration_structure,
                RayDesc::new(primary_hit.position, to_light_norm, 1e-4, FLT_MAX),
                shadow_payload,
            );

            let mut gbuffer = primary_hit.gbuffer_packed.unpack();

            if gbuffer.normal.dot(outgoing_ray.direction) >= 0.0 {
                if path_length == 0 {
                    // Flip the normal of primary hits so backfaces are not
                    // black.
                    gbuffer.normal = -gbuffer.normal;
                } else {
                    break;
                }
            }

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

            {
                let brdf_value = brdf.evaluate_directional_light(wo, wi);
                let light_radiance = if is_shadowed {
                    Vec3::ZERO
                } else {
                    sun_color(frame_constants)
                };
                total_radiance += throughput * brdf_value * light_radiance * wi.z.max(0.0);

                if USE_EMISSIVE {
                    total_radiance += gbuffer.emissive * throughput;
                }

                if USE_LIGHTS {
                    total_radiance += throughput
                        * sample_one_triangle_light_uniform(
                            acceleration_structure,
                            shadow_payload,
                            frame_constants,
                            triangle_lights_dyn,
                            primary_hit.position,
                            gbuffer.normal,
                            world_to_tangent,
                            wo,
                            &brdf,
                            &mut rng,
                        );
                }
            }

            let urand = Vec3::new(
                uint_to_u01_float(hash1_mut(&mut rng)),
                uint_to_u01_float(hash1_mut(&mut rng)),
                uint_to_u01_float(hash1_mut(&mut rng)),
            );

            let brdf_sample = brdf.sample(wo, urand);

            if !brdf_sample.is_valid() {
                break;
            }

            if FIREFLY_SUPPRESSION {
                roughness_bias = roughness_bias.lerp(1.0, 0.5 * brdf_sample.approx_roughness);
            }

            outgoing_ray.origin = primary_hit.position;
            outgoing_ray.direction = tangent_to_world * brdf_sample.wi;
            outgoing_ray.t_min = 1e-4;
            throughput *= brdf_sample.value_over_pdf;

            // Russian roulette.
            if path_length >= RUSSIAN_ROULETTE_START_PATH_LENGTH {
                let rr_coin = uint_to_u01_float(hash1_mut(&mut rng));
                let continue_p = gbuffer.albedo.max_element();
                if rr_coin > continue_p {
                    break;
                }
                throughput /= continue_p;
            }

            path_length += 1;
        }

        // Drops negative and NaN samples, as kajiya's `all(x >= 0)`.
        if total_radiance.cmpge(Vec3::ZERO).all() {
            radiance_sample_count_packed += total_radiance.extend(1.0);
        }
        sample_idx += 1;
    }

    let mut cur = radiance_sample_count_packed;

    let tsc = cur.w + prev.w;
    let lrp = cur.w / tsc.max(1.0);
    cur = (cur.xyz() / cur.w.max(1.0)).extend(cur.w);

    let accumulated = prev.xyz().lerp(cur.xyz(), lrp).max(Vec3::ZERO);
    unsafe { output_tex.write(px, accumulated.extend(tsc.max(1.0))) };
}
