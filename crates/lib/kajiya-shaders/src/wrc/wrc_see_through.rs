//! Debug view of the world radiance cache: primary rays lit directly
//! (sun, emissive, triangle lights, the irradiance cache), with the cache's
//! far field where they leave its probe range.
//!
//! Ported from kajiya's `wrc/wrc_see_through.rgen.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).
//!
//! Bindings: 0 radiance atlas, 1 sky cube, 2-10 the irradiance cache
//! (`ircache::IrcacheBuffers`), 11 output.

use super::lookup::WrcFarFieldQuery;
use crate::ircache::{IrcacheBuffers, IrcacheLookupParams};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::{hash_combine2, hash1, hash1_mut, uint_to_u01_float};
use crate::shared::lights::{TriangleLight, sample_triangle_light};
use crate::shared::math::build_orthonormal_basis;
use crate::shared::math::consts::{FLT_MAX, M_PI};
use crate::shared::prelude::*;
use crate::shared::ray_cone::RayCone;
use crate::shared::rt::{GbufferRayPayload, GbufferRaytrace, RayDesc, ShadowRayPayload};
use crate::shared::sun::{sample_sun_direction, sun_color};
use crate::shared::view_ray::ViewRayContext;
use crate::sky::TexCube;
use crate::util::bindless::{BindlessTextures, layered_brdf_from_gbuffer_ndotv};
use crate::util::blue_noise::blue_noise_for_pixel;
use crate::util::image::Tex2d;
use crate::util::rt::{rt_is_shadowed, trace_gbuffer};
use spirv_std::ray_tracing::AccelerationStructure;
use spirv_std::{Image, Sampler, spirv};

const SKY_DIST: f32 = 1e4;
const ROUGHNESS_BIAS: f32 = 0.5;
const USE_IRCACHE: bool = true;
const USE_SOFT_SHADOWS: bool = false;
const USE_LIGHTS: bool = true;
const USE_EMISSIVE: bool = true;

#[spirv(ray_generation)]
pub fn wrc_see_through_rgen(
    #[spirv(descriptor_set = 0, binding = 0)] wrc_radiance_atlas_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] sky_cube_tex: &TexCube,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ircache_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ircache_pool_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)]
    ircache_reposition_proposal_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)]
    ircache_reposition_proposal_count_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] ircache_grid_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] ircache_entry_cell_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] ircache_spatial_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] ircache_irradiance_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] ircache_life_buf: &mut [u32],
    #[spirv(descriptor_set = 0, binding = 11)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(descriptor_set = 0, binding = 32)] sampler_llr: &Sampler,
    #[spirv(descriptor_set = 0, binding = 33)] sampler_llc: &Sampler,
    #[spirv(descriptor_set = 0, binding = 34)] sampler_lnc: &Sampler,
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
    let mut rng = hash_combine2(
        hash_combine2(px.x, hash1(px.y)),
        frame_constants.frame_index,
    );

    let pixel_center = px.as_vec2() + Vec2::splat(0.5);
    let uv = pixel_center / launch_size.truncate().as_vec2();

    let ray_cone = RayCone::from_spread_angle(0.03);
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

    let far_field = WrcFarFieldQuery::from_ray(outgoing_ray.origin, outgoing_ray.direction)
        .with_query_normal(frame_constants.direction_view_to_world(Vec3::new(0.0, 0.0, -1.0)))
        .query(wrc_radiance_atlas_tex, sampler_llc);

    if far_field.is_hit() {
        outgoing_ray.t_max = far_field.probe_t;
    }

    let mut total_radiance = Vec3::ZERO;

    // TODO (as kajiya): cone spread angle.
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

        gbuffer.roughness = gbuffer.roughness.lerp(1.0, ROUGHNESS_BIAS);
        let world_to_tangent = build_orthonormal_basis(gbuffer.normal).transpose();
        let wo = world_to_tangent * -outgoing_ray.direction;
        let brdf = layered_brdf_from_gbuffer_ndotv(bindless_textures, sampler_lnc, &gbuffer, wo.z);

        // The sun.
        let sun_radiance = sun_color(frame_constants);
        if sun_radiance != Vec3::ZERO {
            let to_light_norm = sample_sun_direction(
                frame_constants,
                blue_noise_for_pixel(bindless_textures, px, frame_constants.frame_index).xy(),
                USE_SOFT_SHADOWS,
            );

            let is_shadowed = rt_is_shadowed(
                acceleration_structure,
                RayDesc::new(primary_hit.position, to_light_norm, 1e-4, SKY_DIST),
                shadow_payload,
            );

            let wi = world_to_tangent * to_light_norm;
            let brdf_value = brdf.evaluate(wo, wi) * wi.z.max(0.0);
            if !is_shadowed {
                total_radiance += brdf_value * sun_radiance;
            }
        }

        if USE_EMISSIVE {
            total_radiance += gbuffer.emissive;
        }

        if USE_LIGHTS {
            let urand = Vec2::new(
                uint_to_u01_float(hash1_mut(&mut rng)),
                uint_to_u01_float(hash1_mut(&mut rng)),
            );

            let mut light_idx = 0;
            while light_idx < frame_constants.triangle_light_count {
                let triangle_light = triangle_lights_dyn[light_idx as usize];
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

                    let bounce_albedo = gbuffer.albedo.lerp(Vec3::ONE, 0.04);
                    let brdf_value = bounce_albedo * to_psa_metric / M_PI;

                    if !is_shadowed {
                        total_radiance +=
                            triangle_light.radiance() * brdf_value / light_sample.pdf.value;
                    }
                }
                light_idx += 1;
            }

            if USE_IRCACHE {
                let mut bufs = IrcacheBuffers {
                    meta_buf: ircache_meta_buf,
                    pool_buf: ircache_pool_buf,
                    reposition_proposal_buf: ircache_reposition_proposal_buf,
                    reposition_proposal_count_buf: ircache_reposition_proposal_count_buf,
                    grid_meta_buf: ircache_grid_meta_buf,
                    entry_cell_buf: ircache_entry_cell_buf,
                    spatial_buf: ircache_spatial_buf,
                    irradiance_buf: ircache_irradiance_buf,
                    life_buf: ircache_life_buf,
                };
                let gi = IrcacheLookupParams::create(
                    outgoing_ray.origin,
                    primary_hit.position,
                    gbuffer.normal,
                )
                .lookup(&mut bufs, frame_constants, &mut rng);

                total_radiance += gi * gbuffer.albedo;
            }
        }
    } else if far_field.is_hit() {
        total_radiance += far_field.radiance * far_field.inv_pdf;
    } else {
        let sky: Vec4 = sky_cube_tex.sample_by_lod(*sampler_llr, outgoing_ray.direction, 0.0);
        total_radiance += sky.xyz();
    }

    unsafe { output_tex.write(px, total_radiance.extend(1.0)) };
}
