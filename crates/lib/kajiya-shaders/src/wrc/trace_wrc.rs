//! Traces the probes of the world radiance cache: one ray per atlas
//! texel, lit by the sun, emissive surfaces, one triangle light and the
//! irradiance cache at the hit point.
//!
//! Ported from kajiya's `wrc/trace_wrc.rgen.hlsl` (Embark Studios, MIT OR
//! Apache-2.0). Deviations: kajiya's shader returns right away (its frame
//! never traces the cache, see the renderer's `passes::rt::wrc`); here the
//! body runs, for the debug views that trace it. And since the atlas
//! is a new image every frame, there is no history to blend with: kajiya's
//! `USE_BLEND_OUTPUT` (and its flicker suppression) is off, so each texel
//! traces its center direction.
//!
//! Bindings: 0 sky cube, 1-9 the irradiance cache
//! (`ircache::IrcacheBuffers`), 10 the radiance atlas (RGBA32F; rgb
//! radiance, a hit distance).

use crate::ircache::trace_common::sample_one_triangle_light;
use crate::ircache::{IrcacheBuffers, IrcacheLookupParams};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::{hash_combine2, hash1};
use crate::shared::lights::TriangleLight;
use crate::shared::math::build_orthonormal_basis;
use crate::shared::math::consts::FLT_MAX;
use crate::shared::pack::octa_decode;
use crate::shared::passes::wrc::{
    WRC_MIN_TRACE_DIST, WRC_PROBE_COUNT, WRC_PROBE_DIMS, wrc_probe_center,
    wrc_probe_idx_to_atlas_tile, wrc_probe_idx_to_coord,
};
use crate::shared::prelude::*;
use crate::shared::ray_cone::RayCone;
use crate::shared::rt::{GbufferRayPayload, GbufferRaytrace, RayDesc, ShadowRayPayload};
use crate::shared::sampling::r2_sequence;
use crate::shared::sun::{sun_color, sun_direction};
use crate::sky::TexCube;
use crate::util::bindless::{BindlessTextures, layered_brdf_from_gbuffer_ndotv};
use crate::util::rt::{rt_is_shadowed, trace_gbuffer};
use spirv_std::ray_tracing::AccelerationStructure;
use spirv_std::{Image, Sampler, spirv};

/// Rough-smooth-rough specular paths are a major source of fireflies: bias
/// the roughness of path vertices following rough reflections.
const FIREFLY_SUPPRESSION: bool = true;
const USE_LIGHTS: bool = true;
const USE_EMISSIVE: bool = true;
const USE_IRCACHE: bool = true;
/// Off here, see the module docs.
const USE_BLEND_OUTPUT: bool = false;
const USE_FLICKER_SUPPRESSION: bool = true;
const TARGET_SAMPLE_COUNT: u32 = 8;

fn pack_dist(x: f32) -> f32 {
    x
}

fn unpack_dist(x: f32) -> f32 {
    x
}

#[spirv(ray_generation)]
pub fn trace_wrc_rgen(
    #[spirv(descriptor_set = 0, binding = 0)] sky_cube_tex: &TexCube,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ircache_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ircache_pool_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)]
    ircache_reposition_proposal_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)]
    ircache_reposition_proposal_count_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ircache_grid_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] ircache_entry_cell_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] ircache_spatial_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] ircache_irradiance_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] ircache_life_buf: &mut [u32],
    #[spirv(descriptor_set = 0, binding = 10)] radiance_atlas_out_tex: &Image!(
         2D,
         type = f32,
         sampled = false
     ),
    #[spirv(descriptor_set = 0, binding = 32)] sampler_llr: &Sampler,
    #[spirv(descriptor_set = 0, binding = 33)] sampler_lnc: &Sampler,
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(storage_buffer, descriptor_set = 2, binding = 2)]
    triangle_lights_dyn: &[TriangleLight],
    #[spirv(descriptor_set = 3, binding = 0)] acceleration_structure: &AccelerationStructure,
    #[spirv(launch_id)] launch_id: UVec3,
    #[spirv(ray_payload)] gbuffer_payload: &mut GbufferRayPayload,
    #[spirv(ray_payload)] shadow_payload: &mut ShadowRayPayload,
) {
    let probe_texels = (WRC_PROBE_DIMS * WRC_PROBE_DIMS) as u32;
    let probe_idx = launch_id.x / probe_texels;
    if probe_idx >= WRC_PROBE_COUNT {
        return;
    }
    let probe_px_idx = launch_id.x % probe_texels;
    let probe_px = UVec2::new(
        probe_px_idx % WRC_PROBE_DIMS as u32,
        probe_px_idx / WRC_PROBE_DIMS as u32,
    );
    let tile = wrc_probe_idx_to_atlas_tile(probe_idx);
    let atlas_px = tile * WRC_PROBE_DIMS as u32 + probe_px;
    let probe_coord = wrc_probe_idx_to_coord(probe_idx);
    let sequence_index = frame_constants.frame_index % TARGET_SAMPLE_COUNT;

    let mut rng = hash_combine2(hash1(probe_idx), sequence_index);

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

    let mut irradiance_sum = Vec3::ZERO;
    let mut valid_sample_count = 0.0;
    let mut hit_dist_wt = Vec2::ZERO;
    let sample_count = 1;

    let mut sample_idx = 0;
    while sample_idx < sample_count {
        valid_sample_count += 1.0;

        let dir = if USE_BLEND_OUTPUT {
            octa_decode((probe_px.as_vec2() + r2_sequence(sequence_index)) / WRC_PROBE_DIMS as f32)
        } else {
            octa_decode((probe_px.as_vec2() + Vec2::splat(0.5)) / WRC_PROBE_DIMS as f32)
        };

        let outgoing_ray = RayDesc::new(
            wrc_probe_center(probe_coord.as_ivec3()),
            dir,
            WRC_MIN_TRACE_DIST,
            FLT_MAX,
        );

        let roughness_bias = 0.5;

        let primary_hit = trace_gbuffer(
            &GbufferRaytrace::with_ray(outgoing_ray)
                .with_cone(RayCone::from_spread_angle(0.03))
                .with_cull_back_faces(false)
                .with_path_length(1),
            acceleration_structure,
            gbuffer_payload,
        );

        if primary_hit.is_hit {
            let to_light_norm = sun_direction(frame_constants);

            let is_shadowed = rt_is_shadowed(
                acceleration_structure,
                RayDesc::new(primary_hit.position, to_light_norm, 1e-4, FLT_MAX),
                shadow_payload,
            );

            hit_dist_wt += Vec2::new(pack_dist(primary_hit.ray_t), 1.0);

            let gbuffer = primary_hit.gbuffer_packed.unpack();

            let world_to_tangent = build_orthonormal_basis(gbuffer.normal).transpose();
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
            irradiance_sum += brdf_value * light_radiance * wi.z.max(0.0);

            if USE_EMISSIVE {
                irradiance_sum += gbuffer.emissive;
            }

            if USE_LIGHTS {
                // (kajiya also weighs this by the albedo, unlike its other
                // tracers.)
                irradiance_sum += gbuffer.albedo
                    * sample_one_triangle_light(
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

            if USE_IRCACHE {
                let rank = 0; // (kajiya: "TODO: how the heck...")
                irradiance_sum += IrcacheLookupParams::create(
                    outgoing_ray.origin,
                    primary_hit.position,
                    gbuffer.normal,
                )
                .with_query_rank(rank)
                // kajiya's `IRCACHE_LOOKUP_DONT_KEEP_ALIVE`.
                .with_keep_alive(false)
                .lookup(&mut bufs, frame_constants, &mut rng)
                    * gbuffer.albedo;
            }
        } else {
            hit_dist_wt += Vec2::new(pack_dist(1e5), 1.0);
            let sky: Vec4 = sky_cube_tex.sample_by_lod(*sampler_llr, outgoing_ray.direction, 0.0);
            irradiance_sum += sky.xyz();
        }
        sample_idx += 1;
    }

    irradiance_sum /= valid_sample_count.max(1.0);
    irradiance_sum = irradiance_sum.max(Vec3::ZERO);

    let avg_dist = unpack_dist(hit_dist_wt.x / hit_dist_wt.y.max(1.0));

    if USE_BLEND_OUTPUT {
        let prev_value: Vec4 = radiance_atlas_out_tex.read(atlas_px);
        let new_value = irradiance_sum.extend(avg_dist);
        let mut blended_value = prev_value.lerp(new_value, 1.0 / TARGET_SAMPLE_COUNT as f32);

        if USE_FLICKER_SUPPRESSION {
            blended_value = blended_value
                .xyz()
                .min(prev_value.xyz() * 2.0 + blended_value.xyz().normalize_or_zero())
                .extend(blended_value.w);
        }

        unsafe { radiance_atlas_out_tex.write(atlas_px, blended_value) };
    } else {
        unsafe { radiance_atlas_out_tex.write(atlas_px, irradiance_sum.extend(avg_dist)) };
    }
}
