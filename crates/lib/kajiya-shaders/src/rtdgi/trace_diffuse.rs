//! Traces one new diffuse candidate ray per half-resolution pixel.
//!
//! Ported from kajiya's `rtdgi/trace_diffuse.rgen.hlsl` (Embark Studios,
//! MIT OR Apache-2.0). On validation frames
//! (`is_rtdgi_validation_frame`) the rays only reach the near field, and
//! their misses are black; the rays of tracing frames are full length.
//! Also forwards the reprojected path validation invalidity to
//! `rtdgi::temporal_validity_integrate`.
//!
//! Bindings: 0 half view normal, 1 depth, 2 reprojected GI, 3 reprojection
//! map, 4..=12 irradiance cache, (13 world radiance cache, 15 ray origin
//! history: unused), 14 sky cube, 16 candidate radiance out, 17 candidate
//! normal out, 18 candidate hit out, 19 invalidity in, 20 invalidity out,
//! 21 [`RtdgiGbufferConstants`].

use super::diffuse_trace_common::{SKY_DIST, do_the_thing, rtdgi_candidate_ray_dir};
use super::{OutTex, half_isize_of, hi_px, load};
use crate::ircache::IrcacheBuffers;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::hash3;
use crate::shared::lights::TriangleLight;
use crate::shared::math::{build_orthonormal_basis, get_uv_u};
use crate::shared::passes::rtdgi::{
    RTDGI_INTERLEAVED_VALIDATION_ALWAYS_TRACE_NEAR_FIELD, RtdgiGbufferConstants,
    SSGI_NEAR_FIELD_RADIUS, is_rtdgi_tracing_frame,
};
use crate::shared::passes::rtr::rtr_encode_cos_theta_for_fp16;
use crate::shared::prelude::*;
use crate::shared::rt::{GbufferRayPayload, RayDesc, ShadowRayPayload};
use crate::shared::view_ray::ViewRayContext;
use crate::sky::TexCube;
use crate::util::bindless::BindlessTextures;
use crate::util::image::Tex2d;
use spirv_std::ray_tracing::AccelerationStructure;
use spirv_std::{Sampler, spirv};

#[spirv(ray_generation)]
#[allow(clippy::too_many_arguments)]
pub fn trace_diffuse_rgen(
    #[spirv(descriptor_set = 0, binding = 0)] half_view_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] reprojected_gi_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] reprojection_tex: &Tex2d,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] ircache_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ircache_pool_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)]
    ircache_reposition_proposal_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)]
    ircache_reposition_proposal_count_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] ircache_grid_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] ircache_entry_cell_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] ircache_spatial_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] ircache_irradiance_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] ircache_life_buf: &mut [u32],
    #[spirv(descriptor_set = 0, binding = 14)] sky_cube_tex: &TexCube,
    #[spirv(descriptor_set = 0, binding = 16)] candidate_irradiance_out_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 17)] candidate_normal_out_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 18)] candidate_hit_out_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 19)] rt_history_invalidity_in_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 20)] rt_history_invalidity_out_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 21)] constants: &RtdgiGbufferConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_llr: &Sampler,
    #[spirv(descriptor_set = 0, binding = 33)] sampler_nnc: &Sampler,
    #[spirv(descriptor_set = 0, binding = 34)] sampler_lnc: &Sampler,
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(storage_buffer, descriptor_set = 2, binding = 2)]
    triangle_lights_dyn: &[TriangleLight],
    #[spirv(descriptor_set = 3, binding = 0)] acceleration_structure: &AccelerationStructure,
    #[spirv(launch_id)] launch_id: UVec3,
    #[spirv(ray_payload)] gbuffer_payload: &mut GbufferRayPayload,
    #[spirv(ray_payload)] shadow_payload: &mut ShadowRayPayload,
) {
    let px = launch_id.truncate();
    let gbuffer_tex_size = constants.gbuffer_tex_size;
    let hi_px = hi_px(px, frame_constants, gbuffer_tex_size);

    let depth = {
        let v: Vec4 = depth_tex.fetch(hi_px);
        v.x
    };

    if depth == 0.0 {
        unsafe {
            candidate_irradiance_out_tex.write(px, Vec4::ZERO);
            candidate_normal_out_tex.write(px, Vec4::new(0.0, 0.0, 1.0, 0.0));
            // Not in kajiya: a defined hit offset for the sky.
            candidate_hit_out_tex.write(px, Vec4::ZERO);
            rt_history_invalidity_out_tex.write(px, Vec4::ZERO);
        }
        return;
    }

    let mut ircache = IrcacheBuffers {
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

    let uv = get_uv_u(hi_px, gbuffer_tex_size);
    let view_ray_context = ViewRayContext::from_uv_and_biased_depth(uv, depth, frame_constants);

    let near_field_fade_out_end =
        -view_ray_context.ray_hit_vs().z * (SSGI_NEAR_FIELD_RADIUS * gbuffer_tex_size.w * 0.5);

    let is_tracing_frame = is_rtdgi_tracing_frame(frame_constants);

    if RTDGI_INTERLEAVED_VALIDATION_ALWAYS_TRACE_NEAR_FIELD || is_tracing_frame {
        let normal_vs = {
            let v: Vec4 = half_view_normal_tex.fetch(px);
            v.xyz()
        };
        let normal_ws = frame_constants.direction_view_to_world(normal_vs);
        let tangent_to_world = build_orthonormal_basis(normal_ws);
        let outgoing_dir =
            rtdgi_candidate_ray_dir(bindless_textures, frame_constants, px, tangent_to_world);

        let outgoing_ray = RayDesc::new(
            view_ray_context.biased_secondary_ray_origin_ws_with_normal(normal_ws),
            outgoing_dir,
            0.0,
            if is_tracing_frame {
                SKY_DIST
            } else {
                near_field_fade_out_end
            },
        );

        let mut rng = hash3(px.extend(frame_constants.frame_index & 31));
        let mut result = do_the_thing(
            depth_tex,
            reprojected_gi_tex,
            sky_cube_tex,
            sampler_llr,
            sampler_nnc,
            sampler_lnc,
            bindless_textures,
            triangle_lights_dyn,
            frame_constants,
            gbuffer_tex_size,
            acceleration_structure,
            &mut ircache,
            gbuffer_payload,
            shadow_payload,
            px,
            normal_ws,
            &mut rng,
            outgoing_ray,
        );

        if RTDGI_INTERLEAVED_VALIDATION_ALWAYS_TRACE_NEAR_FIELD
            && !is_tracing_frame
            && !result.is_hit
        {
            // Only short rays were traced; do not output the sky color for
            // their misses.
            result.out_value = Vec3::ZERO;
            result.hit_t = SKY_DIST;
        }

        let hit_offset_ws = outgoing_ray.direction * result.hit_t;

        let cos_theta = (outgoing_dir - view_ray_context.ray_dir_ws())
            .normalize()
            .dot(normal_ws);

        unsafe {
            candidate_irradiance_out_tex.write(
                px,
                result
                    .out_value
                    .extend(rtr_encode_cos_theta_for_fp16(cos_theta)),
            );
            candidate_hit_out_tex.write(
                px,
                hit_offset_ws.extend(result.pdf * if is_tracing_frame { 1.0 } else { -1.0 }),
            );
            candidate_normal_out_tex.write(
                px,
                frame_constants
                    .direction_world_to_view(result.hit_normal_ws)
                    .extend(0.0),
            );
        }
    } else {
        unsafe {
            candidate_irradiance_out_tex.write(px, Vec4::ZERO);
            candidate_hit_out_tex.write(px, Vec4::ZERO);
            candidate_normal_out_tex.write(px, Vec4::ZERO);
        }
    }

    let reproj: Vec4 = reprojection_tex.fetch(hi_px);
    let reproj_px = (px.as_vec2() + gbuffer_tex_size.xy() * reproj.xy() / 2.0 + Vec2::splat(0.5))
        .floor()
        .as_ivec2();
    let invalidity = load(
        rt_history_invalidity_in_tex,
        reproj_px,
        half_isize_of(gbuffer_tex_size),
    );
    unsafe { rt_history_invalidity_out_tex.write(px, invalidity) };
}
