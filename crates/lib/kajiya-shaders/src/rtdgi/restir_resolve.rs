//! Resolves the half-resolution reservoirs into full-resolution
//! irradiance, with a small spatial filter, adding the split-off near
//! field from the raw candidates.
//!
//! Ported from kajiya's `rtdgi/restir_resolve.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).
//!
//! Deviation: samples falling on the sky or outside the image (zero depth,
//! where kajiya's weight is zero but its contribution NaN) are skipped,
//! and so are the contributions of empty reservoirs.
//!
//! Bindings: 0 radiance (half resolution), 1 reservoirs (R32G32_UINT), 2
//! G-buffer, 3 depth, 4 half view normal, 5 half depth, 6 SSAO (full
//! resolution), 7 candidate radiance, 8 candidate hit, 9 packed temporal
//! reservoirs, (10 bounced radiance: unused without the color bounce), 11
//! irradiance output, 12 [`RtdgiGbufferOutputConstants`].

use super::{OutTex, UTex2d, half_isize_of, isize_of, load, load_u, reservoir_payload_to_px};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::gbuffer::GbufferDataPacked;
use crate::shared::hash::hash1;
use crate::shared::math::consts::{GOLDEN_ANGLE, M_TAU};
use crate::shared::math::{get_uv_i, get_uv_u, smoothstep};
use crate::shared::passes::rtdgi::{
    RTDGI_INTERLEAVED_VALIDATION_ALWAYS_TRACE_NEAR_FIELD, RTDGI_RESTIR_USE_RESOLVE_SPATIAL_FILTER,
    RtdgiGbufferOutputConstants, SSGI_NEAR_FIELD_RADIUS, TemporalReservoirOutput,
    USE_SPLIT_RT_NEAR_FIELD, is_rtdgi_tracing_frame,
};
use crate::shared::prelude::*;
use crate::shared::reservoir::Reservoir1spp;
use crate::shared::view_ray::ViewRayContext;
use crate::util::bindless::BindlessTextures;
use crate::util::blue_noise::blue_noise_for_pixel;
use crate::util::image::Tex2d;
use spirv_std::spirv;

fn ggx_ndf_unnorm(a2: f32, cos_theta: f32) -> f32 {
    let denom_sqrt = cos_theta * cos_theta * (a2 - 1.0) + 1.0;
    a2 / (denom_sqrt * denom_sqrt)
}

#[spirv(compute(threads(8, 8)))]
pub fn restir_resolve_cs(
    #[spirv(descriptor_set = 0, binding = 0)] radiance_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] reservoir_input_tex: &UTex2d,
    #[spirv(descriptor_set = 0, binding = 2)] gbuffer_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] half_view_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 5)] half_depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 6)] ssao_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 7)] candidate_radiance_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 8)] candidate_hit_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 9)] temporal_reservoir_packed_tex: &UTex2d,
    #[spirv(descriptor_set = 0, binding = 11)] irradiance_output_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 12)] constants: &RtdgiGbufferOutputConstants,
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let gbuffer_tex_size = constants.gbuffer_tex_size;
    let output_tex_size = constants.output_tex_size;
    let full_size = isize_of(gbuffer_tex_size);
    let half_size = half_isize_of(gbuffer_tex_size);
    if px.x as i32 >= full_size.x || px.y as i32 >= full_size.y {
        return;
    }

    let hi_px_offset = frame_constants.halfres_subsample_offset().as_ivec2();

    let depth = {
        let v: Vec4 = depth_tex.fetch(px);
        v.x
    };
    if depth == 0.0 {
        unsafe { irradiance_output_tex.write(px, Vec4::ZERO) };
        return;
    }

    let uv = get_uv_u(px, gbuffer_tex_size);
    let view_ray_context = ViewRayContext::from_uv_and_depth(uv, depth, frame_constants);

    let gbuffer = {
        let v: Vec4 = gbuffer_tex.fetch(px);
        GbufferDataPacked {
            v: UVec4::new(v.x.to_bits(), v.y.to_bits(), v.z.to_bits(), v.w.to_bits()),
        }
        .unpack()
    };

    let center_normal_ws = gbuffer.normal;
    let center_normal_vs = frame_constants.direction_world_to_view(center_normal_ws);
    let center_depth = depth;
    let center_ssao = {
        let v: Vec4 = ssao_tex.fetch(px);
        v.x
    };

    let frame_hash = hash1(frame_constants.frame_index);
    let px_idx_in_quad = (((px.x & 1) | ((px.y & 1) * 2)).wrapping_add(frame_hash)) & 3;
    let blue = blue_noise_for_pixel(bindless_textures, px, frame_constants.frame_index) * M_TAU;

    let near_field_fade_out_end =
        -view_ray_context.ray_hit_vs().z * (SSGI_NEAR_FIELD_RADIUS * output_tex_size.w * 0.5);
    let near_field_fade_out_start = near_field_fade_out_end * 0.5;

    // The near field cannot be fully trusted in tight corners: the
    // irradiance cache has a limited resolution there and is likely to
    // create artifacts. Err on the side of shadowing.
    let near_field_influence = if RTDGI_INTERLEAVED_VALIDATION_ALWAYS_TRACE_NEAR_FIELD
        || is_rtdgi_tracing_frame(frame_constants)
    {
        center_ssao
    } else {
        0.0
    };

    let resolve_sample_count = if RTDGI_RESTIR_USE_RESOLVE_SPATIAL_FILTER {
        4
    } else {
        1
    };

    let mut total_irradiance = Vec3::ZERO;
    let mut sharpen_gi_kernel = false;

    if USE_SPLIT_RT_NEAR_FIELD {
        let mut w_sum = 0.0;
        let mut weighted_irradiance = Vec3::ZERO;

        let mut sample_i = 0u32;
        while sample_i < resolve_sample_count {
            let ang =
                (sample_i as f32 + blue.x) * GOLDEN_ANGLE + (px_idx_in_quad as f32 / 4.0) * M_TAU;
            let radius = if RTDGI_RESTIR_USE_RESOLVE_SPATIAL_FILTER {
                (sample_i as f32).powf(0.666) * 1.0 + 0.4
            } else {
                0.0
            };
            let reservoir_px_offset = Vec2::new(ang.cos(), ang.sin()) * radius;
            let rpx = (px.as_vec2() * 0.5 + reservoir_px_offset)
                .floor()
                .as_ivec2();
            sample_i += 1;

            let rpx_uv = get_uv_i(rpx * 2 + hi_px_offset, gbuffer_tex_size);
            let rpx_depth = load(half_depth_tex, rpx, half_size).x;
            if rpx_depth == 0.0 {
                continue;
            }
            let rpx_ray_ctx = ViewRayContext::from_uv_and_depth(rpx_uv, rpx_depth, frame_constants);

            let hit_ws = load(candidate_hit_tex, rpx, half_size).xyz() + rpx_ray_ctx.ray_hit_ws();
            let sample_offset = hit_ws - view_ray_context.ray_hit_ws();
            let sample_dist = sample_offset.length();
            let sample_dir = sample_offset / sample_dist;

            // TODO (kajiya): fold the 2 into the PDF
            let geometric_term = 2.0 * center_normal_ws.dot(sample_dir).max(0.0);

            let atten = smoothstep(
                near_field_fade_out_end,
                near_field_fade_out_start,
                sample_dist,
            );
            sharpen_gi_kernel |= atten > 0.9;

            let mut contribution =
                load(candidate_radiance_tex, rpx, half_size).xyz() * geometric_term;
            contribution *= 0.0f32.lerp(atten, near_field_influence);

            let sample_normal_vs = load(half_view_normal_tex, rpx, half_size).xyz();

            let mut w = 1.0;
            w *= ggx_ndf_unnorm(0.01, center_normal_vs.dot(sample_normal_vs).saturate());
            w *= (-200.0 * (center_normal_vs.z * (center_depth / rpx_depth - 1.0)).abs()).exp2();

            if contribution.is_finite() {
                weighted_irradiance += contribution * w;
            }
            w_sum += w;
        }

        total_irradiance += weighted_irradiance / w_sum.max(1e-20);
    }

    {
        let mut w_sum = 0.0;
        let mut weighted_irradiance = Vec3::ZERO;

        let kernel_scale = if sharpen_gi_kernel { 0.5 } else { 1.0 };

        let mut sample_i = 0u32;
        while sample_i < resolve_sample_count {
            let ang =
                (sample_i as f32 + blue.x) * GOLDEN_ANGLE + (px_idx_in_quad as f32 / 4.0) * M_TAU;
            let radius = if RTDGI_RESTIR_USE_RESOLVE_SPATIAL_FILTER {
                (sample_i as f32).powf(0.666) * 1.0 * kernel_scale + 0.4 * kernel_scale
            } else {
                0.0
            };

            let reservoir_px_offset = Vec2::new(ang.cos(), ang.sin()) * radius;
            let rpx = (px.as_vec2() * 0.5 + reservoir_px_offset)
                .floor()
                .as_ivec2();
            sample_i += 1;

            let rpx_depth = load(half_depth_tex, rpx, half_size).x;
            if rpx_depth == 0.0 {
                continue;
            }

            let r = Reservoir1spp::from_raw(load_u(reservoir_input_tex, rpx, half_size).xy());
            let spx = reservoir_payload_to_px(r.payload).as_ivec2();

            let spx_packed = TemporalReservoirOutput::from_raw(load_u(
                temporal_reservoir_packed_tex,
                spx,
                half_size,
            ));

            let mut contribution = Vec3::ZERO;
            if r.w > 0.0 && spx_packed.depth != 0.0 {
                let spx_uv = get_uv_i(spx * 2 + hi_px_offset, gbuffer_tex_size);
                let spx_ray_ctx =
                    ViewRayContext::from_uv_and_depth(spx_uv, spx_packed.depth, frame_constants);

                let hit_ws = spx_packed.ray_hit_offset_ws + spx_ray_ctx.ray_hit_ws();
                let sample_offset = hit_ws - view_ray_context.ray_hit_ws();
                let sample_dist = sample_offset.length();
                let sample_dir = sample_offset / sample_dist;

                // TODO (kajiya): fold the 2 into the PDF
                let geometric_term = 2.0 * center_normal_ws.dot(sample_dir).max(0.0);

                let mut radiance = load(radiance_tex, spx, half_size).xyz();

                if USE_SPLIT_RT_NEAR_FIELD {
                    let atten = smoothstep(
                        near_field_fade_out_start,
                        near_field_fade_out_end,
                        sample_dist,
                    );
                    radiance *= 1.0f32.lerp(atten, near_field_influence);
                }

                contribution = radiance * geometric_term * r.w;
                if !contribution.is_finite() {
                    contribution = Vec3::ZERO;
                }
            }

            let sample_normal_vs = load(half_view_normal_tex, spx, half_size).xyz();
            let sample_ssao = load(ssao_tex, rpx * 2 + hi_px_offset, full_size).x;

            let mut w = 1.0;
            w *= ggx_ndf_unnorm(0.01, center_normal_vs.dot(sample_normal_vs).saturate());
            w *= (-200.0 * (center_normal_vs.z * (center_depth / rpx_depth - 1.0)).abs()).exp2();
            w *= (-20.0 * (center_ssao - sample_ssao).abs()).exp2();

            weighted_irradiance += contribution * w;
            w_sum += w;
        }

        total_irradiance += weighted_irradiance / w_sum.max(1e-20);
    }

    unsafe { irradiance_output_tex.write(px, total_irradiance.extend(1.0)) };
}
