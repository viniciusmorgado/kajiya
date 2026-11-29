//! Temporal filter of the resolved reflections, with dual reprojection:
//! the reflector's motion (good for rough surfaces) and the reflected
//! hit's parallax (good for mirrors), blended by roughness and by how well
//! each agrees with the new frame, then softly clamped to the
//! neighborhood (tighter where ReSTIR validation found changes).
//!
//! Ported from kajiya's `rtr/temporal_filter.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).
//!
//! Bindings: 0 input (resolved), 1 history, 2 depth, 3 ray length, 4
//! reprojection map, 5 ReSTIR invalidity (half-res), 6 gbuffer, 7 output, 8
//! [`ExtentConstants`].

use super::{OutTex, extent_of, gbuffer_from_texel, half_extent_of, in_bounds, load};
use crate::shared::bilinear::{Bilinear, apply_bilinear_custom_weights};
use crate::shared::brdf::SpecularBrdf;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::math::{cs_to_uv, get_uv_i, smoothstep};
use crate::shared::passes::common::ExtentConstants;
use crate::shared::passes::rtr::RTR_USE_TEMPORAL_FILTERS;
use crate::shared::prelude::*;
use crate::shared::soft_color_clamp::soft_color_clamp;
use crate::shared::view_ray::ViewRayContext;
use crate::shared::working_color_space::{
    crunched_luma_chroma_to_linear_rgb, linear_rgb_to_crunched_luma_chroma,
};
use crate::util::image::{Tex2d, sample_catmull_rom_5tap};
use spirv_std::{Sampler, spirv};

const USE_DUAL_REPROJECTION: bool = true;
const USE_NEIGHBORHOOD_CLAMP: bool = true;

// Use this after tweaking all the spec.
fn linear_to_working(v: Vec4) -> Vec4 {
    linear_rgb_to_crunched_luma_chroma(v)
}

fn working_to_linear(v: Vec4) -> Vec4 {
    crunched_luma_chroma_to_linear_rgb(v)
}

#[spirv(compute(threads(8, 8)))]
pub fn temporal_filter_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] ray_len_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] reprojection_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 5)] refl_restir_invalidity_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 6)] gbuffer_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 7)] output_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 8)] constants: &ExtentConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_lnc: &Sampler,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let output_tex_size = constants.output_tex_size;
    let extent = extent_of(output_tex_size);
    let px = px.truncate().as_ivec2();
    if !in_bounds(px, extent) {
        return;
    }

    if !RTR_USE_TEMPORAL_FILTERS {
        let input: Vec4 = input_tex.fetch(px);
        unsafe { output_tex.write(px, input.xyz().extend(128.0)) };
        return;
    }

    let center = linear_to_working(input_tex.fetch(px));

    let ray_len: Vec4 = ray_len_tex.fetch(px);
    let refl_ray_length = ray_len.x.clamp(0.0, 1e3);

    // TODO: run a small edge-aware soft-min filter of ray length.

    let uv = get_uv_i(px, output_tex_size);

    let center_depth_texel: Vec4 = depth_tex.fetch(px);
    let center_depth = center_depth_texel.x;
    let view_ray_context = ViewRayContext::from_uv_and_depth(uv, center_depth, frame_constants);
    let reflector_vs = view_ray_context.ray_hit_vs();
    let reflection_hit_vs = reflector_vs + view_ray_context.ray_dir_vs() * refl_ray_length;

    let view_constants = &frame_constants.view_constants;
    let reflection_hit_cs = view_constants.view_to_sample * reflection_hit_vs.extend(1.0);
    let prev_hit_cs = view_constants.clip_to_prev_clip * reflection_hit_cs;
    let mut hit_prev_uv = cs_to_uv(prev_hit_cs.xy() / prev_hit_cs.w);

    let prev_reflector_cs = view_constants.clip_to_prev_clip * view_ray_context.ray_hit_cs;
    let reflector_prev_uv = cs_to_uv(prev_reflector_cs.xy() / prev_reflector_cs.w);

    let reproj: Vec4 = reprojection_tex.fetch(px);

    // `min(1, 0 / 0)` is 1 on GPUs for a static reflector; written so a
    // NaN ratio gives 1 here too.
    let reflector_move_rate = reproj.xy().length() / (reflector_prev_uv - uv).length();
    let reflector_move_rate = if reflector_move_rate < 1.0 {
        reflector_move_rate
    } else {
        1.0
    };
    hit_prev_uv = uv.lerp(hit_prev_uv, reflector_move_rate);

    let quad_reproj_valid_packed = (reproj.z * 15.0 + 0.5) as u32;

    let history_mult = Vec3::splat(frame_constants.pre_exposure_delta).extend(1.0);

    let mut history0 = Vec4::ZERO;
    let mut history0_valid = 1.0;
    if quad_reproj_valid_packed == 0 {
        // Everything invalid
        history0_valid = 0.0;
    } else if quad_reproj_valid_packed == 15 {
        history0 = sample_catmull_rom_5tap(
            history_tex,
            sampler_lnc,
            uv + reproj.xy(),
            output_tex_size.xy(),
            |v| v,
        )
        .max(Vec4::ZERO)
            * history_mult;
    } else {
        let quad_reproj_valid = Vec4::new(
            if quad_reproj_valid_packed & 1 != 0 {
                1.0
            } else {
                0.0
            },
            if quad_reproj_valid_packed & 2 != 0 {
                1.0
            } else {
                0.0
            },
            if quad_reproj_valid_packed & 4 != 0 {
                1.0
            } else {
                0.0
            },
            if quad_reproj_valid_packed & 8 != 0 {
                1.0
            } else {
                0.0
            },
        );

        let bilinear = Bilinear::new(uv + reproj.xy(), output_tex_size.xy());
        let s00 = load(history_tex, bilinear.px0(), extent) * history_mult;
        let s10 = load(history_tex, bilinear.px1(), extent) * history_mult;
        let s01 = load(history_tex, bilinear.px2(), extent) * history_mult;
        let s11 = load(history_tex, bilinear.px3(), extent) * history_mult;
        let weights = bilinear.custom_weights(quad_reproj_valid);

        if weights.dot(Vec4::ONE) > 1e-5 {
            history0 = apply_bilinear_custom_weights(s00, s10, s01, s11, weights, true);
        } else {
            // Invalid, but we have to return something.
            history0 = (s00 + s10 + s01 + s11) / 4.0;
        }
    }
    history0 = linear_to_working(history0);

    let history1_sample: Vec4 = history_tex.sample_by_lod(*sampler_lnc, hit_prev_uv, 0.0);
    let history1 = linear_to_working(history1_sample * history_mult);

    let history1_valid = if quad_reproj_valid_packed == 15 {
        1.0
    } else {
        0.0
    };

    let mut vsum = Vec4::ZERO;
    let mut vsum2 = Vec4::ZERO;
    let mut wsum = 0.0;

    let k = 1;
    let mut y = -k;
    while y <= k {
        let mut x = -k;
        while x <= k {
            let sample_px = px + IVec2::new(x, y);
            let sample_depth = load(depth_tex, sample_px, extent).x;

            let neigh = linear_to_working(load(input_tex, sample_px, extent));
            let w = (-200.0 * (center_depth / sample_depth - 1.0).abs()).exp2();

            vsum += neigh * w;
            vsum2 += neigh * neigh * w;
            wsum += w;
            x += 1;
        }
        y += 1;
    }

    let ex = vsum / wsum;
    let ex2 = vsum2 / wsum;
    let var = (ex2 - ex * ex).max(Vec4::ZERO);
    let dev = Vec4::new(var.x.sqrt(), var.y.sqrt(), var.z.sqrt(), var.w.sqrt());

    let gbuffer = gbuffer_from_texel(gbuffer_tex.fetch(px)).unpack();

    let restir_invalidity = load(
        refl_restir_invalidity_tex,
        px / 2,
        half_extent_of(output_tex_size),
    )
    .x;

    let n_deviations_base = if reproj.z > 0.0 { 2.0 } else { 1.25 };
    let n_deviations = n_deviations_base + (0.625 - n_deviations_base) * restir_invalidity;

    let wo_similarity;
    {
        // TODO: take object motion into account too
        let current_wo =
            (view_ray_context.ray_hit_ws() - frame_constants.eye_position()).normalize();
        let prev_wo =
            (view_ray_context.ray_hit_ws() - frame_constants.prev_eye_position()).normalize();

        let clamped_roughness = gbuffer.roughness.max(0.1);

        wo_similarity = SpecularBrdf::ggx_ndf_0_1(
            clamped_roughness * clamped_roughness,
            current_wo.dot(prev_wo),
        )
        .clamp(0.0, 1.0)
        .powf(32.0);
    }

    let h0diff = ((history0.xyz() - ex.xyz()) / dev.xyz()).length();
    let h1diff = ((history1.xyz() - ex.xyz()) / dev.xyz()).length();

    let roughness_sqrt = gbuffer.roughness.sqrt();
    let (mut h0_score, mut h1_score) = if USE_DUAL_REPROJECTION {
        // Favor direct reprojection at high roughness, except when under a
        // lot of parallax motion.
        let h0_score = smoothstep(0.0, 0.5, roughness_sqrt)
            * (wo_similarity + (1.0 - wo_similarity) * roughness_sqrt);
        // Don't use the parallax-based reprojection when direct
        // reprojection has much lower difference to the new frame's mean,
        // except at low roughness values, where we really want to use the
        // parallax-based reprojection.
        let t = smoothstep(0.0, 0.15, roughness_sqrt);
        let h1_score = (1.0 - h0_score) * (1.0 + (smoothstep(0.0, 1.0, h0diff - h1diff) - 1.0) * t);
        (h0_score, h1_score)
    } else {
        (1.0, 0.0)
    };

    h0_score *= history0_valid;
    h1_score *= history1_valid;

    let score_sum = h0_score + h1_score;
    h0_score /= score_sum;
    h1_score = 1.0 - h0_score;

    if !(h0_score < 1.001) {
        h0_score = 1.0;
        h1_score = 0.0;
    }

    let clamp_dev = dev.xyz() * n_deviations;
    let clamped_history0 =
        soft_color_clamp(center.xyz(), history0.xyz(), ex.xyz(), clamp_dev).extend(history0.w);
    let clamped_history1 =
        soft_color_clamp(center.xyz(), history1.xyz(), ex.xyz(), clamp_dev).extend(history1.w);

    let clamped_history = if USE_NEIGHBORHOOD_CLAMP {
        clamped_history0 * h0_score + clamped_history1 * h1_score
    } else {
        history0 * h0_score + history1 * h1_score
    };

    let max_sample_count = 16.0;
    let current_sample_count =
        clamped_history.w * (h0_score * history0_valid + h1_score * history1_valid).clamp(0.0, 1.0);

    let filtered_center = center;
    let t = 1.0
        / (1.0
            + max_sample_count
                .min(current_sample_count * (wo_similarity + (1.0 - wo_similarity) * 0.5)));
    let mut res = clamped_history.lerp(filtered_center, t);
    res.w = current_sample_count.min(max_sample_count) + 1.0;

    res = working_to_linear(res);

    unsafe { output_tex.write(px, res.max(Vec4::ZERO)) };
}
