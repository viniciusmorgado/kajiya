//! The TAA resolve: blends the unjittered new frame with the clamped,
//! reprojected history, and updates the variance and velocity history.
//!
//! Ported from kajiya's `taa/taa.hlsl` (Embark Studios, MIT OR
//! Apache-2.0), with its active settings: the current frame is filtered
//! (`FILTER_CURRENT_FRAME`), history is accumulated with neighborhood
//! clamping towards `TARGET_SAMPLE_COUNT` samples, and the input
//! probability drives the history blend
//! (`USE_CONFIDENCE_BASED_HISTORY_BLEND`).

use super::{decode_rgb, encode_rgb};
use crate::shared::color::ycbcr::{srgb_to_ycbcr, ycbcr_to_srgb};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::math::{get_uv_u, smoothstep};
use crate::shared::passes::common::InputOutputExtentConstants;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use crate::util::unjitter_taa::{UnjitterSettings, sample_image_unjitter_taa};
use spirv_std::{Image, Sampler, spirv};

const TARGET_SAMPLE_COUNT: f32 = 8.0;

fn lerp3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a + (b - a) * t
}

/// HLSL `clamp` (`min(max(x, lo), hi)`), which tolerates `lo > hi`.
fn clamp3(x: Vec3, lo: Vec3, hi: Vec3) -> Vec3 {
    x.max(lo).min(hi)
}

fn fetch_blurred_history(history_tex: &Tex2d, px: IVec2, k: i32, sigma: f32) -> Vec4 {
    let mut csum = Vec4::ZERO;
    let mut wsum = 0.0;

    let mut y = -k;
    while y <= k {
        let mut x = -k;
        while x <= k {
            let c: Vec4 = history_tex.fetch(px + IVec2::new(x, y));
            let offset = Vec2::new(x as f32, y as f32) * sigma;
            let w = (-offset.dot(offset)).exp();
            csum += c * w;
            wsum += w;
            x += 1;
        }
        y += 1;
    }

    csum / wsum
}

#[spirv(compute(threads(8, 8)))]
pub fn taa_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] reprojection_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] closest_velocity_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] velocity_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 5)] _depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 6)] smooth_var_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 7)] input_prob_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 8)] temporal_output_tex: &Image!(
         2D,
         type = f32,
         sampled = false
     ),
    #[spirv(descriptor_set = 0, binding = 9)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(descriptor_set = 0, binding = 10)] smooth_var_output_tex: &Image!(
         2D,
         type = f32,
         sampled = false
     ),
    #[spirv(descriptor_set = 0, binding = 11)] velocity_output_tex: &Image!(
         2D,
         type = f32,
         sampled = false
     ),
    #[spirv(uniform, descriptor_set = 0, binding = 12)] constants: &InputOutputExtentConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_lnc: &Sampler,
    #[spirv(descriptor_set = 0, binding = 33)] sampler_llc: &Sampler,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.xy();
    let ipx = px.as_ivec2();
    let input_tex_size = constants.input_tex_size;
    let output_tex_size = constants.output_tex_size;

    let input_resolution_fraction = input_tex_size.xy() / output_tex_size.xy();
    let reproj_px = ((px.as_vec2() + Vec2::splat(0.5)) * input_resolution_fraction).as_uvec2();

    let uv = get_uv_u(px, output_tex_size);

    let history_packed: Vec4 = history_tex.fetch(px);
    let mut history = history_packed.xyz();
    let mut history_coverage = history_packed.w.max(0.0);

    let bhistory_packed = fetch_blurred_history(history_tex, ipx, 2, 1.0);
    let mut bhistory = bhistory_packed.xyz();
    let bhistory_coverage = bhistory_packed.w;

    history = srgb_to_ycbcr(history);
    bhistory = srgb_to_ycbcr(bhistory);

    let reproj: Vec4 = reprojection_tex.fetch(reproj_px);
    let closest_velocity: Vec4 = closest_velocity_tex.fetch(px);
    let reproj_xy = closest_velocity.xy();

    let input_remap = |v: Vec4| srgb_to_ycbcr(decode_rgb(v.xyz())).extend(1.0);
    let input_size = input_tex_size.xy().as_ivec2();
    let sample_offset_pixels = frame_constants.view_constants.sample_offset_pixels;

    let center_sample = sample_image_unjitter_taa(
        input_tex,
        input_size,
        ipx,
        output_tex_size.xy(),
        sample_offset_pixels,
        UnjitterSettings::default().with_kernel_half_width_pixels(1),
        input_remap,
    );

    let bcenter_sample = sample_image_unjitter_taa(
        input_tex,
        input_size,
        ipx,
        output_tex_size.xy(),
        sample_offset_pixels,
        UnjitterSettings::default().with_kernel_scale(0.333),
        input_remap,
    );

    let mut center = center_sample.color.xyz();
    let mut coverage = center_sample.coverage;

    let bcenter = bcenter_sample.color.xyz() / bcenter_sample.coverage;

    history = lerp3(history, bcenter, (1.0 - history_coverage).saturate());
    bhistory = lerp3(bhistory, bcenter, (1.0 - bhistory_coverage).saturate());

    let input_prob: Vec4 = input_prob_tex.fetch(reproj_px);
    let input_prob = input_prob.x;

    let ex = center_sample.ex;
    let ex2 = center_sample.ex2;
    let var = (ex2 - ex * ex).max(Vec3::ZERO);

    // kajiya assigns the `.x` of the history to all three channels.
    let prev_var: Vec4 = smooth_var_history_tex.sample_by_lod(*sampler_lnc, uv + reproj_xy, 0.0);
    let prev_var = Vec3::splat(prev_var.x);

    let vel_now = reproj_xy / frame_constants.delta_time_seconds;
    let vel_prev: Vec4 = velocity_history_tex.sample_by_lod(*sampler_llc, uv + reproj_xy, 0.0);
    let vel_prev = vel_prev.xy();
    let vel_diff = ((vel_now - vel_prev) / (vel_now + vel_prev).abs().max(Vec2::ONE)).length();
    let var_blend = (0.3 + 0.7 * (1.0 - reproj.z) + vel_diff).saturate();

    let mut smooth_var = var.max(lerp3(prev_var, var, var_blend));

    let var_prob_blend = input_prob.saturate();
    smooth_var = lerp3(var, smooth_var, var_prob_blend);

    let input_dev = var.sqrt();

    // Neighborhood clamping / disocclusion rejection.
    let mut clamped_history;
    {
        // A narrow color box avoids disocclusions; it widens with the input
        // confidence.
        let box_n_deviations = 0.8.lerp(3.0, input_prob);

        let nmin = ex - input_dev * box_n_deviations;
        let nmax = ex + input_dev * box_n_deviations;

        let clamped_bhistory = clamp3(bhistory, nmin, nmax);

        let clamping_event = ((bhistory - nmax).max(nmin - bhistory).max(Vec3::ZERO)
            / ex.max(Vec3::splat(0.01)))
        .length();

        let outlier3 = ((nmin - history).max(history - nmax)
            / (Vec3::splat(0.1) + history.abs().max(ex.abs()).max(Vec3::splat(1e-5))))
        .max(Vec3::ZERO);
        let boutlier3 = ((nmin - bhistory).max(bhistory - nmax)
            / (Vec3::splat(0.1) + bhistory.abs().max(ex.abs()).max(Vec3::splat(1e-5))))
        .max(Vec3::ZERO);

        // Temporal outliers in the sharp and the blurry history.
        let outlier = outlier3.x.max(outlier3.y.max(outlier3.z));
        let boutlier = boutlier3.x.max(boutlier3.y.max(boutlier3.z));

        let history_uv = uv + reproj_xy;
        let history_valid = history_uv == history_uv.clamp(Vec2::ZERO, Vec2::ONE);

        if history_valid {
            let non_disoccluding_outliers = (outlier - boutlier).max(0.0) * 10.0;

            let unclamped_history_detail = history - clamped_bhistory;

            // Temporal luminance difference: history edges, peaking when
            // clamping happens.
            let temporal_clamping_detail =
                (unclamped_history_detail.x / input_dev.x.max(1e-3)).abs() * 0.05;

            // Near 1 when temporal clamping is low, near 0 on disocclusions.
            let temporal_stability = (1.0 - temporal_clamping_detail).saturate();

            let allow_unclamped_detail = non_disoccluding_outliers.saturate() * temporal_stability;

            // The blurry history is clamped because the input has lower
            // fidelity than history. Its high frequencies are split off and
            // selectively re-added, attenuated to avoid false detail.
            let mut history_detail = history - bhistory;

            // Selectively stabilize some detail with unclamped history.
            history_detail = lerp3(
                history_detail,
                unclamped_history_detail,
                allow_unclamped_detail,
            );

            // How much clamping initially happened to the blurry history.
            let initial_bclamp_amount = ((clamped_bhistory - bhistory).dot(bcenter - bhistory)
                / (1e-5f32)
                    .max((clamped_bhistory - bhistory).length() * (bcenter - bhistory).length()))
            .saturate();

            // Ditto, after adjusting for `allow_unclamped_detail`.
            let effective_clamp_amount =
                initial_bclamp_amount.saturate() * (1.0 - allow_unclamped_detail);

            // Where the blurry history was clamped, drop the detail too.
            let keep_detail = 1.0 - effective_clamp_amount;
            history_detail *= keep_detail;

            // The full-frequency output.
            clamped_history = clamped_bhistory + history_detail;

            if input_resolution_fraction.x < 1.0 {
                // When temporally upsampling, a clamping event leaves
                // pixelation until enough reduced-resolution samples are
                // accumulated; dampening history coverage speeds that up.
                history_coverage *= 0.0
                    .lerp(0.9, keep_detail)
                    .lerp(1.0, (10.0 * clamping_event).saturate());
            }
        } else {
            clamped_history = clamped_bhistory;
            coverage = 1.0;
            center = bcenter;
            history_coverage = 0.0;
        }

        // With high input confidence, blend in unclamped history.
        clamped_history = lerp3(clamped_history, history, smoothstep(0.5, 1.0, input_prob));
    }

    let mut total_coverage = (history_coverage + coverage).max(1e-5);
    let mut temporal_result = (clamped_history * history_coverage + center) / total_coverage;

    let max_coverage = (TARGET_SAMPLE_COUNT
        / (input_resolution_fraction.x * input_resolution_fraction.y))
        .max(2.0);

    total_coverage = total_coverage.min(max_coverage);
    coverage = total_coverage;

    temporal_result = ycbcr_to_srgb(temporal_result);
    temporal_result = encode_rgb(temporal_result);
    temporal_result = temporal_result.max(Vec3::ZERO);

    unsafe {
        smooth_var_output_tex.write(px, smooth_var.extend(0.0));
        temporal_output_tex.write(px, temporal_result.extend(coverage));
        // kajiya's `this_frame_result` starts at zero alpha, so its color is
        // the temporal result and its alpha stays zero.
        output_tex.write(px, temporal_result.extend(0.0));
        // Uses the closest depth's velocity, compared against closest depth.
        velocity_output_tex.write(
            px,
            (reproj_xy / frame_constants.delta_time_seconds)
                .extend(0.0)
                .extend(0.0),
        );
    }
}
