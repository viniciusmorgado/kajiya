//! Temporal filter of the resolved diffuse GI: a variance-driven color box
//! clamp of the reprojected history, with a sample count that drops where
//! the lighting changes or the path validation found changes.
//!
//! Ported from kajiya's `rtdgi/temporal_filter.hlsl` (Embark Studios, MIT
//! OR Apache-2.0), filtering in the crunched luma/chroma working space.
//! Outputs the filtered value (alpha: how converged it is, for the spatial
//! filter), the history for next frame, and the luminance moments.
//!
//! Bindings: 0 input, 1 history (reprojected), 2 variance history, 3
//! reprojection map, 4 path validation invalidity (half resolution), 5
//! output, 6 history output, 7 variance history output, 8
//! [`RtdgiTemporalFilterConstants`].

use super::{OutTex, isize_of, load, saturate_nan0, smoothstep_nan0};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::math::get_uv_u;
use crate::shared::passes::rtdgi::RtdgiTemporalFilterConstants;
use crate::shared::prelude::*;
use crate::shared::working_color_space::{
    crunched_luma_chroma_to_linear_rgb, linear_rgb_to_crunched_luma_chroma,
};
use crate::util::image::Tex2d;
use crate::util::sync::group_memory_barrier_with_group_sync;
use spirv_std::{Sampler, spirv};

const USE_BBOX_CLAMP: bool = true;
const USE_TEMPORAL_FILTER: bool = true;

const GROUP_SIZE: i32 = 8;
const KERNEL_RADIUS: i32 = 2;
const TILE_WIDTH: u32 = (GROUP_SIZE + 2 * KERNEL_RADIUS) as u32;
const TILE_TEXELS: usize = (TILE_WIDTH * TILE_WIDTH) as usize;

fn linear_to_working(v: Vec4) -> Vec4 {
    linear_rgb_to_crunched_luma_chroma(v)
}

fn working_to_linear(v: Vec4) -> Vec4 {
    crunched_luma_chroma_to_linear_rgb(v)
}

fn working_luma(v: Vec3) -> f32 {
    v.x
}

#[spirv(compute(threads(8, 8)))]
pub fn temporal_filter_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] variance_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] reprojection_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] rt_history_invalidity_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 5)] output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 6)] history_output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 7)] variance_history_output_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 8)] constants: &RtdgiTemporalFilterConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_lnc: &Sampler,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] gid: UVec3,
    #[spirv(local_invocation_index)] lindex: u32,
    #[spirv(workgroup)] input_tile: &mut [Vec4; TILE_TEXELS],
    #[spirv(workgroup)] history_luma_tile: &mut [f32; TILE_TEXELS],
) {
    let px = px.truncate();
    let output_tex_size = constants.output_tex_size;
    let size = isize_of(output_tex_size);
    let ipx = px.as_ivec2();
    let history_mult = Vec3::splat(frame_constants.pre_exposure_delta).extend(1.0);

    // The 5x5 neighborhoods of the group's pixels, loaded once into
    // workgroup memory in the working space (every pixel of the group takes
    // part, including those outside of the image).
    let tile_origin = gid.truncate().as_ivec2() * GROUP_SIZE - IVec2::splat(KERNEL_RADIUS);
    let mut i = lindex;
    while i < TILE_TEXELS as u32 {
        let p = tile_origin + IVec2::new((i % TILE_WIDTH) as i32, (i / TILE_WIDTH) as i32);
        input_tile[i as usize] = linear_to_working(load(input_tex, p, size));
        history_luma_tile[i as usize] =
            working_luma(linear_to_working(load(history_tex, p, size) * history_mult).xyz());
        i += (GROUP_SIZE * GROUP_SIZE) as u32;
    }
    group_memory_barrier_with_group_sync();

    if ipx.x >= size.x || ipx.y >= size.y {
        return;
    }

    if !USE_TEMPORAL_FILTER {
        let input: Vec4 = input_tex.fetch(px);
        unsafe {
            output_tex.write(px, input.max(Vec4::ZERO));
            history_output_tex.write(px, input.xyz().max(Vec3::ZERO).extend(32.0));
        }
        return;
    }

    let uv = get_uv_u(px, output_tex_size);

    let center = linear_to_working(input_tex.fetch(px));
    let reproj: Vec4 = reprojection_tex.fetch(px);

    let history = {
        let v: Vec4 = history_tex.fetch(px);
        linear_to_working(v * history_mult)
    };

    let mut vsum = Vec4::ZERO;
    let mut vsum2 = Vec4::ZERO;
    let mut wsum = 0.0;
    let mut hist_vsum = 0.0;

    let k = KERNEL_RADIUS;
    {
        let mut y = -k;
        while y <= k {
            let mut x = -k;
            while x <= k {
                let tile_idx =
                    ((lid.y as i32 + k + y) * TILE_WIDTH as i32 + lid.x as i32 + k + x) as usize;
                let neigh = input_tile[tile_idx];
                let hist_luma = history_luma_tile[tile_idx];

                let w =
                    (-3.0 * (x * x + y * y) as f32 / ((k as f32 + 1.0) * (k as f32 + 1.0))).exp();
                vsum += neigh * w;
                vsum2 += neigh * neigh * w;
                wsum += w;

                hist_vsum += hist_luma * w;
                x += 1;
            }
            y += 1;
        }
    }

    let ex = vsum / wsum;
    let ex2 = vsum2 / wsum;
    let dev = (ex2 - ex * ex).max(Vec4::ZERO);
    let dev = Vec4::new(dev.x.sqrt(), dev.y.sqrt(), dev.z.sqrt(), dev.w.sqrt());

    hist_vsum /= wsum;

    let moments_history = {
        let v: Vec4 = variance_history_tex.sample_by_lod(*sampler_lnc, uv + reproj.xy(), 0.0);
        v.xy()
            * Vec2::new(
                frame_constants.pre_exposure_delta,
                frame_constants.pre_exposure_delta * frame_constants.pre_exposure_delta,
            )
    };

    let center_luma = working_luma(center.xyz()) + (hist_vsum - working_luma(ex.xyz()));
    let current_moments = Vec2::new(center_luma, center_luma * center_luma);
    unsafe {
        variance_history_output_tex.write(
            px,
            moments_history
                .lerp(current_moments, 0.25)
                .max(Vec2::ZERO)
                .extend(0.0)
                .extend(0.0),
        );
    }
    let center_temporal_dev = (moments_history.y - moments_history.x * moments_history.x)
        .max(0.0)
        .sqrt();

    // A spatial-only variance estimate has halos around lighting
    // discontinuities; kajiya tried several spatiotemporal ones, this is
    // the one it kept.
    let temporal_change =
        (hist_vsum - working_luma(ex.xyz())).abs() / (hist_vsum + working_luma(ex.xyz())).max(1e-8);

    let rt_invalid = {
        let v: Vec4 = rt_history_invalidity_tex.fetch(px / 2);
        (v.x.sqrt() * 4.0).saturate()
    };
    let current_sample_count = history.w;

    let mut clamp_box_size =
        0.25f32.lerp(2.0, 1.0 - rt_invalid) * 0.333f32.lerp(1.0, reproj.w.saturate()) * 2.0;
    clamp_box_size = clamp_box_size.max(0.5);

    let nmin = center - dev * clamp_box_size;
    let nmax = center + dev * clamp_box_size;

    let clamped_history = if USE_BBOX_CLAMP {
        history
            .xyz()
            .max(nmin.xyz())
            .min(nmax.xyz())
            .extend(history.w)
    } else {
        history
    };

    let variance_adjusted_temporal_change =
        smoothstep_nan0(0.1, 1.0, 0.05 * temporal_change / center_temporal_dev);

    let mut max_sample_count = 32.0f32;
    max_sample_count = max_sample_count.lerp(4.0, variance_adjusted_temporal_change);
    max_sample_count *= 1.0f32.lerp(0.5, rt_invalid);

    let res = clamped_history.xyz().lerp(
        center.xyz(),
        1.0 / (1.0 + max_sample_count.min(current_sample_count)),
    );

    let output_sample_count = current_sample_count.min(max_sample_count) + 1.0;
    let output = working_to_linear(res.extend(output_sample_count));

    unsafe {
        history_output_tex.write(px, output);
        output_tex.write(
            px,
            output.xyz().extend(saturate_nan0(
                output_sample_count
                    * 1.0f32.lerp(0.5, rt_invalid)
                    * smoothstep_nan0(0.3, 0.0, temporal_change)
                    / 32.0,
            )),
        );
    }
}
