//! Probability that the new frame's input belongs to the distribution
//! estimated by the history (mean and smoothed variance).
//!
//! Ported from kajiya's `taa/input_prob.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).

use crate::shared::frame_constants::FrameConstants;
use crate::shared::passes::common::ExtentConstants;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{Image, Sampler, spirv};

#[spirv(compute(threads(8, 8)))]
pub fn input_prob_cs(
    #[spirv(descriptor_set = 0, binding = 0)] _input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] filtered_input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] filtered_input_dev_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] _history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] filtered_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 5)] reprojection_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 6)] _depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 7)] smooth_var_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 8)] velocity_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 9)] output_tex: &Image!(2D, type = f32, sampled = false),
    // `input_tex_size`: the size of the new frame.
    #[spirv(uniform, descriptor_set = 0, binding = 10)] constants: &ExtentConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_nnc: &Sampler,
    #[spirv(descriptor_set = 0, binding = 33)] sampler_lnc: &Sampler,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.xy();
    let ipx = px.as_ivec2();
    let input_tex_size = constants.output_tex_size;
    let mut input_prob = 0.0f32;

    // Input variance over a fairly large spatial neighborhood; combined
    // with a temporally filtered estimate below.
    let mut ivar = Vec3::ZERO;
    {
        let k = 1;
        let mut y = -k;
        while y <= k {
            let mut x = -k;
            while x <= k {
                let dev: Vec4 = filtered_input_dev_tex.fetch(ipx + IVec2::new(x, y) * 2);
                ivar = ivar.max(dev.xyz());
                x += 1;
            }
            y += 1;
        }
        ivar *= ivar;
    }

    let input_uv =
        (px.as_vec2() + frame_constants.view_constants.sample_offset_pixels) * input_tex_size.zw();

    let reproj: Vec4 = reprojection_tex.fetch(px);
    let closest_history: Vec4 = filtered_history_tex.sample_by_lod(*sampler_nnc, input_uv, 0.0);
    let closest_smooth_var: Vec4 =
        smooth_var_history_tex.sample_by_lod(*sampler_lnc, input_uv + reproj.xy(), 0.0);
    let closest_vel: Vec4 =
        velocity_history_tex.sample_by_lod(*sampler_lnc, input_uv + reproj.xy(), 0.0);
    let closest_vel = closest_vel.xy() * frame_constants.delta_time_seconds;

    // The smoothed temporal variance, bounded by this frame's input to
    // react quickly to large-scale temporal changes.
    let combined_var = closest_smooth_var.xyz().min(ivar * 10.0);

    // How closely this frame's input resembles the history, given the
    // variance estimate. A small neighborhood is searched, since the input
    // may flicker from frame to frame due to the temporal jitter.
    let k = 1;
    let mut y = -k;
    while y <= k {
        let mut x = -k;
        while x <= k {
            let offset = IVec2::new(x, y);
            let s: Vec4 = filtered_input_tex.fetch(ipx + offset);
            let idiff = s.xyz() - closest_history.xyz();

            let vel: Vec4 = reprojection_tex.fetch(ipx + offset);
            let vel = vel.xy();
            let vdiff = ((vel - closest_vel) / (vel + closest_vel).abs().max(Vec2::ONE)).length();

            let prob = (-1.0 * (idiff * idiff / combined_var.max(Vec3::splat(1e-6))).length()
                - 1000.0 * vdiff)
                .exp2();

            input_prob = input_prob.max(prob);
            x += 1;
        }
        y += 1;
    }

    unsafe { output_tex.write(px, Vec4::new(input_prob, 0.0, 0.0, 0.0)) };
}
