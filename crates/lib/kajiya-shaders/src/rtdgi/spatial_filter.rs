//! Final spatial filter of the diffuse GI: blurs where the temporal filter
//! has not converged yet (low alpha), steered by depth and SSAO.
//!
//! Ported from kajiya's `rtdgi/spatial_filter.hlsl` (Embark Studios, MIT OR
//! Apache-2.0), with `USE_SSAO_STEERING`.
//!
//! Bindings: 0 input, 1 depth, 2 SSAO (full resolution), 3 geometric
//! normal, 4 output, 5 `ExtentConstants` (output size).

use super::{OutTex, isize_of, load};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::interleaved_gradient_noise;
use crate::shared::math::consts::{GOLDEN_ANGLE, M_PI, M_TAU};
use crate::shared::math::{max3, square};
use crate::shared::passes::common::ExtentConstants;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::spirv;

const USE_SSAO_STEERING: bool = true;

/// Biases towards dimmer input: energy loss does not matter here (nothing
/// reads this but the lighting), noise does
/// (gpuopen.com/learn/optimized-reversible-tonemapper-for-resolve).
fn crunch(v: Vec3) -> Vec3 {
    v / (max3(v.x, v.y, v.z) + 1.0)
}

fn uncrunch(v: Vec3) -> Vec3 {
    v / (1.0 - max3(v.x, v.y, v.z))
}

#[spirv(compute(threads(8, 8)))]
pub fn spatial_filter_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] ssao_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] geometric_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] output_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 5)] constants: &ExtentConstants,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let size = isize_of(constants.output_tex_size);
    if px.x as i32 >= size.x || px.y as i32 >= size.y {
        return;
    }

    let input: Vec4 = input_tex.fetch(px);
    let center_validity = input.w;
    let center_depth = {
        let v: Vec4 = depth_tex.fetch(px);
        v.x
    };
    let center_ssao = {
        let v: Vec4 = ssao_tex.fetch(px);
        v.x
    };
    let center_value = input.xyz();
    let center_normal_vs = {
        let v: Vec4 = geometric_normal_tex.fetch(px);
        v.xyz() * 2.0 - Vec3::ONE
    };

    if center_validity == 1.0 {
        unsafe { output_tex.write(px, center_value.extend(1.0)) };
        return;
    }

    let ang_off = ((frame_constants.frame_index.wrapping_mul(23)) % 32) as f32 * M_TAU
        + interleaved_gradient_noise(px) * M_PI;

    const MAX_SAMPLE_COUNT: u32 = 8;
    let max_radius_px = (16.0f32 * 16.0).lerp(2.0 * 2.0, center_validity).sqrt();

    // Remaps the sample index to the radius: 0.5 (sqrt) samples a proper
    // circle, higher values get conical.
    const KERNEL_SHARPNESS: f32 = 0.666;

    let sample_count =
        ((4.0 * square(1.0 - center_validity)).exp2() as u32).clamp(2, MAX_SAMPLE_COUNT);

    let mut sum = crunch(center_value).extend(1.0);

    let radius_sample_mult = max_radius_px / ((MAX_SAMPLE_COUNT - 1) as f32).powf(KERNEL_SHARPNESS);

    // A fixed loop is faster than a dynamic one (on an RTX 2080).
    let mut sample_i = 1;
    while sample_i < MAX_SAMPLE_COUNT {
        let ang = (sample_i as f32 + ang_off) * GOLDEN_ANGLE;

        let radius = (sample_i as f32).powf(KERNEL_SHARPNESS) * radius_sample_mult;
        let sample_offset = Vec2::new(ang.cos(), ang.sin()) * radius;
        // HLSL `int2(uint2 + float2)` truncates towards zero.
        let sample_px = (px.as_vec2() + sample_offset).as_ivec2();

        let sample_depth = load(depth_tex, sample_px, size).x;
        let sample_val = load(input_tex, sample_px, size).xyz();
        let sample_ssao = load(ssao_tex, sample_px, size).x;

        if sample_depth != 0.0 && sample_i < sample_count {
            let mut wt = 1.0;
            wt *=
                (-100.0 * (center_normal_vs.z * (center_depth / sample_depth - 1.0)).abs()).exp2();

            if USE_SSAO_STEERING {
                wt *= (-20.0 * (sample_ssao - center_ssao).abs()).exp2();
            }

            sum += crunch(sample_val).extend(1.0) * wt;
        }

        sample_i += 1;
    }

    let norm_factor = 1.0 / sum.w.max(1e-5);
    let filtered = uncrunch(sum.xyz() * norm_factor);

    unsafe { output_tex.write(px, filtered.extend(1.0)) };
}
