//! Cross-bilateral filter of the new frame (in YCbCr), clamping bright
//! outliers, plus its local standard deviation.
//!
//! Ported from kajiya's `taa/filter_input.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).

use super::decode_rgb;
use crate::shared::color::ycbcr::srgb_to_ycbcr;
use crate::shared::math::inverse_depth_relative_diff;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{Image, spirv};

struct FilteredInput {
    clamped_ex: Vec3,
    var: Vec3,
}

fn filter_input_inner(
    input_tex: &Tex2d,
    depth_tex: &Tex2d,
    px: IVec2,
    center_depth: f32,
    luma_cutoff: f32,
    depth_scale: f32,
) -> FilteredInput {
    let mut iex = Vec3::ZERO;
    let mut iex2 = Vec3::ZERO;
    let mut iwsum = 0.0;

    let mut clamped_iex = Vec3::ZERO;
    let mut clamped_iwsum = 0.0;

    let k = 1;
    let mut y = -k;
    while y <= k {
        let mut x = -k;
        while x <= k {
            let spx_offset = IVec2::new(x, y);
            let distance_w =
                (-(0.8 / (k * k) as f32) * spx_offset.as_vec2().dot(spx_offset.as_vec2())).exp();

            let spx = px + spx_offset;
            let texel: Vec4 = input_tex.fetch(spx);
            let s = srgb_to_ycbcr(decode_rgb(texel.xyz()));

            let depth: Vec4 = depth_tex.fetch(spx);
            let mut w = 1.0;
            w *= (-(depth_scale * inverse_depth_relative_diff(center_depth, depth.x)).min(16.0))
                .exp2();
            w *= distance_w;
            w *= (luma_cutoff / s.x).saturate().powf(8.0);

            clamped_iwsum += w;
            clamped_iex += s * w;

            iwsum += 1.0;
            iex += s;
            iex2 += s * s;
            x += 1;
        }
        y += 1;
    }

    clamped_iex /= clamped_iwsum;

    iex /= iwsum;
    iex2 /= iwsum;

    FilteredInput {
        clamped_ex: clamped_iex,
        var: (iex2 - iex * iex).max(Vec3::ZERO),
    }
}

#[spirv(compute(threads(8, 8)))]
pub fn filter_input_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(descriptor_set = 0, binding = 3)] dev_output_tex: &Image!(
         2D,
         type = f32,
         sampled = false
     ),
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.xy();
    let ipx = px.as_ivec2();
    let center_depth: Vec4 = depth_tex.fetch(ipx);
    let center_depth = center_depth.x;

    // Filter the input with a cross-bilateral weight based on depth.
    let filtered_input = filter_input_inner(input_tex, depth_tex, ipx, center_depth, 1e10, 200.0);

    // Filter it again, reducing the weight of inputs brighter than the
    // just-estimated luminance mean; this clamps bright outliers.
    let clamped_filtered_input = filter_input_inner(
        input_tex,
        depth_tex,
        ipx,
        center_depth,
        filtered_input.clamped_ex.x * 1.001,
        200.0,
    );

    unsafe {
        output_tex.write(px, clamped_filtered_input.clamped_ex.extend(0.0));
        dev_output_tex.write(px, filtered_input.var.sqrt().extend(0.0));
    }
}
