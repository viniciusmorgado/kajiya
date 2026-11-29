//! Filters the reprojected history (in YCbCr) to the resolution of the new
//! frame, clamping bright outliers.
//!
//! Ported from kajiya's `taa/filter_history.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).

use crate::shared::color::ycbcr::srgb_to_ycbcr;
use crate::shared::math::get_uv_u;
use crate::shared::passes::common::InputOutputExtentConstants;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{Image, spirv};

fn filter_input(
    input_tex: &Tex2d,
    input_tex_size: Vec4,
    uv: Vec2,
    luma_cutoff: f32,
    kernel_radius: i32,
) -> Vec3 {
    let mut iex = Vec3::ZERO;
    let mut iwsum = 0.0;

    // The epsilon counters precision loss, which shows as stair-stepping
    // in a 2x upscale.
    let src_px = (uv * input_tex_size.xy() + Vec2::splat(1e-3))
        .floor()
        .as_ivec2();

    let k = kernel_radius;
    let mut y = -k;
    while y <= k {
        let mut x = -k;
        while x <= k {
            let spx_offset = IVec2::new(x, y);
            let spx = src_px + spx_offset;

            let distance_w =
                (-(0.8 / (k * k) as f32) * spx_offset.as_vec2().dot(spx_offset.as_vec2())).exp();

            let texel: Vec4 = input_tex.fetch(spx);
            let s = srgb_to_ycbcr(texel.xyz());

            let mut w = 1.0;
            w *= distance_w;
            w *= (luma_cutoff / s.x).saturate().powf(8.0);

            iwsum += w;
            iex += s * w;
            x += 1;
        }
        y += 1;
    }

    iex / iwsum
}

#[spirv(compute(threads(8, 8)))]
pub fn filter_history_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(uniform, descriptor_set = 0, binding = 2)] constants: &InputOutputExtentConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.xy();
    let input_tex_size = constants.input_tex_size;
    let output_tex_size = constants.output_tex_size;

    // When upscaling, history has a higher resolution than the new frame,
    // so it needs more filtering.
    let kernel_radius = if input_tex_size.x / output_tex_size.x > 1.75 {
        2
    } else {
        1
    };

    let uv = get_uv_u(px, output_tex_size);
    let filtered_luma = filter_input(input_tex, input_tex_size, uv, 1e10, kernel_radius).x;
    let result = filter_input(
        input_tex,
        input_tex_size,
        uv,
        filtered_luma * 1.001,
        kernel_radius,
    );
    unsafe { output_tex.write(px, result.extend(0.0)) };
}
