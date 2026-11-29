//! Half-resolution view-space normals.
//!
//! Ported from kajiya's `extract_half_res_gbuffer_view_normal_rgba8.hlsl`
//! (Embark Studios, MIT OR Apache-2.0). kajiya computed a "most different
//! normal of the quad" variant and then discarded it for the plain
//! sub-pixel sample; only the latter is ported.

use crate::shared::frame_constants::FrameConstants;
use crate::shared::pack::unpack_normal_11_10_11_no_normalize;
use crate::shared::passes::common::InputOutputExtentConstants;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{Image, spirv};

#[spirv(compute(threads(8, 8)))]
pub fn extract_half_res_gbuffer_view_normal_rgba8_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(uniform, descriptor_set = 0, binding = 2)] constants: &InputOutputExtentConstants,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let output_size = constants.output_tex_size.xy().as_uvec2();
    if px.x >= output_size.x || px.y >= output_size.y {
        return;
    }
    let max_src = constants.input_tex_size.xy().as_uvec2() - UVec2::ONE;
    let src_px = (px * 2 + frame_constants.halfres_subsample_offset()).min(max_src);

    let gbuffer: Vec4 = input_tex.fetch(src_px);
    let normal_ws = unpack_normal_11_10_11_no_normalize(gbuffer.y);
    let normal_vs = (frame_constants.view_constants.world_to_view * normal_ws.extend(0.0))
        .xyz()
        .normalize();
    unsafe { output_tex.write(px, normal_vs.extend(1.0)) };
}
