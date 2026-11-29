use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{Image, spirv};

/// Copies a depth buffer into the red channel of a color image.
#[spirv(compute(threads(8, 8)))]
pub fn copy_depth_to_r_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let color: Vec4 = input_tex.fetch(id.truncate());
    unsafe { output_tex.write(id.truncate(), color) };
}
