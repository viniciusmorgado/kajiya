//! Converts the linear render output to sRGB-encoded values in the output
//! image (the swapchain or the editor viewport texture), with Catmull-Rom
//! resampling when the sizes differ.

use crate::shared::color::srgb_oetf;
use crate::shared::passes::output::FinalBlitConstants;
use crate::shared::prelude::*;
use crate::util::image::{Tex2d, sample_catmull_rom};
use spirv_std::{Image, spirv};

#[spirv(compute(threads(8, 8)))]
pub fn final_blit_cs(
    #[spirv(descriptor_set = 0, binding = 0)] main_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(uniform, descriptor_set = 0, binding = 2)] constants: &FinalBlitConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let output_size = constants.output_tex_size.xy();
    if px.x >= output_size.x as u32 || px.y >= output_size.y as u32 {
        return;
    }
    let main_size = constants.main_tex_size.xy();
    let main = if main_size != output_size {
        let uv = (px.as_vec2() + Vec2::splat(0.5)) / output_size;
        sample_catmull_rom(main_tex, main_size, uv, |v| srgb_oetf(v.xyz()).extend(1.0)).xyz()
    } else {
        let v: Vec4 = main_tex.fetch(px);
        srgb_oetf(v.xyz().clamp(Vec3::ZERO, Vec3::ONE))
    };
    unsafe { output_tex.write(px, main.extend(1.0)) };
}
