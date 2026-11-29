//! Upsampling pass of the bloom pyramid.

use crate::shared::passes::post::RevBlurConstants;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{Image, Sampler, spirv};

#[spirv(compute(threads(8, 8)))]
pub fn rev_blur_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tail_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(uniform, descriptor_set = 0, binding = 3)] constants: &RevBlurConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_lnc: &Sampler,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let pyramid_col: Vec4 = input_tail_tex.fetch(px.truncate());

    let inv_size = Vec2::ONE
        / Vec2::new(
            constants.output_extent_x as f32,
            constants.output_extent_y as f32,
        );

    // 3x3 box of bilinear taps.
    const K: i32 = 1;
    let mut self_col = Vec4::ZERO;
    let mut y = -K;
    while y <= K {
        let mut x = -K;
        while x <= K {
            let uv = (px.truncate().as_vec2() + Vec2::splat(0.5) + Vec2::new(x as f32, y as f32))
                * inv_size;
            let sample: Vec4 = input_tex.sample_by_lod(*sampler_lnc, uv, 0.0);
            self_col += sample;
            x += 1;
        }
        y += 1;
    }
    self_col /= ((2 * K + 1) * (2 * K + 1)) as f32;

    let exponential_falloff = 0.6;
    let t = constants.self_weight * exponential_falloff;
    unsafe { output_tex.write(px.truncate(), self_col * (1.0 - t) + pyramid_col * t) };
}
