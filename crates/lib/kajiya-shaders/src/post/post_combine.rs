//! Final post-processing: bloom (glare), exposure, vignette, the display
//! transform, contrast and dithering.
//!
//! Ported from kajiya's `post_combine.hlsl` (Embark Studios, MIT OR
//! Apache-2.0). Only the paths kajiya enables are ported: display
//! transform, dither and vignette are on; grading, sharpening and the
//! histogram debug overlay (all compiled out in kajiya) are not. The
//! histogram buffer stays bound for that overlay.

use crate::shared::constants::bindless::LUT_BLUE_NOISE_256_LDR_RGBA_0;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::math::{get_uv_u, sign};
use crate::shared::passes::post::PostCombineConstants;
use crate::shared::prelude::*;
use crate::util::bindless::{BindlessTextures, bindless_texture, display_transform_srgb_bindless};
use crate::util::image::Tex2d;
use spirv_std::{Image, Sampler, spirv};

const GLARE_AMOUNT: f32 = 0.05;

/// Remaps a uniform `[0, 1]` value to a triangular distribution in
/// `[-1, 1]`.
fn triangle_remap(n: f32) -> f32 {
    let origin = n * 2.0 - 1.0;
    let v = origin / origin.abs().sqrt();
    let v = v.max(-1.0);
    v - sign(origin)
}

#[spirv(compute(threads(8, 8)))]
pub fn post_combine_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] _blur_pyramid_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] rev_blur_pyramid_tex: &Tex2d,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] _histogram_buffer: &[u32],
    #[spirv(descriptor_set = 0, binding = 4)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(uniform, descriptor_set = 0, binding = 5)] constants: &PostCombineConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_lnc: &Sampler,
    #[spirv(descriptor_set = 0, binding = 33)] sampler_llr: &Sampler,
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let uv = get_uv_u(px, constants.output_tex_size);

    let glare: Vec4 = rev_blur_pyramid_tex.sample_by_lod(*sampler_lnc, uv, 0.0);
    let input: Vec4 = input_tex.fetch(px);
    let mut col = input.xyz();

    col = col.lerp(glare.xyz(), GLARE_AMOUNT);
    col = col.max(Vec3::ZERO);

    col *= constants.input_multiplier;

    // Vignette.
    col *= (-2.0 * (uv - Vec2::splat(0.5)).length().powf(3.0)).exp();

    // A perceptually neutral display transform.
    col = display_transform_srgb_bindless(bindless_textures, sampler_llr, col);

    // Crank up the contrast.
    col = Vec3::new(
        col.x.powf(constants.contrast),
        col.y.powf(constants.contrast),
        col.z.powf(constants.contrast),
    );

    // Dither with 256x256 blue noise.
    let urand_idx = frame_constants.frame_index;
    let noise_px = (px.as_ivec2()
        + IVec2::new(
            urand_idx.wrapping_mul(59) as i32,
            urand_idx.wrapping_mul(37) as i32,
        ))
        & IVec2::splat(255);
    let noise: Vec4 =
        bindless_texture(bindless_textures, LUT_BLUE_NOISE_256_LDR_RGBA_0).fetch(noise_px);
    col += Vec3::splat(triangle_remap(noise.x) / 256.0);

    unsafe { output_tex.write(px, col.extend(1.0)) };
}
