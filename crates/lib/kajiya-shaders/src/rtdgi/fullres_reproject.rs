//! Reprojects last frame's filtered diffuse GI into this frame.
//!
//! Ported from kajiya's `rtdgi/fullres_reproject.hlsl` (Embark Studios, MIT
//! OR Apache-2.0). Fully valid quads get a sharpening Catmull-Rom fetch
//! (when their neighbors are valid too), partially valid ones a bilinear
//! fetch of their valid taps only.
//!
//! Deviation: the Catmull-Rom taps are clamped to the image (HLSL reads
//! zero outside).
//!
//! Bindings: 0 input (history), 1 reprojection map, 2 output, 3
//! `ExtentConstants` (output size, equal to the input size).

use super::{OutTex, isize_of, load};
use crate::shared::bilinear::{Bilinear, apply_bilinear_custom_weights};
use crate::shared::math::{get_uv_u, sign};
use crate::shared::passes::common::ExtentConstants;
use crate::shared::prelude::*;
use crate::util::image::{Tex2d, sample_catmull_rom};
use spirv_std::{Sampler, spirv};

const USE_SHARPENING_HISTORY_FETCH: bool = true;

#[spirv(compute(threads(8, 8)))]
pub fn fullres_reproject_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] reprojection_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] output_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 3)] constants: &ExtentConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_nnc: &Sampler,
    #[spirv(descriptor_set = 0, binding = 33)] sampler_lnc: &Sampler,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let output_tex_size = constants.output_tex_size;
    let size = isize_of(output_tex_size);
    if px.x as i32 >= size.x || px.y as i32 >= size.y {
        return;
    }

    let uv = get_uv_u(px, output_tex_size);

    let reproj: Vec4 = reprojection_tex.fetch(px);
    let prev_uv = uv + reproj.xy();

    let quad_reproj_valid_packed = (reproj.z * 15.0 + 0.5) as u32;

    // The sharpening (4x4) kernel needs to know whether the neighbors are
    // valid too, or it over-sharpens with fake history (moving edges rather
    // than scene features).
    let neigh_uv = uv + 0.5 * Vec2::new(sign(prev_uv.x), sign(prev_uv.y)) * output_tex_size.zw();
    let neigh: Vec4 = reprojection_tex.gather(*sampler_nnc, neigh_uv, 2);
    let reproj_valid_neigh = (neigh * 15.0 + Vec4::splat(0.5)).as_uvec4();

    let mut history = Vec4::ZERO;

    if quad_reproj_valid_packed == 0 {
        // Everything invalid
    } else if quad_reproj_valid_packed == 15 {
        if USE_SHARPENING_HISTORY_FETCH && reproj_valid_neigh.cmpeq(UVec4::splat(15)).all() {
            history = sample_catmull_rom(
                input_tex,
                output_tex_size.xy(),
                prev_uv,
                core::convert::identity,
            )
            .max(Vec4::ZERO);
        } else {
            history = input_tex.sample_by_lod(*sampler_lnc, prev_uv, 0.0);
        }
    } else {
        // Only some samples are valid: only include those, without a
        // sharpening fetch.
        let quad_reproj_valid = Vec4::new(
            ((quad_reproj_valid_packed & 1) != 0) as u32 as f32,
            ((quad_reproj_valid_packed & 2) != 0) as u32 as f32,
            ((quad_reproj_valid_packed & 4) != 0) as u32 as f32,
            ((quad_reproj_valid_packed & 8) != 0) as u32 as f32,
        );

        let bilinear = Bilinear::new(prev_uv, output_tex_size.xy());
        let s00 = load(input_tex, bilinear.px0(), size);
        let s10 = load(input_tex, bilinear.px1(), size);
        let s01 = load(input_tex, bilinear.px2(), size);
        let s11 = load(input_tex, bilinear.px3(), size);

        let weights = bilinear.custom_weights(quad_reproj_valid);

        if weights.dot(Vec4::ONE) > 1e-5 {
            history = apply_bilinear_custom_weights(s00, s10, s01, s11, weights, true);
        }
    }

    unsafe { output_tex.write(px, history) };
}
