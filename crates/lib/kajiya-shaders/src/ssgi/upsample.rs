//! Joint bilateral upsample of the half-resolution SSAO, guided by the
//! full-resolution depth.
//!
//! Ported from kajiya's `ssgi/upsample.hlsl` (Embark Studios, MIT OR
//! Apache-2.0). Unlike kajiya, the pass receives its output size (binding
//! 4) so that loads outside of the images return zero, as they do in HLSL.

use super::load;
use crate::shared::gbuffer::GbufferDataPacked;
use crate::shared::passes::common::ExtentConstants;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{Image, spirv};

fn process_sample(
    soffset: Vec2,
    ssgi: Vec4,
    depth: f32,
    center_depth: f32,
    w_sum: &mut f32,
) -> Vec4 {
    if depth != 0.0 {
        let depth_diff = 1.0 - (center_depth / depth);
        let depth_factor = (-200.0 * depth_diff.abs()).exp2();

        // The normal weight is not used: the AO is only a guide map.
        let w = depth_factor * (-soffset.dot(soffset)).exp();
        *w_sum += w;
        ssgi * w
    } else {
        Vec4::ZERO
    }
}

fn gbuffer_normal(texel: Vec4) -> Vec3 {
    GbufferDataPacked::from(UVec4::new(
        texel.x.to_bits(),
        texel.y.to_bits(),
        texel.z.to_bits(),
        texel.w.to_bits(),
    ))
    .unpack_normal()
}

#[spirv(compute(threads(8, 8)))]
pub fn upsample_cs(
    #[spirv(descriptor_set = 0, binding = 0)] ssgi_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] gbuffer_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(uniform, descriptor_set = 0, binding = 4)] constants: &ExtentConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate().as_ivec2();
    // The depth and G-buffer have the full output size; the SSAO is half
    // of it, rounded up.
    let size = constants.output_tex_size.xy().as_ivec2();
    let half_size = (size + IVec2::ONE) / 2;

    let mut result = Vec4::ZERO;
    let mut w_sum = 0.0f32;

    let center_depth = load(depth_tex, px, size).x;
    if center_depth != 0.0 {
        // kajiya computes (and then ignores) the center normal here.
        let _center_normal = gbuffer_normal(load(gbuffer_tex, px, size));

        let kernel_half_size = 1;
        let mut y = -kernel_half_size;
        while y <= kernel_half_size {
            let mut x = -kernel_half_size;
            while x <= kernel_half_size {
                let sample_pix = px / 2 + IVec2::new(x, y);
                let depth = load(depth_tex, sample_pix * 2, size).x;
                let ssgi = load(ssgi_tex, sample_pix, half_size);
                result += process_sample(
                    Vec2::new(x as f32, y as f32),
                    ssgi,
                    depth,
                    center_depth,
                    &mut w_sum,
                );
                x += 1;
            }
            y += 1;
        }
    }

    // AO only.
    let result = Vec4::splat(result.x);
    let out = if w_sum > 1e-6 {
        result / w_sum
    } else {
        load(ssgi_tex, px / 2, half_size)
    };
    unsafe { output_tex.write(px.as_uvec2(), out) };
}
