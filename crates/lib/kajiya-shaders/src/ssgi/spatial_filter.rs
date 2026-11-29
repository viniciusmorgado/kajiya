//! Depth- and normal-aware 3x3 blur of the half-resolution SSAO.
//!
//! Ported from kajiya's `ssgi/spatial_filter.hlsl` (Embark Studios, MIT OR
//! Apache-2.0). Unlike kajiya, the pass receives its size (binding 4) so
//! that loads outside of the image return zero, as they do in HLSL.

use super::load;
use crate::shared::passes::common::ExtentConstants;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{Image, spirv};

fn process_sample(
    ssgi: Vec4,
    depth: f32,
    normal: Vec3,
    center_depth: f32,
    center_normal: Vec3,
    w_sum: &mut f32,
) -> Vec4 {
    if depth != 0.0 {
        let depth_diff = 1.0 - (center_depth / depth);
        let depth_factor = (-200.0 * depth_diff.abs()).exp2();

        let mut normal_factor = normal.dot(center_normal).max(0.0);
        normal_factor *= normal_factor;
        normal_factor *= normal_factor;

        let w = depth_factor * normal_factor;
        *w_sum += w;
        ssgi * w
    } else {
        Vec4::ZERO
    }
}

#[spirv(compute(threads(8, 8)))]
pub fn spatial_filter_cs(
    #[spirv(descriptor_set = 0, binding = 0)] ssgi_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(uniform, descriptor_set = 0, binding = 4)] constants: &ExtentConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate().as_ivec2();
    // Every image of the pass is half resolution, the size of the output.
    let size = constants.output_tex_size.xy().as_ivec2();

    let mut result = Vec4::ZERO;
    let mut w_sum = 0.0f32;

    let center_depth = load(depth_tex, px, size).x;
    if center_depth != 0.0 {
        let center_normal = load(normal_tex, px, size).xyz();
        w_sum = 1.0;
        result = load(ssgi_tex, px, size);

        let kernel_half_size = 1;
        let mut y = -kernel_half_size;
        while y <= kernel_half_size {
            let mut x = -kernel_half_size;
            while x <= kernel_half_size {
                if x != 0 || y != 0 {
                    let sample_px = px + IVec2::new(x, y);
                    let depth = load(depth_tex, sample_px, size).x;
                    let ssgi = load(ssgi_tex, sample_px, size);
                    let normal = load(normal_tex, sample_px, size).xyz();
                    result += process_sample(
                        ssgi,
                        depth,
                        normal,
                        center_depth,
                        center_normal,
                        &mut w_sum,
                    );
                }
                x += 1;
            }
            y += 1;
        }
    }

    // AO only.
    let result = Vec4::splat(result.x);
    unsafe { output_tex.write(px.as_uvec2(), result / w_sum.max(1e-5)) };
}
