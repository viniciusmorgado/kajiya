//! Golden-angle spiral gather of the color around each pixel, out to the
//! largest circle of confusion of the neighboring tiles.
//!
//! Ported from kajiya's `dof/gather.hlsl` (Embark Studios, MIT OR
//! Apache-2.0). Unlike the HLSL, tile fetches are clamped to the tile
//! image.

use crate::shared::math::consts::GOLDEN_ANGLE;
use crate::shared::math::smoothstep;
use crate::shared::passes::common::ExtentConstants;
use crate::shared::passes::dof::COC_TILE_SIZE;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{Image, Sampler, spirv};

/// Smaller is a nicer blur, larger is faster.
const RAD_SCALE: f32 = 0.4;

#[spirv(compute(threads(8, 8)))]
pub fn gather_cs(
    #[spirv(descriptor_set = 0, binding = 0)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] color_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] coc_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] coc_tiles_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(uniform, descriptor_set = 0, binding = 5)] constants: &ExtentConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_lnc: &Sampler,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let size = constants.output_tex_size;
    let texel = Vec2::new(size.z, size.w);
    let uv = (px.as_vec2() + Vec2::splat(0.5)) * texel;

    let center: Vec4 = color_tex.fetch(px);
    let mut color = center.xyz();

    let center_depth: Vec4 = depth_tex.fetch(px);
    let center_depth = center_depth.x;
    let center_size: Vec4 = coc_tex.fetch(px);
    let center_size = center_size.x.abs();
    let mut tot = 1.0f32;
    let mut radius = RAD_SCALE;

    let tile_count = (Vec2::new(size.x, size.y) / COC_TILE_SIZE as f32)
        .ceil()
        .as_ivec2();
    let center_tile = (px / COC_TILE_SIZE).as_ivec2();
    let mut max_blur_size = 0.0f32;
    let k = 2;
    let mut y = -k;
    while y <= k {
        let mut x = -k;
        while x <= k {
            let tile = (center_tile + IVec2::new(x, y)).clamp(IVec2::ZERO, tile_count - IVec2::ONE);
            let tile_coc: Vec4 = coc_tiles_tex.fetch(tile);
            max_blur_size = max_blur_size.max(tile_coc.x);
            x += 1;
        }
        y += 1;
    }

    let mut ang = 0.0f32;
    while radius < max_blur_size {
        let tc = uv + Vec2::new(ang.cos(), ang.sin()) * texel * radius;
        let sample_color: Vec4 = color_tex.sample_by_lod(*sampler_lnc, tc, 0.0);
        let sample_depth: Vec4 = depth_tex.sample_by_lod(*sampler_lnc, tc, 0.0);
        let sample_size: Vec4 = coc_tex.sample_by_lod(*sampler_lnc, tc, 0.0);
        let mut sample_size = sample_size.x.abs();

        if sample_depth.x < center_depth {
            sample_size = sample_size.clamp(0.0, center_size * 2.0);
        }

        let m = smoothstep(radius - 0.5, radius + 0.5, sample_size);
        color += (color / tot).lerp(sample_color.xyz(), m);
        tot += 1.0;
        radius += RAD_SCALE / radius;
        ang += GOLDEN_ANGLE;
    }

    color /= tot;
    unsafe { output_tex.write(px, color.extend(1.0)) };
}
