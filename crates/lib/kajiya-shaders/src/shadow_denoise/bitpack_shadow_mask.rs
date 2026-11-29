// Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

//! Packs the ray-traced shadow mask into one bit per pixel, 8x4 pixels per
//! `u32` texel.
//!
//! Ported from kajiya's `shadow_denoise/bitpack_shadow_mask.hlsl` (Embark
//! Studios, MIT OR Apache-2.0) and AMD's `ffx_denoiser_shadows_prepare.hlsl`
//! (MIT). Each 8x4 group handles 4x4 tiles, one pixel per tile and thread.
//! AMD ORs the lane bits with `WaveActiveBitOr`, assuming a 32-wide wave per
//! group; here the bits go through workgroup memory instead, so any
//! subgroup size works. Pixels outside the image count as shadowed (HLSL
//! loads return zero there).

use crate::shared::passes::shadow_denoise::ShadowDenoiseConstants;
use crate::shared::passes::shadow_denoise::ffx::bit_mask_from_pixel_position;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use crate::util::sync::group_memory_barrier_with_group_sync;
use spirv_std::{Image, spirv};

type MaskTex = Image!(2D, type = u32, sampled = false);

/// Tiles handled by one group along each axis.
const TILES_PER_GROUP: u32 = 4;
/// Threads (and pixels of a tile).
const LANES: u32 = 32;

#[spirv(compute(threads(8, 4)))]
pub fn bitpack_shadow_mask_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] output_tex: &MaskTex,
    #[spirv(uniform, descriptor_set = 0, binding = 2)] constants: &ShadowDenoiseConstants,
    #[spirv(workgroup)] lane_masks: &mut [u32; (TILES_PER_GROUP * TILES_PER_GROUP * LANES)
             as usize],
    #[spirv(local_invocation_id)] gtid: UVec3,
    #[spirv(local_invocation_index)] lane: u32,
    #[spirv(workgroup_id)] gid: UVec3,
) {
    let gtid = gtid.truncate();
    let buffer_dims = constants.input_tex_size.truncate().truncate().as_uvec2();
    let tile_dims = UVec2::from_array(constants.bitpacked_shadow_mask_extent);
    let base_tile = gid.truncate() * TILES_PER_GROUP;

    // Every thread contributes its pixel's bit to each of the group's tiles.
    let mut slot = 0;
    while slot < TILES_PER_GROUP * TILES_PER_GROUP {
        let tile_id = base_tile + UVec2::new(slot / TILES_PER_GROUP, slot % TILES_PER_GROUP);
        let did = tile_id * UVec2::new(8, 4) + gtid;
        let hit_light = if did.x < buffer_dims.x && did.y < buffer_dims.y {
            let v: Vec4 = input_tex.fetch(did);
            v.x > 0.5
        } else {
            false
        };
        lane_masks[(slot * LANES + lane) as usize] = if hit_light {
            bit_mask_from_pixel_position(did)
        } else {
            0
        };
        slot += 1;
    }

    group_memory_barrier_with_group_sync();

    // One thread per tile ORs the bits. AMD clamps the tile index to the
    // image instead, rewriting the edge tiles with the same value; tiles
    // outside of the mask are simply not written here.
    if lane < TILES_PER_GROUP * TILES_PER_GROUP {
        let slot = lane;
        let tile_id = base_tile + UVec2::new(slot / TILES_PER_GROUP, slot % TILES_PER_GROUP);
        if tile_id.x < tile_dims.x && tile_id.y < tile_dims.y {
            let mut mask = 0u32;
            let mut i = 0;
            while i < LANES {
                mask |= lane_masks[(slot * LANES + i) as usize];
                i += 1;
            }
            unsafe { output_tex.write(tile_id, UVec4::splat(mask)) };
        }
    }
}
