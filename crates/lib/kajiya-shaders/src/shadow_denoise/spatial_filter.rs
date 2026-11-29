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

//! Spatial pass of the shadow denoiser: one edge-aware 3x3 a-trous
//! iteration (run with steps 1, 2 and 4) over the temporally accumulated
//! mask, weighted by the shadow variance, depth and normal similarity.
//!
//! Ported from kajiya's `shadow_denoise/spatial_filter.hlsl` (Embark
//! Studios, MIT OR Apache-2.0) and AMD's `ffx_denoiser_shadows_filter.hlsl`
//! (MIT), with kajiya's variance-dependent kernel sharpening. Tiles the
//! temporal pass cleared are written as fully lit / fully shadowed.
//!
//! The group caches a 16x16 region (its 8x8 pixels and 4 on each side) in
//! workgroup memory, as half floats like AMD; loads are clamped to the
//! image. Pixels outside of the image take part in the barrier but are not
//! shadow receivers and write nothing.

use crate::shared::pack::{pack_2x16f_uint, unpack_2x16f_uint};
use crate::shared::passes::shadow_denoise::ShadowSpatialFilterConstants;
use crate::shared::passes::shadow_denoise::ffx::{
    TILE_META_DATA_CLEAR_MASK, TILE_META_DATA_LIGHT_MASK, rounded_divide, tile_from_linear_index,
};
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use crate::util::sync::group_memory_barrier_with_group_sync;
use spirv_std::{Image, spirv};

type OutTex = Image!(2D, type = f32, sampled = false);
type MetaTex = Image!(2D, type = u32, sampled = true);

/// Side of the cached region.
const CACHE_SIDE: i32 = 16;
const CACHE_SIZE: usize = (CACHE_SIDE * CACHE_SIDE) as usize;

/// Relative depth difference giving half the weight.
const DEPTH_SIMILARITY_SIGMA: f32 = 0.01;

/// The pass index AMD's filter receives; kajiya always passes 0 (cleared
/// tiles are written by every pass).
const PASS_IDX: u32 = 0;

struct GroupCache<'a> {
    input: &'a mut [u32; CACHE_SIZE],
    depth: &'a mut [f32; CACHE_SIZE],
    normals_xy: &'a mut [u32; CACHE_SIZE],
    normals_zw: &'a mut [u32; CACHE_SIZE],
}

fn cache_index(idx: IVec2) -> usize {
    (idx.y * CACHE_SIDE + idx.x) as usize
}

impl GroupCache<'_> {
    fn load_input(&self, idx: IVec2) -> Vec2 {
        unpack_2x16f_uint(self.input[cache_index(idx)])
    }

    fn load_depth(&self, idx: IVec2) -> f32 {
        self.depth[cache_index(idx)]
    }

    fn load_normals(&self, idx: IVec2) -> Vec3 {
        let i = cache_index(idx);
        unpack_2x16f_uint(self.normals_xy[i]).extend(unpack_2x16f_uint(self.normals_zw[i]).x)
    }

    fn store(&mut self, idx: IVec2, normals: Vec3, input: Vec2, depth: f32) {
        let i = cache_index(idx);
        self.input[i] = pack_2x16f_uint(input);
        self.depth[i] = depth;
        self.normals_xy[i] = pack_2x16f_uint(normals.truncate());
        self.normals_zw[i] = pack_2x16f_uint(Vec2::new(normals.z, 0.0));
    }
}

fn in_bounds(px: UVec2, buffer_dims: UVec2) -> bool {
    px.x < buffer_dims.x && px.y < buffer_dims.y
}

fn read_depth(depth_tex: &Tex2d, px: UVec2) -> f32 {
    let v: Vec4 = depth_tex.fetch(px);
    v.x
}

/// Outside of the image, depth reads as zero (the sky) in HLSL.
fn is_shadow_receiver(depth_tex: &Tex2d, px: UVec2, buffer_dims: UVec2) -> bool {
    in_bounds(px, buffer_dims) && read_depth(depth_tex, px) != 0.0
}

fn initialize_group_shared_memory(
    input_tex: &Tex2d,
    geometric_normal_tex: &Tex2d,
    depth_tex: &Tex2d,
    buffer_dims: UVec2,
    did: IVec2,
    gtid: IVec2,
    cache: &mut GroupCache,
) {
    // X A
    // B C
    let did = did - IVec2::splat(4);
    let max_px = buffer_dims.as_ivec2() - IVec2::ONE;
    let mut k = 0;
    while k < 4 {
        let offset = IVec2::new((k & 1) * 8, (k >> 1) * 8);
        let p = (did + offset).clamp(IVec2::ZERO, max_px).as_uvec2();
        let normal: Vec4 = geometric_normal_tex.fetch(p);
        let normals = normal.truncate() * 2.0 - Vec3::ONE;
        let input: Vec4 = input_tex.fetch(p);
        let depth = read_depth(depth_tex, p);
        cache.store(gtid + offset, normals, input.truncate().truncate(), depth);
        k += 1;
    }
}

fn shadow_similarity(x1: f32, x2: f32, sigma: f32) -> f32 {
    (-(x1 - x2).abs() / sigma).exp()
}

fn depth_similarity(x1: f32, x2: f32, sigma: f32) -> f32 {
    let depth_diff = 1.0 - (x1 / x2);
    (-depth_diff.abs() / sigma).exp2()
}

fn normal_similarity(x1: Vec3, x2: Vec3) -> f32 {
    x1.dot(x2).saturate().powf(32.0)
}

/// Returns `(weight_sum, shadow_sum)` of the 3x3 a-trous kernel around
/// `gtid` (in cache coordinates).
fn denoise_from_group_shared_memory(
    gtid: IVec2,
    cache: &GroupCache,
    depth: f32,
    stepsize: u32,
) -> (f32, Vec2) {
    // The center sample.
    let shadow_center = cache.load_input(gtid);
    let normal_center = cache.load_normals(gtid);

    let mut weight_sum = 1.0;
    let mut shadow_sum = shadow_center;

    // AMD can blur the variance here; kajiya reads it as is.
    let variance = shadow_center.y;
    let std_deviation = (variance + 1e-9).max(0.0).sqrt();
    let depth_center = depth;

    // kajiya: narrow down the kernel when the variance is already low.
    // Very ad-hoc; helps with thin/small shadow casters.
    let s = (1.0 - 2.0 * std_deviation).max(0.0);
    let kernel_sharpening = (1.0 - s * s).max(1e-10);
    let kernel = [
        1.0,
        (-0.584_962_5 / kernel_sharpening).exp2(), // 2/3
        (-2.584_962_5 / kernel_sharpening).exp2(), // 1/6
    ];

    let k = 1;
    let mut y = -k;
    while y <= k {
        let mut x = -k;
        while x <= k {
            let step = IVec2::new(x, y) * stepsize as i32;
            let gtid_idx = gtid + step;

            let depth_neigh = cache.load_depth(gtid_idx);
            let normal_neigh = cache.load_normals(gtid_idx);
            let shadow_neigh = cache.load_input(gtid_idx);

            // Zero weight for the center (already counted) and sky pixels.
            let skip = (x == 0 && y == 0) || depth_neigh >= 1.0 || depth_neigh <= 0.0;
            if !skip {
                // The edge-stopping function.
                let mut w = kernel[x.unsigned_abs() as usize] * kernel[y.unsigned_abs() as usize];
                w *= shadow_similarity(shadow_center.x, shadow_neigh.x, std_deviation);
                w *= depth_similarity(depth_center, depth_neigh, DEPTH_SIMILARITY_SIGMA);
                w *= normal_similarity(normal_center, normal_neigh);

                shadow_sum += Vec2::new(w, w * w) * shadow_neigh;
                weight_sum += w;
            }
            x += 1;
        }
        y += 1;
    }

    (weight_sum, shadow_sum)
}

#[spirv(compute(threads(8, 8)))]
pub fn spatial_filter_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] meta_tex: &MetaTex,
    #[spirv(descriptor_set = 0, binding = 2)] geometric_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] output_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 5)] constants: &ShadowSpatialFilterConstants,
    #[spirv(workgroup)] shared_input: &mut [u32; CACHE_SIZE],
    #[spirv(workgroup)] shared_depth: &mut [f32; CACHE_SIZE],
    #[spirv(workgroup)] shared_normals_xy: &mut [u32; CACHE_SIZE],
    #[spirv(workgroup)] shared_normals_zw: &mut [u32; CACHE_SIZE],
    #[spirv(global_invocation_id)] px: UVec3,
    #[spirv(local_invocation_id)] gtid: UVec3,
    #[spirv(workgroup_id)] gid: UVec3,
) {
    let px = px.truncate();
    let gtid = gtid.truncate();
    let gid = gid.truncate();
    let buffer_dims = constants.input_tex_size.truncate().truncate().as_uvec2();
    let mut cache = GroupCache {
        input: shared_input,
        depth: shared_depth,
        normals_xy: shared_normals_xy,
        normals_zw: shared_normals_zw,
    };

    // The tile metadata the temporal pass wrote; uniform over the group.
    let mask_extent = UVec2::from_array(constants.bitpacked_shadow_mask_extent);
    let tile = tile_from_linear_index(
        gid.y * rounded_divide(buffer_dims.x, 8) + gid.x,
        mask_extent.x,
    );
    let meta_data = if tile.y < mask_extent.y {
        let v: UVec4 = meta_tex.fetch(tile);
        v.x
    } else {
        0
    };
    let is_cleared = meta_data & TILE_META_DATA_CLEAR_MASK != 0;
    let all_in_light = meta_data & TILE_META_DATA_LIGHT_MASK != 0;

    let mut write_results = false;
    let mut results = Vec2::ZERO;
    if is_cleared {
        if PASS_IDX != 1 {
            results.x = if all_in_light { 1.0 } else { 0.0 };
            write_results = true;
        }
    } else {
        // AMD's `ApplyFilterWithPrecache`.
        let mut weight_sum = 1.0;
        let mut shadow_sum = Vec2::ZERO;

        initialize_group_shared_memory(
            input_tex,
            geometric_normal_tex,
            depth_tex,
            buffer_dims,
            px.as_ivec2(),
            gtid.as_ivec2(),
            &mut cache,
        );
        let needs_denoiser = is_shadow_receiver(depth_tex, px, buffer_dims);
        group_memory_barrier_with_group_sync();
        if needs_denoiser {
            let depth = read_depth(depth_tex, px);
            // Center the threads in the cache.
            let (ws, ss) = denoise_from_group_shared_memory(
                gtid.as_ivec2() + IVec2::splat(4),
                &cache,
                depth,
                constants.step_size,
            );
            weight_sum = ws;
            shadow_sum = ss;
        }

        let mean = shadow_sum.x / weight_sum;
        let variance = shadow_sum.y / (weight_sum * weight_sum);
        results = Vec2::new(mean, variance);
        write_results = true;
    }

    if write_results && in_bounds(px, buffer_dims) {
        let output = results.max(Vec2::ZERO);
        unsafe { output_tex.write(px, output.extend(0.0).extend(0.0)) };
    }
}
