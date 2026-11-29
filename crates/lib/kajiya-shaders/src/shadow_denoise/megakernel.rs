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

//! Temporal pass of the shadow denoiser ("megakernel"): classifies each 8x8
//! tile, clears the tiles that need no denoising, and accumulates the mask
//! of the others over time, clamped to its local neighborhood.
//!
//! Ported from kajiya's `shadow_denoise/megakernel.hlsl` (Embark Studios,
//! MIT OR Apache-2.0) and AMD's `ffx_denoiser_shadows_tileclassification.hlsl`
//! (MIT), including kajiya's changes ("Tom:" comments in the original):
//! the history comes from kajiya's reprojection map instead of AMD's
//! velocity-based disocclusion test, is sampled with Catmull-Rom, and
//! blended linearly with a soft neighborhood clamp.
//!
//! Deviations: AMD's group-wide `AllTrue` takes the `WaveActiveAllTrue`
//! fast path when the wave is 64 wide; here it always goes through
//! workgroup memory, so any subgroup size works. As in kajiya, every pixel
//! is a shadow receiver (its `IsShadowReciever` is a stub returning true),
//! so the sky tile skip never triggers. Pixels of the edge groups that fall
//! outside of the image take part in the group's barriers but read zeros
//! and write nothing.

use crate::shared::frame_constants::FrameConstants;
use crate::shared::passes::shadow_denoise::ShadowDenoiseConstants;
use crate::shared::passes::shadow_denoise::ffx::{
    KERNEL_RADIUS, TILE_META_DATA_CLEAR_MASK, TILE_META_DATA_LIGHT_MASK, kernel_weights,
    linear_tile_index, remap_lane_8x8, rounded_divide, tile_from_linear_index,
    tile_index_from_pixel_position,
};
use crate::shared::prelude::*;
use crate::shared::soft_color_clamp::soft_color_clamp;
use crate::util::image::{Tex2d, sample_catmull_rom};
use crate::util::sync::group_memory_barrier_with_group_sync;
use spirv_std::arch::atomic_or;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::{Image, spirv};

type OutTex = Image!(2D, type = f32, sampled = false);
type MaskTex = Image!(2D, type = u32, sampled = true);
type MetaTex = Image!(2D, type = u32, sampled = false);

/// Rows of the neighborhood cache: the group's 8 rows plus 8 above and 8
/// below.
const NEIGHBORHOOD_ROWS: usize = 24;
const NEIGHBORHOOD_SIZE: usize = 8 * NEIGHBORHOOD_ROWS;

/// Don't accumulate more samples than this, so that the variance estimate
/// is quick, and contact shadows turn crispy sooner.
const MAX_SAMPLE_COUNT: f32 = 32.0;

/// The pass images, passed by value (Rust-GPU cannot keep references to
/// images behind a pointer).
#[derive(Clone, Copy)]
struct Inputs<'a> {
    shadow_mask_tex: &'a Tex2d,
    bitpacked_shadow_mask_tex: &'a MaskTex,
    prev_moments_tex: &'a Tex2d,
    prev_accum_tex: &'a Tex2d,
    output_moments_tex: &'a OutTex,
    temporal_output_tex: &'a OutTex,
    meta_output_tex: &'a MetaTex,
}

/// Sizes every helper needs. Kept apart from [`Inputs`]: Rust-GPU cannot
/// lower structs mixing image references and data.
#[derive(Clone, Copy)]
struct Dims {
    buffer_dims: UVec2,
    tex_size: Vec4,
    mask_extent: UVec2,
}

impl Inputs<'_> {
    fn in_bounds(self, d: Dims, px: UVec2) -> bool {
        px.x < d.buffer_dims.x && px.y < d.buffer_dims.y
    }

    fn read_raytraced_shadow_mask(self, d: Dims, linear_tile_index: u32) -> u32 {
        let tile = tile_from_linear_index(linear_tile_index, d.mask_extent.x);
        if tile.y < d.mask_extent.y {
            let v: UVec4 = self.bitpacked_shadow_mask_tex.fetch(tile);
            v.x
        } else {
            0
        }
    }

    fn write_metadata(self, d: Dims, linear_tile_index: u32, mask: u32) {
        let tile = tile_from_linear_index(linear_tile_index, d.mask_extent.x);
        if tile.y < d.mask_extent.y {
            unsafe { self.meta_output_tex.write(tile, UVec4::splat(mask)) };
        }
    }

    fn write_reprojection_results(self, d: Dims, px: UVec2, shadow_clamped_variance: Vec2) {
        if self.in_bounds(d, px) {
            unsafe {
                self.temporal_output_tex
                    .write(px, shadow_clamped_variance.extend(0.0).extend(0.0))
            };
        }
    }

    fn write_moments(self, d: Dims, px: UVec2, mut moments: Vec4) {
        moments.z = moments.z.min(MAX_SAMPLE_COUNT);
        if self.in_bounds(d, px) {
            unsafe { self.output_moments_tex.write(px, moments) };
        }
    }

    fn hits_light(self, d: Dims, px: UVec2) -> f32 {
        if self.in_bounds(d, px) {
            let v: Vec4 = self.shadow_mask_tex.fetch(px);
            v.x
        } else {
            0.0
        }
    }

    fn read_previous_moments(self, d: Dims, uv: Vec2) -> Vec4 {
        let mut moments = sample_catmull_rom(
            self.prev_moments_tex,
            d.tex_size.truncate().truncate(),
            uv,
            core::convert::identity,
        );
        // Clamp EX2 and sample count.
        moments.y = moments.y.max(0.0);
        moments.z = moments.z.max(0.0);
        moments
    }

    fn read_history(self, d: Dims, uv: Vec2) -> f32 {
        sample_catmull_rom(
            self.prev_accum_tex,
            d.tex_size.truncate().truncate(),
            uv,
            core::convert::identity,
        )
        .x
    }

    fn tiles_per_row(self, d: Dims) -> u32 {
        rounded_divide(d.buffer_dims.x, 8)
    }

    /// Whether the 7x7 region the spatial passes reach around the 8x8 tile
    /// `gid` is entirely lit / entirely shadowed.
    fn search_spatial_region(self, d: Dims, gid: UVec2) -> (bool, bool) {
        // The spatial passes reach 1 + 2 + 4 = 7 pixels around each block.
        // The masks are 8x4, so the vertical stride is larger: each x is
        // a 4x4 block, xx a whole 8x4 mask, yy the tile being worked on.
        //
        // xx xx xx
        // xx xx xx
        // xx yy xx <-- yy here is the base_tile below
        // xx yy xx
        // xx xx xx
        // xx xx xx
        let base_tile = tile_index_from_pixel_position(gid * 8).as_ivec2();
        let max_tile = IVec2::new(
            rounded_divide(d.buffer_dims.x, 8) as i32,
            rounded_divide(d.buffer_dims.y, 4) as i32,
        ) - IVec2::ONE;

        let mut combined_or_mask = 0u32;
        let mut combined_and_mask = 0xffff_ffffu32;
        let mut j = -2;
        while j <= 3 {
            let mut i = -1;
            while i <= 1 {
                let tile_index = (base_tile + IVec2::new(i, j)).clamp(IVec2::ZERO, max_tile);
                let shadow_mask = self.read_raytraced_shadow_mask(
                    d,
                    linear_tile_index(tile_index.as_uvec2(), d.buffer_dims.x),
                );
                combined_or_mask |= shadow_mask;
                combined_and_mask &= shadow_mask;
                i += 1;
            }
            j += 1;
        }

        (combined_and_mask == 0xffff_ffff, combined_or_mask == 0)
    }

    /// The horizontal part of the 17x17 local neighborhood kernel, read
    /// from the bit-packed mask.
    fn horizontal_neighborhood(self, d: Dims, did: IVec2, weights: &[f32; 9]) -> f32 {
        // Prevent vertical out of bounds access.
        if did.y < 0 || did.y >= d.buffer_dims.y as i32 {
            return 0.0;
        }
        let did = did.as_uvec2();

        let tile_index = tile_index_from_pixel_position(did);
        let linear_tile_index = linear_tile_index(tile_index, d.buffer_dims.x);

        let is_first_tile_in_row = tile_index.x == 0;
        let is_last_tile_in_row = tile_index.x == self.tiles_per_row(d) - 1;

        let left_tile = if is_first_tile_in_row {
            0
        } else {
            self.read_raytraced_shadow_mask(d, linear_tile_index - 1)
        };
        let center_tile = self.read_raytraced_shadow_mask(d, linear_tile_index);
        let right_tile = if is_last_tile_in_row {
            0
        } else {
            self.read_raytraced_shadow_mask(d, linear_tile_index + 1)
        };

        // The 8 bits of our row in each of the neighboring tiles, combined
        // into [left, center, right] from the least significant bit.
        let row_base_index = (did.y % 4) * 8;
        let left = (left_tile >> row_base_index) & 0xff;
        let center = (center_tile >> row_base_index) & 0xff;
        let right = (right_tile >> row_base_index) & 0xff;
        let mut neighborhood = left | (center << 8) | (right << 16);

        // Shift so that our pixel ends up at bit 8, the center of the
        // kernel.
        neighborhood >>= did.x % 8;

        // For one sample per pixel this is both the mean and the variance.
        let mut moment = 0.0;
        let mut i = 0;
        while i < 17 {
            if neighborhood & (1u32 << i) != 0 {
                let offset = if i < 8 { 8 - i } else { i - 8 };
                moment += weights[offset as usize];
            }
            i += 1;
        }
        moment
    }

    fn compute_local_neighborhood(
        self,
        d: Dims,
        did: IVec2,
        gtid: UVec2,
        neighborhood: &mut [f32; NEIGHBORHOOD_SIZE],
        weights: &[f32; 9],
    ) -> f32 {
        let upper = self.horizontal_neighborhood(d, did - IVec2::new(0, 8), weights);
        let center = self.horizontal_neighborhood(d, did, weights);
        let lower = self.horizontal_neighborhood(d, did + IVec2::new(0, 8), weights);

        let column = gtid.x as usize * NEIGHBORHOOD_ROWS;
        let row = gtid.y as usize;
        neighborhood[column + row] = upper;
        neighborhood[column + row + 8] = center;
        neighborhood[column + row + 16] = lower;

        group_memory_barrier_with_group_sync();

        // First combine our own values: KERNEL_RADIUS pixels up is our
        // upper value and KERNEL_RADIUS pixels down our lower one.
        let radius = KERNEL_RADIUS as usize;
        let mut local_neighborhood = center * weights[0];
        local_neighborhood += upper * weights[radius];
        local_neighborhood += lower * weights[radius];

        // Then the neighboring values.
        let mut i = 1;
        while i < radius {
            let upper_value = neighborhood[column + 8 + row - i];
            let lower_value = neighborhood[column + 8 + row + i];
            local_neighborhood += (upper_value + lower_value) * weights[i];
            i += 1;
        }
        local_neighborhood
    }

    fn write_tile_metadata(
        self,
        d: Dims,
        gid: UVec2,
        gtid: UVec2,
        is_cleared: bool,
        all_in_light: bool,
    ) {
        if gtid == UVec2::ZERO {
            let light_mask = if all_in_light {
                TILE_META_DATA_LIGHT_MASK
            } else {
                0
            };
            let clear_mask = if is_cleared {
                TILE_META_DATA_CLEAR_MASK
            } else {
                0
            };
            self.write_metadata(
                d,
                gid.y * self.tiles_per_row(d) + gid.x,
                light_mask | clear_mask,
            );
        }
    }

    /// Sets every target of a skipped tile to sensible values: neighboring
    /// active tiles may read them.
    fn clear_targets(
        self,
        d: Dims,
        did: UVec2,
        gtid: UVec2,
        gid: UVec2,
        shadow_value: f32,
        is_shadow_receiver: bool,
        all_in_light: bool,
    ) {
        self.write_tile_metadata(d, gid, gtid, true, all_in_light);
        // Mean, variance.
        self.write_reprojection_results(d, did, Vec2::new(shadow_value, 0.0));

        // Tom: AMD's sample count for receivers here was 1, but this makes
        // previously fully lit tiles stand out as they enter the penumbra
        // due to their different convergence rate. With a count above 1
        // the pixels are considered (partially) converged.
        let temporal_sample_count = if is_shadow_receiver { 8.0 } else { 0.0 };

        // Mean, variance, temporal sample count, local neighborhood.
        self.write_moments(
            d,
            did,
            Vec4::new(shadow_value, 0.0, temporal_sample_count, shadow_value),
        );
    }
}

/// AMD's `ThreadGroupAllTrue`, always through workgroup memory. Must be
/// called by every thread of the group.
fn thread_group_all_true(val: bool, false_count: &mut u32) -> bool {
    group_memory_barrier_with_group_sync();
    *false_count = 0;
    group_memory_barrier_with_group_sync();
    if !val {
        unsafe {
            atomic_or::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(
                false_count,
                1,
            );
        }
    }
    group_memory_barrier_with_group_sync();
    *false_count == 0
}

#[spirv(compute(threads(8, 8)))]
pub fn megakernel_cs(
    #[spirv(descriptor_set = 0, binding = 0)] shadow_mask_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] bitpacked_shadow_mask_tex: &MaskTex,
    #[spirv(descriptor_set = 0, binding = 2)] prev_moments_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] prev_accum_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] reprojection_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 5)] output_moments_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 6)] temporal_output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 7)] meta_output_tex: &MetaTex,
    #[spirv(uniform, descriptor_set = 0, binding = 8)] constants: &ShadowDenoiseConstants,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(workgroup)] false_count: &mut u32,
    #[spirv(workgroup)] neighborhood: &mut [f32; NEIGHBORHOOD_SIZE],
    #[spirv(local_invocation_index)] group_index: u32,
    #[spirv(workgroup_id)] gid: UVec3,
) {
    let inputs = Inputs {
        shadow_mask_tex,
        bitpacked_shadow_mask_tex,
        prev_moments_tex,
        prev_accum_tex,
        output_moments_tex,
        temporal_output_tex,
        meta_output_tex,
    };
    let d = Dims {
        buffer_dims: constants.input_tex_size.truncate().truncate().as_uvec2(),
        tex_size: constants.input_tex_size,
        mask_extent: UVec2::from_array(constants.bitpacked_shadow_mask_extent),
    };

    let gid = gid.truncate();
    // Lanes are remapped so that 2x2 quads are consecutive (AMD reads its
    // velocity across quads; kajiya does not, but keeps the layout).
    let gtid = remap_lane_8x8(group_index);
    let did = gid * 8 + gtid;

    // kajiya's `FFX_DNSR_Shadows_IsShadowReciever` is a stub returning true.
    let is_shadow_receiver = true;

    let skip_sky = thread_group_all_true(!is_shadow_receiver, false_count);
    if skip_sky {
        inputs.clear_targets(d, did, gtid, gid, 0.0, is_shadow_receiver, false);
        return;
    }

    let (all_in_light, all_in_shadow) = inputs.search_spatial_region(d, gid);
    // Either all_in_light or all_in_shadow is true when the tile is skipped.
    let shadow_value = if all_in_light { 1.0 } else { 0.0 };

    let can_skip = all_in_light || all_in_shadow;
    // The whole tile is processed if a single lane can't be skipped.
    let skip_tile = thread_group_all_true(can_skip, false_count);
    if skip_tile {
        inputs.clear_targets(
            d,
            did,
            gtid,
            gid,
            shadow_value,
            is_shadow_receiver,
            all_in_light,
        );
        return;
    }

    inputs.write_tile_metadata(d, gid, gtid, false, false);

    let weights = kernel_weights();
    let reproj: Vec4 = if inputs.in_bounds(d, did) {
        reprojection_tex.fetch(did)
    } else {
        Vec4::ZERO
    };
    let local_neighborhood =
        inputs.compute_local_neighborhood(d, did.as_ivec2(), gtid, neighborhood, &weights);

    let uv = (did.as_vec2() + Vec2::splat(0.5)) * constants.input_tex_size.zw();
    let history_uv = uv + reproj.truncate().truncate();

    let mut moments_current = Vec4::ZERO;
    let mut variance = 0.0;
    let mut shadow_clamped = 0.0;
    // Sky pixels are not processed.
    if is_shadow_receiver {
        let shadow_current = inputs.hits_light(d, did);

        // The reprojection map flags the validity of the 4 bilinear taps
        // of the history in its `z`, as 4 bits over 15.
        let quad_reproj_valid_packed = (reproj.z * 15.0 + 0.5) as u32;

        // Moments and variance.
        let previous_moments = {
            let is_disoccluded = quad_reproj_valid_packed & 0b1111 != 0b1111;
            // Can't trust the previous moments on disocclusion.
            let previous_moments = if is_disoccluded {
                Vec4::ZERO
            } else {
                inputs.read_previous_moments(d, history_uv)
            };

            let old_m = previous_moments.x;
            let old_s = previous_moments.y;
            let sample_count = previous_moments.z + 1.0;
            let new_m = old_m.lerp(shadow_current, 1.0 / sample_count);
            let new_s = old_s.lerp(
                (shadow_current - old_m) * (shadow_current - new_m),
                1.0 / sample_count,
            );

            variance = new_s;
            moments_current = Vec4::new(new_m, new_s, sample_count, local_neighborhood);
            previous_moments
        };

        // Clamp the reprojected history to the local neighborhood.
        {
            let mean = local_neighborhood;
            let spatial_variance = (local_neighborhood - mean * mean).max(0.0);

            // Bounding box of the clamp.
            let std_deviation = spatial_variance.sqrt();

            let shadow_previous = if frame_constants.frame_index != 0 {
                inputs.read_history(d, history_uv)
            } else {
                shadow_current
            };

            // Reduce the history weight on temporal discontinuities.
            let sigma = 2.0;
            let temporal_discontinuity =
                (previous_moments.w - moments_current.w) / (0.5 * std_deviation).max(0.001);
            let sample_counter_damper =
                (-temporal_discontinuity * temporal_discontinuity / sigma).exp();

            // Tom: scaling by too low a value causes all sorts of
            // artifacts, e.g. the edge of a soft shadow moving away becomes
            // overly bright.
            moments_current.z *= sample_counter_damper.max(0.5);

            shadow_clamped = soft_color_clamp(
                Vec3::splat(shadow_current),
                Vec3::splat(shadow_previous),
                Vec3::splat(mean),
                Vec3::splat(std_deviation * 0.5),
            )
            .x;

            // Boost the variance on the first frames.
            if moments_current.z < 16.0 {
                let variance_boost = (16.0 - moments_current.z).max(1.0);
                variance = variance.max(spatial_variance);
                variance *= variance_boost;
            }
        }

        // The temporal blend. Tom: replaced AMD's temporal weight with a
        // linear blend.
        shadow_clamped = shadow_clamped.lerp(shadow_current, 1.0 / moments_current.z.max(1.0));
    }

    // Results of the temporal pass.
    inputs.write_reprojection_results(d, did, Vec2::new(shadow_clamped, variance));
    inputs.write_moments(d, did, moments_current);
}
