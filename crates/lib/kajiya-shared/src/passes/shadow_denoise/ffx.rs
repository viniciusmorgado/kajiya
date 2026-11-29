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

//! Resource-free helpers of the AMD FidelityFX shadow denoiser.
//!
//! Ported from `ffx_denoiser_shadows_util.hlsl` and the kernel weights of
//! `ffx_denoiser_shadows_tileclassification.hlsl`, as vendored by kajiya in
//! `assets/shaders/shadow_denoise/ffx/` (AMD, MIT; see
//! `LICENSES/AMD-FidelityFX-MIT.txt`).
//!
//! The ray-traced mask is bit-packed in 8x4 pixel tiles: bit
//! `(y % 4) * 8 + (x % 8)` of tile `(x / 8, y / 4)` is set when the pixel
//! sees the light. Tiles are addressed linearly, row-major, with
//! `ceil(width / 8)` tiles per row.

use crate::prelude::*;

/// Tile metadata bit: the tile was skipped (all lit, all shadowed or sky)
/// and its targets cleared.
pub const TILE_META_DATA_CLEAR_MASK: u32 = 0b01;
/// Tile metadata bit: the skipped tile is fully lit.
pub const TILE_META_DATA_LIGHT_MASK: u32 = 0b10;

/// `ceil(value / divisor)`.
pub fn rounded_divide(value: u32, divisor: u32) -> u32 {
    value.div_ceil(divisor)
}

/// The 8x4 tile containing `pixel_pos`.
pub fn tile_index_from_pixel_position(pixel_pos: UVec2) -> UVec2 {
    UVec2::new(pixel_pos.x / 8, pixel_pos.y / 4)
}

/// Row-major index of `tile_index` for a screen `screen_width` pixels wide.
pub fn linear_tile_index(tile_index: UVec2, screen_width: u32) -> u32 {
    tile_index.y * rounded_divide(screen_width, 8) + tile_index.x
}

/// Tile coordinates of a linear tile index, for a mask `tiles_per_row`
/// tiles wide (the inverse of [`linear_tile_index`]).
pub fn tile_from_linear_index(linear_tile_index: u32, tiles_per_row: u32) -> UVec2 {
    UVec2::new(
        linear_tile_index % tiles_per_row,
        linear_tile_index / tiles_per_row,
    )
}

/// The bit of `pixel_pos` within its 8x4 tile mask.
pub fn bit_mask_from_pixel_position(pixel_pos: UVec2) -> u32 {
    let lane_index = (pixel_pos.y % 4) * 8 + (pixel_pos.x % 8);
    1u32 << lane_index
}

/// `ABfe` from `ffx_a.h`.
pub fn bitfield_extract(src: u32, off: u32, bits: u32) -> u32 {
    let mask = (1u32 << bits) - 1;
    (src >> off) & mask
}

/// `ABfiM` from `ffx_a.h`: the low `bits` of `ins` over `src`.
pub fn bitfield_insert(src: u32, ins: u32, bits: u32) -> u32 {
    let mask = (1u32 << bits) - 1;
    (ins & mask) | (src & !mask)
}

/// Maps a lane of a 64-thread group to an 8x8 position so that every 2x2
/// quad is 4 consecutive lanes, and every 8x4 half is 32 consecutive lanes:
///
/// ```text
/// 00 01 08 09 10 11 18 19
/// 02 03 0a 0b 12 13 1a 1b
/// 04 05 0c 0d 14 15 1c 1d
/// 06 07 0e 0f 16 17 1e 1f
/// 20 21 28 29 30 31 38 39
/// 22 23 2a 2b 32 33 3a 3b
/// 24 25 2c 2d 34 35 3c 3d
/// 26 27 2e 2f 36 37 3e 3f
/// ```
pub fn remap_lane_8x8(lane: u32) -> UVec2 {
    UVec2::new(
        bitfield_insert(bitfield_extract(lane, 2, 3), lane, 1),
        bitfield_insert(
            bitfield_extract(lane, 3, 3),
            bitfield_extract(lane, 1, 2),
            2,
        ),
    )
}

/// Radius of the local neighborhood kernel (17x17 taps).
pub const KERNEL_RADIUS: i32 = 8;

fn unnormalized_kernel_weight(i: f32) -> f32 {
    let r = KERNEL_RADIUS as f32 + 1.0;
    (-3.0 * i * i / (r * r)).exp()
}

/// Normalized weight of tap `i` (`-8..=8`) of the separable Gaussian used
/// to gather the local neighborhood of the bit-packed mask.
pub fn kernel_weight(i: f32) -> f32 {
    let mut kernel_weights_sum = unnormalized_kernel_weight(0.0);
    let mut c = 1;
    while c <= KERNEL_RADIUS {
        // The other half of the kernel.
        kernel_weights_sum += 2.0 * unnormalized_kernel_weight(c as f32);
        c += 1;
    }
    unnormalized_kernel_weight(i) / kernel_weights_sum
}

/// [`kernel_weight`] of taps `0..=KERNEL_RADIUS`, computed once (AMD relies
/// on the compiler folding the normalization).
pub fn kernel_weights() -> [f32; KERNEL_RADIUS as usize + 1] {
    let mut weights = [0.0; KERNEL_RADIUS as usize + 1];
    let mut sum = 0.0;
    let mut i = 0;
    while i <= KERNEL_RADIUS as usize {
        weights[i] = unnormalized_kernel_weight(i as f32);
        sum += if i == 0 { weights[i] } else { 2.0 * weights[i] };
        i += 1;
    }
    let mut i = 0;
    while i <= KERNEL_RADIUS as usize {
        weights[i] /= sum;
        i += 1;
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_remap_matches_the_documented_table() {
        let mut seen = [false; 64];
        for lane in 0..64 {
            let p = remap_lane_8x8(lane);
            assert!(p.x < 8 && p.y < 8);
            let slot = (p.y * 8 + p.x) as usize;
            assert!(!seen[slot], "lane {lane} collides at {p:?}");
            seen[slot] = true;
        }
        assert_eq!(remap_lane_8x8(0x0b), UVec2::new(3, 1));
        assert_eq!(remap_lane_8x8(0x1c), UVec2::new(6, 2));
        assert_eq!(remap_lane_8x8(0x27), UVec2::new(1, 7));
        assert_eq!(remap_lane_8x8(0x3f), UVec2::new(7, 7));
    }

    #[test]
    fn kernel_weights_sum_to_one() {
        let sum: f32 = (-KERNEL_RADIUS..=KERNEL_RADIUS)
            .map(|i| kernel_weight(i as f32))
            .sum();
        assert!((sum - 1.0).abs() < 1e-5, "{sum}");
        let table = kernel_weights();
        for (i, w) in table.iter().enumerate() {
            assert!((w - kernel_weight(i as f32)).abs() < 1e-7);
        }
    }

    #[test]
    fn tile_addressing_round_trips() {
        let width = 1283;
        let px = UVec2::new(1281, 37);
        let tile = tile_index_from_pixel_position(px);
        let linear = linear_tile_index(tile, width);
        assert_eq!(
            tile_from_linear_index(linear, rounded_divide(width, 8)),
            tile
        );
        assert_eq!(bit_mask_from_pixel_position(px), 1 << (8 + 1));
    }
}
