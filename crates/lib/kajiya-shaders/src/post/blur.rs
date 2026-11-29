//! Separable Gaussian downsample (bloom pyramid level).
//!
//! Ported from kajiya's Rust `blur.rs` (`blur_cs`, mip 0) and `blur.hlsl`
//! (`blur_mip_cs`, the following mips) (Embark Studios, MIT OR
//! Apache-2.0). The two differ only in the vertical kernel: the Rust one
//! takes `2 * KERNEL_RADIUS` taps, the HLSL one `2 * KERNEL_RADIUS + 1`.

use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use crate::util::sync::group_memory_barrier_with_group_sync;
use spirv_std::{Image, spirv};

type OutTex = Image!(2D, type = f32, sampled = false);

const KERNEL_RADIUS: i32 = 5;
const GROUP_WIDTH: u32 = 64;
const VBLUR_WINDOW_SIZE: usize = ((GROUP_WIDTH + KERNEL_RADIUS as u32) * 2) as usize;

fn gaussian_wt(dst_px: f32, src_px: f32) -> f32 {
    let px_off = (dst_px + 0.5) * 2.0 - (src_px + 0.5);
    let sigma = KERNEL_RADIUS as f32 * 0.5;
    (-px_off * px_off / (sigma * sigma)).exp()
}

fn vblur(input_tex: &Tex2d, dst_px: IVec2, src_px: IVec2, tap_count: i32) -> Vec4 {
    let mut res = Vec4::ZERO;
    let mut wt_sum = 0.0f32;
    let mut y = 0;
    while y < tap_count {
        let wt = gaussian_wt(dst_px.y as f32, (src_px.y + y) as f32);
        let value: Vec4 = input_tex.fetch(src_px + IVec2::new(0, y));
        res += value * wt;
        wt_sum += wt;
        y += 1;
    }
    res / wt_sum
}

fn blur(
    input_tex: &Tex2d,
    output_tex: &OutTex,
    vblur_out: &mut [Vec4; VBLUR_WINDOW_SIZE],
    px: UVec3,
    px_within_group: UVec3,
    group_id: UVec3,
    vblur_tap_count: i32,
) {
    let px = px.truncate();
    let group_id = group_id.truncate();
    let mut xfetch = px_within_group.x;
    while xfetch < VBLUR_WINDOW_SIZE as u32 {
        let src_px = group_id.as_ivec2() * IVec2::new(GROUP_WIDTH as i32 * 2, 2)
            + IVec2::new(xfetch as i32 - KERNEL_RADIUS, -KERNEL_RADIUS);
        vblur_out[xfetch as usize] = vblur(input_tex, px.as_ivec2(), src_px, vblur_tap_count);
        xfetch += GROUP_WIDTH;
    }

    group_memory_barrier_with_group_sync();

    let mut res = Vec4::ZERO;
    let mut wt_sum = 0.0;
    let mut x = 0;
    while x <= KERNEL_RADIUS * 2 {
        let wt = gaussian_wt(px.x as f32, (px.x as i32 * 2 + x - KERNEL_RADIUS) as f32);
        res += vblur_out[(px_within_group.x * 2 + x as u32) as usize] * wt;
        wt_sum += wt;
        x += 1;
    }
    res /= wt_sum;

    unsafe { output_tex.write(px, res) };
}

/// Mip 0 of the bloom pyramid, from the full-resolution image.
#[spirv(compute(threads(64, 1, 1)))] // 64 == GROUP_WIDTH
pub fn blur_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] output_tex: &OutTex,
    #[spirv(workgroup)] vblur_out: &mut [Vec4; VBLUR_WINDOW_SIZE],
    #[spirv(global_invocation_id)] px: UVec3,
    #[spirv(local_invocation_id)] px_within_group: UVec3,
    #[spirv(workgroup_id)] group_id: UVec3,
) {
    blur(
        input_tex,
        output_tex,
        vblur_out,
        px,
        px_within_group,
        group_id,
        KERNEL_RADIUS * 2,
    );
}

/// The following mips of the bloom pyramid: `input_tex` is a view of the
/// previous mip, `output_tex` a view of the next one.
#[spirv(compute(threads(64, 1, 1)))] // 64 == GROUP_WIDTH
pub fn blur_mip_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] output_tex: &OutTex,
    #[spirv(workgroup)] vblur_out: &mut [Vec4; VBLUR_WINDOW_SIZE],
    #[spirv(global_invocation_id)] px: UVec3,
    #[spirv(local_invocation_id)] px_within_group: UVec3,
    #[spirv(workgroup_id)] group_id: UVec3,
) {
    blur(
        input_tex,
        output_tex,
        vblur_out,
        px,
        px_within_group,
        group_id,
        KERNEL_RADIUS * 2 + 1,
    );
}
