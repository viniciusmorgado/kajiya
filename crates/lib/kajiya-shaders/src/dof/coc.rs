//! Circle of confusion per pixel, and its maximum per 8x8 tile.
//!
//! Ported from kajiya's `dof/coc.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).

use crate::shared::frame_constants::FrameConstants;
use crate::shared::passes::dof::COC_TILE_SIZE;
use crate::shared::prelude::*;
use crate::shared::view_ray::depth_to_view_z;
use crate::util::image::Tex2d;
use crate::util::sync::group_memory_barrier_with_group_sync;
use spirv_std::arch::atomic_u_max;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::{Image, Sampler, spirv};

type OutTex = Image!(2D, type = f32, sampled = false);

fn coc_size(depth: f32, focal_point: f32, focus_scale: f32) -> f32 {
    let coc = ((1.0 / focal_point - 1.0 / depth) * focus_scale).clamp(-0.3, 0.3);
    coc * 20.0
}

#[spirv(compute(threads(8, 8)))] // 8 == COC_TILE_SIZE
pub fn coc_cs(
    #[spirv(descriptor_set = 0, binding = 0)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 2)] tile_output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_nnc: &Sampler,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(workgroup)] max_abs_coc_asuint: &mut u32,
    #[spirv(global_invocation_id)] px: UVec3,
    #[spirv(local_invocation_index)] idx_within_group: u32,
) {
    let px = px.truncate();

    *max_abs_coc_asuint = 0.0f32.to_bits();
    group_memory_barrier_with_group_sync();

    let depth: Vec4 = depth_tex.fetch(px);
    let linear_depth = -depth_to_view_z(depth.x, frame_constants);

    // Focus on whatever is at the center of the screen.
    let focus_depth: Vec4 = depth_tex.sample_by_lod(*sampler_nnc, Vec2::splat(0.5), 0.0);
    let focus = -depth_to_view_z(focus_depth.x, frame_constants);

    let coc = coc_size(linear_depth, focus, 0.7);

    // Positive floats order like their bit patterns.
    unsafe {
        atomic_u_max::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(
            max_abs_coc_asuint,
            coc.abs().to_bits(),
        );
    }
    group_memory_barrier_with_group_sync();

    if idx_within_group == 0 {
        let tile_max = f32::from_bits(*max_abs_coc_asuint);
        unsafe { tile_output_tex.write(px / COC_TILE_SIZE, Vec4::splat(tile_max)) };
    }

    unsafe { output_tex.write(px, Vec4::splat(coc)) };
}
