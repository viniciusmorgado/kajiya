//! Scrolls the grid of every cascade by the voxels the eye moved this
//! frame, deallocating the entries of cells that scroll out.
//!
//! Ported from kajiya's `ircache/scroll_cascades.hlsl` (Embark Studios, MIT
//! OR Apache-2.0).
//!
//! Bindings: 0 grid meta (previous), 1 grid meta (new), 2 entry cell, 3
//! irradiance, 4 life, 5 pool, 6 meta. Dispatched over
//! `[CASCADE_SIZE, CASCADE_SIZE, CASCADE_SIZE * CASCADE_COUNT]`.

use crate::shared::constants::{IRCACHE_CASCADE_COUNT, IRCACHE_CASCADE_SIZE};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::passes::ircache::{
    IRCACHE_ENTRY_LIFE_RECYCLED, IRCACHE_ENTRY_META_OCCUPIED, IRCACHE_FREEZE,
    IRCACHE_IRRADIANCE_STRIDE, IrcacheCoord, meta,
};
use crate::shared::prelude::*;
use crate::util::atomic::atomic_sub;
use spirv_std::spirv;

fn in_cascade(v: IVec3) -> bool {
    let size = IRCACHE_CASCADE_SIZE as i32;
    v.x >= 0 && v.y >= 0 && v.z >= 0 && v.x < size && v.y < size && v.z < size
}

// Note: the group size must divide IRCACHE_CASCADE_SIZE.
#[spirv(compute(threads(32, 1, 1)))]
pub fn scroll_cascades_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ircache_grid_meta_buf: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ircache_grid_meta_buf2: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ircache_entry_cell_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ircache_irradiance_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] ircache_life_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ircache_pool_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] ircache_meta_buf: &mut [u32],
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] dispatch_thread_id: UVec3,
) {
    let cascade = dispatch_thread_id.z / IRCACHE_CASCADE_SIZE;
    if dispatch_thread_id.x >= IRCACHE_CASCADE_SIZE
        || dispatch_thread_id.y >= IRCACHE_CASCADE_SIZE
        || cascade >= IRCACHE_CASCADE_COUNT as u32
    {
        return;
    }

    let dst_vx = UVec3::new(
        dispatch_thread_id.x,
        dispatch_thread_id.y,
        dispatch_thread_id.z % IRCACHE_CASCADE_SIZE,
    );
    let dst_cell_idx = IrcacheCoord::from_coord_cascade(dst_vx, cascade).cell_idx() as usize;

    let scroll_by = if IRCACHE_FREEZE {
        IVec3::ZERO
    } else {
        frame_constants.ircache_cascades[cascade as usize]
            .voxels_scrolled_this_frame
            .xyz()
    };

    if !in_cascade(dst_vx.as_ivec3() - scroll_by) {
        // This cell is about to be overwritten: deallocate its entry.
        let cell_flags = ircache_grid_meta_buf[dst_cell_idx * 2 + 1];
        if (cell_flags & IRCACHE_ENTRY_META_OCCUPIED) != 0 {
            let entry_idx = ircache_grid_meta_buf[dst_cell_idx * 2];

            ircache_life_buf[entry_idx as usize] = IRCACHE_ENTRY_LIFE_RECYCLED;

            let mut i = 0;
            while i < IRCACHE_IRRADIANCE_STRIDE {
                ircache_irradiance_buf[(entry_idx * IRCACHE_IRRADIANCE_STRIDE + i) as usize] =
                    Vec4::ZERO;
                i += 1;
            }

            let entry_alloc_count =
                atomic_sub(&mut ircache_meta_buf[(meta::ALLOC_COUNT / 4) as usize], 1);
            ircache_pool_buf[entry_alloc_count.wrapping_sub(1) as usize] = entry_idx;
        }
    }

    let src_vx = dst_vx.as_ivec3() + scroll_by;

    if in_cascade(src_vx) {
        let src_cell_idx =
            IrcacheCoord::from_coord_cascade(src_vx.as_uvec3(), cascade).cell_idx() as usize;

        let entry_idx = ircache_grid_meta_buf[src_cell_idx * 2];
        let cell_flags = ircache_grid_meta_buf[src_cell_idx * 2 + 1];
        ircache_grid_meta_buf2[dst_cell_idx * 2] = entry_idx;
        ircache_grid_meta_buf2[dst_cell_idx * 2 + 1] = cell_flags;

        // Point the entry at its new cell.
        if (cell_flags & IRCACHE_ENTRY_META_OCCUPIED) != 0 {
            ircache_entry_cell_buf[entry_idx as usize] = dst_cell_idx as u32;
        }
    } else {
        ircache_grid_meta_buf2[dst_cell_idx * 2] = 0;
        ircache_grid_meta_buf2[dst_cell_idx * 2 + 1] = 0;
    }
}
