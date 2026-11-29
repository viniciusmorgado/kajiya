//! Ages every entry, recycling the ones not used for too long, flushes the
//! reposition proposals into the entry positions, and marks the live
//! entries for compaction.
//!
//! Ported from kajiya's `ircache/age_ircache_entries.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).
//!
//! Bindings: 0 meta, 1 grid meta, 2 entry cell, 3 life, 4 pool, 5 spatial,
//! 6 reposition proposal, 7 reposition proposal count, 8 irradiance, 9
//! entry occupancy (output, scanned afterwards).

use crate::shared::passes::ircache::{
    IRCACHE_ENTRY_LIFE_RECYCLED, IRCACHE_ENTRY_META_JUST_ALLOCATED, IRCACHE_ENTRY_META_OCCUPIED,
    IRCACHE_FREEZE, IRCACHE_IRRADIANCE_STRIDE, IRCACHE_USE_POSITION_VOTING,
    is_ircache_entry_life_valid, meta,
};
use crate::shared::prelude::*;
use crate::util::atomic::{atomic_and, atomic_sub};
use spirv_std::spirv;

fn ircache_entry_life_needs_aging(life: u32) -> bool {
    life != IRCACHE_ENTRY_LIFE_RECYCLED
}

#[spirv(compute(threads(64)))]
pub fn age_ircache_entries_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ircache_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ircache_grid_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ircache_entry_cell_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ircache_life_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] ircache_pool_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ircache_spatial_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)]
    ircache_reposition_proposal_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)]
    ircache_reposition_proposal_count_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] ircache_irradiance_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] entry_occupancy_buf: &mut [u32],
    #[spirv(global_invocation_id)] entry_idx: UVec3,
) {
    let entry_idx = entry_idx.x;
    // Not in kajiya (which relies on robust buffer access): the dispatch
    // rounds up to the group size.
    if entry_idx as usize >= ircache_life_buf.len() {
        return;
    }
    let total_entry_count = ircache_meta_buf[(meta::ENTRY_COUNT / 4) as usize];

    if !IRCACHE_FREEZE {
        if entry_idx < total_entry_count {
            let life = ircache_life_buf[entry_idx as usize];

            if ircache_entry_life_needs_aging(life) {
                let new_age = life + 1;
                let cell_idx = ircache_entry_cell_buf[entry_idx as usize] as usize;

                if is_ircache_entry_life_valid(new_age) {
                    ircache_life_buf[entry_idx as usize] = new_age;

                    atomic_and(
                        &mut ircache_grid_meta_buf[cell_idx * 2 + 1],
                        !IRCACHE_ENTRY_META_JUST_ALLOCATED,
                    );
                } else {
                    // Killed: deallocate.
                    ircache_life_buf[entry_idx as usize] = IRCACHE_ENTRY_LIFE_RECYCLED;

                    let mut i = 0;
                    while i < IRCACHE_IRRADIANCE_STRIDE {
                        ircache_irradiance_buf
                            [(entry_idx * IRCACHE_IRRADIANCE_STRIDE + i) as usize] = Vec4::ZERO;
                        i += 1;
                    }

                    let entry_alloc_count =
                        atomic_sub(&mut ircache_meta_buf[(meta::ALLOC_COUNT / 4) as usize], 1);
                    ircache_pool_buf[entry_alloc_count.wrapping_sub(1) as usize] = entry_idx;

                    atomic_and(
                        &mut ircache_grid_meta_buf[cell_idx * 2 + 1],
                        !(IRCACHE_ENTRY_META_OCCUPIED | IRCACHE_ENTRY_META_JUST_ALLOCATED),
                    );
                }
            }

            if IRCACHE_USE_POSITION_VOTING {
                // Flush the reposition proposal.
                ircache_spatial_buf[entry_idx as usize] =
                    ircache_reposition_proposal_buf[entry_idx as usize];
            }

            ircache_reposition_proposal_count_buf[entry_idx as usize] = 0;
        } else {
            ircache_spatial_buf[entry_idx as usize] = Vec4::ZERO;
        }
    }

    let life = ircache_life_buf[entry_idx as usize];
    let valid = entry_idx < total_entry_count && is_ircache_entry_life_valid(life);
    entry_occupancy_buf[entry_idx as usize] = valid as u32;
}
