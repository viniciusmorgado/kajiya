//! Writes the index of every live entry into the indirection buffer, at
//! the position the prefix scan of the occupancy gives it.
//!
//! Ported from kajiya's `ircache/ircache_compact_entries.hlsl` (Embark
//! Studios, MIT OR Apache-2.0).
//!
//! Deviation: kajiya stores at the *inclusive* scan value, which leaves
//! slot 0 stale and pushes the last live entry past the traced range;
//! here the slot is the exclusive count (inclusive - 1), so slots
//! `0..live_count` hold the live entries.
//!
//! Bindings: 0 meta, 1 life, 2 entry occupancy (scanned), 3 entry
//! indirection.

use crate::shared::passes::ircache::{is_ircache_entry_life_valid, meta};
use crate::shared::prelude::*;
use spirv_std::spirv;

#[spirv(compute(threads(64)))]
pub fn ircache_compact_entries_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ircache_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ircache_life_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] entry_occupancy_buf: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)]
    ircache_entry_indirection_buf: &mut [u32],
    #[spirv(global_invocation_id)] entry_idx: UVec3,
) {
    let entry_idx = entry_idx.x;
    let total_entry_count = ircache_meta_buf[(meta::ENTRY_COUNT / 4) as usize];
    if entry_idx >= total_entry_count || entry_idx as usize >= ircache_life_buf.len() {
        return;
    }

    let life = ircache_life_buf[entry_idx as usize];
    if is_ircache_entry_life_valid(life) {
        // Valid entries count themselves, so the inclusive sum is >= 1.
        let slot = entry_occupancy_buf[entry_idx as usize] - 1;
        ircache_entry_indirection_buf[slot as usize] = entry_idx;
    }
}
