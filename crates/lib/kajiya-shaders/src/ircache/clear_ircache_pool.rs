//! Initializes the entry pool (every entry free, in order), and clears
//! buffers to zero.
//!
//! Ported from kajiya's `ircache/clear_ircache_pool.hlsl` (Embark Studios,
//! MIT OR Apache-2.0). [`clear_buffer_cs`] is new: the original
//! relied on new GPU buffers being zeroed, now the renderer clears them.

use crate::shared::passes::ircache::{CLEAR_BUFFER_ROW_WORDS, IRCACHE_ENTRY_LIFE_RECYCLED};
use crate::shared::prelude::*;
use spirv_std::spirv;

/// Bindings: 0 pool, 1 life.
#[spirv(compute(threads(64)))]
pub fn clear_ircache_pool_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ircache_pool_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ircache_life_buf: &mut [u32],
    #[spirv(global_invocation_id)] idx: UVec3,
) {
    let idx = idx.x;
    if (idx as usize) < ircache_pool_buf.len() {
        ircache_pool_buf[idx as usize] = idx;
    }
    if (idx as usize) < ircache_life_buf.len() {
        ircache_life_buf[idx as usize] = IRCACHE_ENTRY_LIFE_RECYCLED;
    }
}

/// Zeroes binding 0, one word per invocation; the dispatch is
/// `[CLEAR_BUFFER_ROW_WORDS, rows, 1]` (one dimension could not cover the
/// largest buffers within the group count limit).
#[spirv(compute(threads(64)))]
pub fn clear_buffer_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] buf: &mut [u32],
    #[spirv(global_invocation_id)] idx: UVec3,
) {
    if idx.x >= CLEAR_BUFFER_ROW_WORDS {
        return;
    }
    let idx = idx.x as usize + idx.y as usize * CLEAR_BUFFER_ROW_WORDS as usize;
    if idx < buf.len() {
        buf[idx] = 0;
    }
}
