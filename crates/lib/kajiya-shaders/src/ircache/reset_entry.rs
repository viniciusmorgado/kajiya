//! Clears the auxiliary (per-direction) data of entries whose irradiance
//! is zero: new or recycled ones.
//!
//! Ported from kajiya's `ircache/reset_entry.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).
//!
//! Bindings: 0 life, 1 meta, 2 irradiance, 3 aux, 4 entry indirection.

use crate::shared::passes::ircache::{
    IRCACHE_AUX_STRIDE, IRCACHE_FREEZE, IRCACHE_IRRADIANCE_STRIDE, meta,
};
use crate::shared::prelude::*;
use spirv_std::spirv;

#[spirv(compute(threads(64)))]
pub fn reset_entry_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ircache_meta_buf: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ircache_irradiance_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ircache_aux_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)]
    ircache_entry_indirection_buf: &[u32],
    #[spirv(global_invocation_id)] dispatch_idx: UVec3,
) {
    if IRCACHE_FREEZE {
        return;
    }

    let dispatch_idx = dispatch_idx.x;
    let total_alloc_count = ircache_meta_buf[(meta::TRACING_ALLOC_COUNT / 4) as usize];
    if dispatch_idx >= total_alloc_count {
        return;
    }

    let entry_idx = ircache_entry_indirection_buf[dispatch_idx as usize];

    let irradiance = ircache_irradiance_buf[(entry_idx * IRCACHE_IRRADIANCE_STRIDE) as usize];
    let should_reset = irradiance == Vec4::ZERO;

    if should_reset {
        let mut i = 0;
        while i < IRCACHE_AUX_STRIDE {
            ircache_aux_buf[(entry_idx * IRCACHE_AUX_STRIDE + i) as usize] = Vec4::ZERO;
            i += 1;
        }
    }
}
