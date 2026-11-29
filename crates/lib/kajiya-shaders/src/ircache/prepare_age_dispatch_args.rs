//! Writes the indirect dispatch arguments of the aging and compaction
//! passes (one thread per live entry slot).
//!
//! Ported from kajiya's `ircache/prepare_age_dispatch_args.hlsl` (Embark
//! Studios, MIT OR Apache-2.0).
//!
//! Bindings: 0 meta, 1 dispatch args (a `VkDispatchIndirectCommand` at
//! byte 0, padded to 16 bytes as kajiya's `uint4`).

use crate::shared::passes::ircache::meta;
use crate::shared::prelude::*;
use spirv_std::spirv;

#[spirv(compute(threads(1)))]
pub fn prepare_age_dispatch_args_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ircache_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] dispatch_args: &mut [u32],
) {
    let entry_count = ircache_meta_buf[(meta::ENTRY_COUNT / 4) as usize];

    let threads_per_group = 64;
    let entries_per_thread = 1;
    let divisor = threads_per_group * entries_per_thread;

    dispatch_args[0] = entry_count.div_ceil(divisor);
    dispatch_args[1] = 1;
    dispatch_args[2] = 1;
    dispatch_args[3] = 0;
}
