//! Freezes the allocation count for this frame's tracing and writes the
//! indirect arguments of the reset, trace and sum passes.
//!
//! Ported from kajiya's `ircache/prepare_trace_dispatch_args.hlsl` (Embark
//! Studios, MIT OR Apache-2.0).
//!
//! Bindings: 0 meta, 1 dispatch args: 16-byte records (kajiya's `uint4`s)
//! at byte 0 (main trace rays), 16 (accessibility trace rays), 32 (reset
//! and sum-up dispatch) and 48 (validation trace rays). The trace rays
//! records are `VkTraceRaysIndirectCommandKHR` (width, height, depth).

use crate::shared::passes::ircache::{
    IRCACHE_OCTA_DIMS2, IRCACHE_SAMPLES_PER_FRAME, IRCACHE_VALIDATION_SAMPLES_PER_FRAME, meta,
};
use crate::shared::prelude::*;
use spirv_std::spirv;

fn store4(args: &mut [u32], byte_offset: usize, v: UVec4) {
    let i = byte_offset / 4;
    args[i] = v.x;
    args[i + 1] = v.y;
    args[i + 2] = v.z;
    args[i + 3] = v.w;
}

#[spirv(compute(threads(1)))]
pub fn prepare_trace_dispatch_args_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ircache_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] dispatch_args: &mut [u32],
) {
    let alloc_count = ircache_meta_buf[(meta::ALLOC_COUNT / 4) as usize];

    ircache_meta_buf[(meta::TRACING_ALLOC_COUNT / 4) as usize] = alloc_count;

    // Reset, sum up irradiance.
    store4(
        dispatch_args,
        16 * 2,
        UVec4::new(alloc_count.div_ceil(64), 1, 1, 0),
    );

    let main_rt_samples = alloc_count * IRCACHE_SAMPLES_PER_FRAME;
    let accessibility_rt_samples = alloc_count * IRCACHE_OCTA_DIMS2;
    let validity_rt_samples = alloc_count * IRCACHE_VALIDATION_SAMPLES_PER_FRAME;

    // kajiya's AMD workaround: indirect ray tracing seemed to trace the
    // same ray count for several dispatches, so all use the maximum (the
    // shaders exit early past their own count).
    let max_rt_samples = main_rt_samples
        .max(accessibility_rt_samples)
        .max(validity_rt_samples);

    // Main ray tracing.
    store4(dispatch_args, 0, UVec4::new(max_rt_samples, 1, 1, 0));
    // Accessibility tracing.
    store4(dispatch_args, 16, UVec4::new(max_rt_samples, 1, 1, 0));
    // Validity check.
    store4(dispatch_args, 16 * 3, UVec4::new(max_rt_samples, 1, 1, 0));
}
