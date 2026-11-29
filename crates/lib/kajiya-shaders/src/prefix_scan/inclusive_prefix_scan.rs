//! Scans each `SEGMENT_SIZE` segment of `inout_buf` in place.
//!
//! Ported from kajiya's `prefix_scan/inclusive_prefix_scan.hlsl` (Embark
//! Studios, MIT OR Apache-2.0).

use crate::shared::passes::prefix_scan::SEGMENT_SIZE;
use crate::shared::prelude::*;
use crate::util::sync::group_memory_barrier_with_group_sync;
use spirv_std::spirv;

#[spirv(compute(threads(512)))] // 512 == THREAD_GROUP_SIZE
pub fn inclusive_prefix_scan_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] inout_buf: &mut [u32],
    #[spirv(workgroup)] shared_data: &mut [u32; SEGMENT_SIZE as usize],
    #[spirv(local_invocation_id)] idx: UVec3,
    #[spirv(workgroup_id)] segment: UVec3,
) {
    let idx = idx.x;
    let base = (idx * 2 + segment.x * SEGMENT_SIZE) as usize;

    shared_data[(idx * 2) as usize] = inout_buf[base];
    shared_data[(idx * 2 + 1) as usize] = inout_buf[base + 1];

    group_memory_barrier_with_group_sync();

    super::scan_shared(shared_data, idx);

    inout_buf[base] = shared_data[(idx * 2) as usize];
    inout_buf[base + 1] = shared_data[(idx * 2 + 1) as usize];
}
