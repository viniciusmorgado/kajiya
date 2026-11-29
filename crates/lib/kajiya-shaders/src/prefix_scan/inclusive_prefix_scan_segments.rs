//! Scans the last element (the total) of every segment of `input_buf`
//! into `output_buf`.
//!
//! Ported from kajiya's `prefix_scan/inclusive_prefix_scan_segments.hlsl`
//! (Embark Studios, MIT OR Apache-2.0).

use crate::shared::passes::prefix_scan::SEGMENT_SIZE;
use crate::shared::prelude::*;
use crate::util::sync::group_memory_barrier_with_group_sync;
use spirv_std::spirv;

fn load_input(input_buf: &[u32], idx: u32) -> u32 {
    let segment_sum_idx = idx * SEGMENT_SIZE + SEGMENT_SIZE - 1;
    input_buf[segment_sum_idx as usize]
}

#[spirv(compute(threads(512)))] // 512 == THREAD_GROUP_SIZE
pub fn inclusive_prefix_scan_segments_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input_buf: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output_buf: &mut [u32],
    #[spirv(workgroup)] shared_data: &mut [u32; SEGMENT_SIZE as usize],
    #[spirv(local_invocation_id)] idx: UVec3,
) {
    let idx = idx.x;

    shared_data[(idx * 2) as usize] = load_input(input_buf, idx * 2);
    shared_data[(idx * 2 + 1) as usize] = load_input(input_buf, idx * 2 + 1);

    group_memory_barrier_with_group_sync();

    super::scan_shared(shared_data, idx);

    output_buf[(idx * 2) as usize] = shared_data[(idx * 2) as usize];
    output_buf[(idx * 2 + 1) as usize] = shared_data[(idx * 2 + 1) as usize];
}
