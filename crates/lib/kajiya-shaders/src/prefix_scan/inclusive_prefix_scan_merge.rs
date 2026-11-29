//! Adds the scanned sum of all previous segments to every element.
//!
//! Ported from kajiya's `prefix_scan/inclusive_prefix_scan_merge.hlsl`
//! (Embark Studios, MIT OR Apache-2.0).

use crate::shared::passes::prefix_scan::SEGMENT_SIZE;
use crate::shared::prelude::*;
use spirv_std::spirv;

#[spirv(compute(threads(512)))] // 512 == THREAD_GROUP_SIZE
pub fn inclusive_prefix_scan_merge_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] inout_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] segment_sum_buf: &[u32],
    #[spirv(local_invocation_id)] idx: UVec3,
    #[spirv(workgroup_id)] segment: UVec3,
) {
    let segment = segment.x;
    let base = (idx.x * 2 + segment * SEGMENT_SIZE) as usize;
    let prev_segment_sum = if segment == 0 {
        0
    } else {
        segment_sum_buf[(segment - 1) as usize]
    };

    inout_buf[base] += prev_segment_sum;
    inout_buf[base + 1] += prev_segment_sum;
}
