//! Inclusive prefix scan of `u32` buffers of up to `SEGMENT_SIZE²`
//! elements, in three passes: scan each segment, scan the segment sums,
//! then add each segment's predecessor sum.
//!
//! Ported from kajiya's `prefix_scan/*.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).

pub mod inclusive_prefix_scan;
pub mod inclusive_prefix_scan_merge;
pub mod inclusive_prefix_scan_segments;

use crate::shared::passes::prefix_scan::{SEGMENT_SIZE, THREAD_GROUP_SIZE};
use crate::util::sync::group_memory_barrier_with_group_sync;

/// `log2(THREAD_GROUP_SIZE) + 1` up-sweep steps.
const STEP_COUNT: u32 = THREAD_GROUP_SIZE.trailing_zeros() + 1;

/// Scans the `SEGMENT_SIZE` values of `shared_data` in place; thread `idx`
/// of the group handles two of them.
fn scan_shared(shared_data: &mut [u32; SEGMENT_SIZE as usize], idx: u32) {
    let mut step = 0;
    while step < STEP_COUNT {
        let mask = (1u32 << step) - 1;
        let rd_idx = ((idx >> step) << (step + 1)) + mask;
        let wr_idx = rd_idx + 1 + (idx & mask);

        shared_data[wr_idx as usize] += shared_data[rd_idx as usize];

        group_memory_barrier_with_group_sync();
        step += 1;
    }
}
