//! Inclusive prefix sum of up to `SEGMENT_SIZE²` (1M) `u32`s, used by the
//! irradiance cache to compact its entries.
//!
//! Derived from kajiya's `renderers/prefix_scan.rs` (Embark Studios, MIT OR
//! Apache-2.0).

use crate::shared::passes::prefix_scan::SEGMENT_SIZE;
use kajiya_backend::{Buffer, BufferDesc, BufferUsage};
use kajiya_rg::{Handle, RenderGraph, SimpleRenderPass};

/// Number of `u32`s [`inclusive_prefix_scan_u32_1m`] scans.
pub const PREFIX_SCAN_ELEMENT_COUNT: usize = (SEGMENT_SIZE * SEGMENT_SIZE) as usize;

/// Replaces the first [`PREFIX_SCAN_ELEMENT_COUNT`] `u32`s of `input_buf`
/// with their inclusive prefix sum.
pub fn inclusive_prefix_scan_u32_1m(rg: &mut RenderGraph, input_buf: &mut Handle<Buffer>) {
    let segment_size = SEGMENT_SIZE as usize;

    SimpleRenderPass::new_compute(
        rg.add_pass("_prefix scan 1"),
        "prefix_scan::inclusive_prefix_scan::inclusive_prefix_scan_cs",
    )
    .write(input_buf)
    .dispatch([(segment_size * segment_size / 2) as u32, 1, 1]);

    let mut segment_sum_buf = rg.create(BufferDesc::new_gpu_only(
        size_of::<u32>() * segment_size,
        BufferUsage::empty(),
    ));
    SimpleRenderPass::new_compute(
        rg.add_pass("_prefix scan 2"),
        "prefix_scan::inclusive_prefix_scan_segments::inclusive_prefix_scan_segments_cs",
    )
    .read(input_buf)
    .write(&mut segment_sum_buf)
    .dispatch([(segment_size / 2) as u32, 1, 1]);

    SimpleRenderPass::new_compute(
        rg.add_pass("_prefix scan merge"),
        "prefix_scan::inclusive_prefix_scan_merge::inclusive_prefix_scan_merge_cs",
    )
    .write(input_buf)
    .read(&segment_sum_buf)
    .dispatch([(segment_size * segment_size / 2) as u32, 1, 1]);
}
