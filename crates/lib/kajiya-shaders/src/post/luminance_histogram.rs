//! Luminance histogram of the bloom pyramid, read back by the CPU for
//! automatic exposure.
//!
//! Ported from kajiya's `post/luminance_histogram_clear.hlsl`,
//! `post/luminance_histogram_calculate.hlsl` and
//! `post/luminance_histogram_copy.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).

use crate::shared::color::luminance;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::passes::post::{
    LUMINANCE_HISTOGRAM_BIN_COUNT, LUMINANCE_HISTOGRAM_MAX_LOG2, LUMINANCE_HISTOGRAM_MIN_LOG2,
    LuminanceHistogramConstants,
};
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::arch::atomic_i_add;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

/// Zeroes the histogram.
#[spirv(compute(threads(256)))]
pub fn luminance_histogram_clear_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] output_buffer: &mut [u32],
    #[spirv(global_invocation_id)] bin: UVec3,
) {
    if (bin.x as usize) < LUMINANCE_HISTOGRAM_BIN_COUNT {
        output_buffer[bin.x as usize] = 0;
    }
}

/// Adds every pixel of `input_tex` to its log2 luminance bin, weighted
/// towards the center of the image.
#[spirv(compute(threads(8, 8)))]
pub fn luminance_histogram_calculate_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output_buffer: &mut [u32],
    #[spirv(uniform, descriptor_set = 0, binding = 2)] constants: &LuminanceHistogramConstants,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let input_extent = UVec2::from_array(constants.input_extent);
    if px.x >= input_extent.x || px.y >= input_extent.y {
        return;
    }

    let color: Vec4 = input_tex.fetch(px);
    let log_lum = (luminance(color.xyz()) / frame_constants.pre_exposure)
        .max(1e-20)
        .log2();

    let t = ((log_lum - LUMINANCE_HISTOGRAM_MIN_LOG2)
        / (LUMINANCE_HISTOGRAM_MAX_LOG2 - LUMINANCE_HISTOGRAM_MIN_LOG2))
        .saturate();
    let bin = ((t * 256.0) as u32).min(255);

    let uv = (px.as_vec2() + Vec2::splat(0.5)) / input_extent.as_vec2();
    let infl = (-8.0 * (uv - Vec2::splat(0.5)).length().powf(2.0)).exp();
    let quantized_infl = (infl * 256.0) as u32;

    // Queue family scope: device scope needs the VulkanMemoryModelDeviceScope
    // capability, and the histogram is only read after the dispatch.
    unsafe {
        atomic_i_add::<u32, { Scope::QueueFamily as u32 }, { Semantics::NONE.bits() }>(
            &mut output_buffer[bin as usize],
            quantized_infl,
        );
    }
}

/// Copies the histogram into the CPU-visible buffer.
#[spirv(compute(threads(64)))]
pub fn luminance_histogram_copy_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] src_buffer: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] dst_buffer: &mut [u32],
    #[spirv(global_invocation_id)] bin: UVec3,
) {
    let bin = bin.x as usize;
    if bin < LUMINANCE_HISTOGRAM_BIN_COUNT {
        dst_buffer[bin] = src_buffer[bin];
    }
}
