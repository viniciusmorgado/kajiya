//! Post-processing: the bloom pyramid, the luminance histogram that drives
//! dynamic exposure, and the final combine (exposure, bloom, display
//! transform, dithering).
//!
//! Derived from kajiya's `renderers/post.rs` (Embark Studios, MIT OR
//! Apache-2.0). Deviation: the pyramids are one image per level rather than
//! one image with mips, because the render graph tracks one state per image
//! and a pass reading one mip while writing another would leave the read
//! mip in the wrong layout. As a consequence the coarsest level of the
//! upsampled pyramid is the blurred one, where kajiya read an unwritten mip.

use super::extent_inv_extent;
use crate::error::RendererError;
use crate::settings::HistogramClipping;
use crate::shared::passes::post::{
    LUMINANCE_HISTOGRAM_BIN_COUNT, LUMINANCE_HISTOGRAM_MAX_LOG2, LUMINANCE_HISTOGRAM_MIN_LOG2,
    LuminanceHistogramConstants, PostCombineConstants, RevBlurConstants,
};
use kajiya_backend::{
    AccessType, Buffer, BufferDesc, BufferUsage, Device, Format, Image, ImageUsage,
    pipeline::DescriptorSet,
};
use kajiya_rg::{Handle, RenderGraph, SimpleRenderPass};
use std::sync::Arc;

/// Format of the bloom pyramids and of the post-processed output.
pub const POST_FORMAT: Format = Format::B10G11R11UfloatPack32;

/// Levels of the pyramid of a `[w, h]` level 0: kajiya's mip count minus
/// the 1x1 level.
fn pyramid_level_count(extent: [u32; 2]) -> u32 {
    let mips = 32 - extent[0].max(extent[1]).leading_zeros();
    mips.saturating_sub(1).max(1)
}

/// A Gaussian pyramid of `input`: level 0 at half resolution, each next
/// level halved again.
pub fn blur_pyramid(rg: &mut RenderGraph, input: &Handle<Image>) -> Vec<Handle<Image>> {
    let level0_desc = input
        .desc()
        .half_res()
        .usage(ImageUsage::empty())
        .format(POST_FORMAT);
    let level_count = pyramid_level_count(level0_desc.extent_2d());

    let mut levels: Vec<Handle<Image>> = Vec::with_capacity(level_count as usize);
    let mut level0 = rg.create(level0_desc);
    let extent = level0.desc().extent;
    SimpleRenderPass::new_compute(rg.add_pass("_blur0"), "post::blur::blur_cs")
        .read(input)
        .write(&mut level0)
        .dispatch(extent);
    levels.push(level0);

    for level in 1..level_count {
        let src = levels.last().expect("level 0 exists");
        let mut dst = rg.create(src.desc().div_extent([2, 2, 1]));
        let extent = dst.desc().extent;
        SimpleRenderPass::new_compute(
            rg.add_pass(&format!("_blur{level}")),
            "post::blur::blur_mip_cs",
        )
        .read(src)
        .write(&mut dst)
        .dispatch(extent);
        levels.push(dst);
    }

    levels
}

/// Upsamples the pyramid back to level 0, blending each level with the
/// upsampled coarser one. Returns level 0.
pub fn rev_blur_pyramid(rg: &mut RenderGraph, in_pyramid: &[Handle<Image>]) -> Handle<Image> {
    let coarsest = in_pyramid.len() - 1;
    // `upsampled` is the upsampled level `target + 1`; it starts as the
    // coarsest blurred level.
    let mut upsampled: Option<Handle<Image>> = None;
    for target in (0..coarsest).rev() {
        let mut output = rg.create(*in_pyramid[target].desc());
        let [w, h, _] = output.desc().extent;
        let src = upsampled.as_ref().unwrap_or(&in_pyramid[target + 1]);
        SimpleRenderPass::new_compute(
            rg.add_pass(&format!("_rev_blur{target}")),
            "post::rev_blur::rev_blur_cs",
        )
        .read(&in_pyramid[target])
        .read(src)
        .write(&mut output)
        .constants(RevBlurConstants {
            output_extent_x: w,
            output_extent_y: h,
            self_weight: 0.5,
            pad: 0,
        })
        .dispatch([w, h, 1]);
        upsampled = Some(output);
    }

    match upsampled {
        Some(level0) => level0,
        // A single-level pyramid: blend it with itself (a copy).
        None => {
            let mut output = rg.create(*in_pyramid[0].desc());
            let [w, h, _] = output.desc().extent;
            SimpleRenderPass::new_compute(rg.add_pass("_rev_blur0"), "post::rev_blur::rev_blur_cs")
                .read(&in_pyramid[0])
                .read(&in_pyramid[0])
                .write(&mut output)
                .constants(RevBlurConstants {
                    output_extent_x: w,
                    output_extent_y: h,
                    self_weight: 0.5,
                    pad: 0,
                })
                .dispatch([w, h, 1]);
            output
        }
    }
}

/// Mean log2 luminance of a histogram, ignoring the `clipping` fractions
/// at both ends (kajiya's `read_back_histogram`).
pub fn histogram_mean_log2(
    histogram: &[u32; LUMINANCE_HISTOGRAM_BIN_COUNT],
    clipping: HistogramClipping,
) -> f32 {
    let outlier_frac_lo = (clipping.low as f64).min(1.0);
    let outlier_frac_hi = (clipping.high as f64).min(1.0 - outlier_frac_lo);

    let total_entry_count: u32 = histogram.iter().sum();
    let reject_lo_entry_count = (total_entry_count as f64 * outlier_frac_lo) as u32;
    let entry_count_to_use =
        (total_entry_count as f64 * (1.0 - outlier_frac_lo - outlier_frac_hi)) as u32;

    let mut sum = 0.0;
    let mut used_count = 0;
    let mut left_to_reject = reject_lo_entry_count;
    let mut left_to_use = entry_count_to_use;

    for (bin_idx, &count) in histogram.iter().enumerate() {
        let t = (bin_idx as f64 + 0.5) / LUMINANCE_HISTOGRAM_BIN_COUNT as f64;

        let count_to_use = count.saturating_sub(left_to_reject).min(left_to_use);
        left_to_reject = left_to_reject.saturating_sub(count);
        left_to_use = left_to_use.saturating_sub(count_to_use);

        sum += t * count_to_use as f64;
        used_count += count_to_use;
    }

    let mean = sum / used_count.max(1) as f64;
    (LUMINANCE_HISTOGRAM_MIN_LOG2 as f64
        + mean * (LUMINANCE_HISTOGRAM_MAX_LOG2 - LUMINANCE_HISTOGRAM_MIN_LOG2) as f64) as f32
}

/// What the post-processing of one frame needs from the renderer.
#[derive(Clone, Copy, Debug)]
pub struct PostParams {
    /// The exposure not already applied as pre-exposure.
    pub post_exposure_mult: f32,
    pub contrast: f32,
    pub histogram_clipping: HistogramClipping,
}

pub struct PostProcessRenderer {
    /// The luminance histogram of the latest frame, read back on the CPU.
    histogram_buffer: Arc<Buffer>,
    /// Mean log2 luminance of the latest histogram read back, without the
    /// pre-exposure.
    pub image_log2_lum: f32,
}

impl PostProcessRenderer {
    pub fn new(device: &Arc<Device>) -> Result<Self, RendererError> {
        Ok(Self {
            histogram_buffer: Arc::new(device.create_buffer(
                BufferDesc::new_gpu_to_cpu(
                    size_of::<u32>() * LUMINANCE_HISTOGRAM_BIN_COUNT,
                    BufferUsage::STORAGE,
                ),
                "luminance histogram",
                Some(&[0; size_of::<u32>() * LUMINANCE_HISTOGRAM_BIN_COUNT]),
            )?),
            image_log2_lum: 0.0,
        })
    }

    fn calculate_luminance_histogram(
        &self,
        rg: &mut RenderGraph,
        blur_pyramid: &[Handle<Image>],
    ) -> Handle<Buffer> {
        let mut tmp_histogram = rg.create(BufferDesc::new_gpu_only(
            size_of::<u32>() * LUMINANCE_HISTOGRAM_BIN_COUNT,
            BufferUsage::STORAGE,
        ));

        // Start from a level of a fairly consistent size.
        let input_level = blur_pyramid.len().saturating_sub(7);
        let input = &blur_pyramid[input_level];
        let [w, h, _] = input.desc().extent;

        SimpleRenderPass::new_compute(
            rg.add_pass("_clear histogram"),
            "post::luminance_histogram::luminance_histogram_clear_cs",
        )
        .write(&mut tmp_histogram)
        .dispatch([LUMINANCE_HISTOGRAM_BIN_COUNT as u32, 1, 1]);

        SimpleRenderPass::new_compute(
            rg.add_pass("calculate histogram"),
            "post::luminance_histogram::luminance_histogram_calculate_cs",
        )
        .read(input)
        .write(&mut tmp_histogram)
        .constants(LuminanceHistogramConstants {
            input_extent: [w, h],
            pad: [0; 2],
        })
        .dispatch([w, h, 1]);

        let mut dst_histogram = rg.import(self.histogram_buffer.clone(), AccessType::Nothing);
        SimpleRenderPass::new_compute(
            rg.add_pass("_copy histogram"),
            "post::luminance_histogram::luminance_histogram_copy_cs",
        )
        .read(&tmp_histogram)
        .write(&mut dst_histogram)
        .dispatch([LUMINANCE_HISTOGRAM_BIN_COUNT as u32, 1, 1]);

        tmp_histogram
    }

    /// Updates [`PostProcessRenderer::image_log2_lum`] from the histogram
    /// of the latest drawn frame. Like kajiya, it reads the buffer without
    /// waiting, so it may see a frame still in flight.
    fn read_back_histogram(&mut self, clipping: HistogramClipping) {
        let Some(src) = self.histogram_buffer.mapped_slice() else {
            return;
        };
        let mut histogram = [0u32; LUMINANCE_HISTOGRAM_BIN_COUNT];
        for (bin, bytes) in histogram.iter_mut().zip(src.as_chunks::<4>().0) {
            *bin = u32::from_ne_bytes(*bytes);
        }
        self.image_log2_lum = histogram_mean_log2(&histogram, clipping);
    }

    /// The post-processed image (B10G11R11, display-referred).
    pub fn render(
        &mut self,
        rg: &mut RenderGraph,
        input: &Handle<Image>,
        bindless_descriptor_set: DescriptorSet,
        params: PostParams,
    ) -> Handle<Image> {
        self.read_back_histogram(params.histogram_clipping);

        let blur_pyramid = blur_pyramid(rg, input);
        let histogram = self.calculate_luminance_histogram(rg, &blur_pyramid);
        let rev_blur_pyramid = rev_blur_pyramid(rg, &blur_pyramid);

        let mut output = rg.create(input.desc().usage(ImageUsage::empty()).format(POST_FORMAT));
        let constants = PostCombineConstants {
            output_tex_size: extent_inv_extent(output.desc()),
            input_multiplier: params.post_exposure_mult,
            contrast: params.contrast,
            pad: [0; 2],
        };
        let extent = output.desc().extent;
        SimpleRenderPass::new_compute(
            rg.add_pass("post combine"),
            "post::post_combine::post_combine_cs",
        )
        .read(input)
        .read(&blur_pyramid[0])
        .read(&rev_blur_pyramid)
        .read(&histogram)
        .write(&mut output)
        .constants(constants)
        .raw_descriptor_set(1, bindless_descriptor_set)
        .dispatch(extent);

        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pyramid_levels_follow_kajiya() {
        // 128x72: 8 mips, minus the last.
        assert_eq!(pyramid_level_count([128, 72]), 7);
        assert_eq!(pyramid_level_count([1, 1]), 1);
        assert_eq!(pyramid_level_count([2, 1]), 1);
    }

    #[test]
    fn histogram_mean() {
        let mut histogram = [0u32; LUMINANCE_HISTOGRAM_BIN_COUNT];
        // Everything in the bin around log2 = 0.
        histogram[LUMINANCE_HISTOGRAM_BIN_COUNT / 2] = 100;
        let mean = histogram_mean_log2(&histogram, HistogramClipping::default());
        assert!(mean.abs() < 0.1, "{mean}");

        // Clipping the bright half removes the outliers.
        histogram[LUMINANCE_HISTOGRAM_BIN_COUNT - 1] = 100;
        let clipped = histogram_mean_log2(
            &histogram,
            HistogramClipping {
                low: 0.0,
                high: 0.5,
            },
        );
        assert!(clipped.abs() < 0.1, "{clipped}");
        let unclipped = histogram_mean_log2(&histogram, HistogramClipping::default());
        assert!(unclipped > 7.0, "{unclipped}");

        assert_eq!(
            histogram_mean_log2(&[0; LUMINANCE_HISTOGRAM_BIN_COUNT], Default::default()),
            LUMINANCE_HISTOGRAM_MIN_LOG2
        );
    }
}
