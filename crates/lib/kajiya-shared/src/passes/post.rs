//! Constants of the post-processing passes (`post::*`).

/// Constants of `post::rev_blur_cs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct RevBlurConstants {
    pub output_extent_x: u32,
    pub output_extent_y: u32,
    pub self_weight: f32,
    pub pad: u32,
}

/// Bins of the luminance histogram (`post::luminance_histogram`).
pub const LUMINANCE_HISTOGRAM_BIN_COUNT: usize = 256;
/// `log2` luminance of the lowest histogram bin.
pub const LUMINANCE_HISTOGRAM_MIN_LOG2: f32 = -16.0;
/// `log2` luminance of the highest histogram bin.
pub const LUMINANCE_HISTOGRAM_MAX_LOG2: f32 = 16.0;

/// Constants of `post::luminance_histogram::luminance_histogram_calculate_cs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct LuminanceHistogramConstants {
    /// Size of the input mip.
    pub input_extent: [u32; 2],
    pub pad: [u32; 2],
}

/// Constants of `post::post_combine::post_combine_cs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct PostCombineConstants {
    pub output_tex_size: crate::glam::Vec4,
    /// Post-exposure multiplier applied before the display transform.
    pub input_multiplier: f32,
    /// Exponent applied after the display transform.
    pub contrast: f32,
    pub pad: [u32; 2],
}
