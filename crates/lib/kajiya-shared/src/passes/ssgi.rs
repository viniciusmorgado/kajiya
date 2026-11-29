//! Constants of the screen-space GI / AO passes (`ssgi::*`).

use crate::glam::Vec4;

/// Constants of `ssgi::ssgi_cs`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct SsgiConstants {
    /// Size of the full-resolution G-buffer, `(w, h, 1/w, 1/h)`.
    pub input_tex_size: Vec4,
    /// Size of the half-resolution output, `(w, h, 1/w, 1/h)`.
    pub output_tex_size: Vec4,
    /// Non-zero: output ambient occlusion only (in every channel), as
    /// kajiya does. Zero: `(ao, gathered radiance)`.
    pub use_ao_only: u32,
    /// Samples taken on each side of the pixel along the slice.
    pub ssgi_half_sample_count: u32,
    /// Largest kernel radius in clip space; bigger kernels shrink.
    pub max_kernel_radius_cs: f32,
    /// Non-zero: `kernel_radius` is in world units. Zero: it is in output
    /// pixels (relative to the output height).
    pub use_kernel_distance_scaling: u32,
    pub kernel_radius: f32,
    pub pad: [u32; 3],
}

impl SsgiConstants {
    /// kajiya's micro-occlusion settings, used to guide denoising.
    pub fn default_with_size(input_tex_size: Vec4, output_tex_size: Vec4) -> Self {
        Self {
            input_tex_size,
            output_tex_size,
            use_ao_only: 1,
            ssgi_half_sample_count: 6,
            max_kernel_radius_cs: 0.4,
            use_kernel_distance_scaling: 0,
            kernel_radius: 60.0,
            pad: [0; 3],
        }
    }
}
