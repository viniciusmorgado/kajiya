//! Constants of the sun shadow denoiser passes (`shadow_denoise::*`), and the
//! resource-free helpers of the AMD FidelityFX shadow denoiser in [`ffx`].
//!
//! Ported from kajiya's `renderers/shadow_denoise.rs` and
//! `shadow_denoise/*.hlsl` (Embark Studios, MIT OR Apache-2.0); the `ffx`
//! helpers are AMD's (MIT, see `LICENSES/AMD-FidelityFX-MIT.txt`).

pub mod ffx;

use crate::glam::Vec4;

/// Constants of `shadow_denoise::bitpack_shadow_mask::bitpack_shadow_mask_cs`
/// and `shadow_denoise::megakernel::megakernel_cs` (kajiya's
/// `(extent_inv_extent_2d, bitpacked_shadow_mask_extent)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct ShadowDenoiseConstants {
    /// Size of the shadow mask (the G-buffer), `(w, h, 1/w, 1/h)`.
    pub input_tex_size: Vec4,
    /// Size of the bit-packed mask: one texel per 8x4 pixel tile.
    pub bitpacked_shadow_mask_extent: [u32; 2],
    pub pad: [u32; 2],
}

/// Constants of `shadow_denoise::spatial_filter::spatial_filter_cs`
/// (kajiya's `(extent_inv_extent_2d, bitpacked_shadow_mask_extent, step_size)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct ShadowSpatialFilterConstants {
    /// Size of the filtered image, `(w, h, 1/w, 1/h)`.
    pub input_tex_size: Vec4,
    /// Size of the bit-packed mask (and of the tile metadata image).
    pub bitpacked_shadow_mask_extent: [u32; 2],
    /// Distance in pixels between the taps of the 3x3 kernel (1, 2, 4).
    pub step_size: u32,
    pub pad: u32,
}
