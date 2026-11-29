//! Constants of the G-buffer lighting passes (`lighting::*`).

use crate::glam::Vec4;

/// Shading modes of `lighting::light_gbuffer_cs` (kajiya's
/// `SHADING_MODE_*`).
pub mod shading_mode {
    pub const DEFAULT: u32 = 0;
    pub const NO_TEXTURES: u32 = 1;
    pub const DIFFUSE_GI: u32 = 2;
    pub const REFLECTIONS: u32 = 3;
    /// No ray-traced shadows, GI or reflections.
    pub const RTX_OFF: u32 = 4;
    /// Irradiance cache visualization (ray-traced path only).
    pub const IRCACHE: u32 = 5;
}

/// Constants of `lighting::light_gbuffer_cs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct LightGbufferConstants {
    pub output_tex_size: Vec4,
    /// One of [`shading_mode`].
    pub debug_shading_mode: u32,
    /// Overlay the world radiance cache probes (ray-traced path only).
    pub debug_show_wrc: u32,
    /// Non-zero: light the scene with the convolved sky, occluded by the
    /// screen-space AO, where the ray-traced GI is not available.
    pub use_sky_ambient_fallback: u32,
    pub pad: u32,
}

/// Candidates drawn per shading point when secondary hits pick one
/// triangle light by resampled importance sampling
/// ([`crate::lights::select_triangle_light`]). Scenes with at most this
/// many triangle lights consider every light instead.
pub const TRIANGLE_LIGHT_RIS_CANDIDATES: u32 = 4;
