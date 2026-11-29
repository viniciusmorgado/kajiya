//! Ray-traced diffuse GI (ReSTIR GI): settings and shared encodings.
//!
//! Ported from kajiya's `rtdgi/rtdgi_restir_settings.hlsl`,
//! `rtdgi/near_field_settings.hlsl` and `rtdgi/rtdgi_common.hlsl`
//! (Embark Studios, MIT OR Apache-2.0). Constant blocks of the `rtdgi::*`
//! passes are added here too.

use crate::frame_constants::FrameConstants;
use crate::glam::{UVec4, Vec2, Vec3, Vec4, Vec4Swizzles};
use crate::pack::{
    pack_2x16f_uint, pack_normal_11_10_11, unpack_2x16f_uint, unpack_normal_11_10_11,
};

pub const DIFFUSE_GI_USE_RESTIR: bool = true;
pub const RESTIR_TEMPORAL_M_CLAMP: f32 = 20.0;

/// Reduces fireflies, but darkens corners.
pub const RESTIR_RESERVOIR_W_CLAMP: f32 = 10.0;

pub const RESTIR_USE_SPATIAL: bool = true;
pub const RESTIR_TEMPORAL_USE_PERMUTATIONS: bool = true;
pub const RESTIR_USE_PATH_VALIDATION: bool = true;

/// Narrow down the spatial resampling kernel when M is already high.
pub const RTDGI_RESTIR_SPATIAL_USE_KERNEL_NARROWING: bool = true;

pub const RTDGI_RESTIR_SPATIAL_USE_RAYMARCH: bool = true;
pub const RTDGI_RESTIR_SPATIAL_USE_RAYMARCH_COLOR_BOUNCE: bool = false;
pub const RTDGI_RESTIR_USE_JACOBIAN_BASED_REJECTION: bool = false;
pub const RTDGI_RESTIR_JACOBIAN_BASED_REJECTION_VALUE: f32 = 8.0;

pub const RTDGI_RESTIR_USE_RESOLVE_SPATIAL_FILTER: bool = true;

/// Every [`RTDGI_INTERLEAVED_VALIDATION_PERIOD`]-th frame validates the
/// reservoir picks instead of suggesting new candidates: hides the cost of
/// validation, at some responsiveness.
pub const RTDGI_INTERLEAVE_TRACING_AND_VALIDATION: bool = true;

/// How often validation happens in interleaved mode.
pub const RTDGI_INTERLEAVED_VALIDATION_PERIOD: u32 = 3;

/// Always trace candidate rays, but keep them short on validation frames:
/// keeps contact lighting, at some frame jitter.
pub const RTDGI_INTERLEAVED_VALIDATION_ALWAYS_TRACE_NEAR_FIELD: bool = true;

pub fn is_rtdgi_validation_frame(frame_constants: &FrameConstants) -> bool {
    if RTDGI_INTERLEAVE_TRACING_AND_VALIDATION {
        frame_constants
            .frame_index
            .is_multiple_of(RTDGI_INTERLEAVED_VALIDATION_PERIOD)
    } else {
        true
    }
}

pub fn is_rtdgi_tracing_frame(frame_constants: &FrameConstants) -> bool {
    if RTDGI_INTERLEAVE_TRACING_AND_VALIDATION {
        !is_rtdgi_validation_frame(frame_constants)
    } else {
        true
    }
}

/// kajiya's `near_field_settings.hlsl`.
pub const USE_SPLIT_RT_NEAR_FIELD: bool = true;
pub const SSGI_NEAR_FIELD_RADIUS: f32 = 80.0;

pub fn decode_hit_normal_and_dot(val: Vec4) -> Vec4 {
    (val.xyz() * 2.0 - Vec3::ONE).extend(val.w)
}

pub fn encode_hit_normal_and_dot(val: Vec4) -> Vec4 {
    (val.xyz() * 0.5 + Vec3::splat(0.5)).extend(val.w)
}

/// What the temporal reservoir pass leaves for the spatial passes (HLSL
/// `TemporalReservoirOutput`), packed into a `RGBA32_UINT` texel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TemporalReservoirOutput {
    pub depth: f32,
    pub ray_hit_offset_ws: Vec3,
    pub luminance: f32,
    pub hit_normal_ws: Vec3,
}

impl TemporalReservoirOutput {
    pub fn from_raw(raw: UVec4) -> Self {
        let xy = unpack_2x16f_uint(raw.y);
        let zw = unpack_2x16f_uint(raw.z);
        Self {
            depth: f32::from_bits(raw.x),
            ray_hit_offset_ws: Vec3::new(xy.x, xy.y, zw.x),
            luminance: zw.y,
            hit_normal_ws: unpack_normal_11_10_11(f32::from_bits(raw.w)),
        }
    }

    pub fn as_raw(&self) -> UVec4 {
        UVec4::new(
            self.depth.to_bits(),
            pack_2x16f_uint(self.ray_hit_offset_ws.truncate()),
            pack_2x16f_uint(Vec2::new(self.ray_hit_offset_ws.z, self.luminance)),
            pack_normal_11_10_11(self.hit_normal_ws).to_bits(),
        )
    }
}

// Constant blocks of the `rtdgi::*` passes (kajiya's constant tuples, in
// their order).

/// Constants of the passes that only need the G-buffer size
/// (`rtdgi::diffuse_validate`, `rtdgi::trace_diffuse`,
/// `rtdgi::restir_temporal`, `rtdgi::restir_check`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct RtdgiGbufferConstants {
    /// Full-resolution G-buffer size, `(w, h, 1/w, 1/h)`.
    pub gbuffer_tex_size: Vec4,
}

/// Constants of `rtdgi::temporal_validity_integrate` and
/// `rtdgi::restir_resolve`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct RtdgiGbufferOutputConstants {
    /// Full-resolution G-buffer size, `(w, h, 1/w, 1/h)`.
    pub gbuffer_tex_size: Vec4,
    /// Size of the pass output, `(w, h, 1/w, 1/h)`.
    pub output_tex_size: Vec4,
}

/// Constants of `rtdgi::temporal_filter`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct RtdgiTemporalFilterConstants {
    pub output_tex_size: Vec4,
    pub gbuffer_tex_size: Vec4,
}

/// Constants of `rtdgi::restir_spatial`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct RtdgiRestirSpatialConstants {
    pub gbuffer_tex_size: Vec4,
    /// Half-resolution reservoir size, `(w, h, 1/w, 1/h)`.
    pub output_tex_size: Vec4,
    pub spatial_reuse_pass_idx: u32,
    /// Non-zero in the last spatial resampling pass only (occlusion checks
    /// in every pass accumulate darkening).
    pub perform_occlusion_raymarch: u32,
    /// Non-zero: the raymarched visibility only steers the importance
    /// sampling (with ray-traced reservoir visibility).
    pub occlusion_raymarch_importance_only: u32,
    pub pad: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_blocks_are_uniform_sized() {
        assert_eq!(size_of::<RtdgiGbufferConstants>(), 16);
        assert_eq!(size_of::<RtdgiGbufferOutputConstants>(), 32);
        assert_eq!(size_of::<RtdgiTemporalFilterConstants>(), 32);
        assert_eq!(size_of::<RtdgiRestirSpatialConstants>(), 48);
    }

    #[test]
    fn temporal_reservoir_output_round_trips() {
        let o = TemporalReservoirOutput {
            depth: 0.125,
            ray_hit_offset_ws: Vec3::new(0.5, -1.0, 2.0),
            luminance: 3.0,
            hit_normal_ws: Vec3::Y,
        };
        let r = TemporalReservoirOutput::from_raw(o.as_raw());
        assert_eq!(r.depth, o.depth);
        assert_eq!(r.ray_hit_offset_ws, o.ray_hit_offset_ws);
        assert_eq!(r.luminance, o.luminance);
        assert!((r.hit_normal_ws - Vec3::Y).length() < 1e-2);
        let v = Vec4::new(0.2, -0.4, 1.0, 0.7);
        assert!((decode_hit_normal_and_dot(encode_hit_normal_and_dot(v)) - v).length() < 1e-6);
    }
}
