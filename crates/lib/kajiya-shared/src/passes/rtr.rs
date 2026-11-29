//! Ray-traced reflections: settings and shared encodings.
//!
//! Ported from kajiya's `rtr/rtr_settings.hlsl` and
//! `rtr/rtr_restir_pack_unpack.inc.hlsl` (Embark Studios, MIT OR
//! Apache-2.0). Constant blocks of the `rtr::*` passes (and of the light
//! sampling passes, which share the spatial resolve table) are here too.

use crate::glam::{IVec4, Vec2, Vec3, Vec4, Vec4Swizzles};
use crate::pack::{pack_2x16f_uint, unpack_2x16f_uint};

/// Rendering reflections not scaled by FG lets the denoisers work on the
/// light values alone, and keeps the FG darkening temporally responsive;
/// it also causes bright lines in some corners, amplified in motion.
/// Must be false (as here) when jointly filtering with the triangle light
/// sampling. (kajiya's `RTR_RENDER_SCALED_BY_FG`.)
pub const RTR_RENDER_SCALED_BY_FG: bool = false;

pub const RTR_USE_RESTIR: bool = true;
pub const RTR_RESTIR_TEMPORAL_M_CLAMP: f32 = 8.0;
pub const RTR_RESTIR_USE_PATH_VALIDATION: bool = true;

/// At 0, the center pixel's position is used when calculating the ray
/// direction of a neighbor sample; at 1, the neighbor's. In theory 0, but
/// that rejects many hits in corners and biases the average direction away
/// from them. If non-zero, [`RTR_MEASURE_CONVERSION_CLAMP_ATTENUATION`]
/// must be true for ReSTIR reflections.
pub const RTR_NEIGHBOR_RAY_ORIGIN_CENTER_BIAS: f32 = 0.5;

/// Technically should not clamp, but clamping reduces excessive hotness in
/// corners of smooth surfaces.
pub const RTR_MEASURE_CONVERSION_CLAMP_ATTENUATION: bool = true;

/// kajiya's `RTR_USE_BULLSHIT_TO_FIX_EDGE_HALOS`.
pub const RTR_USE_HACK_TO_FIX_EDGE_HALOS: bool = true;

pub const RTR_PDF_STORED_WITH_SURFACE_AREA_METRIC: bool = false;

/// Only use distance² for the conversion between projected solid angle
/// and surface area (skipping the cosines; see kajiya's notes).
pub const RTR_APPROX_MEASURE_CONVERSION: bool = true;

pub const RTR_ROUGHNESS_CLAMP: f32 = 6e-4;

/// Lower values clean up dark splotches with high frequency roughness
/// variation, but dim the highlights therein.
pub const RTR_RESTIR_MAX_PDF_CLAMP: f32 = 200.0;

pub const RTR_USE_TEMPORAL_FILTERS: bool = true;

pub const RTR_USE_TIGHTER_RAY_BIAS: bool = true;

pub fn rtr_encode_cos_theta_for_fp16(x: f32) -> f32 {
    1.0 - x
}

pub fn rtr_decode_cos_theta_from_fp16(x: f32) -> f32 {
    1.0 - x
}

/// The origin of a reflection ray kept for ReSTIR (HLSL
/// `RtrRestirRayOrigin`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RtrRestirRayOrigin {
    pub ray_origin_eye_offset_ws: Vec3,
    pub roughness: f32,
    pub frame_index_mod4: u32,
}

impl RtrRestirRayOrigin {
    pub fn from_raw(raw: Vec4) -> Self {
        let misc = unpack_2x16f_uint(raw.w.to_bits());
        Self {
            ray_origin_eye_offset_ws: raw.xyz(),
            roughness: misc.x,
            frame_index_mod4: (misc.y as u32) & 3,
        }
    }

    pub fn to_raw(&self) -> Vec4 {
        self.ray_origin_eye_offset_ws
            .extend(f32::from_bits(pack_2x16f_uint(Vec2::new(
                self.roughness,
                self.frame_index_mod4 as f32,
            ))))
    }
}

/// Number of entries of the spatial resolve offset table: 8 filter sizes
/// of 4 quad sub-pixels of 16 samples.
pub const SPATIAL_RESOLVE_OFFSET_COUNT: usize = 16 * 4 * 8;

/// Constants of `rtr::reflection::reflection_rgen` (kajiya's
/// `(gbuffer_tex_size, reuse_rtdgi_rays)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct RtrTraceConstants {
    pub gbuffer_tex_size: Vec4,
    /// Non-zero: rough surfaces ([`rtr_reuses_rtdgi_rays`]) keep the diffuse
    /// GI candidates instead of tracing reflection rays.
    pub reuse_rtdgi_rays: u32,
    pub pad: [u32; 3],
}

/// Constants of the passes that read kajiya's `spatial_resolve_offsets`
/// table: `rtr::resolve`, `rtr::spatial_cleanup` and
/// `lighting::spatial_reuse_lights` (8208 bytes, within the 16 KiB a
/// dispatch may bind). `output_tex_size` is not in kajiya's
/// `spatial_cleanup` constants; here it bounds the dispatch.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct SpatialResolveConstants {
    pub output_tex_size: Vec4,
    /// Pixel offsets in `xy`, `zw` unused; index
    /// `px_idx_in_quad * 16 + sample_i + 64 * filter_idx`.
    pub spatial_resolve_offsets: [IVec4; SPATIAL_RESOLVE_OFFSET_COUNT],
}

/// Roughness above which a dielectric pixel reuses the diffuse GI rays as
/// its reflection candidates instead of tracing its own: its specular lobe
/// is wide and dim (F0 0.04), so cosine-distributed rays sample it well.
pub const RTR_REUSE_RTDGI_ROUGHNESS_DIELECTRIC: f32 = 0.4;

/// The same limit for metals, whose specular is all there is (kajiya's
/// single limit).
pub const RTR_REUSE_RTDGI_ROUGHNESS_METAL: f32 = 0.6;

/// Whether a pixel skips its reflection ray and reuses the diffuse GI
/// candidates (with `reuse_rtdgi_rays` on): the roughness limit goes from
/// [`RTR_REUSE_RTDGI_ROUGHNESS_DIELECTRIC`] to
/// [`RTR_REUSE_RTDGI_ROUGHNESS_METAL`] with the metalness, since the
/// specular contrast grows with it.
pub fn rtr_reuses_rtdgi_rays(roughness: f32, metalness: f32) -> bool {
    let limit = RTR_REUSE_RTDGI_ROUGHNESS_DIELECTRIC
        + (RTR_REUSE_RTDGI_ROUGHNESS_METAL - RTR_REUSE_RTDGI_ROUGHNESS_DIELECTRIC)
            * metalness.clamp(0.0, 1.0);
    roughness > limit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rough_dielectrics_reuse_diffuse_rays_before_metals() {
        // Metals keep the former single limit.
        assert!(!rtr_reuses_rtdgi_rays(0.6, 1.0));
        assert!(rtr_reuses_rtdgi_rays(0.61, 1.0));
        // Dielectrics reuse earlier.
        assert!(rtr_reuses_rtdgi_rays(0.5, 0.0));
        assert!(!rtr_reuses_rtdgi_rays(0.5, 1.0));
        assert!(!rtr_reuses_rtdgi_rays(0.3, 0.0));
        // Monotone in roughness, for any metalness.
        for m in [0.0, 0.25, 0.5, 1.0] {
            let mut reused = false;
            for i in 0..=100 {
                let now = rtr_reuses_rtdgi_rays(i as f32 / 100.0, m);
                assert!(now || !reused, "metalness {m}, roughness {i}%");
                reused = now;
            }
            assert!(reused);
        }
    }

    #[test]
    fn ray_origin_round_trips() {
        let o = RtrRestirRayOrigin {
            ray_origin_eye_offset_ws: Vec3::new(1.0, -2.0, 3.5),
            roughness: 0.25,
            frame_index_mod4: 3,
        };
        assert_eq!(RtrRestirRayOrigin::from_raw(o.to_raw()), o);
        assert_eq!(
            rtr_decode_cos_theta_from_fp16(rtr_encode_cos_theta_for_fp16(0.3)),
            0.3
        );
    }

    #[test]
    fn spatial_resolve_constants_fit_a_uniform_block() {
        let size = core::mem::size_of::<SpatialResolveConstants>();
        assert_eq!(size, 16 + 16 * SPATIAL_RESOLVE_OFFSET_COUNT);
        assert_eq!(size % 16, 0);
        // Vulkan guarantees maxUniformBufferRange >= 16 KiB.
        assert!(size <= 16 * 1024);
        assert_eq!(core::mem::size_of::<RtrTraceConstants>(), 32);
    }
}
