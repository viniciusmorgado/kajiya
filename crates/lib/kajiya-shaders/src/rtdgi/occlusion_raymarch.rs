//! A short screen-space raymarch through the half-resolution depth,
//! estimating the visibility between a pixel and a reused sample's hit.
//!
//! Ported from kajiya's `rtdgi/occlusion_raymarch.hlsl` (Embark Studios,
//! MIT OR Apache-2.0). Only the variant kajiya uses is ported: half-
//! resolution depth, without the color bounce
//! (`RTDGI_RESTIR_SPATIAL_USE_RAYMARCH_COLOR_BOUNCE` is off); the
//! full-resolution depth variant is unused there.

use super::{isize_of, load};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::math::{cs_to_uv, inverse_depth_relative_diff, smoothstep, uv_to_cs};
use crate::shared::prelude::*;
use crate::util::image::Tex2d;

#[derive(Clone, Copy)]
pub struct OcclusionScreenRayMarch {
    pub max_sample_count: u32,
    pub raymarch_start_uv: Vec2,
    pub raymarch_start_cs: Vec3,
    pub raymarch_start_ws: Vec3,
    pub raymarch_end_ws: Vec3,
    /// Full-resolution size, in pixels.
    pub fullres_depth_tex_size: Vec2,
    /// Half-resolution size `(w, h, 1/w, 1/h)` of the depth to march.
    pub halfres_depth_tex_size: Vec4,
}

impl OcclusionScreenRayMarch {
    pub fn create(
        raymarch_start_uv: Vec2,
        raymarch_start_cs: Vec3,
        raymarch_start_ws: Vec3,
        raymarch_end_ws: Vec3,
        fullres_depth_tex_size: Vec2,
        halfres_depth_tex_size: Vec4,
    ) -> Self {
        Self {
            max_sample_count: 4,
            raymarch_start_uv,
            raymarch_start_cs,
            raymarch_start_ws,
            raymarch_end_ws,
            fullres_depth_tex_size,
            halfres_depth_tex_size,
        }
    }

    pub fn with_max_sample_count(mut self, max_sample_count: u32) -> Self {
        self.max_sample_count = max_sample_count;
        self
    }

    /// Multiplies `visibility` by the transmittance along the march.
    pub fn march(
        &self,
        frame_constants: &FrameConstants,
        halfres_depth_tex: &Tex2d,
        visibility: &mut f32,
    ) {
        let halfres_size = isize_of(self.halfres_depth_tex_size);
        let raymarch_end_cs = frame_constants.position_world_to_clip(self.raymarch_end_ws);
        let raymarch_end_uv = cs_to_uv(raymarch_end_cs.xy());
        let raymarch_uv_delta = raymarch_end_uv - self.raymarch_start_uv;
        let raymarch_len_px = raymarch_uv_delta * self.halfres_depth_tex_size.xy();

        const MIN_PX_PER_STEP: f32 = 2.0;

        let k_count = (self.max_sample_count as i32)
            .min((raymarch_len_px.length() / MIN_PX_PER_STEP).floor() as i32);

        // Depth values only have the front; assume a certain thickness.
        const Z_LAYER_THICKNESS: f32 = 0.05;

        let start_cs = self.raymarch_start_cs;
        let depth_step_per_z =
            (raymarch_end_cs.z - start_cs.z) / (raymarch_end_cs.xy() - start_cs.xy()).length();

        let t_step = 1.0 / k_count as f32;
        let mut t = 0.5 * t_step;
        let subsample_offset = frame_constants.halfres_subsample_offset();
        let mut k = 0;
        while k < k_count {
            let interp_pos_cs = start_cs.lerp(raymarch_end_cs, t);

            // The point-sampled UV can have a quite different depth than
            // the one interpolated along the ray (which is not quantized);
            // this finds a conservative bias for the comparison.
            let uv_at_interp = cs_to_uv(interp_pos_cs.xy());

            let px_f =
                (uv_at_interp * self.fullres_depth_tex_size - subsample_offset.as_vec2()).floor();
            // (HLSL converts to `uint2`; negative positions land outside
            // of the image either way.)
            let px_at_interp = (px_f.as_ivec2() & IVec2::splat(!1)) + subsample_offset.as_ivec2();
            let depth_at_interp = load(halfres_depth_tex, px_at_interp >> 1, halfres_size).x;

            let quantized_cs_at_interp =
                uv_to_cs((px_at_interp.as_vec2() + Vec2::splat(0.5)) / self.fullres_depth_tex_size);

            let biased_interp_z =
                start_cs.z + depth_step_per_z * (quantized_cs_at_interp - start_cs.xy()).length();

            if depth_at_interp > biased_interp_z {
                let depth_diff = inverse_depth_relative_diff(interp_pos_cs.z, depth_at_interp);

                let hit = smoothstep(Z_LAYER_THICKNESS, Z_LAYER_THICKNESS * 0.5, depth_diff);

                *visibility *= 1.0 - hit;
            }

            t += t_step;
            k += 1;
        }
    }
}
