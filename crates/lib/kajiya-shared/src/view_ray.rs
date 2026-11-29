//! Camera rays reconstructed from screen UV and depth.
//!
//! Ported from kajiya's `frame_constants.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).

use crate::frame_constants::FrameConstants;
use crate::glam::{Vec2, Vec3, Vec4, Vec4Swizzles};
use crate::math::{abs_vec3, uv_to_cs};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ViewRayContext {
    pub ray_dir_cs: Vec4,
    pub ray_dir_vs_h: Vec4,
    pub ray_dir_ws_h: Vec4,

    pub ray_origin_cs: Vec4,
    pub ray_origin_vs_h: Vec4,
    pub ray_origin_ws_h: Vec4,

    pub ray_hit_cs: Vec4,
    pub ray_hit_vs_h: Vec4,
    pub ray_hit_ws_h: Vec4,
}

impl ViewRayContext {
    /// Normalized view-space ray direction.
    pub fn ray_dir_vs(&self) -> Vec3 {
        self.ray_dir_vs_h.xyz().normalize()
    }

    /// Normalized world-space ray direction.
    pub fn ray_dir_ws(&self) -> Vec3 {
        self.ray_dir_ws_h.xyz().normalize()
    }

    pub fn ray_origin_vs(&self) -> Vec3 {
        self.ray_origin_vs_h.xyz() / self.ray_origin_vs_h.w
    }

    pub fn ray_origin_ws(&self) -> Vec3 {
        self.ray_origin_ws_h.xyz() / self.ray_origin_ws_h.w
    }

    pub fn ray_hit_vs(&self) -> Vec3 {
        self.ray_hit_vs_h.xyz() / self.ray_hit_vs_h.w
    }

    pub fn ray_hit_ws(&self) -> Vec3 {
        self.ray_hit_ws_h.xyz() / self.ray_hit_ws_h.w
    }

    /// A position biased off the hit, from which secondary rays can be
    /// shot without too much acne or leaking.
    pub fn biased_secondary_ray_origin_ws(&self) -> Vec3 {
        self.ray_hit_ws()
            - self.ray_dir_ws() * (self.ray_hit_vs().length() + self.ray_hit_ws().length()) * 1e-4
    }

    /// [`ViewRayContext::biased_secondary_ray_origin_ws`], also pushed along
    /// the surface `normal`.
    pub fn biased_secondary_ray_origin_ws_with_normal(&self, normal: Vec3) -> Vec3 {
        let ws_abs = abs_vec3(self.ray_hit_ws());
        let max_comp = ws_abs
            .x
            .max(ws_abs.y)
            .max(ws_abs.z.max(-self.ray_hit_vs().z));
        self.ray_hit_ws() + (normal - self.ray_dir_ws()) * (max_comp * 1e-6).max(1e-4)
    }

    /// [`ViewRayContext::from_uv_and_depth`] with the depth scaled up by a
    /// few ULPs (towards the camera in reverse Z).
    pub fn from_uv_and_biased_depth(
        uv: Vec2,
        depth: f32,
        frame_constants: &FrameConstants,
    ) -> Self {
        Self::from_uv_and_depth(
            uv,
            (depth * f32::from_bits(0x3f80_0040)).min(1.0),
            frame_constants,
        )
    }

    pub fn from_uv(uv: Vec2, frame_constants: &FrameConstants) -> Self {
        Self::from_uv_and_depth(uv, 0.0, frame_constants)
    }

    pub fn from_uv_and_depth(uv: Vec2, depth: f32, frame_constants: &FrameConstants) -> Self {
        let view_constants = &frame_constants.view_constants;
        let cs = uv_to_cs(uv);

        let ray_dir_cs = cs.extend(0.0).extend(1.0);
        let ray_dir_vs_h = view_constants.sample_to_view * ray_dir_cs;
        let ray_dir_ws_h = view_constants.view_to_world * ray_dir_vs_h;

        let ray_origin_cs = cs.extend(1.0).extend(1.0);
        let ray_origin_vs_h = view_constants.sample_to_view * ray_origin_cs;
        let ray_origin_ws_h = view_constants.view_to_world * ray_origin_vs_h;

        let ray_hit_cs = cs.extend(depth).extend(1.0);
        let ray_hit_vs_h = view_constants.sample_to_view * ray_hit_cs;
        let ray_hit_ws_h = view_constants.view_to_world * ray_hit_vs_h;

        Self {
            ray_dir_cs,
            ray_dir_vs_h,
            ray_dir_ws_h,
            ray_origin_cs,
            ray_origin_vs_h,
            ray_origin_ws_h,
            ray_hit_cs,
            ray_hit_vs_h,
            ray_hit_ws_h,
        }
    }
}

/// Linear view-space Z from reverse-Z depth.
pub fn depth_to_view_z(depth: f32, frame_constants: &FrameConstants) -> f32 {
    1.0 / (depth * -frame_constants.view_constants.clip_to_view.z_axis.w)
}

pub fn depth_to_view_z_vec4(depth: Vec4, frame_constants: &FrameConstants) -> Vec4 {
    Vec4::ONE / (depth * -frame_constants.view_constants.clip_to_view.z_axis.w)
}
