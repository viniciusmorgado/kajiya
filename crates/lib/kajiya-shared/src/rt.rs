//! Ray tracing payloads and ray descriptions shared by ray generation, hit
//! and miss shaders.
//!
//! Ported from kajiya's `rt.hlsl` (Embark Studios, MIT OR Apache-2.0). The
//! `TraceRay` wrappers need the TLAS and live in `kajiya-shaders`
//! (`util::rt`).

use crate::gbuffer::GbufferDataPacked;
use crate::glam::Vec3;
use crate::math::consts::FLT_MAX;
use crate::ray_cone::RayCone;

/// HLSL `RayDesc`.
#[derive(Clone, Copy, Debug)]
pub struct RayDesc {
    pub origin: Vec3,
    pub direction: Vec3,
    pub t_min: f32,
    pub t_max: f32,
}

impl RayDesc {
    /// HLSL `new_ray`.
    pub fn new(origin: Vec3, direction: Vec3, t_min: f32, t_max: f32) -> Self {
        Self {
            origin,
            direction,
            t_min,
            t_max,
        }
    }
}

/// Payload of G-buffer rays: the hit surface, packed.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GbufferRayPayload {
    pub gbuffer_packed: GbufferDataPacked,
    /// Hit distance; `FLT_MAX` on a miss.
    pub t: f32,
    pub ray_cone: RayCone,
    pub path_length: u32,
}

impl GbufferRayPayload {
    pub fn new_miss() -> Self {
        Self {
            gbuffer_packed: GbufferDataPacked::default(),
            t: FLT_MAX,
            ray_cone: RayCone::from_spread_angle(0.0),
            path_length: 0,
        }
    }

    pub fn is_miss(&self) -> bool {
        self.t == FLT_MAX
    }

    pub fn is_hit(&self) -> bool {
        !self.is_miss()
    }
}

/// Payload of shadow rays. Starts as "shadowed"; the miss shader clears it.
/// `is_shadowed` is a `u32` (0 or 1) because `bool` has no defined layout
/// in SPIR-V interface storage.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct ShadowRayPayload {
    pub is_shadowed: u32,
}

impl ShadowRayPayload {
    pub fn new_hit() -> Self {
        Self { is_shadowed: 1 }
    }

    pub fn is_miss(&self) -> bool {
        self.is_shadowed == 0
    }

    pub fn is_hit(&self) -> bool {
        !self.is_miss()
    }
}

/// Result of tracing a G-buffer ray.
#[derive(Clone, Copy, Debug)]
pub struct GbufferPathVertex {
    pub is_hit: bool,
    /// Undefined (zero) on a miss.
    pub gbuffer_packed: GbufferDataPacked,
    /// Undefined (zero) on a miss.
    pub position: Vec3,
    /// `FLT_MAX` on a miss.
    pub ray_t: f32,
}

/// Builder for a G-buffer ray (HLSL `GbufferRaytrace`); traced by
/// `kajiya_shaders::util::rt::trace_gbuffer`.
#[derive(Clone, Copy, Debug)]
pub struct GbufferRaytrace {
    pub ray: RayDesc,
    pub ray_cone: RayCone,
    pub path_length: u32,
    pub cull_back_faces: bool,
}

impl GbufferRaytrace {
    pub fn with_ray(ray: RayDesc) -> Self {
        Self {
            ray,
            ray_cone: RayCone::from_spread_angle(1.0),
            path_length: 0,
            cull_back_faces: true,
        }
    }

    pub fn with_cone(mut self, ray_cone: RayCone) -> Self {
        self.ray_cone = ray_cone;
        self
    }

    pub fn with_path_length(mut self, v: u32) -> Self {
        self.path_length = v;
        self
    }

    pub fn with_cull_back_faces(mut self, v: bool) -> Self {
        self.cull_back_faces = v;
        self
    }

    /// The payload to trace with.
    pub fn initial_payload(&self) -> GbufferRayPayload {
        GbufferRayPayload {
            ray_cone: self.ray_cone,
            path_length: self.path_length,
            ..GbufferRayPayload::new_miss()
        }
    }

    /// Turns the payload after tracing into a path vertex.
    pub fn path_vertex(&self, payload: &GbufferRayPayload) -> GbufferPathVertex {
        if payload.is_hit() {
            GbufferPathVertex {
                is_hit: true,
                position: self.ray.origin + self.ray.direction * payload.t,
                gbuffer_packed: payload.gbuffer_packed,
                ray_t: payload.t,
            }
        } else {
            GbufferPathVertex {
                is_hit: false,
                position: Vec3::ZERO,
                gbuffer_packed: GbufferDataPacked::default(),
                ray_t: FLT_MAX,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_states() {
        assert!(GbufferRayPayload::new_miss().is_miss());
        assert!(ShadowRayPayload::new_hit().is_hit());
        let trace = GbufferRaytrace::with_ray(RayDesc::new(Vec3::ZERO, Vec3::Z, 0.0, 10.0))
            .with_path_length(2)
            .with_cull_back_faces(false);
        let mut payload = trace.initial_payload();
        assert_eq!(payload.path_length, 2);
        assert!(!trace.path_vertex(&payload).is_hit);
        payload.t = 3.0;
        let v = trace.path_vertex(&payload);
        assert!(v.is_hit && v.position == Vec3::new(0.0, 0.0, 3.0));
    }
}
