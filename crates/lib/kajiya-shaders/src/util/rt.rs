//! Ray tracing helpers over the TLAS.
//!
//! Ported from kajiya's `rt.hlsl` (Embark Studios, MIT OR Apache-2.0).
//! Rust-GPU payloads are entry point variables, so the caller declares
//! `#[spirv(ray_payload)] payload: &mut ShadowRayPayload` (or
//! `GbufferRayPayload`) and passes it in. Shadow rays use miss shader 1 and
//! G-buffer rays miss shader 0, as in kajiya.

use crate::shared::rt::{
    GbufferPathVertex, GbufferRayPayload, GbufferRaytrace, RayDesc, ShadowRayPayload,
};
use spirv_std::ray_tracing::{AccelerationStructure, RayFlags};

/// Traces `ray` as a shadow ray; true if anything blocks it.
pub fn rt_is_shadowed(
    acceleration_structure: &AccelerationStructure,
    ray: RayDesc,
    payload: &mut ShadowRayPayload,
) -> bool {
    *payload = ShadowRayPayload::new_hit();
    // SAFETY: plain trace call; the payload is a ray payload variable.
    unsafe {
        acceleration_structure.trace_ray(
            RayFlags::TERMINATE_ON_FIRST_HIT | RayFlags::SKIP_CLOSEST_HIT_SHADER,
            0xff,
            0,
            0,
            1,
            ray.origin,
            ray.t_min,
            ray.direction,
            ray.t_max,
            payload,
        );
    }
    payload.is_hit()
}

/// HLSL `GbufferRaytrace::trace`.
pub fn trace_gbuffer(
    trace: &GbufferRaytrace,
    acceleration_structure: &AccelerationStructure,
    payload: &mut GbufferRayPayload,
) -> GbufferPathVertex {
    *payload = trace.initial_payload();

    let flags = if trace.cull_back_faces {
        RayFlags::CULL_BACK_FACING_TRIANGLES
    } else {
        RayFlags::NONE
    };

    // SAFETY: plain trace call; the payload is a ray payload variable.
    unsafe {
        acceleration_structure.trace_ray(
            flags,
            0xff,
            0,
            0,
            0,
            trace.ray.origin,
            trace.ray.t_min,
            trace.ray.direction,
            trace.ray.t_max,
            payload,
        );
    }

    trace.path_vertex(payload)
}
