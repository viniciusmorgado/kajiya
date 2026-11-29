//! Ray-traced visibility of the final reservoir picks: zeroes the `W` of
//! reservoirs whose sample is occluded from the pixel.
//!
//! Ported from kajiya's `rtdgi/restir_check.rgen.hlsl` (Embark Studios, MIT
//! OR Apache-2.0). Only runs with
//! `RtdgiRenderer::use_raytraced_reservoir_visibility`.
//!
//! Deviation: sky pixels and empty reservoirs trace nothing (kajiya would
//! trace from a position at infinity).
//!
//! Bindings: 0 half depth, 1 packed temporal reservoirs, 2 reservoirs
//! (R32G32_UINT, read-write), 3 [`RtdgiGbufferConstants`].

use super::{UOutTex, UTex2d, reservoir_payload_to_px};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::math::get_uv_u;
use crate::shared::passes::rtdgi::{RtdgiGbufferConstants, TemporalReservoirOutput};
use crate::shared::prelude::*;
use crate::shared::reservoir::Reservoir1spp;
use crate::shared::rt::{RayDesc, ShadowRayPayload};
use crate::shared::view_ray::ViewRayContext;
use crate::util::image::Tex2d;
use crate::util::rt::rt_is_shadowed;
use spirv_std::ray_tracing::AccelerationStructure;
use spirv_std::spirv;

#[spirv(ray_generation)]
pub fn restir_check_rgen(
    #[spirv(descriptor_set = 0, binding = 0)] half_depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] temporal_reservoir_packed_tex: &UTex2d,
    #[spirv(descriptor_set = 0, binding = 2)] reservoir_input_tex: &UOutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 3)] constants: &RtdgiGbufferConstants,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(descriptor_set = 3, binding = 0)] acceleration_structure: &AccelerationStructure,
    #[spirv(launch_id)] launch_id: UVec3,
    #[spirv(launch_size)] launch_size: UVec3,
    #[spirv(ray_payload)] payload: &mut ShadowRayPayload,
) {
    let px = launch_id.truncate();
    let gbuffer_tex_size = constants.gbuffer_tex_size;
    let hi_px_offset = frame_constants.halfres_subsample_offset();
    let hi_px = px * 2 + hi_px_offset;

    let depth = {
        let v: Vec4 = half_depth_tex.fetch(px);
        v.x
    };

    let raw: UVec4 = reservoir_input_tex.read(px);
    let mut r = Reservoir1spp::from_raw(raw.xy());

    if depth == 0.0 || r.w == 0.0 {
        return;
    }

    let uv = get_uv_u(hi_px, gbuffer_tex_size);
    let view_ray_context = ViewRayContext::from_uv_and_biased_depth(uv, depth, frame_constants);

    let spx = reservoir_payload_to_px(r.payload).min(launch_size.truncate() - UVec2::ONE);
    let spx_packed = TemporalReservoirOutput::from_raw(temporal_reservoir_packed_tex.fetch(spx));
    if spx_packed.depth == 0.0 {
        return;
    }

    let spx_uv = get_uv_u(spx * 2 + hi_px_offset, gbuffer_tex_size);
    let spx_ray_ctx = ViewRayContext::from_uv_and_depth(spx_uv, spx_packed.depth, frame_constants);

    let hit_ws = spx_packed.ray_hit_offset_ws + spx_ray_ctx.ray_hit_ws();

    let spx_pos_ws = spx_ray_ctx.ray_hit_ws();

    let trace_origin_ws = view_ray_context.biased_secondary_ray_origin_ws();

    let trace_vec = hit_ws - trace_origin_ws;

    if rt_is_shadowed(
        acceleration_structure,
        RayDesc::new(
            trace_origin_ws,
            trace_vec.normalize(),
            0.0,
            (5.0 * (spx_pos_ws - trace_origin_ws).length()).min(trace_vec.length() * 0.999),
        ),
        payload,
    ) {
        r.w = 0.0;
        let raw = r.as_raw();
        unsafe { reservoir_input_tex.write(px, UVec4::new(raw.x, raw.y, 0, 0)) };
    }
}
