//! Traces rays between the previous ReSTIR trace origins of the entries
//! and their current positions, reducing the memory (`M`) of reservoirs
//! that are no longer reachable. Speeds up indoor/outdoor transitions of
//! entries spanning both sides.
//!
//! Ported from kajiya's `ircache/trace_accessibility.rgen.hlsl` (Embark
//! Studios, MIT OR Apache-2.0).
//!
//! Bindings: 0 spatial, 1 life, 2 reposition proposal (unused), 3 meta, 4
//! aux, 5 entry indirection. Shadow rays only (miss index 1).

use crate::ircache::unpack_vertex;
use crate::shared::passes::ircache::{
    IRCACHE_AUX_STRIDE, IRCACHE_FREEZE, IRCACHE_OCTA_DIMS2, is_ircache_entry_life_valid, meta,
};
use crate::shared::prelude::*;
use crate::shared::reservoir::Reservoir1spp;
use crate::shared::rt::{RayDesc, ShadowRayPayload};
use crate::util::rt::rt_is_shadowed;
use spirv_std::ray_tracing::AccelerationStructure;
use spirv_std::spirv;

#[spirv(ray_generation)]
pub fn trace_accessibility_rgen(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ircache_spatial_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ircache_life_buf: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ircache_meta_buf: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] ircache_aux_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)]
    ircache_entry_indirection_buf: &[u32],
    #[spirv(descriptor_set = 3, binding = 0)] acceleration_structure: &AccelerationStructure,
    #[spirv(launch_id)] launch_id: UVec3,
    #[spirv(ray_payload)] shadow_payload: &mut ShadowRayPayload,
) {
    if IRCACHE_FREEZE {
        return;
    }

    let dispatch_idx = launch_id.x;

    // kajiya's AMD workaround: every indirect trace uses the largest ray
    // count; skip the rays past this pass's own.
    let alloc_count = ircache_meta_buf[(meta::TRACING_ALLOC_COUNT / 4) as usize];
    if dispatch_idx >= alloc_count * IRCACHE_OCTA_DIMS2 {
        return;
    }

    let entry_idx = ircache_entry_indirection_buf[(dispatch_idx / IRCACHE_OCTA_DIMS2) as usize];
    let octa_idx = dispatch_idx % IRCACHE_OCTA_DIMS2;
    let life = ircache_life_buf[entry_idx as usize];

    if !is_ircache_entry_life_valid(life) {
        return;
    }

    let entry = unpack_vertex(ircache_spatial_buf[entry_idx as usize]);

    let output_idx = (entry_idx * IRCACHE_AUX_STRIDE + octa_idx) as usize;

    let raw = ircache_aux_buf[output_idx];
    let mut r = Reservoir1spp::from_raw(UVec2::new(raw.x.to_bits(), raw.y.to_bits()));
    let prev_entry = unpack_vertex(ircache_aux_buf[output_idx + (IRCACHE_OCTA_DIMS2 * 2) as usize]);

    // Reduce the weight of samples whose trace origins are not accessible
    // now.
    if rt_is_shadowed(
        acceleration_structure,
        RayDesc::new(
            entry.position,
            prev_entry.position - entry.position,
            0.001,
            0.999,
        ),
        shadow_payload,
    ) {
        r.m *= 0.8;
        let new_raw = r.as_raw();
        ircache_aux_buf[output_idx] = Vec4::new(
            f32::from_bits(new_raw.x),
            f32::from_bits(new_raw.y),
            raw.z,
            raw.w,
        );
    }
}
