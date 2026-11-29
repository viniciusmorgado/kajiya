//! Traces new samples of every entry and merges them into the per-direction
//! reservoirs (ReSTIR, one reservoir per octahedral texel) of the aux
//! buffer, which `sum_up_irradiance` then projects onto SH.
//!
//! Ported from kajiya's `ircache/trace_irradiance.rgen.hlsl` (Embark
//! Studios, MIT OR Apache-2.0).
//!
//! Bindings: as `ircache_validate` (0 spatial, 1 sky cube, 2 grid meta, 3
//! life, 4 reposition proposal, 5 reposition proposal count, 6 world
//! radiance cache atlas (unused), 7 meta, 8 aux, 9 pool, 10 entry
//! indirection, 11 entry cell). Traced with a fixed ray count
//! (`MAX_ENTRIES * IRCACHE_SAMPLES_PER_FRAME`); rays past the live entries
//! exit.

use super::trace_common::{IrcacheTraceResources, USE_SELF_LIGHTING_LIMITER, ircache_trace};
use crate::ircache::{IrcacheBuffers, unpack_vertex};
use crate::shared::color::luminance;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::hash1;
use crate::shared::lights::TriangleLight;
use crate::shared::math::smoothstep;
use crate::shared::passes::ircache::{
    IRCACHE_AUX_STRIDE, IRCACHE_FREEZE, IRCACHE_OCTA_DIMS2, IRCACHE_SAMPLES_PER_FRAME,
    SampleParams, meta,
};
use crate::shared::prelude::*;
use crate::shared::reservoir::{Reservoir1spp, Reservoir1sppStreamState};
use crate::shared::rt::{GbufferRayPayload, ShadowRayPayload};
use crate::sky::TexCube;
use crate::util::bindless::BindlessTextures;
use spirv_std::ray_tracing::AccelerationStructure;
use spirv_std::{Sampler, spirv};

#[spirv(ray_generation)]
pub fn trace_irradiance_rgen(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ircache_spatial_buf: &[Vec4],
    #[spirv(descriptor_set = 0, binding = 1)] sky_cube_tex: &TexCube,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ircache_grid_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ircache_life_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)]
    ircache_reposition_proposal_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)]
    ircache_reposition_proposal_count_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] ircache_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] ircache_aux_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] ircache_pool_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)]
    ircache_entry_indirection_buf: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] ircache_entry_cell_buf: &mut [u32],
    #[spirv(descriptor_set = 0, binding = 32)] sampler_llr: &Sampler,
    #[spirv(descriptor_set = 0, binding = 33)] sampler_lnc: &Sampler,
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(storage_buffer, descriptor_set = 2, binding = 2)]
    triangle_lights_dyn: &[TriangleLight],
    #[spirv(descriptor_set = 3, binding = 0)] acceleration_structure: &AccelerationStructure,
    #[spirv(launch_id)] launch_id: UVec3,
    #[spirv(ray_payload)] gbuffer_payload: &mut GbufferRayPayload,
    #[spirv(ray_payload)] shadow_payload: &mut ShadowRayPayload,
) {
    if IRCACHE_FREEZE {
        return;
    }

    let dispatch_idx = launch_id.x;

    // Traced with a fixed count: skip the rays past the live entries.
    let alloc_count = ircache_meta_buf[(meta::TRACING_ALLOC_COUNT / 4) as usize];
    if dispatch_idx >= alloc_count * IRCACHE_SAMPLES_PER_FRAME {
        return;
    }

    let entry_idx =
        ircache_entry_indirection_buf[(dispatch_idx / IRCACHE_SAMPLES_PER_FRAME) as usize];
    let sample_idx = dispatch_idx % IRCACHE_SAMPLES_PER_FRAME;
    let life = ircache_life_buf[entry_idx as usize];

    let packed_entry = ircache_spatial_buf[entry_idx as usize];
    let entry = unpack_vertex(packed_entry);

    let mut rng = hash1(hash1(entry_idx).wrapping_add(frame_constants.frame_index));

    let sample_params = SampleParams::from_spf_entry_sample_frame(
        IRCACHE_SAMPLES_PER_FRAME,
        entry_idx,
        sample_idx,
        frame_constants.frame_index,
    );

    let traced = {
        let mut bufs = IrcacheBuffers {
            meta_buf: ircache_meta_buf,
            pool_buf: ircache_pool_buf,
            reposition_proposal_buf: ircache_reposition_proposal_buf,
            reposition_proposal_count_buf: ircache_reposition_proposal_count_buf,
            grid_meta_buf: ircache_grid_meta_buf,
            entry_cell_buf: ircache_entry_cell_buf,
            spatial_buf: ircache_spatial_buf,
            // Precise lookups read the aux buffer instead.
            irradiance_buf: ircache_spatial_buf,
            life_buf: ircache_life_buf,
        };
        ircache_trace(
            acceleration_structure,
            gbuffer_payload,
            shadow_payload,
            bindless_textures,
            sampler_lnc,
            sampler_llr,
            sky_cube_tex,
            IrcacheTraceResources {
                frame_constants,
                triangle_lights: triangle_lights_dyn,
            },
            &mut bufs,
            ircache_aux_buf,
            entry,
            sample_params,
            life,
        )
    };

    let self_lighting_limiter = if USE_SELF_LIGHTING_LIMITER {
        0.5f32.lerp(
            1.0,
            smoothstep(-0.1, 0.0, traced.direction.dot(entry.normal)),
        )
    } else {
        1.0
    };

    let new_value = traced.incident_radiance * self_lighting_limiter;
    let new_lum = luminance(new_value);

    let mut stream_state = Reservoir1sppStreamState::create();
    let mut reservoir = Reservoir1spp::create();
    reservoir.init_with_stream(new_lum, 1.0, &mut stream_state, sample_params.raw());

    let octa_idx = sample_params.octa_idx();
    let output_idx = (entry_idx * IRCACHE_AUX_STRIDE + octa_idx) as usize;

    let prev_value_and_count = ircache_aux_buf[output_idx + IRCACHE_OCTA_DIMS2 as usize]
        * Vec3::splat(frame_constants.pre_exposure_delta).extend(1.0);

    let mut val_sel = new_value;
    let mut selected_new = true;

    let reservoir_texel = ircache_aux_buf[output_idx];
    {
        let m_clamp = 30.0;

        let mut r = Reservoir1spp::from_raw(UVec2::new(
            reservoir_texel.x.to_bits(),
            reservoir_texel.y.to_bits(),
        ));
        if r.m > 0.0 {
            r.m = r.m.min(m_clamp);

            if reservoir.update_with_stream(
                r,
                luminance(prev_value_and_count.xyz()),
                1.0,
                &mut stream_state,
                r.payload,
                &mut rng,
            ) {
                val_sel = prev_value_and_count.xyz();
                selected_new = false;
            }
        }
    }

    reservoir.finish_stream(stream_state);

    let raw = reservoir.as_raw();
    ircache_aux_buf[output_idx] = Vec4::new(
        f32::from_bits(raw.x),
        f32::from_bits(raw.y),
        reservoir_texel.z,
        reservoir_texel.w,
    );
    ircache_aux_buf[output_idx + IRCACHE_OCTA_DIMS2 as usize] = val_sel.extend(reservoir.w);

    if selected_new {
        ircache_aux_buf[output_idx + (IRCACHE_OCTA_DIMS2 * 2) as usize] = packed_entry;
    }
}
