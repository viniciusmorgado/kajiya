//! Re-traces the stored sample of some of the directions of every entry,
//! and shrinks the memory (`M`) of reservoirs whose radiance changed, so
//! the cache reacts to lighting changes.
//!
//! Ported from kajiya's `ircache/ircache_validate.rgen.hlsl` (Embark
//! Studios, MIT OR Apache-2.0).
//!
//! Bindings: 0 spatial, 1 sky cube, 2 grid meta, 3 life, 4 reposition
//! proposal, 5 reposition proposal count, 6 world radiance cache atlas
//! (unused: compiled out as in kajiya), 7 meta, 8 aux, 9 pool, 10 entry
//! indirection, 11 entry cell. Traced with a fixed ray count
//! (`MAX_ENTRIES * IRCACHE_VALIDATION_SAMPLES_PER_FRAME`); rays past the
//! live entries exit.

use super::trace_common::{IrcacheTraceResources, USE_SELF_LIGHTING_LIMITER, ircache_trace};
use crate::ircache::{IrcacheBuffers, unpack_vertex};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::lights::TriangleLight;
use crate::shared::math::smoothstep;
use crate::shared::passes::ircache::{
    IRCACHE_AUX_STRIDE, IRCACHE_FREEZE, IRCACHE_OCTA_DIMS2, IRCACHE_RESTIR_M_CLAMP,
    IRCACHE_SAMPLES_PER_FRAME, IRCACHE_VALIDATION_SAMPLES_PER_FRAME, SampleParams, meta,
};
use crate::shared::prelude::*;
use crate::shared::reservoir::Reservoir1spp;
use crate::shared::rt::{GbufferRayPayload, ShadowRayPayload};
use crate::sky::TexCube;
use crate::util::bindless::BindlessTextures;
use spirv_std::ray_tracing::AccelerationStructure;
use spirv_std::{Sampler, spirv};

fn load_reservoir(v: Vec4) -> Reservoir1spp {
    Reservoir1spp::from_raw(UVec2::new(v.x.to_bits(), v.y.to_bits()))
}

fn store_reservoir(v: Vec4, r: &Reservoir1spp) -> Vec4 {
    let raw = r.as_raw();
    Vec4::new(f32::from_bits(raw.x), f32::from_bits(raw.y), v.z, v.w)
}

/// HLSL `max(0, min(M, exp2(log2(M_CLAMP) * (1 - invalidity))))`.
fn clamp_m(m: f32, invalidity: f32) -> f32 {
    m.min(((IRCACHE_RESTIR_M_CLAMP as f32).log2() * (1.0 - invalidity)).exp2())
        .max(0.0)
}

/// `|a - b| / (a + b)`, zero where both are zero (HLSL's `max` would drop
/// the NaN of that case).
fn relative_diff(a: f32, b: f32) -> f32 {
    let sum = a + b;
    if sum > 0.0 { (a - b).abs() / sum } else { 0.0 }
}

#[spirv(ray_generation)]
pub fn ircache_validate_rgen(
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
    if dispatch_idx >= alloc_count * IRCACHE_VALIDATION_SAMPLES_PER_FRAME {
        return;
    }

    let entry_idx = ircache_entry_indirection_buf
        [(dispatch_idx / IRCACHE_VALIDATION_SAMPLES_PER_FRAME) as usize];
    let sample_idx = dispatch_idx % IRCACHE_VALIDATION_SAMPLES_PER_FRAME;
    let life = ircache_life_buf[entry_idx as usize];

    let sample_params = SampleParams::from_spf_entry_sample_frame(
        IRCACHE_VALIDATION_SAMPLES_PER_FRAME,
        entry_idx,
        sample_idx,
        frame_constants.frame_index,
    );

    let octa_idx = sample_params.octa_idx();
    let output_idx = (entry_idx * IRCACHE_AUX_STRIDE + octa_idx) as usize;

    let mut invalidity = 0.0;

    {
        let reservoir_texel = ircache_aux_buf[output_idx];
        let mut r = load_reservoir(reservoir_texel);

        if r.m > 0.0 {
            let mut prev_value_and_count = ircache_aux_buf
                [output_idx + IRCACHE_OCTA_DIMS2 as usize]
                * Vec3::splat(frame_constants.pre_exposure_delta).extend(1.0);

            let prev_entry =
                unpack_vertex(ircache_aux_buf[output_idx + (IRCACHE_OCTA_DIMS2 * 2) as usize]);

            // Validate the previous sample.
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
            let prev_traced = ircache_trace(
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
                prev_entry,
                SampleParams::from_raw(r.payload),
                life,
            );

            let prev_self_lighting_limiter = if USE_SELF_LIGHTING_LIMITER {
                0.5f32.lerp(
                    1.0,
                    smoothstep(-0.1, 0.0, prev_traced.direction.dot(prev_entry.normal)),
                )
            } else {
                1.0
            };

            let a = prev_traced.incident_radiance * prev_self_lighting_limiter;
            let b = prev_value_and_count.xyz();
            let dist =
                relative_diff(a.x, b.x).max(relative_diff(a.y, b.y).max(relative_diff(a.z, b.z)));
            invalidity = smoothstep(0.1, 0.5, dist);
            r.m = clamp_m(r.m, invalidity);

            // Update the stored value too.
            prev_value_and_count = a.extend(prev_value_and_count.w);

            ircache_aux_buf[output_idx] = store_reservoir(reservoir_texel, &r);
            ircache_aux_buf[output_idx + IRCACHE_OCTA_DIMS2 as usize] = prev_value_and_count;
        }
    }

    // Also reduce M of the neighbors in case there are fewer validation
    // rays than irradiance rays.
    if IRCACHE_VALIDATION_SAMPLES_PER_FRAME < IRCACHE_SAMPLES_PER_FRAME && invalidity > 0.0 {
        let period = IRCACHE_OCTA_DIMS2 / IRCACHE_VALIDATION_SAMPLES_PER_FRAME;
        let other_period = IRCACHE_OCTA_DIMS2 / IRCACHE_SAMPLES_PER_FRAME;

        let mut xor = other_period;
        while xor < period {
            let idx = output_idx ^ xor as usize;
            let texel = ircache_aux_buf[idx];
            let mut r = load_reservoir(texel);
            r.m = clamp_m(r.m, invalidity);
            ircache_aux_buf[idx] = store_reservoir(texel, &r);
            xor *= 2;
        }
    }
}
