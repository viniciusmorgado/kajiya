//! Projects the traced per-direction radiance of every entry onto L1 SH
//! (one per color channel) and blends it into the irradiance the lookups
//! read.
//!
//! Ported from kajiya's `ircache/sum_up_irradiance.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).
//!
//! Bindings: 0 life, 1 meta, 2 irradiance, 3 aux, 4 entry indirection.

use crate::shared::frame_constants::FrameConstants;
use crate::shared::passes::ircache::{
    IRCACHE_AUX_STRIDE, IRCACHE_FREEZE, IRCACHE_IRRADIANCE_STRIDE, IRCACHE_OCTA_DIMS2,
    SampleParams, meta,
};
use crate::shared::prelude::*;
use crate::shared::reservoir::Reservoir1spp;
use spirv_std::spirv;

#[spirv(compute(threads(64)))]
pub fn sum_up_irradiance_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ircache_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ircache_irradiance_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ircache_aux_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)]
    ircache_entry_indirection_buf: &[u32],
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] dispatch_idx: UVec3,
) {
    if IRCACHE_FREEZE {
        return;
    }

    let dispatch_idx = dispatch_idx.x;
    let total_alloc_count = ircache_meta_buf[(meta::TRACING_ALLOC_COUNT / 4) as usize];
    if dispatch_idx >= total_alloc_count {
        return;
    }

    let entry_idx = ircache_entry_indirection_buf[dispatch_idx as usize];
    let aux_base = (entry_idx * IRCACHE_AUX_STRIDE) as usize;

    // One L1 SH per color channel.
    let mut sh_r = Vec4::ZERO;
    let mut sh_g = Vec4::ZERO;
    let mut sh_b = Vec4::ZERO;
    {
        let mut valid_samples = 0.0;

        // TODO (as kajiya): counter the octahedral distortion.
        let mut octa_idx = 0;
        while octa_idx < IRCACHE_OCTA_DIMS2 {
            let raw = ircache_aux_buf[aux_base + octa_idx as usize];
            let r = Reservoir1spp::from_raw(UVec2::new(raw.x.to_bits(), raw.y.to_bits()));
            let dir = SampleParams::from_raw(r.payload).direction();

            let contrib = ircache_aux_buf[aux_base + (IRCACHE_OCTA_DIMS2 + octa_idx) as usize];
            let radiance = contrib.xyz() * contrib.w;

            // Frostbite's `shEvaluateL1` (GDC 2018, "Precomputed Global
            // Illumination in Frostbite"), times 4, with pi cancelled out
            // in the evaluation (BRDF).
            let sh = Vec4::new(
                0.282095,
                dir.x * 0.488603,
                dir.y * 0.488603,
                dir.z * 0.488603,
            ) * 4.0;
            sh_r += sh * radiance.x;
            sh_g += sh * radiance.y;
            sh_b += sh * radiance.z;

            if contrib.w > 0.0 {
                valid_samples += 1.0;
            }
            octa_idx += 1;
        }

        let scale = 1.0 / valid_samples.max(1.0);
        sh_r *= scale;
        sh_g *= scale;
        sh_b *= scale;
    }

    let output_idx = (entry_idx * IRCACHE_IRRADIANCE_STRIDE) as usize;
    let mut basis_i = 0;
    while basis_i < IRCACHE_IRRADIANCE_STRIDE {
        let new_value = if basis_i == 0 {
            sh_r
        } else if basis_i == 1 {
            sh_g
        } else {
            sh_b
        };
        let mut prev_value = ircache_irradiance_buf[output_idx + basis_i as usize]
            * frame_constants.pre_exposure_delta;

        let should_reset = prev_value == Vec4::ZERO;
        if should_reset {
            prev_value = new_value;
        }

        let blend_factor_new = 0.25;
        let blended_value = prev_value.lerp(new_value, blend_factor_new);

        ircache_irradiance_buf[output_idx + basis_i as usize] = blended_value;
        basis_i += 1;
    }
}
