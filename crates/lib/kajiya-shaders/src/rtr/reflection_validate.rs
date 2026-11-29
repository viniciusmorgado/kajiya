//! ReSTIR path validation: re-traces the previous frame's selected
//! reflection rays (at quarter resolution) and, where the radiance
//! changed, lowers the sample count `M` of the reservoirs (and of their
//! neighbors that tracked similar radiance), so stale samples fade out.
//! The invalidity also tightens the temporal filter's clamp.
//!
//! Ported from kajiya's `rtr/reflection_validate.rgen.hlsl` (Embark
//! Studios, MIT OR Apache-2.0).
//!
//! Bindings: 0 gbuffer, 1 depth, 2 RTDGI irradiance, 3 sky cube, 4 ReSTIR
//! invalidity output, 5-13 irradiance cache, (14 world radiance cache,
//! unused), 15 ray origin history, 16 ray history, 17 RNG history, 18
//! irradiance history (read-write), 19 reservoir history (read-write), 20
//! [`ExtentConstants`] (the G-buffer size).

use super::reflection_trace_common::trace_reflection;
use super::{
    OutTex, SKY_DIST, UOutTex, UTex2d, extent_of, gbuffer_from_texel, half_extent_of, hi_px_of,
    in_bounds, read_out, write_out,
};
use crate::ircache::IrcacheBuffers;
use crate::shared::frame_constants::{FrameConstants, HI_PX_SUBPIXELS};
use crate::shared::lights::TriangleLight;
use crate::shared::math::smoothstep;
use crate::shared::passes::common::ExtentConstants;
use crate::shared::passes::rtr::{RTR_RESTIR_USE_PATH_VALIDATION, RTR_ROUGHNESS_CLAMP};
use crate::shared::prelude::*;
use crate::shared::reservoir::Reservoir1spp;
use crate::shared::rt::{GbufferRayPayload, RayDesc, ShadowRayPayload};
use crate::sky::TexCube;
use crate::util::bindless::BindlessTextures;
use crate::util::image::Tex2d;
use spirv_std::ray_tracing::AccelerationStructure;
use spirv_std::{Sampler, spirv};

#[spirv(ray_generation)]
pub fn reflection_validate_rgen(
    #[spirv(descriptor_set = 0, binding = 0)] gbuffer_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] rtdgi_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] sky_cube_tex: &TexCube,
    #[spirv(descriptor_set = 0, binding = 4)] refl_restir_invalidity_tex: &OutTex,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ircache_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] ircache_pool_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)]
    ircache_reposition_proposal_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)]
    ircache_reposition_proposal_count_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] ircache_grid_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] ircache_entry_cell_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] ircache_spatial_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] ircache_irradiance_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] ircache_life_buf: &mut [u32],
    #[spirv(descriptor_set = 0, binding = 15)] ray_orig_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 16)] ray_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 17)] rng_history_tex: &UTex2d,
    #[spirv(descriptor_set = 0, binding = 18)] irradiance_history_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 19)] reservoir_history_tex: &UOutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 20)] constants: &ExtentConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_nnc: &Sampler,
    #[spirv(descriptor_set = 0, binding = 33)] sampler_llr: &Sampler,
    #[spirv(descriptor_set = 0, binding = 34)] sampler_lnc: &Sampler,
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(storage_buffer, descriptor_set = 2, binding = 2)] triangle_lights: &[TriangleLight],
    #[spirv(descriptor_set = 3, binding = 0)] acceleration_structure: &AccelerationStructure,
    #[spirv(launch_id)] launch_id: UVec3,
    #[spirv(ray_payload)] gbuffer_payload: &mut GbufferRayPayload,
    #[spirv(ray_payload)] shadow_payload: &mut ShadowRayPayload,
) {
    if !RTR_RESTIR_USE_PATH_VALIDATION {
        return;
    }

    let gbuffer_tex_size = constants.output_tex_size;
    let half_extent = half_extent_of(gbuffer_tex_size);
    let subsample_offset = frame_constants.halfres_subsample_offset();

    // Validation at half-res.
    let launch_px = launch_id.truncate().as_ivec2();
    let px = launch_px * 2 + subsample_offset.as_ivec2();
    // With odd extents the sub-pixel can fall outside the image.
    if !in_bounds(px, half_extent) {
        return;
    }

    // Standard jitter from the other reflection passes.
    let hi_px = hi_px_of(px, subsample_offset, extent_of(gbuffer_tex_size));
    let depth_texel: Vec4 = depth_tex.fetch(hi_px);
    let depth = depth_texel.x;

    if depth == 0.0 {
        unsafe { refl_restir_invalidity_tex.write(px, Vec4::ONE) };
        return;
    }

    let mut gbuffer = gbuffer_from_texel(gbuffer_tex.fetch(hi_px)).unpack();
    gbuffer.roughness = gbuffer.roughness.max(RTR_ROUGHNESS_CLAMP);

    let ray_orig_history: Vec4 = ray_orig_history_tex.fetch(px);
    let ray_history: Vec4 = ray_history_tex.fetch(px);
    let ray_orig_ws = ray_orig_history.xyz() + frame_constants.prev_eye_position();
    let ray_hit_ws = ray_history.xyz() + ray_orig_ws;

    let outgoing_ray = RayDesc::new(
        ray_orig_ws,
        (ray_hit_ws - ray_orig_ws).normalize(),
        0.0,
        SKY_DIST,
    );

    let mut rng = rng_history_tex.fetch(px).x;

    let mut ircache = IrcacheBuffers {
        meta_buf: ircache_meta_buf,
        pool_buf: ircache_pool_buf,
        reposition_proposal_buf: ircache_reposition_proposal_buf,
        reposition_proposal_count_buf: ircache_reposition_proposal_count_buf,
        grid_meta_buf: ircache_grid_meta_buf,
        entry_cell_buf: ircache_entry_cell_buf,
        spatial_buf: ircache_spatial_buf,
        irradiance_buf: ircache_irradiance_buf,
        life_buf: ircache_life_buf,
    };
    let result = trace_reflection(
        gbuffer_tex,
        depth_tex,
        rtdgi_tex,
        sky_cube_tex,
        sampler_nnc,
        sampler_llr,
        sampler_lnc,
        bindless_textures,
        triangle_lights,
        frame_constants,
        acceleration_structure,
        gbuffer_tex_size,
        &mut ircache,
        gbuffer.roughness,
        &mut rng,
        outgoing_ray,
        gbuffer_payload,
        shadow_payload,
    );

    let mut r = Reservoir1spp::from_raw(reservoir_history_tex.read(px).xy());

    let prev_irradiance_packed: Vec4 = irradiance_history_tex.read(px);
    let prev_irradiance =
        (prev_irradiance_packed.xyz() * frame_constants.pre_exposure_delta).max(Vec3::ZERO);
    let check_radiance = result.total_radiance.max(Vec3::ZERO);

    let rad_diff = ((prev_irradiance - check_radiance).abs()
        / (prev_irradiance + check_radiance).max(Vec3::splat(1e-3)))
    .length();
    let invalidity = smoothstep(0.1, 0.5, rad_diff / Vec3::ONE.length());

    r.m *= 1.0 - invalidity;

    // TODO: also update hit point and normal
    // TODO: does this also need a hit_t check as in rtdgi restir validation?
    unsafe {
        irradiance_history_tex.write(px, check_radiance.extend(prev_irradiance_packed.w));
        refl_restir_invalidity_tex.write(px, Vec4::splat(invalidity));
        reservoir_history_tex.write(px, r.as_raw().extend(0).extend(0));
    }

    // Also reduce M of the neighbors in case we have fewer validation rays
    // than irradiance rays.
    let mut i = 1;
    while i <= 3 {
        let px = launch_px * 2
            + HI_PX_SUBPIXELS[((frame_constants.frame_index + i) & 3) as usize].as_ivec2();

        if in_bounds(px, half_extent) {
            let neighbor_prev_irradiance_packed = read_out(irradiance_history_tex, px, half_extent);
            {
                let a = (neighbor_prev_irradiance_packed.xyz()
                    * frame_constants.pre_exposure_delta)
                    .max(Vec3::ZERO);
                let b = prev_irradiance;
                let neigh_rad_diff = ((a - b).abs() / (a + b).max(Vec3::splat(1e-8))).length();

                // If the neighbor and us tracked similar radiance, assume it
                // would also have a similar change in value upon validation.
                if neigh_rad_diff < 0.2 {
                    // With this assumption, we'll replace the neighbor's old
                    // radiance with our own new one.
                    write_out(
                        irradiance_history_tex,
                        px,
                        half_extent,
                        check_radiance.extend(neighbor_prev_irradiance_packed.w),
                    );
                }
            }

            write_out(
                refl_restir_invalidity_tex,
                px,
                half_extent,
                Vec4::splat(invalidity),
            );

            if invalidity > 0.0 {
                let mut r = Reservoir1spp::from_raw(reservoir_history_tex.read(px).xy());
                r.m *= 1.0 - invalidity;
                unsafe { reservoir_history_tex.write(px, r.as_raw().extend(0).extend(0)) };
            }
        }
        i += 1;
    }
}
