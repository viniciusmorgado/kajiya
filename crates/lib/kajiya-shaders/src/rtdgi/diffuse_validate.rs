//! Path validation: re-traces last frame's reservoir picks, replaces their
//! radiance when the same point is hit, and outputs how much it changed.
//!
//! Ported from kajiya's `rtdgi/diffuse_validate.rgen.hlsl` (Embark Studios,
//! MIT OR Apache-2.0). Only does work on validation frames
//! (`is_rtdgi_validation_frame`); otherwise it outputs a zero invalidity.
//!
//! Bindings: 0 half view normal, 1 depth, 2 reprojected GI, 3 reservoir
//! history (R32G32_UINT, read-write), 4 ray history, (5 reprojection map,
//! 15 world radiance cache: unused), 6..=14 irradiance cache, 16 sky cube,
//! 17 radiance history (read-write), 18 ray origin history, 19 invalidity
//! out, 20 [`RtdgiGbufferConstants`].

use super::diffuse_trace_common::{SKY_DIST, do_the_thing};
use super::{OutTex, UOutTex, hi_px};
use crate::ircache::IrcacheBuffers;
use crate::shared::color::luminance;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::hash3;
use crate::shared::lights::TriangleLight;
use crate::shared::math::smoothstep;
use crate::shared::passes::rtdgi::{
    RESTIR_USE_PATH_VALIDATION, RtdgiGbufferConstants, is_rtdgi_validation_frame,
};
use crate::shared::prelude::*;
use crate::shared::reservoir::Reservoir1spp;
use crate::shared::rt::{GbufferRayPayload, RayDesc, ShadowRayPayload};
use crate::sky::TexCube;
use crate::util::bindless::BindlessTextures;
use crate::util::image::Tex2d;
use spirv_std::ray_tracing::AccelerationStructure;
use spirv_std::{Sampler, spirv};

#[spirv(ray_generation)]
#[allow(clippy::too_many_arguments)]
pub fn diffuse_validate_rgen(
    #[spirv(descriptor_set = 0, binding = 0)] half_view_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] reprojected_gi_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] reservoir_tex: &UOutTex,
    #[spirv(descriptor_set = 0, binding = 4)] reservoir_ray_history_tex: &Tex2d,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] ircache_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] ircache_pool_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)]
    ircache_reposition_proposal_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)]
    ircache_reposition_proposal_count_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] ircache_grid_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] ircache_entry_cell_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] ircache_spatial_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] ircache_irradiance_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] ircache_life_buf: &mut [u32],
    #[spirv(descriptor_set = 0, binding = 16)] sky_cube_tex: &TexCube,
    #[spirv(descriptor_set = 0, binding = 17)] irradiance_history_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 18)] ray_orig_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 19)] rt_history_invalidity_out_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 20)] constants: &RtdgiGbufferConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_llr: &Sampler,
    #[spirv(descriptor_set = 0, binding = 33)] sampler_nnc: &Sampler,
    #[spirv(descriptor_set = 0, binding = 34)] sampler_lnc: &Sampler,
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(storage_buffer, descriptor_set = 2, binding = 2)]
    triangle_lights_dyn: &[TriangleLight],
    #[spirv(descriptor_set = 3, binding = 0)] acceleration_structure: &AccelerationStructure,
    #[spirv(launch_id)] launch_id: UVec3,
    #[spirv(ray_payload)] gbuffer_payload: &mut GbufferRayPayload,
    #[spirv(ray_payload)] shadow_payload: &mut ShadowRayPayload,
) {
    let px = launch_id.truncate();
    let gbuffer_tex_size = constants.gbuffer_tex_size;
    let hi_px = hi_px(px, frame_constants, gbuffer_tex_size);

    let depth: Vec4 = depth_tex.fetch(hi_px);
    if depth.x == 0.0 {
        unsafe { rt_history_invalidity_out_tex.write(px, Vec4::ONE) };
        return;
    }

    let mut invalidity = 0.0;

    let prev_ray_orig = {
        let v: Vec4 = ray_orig_history_tex.fetch(px);
        v.xyz()
    };
    let prev_hit_pos = {
        let v: Vec4 = reservoir_ray_history_tex.fetch(px);
        v.xyz() + prev_ray_orig
    };

    // Not in kajiya: skip pixels without a previous ray (cleared history),
    // which would trace a NaN direction.
    let has_prev_ray = (prev_hit_pos - prev_ray_orig).length_squared() > 0.0;

    if RESTIR_USE_PATH_VALIDATION && is_rtdgi_validation_frame(frame_constants) && has_prev_ray {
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

        let normal_vs = {
            let v: Vec4 = half_view_normal_tex.fetch(px);
            v.xyz()
        };
        let normal_ws = frame_constants.direction_view_to_world(normal_vs);

        let prev_radiance_packed: Vec4 = irradiance_history_tex.read(px);
        let prev_radiance = prev_radiance_packed.xyz().max(Vec3::ZERO);

        let prev_ray = RayDesc::new(
            prev_ray_orig,
            (prev_hit_pos - prev_ray_orig).normalize(),
            0.0,
            SKY_DIST,
        );

        // TODO (kajiya): frame index
        let mut rng = hash3(px.extend(0));

        let result = do_the_thing(
            depth_tex,
            reprojected_gi_tex,
            sky_cube_tex,
            sampler_llr,
            sampler_nnc,
            sampler_lnc,
            bindless_textures,
            triangle_lights_dyn,
            frame_constants,
            gbuffer_tex_size,
            acceleration_structure,
            &mut ircache,
            gbuffer_payload,
            shadow_payload,
            px,
            normal_ws,
            &mut rng,
            prev_ray,
        );
        let new_radiance = result.out_value.max(Vec3::ZERO);

        let rad_diff = ((prev_radiance - new_radiance).abs()
            / (prev_radiance + new_radiance).max(Vec3::splat(1e-3)))
        .length();
        invalidity = smoothstep(0.1, 0.5, rad_diff / Vec3::ONE.length());

        let prev_hit_dist = (prev_hit_pos - prev_ray_orig).length();

        // If more or less the same point was hit, replace the hit radiance.
        // If the hit is different, the previous origin may have been
        // obscured by something, in which case M-clamping should take care
        // of it instead.
        if (result.hit_t - prev_hit_dist).abs() / (prev_hit_dist + prev_hit_dist) < 0.2 {
            unsafe {
                irradiance_history_tex.write(px, new_radiance.extend(prev_radiance_packed.w));
            }

            // Updating the radiance can leave fairly low-probability rays
            // hitting bright spots by chance; the PDF division compounded by
            // the radiance increase makes fireflies. As a hack, scale `M`
            // down then.
            let raw: UVec4 = reservoir_tex.read(px);
            let mut r = Reservoir1spp::from_raw(raw.xy());
            let lum_old = luminance(prev_radiance);
            let lum_new = luminance(new_radiance);
            r.m *= (lum_old / lum_new.max(1e-8)).clamp(0.03, 1.0);

            // Allow the new value to exceed the old one up to some scale,
            // then dim it by reducing `W`; it recovers over time.
            let allowed_luminance_increment = 10.0;
            r.w *= (lum_old / lum_new.max(1e-8) * allowed_luminance_increment).clamp(0.01, 1.0);

            let raw = r.as_raw();
            unsafe { reservoir_tex.write(px, UVec4::new(raw.x, raw.y, 0, 0)) };
        }
    }

    unsafe { rt_history_invalidity_out_tex.write(px, Vec4::splat(invalidity)) };
}
