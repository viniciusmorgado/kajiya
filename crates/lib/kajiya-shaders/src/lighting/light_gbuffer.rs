//! Lights the G-buffer with the sun, the emissive term, and the indirect
//! lighting inputs (ray-traced diffuse GI and reflections, when present);
//! the sky is drawn where there is no geometry.
//!
//! Ported from kajiya's `light_gbuffer.hlsl` (Embark Studios, MIT OR
//! Apache-2.0), including its irradiance cache view
//! (`SHADING_MODE_IRCACHE`) and world radiance cache overlay
//! (`debug_show_wrc`). kajiya's `USE_DIFFUSE_GI_FOR_ROUGH_SPEC` is off
//! there and not ported.
//!
//! Addition: with `use_sky_ambient_fallback` (only set without ray
//! tracing), the diffuse GI is replaced by the convolved sky in the
//! direction of the normal, occluded by the screen-space AO.
//!
//! Bindings (the original order): 0 gbuffer, 1 depth, 2 sun shadow mask, 3
//! reflections (RTR), 4 diffuse GI (RTDGI), 5..=13 the irradiance cache
//! buffers, 14 the world radiance cache atlas, 15 temporal output, 16
//! output, 17 sky cube, 18 convolved sky cube; then (new) 19 the
//! screen-space AO and 20 [`LightGbufferConstants`].

use crate::ircache::{IrcacheBuffers, IrcacheLookupParams};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::gbuffer::GbufferDataPacked;
use crate::shared::hash::hash3;
use crate::shared::math::uv_to_cs;
use crate::shared::math::{build_orthonormal_basis, get_uv_u};
use crate::shared::passes::ircache::meta;
use crate::shared::passes::lighting::{LightGbufferConstants, shading_mode};
use crate::shared::prelude::*;
use crate::shared::sun::{sun_color, sun_color_in_direction, sun_direction};
use crate::shared::view_ray::ViewRayContext;
use crate::shared::view_ray::depth_to_view_z;
use crate::sky::TexCube;
use crate::util::bindless::{BindlessTextures, layered_brdf_from_gbuffer_ndotv};
use crate::util::image::Tex2d;
use crate::wrc::wrc_intersect_probe_grid;
use spirv_std::{Image, Sampler, spirv};

type OutTex = Image!(2D, type = f32, sampled = false);

/// Whether the reflections are pre-multiplied by the FG term
/// (kajiya's `RTR_RENDER_SCALED_BY_FG`).
const RTR_RENDER_SCALED_BY_FG: bool = false;

fn load_gbuffer(gbuffer_tex: &Tex2d, px: UVec2) -> GbufferDataPacked {
    let v: Vec4 = gbuffer_tex.fetch(px);
    GbufferDataPacked {
        v: UVec4::new(v.x.to_bits(), v.y.to_bits(), v.z.to_bits(), v.w.to_bits()),
    }
}

#[spirv(compute(threads(8, 8)))]
pub fn light_gbuffer_cs(
    #[spirv(descriptor_set = 0, binding = 0)] gbuffer_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] shadow_mask_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] rtr_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] rtdgi_tex: &Tex2d,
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
    #[spirv(descriptor_set = 0, binding = 14)] wrc_radiance_atlas_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 15)] temporal_output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 16)] output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 17)] unconvolved_sky_cube_tex: &TexCube,
    #[spirv(descriptor_set = 0, binding = 18)] sky_cube_tex: &TexCube,
    #[spirv(descriptor_set = 0, binding = 19)] ssao_tex: &Tex2d,
    #[spirv(uniform, descriptor_set = 0, binding = 20)] constants: &LightGbufferConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_llr: &Sampler,
    #[spirv(descriptor_set = 0, binding = 33)] sampler_lnc: &Sampler,
    #[spirv(descriptor_set = 0, binding = 34)] sampler_llc: &Sampler,
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let output_size = constants.output_tex_size.xy().as_uvec2();
    if px.x >= output_size.x || px.y >= output_size.y {
        return;
    }
    let debug_shading_mode = constants.debug_shading_mode;
    let uv = get_uv_u(px, constants.output_tex_size);

    let mut rng = hash3(px.extend(frame_constants.frame_index));

    let view_ray_context = ViewRayContext::from_uv(uv, frame_constants);
    let outgoing_ray_dir = view_ray_context.ray_dir_ws();

    let depth_texel: Vec4 = depth_tex.fetch(px);
    let depth = depth_texel.x;

    if constants.debug_show_wrc != 0 {
        let hit_color = wrc_intersect_probe_grid(
            wrc_radiance_atlas_tex,
            sampler_llc,
            view_ray_context.ray_origin_ws(),
            outgoing_ray_dir,
            -depth_to_view_z(depth, frame_constants) * view_ray_context.ray_dir_vs_h.xyz().length(),
        );

        if hit_color.w != 0.0 {
            unsafe { output_tex.write(px, hit_color) };
            return;
        }
    }

    if depth == 0.0 {
        // The sky, and the sun disk.
        //
        // The size may change, but never below the real sun's, so there is
        // always something in the sky; a larger sun gets dimmer to keep its
        // energy (specular is then not quite right, as it is no area light).
        let real_sun_angular_radius = 0.53 * 0.5 * core::f32::consts::PI / 180.0;
        let sun_angular_radius_cos = real_sun_angular_radius
            .cos()
            .min(frame_constants.sun_angular_radius_cos);
        let current_sun_angular_radius = sun_angular_radius_cos.acos();
        let sun_radius_ratio = real_sun_angular_radius / current_sun_angular_radius;

        let sky: Vec4 = unconvolved_sky_cube_tex.sample_by_lod(*sampler_llr, outgoing_ray_dir, 0.0);
        let mut output = sky.xyz();
        if outgoing_ray_dir.dot(sun_direction(frame_constants)) > sun_angular_radius_cos {
            output += 800.0
                * sun_color_in_direction(frame_constants, outgoing_ray_dir)
                * sun_radius_ratio
                * sun_radius_ratio;
        }

        unsafe {
            temporal_output_tex.write(px, output.extend(1.0));
            output_tex.write(px, output.extend(1.0));
        }
        return;
    }

    let pt_cs = uv_to_cs(uv).extend(depth).extend(1.0);
    let view_constants = &frame_constants.view_constants;
    let mut pt_ws = view_constants.view_to_world * (view_constants.sample_to_view * pt_cs);
    pt_ws /= pt_ws.w;

    let to_light_norm = sun_direction(frame_constants);

    let shadow_texel: Vec4 = shadow_mask_tex.fetch(px);
    let mut shadow_mask = shadow_texel.x;
    if debug_shading_mode == shading_mode::RTX_OFF {
        shadow_mask = 1.0;
    }

    let mut gbuffer = load_gbuffer(gbuffer_tex, px).unpack();
    if debug_shading_mode == shading_mode::NO_TEXTURES {
        gbuffer.albedo = Vec3::splat(0.5);
    }

    // HLSL `mul(v, tangent_to_world)`: world to tangent space.
    let world_to_tangent = build_orthonormal_basis(gbuffer.normal).transpose();
    let wi = world_to_tangent * to_light_norm;
    let mut wo = world_to_tangent * -outgoing_ray_dir;

    // Shading normals facing away from the outgoing ray: flip the ray along
    // the normal, so the reflection's curvature continues, if more slowly.
    if wo.z < 0.0 {
        wo.z *= -0.25;
        wo = wo.normalize();
    }

    let brdf = layered_brdf_from_gbuffer_ndotv(bindless_textures, sampler_lnc, &gbuffer, wo.z);
    let brdf_value = brdf.evaluate_directional_light(wo, wi) * wi.z.max(0.0);
    let light_radiance = shadow_mask * sun_color(frame_constants);
    let mut total_radiance = brdf_value * light_radiance;

    total_radiance += gbuffer.emissive;

    let mut gi_irradiance = Vec3::ZERO;
    if debug_shading_mode != shading_mode::RTX_OFF {
        let rtdgi: Vec4 = rtdgi_tex.fetch(px);
        gi_irradiance = rtdgi.xyz();
    } else if constants.use_sky_ambient_fallback != 0 {
        let sky: Vec4 = sky_cube_tex.sample_by_lod(*sampler_llr, gbuffer.normal, 0.0);
        let ao: Vec4 = ssao_tex.fetch(px);
        gi_irradiance = sky.xyz() * ao.x;
    }

    total_radiance += gi_irradiance
        * brdf.diffuse_brdf.albedo
        * brdf.energy_preservation.preintegrated_transmission_fraction;

    let rtr_texel: Vec4 = rtr_tex.fetch(px);
    let rtr_radiance = if RTR_RENDER_SCALED_BY_FG {
        rtr_texel.xyz()
    } else {
        rtr_texel.xyz() * brdf.energy_preservation.preintegrated_reflection
    };

    if debug_shading_mode != shading_mode::RTX_OFF {
        if debug_shading_mode == shading_mode::NO_TEXTURES {
            let true_gbuffer = load_gbuffer(gbuffer_tex, px).unpack();
            let true_brdf = layered_brdf_from_gbuffer_ndotv(
                bindless_textures,
                sampler_lnc,
                &true_gbuffer,
                wo.z,
            );
            total_radiance += rtr_radiance / true_brdf.energy_preservation.preintegrated_reflection;
        } else {
            total_radiance += rtr_radiance;
        }
    }

    unsafe { temporal_output_tex.write(px, total_radiance.extend(1.0)) };

    let mut output = total_radiance;

    if debug_shading_mode == shading_mode::REFLECTIONS {
        let true_gbuffer = load_gbuffer(gbuffer_tex, px).unpack();
        let true_brdf =
            layered_brdf_from_gbuffer_ndotv(bindless_textures, sampler_lnc, &true_gbuffer, wo.z);
        output = rtr_radiance / true_brdf.energy_preservation.preintegrated_reflection;
    }

    if debug_shading_mode == shading_mode::DIFFUSE_GI {
        output = gi_irradiance;
    }

    if debug_shading_mode == shading_mode::IRCACHE {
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
        // kajiya's `IRCACHE_LOOKUP_DONT_KEEP_ALIVE`.
        output = IrcacheLookupParams::create(
            frame_constants.eye_position(),
            pt_ws.xyz(),
            gbuffer.normal,
        )
        .with_keep_alive(false)
        .lookup(&mut ircache, frame_constants, &mut rng);

        // Bars at the top: allocated (green) and live (red) entries, with
        // ticks every 16k.
        if px.y < 50 {
            let entry_count = ircache.meta_buf[(meta::ENTRY_COUNT / 4) as usize];
            let entry_alloc_count = ircache.meta_buf[(meta::ALLOC_COUNT / 4) as usize];

            let u = (px.x as f32 + 0.5) * constants.output_tex_size.z;

            const MAX_ENTRY_COUNT: f32 = 64.0 * 1024.0;

            if px.y < 25 {
                if entry_alloc_count as f32 > u * MAX_ENTRY_COUNT {
                    output = Vec3::new(0.05, 1.0, 0.2) * 4.0;
                }
            } else if entry_count as f32 > u * MAX_ENTRY_COUNT {
                output = Vec3::new(1.0, 0.1, 0.05) * 4.0;
            }

            let t = u * 16.0;
            if t - t.floor() < constants.output_tex_size.z * 32.0 {
                output = Vec3::new(1.0, 1.0, 0.0) * 10.0;
            }
        }
    }

    unsafe { output_tex.write(px, output.extend(1.0)) };
}
