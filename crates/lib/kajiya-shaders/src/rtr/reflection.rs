//! Traces one reflection ray per half-resolution pixel, sampling the GGX
//! lobe with the blue-noise sampler, and writes the candidates ReSTIR
//! consumes: radiance and `cos_theta`, hit offset and pdf, hit normal.
//! On rough surfaces the diffuse GI candidates already in the images may
//! be kept instead (`reuse_rtdgi_rays`).
//!
//! Ported from kajiya's `rtr/reflection.rgen.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).
//!
//! Bindings: 0 gbuffer, 1 depth, 2-4 blue-noise sampler tables (ranking,
//! scrambling, sobol), 5 RTDGI irradiance, 6 sky cube, 7-15 irradiance
//! cache, (16 world radiance cache, unused), 17-19 candidate outputs
//! (radiance + cos theta, hit offset + pdf, hit normal), 20 RNG seed
//! output, 21 [`RtrTraceConstants`].

use super::reflection_trace_common::{SAMPLING_BIAS, USE_TEMPORAL_JITTER, trace_reflection};
use super::{OutTex, SKY_DIST, UOutTex, extent_of, gbuffer_from_texel, hi_px_of};
use crate::ircache::IrcacheBuffers;
use crate::shared::blue_noise::blue_noise_sampler;
use crate::shared::brdf::SpecularBrdf;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::{hash1_mut, hash3, uint_to_u01_float};
use crate::shared::lights::TriangleLight;
use crate::shared::math::{build_orthonormal_basis, get_uv_i};
use crate::shared::passes::rtr::{
    RTR_APPROX_MEASURE_CONVERSION, RTR_PDF_STORED_WITH_SURFACE_AREA_METRIC, RTR_ROUGHNESS_CLAMP,
    RTR_USE_TIGHTER_RAY_BIAS, RtrTraceConstants, rtr_encode_cos_theta_for_fp16,
    rtr_reuses_rtdgi_rays,
};
use crate::shared::prelude::*;
use crate::shared::rt::{GbufferRayPayload, RayDesc, ShadowRayPayload};
use crate::shared::view_ray::ViewRayContext;
use crate::sky::TexCube;
use crate::util::bindless::{BindlessTextures, specular_energy_preservation};
use crate::util::image::Tex2d;
use spirv_std::ray_tracing::AccelerationStructure;
use spirv_std::{Sampler, spirv};

#[spirv(ray_generation)]
pub fn reflection_rgen(
    #[spirv(descriptor_set = 0, binding = 0)] gbuffer_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] depth_tex: &Tex2d,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ranking_tile_buf: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] scrambling_tile_buf: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] sobol_buf: &[u32],
    #[spirv(descriptor_set = 0, binding = 5)] rtdgi_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 6)] sky_cube_tex: &TexCube,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] ircache_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] ircache_pool_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)]
    ircache_reposition_proposal_buf: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)]
    ircache_reposition_proposal_count_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] ircache_grid_meta_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] ircache_entry_cell_buf: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] ircache_spatial_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] ircache_irradiance_buf: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 15)] ircache_life_buf: &mut [u32],
    #[spirv(descriptor_set = 0, binding = 17)] out0_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 18)] out1_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 19)] out2_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 20)] rng_out_tex: &UOutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 21)] constants: &RtrTraceConstants,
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
    let px = launch_id.truncate().as_ivec2();
    let gbuffer_tex_size = constants.gbuffer_tex_size;
    let hi_px = hi_px_of(
        px,
        frame_constants.halfres_subsample_offset(),
        extent_of(gbuffer_tex_size),
    );
    let depth_texel: Vec4 = depth_tex.fetch(hi_px);
    let depth = depth_texel.x;

    if depth == 0.0 {
        unsafe { out0_tex.write(px, Vec4::new(0.0, 0.0, 0.0, -SKY_DIST)) };
        return;
    }

    let uv = get_uv_i(hi_px, gbuffer_tex_size);

    let mut gbuffer = gbuffer_from_texel(gbuffer_tex.fetch(hi_px)).unpack();
    gbuffer.roughness = gbuffer.roughness.max(RTR_ROUGHNESS_CLAMP);

    // Initially, the candidate buffers contain candidates generated via
    // diffuse tracing. For rough surfaces we can skip generating new
    // candidates just for reflections; dielectrics, whose specular is dim,
    // reuse them earlier than metals (`rtr_reuses_rtdgi_rays`).
    if constants.reuse_rtdgi_rays != 0
        && rtr_reuses_rtdgi_rays(gbuffer.roughness, gbuffer.metalness)
    {
        return;
    }

    let tangent_to_world = build_orthonormal_basis(gbuffer.normal);

    let (view_ray_context, refl_ray_origin_ws) = if RTR_USE_TIGHTER_RAY_BIAS {
        let ctx = ViewRayContext::from_uv_and_biased_depth(uv, depth, frame_constants);
        let origin = ctx.biased_secondary_ray_origin_ws_with_normal(gbuffer.normal);
        (ctx, origin)
    } else {
        let ctx = ViewRayContext::from_uv_and_depth(uv, depth, frame_constants);
        let origin = ctx.biased_secondary_ray_origin_ws();
        (ctx, origin)
    };

    let mut wo = tangent_to_world.transpose() * -view_ray_context.ray_dir_ws();

    // Hack for shading normals facing away from the outgoing ray's
    // direction: flip the outgoing ray along the shading normal, so that the
    // reflection's curvature continues, albeit at a lower rate.
    if wo.z < 0.0 {
        wo.z *= -0.25;
        wo = wo.normalize();
    }

    let specular_brdf = SpecularBrdf {
        albedo: Vec3::splat(0.04).lerp(gbuffer.albedo, gbuffer.metalness),
        roughness: gbuffer.roughness,
    };

    let noise_offset = if USE_TEMPORAL_JITTER {
        frame_constants.frame_index
    } else {
        0
    };
    let mut rng = hash3(UVec3::new(px.x as u32, px.y as u32, noise_offset));

    // Note: since this is pre-baked for various SPP, can run into
    // undersampling.
    let mut urand = Vec2::new(
        blue_noise_sampler(
            px.x,
            px.y,
            noise_offset as i32,
            0,
            ranking_tile_buf,
            scrambling_tile_buf,
            sobol_buf,
        ),
        blue_noise_sampler(
            px.x,
            px.y,
            noise_offset as i32,
            1,
            ranking_tile_buf,
            scrambling_tile_buf,
            sobol_buf,
        ),
    );

    urand.x *= 1.0 - SAMPLING_BIAS;

    let mut brdf_sample = specular_brdf.sample(wo, urand);

    // VNDF still returns a lot of invalid samples on rough surfaces at F0
    // angles!
    // TODO: move this to a separate sample preparation compute shader
    if USE_TEMPORAL_JITTER {
        let mut retry_i = 0;
        while retry_i < 4 && !brdf_sample.is_valid() {
            urand = Vec2::new(
                uint_to_u01_float(hash1_mut(&mut rng)),
                uint_to_u01_float(hash1_mut(&mut rng)),
            );
            urand.x *= 1.0 - SAMPLING_BIAS;

            brdf_sample = specular_brdf.sample(wo, urand);
            retry_i += 1;
        }
    }

    let cos_theta = (wo + brdf_sample.wi).normalize().z;

    if brdf_sample.is_valid() {
        let outgoing_ray = RayDesc::new(
            refl_ray_origin_ws,
            tangent_to_world * brdf_sample.wi,
            0.0,
            SKY_DIST,
        );

        unsafe { rng_out_tex.write(px, UVec4::splat(rng)) };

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

        let to_surface_area_measure = if RTR_APPROX_MEASURE_CONVERSION {
            1.0
        } else {
            let direction_vs = frame_constants.direction_world_to_view(outgoing_ray.direction);
            (brdf_sample.wi.z * result.hit_normal_vs.dot(-direction_vs)).abs()
        } / (result.hit_t * result.hit_t).max(1e-10);

        let hit_offset_ws = outgoing_ray.direction * result.hit_t;

        let brdf_lut =
            specular_energy_preservation(bindless_textures, sampler_lnc, &specular_brdf, wo.z);

        // When sampling the BRDF in a path tracer, a certain fraction of
        // samples taken will be invalid. In the specular filtering pipe we
        // force them all to be valid in order to get the most out of our
        // kernels. We also simply discard any rays going in the wrong
        // direction when reusing neighborhood samples, and renormalize,
        // whereas in a regular integration loop, we'd still count them.
        // Here we adjust the value back to what it would be if a fraction
        // was returned invalid.
        let pdf = if RTR_PDF_STORED_WITH_SURFACE_AREA_METRIC {
            to_surface_area_measure
        } else {
            1.0
        } * brdf_sample.pdf
            / brdf_lut.valid_sample_fraction;

        unsafe {
            out0_tex.write(
                px,
                result
                    .total_radiance
                    .extend(rtr_encode_cos_theta_for_fp16(cos_theta)),
            );
            out1_tex.write(px, hit_offset_ws.extend(pdf));
            out2_tex.write(px, result.hit_normal_vs.extend(0.0));
        }
    } else {
        unsafe {
            out0_tex.write(px, Vec4::new(1.0, 0.0, 1.0, 0.0));
            out1_tex.write(px, Vec4::ZERO);
        }
    }
}
