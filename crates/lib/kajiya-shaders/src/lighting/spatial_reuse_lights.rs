//! Shades every pixel with the triangle light samples of 8 neighboring
//! half-resolution pixels (`sample_lights`), weighting each by the
//! specular BRDF over its pdf converted to the projected solid angle
//! measure, and adds the result to the reflection image, so both are
//! filtered together by the reflection temporal filter.
//!
//! Ported from kajiya's `lighting/spatial_reuse_lights.hlsl` (Embark
//! Studios, MIT OR Apache-2.0), with `RENDER_INTO_RTR` on.
//!
//! Bindings: 0 gbuffer, 1 depth, 2-4 light samples (radiance, point +
//! pdf, normal), 5 half-res view normal, 6 half-res depth, 7 output
//! (read-write: the reflections), 8 [`SpatialResolveConstants`].

use crate::rtr::{OutTex, extent_of, gbuffer_from_texel, half_extent_of, in_bounds, load};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::math::{build_orthonormal_basis, get_uv_i, inverse_lerp, step};
use crate::shared::passes::rtr::SpatialResolveConstants;
use crate::shared::prelude::*;
use crate::shared::view_ray::ViewRayContext;
use crate::util::bindless::{BindlessTextures, layered_brdf_from_gbuffer_ndotv};
use crate::util::image::Tex2d;
use spirv_std::{Sampler, spirv};

const SHUFFLE_SUBPIXELS: bool = true;
const BORROW_SAMPLES: bool = true;
const USE_APPROXIMATE_SAMPLE_SHADOWING: bool = true;

/// See `RTR_NEIGHBOR_RAY_ORIGIN_CENTER_BIAS`.
const NEIGHBOR_RAY_ORIGIN_CENTER_BIAS: f32 = 0.5;

#[spirv(compute(threads(8, 8)))]
pub fn spatial_reuse_lights_cs(
    #[spirv(descriptor_set = 0, binding = 0)] gbuffer_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] hit0_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] hit1_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] hit2_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 5)] half_view_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 6)] half_depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 7)] output_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 8)] constants: &SpatialResolveConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_lnc: &Sampler,
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let output_tex_size = constants.output_tex_size;
    let extent = extent_of(output_tex_size);
    let half_extent = half_extent_of(output_tex_size);
    let px = px.truncate().as_ivec2();
    if !in_bounds(px, extent) {
        return;
    }

    let uv = get_uv_i(px, output_tex_size);
    let depth_texel: Vec4 = depth_tex.fetch(px);
    let depth = depth_texel.x;

    if depth == 0.0 {
        return;
    }

    let view_ray_context = ViewRayContext::from_uv_and_depth(uv, depth, frame_constants);

    let mut gbuffer = gbuffer_from_texel(gbuffer_tex.fetch(px)).unpack();

    // Clamp to fix moire on mirror-like surfaces
    gbuffer.roughness = gbuffer.roughness.max(3e-4);

    let world_to_tangent = build_orthonormal_basis(gbuffer.normal).transpose();
    let mut wo = world_to_tangent * -view_ray_context.ray_dir_ws().normalize();

    // Hack for shading normals facing away from the outgoing ray's
    // direction: flip the outgoing ray along the shading normal, so that the
    // reflection's curvature continues, albeit at a lower rate.
    if wo.z < 0.0 {
        wo.z *= -0.25;
        wo = wo.normalize();
    }

    let layered_brdf =
        layered_brdf_from_gbuffer_ndotv(bindless_textures, sampler_lnc, &gbuffer, wo.z);
    let specular_brdf = layered_brdf.specular_brdf;
    // TODO: integrate into the specular BRDF so it doesn't need explicit
    // handling everywhere
    let energy_preservation_mult = layered_brdf
        .energy_preservation
        .preintegrated_reflection_mult;

    // Index used to calculate a sample set disjoint for all four pixels in
    // the quad. Offsetting by frame index reduces small structured
    // artifacts.
    let px_idx_in_quad = ((((px.x & 1) | ((px.y & 1) * 2)) as u32)
        .wrapping_add(if SHUFFLE_SUBPIXELS { 1 } else { 0 } * frame_constants.frame_index))
        & 3;

    let sample_count: u32 = if BORROW_SAMPLES { 8 } else { 1 };
    let filter_idx: u32 = 3;

    let mut contrib_accum = Vec4::ZERO;

    let normal_vs = frame_constants.direction_world_to_view(gbuffer.normal);
    let ray_hit_vs = view_ray_context.ray_hit_vs();
    let subsample_offset = frame_constants.halfres_subsample_offset().as_ivec2();

    let mut sample_i = 0;
    while sample_i < sample_count {
        // TODO: precalculate temporal variants
        let offset = constants.spatial_resolve_offsets
            [((px_idx_in_quad * 16 + sample_i) + 64 * filter_idx) as usize];
        let sample_px = px / 2 + IVec2::new(offset.x, offset.y);
        let sample_depth = load(half_depth_tex, sample_px, half_extent).x;

        let packed0 = load(hit0_tex, sample_px, half_extent);

        if packed0.w != 0.0 && sample_depth != 0.0 {
            let sample_uv = get_uv_i(sample_px * 2 + subsample_offset, output_tex_size);

            let sample_ray_ctx =
                ViewRayContext::from_uv_and_depth(sample_uv, sample_depth, frame_constants);
            let sample_origin_vs = sample_ray_ctx.ray_hit_vs();

            let packed1 = load(hit1_tex, sample_px, half_extent);
            let mut neighbor_sampling_pdf = packed1.w;

            // Note: Not accurately normalized
            let sample_hit_normal_vs = load(hit2_tex, sample_px, half_extent).xyz();

            let center_to_hit_vs =
                packed1.xyz() - ray_hit_vs.lerp(sample_origin_vs, NEIGHBOR_RAY_ORIGIN_CENTER_BIAS);

            let wi = (world_to_tangent * frame_constants.direction_view_to_world(center_to_hit_vs))
                .normalize();
            let sample_normal_vs = load(half_view_normal_tex, sample_px, half_extent).xyz();

            // TODO: brdf-driven blend
            let mut rejection_bias =
                inverse_lerp(0.9, 0.999, normal_vs.dot(sample_normal_vs)).clamp(0.0, 1.0);
            rejection_bias *= (-10.0 * (depth / sample_depth - 1.0).abs()).exp2();

            {
                let surface_offset = sample_origin_vs - ray_hit_vs;
                let fraction_of_normal_direction_as_offset =
                    surface_offset.dot(normal_vs) / surface_offset.length();

                // Note: the `wi.z > 0` is needed to avoid excessive bias when
                // light samples are behind the normal plane, and would be
                // rejected by the bias, thus skewing sample counting.
                if USE_APPROXIMATE_SAMPLE_SHADOWING
                    && wi.z > 0.0
                    && wi.z * 0.2 < fraction_of_normal_direction_as_offset
                {
                    rejection_bias *= if sample_i == 0 { 1.0 } else { 0.0 };
                }
            }

            let spec = specular_brdf.evaluate(wo, wi);

            let center_to_hit_dist2 = center_to_hit_vs.dot(center_to_hit_vs);

            // Convert to projected solid angle
            let to_psa_metric = wi.z.max(0.0)
                * sample_hit_normal_vs
                    .dot(-center_to_hit_vs.normalize())
                    .max(0.0)
                / center_to_hit_dist2;
            neighbor_sampling_pdf /= to_psa_metric;

            // Note: should indeed be step(0, wi.z) since the cosine factor is
            // part of the measure conversion from area to projected solid
            // angle.
            let inv_pdf = if neighbor_sampling_pdf > 0.0 {
                1.0 / neighbor_sampling_pdf
            } else {
                0.0
            };
            let contrib_rgb =
                packed0.xyz() * spec.value * energy_preservation_mult * step(0.0, wi.z) * inv_pdf;
            let contrib_wt = rejection_bias;

            contrib_accum += contrib_rgb.extend(1.0) * contrib_wt;
        }
        sample_i += 1;
    }

    let contrib_norm_factor = contrib_accum.w.max(1e-8);
    let out_color = contrib_accum.xyz() / contrib_norm_factor;

    // kajiya's `RENDER_INTO_RTR`: add to the reflections.
    let prev: Vec4 = output_tex.read(px);
    unsafe { output_tex.write(px, (prev.xyz() + out_color).extend(prev.w)) };
}
