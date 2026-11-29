//! Resolves the half-resolution ReSTIR reflection samples at full
//! resolution: a ratio estimator over up to 8 neighbor reservoirs, picked
//! in a kernel projected along the specular lobe, with a "bent" pdf that
//! keeps the highlights from growing, normalized by the pre-integrated FG.
//! Also outputs the average ray length for the temporal filter.
//!
//! Ported from kajiya's `rtr/resolve.hlsl` (Embark Studios, MIT OR
//! Apache-2.0). kajiya's settings are `RTR_USE_RESTIR = 1`,
//! `CUT_CORNERS_IN_MATH = 1`, `RTR_APPROX_MEASURE_CONVERSION = 1` and
//! `RTR_PDF_STORED_WITH_SURFACE_AREA_METRIC = 0`; only that combination is
//! ported (the pure ratio estimator without ReSTIR and the exact measure
//! conversions are not), so the raw candidates other than the hit offset,
//! the half-resolution depth and the temporal history are not read.
//!
//! Bindings: 0 gbuffer, 1 depth, (2 candidate radiance, unused), 3
//! candidate hit offset, (4 candidate normal, 5 history, unused), 6
//! reprojection map, 7 half-res view normal, (8 half-res depth, unused), 9
//! ray length history, 10-14 ReSTIR outputs (irradiance, ray, reservoir,
//! ray origin, hit normal), 15 output, 16 ray length output, 17
//! [`SpatialResolveConstants`].

use super::{
    OutTex, UTex2d, extent_of, gbuffer_from_texel, half_extent_of, in_bounds, load, load_u,
    reservoir_payload_to_px,
};
use crate::shared::brdf::{SpecularBrdf, specular_dominant_direction};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::math::consts::{GOLDEN_ANGLE, M_PLASTIC, M_TAU};
use crate::shared::math::{
    build_orthonormal_basis, cs_to_uv, exponential_squish, exponential_unsquish, get_uv_i, reflect,
    smoothstep, step,
};
use crate::shared::passes::rtr::{
    RTR_NEIGHBOR_RAY_ORIGIN_CENTER_BIAS, RTR_RENDER_SCALED_BY_FG, RTR_RESTIR_MAX_PDF_CLAMP,
    RTR_ROUGHNESS_CLAMP, RTR_USE_HACK_TO_FIX_EDGE_HALOS, RTR_USE_TIGHTER_RAY_BIAS,
    RtrRestirRayOrigin, SpatialResolveConstants, rtr_decode_cos_theta_from_fp16,
};
use crate::shared::prelude::*;
use crate::shared::reservoir::Reservoir1spp;
use crate::shared::view_ray::ViewRayContext;
use crate::util::bindless::{
    BindlessTextures, layered_brdf_from_gbuffer_ndotv, specular_energy_preservation,
};
use crate::util::blue_noise::blue_noise_for_pixel;
use crate::util::image::Tex2d;
use spirv_std::{Sampler, spirv};

const SHUFFLE_SUBPIXELS: bool = true;
const BORROW_SAMPLES: bool = true;

const USE_APPROXIMATE_SAMPLE_SHADOWING: bool = true;

const MAX_SAMPLE_COUNT: u32 = 8;

/// Tangent vectors of the basis for specular filtering. Based on "Fast
/// Denoising with Self Stabilizing Recurrent Blurs" by Dmitry Zhdan.
///
/// Deviation: at roughness 1 (or a view along the normal) the dominant
/// direction is the normal, `n x reflected` vanishes and kajiya's basis
/// is NaN, which rejects every sample (black reflections on fully rough
/// surfaces); any tangent works for that isotropic kernel, so one of the
/// normal's orthonormal basis is used.
fn get_specular_filter_kernel_basis(v: Vec3, n: Vec3, roughness: f32, scale: f32) -> (Vec3, Vec3) {
    let dominant = specular_dominant_direction(n, v, roughness);
    let reflected = reflect(-dominant, n);

    let t1_unnorm = n.cross(reflected);
    let t1_dir = if t1_unnorm.length_squared() > 1e-12 {
        t1_unnorm.normalize()
    } else {
        build_orthonormal_basis(n).x_axis
    };
    let t1 = t1_dir * scale;
    let t2 = reflected.cross(t1);
    (t1, t2)
}

#[spirv(compute(threads(8, 8)))]
pub fn resolve_cs(
    #[spirv(descriptor_set = 0, binding = 0)] gbuffer_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] hit1_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 6)] reprojection_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 7)] half_view_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 9)] ray_len_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 10)] restir_irradiance_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 11)] restir_ray_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 12)] restir_reservoir_tex: &UTex2d,
    #[spirv(descriptor_set = 0, binding = 13)] restir_ray_orig_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 15)] output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 16)] ray_len_output_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 17)] constants: &SpatialResolveConstants,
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

    let half_px = px / 2;

    let uv = get_uv_i(px, output_tex_size);
    let depth_texel: Vec4 = depth_tex.fetch(px);
    let depth = depth_texel.x;

    if depth == 0.0 {
        unsafe { output_tex.write(px, Vec4::ZERO) };
        return;
    }

    let mut gbuffer = gbuffer_from_texel(gbuffer_tex.fetch(px)).unpack();

    let (view_ray_context, refl_ray_origin_ws) = if RTR_USE_TIGHTER_RAY_BIAS {
        let ctx = ViewRayContext::from_uv_and_biased_depth(uv, depth, frame_constants);
        let origin = ctx.biased_secondary_ray_origin_ws_with_normal(gbuffer.normal);
        (ctx, origin)
    } else {
        let ctx = ViewRayContext::from_uv_and_depth(uv, depth, frame_constants);
        let origin = ctx.biased_secondary_ray_origin_ws();
        (ctx, origin)
    };

    let refl_ray_origin_vs = frame_constants.position_world_to_view(refl_ray_origin_ws);

    // Clamp to fix moire on mirror-like surfaces
    gbuffer.roughness = gbuffer.roughness.max(RTR_ROUGHNESS_CLAMP);

    let world_to_tangent = build_orthonormal_basis(gbuffer.normal).transpose();
    let mut wo = world_to_tangent * -view_ray_context.ray_dir_ws().normalize();

    // Hack for shading normals facing away from the outgoing ray's
    // direction: flip the outgoing ray along the shading normal, so that the
    // reflection's curvature continues, albeit at a lower rate.
    if wo.z < 0.0 {
        wo.z *= -0.25;
        wo = wo.normalize();
    }

    let specular_brdf =
        layered_brdf_from_gbuffer_ndotv(bindless_textures, sampler_lnc, &gbuffer, wo.z)
            .specular_brdf;

    // Index used to calculate a sample set disjoint for all four pixels in
    // the quad. Offsetting by frame index reduces small structured
    // artifacts.
    let px_idx_in_quad = ((((px.x & 1) | ((px.y & 1) * 2)) as u32)
        .wrapping_add(if SHUFFLE_SUBPIXELS { 1 } else { 0 } * frame_constants.frame_index))
        & 3;

    let a2 = gbuffer.roughness * gbuffer.roughness;

    // Project lobe footprint onto the reflector, and find the desired
    // convolution size.
    let surf_to_hit_dist = load(hit1_tex, half_px, half_extent).xyz().length();
    let eye_to_surf_dist = refl_ray_origin_vs.length();

    // Needed to account for perspective distortion to keep the kernel
    // constant near screen boundaries at high FOV.
    let eye_ray_z_scale = -view_ray_context.ray_dir_vs().z;

    let reprojection_params: Vec4 = reprojection_tex.fetch(px);

    let ray_squish_scale = 16.0 / eye_to_surf_dist.max(1e-5);
    let ray_len_history: Vec4 =
        ray_len_history_tex.sample_by_lod(*sampler_lnc, uv + reprojection_params.xy(), 0.0);
    let squished_history = exponential_squish(ray_len_history.y, ray_squish_scale);
    let ray_len_avg = exponential_unsquish(
        squished_history
            + (exponential_squish(surf_to_hit_dist, ray_squish_scale) - squished_history) * 0.1,
        ray_squish_scale,
    );

    let sample_count = if BORROW_SAMPLES { MAX_SAMPLE_COUNT } else { 1 };

    let mut contrib_accum = Vec4::ZERO;
    let mut ray_len_accum = 0.0;

    let normal_vs = frame_constants.direction_world_to_view(gbuffer.normal);
    let clip_to_view_11 = frame_constants.view_constants.clip_to_view.y_axis.y;

    // The footprint of our kernel increases with roughness, and scales with
    // distance. The latter is a simple relationship of distance to camera
    // and distance to hit point, and for the roughness factor we can bound
    // a cone.
    //
    // According to 4-9-3-DistanceBasedRoughnessLobeBounding.nb in "Moving
    // Frostbite to PBR" by Seb and Charles, the cutoff angle tangent should
    // be `sqrt(energy_frac / (1.0 - energy_frac)) * roughness`. That doesn't
    // work however, resulting in a kernel which grows too slowly with
    // increasing roughness (related to the cone being derived for the NDF
    // which exists in half-angle space?). What does work is a square root
    // relationship (constants arbitrary).
    //
    // TODO: consider a pre-pass which analyzes the local neighborhood of
    // every pixel, finding an optimal radius for it, based on which samples
    // will actually be useful.
    let tan_theta = gbuffer.roughness.sqrt() * 0.25;

    let mut kernel_size_ws;
    {
        // Clamp the ray length used in kernel size calculations, so we don't
        // end up with tiny kernels in corners. In the presence of fireflies
        // (e.g. from reflected spec), that would result in small circles
        // appearing as reflections.
        let clamped_ray_len_avg = ray_len_avg.max(
            eye_to_surf_dist / eye_ray_z_scale * clip_to_view_11 * 0.2
                // Keep contacts sharp
                * smoothstep(0.0, 0.05 * eye_to_surf_dist, ray_len_avg),
        );

        let kernel_size_vs = clamped_ray_len_avg / (clamped_ray_len_avg + eye_to_surf_dist);
        kernel_size_ws = kernel_size_vs * eye_to_surf_dist * eye_ray_z_scale;
        kernel_size_ws *= tan_theta;
    }

    {
        let scale_factor = eye_to_surf_dist * eye_ray_z_scale * clip_to_view_11;

        // Clamp the kernel size so we don't sample the same point, but also
        // don't thrash all the caches.
        kernel_size_ws = kernel_size_ws.min(0.1 * scale_factor);
        kernel_size_ws = kernel_size_ws.max(output_tex_size.w * 4.0 * scale_factor);
    }

    let (kernel_t1, kernel_t2) = get_specular_filter_kernel_basis(
        -view_ray_context.ray_dir_ws().normalize(),
        gbuffer.normal,
        gbuffer.roughness,
        kernel_size_ws,
    );

    // Offset to avoid correlation with ray generation
    let blue = blue_noise_for_pixel(
        bindless_textures,
        (half_px + IVec2::splat(16)).as_uvec2(),
        frame_constants.frame_index,
    );

    // Feeds into the `pow` to remap sample index to radius. At 0.5 (sqrt),
    // it's disk sampling, with higher values becoming conical.
    const KERNEL_SHARPNESS: f32 = 0.666;
    let radius_sample_mult = 1.0 / (MAX_SAMPLE_COUNT as f32).powf(KERNEL_SHARPNESS);

    // Way faster than using the blue noise, seems to look the same.
    let ang_offset = (frame_constants.frame_index.wrapping_mul(59) % 128) as f32 * M_PLASTIC;

    // Instead of directly increasing the sampling radius, we'll do something
    // adaptive. If a sample gets rejected, we only increase the radius of
    // the next sample by a fraction of what we would do otherwise. This
    // keeps the radius from expanding too quickly on small or thin elements,
    // slightly reducing their noise.
    const RADIUS_INC_ON_FAIL: f32 = 0.25;

    // We skip the first center sample initially, and then evaluate it last,
    // using information that we gather along the way to decide how to
    // sample the center. (The increment of kajiya's `for` runs at the top
    // of the loop here, so `continue` keeps it.)
    let mut sample_radius_accum = 1.0 - RADIUS_INC_ON_FAIL;

    let mut next_sample_i = 1;
    while next_sample_i <= sample_count {
        let sample_i = next_sample_i;
        next_sample_i += 1;
        sample_radius_accum += RADIUS_INC_ON_FAIL;

        let is_center_sample = sample_i == sample_count;

        let sample_px;
        {
            let ang = (sample_i as f32 + ang_offset) * GOLDEN_ANGLE
                + (px_idx_in_quad as f32 / 4.0) * M_TAU;
            let mut sample_i_with_jitter = sample_radius_accum;

            // If we've arrived at the central sample, and haven't found
            // satisfactory contributions yet, load the candidate directly
            // from `half_px`. Otherwise jitter the location to avoid
            // half-pixel artifacts. This additional check reduces
            // undersampling on thin shiny surfaces, which otherwise causes
            // them to appear black.
            if is_center_sample {
                let offset_center_pixel = contrib_accum.w > 1e-8;

                sample_i_with_jitter = if offset_center_pixel { blue.y } else { 0.0 };
            } else {
                sample_i_with_jitter += blue.y;
            }

            let radius = if BORROW_SAMPLES {
                sample_i_with_jitter.powf(KERNEL_SHARPNESS) * radius_sample_mult
            } else {
                0.0
            };

            let offset_ws = (ang.cos() * kernel_t1 + ang.sin() * kernel_t2) * radius;
            let sample_ws = refl_ray_origin_ws + offset_ws;
            let sample_cs = frame_constants.position_world_to_sample(sample_ws);
            let sample_uv = cs_to_uv(sample_cs.xy());

            sample_px = (sample_uv * output_tex_size.xy() / 2.0).floor().as_ivec2();
        }

        let mut rejection_bias = 1.0;

        let sample_normal_vs = load(half_view_normal_tex, sample_px, half_extent).xyz();

        // The bent BRDF we're using for smooth surfaces needs NdotL
        // adjustment; only with the exact measure conversion, which is off.
        let bent_pdf_ndotl_fix = 1.0;

        // Mult for the bent pdf
        let mut pdf0_mult = 1.0;

        // Mult for the real pdf
        let mut pdf1_mult = 1.0;

        let reservoir_raw = load_u(restir_reservoir_tex, sample_px, half_extent).xy();
        let r = Reservoir1spp::from_raw(reservoir_raw);
        let spx = reservoir_payload_to_px(r.payload);

        let sample_origin =
            RtrRestirRayOrigin::from_raw(load(restir_ray_orig_tex, spx, half_extent));

        let sample_origin_ws =
            sample_origin.ray_origin_eye_offset_ws + frame_constants.eye_position();
        let sample_roughness = sample_origin.roughness;

        if
        // Reject invalid, e.g. on sky.
        reservoir_raw.x == 0
            // Reject samples with much lower roughness
            // TODO: find why this is necessary; without it, smooth surfaces
            // surrounded by rough surfaces can get darkened. Looks like the
            // bent lobe PDF calculation might be at fault.
            || sample_roughness > gbuffer.roughness * 2.0
        {
            continue;
        }

        let restir_ray = load(restir_ray_tex, spx, half_extent);
        let restir_irradiance = load(restir_irradiance_tex, spx, half_extent);
        let sample_hit_ws = restir_ray.xyz() + sample_origin_ws;
        let sample_origin_vs = frame_constants.position_world_to_view(sample_origin_ws);

        let sample_radiance = restir_irradiance.xyz();
        let sample_ray_pdf = restir_ray.w;
        let neighbor_sampling_pdf = 1.0 / r.w;
        let sample_hit_vs = frame_constants.position_world_to_view(sample_hit_ws);
        let center_to_hit_vs = sample_hit_vs
            - refl_ray_origin_vs.lerp(sample_origin_vs, RTR_NEIGHBOR_RAY_ORIGIN_CENTER_BIAS);
        let sample_cos_theta = rtr_decode_cos_theta_from_fp16(restir_irradiance.w);

        // Perform measure conversion

        let center_to_hit_dist = center_to_hit_vs.length();
        let sample_to_hit_dist = (sample_hit_ws - sample_origin_ws).length();

        if RTR_USE_HACK_TO_FIX_EDGE_HALOS {
            // Looks almost correct without this entire term, but then at
            // certain roughness levels, there's a bit of a halo followed by a
            // darker line in corners. kajiya's author suspects the math is
            // off somewhere and this term cancels it out. Everything is fine
            // if `RTR_NEIGHBOR_RAY_ORIGIN_CENTER_BIAS` is 1.0, and none of
            // this is needed then, but that has its own issues.
            let bias = 1.0
                + (RTR_NEIGHBOR_RAY_ORIGIN_CENTER_BIAS - 1.0)
                    // eyeballed
                    * (0.4 * (3.0 * gbuffer.roughness.sqrt()).min(1.0));
            // At low roughness pretend we're directly using neighbor
            // positions for hits.
            let center_to_hit_dist_hack =
                (sample_hit_vs - refl_ray_origin_vs.lerp(sample_origin_vs, bias)).length();
            pdf0_mult *= (center_to_hit_dist_hack / sample_to_hit_dist)
                .powf(2.0)
                .max(1e-5);
            pdf1_mult *= (center_to_hit_dist / sample_to_hit_dist).powf(2.0).max(1.0);
        }

        let neighbor_sampling_pdf = if RTR_USE_HACK_TO_FIX_EDGE_HALOS {
            neighbor_sampling_pdf
        } else {
            // TODO: should not be clamped, but clamping reduces some
            // excessive hotness in corners on smooth surfaces, which is a
            // good trade of the slight darkening this causes.
            neighbor_sampling_pdf * (center_to_hit_dist / sample_to_hit_dist).powf(2.0).max(1.0)
        };

        let wi = (world_to_tangent * frame_constants.direction_view_to_world(center_to_hit_vs))
            .normalize();

        if wi.z < 1e-5 {
            continue;
        }

        // Hard cutoff below a pretty wide angle, to prevent contributions
        // from widely different samples than the center.
        rejection_bias *= if normal_vs.dot(sample_normal_vs) > 0.7 {
            1.0
        } else {
            0.0
        };

        // Depth-based rejection
        {
            let depth_diff =
                (refl_ray_origin_vs.z - sample_origin_vs.z).abs() / kernel_size_ws.max(1e-10);
            rejection_bias *= (-normal_vs.z.max(0.3) * depth_diff * depth_diff).exp2();
        }

        let surface_offset = sample_origin_vs - refl_ray_origin_vs;
        if USE_APPROXIMATE_SAMPLE_SHADOWING
            && center_to_hit_vs.dot(normal_vs) * 0.2 / center_to_hit_vs.length()
                < surface_offset.dot(normal_vs) / surface_offset.length()
        {
            rejection_bias *= if is_center_sample { 1.0 } else { 0.0 };
        }

        let spec = specular_brdf.evaluate(wo, wi);

        // The FG weight is included in the radiance accumulator, so should
        // not be in the ratio estimator weight.
        let spec_weight = spec.pdf * step(0.0, wi.z);

        let cos_theta = (wo + wi).normalize().z;

        // Only allow the theta to be increased by a certain amount from what
        // it should be. This prevents the specular highlight from growing
        // too much in size, especially on tiny geometric features that
        // barely catch the light.
        let bent_cos_theta = sample_cos_theta.min(cos_theta * 1.25);

        let sample_ray_ndf = SpecularBrdf::ggx_ndf(a2, bent_cos_theta);
        let center_ndf = SpecularBrdf::ggx_ndf(a2, cos_theta);

        let bent_sample_pdf = spec.pdf * sample_ray_ndf / center_ndf;

        // Blend towards using the real spec pdf at high roughness. Otherwise
        // the ratio estimator combined with bent sample rays results in too
        // much brightness in corners/cracks. At low roughness this can
        // result in noise in the FG estimate, causing darkening.
        let pdf_lerp_t = smoothstep(0.4, 0.7, gbuffer.roughness.sqrt())
            * smoothstep(0.0, 0.1, ray_len_avg / eye_to_surf_dist);

        // Pseudo MIS. Weigh down samples which claim to be high pdf if we
        // could have sampled them with a lower pdf. This helps rough
        // reflections surrounded by almost-mirrors. The rays sampled from
        // the mirrors will have high pdf values, and skew the integration,
        // creating halos around themselves on the rough objects. This is
        // similar in formulation to actual MIS; where we're lying is in
        // claiming that the central pixel generates samples, while it does
        // not. The error from this seems to be making detail in roughness
        // map hotter, which is not a terrible thing given that it's also
        // usually dimmed down by temporal filters.
        let mis_weight = (spec.pdf / (sample_ray_pdf + spec.pdf)).max(1e-4);

        // kajiya's two-entry `pdfs` array, unrolled: the bent pdf, then the
        // real one. `contrib_wt` keeps the last value for the ray length.
        {
            let pdf = bent_sample_pdf.min(RTR_RESTIR_MAX_PDF_CLAMP) * bent_pdf_ndotl_fix;
            let neighbor_pdf = neighbor_sampling_pdf * pdf0_mult;
            let pdf_influence = 1.0 - pdf_lerp_t;
            let contrib_wt = rejection_bias * mis_weight * (spec_weight / pdf).max(1e-10);
            contrib_accum += (sample_radiance * pdf / neighbor_pdf * spec.value_over_pdf)
                .extend(1.0)
                * contrib_wt
                * pdf_influence;
        }
        let contrib_wt;
        {
            let pdf = spec.pdf.min(RTR_RESTIR_MAX_PDF_CLAMP);
            let neighbor_pdf = neighbor_sampling_pdf * pdf1_mult;
            let pdf_influence = pdf_lerp_t;
            contrib_wt = rejection_bias * mis_weight * (spec_weight / pdf).max(1e-10);
            contrib_accum += (sample_radiance * pdf / neighbor_pdf * spec.value_over_pdf)
                .extend(1.0)
                * contrib_wt
                * pdf_influence;
        }

        // Aggressively bias towards closer hits
        ray_len_accum += exponential_squish(surf_to_hit_dist, ray_squish_scale) * contrib_wt;
        sample_radius_accum += 1.0 - RADIUS_INC_ON_FAIL;
    }

    // Note: When the borrow sample count is low (or 1), normalizing here
    // introduces a heavy bias, as it disregards the PDFs with which samples
    // have been taken.

    // Note: do not include the clamp range from `rejection_bias`
    let contrib_norm_factor = contrib_accum.w.max(1e-14);

    let mut out_color = contrib_accum.xyz() / contrib_norm_factor;
    ray_len_accum /= contrib_norm_factor;

    let brdf_lut =
        specular_energy_preservation(bindless_textures, sampler_lnc, &specular_brdf, wo.z);

    if !RTR_RENDER_SCALED_BY_FG {
        out_color /= brdf_lut.preintegrated_reflection;
    }

    // The invalid samples are in reality multi-scatter events, and here we
    // adjust for that. Note that while the `valid_sample_fraction` is a
    // grayscale multiplier, this is chromatic, and will cause an increase in
    // saturation on conductors.
    out_color *= brdf_lut.preintegrated_reflection_mult;

    ray_len_accum = exponential_unsquish(ray_len_accum, ray_squish_scale);

    unsafe {
        output_tex.write(px, out_color.extend(0.0));
        ray_len_output_tex.write(px, Vec4::new(ray_len_accum, ray_len_avg, 0.0, 0.0));
    }
}
