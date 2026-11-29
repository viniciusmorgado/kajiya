//! ReSTIR temporal (and, at low sample counts, spatial) reuse of the
//! reflection samples: streams this frame's candidate and reprojected
//! reservoirs of the previous frame through a 1-sample reservoir, and
//! writes the selected sample (radiance, ray origin, hit, pdf, hit normal,
//! RNG seed) with its reservoir.
//!
//! Ported from kajiya's `rtr/rtr_restir_temporal.hlsl` (Embark Studios, MIT
//! OR Apache-2.0). kajiya evaluates a `LayeredBrdf` here whose result is
//! unused (its use is commented out); it is dropped, together with the FG
//! LUT binding it needed. `USE_DISTANCE_BASED_M_CLAMP` is off in kajiya
//! and not ported.
//!
//! Bindings: 0 gbuffer, 1 half-res view normal, 2 depth, 3-5 candidates
//! (radiance + cos theta, hit offset + pdf, hit normal), 6 irradiance
//! history, 7 ray origin history, 8 ray history, 9 RNG history, 10
//! reservoir history, 11 reprojection map, 12 hit normal history, 13-18
//! outputs (irradiance, ray origin, ray, RNG (read-write), hit normal,
//! reservoir), 19 [`ExtentConstants`] (the G-buffer size).

use super::{
    OutTex, SKY_DIST, UOutTex, UTex2d, extent_of, gbuffer_from_texel, half_extent_of, hi_px_of,
    in_bounds, load, load_u, reservoir_payload_to_px,
};
use crate::shared::brdf::SpecularBrdf;
use crate::shared::color::luminance;
use crate::shared::frame_constants::{FrameConstants, HI_PX_SUBPIXELS};
use crate::shared::hash::hash3;
use crate::shared::math::consts::{GOLDEN_ANGLE, M_TAU};
use crate::shared::math::{get_uv_i, smoothstep, step};
use crate::shared::passes::common::ExtentConstants;
use crate::shared::passes::rtr::{
    RTR_RESTIR_MAX_PDF_CLAMP, RTR_RESTIR_TEMPORAL_M_CLAMP, RTR_ROUGHNESS_CLAMP,
    RTR_USE_TIGHTER_RAY_BIAS, RtrRestirRayOrigin, rtr_decode_cos_theta_from_fp16,
    rtr_encode_cos_theta_for_fp16,
};
use crate::shared::prelude::*;
use crate::shared::reservoir::{Reservoir1spp, Reservoir1sppStreamState};
use crate::shared::view_ray::ViewRayContext;
use crate::util::image::Tex2d;
use spirv_std::spirv;

const RESTIR_RESERVOIR_W_CLAMP: f32 = 1e20;
const RTR_RESTIR_BRDF_SAMPLING: bool = true;
const USE_SPATIAL_TAPS_AT_LOW_M: bool = true;
const USE_RESAMPLING: bool = true;

/// Reject where the ray origin moves a lot.
const USE_TRANSLATIONAL_CLAMP: bool = true;

/// Fixes up some ellipses near contacts.
const USE_JACOBIAN_BASED_REJECTION: bool = true;

const USE_REPROJECTION_SEARCH: bool = true;

struct TraceResult {
    out_value: Vec3,
    hit_normal_ws: Vec3,
    hit_vs: Vec3,
    pdf: f32,
    cos_theta: f32,
}

fn decode_hit_normal_and_dot(val: Vec4) -> Vec4 {
    (val.xyz() * 2.0 - Vec3::ONE).extend(val.w)
}

fn encode_hit_normal_and_dot(val: Vec4) -> Vec4 {
    (val.xyz() * 0.5 + Vec3::splat(0.5)).extend(val.w)
}

/// Sometimes the best reprojection of the point-sampled reservoir data is
/// not exactly at the pixel we're looking at. We need to inspect a tiny
/// neighborhood around the point. This helps with shimmering edges, but
/// also upon movement, since we can't linearly sample the reservoir data.
fn find_best_reprojection_in_neighborhood(
    ray_orig_history_tex: &Tex2d,
    half_extent: IVec2,
    frame_constants: &FrameConstants,
    gbuffer_tex_size: Vec4,
    base_px: Vec2,
    best_px: &mut IVec2,
    refl_ray_origin_ws: Vec3,
    wide: bool,
) {
    let mut best_dist = 1e10;

    let clip_to_view = &frame_constants.view_constants.clip_to_view;
    let clip_scale = Vec2::new(clip_to_view.x_axis.x, clip_to_view.y_axis.y);
    let offset_scale = Vec2::new(1.0, -1.0) * -2.0 * clip_scale * gbuffer_tex_size.zw();

    let look_direction = frame_constants.direction_view_to_world(Vec3::NEG_Z);

    let mut refl_ray_origin_ws = refl_ray_origin_ws;
    {
        let z_offset = look_direction.dot(refl_ray_origin_ws - frame_constants.eye_position());

        // Subtract the subsample XY offset from the comparison position.
        // This will prevent the search from constantly re-shuffling pixels
        // due to the sub-sample jitters.
        refl_ray_origin_ws += frame_constants.direction_view_to_world(
            (frame_constants.halfres_subsample_offset().as_vec2() * offset_scale * z_offset)
                .extend(0.0),
        );
    }

    let start_coord = if wide { -1 } else { 0 };
    let mut y = start_coord;
    while y <= 1 {
        let mut x = start_coord;
        while x <= 1 {
            let spx = (base_px + Vec2::new(x as f32, y as f32)).floor().as_ivec2();

            let ray_orig =
                RtrRestirRayOrigin::from_raw(load(ray_orig_history_tex, spx, half_extent));
            let mut orig = ray_orig.ray_origin_eye_offset_ws + frame_constants.prev_eye_position();
            let orig_jitter = HI_PX_SUBPIXELS[ray_orig.frame_index_mod4 as usize];

            {
                let z_offset = look_direction.dot(orig);

                // Similarly subtract the subsample XY offset that the ray
                // was traced with.
                orig += frame_constants.direction_view_to_world(
                    (orig_jitter.as_vec2() * offset_scale * z_offset).extend(0.0),
                );
            }

            let d = (orig - refl_ray_origin_ws).length();

            if d < best_dist {
                best_dist = d;
                *best_px = spx;
            }
            x += 1;
        }
        y += 1;
    }
}

#[spirv(compute(threads(8, 8)))]
pub fn rtr_restir_temporal_cs(
    #[spirv(descriptor_set = 0, binding = 0)] gbuffer_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] half_view_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] candidate0_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] candidate1_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 5)] candidate2_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 6)] irradiance_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 7)] ray_orig_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 8)] ray_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 9)] rng_history_tex: &UTex2d,
    #[spirv(descriptor_set = 0, binding = 10)] reservoir_history_tex: &UTex2d,
    #[spirv(descriptor_set = 0, binding = 11)] reprojection_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 12)] hit_normal_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 13)] irradiance_out_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 14)] ray_orig_output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 15)] ray_output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 16)] rng_output_tex: &UOutTex,
    #[spirv(descriptor_set = 0, binding = 17)] hit_normal_output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 18)] reservoir_out_tex: &UOutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 19)] constants: &ExtentConstants,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let gbuffer_tex_size = constants.output_tex_size;
    let full_extent = extent_of(gbuffer_tex_size);
    let half_extent = half_extent_of(gbuffer_tex_size);
    let px = px.truncate().as_ivec2();
    if !in_bounds(px, half_extent) {
        return;
    }

    let hi_px_offset = frame_constants.halfres_subsample_offset();
    let hi_px = hi_px_of(px, hi_px_offset, full_extent);

    let depth_texel: Vec4 = depth_tex.fetch(hi_px);
    let depth = depth_texel.x;

    if depth == 0.0 {
        unsafe {
            irradiance_out_tex.write(px, Vec4::new(0.0, 0.0, 0.0, -SKY_DIST));
            hit_normal_output_tex.write(px, Vec4::ZERO);
            reservoir_out_tex.write(px, UVec4::ZERO);
        }
        return;
    }

    let uv = get_uv_i(hi_px, gbuffer_tex_size);
    let normal_vs = load(half_view_normal_tex, px, half_extent).xyz();
    let normal_ws = frame_constants.direction_view_to_world(normal_vs);

    let mut local_normal_flatness = 1.0;
    {
        let k = 1;
        let mut y = -k;
        while y <= k {
            let mut x = -k;
            while x <= k {
                let sn_vs = load(half_view_normal_tex, px + IVec2::new(x, y), half_extent).xyz();
                local_normal_flatness *= normal_vs.dot(sn_vs).clamp(0.0, 1.0);
                x += 1;
            }
            y += 1;
        }
    }

    let mut reprojection_neighborhood_stability = 1.0;
    {
        let mut y = 0;
        while y <= 1 {
            let mut x = 0;
            while x <= 1 {
                let r = load(reprojection_tex, px * 2 + IVec2::new(x, y), full_extent).z;
                reprojection_neighborhood_stability *= r;
                x += 1;
            }
            y += 1;
        }
    }

    let (view_ray_context, refl_ray_origin_ws) = if RTR_USE_TIGHTER_RAY_BIAS {
        let ctx = ViewRayContext::from_uv_and_biased_depth(uv, depth, frame_constants);
        let origin = ctx.biased_secondary_ray_origin_ws_with_normal(normal_ws);
        (ctx, origin)
    } else {
        let ctx = ViewRayContext::from_uv_and_depth(uv, depth, frame_constants);
        let origin = ctx.biased_secondary_ray_origin_ws();
        (ctx, origin)
    };

    let refl_ray_origin_vs = frame_constants.position_world_to_view(refl_ray_origin_ws);

    let mut outgoing_dir = Vec3::Z;

    let mut rng = hash3(UVec3::new(
        px.x as u32,
        px.y as u32,
        frame_constants.frame_index,
    ));
    let gbuffer = gbuffer_from_texel(gbuffer_tex.fetch(hi_px)).unpack();
    let clamped_roughness = gbuffer.roughness.max(RTR_ROUGHNESS_CLAMP);
    let a2 = clamped_roughness * clamped_roughness;

    let mut pdf_sel = 0.0;
    let mut cos_theta = 0.0;
    let mut irradiance_sel = Vec3::ZERO;
    let mut ray_orig_sel = Vec4::ZERO;
    let mut ray_hit_sel_ws = Vec3::ONE;
    let mut hit_normal_sel = Vec3::ONE;
    let mut rng_sel = rng_output_tex.read(px).x;

    let mut stream_state = Reservoir1sppStreamState::create();
    let mut reservoir = Reservoir1spp::create();
    let reservoir_payload = (px.x as u32) | ((px.y as u32) << 16);

    reservoir.payload = reservoir_payload;

    {
        let hit0: Vec4 = candidate0_tex.fetch(px);
        let hit1: Vec4 = candidate1_tex.fetch(px);
        let hit2: Vec4 = candidate2_tex.fetch(px);

        let result = TraceResult {
            out_value: hit0.xyz(),
            pdf: hit1.w.min(RTR_RESTIR_MAX_PDF_CLAMP),
            cos_theta: rtr_decode_cos_theta_from_fp16(hit0.w),
            hit_vs: hit1.xyz(),
            hit_normal_ws: frame_constants.direction_view_to_world(hit2.xyz()),
        };

        if result.pdf > 0.0 {
            outgoing_dir = result.hit_vs.normalize();

            let mut p_q = luminance(result.out_value).max(1e-3) * result.pdf;
            if !RTR_RESTIR_BRDF_SAMPLING {
                p_q *= outgoing_dir.dot(normal_ws).max(0.0);
            }

            let inv_pdf_q = 1.0 / result.pdf;

            pdf_sel = result.pdf;
            cos_theta = result.cos_theta;

            irradiance_sel = result.out_value;

            // Note: needs patching up by the eye pos later.
            let ray_orig = RtrRestirRayOrigin {
                ray_origin_eye_offset_ws: refl_ray_origin_ws,
                roughness: gbuffer.roughness,
                frame_index_mod4: frame_constants.frame_index & 3,
            };

            ray_orig_sel = ray_orig.to_raw();

            ray_hit_sel_ws = result.hit_vs + refl_ray_origin_ws;

            hit_normal_sel = result.hit_normal_ws;

            if p_q * inv_pdf_q > 0.0 {
                reservoir.init_with_stream(p_q, inv_pdf_q, &mut stream_state, reservoir_payload);
            }
        }
    }

    let center_reproj = load(reprojection_tex, hi_px, full_extent);

    if USE_RESAMPLING {
        let ang_offset =
            ((frame_constants.frame_index.wrapping_add(7)).wrapping_mul(11) % 32) as f32 * M_TAU;

        let sample_count = if USE_SPATIAL_TAPS_AT_LOW_M && center_reproj.z < 1.0 {
            5
        } else {
            1
        };

        let mut next_sample_i: u32 = 0;
        while next_sample_i < sample_count && stream_state.m_sum < RTR_RESTIR_TEMPORAL_M_CLAMP {
            let sample_i = next_sample_i;
            next_sample_i += 1;

            let ang = (sample_i as f32 + ang_offset) * GOLDEN_ANGLE;
            // TODO: keep high in noisy situations
            let rpx_offset_radius = ((sample_i
                .wrapping_sub(1)
                .wrapping_add(frame_constants.frame_index)
                & 3) as f32
                + 1.0)
                .sqrt()
                * (8.0 - stream_state.m_sum).clamp(1.0, 7.0);
            let reservoir_px_offset_base = Vec2::new(ang.cos(), ang.sin()) * rpx_offset_radius;

            let rpx_offset = if sample_i == 0 {
                IVec2::ZERO
            } else {
                reservoir_px_offset_base.as_ivec2()
            };

            let reproj = load(reprojection_tex, hi_px + rpx_offset * 2, full_extent);

            // Can't use linear interpolation.

            let reproj_px;
            {
                let base_px = px.as_vec2() + gbuffer_tex_size.xy() * reproj.xy() / 2.0;
                let mut best_px = (base_px + Vec2::splat(0.5)).floor().as_ivec2();

                if USE_REPROJECTION_SEARCH {
                    let moving = (gbuffer_tex_size.x * reproj.x).abs() > 0.1
                        || (gbuffer_tex_size.y * reproj.y).abs() > 0.1;

                    if reprojection_neighborhood_stability >= 1.0 {
                        // If the neighborhood is stable, we can do a tiny
                        // search to find a reprojection that has the best
                        // chance of keeping reservoirs alive. Only bother if
                        // there's any motion. If we do this when there's no
                        // motion, we may end up creating too much
                        // correlation between pixels by shuffling them
                        // around.
                        if moving {
                            find_best_reprojection_in_neighborhood(
                                ray_orig_history_tex,
                                half_extent,
                                frame_constants,
                                gbuffer_tex_size,
                                base_px,
                                &mut best_px,
                                refl_ray_origin_ws,
                                false,
                            );
                        }
                    } else {
                        // The neighborhood is not stable. Shimmering or
                        // moving edges. Do a more aggressive search.
                        find_best_reprojection_in_neighborhood(
                            ray_orig_history_tex,
                            half_extent,
                            frame_constants,
                            gbuffer_tex_size,
                            base_px,
                            &mut best_px,
                            refl_ray_origin_ws,
                            true,
                        );
                    }
                }

                reproj_px = best_px;
            }

            let rpx = reproj_px + rpx_offset;

            let mut r =
                Reservoir1spp::from_raw(load_u(reservoir_history_tex, rpx, half_extent).xy());
            let spx = reservoir_payload_to_px(r.payload);

            let prev_ray_orig_and_roughness = load(ray_orig_history_tex, spx, half_extent)
                + frame_constants.prev_eye_position().extend(0.0);

            // Reject disocclusions
            if (refl_ray_origin_ws - prev_ray_orig_and_roughness.xyz()).length_squared()
                > 0.05 * refl_ray_origin_vs.z * refl_ray_origin_vs.z
            {
                continue;
            }

            let prev_irrad_and_cos_theta = load(irradiance_history_tex, spx, half_extent)
                * Vec3::splat(frame_constants.pre_exposure_delta).extend(1.0);

            let prev_irrad = prev_irrad_and_cos_theta.xyz();
            let prev_cos_theta = rtr_decode_cos_theta_from_fp16(prev_irrad_and_cos_theta.w);

            let sample_hit_ws_and_pdf_packed = load(ray_history_tex, spx, half_extent);
            let prev_pdf = sample_hit_ws_and_pdf_packed.w;

            let sample_hit_ws =
                sample_hit_ws_and_pdf_packed.xyz() + prev_ray_orig_and_roughness.xyz();
            let prev_dist = sample_hit_ws_and_pdf_packed.xyz().length();

            // Note: needs `spx` since `hit_normal_history_tex` is not
            // reprojected.
            let sample_hit_normal_ws_dot =
                decode_hit_normal_and_dot(load(hit_normal_history_tex, spx, half_extent));

            let dir_to_sample_hit_unnorm = sample_hit_ws - refl_ray_origin_ws;
            let dist_to_sample_hit = dir_to_sample_hit_unnorm.length();
            let dir_to_sample_hit = dir_to_sample_hit_unnorm.normalize();

            // From the ReSTIR paper: with temporal reuse, the number of
            // candidates M contributing to the pixel can in theory grow
            // unbounded, as each frame always combines its reservoir with
            // the previous frame's. This causes (potentially stale) temporal
            // samples to be weighted disproportionately high during
            // resampling. To fix this, we simply clamp the previous frame's
            // M to at most 20x of the current frame's reservoir's M.
            r.m = r.m.min(RTR_RESTIR_TEMPORAL_M_CLAMP);

            if USE_TRANSLATIONAL_CLAMP {
                // TODO: take object motion into account too
                let current_wo =
                    (view_ray_context.ray_hit_ws() - frame_constants.eye_position()).normalize();
                let prev_wo = (view_ray_context.ray_hit_ws() - frame_constants.prev_eye_position())
                    .normalize();

                let wo_dot = current_wo.dot(prev_wo).clamp(0.0, 1.0);

                let wo_similarity = SpecularBrdf::ggx_ndf_0_1(a2.max(3e-5), wo_dot)
                    .clamp(0.0, 1.0)
                    .powf(64.0);

                let mut mult = wo_similarity
                    + (1.0 - wo_similarity) * smoothstep(0.05, 0.5, gbuffer.roughness.sqrt());

                // Don't bother if the surface is bumpy. The lag is hard to
                // see then, and we'd just end up introducing aliasing on
                // small features.
                mult = 1.0 + (mult - 1.0) * local_normal_flatness;

                r.m *= mult;
            }

            let mut p_q = luminance(prev_irrad).max(1e-3);
            if !RTR_RESTIR_BRDF_SAMPLING {
                p_q *= dir_to_sample_hit.dot(normal_ws).max(0.0);
            } else {
                p_q *= step(0.0, dir_to_sample_hit.dot(normal_ws));
            }
            p_q *= prev_pdf;

            let visibility = 1.0;
            let mut jacobian = 1.0;

            // Note: needed for sample 0 due to temporal jitter.
            {
                // Distance falloff. Needed to avoid leaks.
                jacobian *= (prev_dist / dist_to_sample_hit).clamp(1e-4, 1e4);
                jacobian *= jacobian;

                // N of hit dot -L. Needed to avoid leaks.
                jacobian *= (-sample_hit_normal_ws_dot.xyz().dot(dir_to_sample_hit)).max(0.0)
                    / sample_hit_normal_ws_dot.w.max(1e-5);
            }

            // Fixes boiling artifacts near edges. Unstable jacobians, but
            // also effectively reduces reliance on reservoir exchange in
            // tight corners, which is desirable since the well-distributed
            // raw samples thrown at temporal filters will do better.
            if USE_JACOBIAN_BASED_REJECTION {
                let jacobian_reject_threshold =
                    1.1 + (4.0 - 1.1) * gbuffer.roughness * gbuffer.roughness;
                if !(jacobian < jacobian_reject_threshold
                    && jacobian > 1.0 / jacobian_reject_threshold)
                {
                    continue;
                }
            }

            // We're not recalculating the PDF-based factor of p_q, so it
            // needs measure adjustment.
            p_q *= jacobian;

            // TODO: consider ray-marching for occlusion

            if reservoir.update_with_stream(
                r,
                p_q,
                visibility,
                &mut stream_state,
                reservoir_payload,
                &mut rng,
            ) {
                outgoing_dir = dir_to_sample_hit;
                pdf_sel = prev_pdf;
                cos_theta = prev_cos_theta;
                irradiance_sel = prev_irrad;

                // TODO: was `refl_ray_origin_ws`; what should it be?
                ray_orig_sel = prev_ray_orig_and_roughness;

                ray_hit_sel_ws = sample_hit_ws;
                hit_normal_sel = sample_hit_normal_ws_dot.xyz();

                rng_sel = load_u(rng_history_tex, spx, half_extent).x;
            }
        }

        reservoir.finish_stream(stream_state);
        reservoir.w = reservoir.w.min(RESTIR_RESERVOIR_W_CLAMP);
    }

    let hit_normal_ws_dot = hit_normal_sel.extend(-hit_normal_sel.dot(outgoing_dir));

    unsafe {
        irradiance_out_tex.write(
            px,
            irradiance_sel.extend(rtr_encode_cos_theta_for_fp16(cos_theta)),
        );
        // Note: relies on the `xyz` being directly encoded by
        // `RtrRestirRayOrigin`.
        ray_orig_output_tex.write(
            px,
            (ray_orig_sel.xyz() - frame_constants.eye_position()).extend(ray_orig_sel.w),
        );
        hit_normal_output_tex.write(px, encode_hit_normal_and_dot(hit_normal_ws_dot));
        ray_output_tex.write(px, (ray_hit_sel_ws - ray_orig_sel.xyz()).extend(pdf_sel));
        rng_output_tex.write(px, UVec4::splat(rng_sel));
        reservoir_out_tex.write(px, reservoir.as_raw().extend(0).extend(0));
    }
}
