//! Spatial reservoir resampling, run `spatial_reuse_pass_count` times with
//! shrinking kernels; the last pass checks the occlusion of reused samples
//! with a screen-space raymarch.
//!
//! Ported from kajiya's `rtdgi/restir_spatial.hlsl` (Embark Studios, MIT OR
//! Apache-2.0), with `USE_SSAO_WEIGHING` and `ALLOW_REUSE_OF_BACKFACING`.
//!
//! Deviations: sky pixels output an empty reservoir right away (kajiya
//! resamples into them with NaN positions; their reservoirs end up with a
//! zero `W` and are never read with a non-zero weight), and NaN
//! Jacobians (degenerate geometry) reject the sample.
//!
//! Bindings: 0 reservoir input (R32G32_UINT), (1 bounced radiance input,
//! 4 depth, 7 reprojected GI, 9 bounced radiance output: unused without
//! the color bounce), 2 half view normal, 3 half depth, 5 half SSAO, 6
//! packed temporal reservoirs (R32G32B32A32_UINT), 8 reservoir output, 10
//! [`RtdgiRestirSpatialConstants`].

use super::occlusion_raymarch::OcclusionScreenRayMarch;
use super::{UOutTex, UTex2d, clamp_nan_lo, isize_of, load, load_u, reservoir_payload_to_px};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::{hash1_mut, hash3, uint_to_u01_float};
use crate::shared::math::consts::{GOLDEN_ANGLE, M_PI};
use crate::shared::math::{get_uv_i, get_uv_u, smoothstep};
use crate::shared::passes::rtdgi::{
    DIFFUSE_GI_USE_RESTIR, RESTIR_RESERVOIR_W_CLAMP, RESTIR_TEMPORAL_M_CLAMP, RESTIR_USE_SPATIAL,
    RTDGI_RESTIR_JACOBIAN_BASED_REJECTION_VALUE, RTDGI_RESTIR_SPATIAL_USE_KERNEL_NARROWING,
    RTDGI_RESTIR_SPATIAL_USE_RAYMARCH, RTDGI_RESTIR_USE_JACOBIAN_BASED_REJECTION,
    RtdgiRestirSpatialConstants, TemporalReservoirOutput,
};
use crate::shared::prelude::*;
use crate::shared::reservoir::{Reservoir1spp, Reservoir1sppStreamState};
use crate::shared::view_ray::ViewRayContext;
use crate::util::image::Tex2d;
use spirv_std::spirv;

const USE_SSAO_WEIGHING: bool = true;
const ALLOW_REUSE_OF_BACKFACING: bool = true;

/// Two thirds of SmeLU.
fn normal_inluence_nonlinearity(x: f32, b: f32) -> f32 {
    if x < -b {
        0.0
    } else {
        (x + b) * (x + b) / (4.0 * b)
    }
}

fn write_reservoir(tex: &UOutTex, px: UVec2, r: &Reservoir1spp) {
    let raw = r.as_raw();
    unsafe { tex.write(px, UVec4::new(raw.x, raw.y, 0, 0)) };
}

#[spirv(compute(threads(8, 8)))]
pub fn restir_spatial_cs(
    #[spirv(descriptor_set = 0, binding = 0)] reservoir_input_tex: &UTex2d,
    #[spirv(descriptor_set = 0, binding = 2)] half_view_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] half_depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 5)] half_ssao_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 6)] temporal_reservoir_packed_tex: &UTex2d,
    #[spirv(descriptor_set = 0, binding = 8)] reservoir_output_tex: &UOutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 10)] constants: &RtdgiRestirSpatialConstants,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let gbuffer_tex_size = constants.gbuffer_tex_size;
    let output_tex_size = constants.output_tex_size;
    let size = isize_of(output_tex_size);
    let ipx = px.as_ivec2();
    if ipx.x >= size.x || ipx.y >= size.y {
        return;
    }

    let spatial_reuse_pass_idx = constants.spatial_reuse_pass_idx;
    let hi_px_offset = frame_constants.halfres_subsample_offset();
    let hi_px = px * 2 + hi_px_offset;
    let depth = load(half_depth_tex, ipx, size).x;

    if depth == 0.0 {
        write_reservoir(reservoir_output_tex, px, &Reservoir1spp::create());
        return;
    }

    let seed = frame_constants
        .frame_index
        .wrapping_add(spatial_reuse_pass_idx * 123);
    let mut rng = hash3(px.extend(seed));

    let uv = get_uv_u(hi_px, gbuffer_tex_size);
    let view_ray_context = ViewRayContext::from_uv_and_depth(uv, depth, frame_constants);

    let center_normal_vs = load(half_view_normal_tex, ipx, size).xyz();
    let center_normal_ws = frame_constants.direction_view_to_world(center_normal_vs);
    let center_depth = depth;
    let center_ssao = load(half_ssao_tex, ipx, size).x;

    let mut stream_state = Reservoir1sppStreamState::create();
    let mut reservoir = Reservoir1spp::create();

    let sample_radius_offset = uint_to_u01_float(hash1_mut(&mut rng));

    let center_r = Reservoir1spp::from_raw(load_u(reservoir_input_tex, ipx, size).xy());

    let mut kernel_tightness = 1.0 - center_ssao;

    const SAMPLE_COUNT_PASS0: u32 = 8;
    const SAMPLE_COUNT_PASS1: u32 = 5;

    const MAX_INPUT_M_IN_PASS0: f32 = RESTIR_TEMPORAL_M_CLAMP;
    const MAX_INPUT_M_IN_PASS1: f32 = MAX_INPUT_M_IN_PASS0 * SAMPLE_COUNT_PASS0 as f32;
    let max_input_m_in_pass = if spatial_reuse_pass_idx == 0 {
        MAX_INPUT_M_IN_PASS0
    } else {
        MAX_INPUT_M_IN_PASS1
    };

    // TODO (kajiya): consider keeping high in areas of high variance.
    if RTDGI_RESTIR_SPATIAL_USE_KERNEL_NARROWING {
        kernel_tightness = kernel_tightness.lerp(
            1.0,
            0.5 * smoothstep(max_input_m_in_pass * 0.5, max_input_m_in_pass, center_r.m),
        );
    }

    let mut max_kernel_radius = if spatial_reuse_pass_idx == 0 {
        32.0f32.lerp(12.0, kernel_tightness)
    } else {
        16.0f32.lerp(6.0, kernel_tightness)
    };

    // TODO (kajiya): only run more passes where absolutely necessary.
    if spatial_reuse_pass_idx >= 2 {
        max_kernel_radius = 8.0;
    }

    let dist_to_edge_xy = px.as_vec2().min(output_tex_size.xy() - px.as_vec2());
    let allow_edge_overstep = if center_r.m < 10.0 { 100.0 } else { 1.25 };
    let kernel_radius = Vec2::splat(max_kernel_radius).min(dist_to_edge_xy * allow_edge_overstep);

    let mut sample_count = if DIFFUSE_GI_USE_RESTIR {
        if spatial_reuse_pass_idx == 0 {
            SAMPLE_COUNT_PASS0
        } else {
            SAMPLE_COUNT_PASS1
        }
    } else {
        1
    };

    // Scrambling the angles would be nice, but thrashes the cache.
    // Quantizing the offsets abuses it mildly, and fixes most artifacts
    // (flickering near edges).
    let ang_offset_seed: UVec2 = if spatial_reuse_pass_idx == 0 {
        px >> 3
    } else {
        px >> 2
    };

    let ang_offset = uint_to_u01_float(hash3(
        ang_offset_seed.extend(
            frame_constants
                .frame_index
                .wrapping_mul(2)
                .wrapping_add(spatial_reuse_pass_idx),
        ),
    )) * M_PI
        * 2.0;

    if !RESTIR_USE_SPATIAL {
        sample_count = 1;
    }

    let mut sample_i = 0u32;
    while sample_i < sample_count {
        let this_sample = sample_i;
        sample_i += 1;

        let ang = (this_sample as f32 + ang_offset) * GOLDEN_ANGLE;
        let radius = if this_sample == 0 {
            Vec2::ZERO
        } else {
            ((this_sample as f32 + sample_radius_offset) / sample_count as f32).sqrt()
                * kernel_radius
        };
        // HLSL `int2()` truncates towards zero.
        let rpx_offset = (Vec2::new(ang.cos(), ang.sin()) * radius).as_ivec2();

        let is_center_sample = this_sample == 0;

        let rpx = ipx + rpx_offset;

        let reservoir_raw = load_u(reservoir_input_tex, rpx, size);
        if reservoir_raw.x == 0 {
            // Invalid reprojection
            continue;
        }

        let mut r = Reservoir1spp::from_raw(reservoir_raw.xy());

        r.m = r.m.min(500.0);

        let spx = reservoir_payload_to_px(r.payload);

        let spx_packed = TemporalReservoirOutput::from_raw(load_u(
            temporal_reservoir_packed_tex,
            spx.as_ivec2(),
            size,
        ));
        let reused_luminance = spx_packed.luminance;

        let mut visibility = 1.0;
        let mut relevance = 1.0;

        // Note: the neighbor reservoir's pixel `rpx` is used here instead
        // of the original ray's `spx`, since this merges with the
        // neighbor's stream; the Jacobians adjust at every exchange so that
        // the target pixel gets correctly distributed rays. (Merging a
        // pixel with itself must give a Jacobian of 1, wherever its ray
        // originally came from.)

        let sample_normal_vs = load(half_view_normal_tex, rpx, size).xyz();

        let normal_similarity_dot = sample_normal_vs.dot(center_normal_vs);
        if ALLOW_REUSE_OF_BACKFACING {
            // Allow reuse even with surfaces facing away, but weigh them
            // down.
            relevance *= normal_inluence_nonlinearity(normal_similarity_dot, 0.5)
                / normal_inluence_nonlinearity(1.0, 0.5);
        } else {
            relevance *= normal_similarity_dot.max(0.0);
        }

        let sample_ssao = load(half_ssao_tex, rpx, size).x;

        if USE_SSAO_WEIGHING {
            relevance *= 1.0 - (sample_ssao - center_ssao).abs();
        }

        let rpx_uv = get_uv_i(rpx * 2 + hi_px_offset.as_ivec2(), gbuffer_tex_size);
        let rpx_depth = load(half_depth_tex, rpx, size).x;

        if rpx_depth == 0.0 {
            continue;
        }

        let rpx_ray_ctx = ViewRayContext::from_uv_and_depth(rpx_uv, rpx_depth, frame_constants);

        let spx_uv = get_uv_u(spx * 2 + hi_px_offset, gbuffer_tex_size);
        let spx_ray_ctx =
            ViewRayContext::from_uv_and_depth(spx_uv, spx_packed.depth, frame_constants);
        let sample_hit_ws = spx_packed.ray_hit_offset_ws + spx_ray_ctx.ray_hit_ws();

        let reused_dir_to_sample_hit_unnorm_ws = sample_hit_ws - rpx_ray_ctx.ray_hit_ws();

        // Note: the neighbor's sample is wanted, which may have been
        // resampled already.
        let reused_dist = reused_dir_to_sample_hit_unnorm_ws.length();
        let reused_dir_to_sample_hit_ws = reused_dir_to_sample_hit_unnorm_ws / reused_dist;

        let dir_to_sample_hit_unnorm = sample_hit_ws - view_ray_context.ray_hit_ws();
        let dist_to_sample_hit = dir_to_sample_hit_unnorm.length();
        let dir_to_sample_hit = dir_to_sample_hit_unnorm.normalize();

        // Reject neighbors with vastly different depths
        if !is_center_sample {
            // Clamp the normal's z so that the depth comparison does not
            // get arbitrarily loose at grazing angles.
            let depth_diff = (center_normal_vs.z.max(0.3) * (center_depth / rpx_depth - 1.0)).abs();

            let depth_threshold = if spatial_reuse_pass_idx == 0 {
                0.15
            } else {
                0.1
            };

            relevance *= 1.0 - smoothstep(0.0, depth_threshold, depth_diff);
        }

        // Raymarch to check occlusion
        if RTDGI_RESTIR_SPATIAL_USE_RAYMARCH && constants.perform_occlusion_raymarch != 0 {
            let ray_orig_uv = spx_uv;

            // The center depth, for simplicity; this does not need to be
            // exact. Faster, looks about the same.
            let surface_offset_len =
                (ViewRayContext::from_uv_and_depth(ray_orig_uv, depth, frame_constants)
                    .ray_hit_vs()
                    - view_ray_context.ray_hit_vs())
                .length();

            // Multiplier over the surface offset from the center to the
            // neighbor.
            const MAX_RAYMARCH_DIST_MULT: f32 = 3.0;

            // Trace towards the hit point.
            let raymarch_dir_unnorm_ws = sample_hit_ws - view_ray_context.ray_hit_ws();
            let raymarch_end_ws = view_ray_context.ray_hit_ws()
                // TODO (kajiya): what's a good max distance to raymarch?
                + raymarch_dir_unnorm_ws
                    * (MAX_RAYMARCH_DIST_MULT * surface_offset_len / raymarch_dir_unnorm_ws.length())
                        .min(1.0);

            OcclusionScreenRayMarch::create(
                uv,
                view_ray_context.ray_hit_cs.xyz(),
                view_ray_context.ray_hit_ws(),
                raymarch_end_ws,
                gbuffer_tex_size.xy(),
                output_tex_size,
            )
            .with_max_sample_count(6)
            .march(frame_constants, half_depth_tex, &mut visibility);
        }

        let sample_hit_normal_ws = spx_packed.hit_normal_ws;

        // phi_2^r in the ReSTIR GI paper
        let center_to_hit_vis = -sample_hit_normal_ws.dot(dir_to_sample_hit);

        // phi_2^q
        let reused_to_hit_vis = -sample_hit_normal_ws.dot(reused_dir_to_sample_hit_ws);

        let mut p_q = reused_luminance;

        // Unlike in temporal reuse, this can (and should) run here.
        p_q *= dir_to_sample_hit.dot(center_normal_ws).max(0.0);

        let mut jacobian = 1.0;

        // Distance falloff. Needed to avoid leaks.
        jacobian *= reused_dist / dist_to_sample_hit;
        jacobian *= jacobian;

        // N of hit dot -L. Needed to avoid leaks; without it, light "hugs"
        // corners. Importantly, using the neighbor's data, not the
        // original ray's.
        jacobian *= clamp_nan_lo(center_to_hit_vis / reused_to_hit_vis, 0.0, 1e4);

        // Clearly wrong, but: the Jacobian adds noise in corners, which is
        // hard to filter. Something resembling it is still needed for the
        // directional cutoff and to avoid leaks behind surfaces, but not
        // the precise one. This loses some energy very close to corners,
        // which the near field split makes up for -- better than the
        // larger dark halos the full Jacobian causes there.
        jacobian = jacobian.sqrt();

        if is_center_sample {
            jacobian = 1.0;
        }

        // Not in kajiya: degenerate geometry (NaN) rejects the sample.
        if !(jacobian >= 0.0) {
            continue;
        }

        // Clamped neighbors give hit points considerably easier to sample
        // from here than from the neighbor (off in kajiya).
        if RTDGI_RESTIR_USE_JACOBIAN_BASED_REJECTION {
            jacobian = jacobian.min(RTDGI_RESTIR_JACOBIAN_BASED_REJECTION_VALUE);
        }

        if !(p_q >= 0.0) {
            continue;
        }

        r.m *= relevance;

        if constants.occlusion_raymarch_importance_only != 0 {
            // Used with the ray-traced reservoir visibility check, which
            // happens after the last spatial pass. Importance sampling on
            // the unshadowed contribution could pick occluded areas, which
            // the ray-traced check then turns black, adding variance;
            // instead, use the raymarched visibility as an estimate.
            p_q *= 0.25f32.lerp(1.0, visibility);
            visibility = 1.0;
        }

        reservoir.update_with_stream(
            r,
            p_q,
            visibility * jacobian,
            &mut stream_state,
            r.payload,
            &mut rng,
        );
    }

    reservoir.finish_stream(stream_state);
    reservoir.w = reservoir.w.min(RESTIR_RESERVOIR_W_CLAMP);

    write_reservoir(reservoir_output_tex, px, &reservoir);
}
