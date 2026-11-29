//! Temporal reservoir resampling: merges this frame's candidate (on
//! tracing frames) with the reprojected reservoirs of last frame (and a
//! few permuted neighbors), and packs the result for the spatial passes.
//!
//! Ported from kajiya's `rtdgi/restir_temporal.hlsl` (Embark Studios, MIT
//! OR Apache-2.0).
//!
//! Deviation: sky pixels also clear their packed temporal reservoir
//! output (kajiya leaves it undefined).
//!
//! Bindings: 0 half view normal, 1 depth, 2 candidate radiance, 3 candidate
//! normal, 4 candidate hit, 5 radiance history, 6 ray origin history, 7 ray
//! history, 8 reservoir history (R32G32_UINT), 9 reprojection map, 10 hit
//! normal history, 11 candidate history, 12 invalidity, 13 radiance out,
//! 14 ray origin out, 15 ray out, 16 hit normal out, 17 reservoir out, 18
//! candidate out, 19 packed temporal reservoir out (R32G32B32A32_UINT), 20
//! [`RtdgiGbufferConstants`].

use super::{
    OutTex, UOutTex, UTex2d, clamp_nan_lo, half_isize_of, hi_px, isize_of, load, load_u,
    reservoir_payload_to_px,
};
use crate::shared::color::luminance;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::hash3;
use crate::shared::math::{get_uv_u, inverse_depth_relative_diff, smoothstep, step};
use crate::shared::passes::rtdgi::{
    DIFFUSE_GI_USE_RESTIR, RESTIR_RESERVOIR_W_CLAMP, RESTIR_TEMPORAL_M_CLAMP,
    RESTIR_TEMPORAL_USE_PERMUTATIONS, RTDGI_RESTIR_JACOBIAN_BASED_REJECTION_VALUE,
    RTDGI_RESTIR_USE_JACOBIAN_BASED_REJECTION, RtdgiGbufferConstants, TemporalReservoirOutput,
    decode_hit_normal_and_dot, encode_hit_normal_and_dot, is_rtdgi_tracing_frame,
};
use crate::shared::prelude::*;
use crate::shared::reservoir::{Reservoir1spp, Reservoir1sppStreamState};
use crate::shared::view_ray::ViewRayContext;
use crate::util::image::Tex2d;
use spirv_std::spirv;

const SKY_DIST: f32 = 1e4;

/// Pixel offset of the `sample_i`-th reprojected reservoir.
fn get_rpx_offset(sample_i: u32, frame_index: u32) -> IVec2 {
    const OFFSETS_X: [i32; 4] = [-1, 1, -1, 1];
    const OFFSETS_Y: [i32; 4] = [-1, 1, 1, -1];

    if sample_i == 0 {
        return IVec2::ZERO;
    }

    let a = (frame_index & 3) as usize;
    let b = ((sample_i + (frame_index ^ 1)) & 3) as usize;
    IVec2::new(OFFSETS_X[a] + OFFSETS_X[b], OFFSETS_Y[a] + OFFSETS_Y[b])
}

fn write_reservoir(tex: &UOutTex, px: UVec2, r: &Reservoir1spp) {
    let raw = r.as_raw();
    unsafe { tex.write(px, UVec4::new(raw.x, raw.y, 0, 0)) };
}

#[spirv(compute(threads(8, 8)))]
pub fn restir_temporal_cs(
    #[spirv(descriptor_set = 0, binding = 0)] half_view_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] candidate_radiance_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] candidate_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] candidate_hit_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 5)] radiance_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 6)] ray_orig_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 7)] ray_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 8)] reservoir_history_tex: &UTex2d,
    #[spirv(descriptor_set = 0, binding = 9)] reprojection_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 10)] hit_normal_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 11)] candidate_history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 12)] rt_invalidity_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 13)] radiance_out_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 14)] ray_orig_output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 15)] ray_output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 16)] hit_normal_output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 17)] reservoir_out_tex: &UOutTex,
    #[spirv(descriptor_set = 0, binding = 18)] candidate_out_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 19)] temporal_reservoir_packed_tex: &UOutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 20)] constants: &RtdgiGbufferConstants,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let gbuffer_tex_size = constants.gbuffer_tex_size;
    let full_size = isize_of(gbuffer_tex_size);
    let half_size = half_isize_of(gbuffer_tex_size);
    if px.x as i32 >= half_size.x || px.y as i32 >= half_size.y {
        return;
    }

    let hi_px_offset = frame_constants.halfres_subsample_offset().as_ivec2();
    let hi_px = hi_px(px, frame_constants, gbuffer_tex_size);

    let depth = {
        let v: Vec4 = depth_tex.fetch(hi_px);
        v.x
    };

    if depth == 0.0 {
        unsafe {
            radiance_out_tex.write(px, Vec4::new(0.0, 0.0, 0.0, -SKY_DIST));
            hit_normal_output_tex.write(px, Vec4::ZERO);
            temporal_reservoir_packed_tex.write(px, UVec4::ZERO);
        }
        write_reservoir(reservoir_out_tex, px, &Reservoir1spp::create());
        return;
    }

    let uv = get_uv_u(hi_px, gbuffer_tex_size);
    let view_ray_context = ViewRayContext::from_uv_and_biased_depth(uv, depth, frame_constants);
    let normal_vs = {
        let v: Vec4 = half_view_normal_tex.fetch(px);
        v.xyz()
    };
    let normal_ws = frame_constants.direction_view_to_world(normal_vs);
    let refl_ray_origin_ws = view_ray_context.biased_secondary_ray_origin_ws_with_normal(normal_ws);

    let hit_offset_ws = {
        let v: Vec4 = candidate_hit_tex.fetch(px);
        v.xyz()
    };
    let mut outgoing_dir = hit_offset_ws.normalize();

    let mut rng = hash3(px.extend(frame_constants.frame_index));

    let mut radiance_sel = Vec3::ZERO;
    let mut ray_orig_sel_ws = Vec3::ZERO;
    let mut ray_hit_sel_ws = Vec3::ONE;
    let mut hit_normal_sel = Vec3::ONE;

    let mut stream_state = Reservoir1sppStreamState::create();
    let mut reservoir = Reservoir1spp::create();
    let reservoir_payload = px.x | (px.y << 16);

    if is_rtdgi_tracing_frame(frame_constants) {
        let hit_t = hit_offset_ws.length();

        // The candidate was traced by `rtdgi::trace_diffuse`.
        let out_value = {
            let v: Vec4 = candidate_radiance_tex.fetch(px);
            v.xyz()
        };
        let inv_pdf = 1.0;
        let hit_normal_ws = {
            let v: Vec4 = candidate_normal_tex.fetch(px);
            frame_constants.direction_view_to_world(v.xyz())
        };

        let p_q = luminance(out_value).max(0.0)
            // Note: using max(0, dot) reduces noise in easy areas, but
            // increases it in corners by undersampling grazing angles;
            // over time the sampling would turn cosine-distributed, which
            // is avoided here in the first place.
            * step(0.0, outgoing_dir.dot(normal_ws));

        radiance_sel = out_value;
        ray_orig_sel_ws = refl_ray_origin_ws;
        ray_hit_sel_ws = refl_ray_origin_ws + outgoing_dir * hit_t;
        hit_normal_sel = hit_normal_ws;

        reservoir.init_with_stream(p_q, inv_pdf, &mut stream_state, reservoir_payload);

        let candidate_history: Vec4 = candidate_history_tex.fetch(px);
        let rl = candidate_history.y.lerp(hit_t.sqrt(), 0.05);
        unsafe {
            candidate_out_tex.write(px, Vec4::new(hit_t.sqrt(), rl, 0.0, 0.0));
        }
    }

    let rt_invalidity = {
        let v: Vec4 = rt_invalidity_tex.fetch(px);
        v.y.saturate().sqrt()
    };

    // 1 (center) plus offset samples
    let max_resolve_sample_count: u32 = if RESTIR_TEMPORAL_USE_PERMUTATIONS {
        5
    } else {
        1
    };

    let mut center_m = 0.0;

    if DIFFUSE_GI_USE_RESTIR {
        const XOR_SEQ_X: [i32; 4] = [3, 2, 1, 3];
        const XOR_SEQ_Y: [i32; 4] = [3, 1, 2, 3];
        let xor_idx = (frame_constants.frame_index & 3) as usize;
        let permutation_xor_val = IVec2::new(XOR_SEQ_X[xor_idx], XOR_SEQ_Y[xor_idx]);

        let mut sample_i = 0u32;
        // Permutation sampling only up to a certain M: those samples are of
        // lower quality, so stay rather conservative.
        while sample_i < max_resolve_sample_count
            && stream_state.m_sum < 1.25 * RESTIR_TEMPORAL_M_CLAMP
        {
            let this_sample = sample_i;
            sample_i += 1;

            let rpx_offset = get_rpx_offset(this_sample, frame_constants.frame_index);
            if this_sample > 0 && rpx_offset == IVec2::ZERO {
                // No point using the center sample twice
                continue;
            }

            let reproj = load(
                reprojection_tex,
                hi_px.as_ivec2() + rpx_offset * 2,
                full_size,
            );

            // A poor approximation of permutation sampling
            // (twitter.com/more_fps/status/1457749362025459715). Applied
            // everywhere, it reduces noise but makes the GI less reactive,
            // since the most attractive samples live longer; it does boost
            // convergence for newly revealed areas.
            let permuted_px = if this_sample == 0 {
                px.as_ivec2()
            } else {
                (px.as_ivec2() + rpx_offset) ^ permutation_xor_val
            };

            let permuted_reproj_px = (permuted_px.as_vec2()
                + gbuffer_tex_size.xy() * reproj.xy() * 0.5
                + Vec2::splat(0.5))
            .floor()
            .as_ivec2();

            let rpx = permuted_reproj_px + rpx_offset;

            let neighbor_px = permuted_px + rpx_offset;
            let neighbor_px_hi = neighbor_px * 2 + hi_px_offset;

            let mut r = Reservoir1spp::from_raw(load_u(reservoir_history_tex, rpx, half_size).xy());
            let spx = reservoir_payload_to_px(r.payload).as_ivec2();

            let visibility = 1.0;
            let mut relevance = 1.0;

            let sample_depth = load(depth_tex, neighbor_px_hi, full_size).x;

            let prev_ray_orig = load(ray_orig_history_tex, spx, half_size).xyz();
            if (prev_ray_orig - refl_ray_origin_ws).length()
                > 0.1 * -view_ray_context.ray_hit_vs().z
            {
                // Reject disocclusions
                continue;
            }

            // Also for sample 0: under extreme aliasing, bad samples get in.
            if sample_depth == 0.0 {
                continue;
            }

            // TODO (kajiya): more rejection based on the reprojection map.
            if reproj.z == 0.0 {
                continue;
            }

            relevance *=
                1.0 - smoothstep(0.0, 0.1, inverse_depth_relative_diff(depth, sample_depth));

            let sample_normal_vs = load(half_view_normal_tex, neighbor_px, half_size).xyz();
            let normal_similarity_dot = sample_normal_vs.dot(normal_vs).max(0.0);

            // Increases noise, but prevents leaking in areas of geometric
            // complexity. A high cutoff seems unnecessary.
            let normal_cutoff = 0.2;
            if this_sample != 0 && normal_similarity_dot < normal_cutoff {
                continue;
            }

            relevance *= (normal_similarity_dot * normal_similarity_dot)
                * (normal_similarity_dot * normal_similarity_dot);

            let sample_hit_ws_and_dist =
                load(ray_history_tex, spx, half_size) + prev_ray_orig.extend(0.0);
            let sample_hit_ws = sample_hit_ws_and_dist.xyz();
            let prev_dist = sample_hit_ws_and_dist.w;

            // Note: `hit_normal_history_tex` is not reprojected.
            let sample_hit_normal_ws_dot =
                decode_hit_normal_and_dot(load(hit_normal_history_tex, spx, half_size));

            let dir_to_sample_hit_unnorm = sample_hit_ws - refl_ray_origin_ws;
            let dist_to_sample_hit = dir_to_sample_hit_unnorm.length();
            let dir_to_sample_hit = dir_to_sample_hit_unnorm.normalize();

            let center_to_hit_vis = -sample_hit_normal_ws_dot.xyz().dot(dir_to_sample_hit);

            let prev_rad = load(radiance_history_tex, spx, half_size)
                * Vec3::splat(frame_constants.pre_exposure_delta).extend(1.0);

            // From the ReSTIR paper: with temporal reuse, M can grow
            // unbounded, weighing (potentially stale) temporal samples
            // disproportionately high. Clamp it.
            r.m =
                r.m.min((RESTIR_TEMPORAL_M_CLAMP.log2() * (1.0 - rt_invalidity)).exp2())
                    .max(0.0);

            let p_q = luminance(prev_rad.xyz()).max(0.0)
                // See the note on the candidate's `p_q`.
                * step(0.0, dir_to_sample_hit.dot(normal_ws));

            let mut jacobian = 1.0;

            // Needed for sample 0 too, due to temporal jitter.
            {
                // Distance falloff. Needed to avoid leaks.
                jacobian *= clamp_nan_lo(prev_dist / dist_to_sample_hit, 1e-4, 1e4);
                jacobian *= jacobian;

                // N of hit dot -L. Needed to avoid leaks; without it, light
                // "hugs" corners.
                jacobian *= clamp_nan_lo(center_to_hit_vis / sample_hit_normal_ws_dot.w, 0.0, 1e4);
            }

            // Fixes boiling near edges (off in kajiya).
            if RTDGI_RESTIR_USE_JACOBIAN_BASED_REJECTION {
                jacobian = jacobian.min(RTDGI_RESTIR_JACOBIAN_BASED_REJECTION_VALUE);
            }

            r.m *= relevance;

            if this_sample == 0 {
                center_m = r.m;
            }

            if reservoir.update_with_stream(
                r,
                p_q,
                jacobian * visibility,
                &mut stream_state,
                reservoir_payload,
                &mut rng,
            ) {
                outgoing_dir = dir_to_sample_hit;
                radiance_sel = prev_rad.xyz();
                ray_orig_sel_ws = prev_ray_orig;
                ray_hit_sel_ws = sample_hit_ws;
                hit_normal_sel = sample_hit_normal_ws_dot.xyz();
            }
        }

        reservoir.finish_stream(stream_state);
        reservoir.w = reservoir.w.min(RESTIR_RESERVOIR_W_CLAMP);
    }

    // TODO (kajiya): this makes M accumulate slower (finally reaching the
    // limit), which slows down the kernel tightening of the spatial passes.
    reservoir.m = center_m + 0.5;

    let hit_normal_ws_dot = hit_normal_sel.extend(-hit_normal_sel.dot(outgoing_dir));

    unsafe {
        radiance_out_tex.write(px, radiance_sel.extend(normal_ws.dot(outgoing_dir)));
        ray_orig_output_tex.write(px, ray_orig_sel_ws.extend(0.0));
        hit_normal_output_tex.write(px, encode_hit_normal_and_dot(hit_normal_ws_dot));
        ray_output_tex.write(
            px,
            (ray_hit_sel_ws - ray_orig_sel_ws)
                .extend((ray_hit_sel_ws - refl_ray_origin_ws).length()),
        );
    }
    write_reservoir(reservoir_out_tex, px, &reservoir);

    let res_packed = TemporalReservoirOutput {
        depth,
        ray_hit_offset_ws: ray_hit_sel_ws - view_ray_context.ray_hit_ws(),
        luminance: luminance(radiance_sel).max(0.0),
        hit_normal_ws: hit_normal_ws_dot.xyz(),
    };
    unsafe { temporal_reservoir_packed_tex.write(px, res_packed.as_raw()) };
}
