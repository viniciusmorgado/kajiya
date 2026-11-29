//! Blurs the path validation invalidity spatially, adds disocclusion
//! edges, and integrates it over time.
//!
//! Ported from kajiya's `rtdgi/temporal_validity_integrate.hlsl` (Embark
//! Studios, MIT OR Apache-2.0). Output: `(invalidity history, this frame's
//! raw invalidity)`, at half resolution. The wave lane exchanges are
//! subgroup shuffles; every invocation of the group takes part in them
//! (out-of-image ones read zeros and do not write).
//!
//! Bindings: 0 input (raw invalidity), 1 history, 2 reprojection map
//! (full resolution), 3 half view normal (unused), 4 half depth, 5 output,
//! 6 [`RtdgiGbufferOutputConstants`].

use super::{OutTex, isize_of, load};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::{hash3, uint_to_u01_float};
use crate::shared::math::consts::{GOLDEN_ANGLE, M_PI};
use crate::shared::math::{inverse_depth_relative_diff, smoothstep};
use crate::shared::passes::rtdgi::{RESTIR_USE_PATH_VALIDATION, RtdgiGbufferOutputConstants};
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::arch::subgroup_shuffle_xor;
use spirv_std::spirv;

#[spirv(compute(threads(8, 8)))]
pub fn temporal_validity_integrate_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] reprojection_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] half_depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 5)] output_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 6)] constants: &RtdgiGbufferOutputConstants,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let ipx = px.as_ivec2();
    let gbuffer_tex_size = constants.gbuffer_tex_size;
    let full_size = isize_of(gbuffer_tex_size);
    let size = isize_of(constants.output_tex_size);
    let in_bounds = ipx.x < size.x && ipx.y < size.y;

    let mut invalid_blurred = Vec2::ZERO;

    let center_depth = load(half_depth_tex, ipx, size).x;
    let reproj = load(reprojection_tex, ipx * 2, full_size);

    if RESTIR_USE_PATH_VALIDATION {
        let k = 2;
        let mut y = -k;
        while y <= k {
            let mut x = -k;
            while x <= k {
                let offset = IVec2::new(x, y);
                let w = (-0.1 * offset.dot(offset) as f32).exp2();
                invalid_blurred += Vec2::new(load(input_tex, ipx + offset, size).x, 1.0) * w;
                x += 1;
            }
            y += 1;
        }

        invalid_blurred /= invalid_blurred.y;
        invalid_blurred.x = invalid_blurred
            .x
            .lerp(subgroup_shuffle_xor(invalid_blurred.x, 2), 0.5);
        invalid_blurred.x = invalid_blurred
            .x
            .lerp(subgroup_shuffle_xor(invalid_blurred.x, 16), 0.5);

        invalid_blurred.x = smoothstep(0.0, 1.0, invalid_blurred.x);
    }

    let mut edge = 1.0f32;

    {
        let k = 2;
        let mut y = 0;
        while y <= k {
            let mut x = 1;
            while x <= k {
                let offset = IVec2::new(x, y);
                let sample_px = ipx * 2 + offset;
                let sample_px_half = ipx + offset / 2;
                let reproj = load(reprojection_tex, sample_px, full_size);
                let sample_depth = load(half_depth_tex, sample_px_half, size).x;

                if reproj.w < 0.0 || inverse_depth_relative_diff(center_depth, sample_depth) > 0.1 {
                    edge = 0.0;
                    break;
                }

                edge *= (reproj.z == 0.0 && sample_depth != 0.0) as u32 as f32;
                x += 1;
            }
            y += 1;
        }
    }

    edge = edge.max(subgroup_shuffle_xor(edge, 1));
    edge = edge.max(subgroup_shuffle_xor(edge, 8));

    invalid_blurred.x += edge;

    invalid_blurred = invalid_blurred.clamp(Vec2::ZERO, Vec2::ONE);

    let reproj_px = px.as_vec2() + gbuffer_tex_size.xy() * reproj.xy() / 2.0 + Vec2::splat(0.5);
    let mut history = 0.0;

    let sample_count = 8;
    let ang_off = uint_to_u01_float(hash3(px.extend(frame_constants.frame_index))) * M_PI * 2.0;

    let mut sample_i = 0;
    while sample_i < sample_count {
        let ang = (sample_i as f32 + ang_off) * GOLDEN_ANGLE;
        let radius = sample_i as f32;
        let sample_offset = Vec2::new(ang.cos(), ang.sin()) * radius;
        // HLSL `int2()` truncates towards zero.
        let sample_px = (reproj_px + sample_offset).as_ivec2();
        history += load(history_tex, sample_px, size).x;
        sample_i += 1;
    }

    history /= sample_count as f32;

    if in_bounds {
        let input = load(input_tex, ipx, size).x;
        unsafe {
            output_tex.write(
                px,
                Vec4::new((history * 0.75).max(invalid_blurred.x), input, 0.0, 0.0),
            );
        }
    }
}
