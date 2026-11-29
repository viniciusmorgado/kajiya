//! Temporal accumulation of the SSAO with a variance clamp of the history.
//!
//! Ported from kajiya's `ssgi/temporal_filter.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).

use super::load;
use crate::shared::math::get_uv_u;
use crate::shared::passes::common::ExtentConstants;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{Image, Sampler, spirv};

type OutTex = Image!(2D, type = f32, sampled = false);

#[spirv(compute(threads(8, 8)))]
pub fn temporal_filter_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] reprojection_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] final_output_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 4)] history_output_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 5)] constants: &ExtentConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_lnc: &Sampler,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let ipx = px.as_ivec2();
    // Every image of the pass has the output size.
    let size = constants.output_tex_size.xy().as_ivec2();
    let uv = get_uv_u(px, constants.output_tex_size);

    let center = load(input_tex, ipx, size);
    let reproj = load(reprojection_tex, ipx, size);
    let history: Vec4 = history_tex.sample_by_lod(*sampler_lnc, uv + reproj.xy(), 0.0);

    let mut vsum = Vec4::ZERO;
    let mut vsum2 = Vec4::ZERO;
    let mut wsum = 0.0f32;

    let k = 2i32;
    let mut y = -k;
    while y <= k {
        let mut x = -k;
        while x <= k {
            let neigh = load(input_tex, ipx + IVec2::new(x, y) * 2, size);
            let w = (-3.0 * (x * x + y * y) as f32 / ((k as f32 + 1.0) * (k as f32 + 1.0))).exp();
            vsum += neigh * w;
            vsum2 += neigh * neigh * w;
            wsum += w;
            x += 1;
        }
        y += 1;
    }

    let ex = vsum / wsum;
    let ex2 = vsum2 / wsum;
    let var = (ex2 - ex * ex).max(Vec4::ZERO);
    let dev = Vec4::new(var.x.sqrt(), var.y.sqrt(), var.z.sqrt(), var.w.sqrt());

    let box_size = 0.5f32;
    let n_deviations = 5.0f32;
    let center_mix = center.lerp(ex, box_size * box_size);
    let nmin = center_mix - dev * box_size * n_deviations;
    let nmax = center_mix + dev * box_size * n_deviations;

    let clamped_history = history.clamp(nmin, nmax);
    let res = clamped_history.lerp(center, 1.0 / 8.0);

    // AO only.
    let res = Vec4::splat(res.x);

    unsafe {
        history_output_tex.write(px, res);
        final_output_tex.write(px, res);
    }
}
