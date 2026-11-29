//! 3x3 max filter of the TAA input probability.
//!
//! Ported from kajiya's `taa/filter_prob.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).

use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{Image, spirv};

#[spirv(compute(threads(8, 8)))]
pub fn filter_prob_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.xy().as_ivec2();
    let center: Vec4 = input_tex.fetch(px);
    let mut prob = center.x;

    let k = 1;
    let mut y = -k;
    while y <= k {
        let mut x = -k;
        while x <= k {
            let neighbor: Vec4 = input_tex.fetch(px + IVec2::new(x, y));
            prob = prob.max(neighbor.x);
            x += 1;
        }
        y += 1;
    }

    unsafe { output_tex.write(px, Vec4::new(prob, 0.0, 0.0, 0.0)) };
}
