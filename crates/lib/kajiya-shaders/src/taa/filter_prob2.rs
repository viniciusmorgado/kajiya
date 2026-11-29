//! Wide, sparse blur of the TAA input probability, in a space that favors
//! small values.
//!
//! Ported from kajiya's `taa/filter_prob2.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).

use crate::shared::math::{exponential_squish, exponential_unsquish};
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{Image, spirv};

const SQUISH_STRENGTH: f32 = 10.0;

#[spirv(compute(threads(8, 8)))]
pub fn filter_prob2_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.xy().as_ivec2();
    let mut weighted_prob = Vec2::ZERO;

    let k = 2;
    let mut y = -k;
    while y <= k {
        let mut x = -k;
        while x <= k {
            let neighbor: Vec4 = input_tex.fetch(px + IVec2::new(x, y) * 2);
            weighted_prob += Vec2::new(exponential_squish(neighbor.x, SQUISH_STRENGTH), 1.0);
            x += 1;
        }
        y += 1;
    }

    let prob = exponential_unsquish(weighted_prob.x / weighted_prob.y, SQUISH_STRENGTH);
    unsafe { output_tex.write(px, Vec4::new(prob, 0.0, 0.0, 0.0)) };
}
