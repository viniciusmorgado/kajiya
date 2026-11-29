//! Pre-integrated FG table of the GGX BRDF, indexed by `(ndotv, roughness)`.
//!
//! Ported from kajiya's `lut/brdf_fg.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).

use crate::shared::brdf::{BRDF_FG_LUT_DIMS, SpecularBrdf};
use crate::shared::prelude::*;
use crate::shared::sampling::hammersley;
use spirv_std::{Image, spirv};

const NUM_SAMPLES: u32 = 1024;

/// Scale and bias of F0 (`x`, `y`), and the fraction of valid samples (`z`).
fn integrate_brdf(roughness: f32, ndotv: f32) -> Vec3 {
    let wo = Vec3::new((1.0 - ndotv * ndotv).sqrt(), 0.0, ndotv);

    let brdf_a = SpecularBrdf {
        roughness,
        albedo: Vec3::ONE,
    };
    let brdf_b = SpecularBrdf {
        roughness,
        albedo: Vec3::ZERO,
    };

    let mut a = 0.0;
    let mut b = 0.0;
    let mut valid = 0.0;

    let mut i = 0;
    while i < NUM_SAMPLES {
        let urand = hammersley(i, NUM_SAMPLES);
        let v_a = brdf_a.sample(wo, urand);

        if v_a.is_valid() {
            let v_b = brdf_b.evaluate(wo, v_a.wi);

            a += v_a.value_over_pdf.x - v_b.value_over_pdf.x;
            b += v_b.value_over_pdf.x;
            valid += 1.0;
        }
        i += 1;
    }

    Vec3::new(a, b, valid) / NUM_SAMPLES as f32
}

#[spirv(compute(threads(8, 8)))]
pub fn brdf_fg_cs(
    #[spirv(descriptor_set = 0, binding = 0)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    if px.x >= BRDF_FG_LUT_DIMS.x || px.y >= BRDF_FG_LUT_DIMS.y {
        return;
    }
    let dims = BRDF_FG_LUT_DIMS.as_vec2() - Vec2::ONE;
    let ndotv = (px.x as f32 / dims.x) * (1.0 - 1e-3) + 1e-3;
    let roughness = (px.y as f32 / dims.y).max(1e-5);

    unsafe { output_tex.write(px, integrate_brdf(roughness, ndotv).extend(0.0)) };
}
