//! Convolves a cube map with a wide cone, for diffuse lighting.
//!
//! Ported from kajiya's `convolve_cube.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).

use super::{CubeFacesOut, TexCube};
use crate::shared::cube_map::cube_map_face_uv_to_direction;
use crate::shared::math::build_orthonormal_basis;
use crate::shared::passes::sky::CubeConstants;
use crate::shared::prelude::*;
use crate::shared::sampling::{hammersley, uniform_sample_cone};
use spirv_std::{Sampler, spirv};

const SAMPLE_COUNT: u32 = 512;

#[spirv(compute(threads(8, 8)))]
pub fn convolve_cube_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &TexCube,
    #[spirv(descriptor_set = 0, binding = 1)] output_tex: &CubeFacesOut,
    #[spirv(uniform, descriptor_set = 0, binding = 2)] constants: &CubeConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_llr: &Sampler,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let width = constants.face_width;
    if px.x >= width || px.y >= width {
        return;
    }
    let uv = (px.xy().as_vec2() + Vec2::splat(0.5)) / width as f32;
    let output_dir = cube_map_face_uv_to_direction(px.z as usize, uv);
    let basis = build_orthonormal_basis(output_dir);

    let mut result = Vec4::ZERO;
    let mut i = 0;
    while i < SAMPLE_COUNT {
        let urand = hammersley(i, SAMPLE_COUNT);
        let input_dir = basis * uniform_sample_cone(urand, 0.99);
        let v: Vec4 = input_tex.sample_by_lod(*sampler_llr, input_dir, 0.0);
        result += v;
        i += 1;
    }

    unsafe { output_tex.write(px, result / SAMPLE_COUNT as f32) };
}
