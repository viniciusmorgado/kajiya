//! Image-based lighting: an equirectangular HDR image projected onto a
//! cube map, which then replaces the procedural sky.
//!
//! Ported from kajiya's `ibl/ibl_cube.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).

use crate::shared::cube_map::cube_map_face_uv_to_direction;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::passes::sky::CubeConstants;
use crate::shared::prelude::*;
use crate::sky::CubeFacesOut;
use crate::util::image::Tex2d;
use spirv_std::{Sampler, spirv};

/// learnopengl.com/PBR/IBL/Diffuse-irradiance
fn direction_to_spherical_map_uv(v: Vec3) -> Vec2 {
    let mut uv = Vec2::new(v.z.atan2(v.x), v.y.asin());
    uv *= Vec2::new(0.1591, 0.3183);
    uv += Vec2::splat(0.5);
    uv.y = 1.0 - uv.y;
    uv
}

#[spirv(compute(threads(8, 8)))]
pub fn ibl_cube_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] output_tex: &CubeFacesOut,
    #[spirv(uniform, descriptor_set = 0, binding = 2)] constants: &CubeConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_llr: &Sampler,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let width = constants.face_width;
    if px.x >= width || px.y >= width {
        return;
    }
    let uv = (px.xy().as_vec2() + Vec2::splat(0.5)) / width as f32;
    let dir = cube_map_face_uv_to_direction(px.z as usize, uv);

    let v: Vec4 = input_tex.sample_by_lod(*sampler_llr, direction_to_spherical_map_uv(dir), 0.0);
    unsafe { output_tex.write(px, (frame_constants.pre_exposure * v.xyz()).extend(1.0)) };
}
