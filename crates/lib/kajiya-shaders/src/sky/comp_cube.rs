//! Renders the atmosphere into a cube map.
//!
//! Ported from kajiya's `sky/comp_cube.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).

use super::CubeFacesOut;
use crate::shared::atmosphere::atmosphere_default;
use crate::shared::cube_map::cube_map_face_uv_to_direction;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::passes::sky::CubeConstants;
use crate::shared::prelude::*;
use crate::shared::sun::sun_direction;
use spirv_std::spirv;

#[spirv(compute(threads(8, 8)))]
pub fn comp_cube_cs(
    #[spirv(descriptor_set = 0, binding = 0)] output_tex: &CubeFacesOut,
    #[spirv(uniform, descriptor_set = 0, binding = 1)] constants: &CubeConstants,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let width = constants.face_width;
    if px.x >= width || px.y >= width {
        return;
    }
    let uv = (px.xy().as_vec2() + Vec2::splat(0.5)) / width as f32;
    let dir = cube_map_face_uv_to_direction(px.z as usize, uv);
    let output = atmosphere_default(frame_constants, dir, sun_direction(frame_constants));

    unsafe { output_tex.write(px, output.extend(1.0)) };
}
