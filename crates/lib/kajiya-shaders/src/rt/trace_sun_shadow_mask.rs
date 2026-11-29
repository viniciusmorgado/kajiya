//! One shadow ray per pixel towards a point of the sun disk.
//!
//! Ported from kajiya's `rt/trace_sun_shadow_mask.rgen.hlsl` (Embark
//! Studios, MIT OR Apache-2.0).
//!
//! Bindings: 0 depth, 1 view-space geometric normal, 2 output (R8).

use crate::shared::frame_constants::FrameConstants;
use crate::shared::math::consts::FLT_MAX;
use crate::shared::math::uv_to_cs;
use crate::shared::prelude::*;
use crate::shared::rt::{RayDesc, ShadowRayPayload};
use crate::shared::sun::sample_sun_direction;
use crate::util::bindless::BindlessTextures;
use crate::util::blue_noise::blue_noise_for_pixel;
use crate::util::image::Tex2d;
use crate::util::rt::rt_is_shadowed;
use spirv_std::ray_tracing::AccelerationStructure;
use spirv_std::{Image, spirv};

const USE_SOFT_SHADOWS: bool = true;

#[spirv(ray_generation)]
pub fn trace_sun_shadow_mask_rgen(
    #[spirv(descriptor_set = 0, binding = 0)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] geometric_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(descriptor_set = 3, binding = 0)] acceleration_structure: &AccelerationStructure,
    #[spirv(launch_id)] launch_id: UVec3,
    #[spirv(launch_size)] launch_size: UVec3,
    #[spirv(ray_payload)] payload: &mut ShadowRayPayload,
) {
    let px = launch_id.truncate();
    let pixel_center = px.as_vec2() + Vec2::splat(0.5);
    let uv = pixel_center / launch_size.truncate().as_vec2();

    let depth: Vec4 = depth_tex.fetch(px);
    let z_over_w = depth.x;
    if z_over_w == 0.0 {
        unsafe { output_tex.write(px, Vec4::ONE) };
        return;
    }

    let view_constants = &frame_constants.view_constants;
    let pt_cs = uv_to_cs(uv).extend(z_over_w).extend(1.0);
    let mut pt_vs = view_constants.sample_to_view * pt_cs;
    let mut pt_ws = view_constants.view_to_world * pt_vs;
    pt_ws /= pt_ws.w;
    pt_vs /= pt_vs.w;

    let normal_texel: Vec4 = geometric_normal_tex.fetch(px);
    let normal_vs = normal_texel.xyz() * 2.0 - Vec3::ONE;
    let normal_ws = (view_constants.view_to_world * normal_vs.extend(0.0)).xyz();

    let bias_amount = (-pt_vs.z + pt_ws.xyz().length()) * 1e-5;
    let ray_origin = pt_ws.xyz() + normal_ws * bias_amount;

    let urand = blue_noise_for_pixel(bindless_textures, px, frame_constants.frame_index).xy();
    let is_shadowed = rt_is_shadowed(
        acceleration_structure,
        RayDesc::new(
            ray_origin,
            sample_sun_direction(frame_constants, urand, USE_SOFT_SHADOWS),
            0.0,
            FLT_MAX,
        ),
        payload,
    );

    let value = if is_shadowed { 0.0 } else { 1.0 };
    unsafe { output_tex.write(px, Vec4::splat(value)) };
}
