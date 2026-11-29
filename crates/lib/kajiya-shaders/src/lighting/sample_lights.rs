//! Samples one point on one triangle light per half-resolution pixel and
//! traces its visibility; `spatial_reuse_lights` then shades the pixels
//! from the samples of their neighbors.
//!
//! Ported from kajiya's `lighting/sample_lights.rgen.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).
//!
//! Bindings: 0 depth, 1 radiance output (`w` = 1 where a sample was
//! taken), 2 view-space light point + pdf output, 3 view-space light
//! normal output, 4 [`ExtentConstants`] (the G-buffer size). The triangle
//! lights are set 2, binding 2.

use crate::rtr::{OutTex, extent_of, hi_px_of};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::lights::{TriangleLight, sample_triangle_light};
use crate::shared::math::get_uv_i;
use crate::shared::passes::common::ExtentConstants;
use crate::shared::prelude::*;
use crate::shared::rt::{RayDesc, ShadowRayPayload};
use crate::shared::view_ray::ViewRayContext;
use crate::util::bindless::BindlessTextures;
use crate::util::blue_noise::blue_noise_for_pixel;
use crate::util::image::Tex2d;
use crate::util::rt::rt_is_shadowed;
use spirv_std::ray_tracing::AccelerationStructure;
use spirv_std::spirv;

#[spirv(ray_generation)]
pub fn sample_lights_rgen(
    #[spirv(descriptor_set = 0, binding = 0)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] out0_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 2)] out1_tex: &OutTex,
    #[spirv(descriptor_set = 0, binding = 3)] out2_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 4)] constants: &ExtentConstants,
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(storage_buffer, descriptor_set = 2, binding = 2)] triangle_lights: &[TriangleLight],
    #[spirv(descriptor_set = 3, binding = 0)] acceleration_structure: &AccelerationStructure,
    #[spirv(launch_id)] launch_id: UVec3,
    #[spirv(ray_payload)] shadow_payload: &mut ShadowRayPayload,
) {
    let gbuffer_tex_size = constants.output_tex_size;
    let px = launch_id.truncate();
    let hi_px = hi_px_of(
        px.as_ivec2(),
        frame_constants.halfres_subsample_offset(),
        extent_of(gbuffer_tex_size),
    );
    let depth_texel: Vec4 = depth_tex.fetch(hi_px);
    let depth = depth_texel.x;

    let light_count = frame_constants.triangle_light_count;

    // Not in kajiya, whose frame only runs this pass when there are
    // triangle lights: no lights, no samples.
    if depth == 0.0 || light_count == 0 {
        unsafe { out0_tex.write(px, Vec4::ZERO) };
        return;
    }

    let uv = get_uv_i(hi_px, gbuffer_tex_size);
    let view_ray_context = ViewRayContext::from_uv_and_depth(uv, depth, frame_constants);
    let shadow_ray_origin = view_ray_context.biased_secondary_ray_origin_ws();

    let urand3 = blue_noise_for_pixel(bindless_textures, px, frame_constants.frame_index).xyz();
    let urand = urand3.xy();

    let light_idx = ((urand3.z * light_count as f32) as u32) % light_count;
    let light_choice_pmf = 1.0 / light_count as f32;

    let triangle_light = triangle_lights[light_idx as usize];
    let light_sample = sample_triangle_light(triangle_light.as_triangle(), urand);
    let to_light_ws = light_sample.pos - shadow_ray_origin;
    let dist_to_light = to_light_ws.length();

    let is_shadowed = rt_is_shadowed(
        acceleration_structure,
        RayDesc::new(
            shadow_ray_origin,
            to_light_ws / dist_to_light.max(1e-8),
            0.0,
            dist_to_light - 1e-4,
        ),
        shadow_payload,
    );

    let radiance = if is_shadowed {
        Vec3::ZERO
    } else {
        triangle_light.radiance()
    };

    unsafe {
        out0_tex.write(px, radiance.extend(1.0));
        out1_tex.write(
            px,
            (view_ray_context.ray_hit_vs() + frame_constants.direction_world_to_view(to_light_ws))
                .extend(light_sample.pdf.value * light_choice_pmf),
        );
        out2_tex.write(
            px,
            frame_constants
                .direction_world_to_view(light_sample.normal)
                .extend(0.0),
        );
    }
}
