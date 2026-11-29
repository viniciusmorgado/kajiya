//! Reprojects the TAA history into the current frame, and finds the
//! velocity of the closest pixel in a 3x3 neighborhood.
//!
//! Ported from kajiya's `taa/reproject_history.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).

use super::decode_rgb;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::math::get_uv_u;
use crate::shared::passes::common::InputOutputExtentConstants;
use crate::shared::prelude::*;
use crate::util::image::{Tex2d, sample_catmull_rom_5tap};
use spirv_std::arch::subgroup_shuffle_xor;
use spirv_std::{Image, Sampler, spirv};

/// Skip the velocity dilation when velocities barely differ around the
/// pixel.
const APPROX_SKIP_DILATION: bool = true;

#[spirv(compute(threads(8, 8)))]
pub fn reproject_history_cs(
    #[spirv(descriptor_set = 0, binding = 0)] history_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] reprojection_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(descriptor_set = 0, binding = 4)] closest_velocity_output: &Image!(
         2D,
         type = f32,
         sampled = false
     ),
    #[spirv(uniform, descriptor_set = 0, binding = 5)] constants: &InputOutputExtentConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_llc: &Sampler,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.xy();
    let input_tex_size = constants.input_tex_size;
    let output_tex_size = constants.output_tex_size;

    let input_resolution_scale = input_tex_size.xy() / output_tex_size.xy();
    let reproj_px = ((px.as_vec2() + Vec2::splat(0.5)) * input_resolution_scale).as_uvec2();
    let reproj_ipx = reproj_px.as_ivec2();

    let uv = get_uv_u(px, output_tex_size);
    let mut closest_px = reproj_ipx;

    let fetch_vel = |offset: IVec2| -> Vec2 {
        let v: Vec4 = reprojection_tex.fetch(reproj_ipx + offset);
        v.xy()
    };

    let mut should_dilate = true;
    if APPROX_SKIP_DILATION {
        // The bounding box of velocities around this 3x3 region.
        let v = fetch_vel(IVec2::new(-1, -1));
        let mut vel_min = v;
        let mut vel_max = v;
        let v = fetch_vel(IVec2::new(1, -1));
        vel_min = vel_min.min(v);
        vel_max = vel_max.max(v);
        let v = fetch_vel(IVec2::new(-1, 1));
        vel_min = vel_min.min(v);
        vel_max = vel_max.max(v);
        let v = fetch_vel(IVec2::new(1, 1));
        vel_min = vel_min.min(v);
        vel_max = vel_max.max(v);

        let threshold = 0.1 * input_tex_size.zw().max((vel_max + vel_min).abs());
        let mut dilate = ((vel_max - vel_min).cmpgt(threshold).any()) as u32;

        // Only a few pixels were checked; dilate within the wave to reduce
        // the chance of missing something.
        dilate |= subgroup_shuffle_xor(dilate, 2);
        dilate |= subgroup_shuffle_xor(dilate, 16);
        should_dilate = dilate != 0;
    }

    // The velocity of the pixel closest to the camera, critical for
    // anti-aliased moving edges.
    if should_dilate {
        let d: Vec4 = depth_tex.fetch(reproj_ipx);
        let mut reproj_depth = d.x;
        let k = 1;
        let mut y = -k;
        while y <= k {
            let mut x = -k;
            while x <= k {
                let offset = IVec2::new(x, y);
                let d: Vec4 = depth_tex.fetch(reproj_ipx + offset);
                if d.x > reproj_depth {
                    reproj_depth = d.x;
                    closest_px = reproj_ipx + offset;
                }
                x += 1;
            }
            y += 1;
        }
    }

    let reproj: Vec4 = reprojection_tex.fetch(closest_px);
    let reproj_xy = reproj.xy();
    unsafe { closest_velocity_output.write(px, reproj_xy.extend(0.0).extend(0.0)) };
    let history_uv = uv + reproj_xy;

    let pre_exposure_delta = frame_constants.pre_exposure_delta;
    let history_packed = sample_catmull_rom_5tap(
        history_tex,
        sampler_llc,
        history_uv,
        output_tex_size.xy(),
        |v| decode_rgb(v.xyz() * pre_exposure_delta).extend(v.w),
    );

    let history = history_packed.xyz();
    let history_coverage = history_packed.w.max(0.0);

    unsafe { output_tex.write(px, history.extend(history_coverage)) };
}
