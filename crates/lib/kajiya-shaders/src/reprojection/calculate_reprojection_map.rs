//! The reprojection map: per pixel, the UV offset to the previous frame,
//! the validity of the four bilinear taps there, and an accuracy estimate.
//! Validity follows "Fast Denoising with Self Stabilizing Recurrent Blurs".
//!
//! Ported from kajiya's `calculate_reprojection_map.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).
//!
//! Output texel: `(uv_diff.xy, validity, accuracy)`. Validity packs the four
//! tap flags as `(1, 2, 4, 8) / 15`; accuracy is `-1` for off-screen
//! reprojections.

use crate::shared::bilinear::Bilinear;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::math::{cs_to_uv, get_uv_u, smoothstep, step, uv_to_cs};
use crate::shared::passes::common::ExtentConstants;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{Image, Sampler, spirv};

fn in_bounds(px: IVec2, size: IVec2) -> f32 {
    (px.x >= 0 && px.y >= 0 && px.x < size.x && px.y < size.y) as u32 as f32
}

#[spirv(compute(threads(8, 8)))]
pub fn calculate_reprojection_map_cs(
    #[spirv(descriptor_set = 0, binding = 0)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] geometric_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] prev_depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] velocity_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(uniform, descriptor_set = 0, binding = 5)] constants: &ExtentConstants,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_nnc: &Sampler,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let output_tex_size = constants.output_tex_size;
    let size = output_tex_size.xy();
    if px.x >= size.x as u32 || px.y >= size.y as u32 {
        return;
    }
    let view = &frame_constants.view_constants;
    let uv = get_uv_u(px, output_tex_size);

    let depth_texel: Vec4 = depth_tex.fetch(px);
    let depth = depth_texel.x;

    if depth == 0.0 {
        // Sky: only the camera motion matters.
        let pos_cs = uv_to_cs(uv).extend(0.0).extend(1.0);
        let pos_vs = view.clip_to_view * pos_cs;
        let prev_cs = view.view_to_clip * pos_vs;
        let prev_pcs = view.clip_to_prev_clip * prev_cs;

        let prev_uv = cs_to_uv(prev_pcs.xy());
        let uv_diff = prev_uv - uv;

        unsafe { output_tex.write(px, uv_diff.extend(0.0).extend(0.0)) };
        return;
    }

    let normal_texel: Vec4 = geometric_normal_tex.fetch(px);
    let normal_vs = normal_texel.xyz() * 2.0 - Vec3::ONE;
    let normal_pvs = (view.prev_clip_to_prev_view
        * (view.clip_to_prev_clip * (view.view_to_clip * normal_vs.extend(0.0))))
    .xyz();

    let pos_cs = uv_to_cs(uv).extend(depth).extend(1.0);
    let pos_vs = view.clip_to_view * pos_cs;
    let dist_to_point = -(pos_vs.z / pos_vs.w);

    let velocity: Vec4 = velocity_tex.fetch(px);
    let prev_vs = pos_vs / pos_vs.w + velocity.xyz().extend(0.0);

    let prev_cs = view.view_to_clip * prev_vs;
    let prev_pcs = view.clip_to_prev_clip * prev_cs;

    let prev_uv = cs_to_uv(prev_pcs.xy() / prev_pcs.w);
    let mut uv_diff = prev_uv - uv;

    // Account for the quantization of `uv_diff` in R16G16B16A16_SNORM, so
    // the validity is calculated for the pixels users will actually read.
    uv_diff = (uv_diff * 32767.0 + Vec2::splat(0.5)).floor() / 32767.0;
    let prev_uv = uv + uv_diff;

    let mut prev_pvs = view.prev_clip_to_prev_view * prev_pcs;
    prev_pvs /= prev_pvs.w;

    // Departure from the paper: the distance increase with depth is simply
    // `normal_vs.z`, biased so that grazing angles have a sharper cutoff.
    let plane_dist_prev_dz = normal_vs.z.min(-0.2);

    let bilinear_at_prev = Bilinear::new(prev_uv, size);
    let prev_gather_uv = (bilinear_at_prev.origin + Vec2::ONE) / size;
    let prev_depth: Vec4 = prev_depth_tex.gather(*sampler_nnc, prev_gather_uv, 0);
    // HLSL `.wzxy`: gather returns the taps counter-clockwise from (0, 1).
    let prev_depth = Vec4::new(prev_depth.w, prev_depth.z, prev_depth.x, prev_depth.y);

    // HLSL `prev_clip_to_prev_view._43`: row 3, column 2.
    let prev_view_z = Vec4::ONE / (prev_depth * -view.prev_clip_to_prev_view.z_axis.w);

    // Departure from the paper: linear offset from zero distance at the
    // previous position instead of scaling.
    let quad_dists = (plane_dist_prev_dz * (prev_view_z - Vec4::splat(prev_pvs.z))).abs();

    // Resolution-dependent; tweaked for 1080p.
    let acceptance_threshold = 0.001 * (1080.0 / output_tex_size.y);

    // Reduce strictness at grazing angles, where distances grow due to
    // perspective.
    let pos_vs_norm = (pos_vs.xyz() / pos_vs.w).normalize();
    let ndotv = normal_vs.dot(pos_vs_norm);
    let prev_ndotv = normal_pvs.dot(prev_pvs.xyz().normalize());

    let threshold = acceptance_threshold * dist_to_point / -ndotv;
    let isize = size.as_ivec2();
    let quad_validity = Vec4::new(
        step(quad_dists.x, threshold) * in_bounds(bilinear_at_prev.px0(), isize),
        step(quad_dists.y, threshold) * in_bounds(bilinear_at_prev.px1(), isize),
        step(quad_dists.z, threshold) * in_bounds(bilinear_at_prev.px2(), isize),
        step(quad_dists.w, threshold) * in_bounds(bilinear_at_prev.px3(), isize),
    );

    let validity = quad_validity.dot(Vec4::new(1.0, 2.0, 4.0, 8.0)) / 15.0;

    // Reprojection of surfaces which were grazing to the camera smears any
    // noise or features on them, which is then slow to converge.
    let mut accuracy = smoothstep(0.8, 0.95, prev_ndotv / ndotv);

    // Mark off-screen reprojections.
    if prev_uv.clamp(Vec2::ZERO, Vec2::ONE) != prev_uv {
        accuracy = -1.0;
    }

    unsafe { output_tex.write(px, Vec4::new(uv_diff.x, uv_diff.y, validity, accuracy)) };
}
