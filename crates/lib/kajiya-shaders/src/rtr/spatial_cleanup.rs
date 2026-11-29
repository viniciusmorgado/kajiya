//! Spatial cleanup of the temporally filtered reflections where the
//! history is short (fewer than 8 samples): a small depth- and
//! normal-aware blur with taps from the spatial resolve offset table,
//! wider for fewer samples.
//!
//! Ported from kajiya's `rtr/spatial_cleanup.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).
//!
//! Bindings: 0 input (temporal filter output), 1 depth, 2 geometric
//! normal, 3 output, 4 [`SpatialResolveConstants`] (kajiya passes only the
//! offset table; the extent bounds the dispatch here).

use super::{OutTex, extent_of, in_bounds, load};
use crate::shared::frame_constants::FrameConstants;
use crate::shared::passes::rtr::SpatialResolveConstants;
use crate::shared::prelude::*;
use crate::shared::view_ray::depth_to_view_z;
use crate::shared::working_color_space::{crunched_rgb_to_linear_rgb, linear_rgb_to_crunched_rgb};
use crate::util::image::Tex2d;
use spirv_std::spirv;

const SHUFFLE_SUBPIXELS: bool = true;

#[spirv(compute(threads(8, 8)))]
pub fn spatial_cleanup_cs(
    #[spirv(descriptor_set = 0, binding = 0)] input_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] geometric_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] output_tex: &OutTex,
    #[spirv(uniform, descriptor_set = 0, binding = 4)] constants: &SpatialResolveConstants,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let extent = extent_of(constants.output_tex_size);
    let px = px.truncate().as_ivec2();
    if !in_bounds(px, extent) {
        return;
    }

    let center: Vec4 = input_tex.fetch(px);
    let center_depth_texel: Vec4 = depth_tex.fetch(px);
    let center_depth = center_depth_texel.x;
    let center_sample_count = center.w;

    let min_sample_count = 8.0;

    if center_sample_count >= min_sample_count || center_depth == 0.0 {
        unsafe { output_tex.write(px, center) };
        return;
    }

    let center_normal_texel: Vec4 = geometric_normal_tex.fetch(px);
    let center_normal_vs = center_normal_texel.xyz() * 2.0 - Vec3::ONE;

    // TODO: project the BRDF lobe footprint; this only works for certain
    // roughness ranges
    let filter_radius_ss = 0.5 * frame_constants.view_constants.view_to_clip.y_axis.y
        / -depth_to_view_z(center_depth, frame_constants);
    let filter_idx = (filter_radius_ss * 7.0).clamp(0.0, 7.0) as u32;

    let mut vsum = Vec3::ZERO;
    let mut wsum = 0.0;

    let sample_count = ((8.0 - center_sample_count / 2.0) as i32)
        .clamp((min_sample_count / 4.0) as i32, min_sample_count as i32)
        as u32;
    let kernel_scale = if center_sample_count < 4.0 { 2 } else { 1 };
    let px_idx_in_quad = ((((px.x & 1) | ((px.y & 1) * 2)) as u32)
        .wrapping_add(if SHUFFLE_SUBPIXELS { 1 } else { 0 } * frame_constants.frame_index))
        & 3;

    let mut sample_i = 0;
    while sample_i < sample_count {
        // TODO: precalculate temporal variants
        let offset = constants.spatial_resolve_offsets
            [((px_idx_in_quad * 16 + sample_i) + 64 * filter_idx) as usize];
        let sample_px = px + IVec2::new(offset.x, offset.y) * kernel_scale;

        let neigh = linear_rgb_to_crunched_rgb(load(input_tex, sample_px, extent)).xyz();
        let sample_depth = load(depth_tex, sample_px, extent).x;
        let sample_normal_vs =
            load(geometric_normal_tex, sample_px, extent).xyz() * 2.0 - Vec3::ONE;

        // TODO: BRDF-based weights
        let mut w =
            (-50.0 * (center_normal_vs.z * (center_depth / sample_depth - 1.0)).abs()).exp2();
        let dp = center_normal_vs.dot(sample_normal_vs).clamp(0.0, 1.0);
        w *= dp * dp * dp;

        vsum += neigh * w;
        wsum += w;
        sample_i += 1;
    }

    unsafe { output_tex.write(px, crunched_rgb_to_linear_rgb((vsum / wsum).extend(1.0))) };
}
