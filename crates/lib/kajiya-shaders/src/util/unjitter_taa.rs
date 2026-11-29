//! Upsampling reconstruction of a jittered image for temporal
//! anti-aliasing.
//!
//! Ported from kajiya's `unjitter_taa.hlsl` (Embark Studios,
//! MIT OR Apache-2.0). The kernels (`sinc`, `lanczos`) are in
//! `crate::shared::curve`.

use crate::shared::prelude::*;
use crate::util::image::Tex2d;

#[derive(Clone, Copy)]
pub struct UnjitteredSampleInfo {
    pub color: Vec4,
    /// Sum of the reconstruction weights.
    pub coverage: f32,
    /// Neighborhood mean and mean of squares (wider, smoother weights).
    pub ex: Vec3,
    pub ex2: Vec3,
}

/// A 3x3 reconstruction at kernel scale 1 (kajiya's `sample_image_unjitter_taa`
/// with `kernel_half_width_pixels` 1), and the
/// color and coverage of a second 3x3 kernel at `second_kernel_scale`, from a
/// single fetch of the 3x3 (the TAA uses both, a sharp and a blurry
/// reconstruction of the same texels).
#[allow(clippy::too_many_arguments)]
pub fn sample_image_unjitter_taa_two_scales(
    img: &Tex2d,
    img_size: IVec2,
    output_px: IVec2,
    output_tex_size: Vec2,
    sample_offset_pixels: Vec2,
    second_kernel_scale: f32,
    remap: impl Fn(Vec4) -> Vec4,
) -> (UnjitteredSampleInfo, Vec4, f32) {
    let input_tex_size = img_size.as_vec2();
    let input_resolution_scale = input_tex_size / output_tex_size;
    let base_src_px =
        ((output_px.as_vec2() + Vec2::splat(0.5)) * input_resolution_scale).as_ivec2();

    let dst_sample_loc = output_px.as_vec2() + Vec2::splat(0.5);
    let base_src_sample_loc =
        (base_src_px.as_vec2() + Vec2::splat(0.5) + sample_offset_pixels * Vec2::new(1.0, -1.0))
            / input_resolution_scale;

    let mut res = Vec4::ZERO;
    let mut ex = Vec3::ZERO;
    let mut ex2 = Vec3::ZERO;
    let mut dev_wt_sum = 0.0;
    let mut wt_sum = 0.0;
    let mut res2 = Vec4::ZERO;
    let mut wt_sum2 = 0.0;

    let mut y = -1;
    while y <= 1 {
        let mut x = -1;
        while x <= 1 {
            let offset = IVec2::new(x, y);
            let src_px = base_src_px + offset;
            let src_sample_loc = base_src_sample_loc + offset.as_vec2() / input_resolution_scale;

            let col = remap(img.fetch(src_px));

            // Scale 1 (`kernel_distance_mult` 1).
            let sample_center_offset = (src_sample_loc - dst_sample_loc) * 1.0;
            let dist2 = sample_center_offset.dot(sample_center_offset);
            let dev_wt = (-dist2 * input_resolution_scale.x).exp2();
            let wt = (-10.0 * dist2 * input_resolution_scale.x).exp2();
            res += col * wt;
            wt_sum += wt;
            ex += col.xyz() * dev_wt;
            ex2 += col.xyz() * col.xyz() * dev_wt;
            dev_wt_sum += dev_wt;

            // The second scale.
            let offset2 = (src_sample_loc - dst_sample_loc) * second_kernel_scale;
            let dist2_2 = offset2.dot(offset2);
            let wt2 = (-10.0 * dist2_2 * input_resolution_scale.x).exp2();
            res2 += col * wt2;
            wt_sum2 += wt2;

            x += 1;
        }
        y += 1;
    }

    (
        UnjitteredSampleInfo {
            color: res,
            coverage: wt_sum,
            ex: ex / dev_wt_sum,
            ex2: ex2 / dev_wt_sum,
        },
        res2,
        wt_sum2,
    )
}
