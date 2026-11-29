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

#[derive(Clone, Copy)]
pub struct UnjitterSettings {
    pub kernel_scale: f32,
    pub kernel_half_width_pixels: i32,
}

impl Default for UnjitterSettings {
    fn default() -> Self {
        Self {
            kernel_scale: 1.0,
            kernel_half_width_pixels: 1,
        }
    }
}

impl UnjitterSettings {
    pub fn with_kernel_scale(mut self, v: f32) -> Self {
        self.kernel_scale = v;
        self
    }

    pub fn with_kernel_half_width_pixels(mut self, v: i32) -> Self {
        self.kernel_half_width_pixels = v;
        self
    }
}

/// Reconstructs output pixel `output_px` of an `output_tex_size` image from
/// `img` (`img_size` pixels, rendered with jitter `sample_offset_pixels`),
/// applying `remap` to every texel.
pub fn sample_image_unjitter_taa(
    img: &Tex2d,
    img_size: IVec2,
    output_px: IVec2,
    output_tex_size: Vec2,
    sample_offset_pixels: Vec2,
    settings: UnjitterSettings,
    remap: impl Fn(Vec4) -> Vec4,
) -> UnjitteredSampleInfo {
    let input_tex_size = img_size.as_vec2();
    let input_resolution_scale = input_tex_size / output_tex_size;
    let base_src_px =
        ((output_px.as_vec2() + Vec2::splat(0.5)) * input_resolution_scale).as_ivec2();

    // In pixel units of the destination (upsampled) image.
    let dst_sample_loc = output_px.as_vec2() + Vec2::splat(0.5);
    let base_src_sample_loc =
        (base_src_px.as_vec2() + Vec2::splat(0.5) + sample_offset_pixels * Vec2::new(1.0, -1.0))
            / input_resolution_scale;

    let mut res = Vec4::ZERO;
    let mut ex = Vec3::ZERO;
    let mut ex2 = Vec3::ZERO;
    let mut dev_wt_sum = 0.0;
    let mut wt_sum = 0.0;

    let kernel_distance_mult = settings.kernel_scale;

    let k = settings.kernel_half_width_pixels;
    let mut y = -k;
    while y <= k {
        let mut x = -k;
        while x <= k {
            let offset = IVec2::new(x, y);
            let src_px = base_src_px + offset;
            let src_sample_loc = base_src_sample_loc + offset.as_vec2() / input_resolution_scale;

            let col = remap(img.fetch(src_px));
            let sample_center_offset = (src_sample_loc - dst_sample_loc) * kernel_distance_mult;

            let dist2 = sample_center_offset.dot(sample_center_offset);

            let dev_wt = (-dist2 * input_resolution_scale.x).exp2();
            let wt = (-10.0 * dist2 * input_resolution_scale.x).exp2();

            res += col * wt;
            wt_sum += wt;

            ex += col.xyz() * dev_wt;
            ex2 += col.xyz() * col.xyz() * dev_wt;
            dev_wt_sum += dev_wt;
            x += 1;
        }
        y += 1;
    }

    UnjitteredSampleInfo {
        color: res,
        coverage: wt_sum,
        ex: ex / dev_wt_sum,
        ex2: ex2 / dev_wt_sum,
    }
}
