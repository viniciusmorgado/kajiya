//! Working color spaces for filtering and denoising, with alpha passed
//! through.
//!
//! Ported from kajiya's `working_color_space.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).

use crate::color::ycbcr::{srgb_to_ycbcr, ycbcr_to_srgb};
use crate::glam::{Vec4, Vec4Swizzles};
use crate::math::sqrt_vec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

/// Square-root compressed luma/chroma. Strong suppression: reduces noise in
/// very difficult cases, but introduces a lot of bias.
pub fn linear_rgb_to_crunched_luma_chroma(v: Vec4) -> Vec4 {
    let ycbcr = srgb_to_ycbcr(v.xyz());
    let k = ycbcr.x.sqrt() / ycbcr.x.max(1e-8);
    (ycbcr * k).extend(v.w)
}

pub fn crunched_luma_chroma_to_linear_rgb(v: Vec4) -> Vec4 {
    ycbcr_to_srgb(v.xyz() * v.x).extend(v.w)
}

pub fn linear_rgb_to_crunched_rgb(v: Vec4) -> Vec4 {
    sqrt_vec3(v.xyz()).extend(v.w)
}

pub fn crunched_rgb_to_linear_rgb(v: Vec4) -> Vec4 {
    (v.xyz() * v.xyz()).extend(v.w)
}

pub fn linear_rgb_to_linear_luma_chroma(v: Vec4) -> Vec4 {
    srgb_to_ycbcr(v.xyz()).extend(v.w)
}

pub fn linear_luma_chroma_to_linear_rgb(v: Vec4) -> Vec4 {
    ycbcr_to_srgb(v.xyz()).extend(v.w)
}

pub fn linear_rgb_to_linear_rgb(v: Vec4) -> Vec4 {
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn working_spaces_round_trip() {
        let c = Vec4::new(0.6, 0.3, 0.1, 0.5);
        let close = |a: Vec4, b: Vec4| (a - b).abs().max_element() < 2e-3;
        assert!(close(
            crunched_rgb_to_linear_rgb(linear_rgb_to_crunched_rgb(c)),
            c
        ));
        assert!(close(
            linear_luma_chroma_to_linear_rgb(linear_rgb_to_linear_luma_chroma(c)),
            c
        ));
        assert!(close(
            crunched_luma_chroma_to_linear_rgb(linear_rgb_to_crunched_luma_chroma(c)),
            c
        ));
        assert_eq!(linear_rgb_to_linear_rgb(c), c);
    }
}
