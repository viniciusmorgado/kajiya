//! Ray-traced diffuse GI with ReSTIR: half-resolution candidate rays
//! (shaded with the sun, emissive and triangle lights, and the irradiance
//! cache), path validation interleaved with tracing, temporal and spatial
//! reservoir resampling, a full-resolution resolve, and temporal and
//! spatial filters.
//!
//! Ported from kajiya's `rtdgi/*.hlsl` (Embark Studios, MIT OR Apache-2.0).
//! The settings and the shared encodings are
//! `crate::shared::passes::rtdgi`; the renderer side is its
//! `passes::rt::rtdgi`.
//!
//! As in kajiya, the world radiance cache is compiled out
//! (`USE_WORLD_RADIANCE_CACHE 0`), and so is the raymarched color bounce of
//! the spatial passes (`RTDGI_RESTIR_SPATIAL_USE_RAYMARCH_COLOR_BOUNCE`):
//! their bindings are declared by the renderer but not by the shaders.
//!
//! Image bounds: the shader build has no robustness, so every load that
//! kajiya lets fall outside an image (where HLSL returns zero) goes through
//! [`load`] / [`load_u`], which return zero there as HLSL does. The
//! full-resolution pixel of a half-resolution one ([`hi_px`]) is clamped to
//! the image, as `half_res::extract_half_res_depth` does, so both agree on
//! odd extents.

pub mod diffuse_trace_common;
pub mod diffuse_validate;
pub mod fullres_reproject;
pub mod occlusion_raymarch;
pub mod restir_check;
pub mod restir_resolve;
pub mod restir_spatial;
pub mod restir_temporal;
pub mod spatial_filter;
pub mod temporal_filter;
pub mod temporal_validity_integrate;
pub mod trace_diffuse;

use crate::shared::frame_constants::FrameConstants;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::Image;

/// A storage image of floats.
pub type OutTex = Image!(2D, type = f32, sampled = false);
/// A sampled image of unsigned integers (the reservoir formats).
pub type UTex2d = Image!(2D, type = u32, sampled = true);
/// A storage image of unsigned integers.
pub type UOutTex = Image!(2D, type = u32, sampled = false);

/// HLSL `Texture2D::operator[]`: zero outside of the image (of `size`).
pub fn load(tex: &Tex2d, px: IVec2, size: IVec2) -> Vec4 {
    if px.x >= 0 && px.y >= 0 && px.x < size.x && px.y < size.y {
        tex.fetch(px)
    } else {
        Vec4::ZERO
    }
}

/// [`load`] for unsigned integer images.
pub fn load_u(tex: &UTex2d, px: IVec2, size: IVec2) -> UVec4 {
    if px.x >= 0 && px.y >= 0 && px.x < size.x && px.y < size.y {
        tex.fetch(px)
    } else {
        UVec4::ZERO
    }
}

/// Integer size of a `(w, h, 1/w, 1/h)` constant.
pub fn isize_of(tex_size: Vec4) -> IVec2 {
    tex_size.xy().as_ivec2()
}

/// The half-resolution size of a full-resolution `(w, h, 1/w, 1/h)`
/// (rounded up, as `ImageDesc::half_res`).
pub fn half_isize_of(full_tex_size: Vec4) -> IVec2 {
    (isize_of(full_tex_size) + IVec2::ONE) / 2
}

/// The full-resolution pixel a half-resolution pixel samples this frame
/// (HLSL `px * 2 + HALFRES_SUBSAMPLE_OFFSET`), clamped to the image.
pub fn hi_px(px: UVec2, frame_constants: &FrameConstants, full_tex_size: Vec4) -> UVec2 {
    (px * 2 + frame_constants.halfres_subsample_offset())
        .min(full_tex_size.xy().as_uvec2() - UVec2::ONE)
}

pub fn reservoir_payload_to_px(payload: u32) -> UVec2 {
    UVec2::new(payload & 0xffff, payload >> 16)
}

/// HLSL `saturate`, which maps NaN to zero (`clamp` would keep it).
pub fn saturate_nan0(x: f32) -> f32 {
    if x > 0.0 {
        if x < 1.0 { x } else { 1.0 }
    } else {
        0.0
    }
}

/// HLSL `smoothstep` with [`saturate_nan0`] (NaN maps to zero, as in HLSL).
/// `edge0 > edge1` is allowed.
pub fn smoothstep_nan0(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = saturate_nan0((x - edge0) / (edge1 - edge0));
    t * t * (3.0 - 2.0 * t)
}

/// HLSL `clamp(x, lo, hi)` (`min(max(x, lo), hi)`): NaN maps to `lo`.
pub fn clamp_nan_lo(x: f32, lo: f32, hi: f32) -> f32 {
    if x > lo {
        if x < hi { x } else { hi }
    } else {
        lo
    }
}
