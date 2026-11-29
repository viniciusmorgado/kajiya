//! Ray-traced reflections: half-resolution reflection rays (or the diffuse
//! GI candidates on rough surfaces), validated and reused with ReSTIR,
//! resolved at full resolution with a ratio estimator over the
//! neighborhood, then filtered temporally and spatially.
//!
//! Ported from kajiya's `rtr/*.hlsl` (Embark Studios, MIT OR Apache-2.0);
//! the settings and the ray origin encoding are
//! `crate::shared::passes::rtr`. kajiya compiles
//! `USE_WORLD_RADIANCE_CACHE 0`, so the far-field (world radiance cache)
//! paths are dropped here; the world radiance cache binding is still
//! declared by the ray generation shaders' pipelines (unused, so omitted
//! from the entry points).
//!
//! This module holds the helpers the entry points share: image types and
//! bounds-checked loads (kajiya relies on out-of-bounds fetches returning
//! zero, which Vulkan does not guarantee without robustness).

pub mod reflection;
pub mod reflection_trace_common;
pub mod reflection_validate;
pub mod resolve;
pub mod rtr_restir_temporal;
pub mod spatial_cleanup;
pub mod temporal_filter;

use crate::shared::gbuffer::GbufferDataPacked;
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::Image;

/// A float storage image.
pub type OutTex = Image!(2D, type = f32, sampled = false);
/// A sampled `u32` image.
pub type UTex2d = Image!(2D, type = u32, sampled = true);
/// A `u32` storage image.
pub type UOutTex = Image!(2D, type = u32, sampled = false);

/// Large enough to mean "far away" and small enough so that the hit
/// points/vectors fit within fp16.
pub const SKY_DIST: f32 = 1e4;

pub fn in_bounds(px: IVec2, size: IVec2) -> bool {
    px.x >= 0 && px.y >= 0 && px.x < size.x && px.y < size.y
}

/// `tex[px]`, or zero outside the image (HLSL's out-of-bounds fetch).
pub fn load(tex: &Tex2d, px: IVec2, size: IVec2) -> Vec4 {
    if in_bounds(px, size) {
        tex.fetch(px)
    } else {
        Vec4::ZERO
    }
}

/// [`load`] for `u32` images.
pub fn load_u(tex: &UTex2d, px: IVec2, size: IVec2) -> UVec4 {
    if in_bounds(px, size) {
        tex.fetch(px)
    } else {
        UVec4::ZERO
    }
}

/// [`load`] for storage images.
pub fn read_out(tex: &OutTex, px: IVec2, size: IVec2) -> Vec4 {
    if in_bounds(px, size) {
        tex.read(px)
    } else {
        Vec4::ZERO
    }
}

/// Writes `value` at `px` if it is inside the image (HLSL ignores
/// out-of-bounds writes).
pub fn write_out(tex: &OutTex, px: IVec2, size: IVec2, value: Vec4) {
    if in_bounds(px, size) {
        // SAFETY: bounds checked above.
        unsafe { tex.write(px, value) };
    }
}

/// [`write_out`] for `u32` images.
pub fn write_out_u(tex: &UOutTex, px: IVec2, size: IVec2, value: UVec4) {
    if in_bounds(px, size) {
        // SAFETY: bounds checked above.
        unsafe { tex.write(px, value) };
    }
}

/// The packed G-buffer stored as the bits of an RGBA32F texel.
pub fn gbuffer_from_texel(v: Vec4) -> GbufferDataPacked {
    GbufferDataPacked {
        v: UVec4::new(v.x.to_bits(), v.y.to_bits(), v.z.to_bits(), v.w.to_bits()),
    }
}

/// The extent of an image of size `tex_size` (`[w, h, 1/w, 1/h]`).
pub fn extent_of(tex_size: Vec4) -> IVec2 {
    IVec2::new(tex_size.x as i32, tex_size.y as i32)
}

/// The extent of the half-resolution images of a full-resolution image
/// (rounded up, as `ImageDesc::half_res`).
pub fn half_extent_of(tex_size: Vec4) -> IVec2 {
    (extent_of(tex_size) + IVec2::ONE) / 2
}

/// The full-resolution pixel of a half-resolution one, clamped to the
/// image (with odd extents the last half-resolution pixel's sub-pixel can
/// fall outside).
pub fn hi_px_of(px: IVec2, subsample_offset: UVec2, full_extent: IVec2) -> IVec2 {
    (px * 2 + subsample_offset.as_ivec2()).min(full_extent - IVec2::ONE)
}

/// `(x & 0xffff, x >> 16)`: the pixel a reservoir's payload points at.
pub fn reservoir_payload_to_px(payload: u32) -> IVec2 {
    IVec2::new((payload & 0xffff) as i32, (payload >> 16) as i32)
}
