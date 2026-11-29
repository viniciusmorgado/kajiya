//! Screen-space ambient occlusion / GI: a half-resolution horizon-based
//! pass, a spatial filter, an upsample to full resolution and a temporal
//! filter.
//!
//! Ported from kajiya's `ssgi/*.hlsl` (Embark Studios, MIT OR Apache-2.0),
//! with its Rust port `rust-shaders/src/ssgi.rs` as a reference.

pub mod spatial_filter;
#[allow(clippy::module_inception)]
pub mod ssgi;
pub mod temporal_filter;
pub mod upsample;

use crate::shared::prelude::*;
use crate::util::image::Tex2d;

/// HLSL `Texture2D::operator[]`: loads outside of the image (of `size`
/// texels) return zero. Sizes come from the pass constants: image size
/// queries need the `ImageQuery` capability, which the shader build does
/// not enable.
fn load(tex: &Tex2d, px: IVec2, size: IVec2) -> Vec4 {
    if px.x >= 0 && px.y >= 0 && px.x < size.x && px.y < size.y {
        tex.fetch(px)
    } else {
        Vec4::ZERO
    }
}
