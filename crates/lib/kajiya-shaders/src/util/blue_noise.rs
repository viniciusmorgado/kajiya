//! Blue noise texture lookup.
//!
//! Ported from kajiya's `blue_noise.hlsl` (Embark Studios,
//! MIT OR Apache-2.0). The table-driven sampler is
//! `crate::shared::blue_noise::blue_noise_sampler`.

use crate::shared::constants::bindless::LUT_BLUE_NOISE_256_LDR_RGBA_0;
use crate::shared::prelude::*;
use crate::shared::sampling::r2_sequence;
use crate::util::bindless::{BindlessTextures, bindless_texture};

/// Blue noise for pixel `px` and frame/sample `n`, offset across `n` by the
/// R2 sequence. The texture is RGBA8, so the result is quantized to
/// `[0.5/256, 255.5/256]`.
pub fn blue_noise_for_pixel(textures: &BindlessTextures, px: UVec2, n: u32) -> Vec4 {
    const TEX_DIMS: UVec2 = UVec2::new(256, 256);
    let offset = (r2_sequence(n) * TEX_DIMS.as_vec2()).as_uvec2();
    let v: Vec4 = bindless_texture(textures, LUT_BLUE_NOISE_256_LDR_RGBA_0)
        .fetch((px.wrapping_add(offset)) % TEX_DIMS);
    v * (255.0 / 256.0) + Vec4::splat(0.5 / 256.0)
}
