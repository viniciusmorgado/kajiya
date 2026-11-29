//! Image sampling helpers.
//!
//! Ported from kajiya's `image.hlsl` (Embark Studios, MIT OR Apache-2.0).
//! HLSL's `Remap` template parameter is a closure here; pass
//! `core::convert::identity` for none.

pub use crate::shared::curve::cubic_hermite;
use crate::shared::prelude::*;
use spirv_std::{Image, Sampler};

pub type Tex2d = Image!(2D, type = f32, sampled = true);

/// 16-tap Catmull-Rom reconstruction of `tex` (of size `size`) at `uv`,
/// applying `remap` to every texel first (shadertoy.com/view/MllSzX).
/// Unlike the HLSL original, taps are clamped to the image.
pub fn sample_catmull_rom(tex: &Tex2d, size: Vec2, uv: Vec2, remap: impl Fn(Vec4) -> Vec4) -> Vec4 {
    let pixel = uv * size + Vec2::splat(0.5);
    let frc = pixel - pixel.floor();
    let ipixel = pixel.as_ivec2() - IVec2::ONE;
    let max_px = size.as_ivec2() - IVec2::ONE;
    let fetch = |offset: IVec2| -> Vec4 {
        let px = (ipixel + offset).clamp(IVec2::ZERO, max_px);
        let v: Vec4 = tex.fetch(px);
        remap(v)
    };

    let mut rows = [Vec4::ZERO; 4];
    let mut y = 0;
    while y < 4 {
        let yo = y as i32 - 1;
        rows[y] = cubic_hermite(
            fetch(IVec2::new(-1, yo)),
            fetch(IVec2::new(0, yo)),
            fetch(IVec2::new(1, yo)),
            fetch(IVec2::new(2, yo)),
            frc.x,
        );
        y += 1;
    }
    cubic_hermite(rows[0], rows[1], rows[2], rows[3], frc.y)
}

/// Catmull-Rom with bilinear taps: 9 taps with the corners, 5 without
/// (gist.github.com/TheRealMJP/c83b8c0f46b63f3a88a5986f4fa982b1).
/// `linear_sampler` must filter linearly.
pub fn sample_catmull_rom_approx(
    tex: &Tex2d,
    linear_sampler: &Sampler,
    uv: Vec2,
    tex_size: Vec2,
    use_corner_taps: bool,
    remap: impl Fn(Vec4) -> Vec4,
) -> Vec4 {
    // Center of the texel at [1, 1] of the 4x4 grid around `uv`.
    let sample_pos = uv * tex_size;
    let tex_pos1 = (sample_pos - Vec2::splat(0.5)).floor() + Vec2::splat(0.5);

    // Fractional offset to the sample, and the Catmull-Rom weights.
    let f = sample_pos - tex_pos1;
    let w0 = f * (Vec2::splat(-0.5) + f * (Vec2::ONE - 0.5 * f));
    let w1 = Vec2::ONE + f * f * (Vec2::splat(-2.5) + 1.5 * f);
    let w2 = f * (Vec2::splat(0.5) + f * (Vec2::splat(2.0) - 1.5 * f));
    let w3 = f * f * (Vec2::splat(-0.5) + 0.5 * f);

    // The middle two taps are merged into one bilinear tap.
    let w12 = w1 + w2;
    let offset12 = w2 / (w1 + w2);

    let tex_pos0 = (tex_pos1 - Vec2::ONE) / tex_size;
    let tex_pos3 = (tex_pos1 + Vec2::splat(2.0)) / tex_size;
    let tex_pos12 = (tex_pos1 + offset12) / tex_size;

    let tap = |x: f32, y: f32| -> Vec4 {
        let v: Vec4 = tex.sample_by_lod(*linear_sampler, Vec2::new(x, y), 0.0);
        remap(v)
    };

    let mut result = Vec4::ZERO;

    if use_corner_taps {
        result += tap(tex_pos0.x, tex_pos0.y) * w0.x * w0.y;
    }
    result += tap(tex_pos12.x, tex_pos0.y) * w12.x * w0.y;
    if use_corner_taps {
        result += tap(tex_pos3.x, tex_pos0.y) * w3.x * w0.y;
    }

    result += tap(tex_pos0.x, tex_pos12.y) * w0.x * w12.y;
    result += tap(tex_pos12.x, tex_pos12.y) * w12.x * w12.y;
    result += tap(tex_pos3.x, tex_pos12.y) * w3.x * w12.y;

    if use_corner_taps {
        result += tap(tex_pos0.x, tex_pos3.y) * w0.x * w3.y;
    }
    result += tap(tex_pos12.x, tex_pos3.y) * w12.x * w3.y;
    if use_corner_taps {
        result += tap(tex_pos3.x, tex_pos3.y) * w3.x * w3.y;
    }

    if !use_corner_taps {
        result /= w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    }

    result
}

/// [`sample_catmull_rom_approx`] with the corner taps.
pub fn sample_catmull_rom_9tap(
    tex: &Tex2d,
    linear_sampler: &Sampler,
    uv: Vec2,
    tex_size: Vec2,
    remap: impl Fn(Vec4) -> Vec4,
) -> Vec4 {
    sample_catmull_rom_approx(tex, linear_sampler, uv, tex_size, true, remap)
}

/// [`sample_catmull_rom_approx`] without the corner taps, renormalized.
pub fn sample_catmull_rom_5tap(
    tex: &Tex2d,
    linear_sampler: &Sampler,
    uv: Vec2,
    tex_size: Vec2,
    remap: impl Fn(Vec4) -> Vec4,
) -> Vec4 {
    sample_catmull_rom_approx(tex, linear_sampler, uv, tex_size, false, remap)
}
