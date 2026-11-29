//! egui meshes: positions in points, premultiplied gamma-space (sRGB-encoded)
//! vertex colors, and one texture per draw.
//!
//! Colors stay in gamma space end to end, like egui expects: the texture is
//! sampled raw from a UNORM image holding egui's sRGB-encoded bytes,
//! multiplied by the vertex color and blended (premultiplied) into a UNORM
//! target. For an sRGB target the result is decoded to linear first, so the
//! hardware encoding gives back the same values.

use crate::shared::color::srgb_eotf;
use crate::shared::passes::ui::EguiConstants;
use crate::shared::prelude::*;
use spirv_std::{Image, Sampler, spirv};

type Tex2d = Image!(2D, type = f32, sampled = true);

#[spirv(vertex)]
pub fn egui_vs(
    position: Vec2,
    uv: Vec2,
    color: Vec4,
    #[spirv(push_constant)] constants: &EguiConstants,
    #[spirv(position)] out_position: &mut Vec4,
    out_uv: &mut Vec2,
    out_color: &mut Vec4,
) {
    // Points to clip space; (0, 0) is the top left corner, with a viewport
    // that is not flipped.
    let ndc = 2.0 * position / constants.screen_size_points - Vec2::ONE;
    *out_position = ndc.extend(0.0).extend(1.0);
    *out_uv = uv;
    *out_color = color;
}

#[spirv(fragment)]
pub fn egui_fs(
    uv: Vec2,
    color: Vec4,
    #[spirv(push_constant)] constants: &EguiConstants,
    #[spirv(descriptor_set = 0, binding = 0)] texture: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 32)] sampler_lnc: &Sampler,
    #[spirv(descriptor_set = 0, binding = 33)] sampler_nnc: &Sampler,
    output: &mut Vec4,
) {
    let texel: Vec4 = if constants.nearest_filter != 0 {
        texture.sample(*sampler_nnc, uv)
    } else {
        texture.sample(*sampler_lnc, uv)
    };
    let gamma = color * texel;
    *output = if constants.linear_output != 0 {
        srgb_eotf(gamma.truncate()).extend(gamma.w)
    } else {
        gamma
    };
}
