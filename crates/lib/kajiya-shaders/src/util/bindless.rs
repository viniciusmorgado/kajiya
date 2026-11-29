//! Bindless texture access and the lookups of the fixed LUT slots.
//!
//! Ported from kajiya's `bindless_textures.hlsl`, `brdf_lut.hlsl`,
//! `layered_brdf.hlsl` and the Bezold-Brücke LUT of `post_combine.hlsl`
//! (Embark Studios, MIT OR Apache-2.0).
//!
//! An entry point declares the array itself, e.g.
//! `#[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures`
//! (see `crate::shared::constants::bindless`), and passes it here.

use crate::shared::brdf::{SpecularBrdf, brdf_fg_lut_uv};
use crate::shared::color::display_transform::display_transform_srgb;
use crate::shared::constants::bindless::{LUT_BEZOLD_BRUCKE, LUT_BRDF_FG};
use crate::shared::gbuffer::GbufferData;
use crate::shared::layered_brdf::{LayeredBrdf, SpecularBrdfEnergyPreservation};
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::{RuntimeArray, Sampler};

/// The bindless texture array (set 1, binding 3).
pub type BindlessTextures = RuntimeArray<Tex2d>;

/// Texture `index` of the bindless array.
#[inline]
pub fn bindless_texture(textures: &BindlessTextures, index: u32) -> &Tex2d {
    // SAFETY: indices come from the renderer's texture table, which only
    // hands out slots it has written.
    unsafe { textures.index(index as usize) }
}

/// The GGX FG LUT at `(ndotv, roughness)`; `sampler_lnc` is the
/// linear/nearest-mip/clamp sampler.
pub fn sample_fg_lut(
    textures: &BindlessTextures,
    sampler_lnc: &Sampler,
    ndotv: f32,
    roughness: f32,
) -> Vec3 {
    let v: Vec4 = bindless_texture(textures, LUT_BRDF_FG).sample_by_lod(
        *sampler_lnc,
        brdf_fg_lut_uv(ndotv, roughness),
        0.0,
    );
    v.xyz()
}

/// HLSL `SpecularBrdfEnergyPreservation::from_brdf_ndotv`.
pub fn specular_energy_preservation(
    textures: &BindlessTextures,
    sampler_lnc: &Sampler,
    brdf: &SpecularBrdf,
    ndotv: f32,
) -> SpecularBrdfEnergyPreservation {
    let fg = sample_fg_lut(textures, sampler_lnc, ndotv, brdf.roughness);
    SpecularBrdfEnergyPreservation::from_brdf_ndotv_fg(brdf, fg)
}

/// HLSL `LayeredBrdf::from_gbuffer_ndotv`.
pub fn layered_brdf_from_gbuffer_ndotv(
    textures: &BindlessTextures,
    sampler_lnc: &Sampler,
    gbuffer: &GbufferData,
    ndotv: f32,
) -> LayeredBrdf {
    let fg = sample_fg_lut(textures, sampler_lnc, ndotv, gbuffer.roughness);
    LayeredBrdf::from_gbuffer_ndotv_fg(gbuffer, fg)
}

/// The Bezold-Brücke LUT at `coord`; `sampler_llr` is the
/// linear/linear/repeat sampler (the LUT coordinate wraps).
pub fn sample_bezold_brucke_lut(
    textures: &BindlessTextures,
    sampler_llr: &Sampler,
    coord: f32,
) -> Vec2 {
    let v: Vec4 = bindless_texture(textures, LUT_BEZOLD_BRUCKE).sample_by_lod(
        *sampler_llr,
        Vec2::new(coord, 0.5),
        0.0,
    );
    v.xy()
}

/// The display transform with the bindless Bezold-Brücke LUT.
pub fn display_transform_srgb_bindless(
    textures: &BindlessTextures,
    sampler_llr: &Sampler,
    input_stimulus: Vec3,
) -> Vec3 {
    display_transform_srgb(input_stimulus, |coord| {
        sample_bezold_brucke_lut(textures, sampler_llr, coord)
    })
}
