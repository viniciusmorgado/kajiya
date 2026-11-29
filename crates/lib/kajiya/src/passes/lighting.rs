//! Deferred lighting of the G-buffer (kajiya's `deferred.rs`), and the
//! extension point of the ray-traced light sampling (kajiya's
//! `lighting.rs`, see [`super::rt::lighting`]).
//!
//! Derived from kajiya's `renderers/deferred.rs` (Embark Studios, MIT OR
//! Apache-2.0), with kajiya's bindings (including the irradiance cache and
//! world radiance cache, for their debug views) plus the screen-space AO,
//! for the sky ambient fallback of frames without ray tracing (see
//! `crate::shared::passes::lighting::LightGbufferConstants`).

use super::rt::ircache::IrcacheRenderState;
use super::rt::wrc::WrcRenderState;
use super::{GbufferDepth, extent_inv_extent};
use crate::shared::passes::lighting::LightGbufferConstants;
use kajiya_backend::Image;
use kajiya_backend::pipeline::DescriptorSet;
use kajiya_rg::{Handle, RenderGraph, SimpleRenderPass};

/// The lighting inputs other than the G-buffer.
pub struct LightGbufferInputs<'a> {
    /// Sun visibility (R8, 1 = lit).
    pub shadow_mask: &'a Handle<Image>,
    /// Specular indirect lighting (ray-traced reflections).
    pub rtr: &'a Handle<Image>,
    /// Diffuse indirect lighting (ray-traced GI).
    pub rtdgi: &'a Handle<Image>,
    pub sky_cube: &'a Handle<Image>,
    pub convolved_sky_cube: &'a Handle<Image>,
    /// Screen-space AO (R8).
    pub ssao: &'a Handle<Image>,
    /// The world radiance cache (or its dummy), for `debug_show_wrc`.
    pub wrc: &'a WrcRenderState,
}

/// The lighting options of one frame.
#[derive(Clone, Copy, Debug)]
pub struct LightGbufferOptions {
    /// `crate::shared::passes::lighting::shading_mode`.
    pub debug_shading_mode: u32,
    pub debug_show_wrc: bool,
    pub sky_ambient_fallback: bool,
}

/// Writes the lit image twice: into `temporal_output` (the radiance kept
/// for the next frame's screen-space passes) and `output` (what is shown,
/// which debug modes may replace).
#[allow(clippy::too_many_arguments)]
pub fn light_gbuffer(
    rg: &mut RenderGraph,
    gbuffer_depth: &GbufferDepth,
    inputs: LightGbufferInputs<'_>,
    ircache: &mut IrcacheRenderState,
    temporal_output: &mut Handle<Image>,
    output: &mut Handle<Image>,
    bindless_descriptor_set: DescriptorSet,
    options: LightGbufferOptions,
) {
    let gbuffer_desc = *gbuffer_depth.gbuffer.desc();
    SimpleRenderPass::new_compute(
        rg.add_pass("light gbuffer"),
        "lighting::light_gbuffer::light_gbuffer_cs",
    )
    .read(&gbuffer_depth.gbuffer)
    .read(&gbuffer_depth.depth)
    .read(inputs.shadow_mask)
    .read(inputs.rtr)
    .read(inputs.rtdgi)
    .bind_mut(ircache)
    .bind(inputs.wrc)
    .write(temporal_output)
    .write(output)
    .read(inputs.sky_cube)
    .read(inputs.convolved_sky_cube)
    .read(inputs.ssao)
    .constants(LightGbufferConstants {
        output_tex_size: extent_inv_extent(&gbuffer_desc),
        debug_shading_mode: options.debug_shading_mode,
        debug_show_wrc: options.debug_show_wrc as u32,
        use_sky_ambient_fallback: options.sky_ambient_fallback as u32,
        pad: 0,
    })
    .raw_descriptor_set(1, bindless_descriptor_set)
    .dispatch(gbuffer_desc.extent);
}
