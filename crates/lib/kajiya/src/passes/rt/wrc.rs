//! The world radiance cache.
//!
//! Ported from kajiya's `renderers/wrc.rs` (Embark Studios, MIT OR
//! Apache-2.0): a coarse grid of radiance probes (sizes in
//! `crate::shared::passes::wrc`) traced from the TLAS into an
//! octahedral atlas, and its debug "see through" view.
//!
//! As in kajiya's frame, the cache is not traced by default: the frame
//! binds a 1x1 dummy atlas ([`allocate_dummy_output`]), and the ray-traced
//! passes have their world radiance cache paths compiled out. The debug
//! views (`RendererSettings::debug.show_wrc` in the lighting pass, and
//! `DebugSettings::wrc_see_through`, kajiya's
//! `RenderDebugMode::WorldRadianceCache`) trace it with [`wrc_trace`] first
//! so they have something to show.
//!
//! Shaders: `wrc::trace_wrc::trace_wrc_rgen`,
//! `wrc::wrc_see_through::wrc_see_through_rgen`.

use super::ircache::{IrcacheRenderState, gbuffer_and_shadow_miss, gbuffer_hit};
use crate::shared::passes::wrc::{WRC_ATLAS_EXTENT, WRC_PROBE_COUNT, WRC_PROBE_DIMS};
use kajiya_backend::pipeline::DescriptorSet;
use kajiya_backend::{Format, Image, ImageDesc, RayTracingAcceleration};
use kajiya_rg::{BindToSimpleRenderPass, Handle, RenderGraph, SimpleRenderPass};

/// The radiance atlas of this frame.
pub struct WrcRenderState {
    radiance_atlas: Handle<Image>,
}

impl<'rg, RgPipelineHandle> BindToSimpleRenderPass<'rg, RgPipelineHandle> for WrcRenderState {
    /// Binds the atlas (kajiya's `DEFINE_WRC_BINDINGS`).
    fn bind(
        &self,
        pass: SimpleRenderPass<'rg, RgPipelineHandle>,
    ) -> SimpleRenderPass<'rg, RgPipelineHandle> {
        pass.read(&self.radiance_atlas)
    }
}

/// Traces every probe of the grid into a new atlas.
pub fn wrc_trace(
    rg: &mut RenderGraph,
    ircache: &mut IrcacheRenderState,
    sky_cube: &Handle<Image>,
    bindless_descriptor_set: DescriptorSet,
    tlas: &Handle<RayTracingAcceleration>,
) -> WrcRenderState {
    let total_pixel_count = WRC_PROBE_COUNT * (WRC_PROBE_DIMS * WRC_PROBE_DIMS) as u32;

    let mut radiance_atlas = rg.create(ImageDesc::new_2d(
        Format::R32G32B32A32Sfloat,
        WRC_ATLAS_EXTENT,
    ));

    SimpleRenderPass::new_rt(
        rg.add_pass("wrc trace"),
        "wrc::trace_wrc::trace_wrc_rgen",
        gbuffer_and_shadow_miss(),
        gbuffer_hit(),
    )
    .read(sky_cube)
    .bind_mut(ircache)
    .write(&mut radiance_atlas)
    .raw_descriptor_set(1, bindless_descriptor_set)
    .trace_rays(tlas, [total_pixel_count, 1, 1]);

    WrcRenderState { radiance_atlas }
}

/// The 1x1 atlas kajiya's frame binds instead of tracing the cache.
pub fn allocate_dummy_output(rg: &mut RenderGraph) -> WrcRenderState {
    let mut radiance_atlas = rg.create(ImageDesc::new_2d(Format::R8Unorm, [1, 1]));
    // Not in kajiya (which leaves it undefined): a defined black.
    kajiya_rg::imageops::clear_color(rg, &mut radiance_atlas, [0.0; 4]);
    WrcRenderState { radiance_atlas }
}

impl WrcRenderState {
    /// Draws the probes over `output_img` (kajiya's
    /// `RenderDebugMode::WorldRadianceCache`).
    pub fn see_through(
        &self,
        rg: &mut RenderGraph,
        sky_cube: &Handle<Image>,
        ircache: &mut IrcacheRenderState,
        bindless_descriptor_set: DescriptorSet,
        tlas: &Handle<RayTracingAcceleration>,
        output_img: &mut Handle<Image>,
    ) {
        let extent = output_img.desc().extent;
        SimpleRenderPass::new_rt(
            rg.add_pass("wrc see through"),
            "wrc::wrc_see_through::wrc_see_through_rgen",
            gbuffer_and_shadow_miss(),
            gbuffer_hit(),
        )
        .bind(self)
        .read(sky_cube)
        .bind_mut(ircache)
        .write(output_img)
        .raw_descriptor_set(1, bindless_descriptor_set)
        .trace_rays(tlas, extent);
    }
}
