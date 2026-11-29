//! The ray-traced pass families, ported from kajiya's renderers.
//!
//! With hardware ray tracing (device support and
//! `WorldRendererOptions::allow_ray_tracing`), every mesh gets a BLAS, the
//! TLAS is rebuilt every frame
//! ([`GpuScene::prepare_top_level_acceleration`](super::super::scene::GpuScene))
//! and [`WorldRenderer`](super::super::WorldRenderer) records kajiya's frame
//! (its `world_render_passes.rs`), after the screen-space AO:
//!
//! 1. [`ircache`]: prepare the irradiance cache (scroll, age, compact);
//! 2. [`wrc`]: the world radiance cache, a 1x1 dummy unless a debug view
//!    needs it (kajiya does not trace it either);
//! 3. [`ircache`]: trace the cache's probes;
//! 4. [`shadows`]: the sun shadow mask, then [`rtdgi`]'s reprojection and
//!    [`shadow_denoise`] (skipped when the sun size multiplier is 0);
//! 5. [`ircache`]: sum the traced probes up into SH;
//! 6. [`rtdgi`]: ReSTIR diffuse GI;
//! 7. [`rtr`]: ReSTIR reflections (reusing the GI rays when
//!    `RendererSettings::reflections.reuse_rtdgi_rays`), with
//!    [`lighting`]'s triangle light sampling written into them when the
//!    scene has emissive meshes added as lights, then their temporal
//!    filter;
//! 8. the deferred lighting reads all of the above (and the caches, for
//!    the `ShadingMode::Ircache` and `debug.show_wrc` views), and
//!    `debug.wrc_see_through` draws the radiance cache over the final
//!    image.
//!
//! `RenderMode::Reference` runs [`reference`] instead, accumulating one
//! path per pixel per frame.
//!
//! Without ray tracing the frame keeps kajiya's "ray tracing disabled"
//! path: the fallbacks below (a fully lit shadow mask, black reflections
//! and diffuse GI), the RTX-off shading mode, and the sky ambient
//! fallback when enabled.
//!
//! Shaders: `crates/lib/kajiya-shaders/src/{rt,ircache,wrc,
//! shadow_denoise,rtdgi,rtr,lighting}`. Ray tracing pipelines list the miss shaders
//! `[rt::gbuffer::gbuffer_rmiss, rt::shadow::shadow_rmiss]` (G-buffer rays
//! miss index 0, shadow rays 1, as kajiya's `rt.hlsl`) and the hit group
//! `[rt::gbuffer::gbuffer_rchit]`.

pub mod ircache;
pub mod lighting;
pub mod reference;
pub mod rtdgi;
pub mod rtr;
pub mod shadow_denoise;
pub mod shadows;
pub mod wrc;

use super::GbufferDepth;
use kajiya_backend::{Format, Image, ImageUsage};
use kajiya_rg::{Handle, RenderGraph, imageops};

/// Whether the ray-traced families are available: the frame uses them
/// whenever the renderer has ray tracing.
pub const RAY_TRACED_PASSES_AVAILABLE: bool = true;

/// An image of the G-buffer's size, cleared to `color`.
fn filled_like_gbuffer(
    rg: &mut RenderGraph,
    gbuffer_depth: &GbufferDepth,
    format: Format,
    color: [f32; 4],
) -> Handle<Image> {
    let mut image = rg.create(
        gbuffer_depth
            .gbuffer
            .desc()
            .usage(ImageUsage::empty())
            .format(format),
    );
    imageops::clear_color(rg, &mut image, color);
    image
}

/// Sun visibility without ray-traced shadows: fully lit (R8).
pub fn fallback_sun_shadow_mask(
    rg: &mut RenderGraph,
    gbuffer_depth: &GbufferDepth,
) -> Handle<Image> {
    filled_like_gbuffer(rg, gbuffer_depth, Format::R8Unorm, [1.0; 4])
}

/// Reflections without ray tracing: black (RGBA8; kajiya's dummy output).
pub fn fallback_reflections(rg: &mut RenderGraph, gbuffer_depth: &GbufferDepth) -> Handle<Image> {
    filled_like_gbuffer(rg, gbuffer_depth, Format::R8G8B8A8Unorm, [0.0; 4])
}

/// Diffuse GI without ray tracing: black (RGBA8). The lighting pass may
/// replace it with the sky ambient fallback.
pub fn fallback_diffuse_gi(rg: &mut RenderGraph, gbuffer_depth: &GbufferDepth) -> Handle<Image> {
    filled_like_gbuffer(rg, gbuffer_depth, Format::R8G8B8A8Unorm, [0.0; 4])
}
