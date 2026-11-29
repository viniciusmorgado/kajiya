//! Ray-traced sun shadows.
//!
//! Ported from kajiya's `renderers/shadows.rs` (`trace_sun_shadow_mask`,
//! Embark Studios, MIT OR Apache-2.0): one shadow ray per pixel towards a
//! point of the sun disk, into an R8 mask at render resolution, filtered by
//! [`super::shadow_denoise`] when the sun has a size.
//!
//! Shaders: `rt::trace_sun_shadow_mask::trace_sun_shadow_mask_rgen`, with
//! `rt::shadow::shadow_rmiss` bound twice (shadow rays use miss index 1, as
//! kajiya's `rt.hlsl` hardcodes) and no hit group.

use super::super::GbufferDepth;
use kajiya_backend::pipeline::DescriptorSet;
use kajiya_backend::{Format, Image, RayTracingAcceleration, ShaderSource};
use kajiya_rg::{Handle, RenderGraph, SimpleRenderPass};

/// Traces the sun visibility of every pixel (R8, 1 = lit; the sky is lit).
pub fn trace_sun_shadow_mask(
    rg: &mut RenderGraph,
    gbuffer_depth: &GbufferDepth,
    tlas: &Handle<RayTracingAcceleration>,
    bindless_descriptor_set: DescriptorSet,
) -> Handle<Image> {
    let mut output_img = rg.create(gbuffer_depth.depth.desc().format(Format::R8Unorm));
    let extent = output_img.desc().extent;

    SimpleRenderPass::new_rt(
        rg.add_pass("trace shadow mask"),
        "rt::trace_sun_shadow_mask::trace_sun_shadow_mask_rgen",
        [
            ShaderSource::new("rt::shadow::shadow_rmiss"),
            ShaderSource::new("rt::shadow::shadow_rmiss"),
        ],
        std::iter::empty(),
    )
    .read(&gbuffer_depth.depth)
    .read(&gbuffer_depth.geometric_normal)
    .write(&mut output_img)
    .raw_descriptor_set(1, bindless_descriptor_set)
    .trace_rays(tlas, extent);

    output_img
}
