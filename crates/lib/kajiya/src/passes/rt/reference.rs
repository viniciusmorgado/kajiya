//! The reference path tracer.
//!
//! Ported from kajiya's `renderers/reference.rs` (Embark Studios, MIT OR
//! Apache-2.0): with `RenderMode::Reference`, accumulates one path per
//! pixel per frame into an RGBA32F image (rgb the mean radiance, a the
//! sample count, stopping at 1000), reset by
//! `WorldRenderer::reset_reference_accumulation`. The frame then only
//! post-processes the accumulation.
//!
//! Shaders: `rt::reference_path_trace::reference_path_trace_rgen`, with the
//! shared G-buffer hit group and the G-buffer and shadow miss shaders.

use super::ircache::{gbuffer_and_shadow_miss, gbuffer_hit};
use kajiya_backend::pipeline::DescriptorSet;
use kajiya_backend::{Image, RayTracingAcceleration};
use kajiya_rg::{Handle, RenderGraph, SimpleRenderPass};

/// Adds one path per pixel to the accumulation in `output_img` (RGBA32F,
/// read and written).
pub fn reference_path_trace(
    rg: &mut RenderGraph,
    output_img: &mut Handle<Image>,
    bindless_descriptor_set: DescriptorSet,
    tlas: &Handle<RayTracingAcceleration>,
) {
    let extent = output_img.desc().extent;
    SimpleRenderPass::new_rt(
        rg.add_pass("reference pt"),
        "rt::reference_path_trace::reference_path_trace_rgen",
        gbuffer_and_shadow_miss(),
        gbuffer_hit(),
    )
    .write(output_img)
    .raw_descriptor_set(1, bindless_descriptor_set)
    .trace_rays(tlas, extent);
}
