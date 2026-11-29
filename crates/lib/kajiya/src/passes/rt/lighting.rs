//! Ray-traced specular light sampling of the triangle lights.
//!
//! Ported from kajiya's `renderers/lighting.rs`
//! (`LightingRenderer::render_specular`, Embark Studios, MIT OR
//! Apache-2.0): samples one point of one triangle light (meshes added with
//! `AddMeshOptions::use_lights`) per half-resolution pixel, traces its
//! visibility, then shades every pixel from the samples of its neighbors,
//! adding the result into the reflection image so both are filtered
//! together. Frame position: between [`super::rtr::RtrRenderer::trace`]
//! and [`super::rtr::TracedRtr::filter_temporal`], only when the scene has
//! triangle lights (they are uploaded every frame to set 2, binding 2,
//! counted by `FrameConstants::triangle_light_count`).
//!
//! Shaders: `lighting::sample_lights::sample_lights_rgen` (with the
//! G-buffer hit group and miss shaders, as kajiya binds them) and
//! `lighting::spatial_reuse_lights::spatial_reuse_lights_cs`, which reads
//! the spatial resolve offsets of [`super::rtr::SPATIAL_RESOLVE_OFFSETS`].

use super::super::{GbufferDepth, extent_constants};
use super::ircache::{gbuffer_and_shadow_miss, gbuffer_hit};
use super::rtr::spatial_resolve_constants;
use kajiya_backend::pipeline::DescriptorSet;
use kajiya_backend::{Format, Image, ImageUsage, RayTracingAcceleration};
use kajiya_rg::{Handle, SimpleRenderPass, TemporalRenderGraph};

/// Triangle light specular sampling (stateless).
#[derive(Default)]
pub struct LightingRenderer {}

impl LightingRenderer {
    /// Samples the triangle lights and adds their specular contribution to
    /// `output_tex` (the resolved reflections, full resolution).
    pub fn render_specular(
        &mut self,
        output_tex: &mut Handle<Image>,
        rg: &mut TemporalRenderGraph,
        gbuffer_depth: &GbufferDepth,
        bindless_descriptor_set: DescriptorSet,
        tlas: &Handle<RayTracingAcceleration>,
    ) {
        let gbuffer_desc = *gbuffer_depth.gbuffer.desc();

        let mut refl0_tex = rg.create(
            gbuffer_desc
                .usage(ImageUsage::empty())
                .half_res()
                .format(Format::R16G16B16A16Sfloat),
        );

        // When using PDFs stored wrt to the surface area metric, their
        // values can be tiny or giant, so fp32 is necessary. The projected
        // solid angle metric is less sensitive, but that shader variant is
        // heavier. Overall the surface area metric and fp32 combo is faster
        // (measured by kajiya's author on an RTX 2080).
        let mut refl1_tex = rg.create(refl0_tex.desc().format(Format::R32G32B32A32Sfloat));

        let mut refl2_tex = rg.create(refl0_tex.desc().format(Format::R8G8B8A8Snorm));

        let refl0_extent = refl0_tex.desc().extent;
        SimpleRenderPass::new_rt(
            rg.add_pass("sample lights"),
            "lighting::sample_lights::sample_lights_rgen",
            gbuffer_and_shadow_miss(),
            gbuffer_hit(),
        )
        .read(&gbuffer_depth.depth)
        .write(&mut refl0_tex)
        .write(&mut refl1_tex)
        .write(&mut refl2_tex)
        .constants(extent_constants(&gbuffer_desc))
        .raw_descriptor_set(1, bindless_descriptor_set)
        .trace_rays(tlas, refl0_extent);

        let output_desc = *output_tex.desc();
        SimpleRenderPass::new_compute(
            rg.add_pass("spatial reuse lights"),
            "lighting::spatial_reuse_lights::spatial_reuse_lights_cs",
        )
        .read(&gbuffer_depth.gbuffer)
        .read(&gbuffer_depth.depth)
        .read(&refl0_tex)
        .read(&refl1_tex)
        .read(&refl2_tex)
        .read(gbuffer_depth.half_view_normal())
        .read(gbuffer_depth.half_depth())
        .write(output_tex)
        .raw_descriptor_set(1, bindless_descriptor_set)
        .constants(spatial_resolve_constants(&output_desc))
        .dispatch(output_desc.extent);
    }
}
