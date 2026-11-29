//! Ray-traced reflections with ReSTIR.
//!
//! Ported from kajiya's `renderers/rtr.rs` (Embark Studios, MIT OR
//! Apache-2.0). Frame position: after the diffuse GI (whose candidate
//! images and irradiance it consumes) and before the lighting pass, which
//! reads the filtered result as its reflection input.
//!
//! Passes (shaders in `crates/lib/kajiya-shaders/src/rtr`):
//! 1. `reflection trace` (`rtr::reflection::reflection_rgen`): one GGX
//!    reflection ray per half-resolution pixel, written into the diffuse
//!    GI's candidate images. With [`RtrRenderer::reuse_rtdgi_rays`]
//!    (`RendererSettings::reflections.reuse_rtdgi_rays`), rough surfaces
//!    keep the diffuse candidates instead.
//! 2. `reflection validate` (`rtr::reflection_validate::reflection_validate_rgen`):
//!    re-traces last frame's selected rays at quarter resolution and
//!    lowers the confidence of the reservoirs whose radiance changed.
//! 3. `rtr restir temporal` (`rtr::rtr_restir_temporal::rtr_restir_temporal_cs`):
//!    temporal (and low-confidence spatial) reservoir reuse.
//! 4. `reflection resolve` (`rtr::resolve::resolve_cs`): full-resolution
//!    ratio estimator over neighbor reservoirs.
//! 5. [`TracedRtr::filter_temporal`]: `reflection temporal`
//!    (`rtr::temporal_filter::temporal_filter_cs`) and `reflection cleanup`
//!    (`rtr::spatial_cleanup::spatial_cleanup_cs`).
//!
//! The triangle light specular ([`super::lighting::LightingRenderer`]) is
//! added into [`TracedRtr::resolved_tex`] between the trace and the
//! filters, so both are denoised together.
//!
//! The blue-noise sampler tables (Heitz et al. 2019, `spp64` tables of the
//! `blue-noise-sampler` crate, MIT) are uploaded once as storage buffers.
//! [`SPATIAL_RESOLVE_OFFSETS`] is kajiya's table of pixel offsets, pushed
//! as constants by the resolve, the spatial cleanup and the light spatial
//! reuse.
//!
//! Without ray tracing the frame uses [`super::fallback_reflections`]
//! (kajiya's `create_dummy_output`).

use super::super::{GbufferDepth, PingPongTemporalResource, extent_constants, extent_inv_extent};
use super::ircache::{IrcacheRenderState, gbuffer_and_shadow_miss, gbuffer_hit};
use super::rtdgi::RtdgiCandidates;
use super::wrc::WrcRenderState;
use crate::RendererError;
use crate::shared::passes::rtr::{
    RtrTraceConstants, SPATIAL_RESOLVE_OFFSET_COUNT, SpatialResolveConstants,
};
use blue_noise_sampler::spp64::{RANKING_TILE, SCRAMBLING_TILE, SOBOL};
use glam::IVec4;
use kajiya_backend::{
    AccessType, Buffer, BufferDesc, BufferUsage, Device, Format, Image, ImageDesc, ImageUsage,
    RayTracingAcceleration, pipeline::DescriptorSet,
};
use kajiya_rg::{Handle, RenderGraphError, SimpleRenderPass, TemporalRenderGraph};
use std::sync::Arc;

/// Reflection rays, ReSTIR reservoirs and filter histories.
pub struct RtrRenderer {
    temporal_tex: PingPongTemporalResource,
    ray_len_tex: PingPongTemporalResource,

    temporal_irradiance_tex: PingPongTemporalResource,
    temporal_ray_orig_tex: PingPongTemporalResource,
    temporal_ray_tex: PingPongTemporalResource,
    temporal_reservoir_tex: PingPongTemporalResource,
    temporal_rng_tex: PingPongTemporalResource,
    temporal_hit_normal_tex: PingPongTemporalResource,

    ranking_tile_buf: Arc<Buffer>,
    scrambling_tile_buf: Arc<Buffer>,
    sobol_buf: Arc<Buffer>,

    /// Keep the diffuse GI candidates on rough surfaces instead of tracing
    /// reflection rays there: roughness above 0.4 for dielectrics, up to 0.6
    /// for metals (`kajiya_shared::passes::rtr::rtr_reuses_rtdgi_rays`).
    pub reuse_rtdgi_rays: bool,
}

/// A GPU-only storage buffer holding `data`.
fn make_lut_buffer(
    device: &Arc<Device>,
    data: &[i32],
    name: &str,
) -> Result<Arc<Buffer>, RendererError> {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    Ok(Arc::new(device.create_buffer(
        BufferDesc::new_gpu_only(bytes.len(), BufferUsage::STORAGE),
        name,
        Some(bytes),
    )?))
}

impl RtrRenderer {
    pub fn new(device: &Arc<Device>) -> Result<Self, RendererError> {
        Ok(Self {
            temporal_tex: PingPongTemporalResource::new("rtr.temporal"),
            ray_len_tex: PingPongTemporalResource::new("rtr.ray_len"),

            temporal_irradiance_tex: PingPongTemporalResource::new("rtr.irradiance"),
            temporal_ray_orig_tex: PingPongTemporalResource::new("rtr.ray_orig"),
            temporal_ray_tex: PingPongTemporalResource::new("rtr.ray"),
            temporal_reservoir_tex: PingPongTemporalResource::new("rtr.reservoir"),
            temporal_rng_tex: PingPongTemporalResource::new("rtr.rng"),
            temporal_hit_normal_tex: PingPongTemporalResource::new("rtr.hit_normal"),

            ranking_tile_buf: make_lut_buffer(device, RANKING_TILE, "rtr ranking tile")?,
            scrambling_tile_buf: make_lut_buffer(device, SCRAMBLING_TILE, "rtr scrambling tile")?,
            sobol_buf: make_lut_buffer(device, SOBOL, "rtr sobol")?,

            reuse_rtdgi_rays: true,
        })
    }

    fn temporal_tex_desc(extent: [u32; 2]) -> ImageDesc {
        ImageDesc::new_2d(Format::R16G16B16A16Sfloat, extent)
            .usage(ImageUsage::SAMPLED | ImageUsage::STORAGE)
    }

    /// Traces, validates, reuses and resolves this frame's reflections.
    /// The RTDGI candidates are overwritten with the reflection
    /// candidates.
    #[allow(clippy::too_many_arguments)]
    pub fn trace(
        &mut self,
        rg: &mut TemporalRenderGraph,
        gbuffer_depth: &GbufferDepth,
        reprojection_map: &Handle<Image>,
        sky_cube: &Handle<Image>,
        bindless_descriptor_set: DescriptorSet,
        tlas: &Handle<RayTracingAcceleration>,
        rtdgi_irradiance: &Handle<Image>,
        rtdgi_candidates: RtdgiCandidates,
        ircache: &mut IrcacheRenderState,
        wrc: &WrcRenderState,
    ) -> Result<TracedRtr, RenderGraphError> {
        let gbuffer_desc = *gbuffer_depth.gbuffer.desc();
        let half_extent = gbuffer_desc.half_res().extent_2d();

        let RtdgiCandidates {
            candidate_radiance_tex: mut refl0_tex,
            candidate_hit_tex: mut refl1_tex,
            candidate_normal_tex: mut refl2_tex,
        } = rtdgi_candidates;

        let ranking_tile_buf = rg.import(
            self.ranking_tile_buf.clone(),
            AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
        );
        let scrambling_tile_buf = rg.import(
            self.scrambling_tile_buf.clone(),
            AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
        );
        let sobol_buf = rg.import(
            self.sobol_buf.clone(),
            AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
        );

        let (mut rng_output_tex, rng_history_tex) = self.temporal_rng_tex.get_output_and_history(
            rg,
            ImageDesc::new_2d(Format::R32Uint, half_extent)
                .usage(ImageUsage::SAMPLED | ImageUsage::STORAGE),
        )?;

        let refl0_extent = refl0_tex.desc().extent;
        SimpleRenderPass::new_rt(
            rg.add_pass("reflection trace"),
            "rtr::reflection::reflection_rgen",
            gbuffer_and_shadow_miss(),
            gbuffer_hit(),
        )
        .read(&gbuffer_depth.gbuffer)
        .read(&gbuffer_depth.depth)
        .read(&ranking_tile_buf)
        .read(&scrambling_tile_buf)
        .read(&sobol_buf)
        .read(rtdgi_irradiance)
        .read(sky_cube)
        .bind_mut(ircache)
        .bind(wrc)
        .write(&mut refl0_tex)
        .write(&mut refl1_tex)
        .write(&mut refl2_tex)
        .write(&mut rng_output_tex)
        .constants(RtrTraceConstants {
            gbuffer_tex_size: extent_inv_extent(&gbuffer_desc),
            reuse_rtdgi_rays: u32::from(self.reuse_rtdgi_rays),
            pad: [0; 3],
        })
        .raw_descriptor_set(1, bindless_descriptor_set)
        .trace_rays(tlas, refl0_extent);

        let half_view_normal_tex = gbuffer_depth.half_view_normal();

        let (mut ray_orig_output_tex, ray_orig_history_tex) =
            self.temporal_ray_orig_tex.get_output_and_history(
                rg,
                // TODO: This can _almost_ fit in fp16, but some edge
                // darkening ensues.
                ImageDesc::new_2d(Format::R32G32B32A32Sfloat, half_extent)
                    .usage(ImageUsage::SAMPLED | ImageUsage::STORAGE),
            )?;

        let mut refl_restir_invalidity_tex = rg.create(refl0_tex.desc().format(Format::R8Unorm));

        let (irradiance_tex, ray_tex, temporal_reservoir_tex, restir_hit_normal_tex) = {
            let (mut hit_normal_output_tex, hit_normal_history_tex) =
                self.temporal_hit_normal_tex.get_output_and_history(
                    rg,
                    Self::temporal_tex_desc(half_extent).format(Format::R8G8B8A8Unorm),
                )?;

            let (mut irradiance_output_tex, mut irradiance_history_tex) =
                self.temporal_irradiance_tex.get_output_and_history(
                    rg,
                    Self::temporal_tex_desc(half_extent).format(Format::R16G16B16A16Sfloat),
                )?;

            let (mut reservoir_output_tex, mut reservoir_history_tex) =
                self.temporal_reservoir_tex.get_output_and_history(
                    rg,
                    ImageDesc::new_2d(Format::R32G32Uint, half_extent)
                        .usage(ImageUsage::SAMPLED | ImageUsage::STORAGE),
                )?;

            let (mut ray_output_tex, ray_history_tex) =
                self.temporal_ray_tex.get_output_and_history(
                    rg,
                    Self::temporal_tex_desc(half_extent).format(Format::R16G16B16A16Sfloat),
                )?;

            SimpleRenderPass::new_rt(
                rg.add_pass("reflection validate"),
                "rtr::reflection_validate::reflection_validate_rgen",
                gbuffer_and_shadow_miss(),
                gbuffer_hit(),
            )
            .read(&gbuffer_depth.gbuffer)
            .read(&gbuffer_depth.depth)
            .read(rtdgi_irradiance)
            .read(sky_cube)
            .write(&mut refl_restir_invalidity_tex)
            .bind_mut(ircache)
            .bind(wrc)
            .read(&ray_orig_history_tex)
            .read(&ray_history_tex)
            .read(&rng_history_tex)
            .write(&mut irradiance_history_tex)
            .write(&mut reservoir_history_tex)
            .constants(extent_constants(&gbuffer_desc))
            .raw_descriptor_set(1, bindless_descriptor_set)
            .trace_rays(tlas, refl0_tex.desc().half_res().extent);

            let irradiance_output_extent = irradiance_output_tex.desc().extent;
            SimpleRenderPass::new_compute(
                rg.add_pass("rtr restir temporal"),
                "rtr::rtr_restir_temporal::rtr_restir_temporal_cs",
            )
            .read(&gbuffer_depth.gbuffer)
            .read(half_view_normal_tex)
            .read(&gbuffer_depth.depth)
            .read(&refl0_tex)
            .read(&refl1_tex)
            .read(&refl2_tex)
            .read(&irradiance_history_tex)
            .read(&ray_orig_history_tex)
            .read(&ray_history_tex)
            .read(&rng_history_tex)
            .read(&reservoir_history_tex)
            .read(reprojection_map)
            .read(&hit_normal_history_tex)
            .write(&mut irradiance_output_tex)
            .write(&mut ray_orig_output_tex)
            .write(&mut ray_output_tex)
            .write(&mut rng_output_tex)
            .write(&mut hit_normal_output_tex)
            .write(&mut reservoir_output_tex)
            .constants(extent_constants(&gbuffer_desc))
            // kajiya also binds the bindless set here, for a BRDF
            // evaluation whose result is unused; the port drops both.
            .dispatch(irradiance_output_extent);

            (
                irradiance_output_tex,
                ray_output_tex,
                reservoir_output_tex,
                hit_normal_output_tex,
            )
        };

        let mut resolved_tex = rg.create(
            gbuffer_desc
                .usage(ImageUsage::empty())
                .format(Format::B10G11R11UfloatPack32),
        );

        let (temporal_output_tex, history_tex) = self
            .temporal_tex
            .get_output_and_history(rg, Self::temporal_tex_desc(gbuffer_desc.extent_2d()))?;

        let (mut ray_len_output_tex, ray_len_history_tex) =
            self.ray_len_tex.get_output_and_history(
                rg,
                ImageDesc::new_2d(Format::R16G16Sfloat, gbuffer_desc.extent_2d())
                    .usage(ImageUsage::SAMPLED | ImageUsage::STORAGE),
            )?;

        let resolved_desc = *resolved_tex.desc();
        SimpleRenderPass::new_compute(
            rg.add_pass("reflection resolve"),
            "rtr::resolve::resolve_cs",
        )
        .read(&gbuffer_depth.gbuffer)
        .read(&gbuffer_depth.depth)
        .read(&refl0_tex)
        .read(&refl1_tex)
        .read(&refl2_tex)
        .read(&history_tex)
        .read(reprojection_map)
        .read(half_view_normal_tex)
        .read(gbuffer_depth.half_depth())
        .read(&ray_len_history_tex)
        .read(&irradiance_tex)
        .read(&ray_tex)
        .read(&temporal_reservoir_tex)
        .read(&ray_orig_output_tex)
        .read(&restir_hit_normal_tex)
        .write(&mut resolved_tex)
        .write(&mut ray_len_output_tex)
        .raw_descriptor_set(1, bindless_descriptor_set)
        .constants(spatial_resolve_constants(&resolved_desc))
        .dispatch(resolved_desc.extent);

        Ok(TracedRtr {
            resolved_tex,
            temporal_output_tex,
            history_tex,
            ray_len_tex: ray_len_output_tex,
            refl_restir_invalidity_tex,
        })
    }
}

/// The traced and resolved reflections, before the temporal filter.
pub struct TracedRtr {
    /// Full-resolution resolved reflections (B10G11R11); the light
    /// sampling adds into it before [`TracedRtr::filter_temporal`].
    pub resolved_tex: Handle<Image>,
    temporal_output_tex: Handle<Image>,
    history_tex: Handle<Image>,
    ray_len_tex: Handle<Image>,
    refl_restir_invalidity_tex: Handle<Image>,
}

impl TracedRtr {
    /// Filters the resolved reflections temporally, then cleans up the
    /// pixels with a short history spatially; returns the reflections the
    /// lighting pass reads.
    pub fn filter_temporal(
        mut self,
        rg: &mut TemporalRenderGraph,
        gbuffer_depth: &GbufferDepth,
        reprojection_map: &Handle<Image>,
    ) -> Handle<Image> {
        let resolved_desc = *self.resolved_tex.desc();

        SimpleRenderPass::new_compute(
            rg.add_pass("reflection temporal"),
            "rtr::temporal_filter::temporal_filter_cs",
        )
        .read(&self.resolved_tex)
        .read(&self.history_tex)
        .read(&gbuffer_depth.depth)
        .read(&self.ray_len_tex)
        .read(reprojection_map)
        .read(&self.refl_restir_invalidity_tex)
        .read(&gbuffer_depth.gbuffer)
        .write(&mut self.temporal_output_tex)
        .constants(extent_constants(self.temporal_output_tex.desc()))
        .dispatch(resolved_desc.extent);

        SimpleRenderPass::new_compute(
            rg.add_pass("reflection cleanup"),
            "rtr::spatial_cleanup::spatial_cleanup_cs",
        )
        .read(&self.temporal_output_tex)
        .read(&gbuffer_depth.depth)
        .read(&gbuffer_depth.geometric_normal)
        .write(&mut self.resolved_tex) // reuse
        .constants(spatial_resolve_constants(&resolved_desc))
        .dispatch(resolved_desc.extent);

        self.resolved_tex
    }
}

/// The constants of the passes reading [`SPATIAL_RESOLVE_OFFSETS`], for an
/// output image of `desc`.
pub(crate) fn spatial_resolve_constants(desc: &ImageDesc) -> SpatialResolveConstants {
    SpatialResolveConstants {
        output_tex_size: extent_inv_extent(desc),
        spatial_resolve_offsets: SPATIAL_RESOLVE_OFFSETS,
    }
}

/// kajiya's spatial resolve pixel offsets (`xy`; `zw` unused): for each of
/// 8 filter sizes, 4 sets (one per sub-pixel of a 2x2 quad) of 16 samples,
/// indexed `px_idx_in_quad * 16 + sample_i + 64 * filter_idx`.
pub const SPATIAL_RESOLVE_OFFSETS: [IVec4; SPATIAL_RESOLVE_OFFSET_COUNT] = [
    // Filter size 0, quad sub-pixel 0.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(-1, -1, 0, 0),
    IVec4::new(2, -1, 0, 0),
    IVec4::new(-2, -2, 0, 0),
    IVec4::new(-2, 2, 0, 0),
    IVec4::new(2, 2, 0, 0),
    IVec4::new(0, -3, 0, 0),
    IVec4::new(-3, 0, 0, 0),
    IVec4::new(3, 0, 0, 0),
    IVec4::new(3, 1, 0, 0),
    IVec4::new(-1, 3, 0, 0),
    IVec4::new(1, 3, 0, 0),
    IVec4::new(2, -3, 0, 0),
    IVec4::new(-3, -2, 0, 0),
    IVec4::new(1, 4, 0, 0),
    IVec4::new(-3, 3, 0, 0),
    // Filter size 0, quad sub-pixel 1.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(0, 1, 0, 0),
    IVec4::new(-1, 1, 0, 0),
    IVec4::new(1, 1, 0, 0),
    IVec4::new(0, -2, 0, 0),
    IVec4::new(-2, 1, 0, 0),
    IVec4::new(1, 2, 0, 0),
    IVec4::new(2, -2, 0, 0),
    IVec4::new(1, -3, 0, 0),
    IVec4::new(-4, 0, 0, 0),
    IVec4::new(4, 0, 0, 0),
    IVec4::new(-1, -4, 0, 0),
    IVec4::new(-4, -1, 0, 0),
    IVec4::new(-4, 1, 0, 0),
    IVec4::new(-3, -3, 0, 0),
    IVec4::new(3, 3, 0, 0),
    // Filter size 0, quad sub-pixel 2.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(0, -1, 0, 0),
    IVec4::new(-1, 0, 0, 0),
    IVec4::new(1, -1, 0, 0),
    IVec4::new(-2, -1, 0, 0),
    IVec4::new(2, 1, 0, 0),
    IVec4::new(-1, 2, 0, 0),
    IVec4::new(0, 3, 0, 0),
    IVec4::new(3, -1, 0, 0),
    IVec4::new(-2, -3, 0, 0),
    IVec4::new(3, -2, 0, 0),
    IVec4::new(-3, 2, 0, 0),
    IVec4::new(0, -4, 0, 0),
    IVec4::new(4, 1, 0, 0),
    IVec4::new(-1, 4, 0, 0),
    IVec4::new(3, -3, 0, 0),
    // Filter size 0, quad sub-pixel 3.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(1, 0, 0, 0),
    IVec4::new(-2, 0, 0, 0),
    IVec4::new(2, 0, 0, 0),
    IVec4::new(0, 2, 0, 0),
    IVec4::new(-1, -2, 0, 0),
    IVec4::new(1, -2, 0, 0),
    IVec4::new(-1, -3, 0, 0),
    IVec4::new(-3, -1, 0, 0),
    IVec4::new(-3, 1, 0, 0),
    IVec4::new(3, 2, 0, 0),
    IVec4::new(-2, 3, 0, 0),
    IVec4::new(2, 3, 0, 0),
    IVec4::new(0, 4, 0, 0),
    IVec4::new(1, -4, 0, 0),
    IVec4::new(4, -1, 0, 0),
    // Filter size 1, quad sub-pixel 0.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(0, 1, 0, 0),
    IVec4::new(-1, -1, 0, 0),
    IVec4::new(1, -2, 0, 0),
    IVec4::new(2, -2, 0, 0),
    IVec4::new(3, 0, 0, 0),
    IVec4::new(1, 3, 0, 0),
    IVec4::new(-3, 2, 0, 0),
    IVec4::new(-4, 0, 0, 0),
    IVec4::new(-1, -4, 0, 0),
    IVec4::new(-1, 4, 0, 0),
    IVec4::new(-3, -3, 0, 0),
    IVec4::new(4, 2, 0, 0),
    IVec4::new(1, -5, 0, 0),
    IVec4::new(-4, -4, 0, 0),
    IVec4::new(4, -4, 0, 0),
    // Filter size 1, quad sub-pixel 1.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(0, -1, 0, 0),
    IVec4::new(1, 0, 0, 0),
    IVec4::new(-2, 1, 0, 0),
    IVec4::new(2, 2, 0, 0),
    IVec4::new(0, 3, 0, 0),
    IVec4::new(-3, -1, 0, 0),
    IVec4::new(-3, -2, 0, 0),
    IVec4::new(0, -4, 0, 0),
    IVec4::new(4, -1, 0, 0),
    IVec4::new(-3, 3, 0, 0),
    IVec4::new(3, 3, 0, 0),
    IVec4::new(-2, 4, 0, 0),
    IVec4::new(3, -4, 0, 0),
    IVec4::new(5, -1, 0, 0),
    IVec4::new(-2, -5, 0, 0),
    // Filter size 1, quad sub-pixel 2.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(-1, 1, 0, 0),
    IVec4::new(-1, -2, 0, 0),
    IVec4::new(2, 1, 0, 0),
    IVec4::new(0, -3, 0, 0),
    IVec4::new(3, -1, 0, 0),
    IVec4::new(-3, 1, 0, 0),
    IVec4::new(-1, 3, 0, 0),
    IVec4::new(3, -2, 0, 0),
    IVec4::new(1, 4, 0, 0),
    IVec4::new(3, -3, 0, 0),
    IVec4::new(-4, -2, 0, 0),
    IVec4::new(0, -5, 0, 0),
    IVec4::new(4, 3, 0, 0),
    IVec4::new(-5, -1, 0, 0),
    IVec4::new(5, 1, 0, 0),
    // Filter size 1, quad sub-pixel 3.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(-1, 0, 0, 0),
    IVec4::new(1, 1, 0, 0),
    IVec4::new(-2, 0, 0, 0),
    IVec4::new(2, -1, 0, 0),
    IVec4::new(1, 2, 0, 0),
    IVec4::new(-2, -2, 0, 0),
    IVec4::new(0, 4, 0, 0),
    IVec4::new(1, -4, 0, 0),
    IVec4::new(-4, 1, 0, 0),
    IVec4::new(4, 1, 0, 0),
    IVec4::new(-2, -4, 0, 0),
    IVec4::new(2, -4, 0, 0),
    IVec4::new(-4, 2, 0, 0),
    IVec4::new(-4, -3, 0, 0),
    IVec4::new(-3, 4, 0, 0),
    // Filter size 2, quad sub-pixel 0.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(0, -1, 0, 0),
    IVec4::new(1, 1, 0, 0),
    IVec4::new(-2, -2, 0, 0),
    IVec4::new(2, -2, 0, 0),
    IVec4::new(-3, 0, 0, 0),
    IVec4::new(3, 1, 0, 0),
    IVec4::new(-1, 3, 0, 0),
    IVec4::new(-1, 4, 0, 0),
    IVec4::new(-2, -4, 0, 0),
    IVec4::new(5, 0, 0, 0),
    IVec4::new(-4, 3, 0, 0),
    IVec4::new(3, 4, 0, 0),
    IVec4::new(-5, -1, 0, 0),
    IVec4::new(2, -5, 0, 0),
    IVec4::new(4, -4, 0, 0),
    // Filter size 2, quad sub-pixel 1.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(1, -1, 0, 0),
    IVec4::new(-2, 1, 0, 0),
    IVec4::new(1, 2, 0, 0),
    IVec4::new(1, -3, 0, 0),
    IVec4::new(-3, -2, 0, 0),
    IVec4::new(-3, 2, 0, 0),
    IVec4::new(4, 0, 0, 0),
    IVec4::new(4, 2, 0, 0),
    IVec4::new(2, 4, 0, 0),
    IVec4::new(3, -4, 0, 0),
    IVec4::new(-1, -5, 0, 0),
    IVec4::new(-5, -3, 0, 0),
    IVec4::new(-3, 5, 0, 0),
    IVec4::new(6, -2, 0, 0),
    IVec4::new(-6, 2, 0, 0),
    // Filter size 2, quad sub-pixel 2.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(0, 1, 0, 0),
    IVec4::new(0, -2, 0, 0),
    IVec4::new(-1, -2, 0, 0),
    IVec4::new(-2, 2, 0, 0),
    IVec4::new(3, -1, 0, 0),
    IVec4::new(-4, 0, 0, 0),
    IVec4::new(1, 4, 0, 0),
    IVec4::new(3, 3, 0, 0),
    IVec4::new(4, -2, 0, 0),
    IVec4::new(0, -5, 0, 0),
    IVec4::new(-3, -4, 0, 0),
    IVec4::new(1, -5, 0, 0),
    IVec4::new(-5, 1, 0, 0),
    IVec4::new(-1, 5, 0, 0),
    IVec4::new(1, 5, 0, 0),
    // Filter size 2, quad sub-pixel 3.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(-1, 0, 0, 0),
    IVec4::new(0, 2, 0, 0),
    IVec4::new(2, 1, 0, 0),
    IVec4::new(0, -3, 0, 0),
    IVec4::new(-3, -1, 0, 0),
    IVec4::new(2, -3, 0, 0),
    IVec4::new(4, -1, 0, 0),
    IVec4::new(-3, -3, 0, 0),
    IVec4::new(-4, 2, 0, 0),
    IVec4::new(-2, 4, 0, 0),
    IVec4::new(5, 2, 0, 0),
    IVec4::new(4, 4, 0, 0),
    IVec4::new(5, -3, 0, 0),
    IVec4::new(-5, 3, 0, 0),
    IVec4::new(3, 5, 0, 0),
    // Filter size 3, quad sub-pixel 0.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(0, 1, 0, 0),
    IVec4::new(1, -1, 0, 0),
    IVec4::new(0, -3, 0, 0),
    IVec4::new(-3, 0, 0, 0),
    IVec4::new(3, 1, 0, 0),
    IVec4::new(0, 4, 0, 0),
    IVec4::new(-4, -3, 0, 0),
    IVec4::new(-4, 3, 0, 0),
    IVec4::new(4, 3, 0, 0),
    IVec4::new(5, -1, 0, 0),
    IVec4::new(-3, -5, 0, 0),
    IVec4::new(3, -5, 0, 0),
    IVec4::new(5, -3, 0, 0),
    IVec4::new(-3, 5, 0, 0),
    IVec4::new(-6, 0, 0, 0),
    // Filter size 3, quad sub-pixel 1.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(-2, -1, 0, 0),
    IVec4::new(2, -1, 0, 0),
    IVec4::new(-2, -2, 0, 0),
    IVec4::new(-2, 2, 0, 0),
    IVec4::new(1, 3, 0, 0),
    IVec4::new(-4, 1, 0, 0),
    IVec4::new(4, 1, 0, 0),
    IVec4::new(3, -3, 0, 0),
    IVec4::new(-1, -5, 0, 0),
    IVec4::new(2, -5, 0, 0),
    IVec4::new(-2, 5, 0, 0),
    IVec4::new(2, 5, 0, 0),
    IVec4::new(0, -6, 0, 0),
    IVec4::new(-6, -1, 0, 0),
    IVec4::new(6, 2, 0, 0),
    // Filter size 3, quad sub-pixel 2.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(0, 2, 0, 0),
    IVec4::new(-2, 1, 0, 0),
    IVec4::new(1, -3, 0, 0),
    IVec4::new(3, -1, 0, 0),
    IVec4::new(3, 2, 0, 0),
    IVec4::new(-1, -4, 0, 0),
    IVec4::new(-4, -2, 0, 0),
    IVec4::new(-2, 4, 0, 0),
    IVec4::new(5, -2, 0, 0),
    IVec4::new(-4, -4, 0, 0),
    IVec4::new(3, 5, 0, 0),
    IVec4::new(0, 6, 0, 0),
    IVec4::new(-6, -2, 0, 0),
    IVec4::new(-6, 2, 0, 0),
    IVec4::new(4, -5, 0, 0),
    // Filter size 3, quad sub-pixel 3.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(0, -1, 0, 0),
    IVec4::new(1, 1, 0, 0),
    IVec4::new(-1, -2, 0, 0),
    IVec4::new(-2, 3, 0, 0),
    IVec4::new(1, 4, 0, 0),
    IVec4::new(-3, -4, 0, 0),
    IVec4::new(4, -3, 0, 0),
    IVec4::new(5, 0, 0, 0),
    IVec4::new(1, -5, 0, 0),
    IVec4::new(-5, -1, 0, 0),
    IVec4::new(-5, 2, 0, 0),
    IVec4::new(5, 3, 0, 0),
    IVec4::new(6, 1, 0, 0),
    IVec4::new(1, 6, 0, 0),
    IVec4::new(-4, 6, 0, 0),
    // Filter size 4, quad sub-pixel 0.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(1, -3, 0, 0),
    IVec4::new(1, 3, 0, 0),
    IVec4::new(-3, 2, 0, 0),
    IVec4::new(4, -1, 0, 0),
    IVec4::new(3, -4, 0, 0),
    IVec4::new(-5, 0, 0, 0),
    IVec4::new(-1, -5, 0, 0),
    IVec4::new(5, 2, 0, 0),
    IVec4::new(-2, 5, 0, 0),
    IVec4::new(-4, -4, 0, 0),
    IVec4::new(1, 6, 0, 0),
    IVec4::new(-5, 5, 0, 0),
    IVec4::new(3, 7, 0, 0),
    IVec4::new(-8, 1, 0, 0),
    IVec4::new(7, 4, 0, 0),
    // Filter size 4, quad sub-pixel 1.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(-1, -1, 0, 0),
    IVec4::new(2, -1, 0, 0),
    IVec4::new(-1, 2, 0, 0),
    IVec4::new(3, 1, 0, 0),
    IVec4::new(-4, -2, 0, 0),
    IVec4::new(2, 4, 0, 0),
    IVec4::new(-2, -5, 0, 0),
    IVec4::new(-5, 2, 0, 0),
    IVec4::new(6, -2, 0, 0),
    IVec4::new(-2, 6, 0, 0),
    IVec4::new(5, -4, 0, 0),
    IVec4::new(6, 3, 0, 0),
    IVec4::new(0, -7, 0, 0),
    IVec4::new(5, 5, 0, 0),
    IVec4::new(4, -6, 0, 0),
    // Filter size 4, quad sub-pixel 2.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(2, 2, 0, 0),
    IVec4::new(-1, -3, 0, 0),
    IVec4::new(-3, -1, 0, 0),
    IVec4::new(0, 4, 0, 0),
    IVec4::new(-3, 3, 0, 0),
    IVec4::new(4, -2, 0, 0),
    IVec4::new(1, -5, 0, 0),
    IVec4::new(-5, -3, 0, 0),
    IVec4::new(6, 0, 0, 0),
    IVec4::new(-6, 1, 0, 0),
    IVec4::new(3, -6, 0, 0),
    IVec4::new(3, 6, 0, 0),
    IVec4::new(-1, 7, 0, 0),
    IVec4::new(-4, -7, 0, 0),
    IVec4::new(-7, -4, 0, 0),
    // Filter size 4, quad sub-pixel 3.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(-1, 0, 0, 0),
    IVec4::new(0, 2, 0, 0),
    IVec4::new(-2, -2, 0, 0),
    IVec4::new(2, -2, 0, 0),
    IVec4::new(4, 1, 0, 0),
    IVec4::new(-2, 4, 0, 0),
    IVec4::new(4, 3, 0, 0),
    IVec4::new(-3, -5, 0, 0),
    IVec4::new(5, -3, 0, 0),
    IVec4::new(-6, 0, 0, 0),
    IVec4::new(1, -6, 0, 0),
    IVec4::new(-5, 4, 0, 0),
    IVec4::new(7, 0, 0, 0),
    IVec4::new(1, 7, 0, 0),
    IVec4::new(-3, -7, 0, 0),
    // Filter size 5, quad sub-pixel 0.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(0, -1, 0, 0),
    IVec4::new(-2, 2, 0, 0),
    IVec4::new(3, 2, 0, 0),
    IVec4::new(-3, -3, 0, 0),
    IVec4::new(-5, 2, 0, 0),
    IVec4::new(0, -6, 0, 0),
    IVec4::new(6, 1, 0, 0),
    IVec4::new(-1, 6, 0, 0),
    IVec4::new(-6, -2, 0, 0),
    IVec4::new(6, -3, 0, 0),
    IVec4::new(3, 6, 0, 0),
    IVec4::new(4, -6, 0, 0),
    IVec4::new(-5, 6, 0, 0),
    IVec4::new(7, 4, 0, 0),
    IVec4::new(-8, 2, 0, 0),
    // Filter size 5, quad sub-pixel 1.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(1, 2, 0, 0),
    IVec4::new(1, -3, 0, 0),
    IVec4::new(-4, 0, 0, 0),
    IVec4::new(4, -1, 0, 0),
    IVec4::new(-3, 4, 0, 0),
    IVec4::new(3, -5, 0, 0),
    IVec4::new(1, 6, 0, 0),
    IVec4::new(-2, -6, 0, 0),
    IVec4::new(-5, -5, 0, 0),
    IVec4::new(-8, 0, 0, 0),
    IVec4::new(8, -1, 0, 0),
    IVec4::new(4, 7, 0, 0),
    IVec4::new(7, -5, 0, 0),
    IVec4::new(2, -9, 0, 0),
    IVec4::new(-7, -6, 0, 0),
    // Filter size 5, quad sub-pixel 2.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(-1, 0, 0, 0),
    IVec4::new(-2, -2, 0, 0),
    IVec4::new(0, 3, 0, 0),
    IVec4::new(3, -2, 0, 0),
    IVec4::new(-1, -4, 0, 0),
    IVec4::new(4, 3, 0, 0),
    IVec4::new(5, -2, 0, 0),
    IVec4::new(1, -6, 0, 0),
    IVec4::new(-6, 1, 0, 0),
    IVec4::new(-2, 6, 0, 0),
    IVec4::new(5, 4, 0, 0),
    IVec4::new(-6, -3, 0, 0),
    IVec4::new(-6, 4, 0, 0),
    IVec4::new(8, 0, 0, 0),
    IVec4::new(-4, -7, 0, 0),
    // Filter size 5, quad sub-pixel 3.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(2, 0, 0, 0),
    IVec4::new(-2, 1, 0, 0),
    IVec4::new(-4, -1, 0, 0),
    IVec4::new(1, 4, 0, 0),
    IVec4::new(3, -4, 0, 0),
    IVec4::new(5, 1, 0, 0),
    IVec4::new(-4, 4, 0, 0),
    IVec4::new(3, 5, 0, 0),
    IVec4::new(-4, -5, 0, 0),
    IVec4::new(-7, -2, 0, 0),
    IVec4::new(7, -2, 0, 0),
    IVec4::new(2, -8, 0, 0),
    IVec4::new(8, 3, 0, 0),
    IVec4::new(-3, 8, 0, 0),
    IVec4::new(5, -7, 0, 0),
    // Filter size 6, quad sub-pixel 0.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(0, -1, 0, 0),
    IVec4::new(4, -3, 0, 0),
    IVec4::new(-4, 3, 0, 0),
    IVec4::new(0, 5, 0, 0),
    IVec4::new(4, 4, 0, 0),
    IVec4::new(-3, -5, 0, 0),
    IVec4::new(1, -6, 0, 0),
    IVec4::new(-6, -2, 0, 0),
    IVec4::new(7, -1, 0, 0),
    IVec4::new(0, 8, 0, 0),
    IVec4::new(-8, 3, 0, 0),
    IVec4::new(8, 3, 0, 0),
    IVec4::new(5, 7, 0, 0),
    IVec4::new(7, -6, 0, 0),
    IVec4::new(-5, 8, 0, 0),
    // Filter size 6, quad sub-pixel 1.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(2, 2, 0, 0),
    IVec4::new(0, -3, 0, 0),
    IVec4::new(3, 0, 0, 0),
    IVec4::new(-3, -1, 0, 0),
    IVec4::new(-1, 3, 0, 0),
    IVec4::new(-6, 1, 0, 0),
    IVec4::new(4, -5, 0, 0),
    IVec4::new(6, 3, 0, 0),
    IVec4::new(-6, -5, 0, 0),
    IVec4::new(-6, 5, 0, 0),
    IVec4::new(0, -8, 0, 0),
    IVec4::new(-9, -1, 0, 0),
    IVec4::new(-2, 9, 0, 0),
    IVec4::new(5, -8, 0, 0),
    IVec4::new(-3, -9, 0, 0),
    // Filter size 6, quad sub-pixel 2.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(-2, 1, 0, 0),
    IVec4::new(-1, -4, 0, 0),
    IVec4::new(5, 0, 0, 0),
    IVec4::new(2, 6, 0, 0),
    IVec4::new(-3, 6, 0, 0),
    IVec4::new(-4, -6, 0, 0),
    IVec4::new(3, -7, 0, 0),
    IVec4::new(-7, -3, 0, 0),
    IVec4::new(7, -3, 0, 0),
    IVec4::new(8, 1, 0, 0),
    IVec4::new(8, 6, 0, 0),
    IVec4::new(-10, 1, 0, 0),
    IVec4::new(-7, 8, 0, 0),
    IVec4::new(-10, 4, 0, 0),
    IVec4::new(0, 11, 0, 0),
    // Filter size 6, quad sub-pixel 3.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(1, 2, 0, 0),
    IVec4::new(2, -2, 0, 0),
    IVec4::new(-3, -3, 0, 0),
    IVec4::new(-3, 3, 0, 0),
    IVec4::new(3, -4, 0, 0),
    IVec4::new(-5, 0, 0, 0),
    IVec4::new(3, 4, 0, 0),
    IVec4::new(-2, 6, 0, 0),
    IVec4::new(-1, -7, 0, 0),
    IVec4::new(6, 5, 0, 0),
    IVec4::new(-8, 2, 0, 0),
    IVec4::new(2, 8, 0, 0),
    IVec4::new(7, -5, 0, 0),
    IVec4::new(-7, 5, 0, 0),
    IVec4::new(2, -9, 0, 0),
    // Filter size 7, quad sub-pixel 0.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(0, -2, 0, 0),
    IVec4::new(2, 2, 0, 0),
    IVec4::new(-4, -2, 0, 0),
    IVec4::new(-2, 5, 0, 0),
    IVec4::new(-7, 1, 0, 0),
    IVec4::new(4, -7, 0, 0),
    IVec4::new(7, -4, 0, 0),
    IVec4::new(6, 7, 0, 0),
    IVec4::new(9, 3, 0, 0),
    IVec4::new(-6, -9, 0, 0),
    IVec4::new(-9, 6, 0, 0),
    IVec4::new(0, -11, 0, 0),
    IVec4::new(0, 11, 0, 0),
    IVec4::new(-10, -6, 0, 0),
    IVec4::new(-7, 10, 0, 0),
    // Filter size 7, quad sub-pixel 1.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(-3, 1, 0, 0),
    IVec4::new(3, -2, 0, 0),
    IVec4::new(1, -7, 0, 0),
    IVec4::new(-6, 4, 0, 0),
    IVec4::new(2, 7, 0, 0),
    IVec4::new(-7, -4, 0, 0),
    IVec4::new(8, -1, 0, 0),
    IVec4::new(-2, -8, 0, 0),
    IVec4::new(-10, 3, 0, 0),
    IVec4::new(10, -4, 0, 0),
    IVec4::new(-4, 10, 0, 0),
    IVec4::new(4, 10, 0, 0),
    IVec4::new(-11, -2, 0, 0),
    IVec4::new(12, 1, 0, 0),
    IVec4::new(10, 7, 0, 0),
    // Filter size 7, quad sub-pixel 2.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(-1, 2, 0, 0),
    IVec4::new(-1, -4, 0, 0),
    IVec4::new(4, 1, 0, 0),
    IVec4::new(4, -4, 0, 0),
    IVec4::new(4, 5, 0, 0),
    IVec4::new(-5, -5, 0, 0),
    IVec4::new(7, 3, 0, 0),
    IVec4::new(-3, 7, 0, 0),
    IVec4::new(-8, -1, 0, 0),
    IVec4::new(-6, 6, 0, 0),
    IVec4::new(0, 9, 0, 0),
    IVec4::new(3, -10, 0, 0),
    IVec4::new(7, -8, 0, 0),
    IVec4::new(-9, -8, 0, 0),
    IVec4::new(-12, 3, 0, 0),
    // Filter size 7, quad sub-pixel 3.
    IVec4::new(0, 0, 0, 0),
    IVec4::new(1, -5, 0, 0),
    IVec4::new(-5, 1, 0, 0),
    IVec4::new(1, 5, 0, 0),
    IVec4::new(-3, -5, 0, 0),
    IVec4::new(6, 0, 0, 0),
    IVec4::new(-4, -8, 0, 0),
    IVec4::new(-10, 0, 0, 0),
    IVec4::new(10, -1, 0, 0),
    IVec4::new(5, 9, 0, 0),
    IVec4::new(8, -7, 0, 0),
    IVec4::new(9, 6, 0, 0),
    IVec4::new(-11, -4, 0, 0),
    IVec4::new(2, 12, 0, 0),
    IVec4::new(-7, -10, 0, 0),
    IVec4::new(-4, 12, 0, 0),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blue_noise_tables_cover_the_sampler_indices() {
        // `blue_noise_sampler` indexes 128x128 pixels x 8 dimensions of the
        // tiles, and 256 samples x 256 dimensions of the sequence.
        assert!(RANKING_TILE.len() >= 128 * 128 * 8);
        assert!(SCRAMBLING_TILE.len() >= 128 * 128 * 8);
        assert!(SOBOL.len() >= 256 * 256);
        assert!(
            RANKING_TILE
                .iter()
                .chain(SCRAMBLING_TILE)
                .chain(SOBOL)
                .all(|&v| v >= 0)
        );
    }

    #[test]
    fn spatial_resolve_offsets_start_each_set_at_the_center() {
        for set in SPATIAL_RESOLVE_OFFSETS.chunks(16) {
            assert_eq!(set[0], IVec4::ZERO);
        }
    }
}
