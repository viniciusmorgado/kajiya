//! Ray-traced diffuse GI with ReSTIR.
//!
//! Ported from kajiya's `renderers/rtdgi.rs` (Embark Studios, MIT OR
//! Apache-2.0). One diffuse ray per half-resolution pixel, resampled
//! temporally and spatially (ReSTIR GI), resolved at full resolution and
//! denoised:
//!
//! 1. [`RtdgiRenderer::reproject`] (early in the frame, so the trace can
//!    reuse last frame's GI for on-screen hits): `rtdgi::fullres_reproject`.
//! 2. [`RtdgiRenderer::render`]:
//!    - `half_res::extract_half_res_ssao` (the SSAO at half resolution);
//!    - `rtdgi::diffuse_validate` (ray generation): on validation frames,
//!      re-traces last frame's picks, refreshing their radiance and
//!      flagging changes;
//!    - `rtdgi::trace_diffuse` (ray generation): new candidates (near field
//!      only on validation frames), shaded with the sun, emissive and
//!      triangle lights, the reprojected GI for on-screen hits and the
//!      irradiance cache otherwise;
//!    - `rtdgi::temporal_validity_integrate`, `rtdgi::restir_temporal`,
//!      [`RtdgiRenderer::spatial_reuse_pass_count`] x
//!      `rtdgi::restir_spatial`, optionally `rtdgi::restir_check` (ray
//!      generation), `rtdgi::restir_resolve` (full resolution);
//!    - `rtdgi::temporal_filter` and `rtdgi::spatial_filter`.
//!
//! The ray generation passes use the G-buffer hit group and the G-buffer
//! and shadow miss shaders. In kajiya's frame this runs after the
//! irradiance cache is traced and summed, and its output feeds the
//! lighting pass and, through [`RtdgiOutput::candidates`], the
//! reflections.
//!
//! Unlike kajiya, the bindless set is not bound to the compute passes
//! whose shaders do not use it (`restir_temporal`, `spatial_filter`).
//!
//! Knobs: [`RtdgiRenderer::spatial_reuse_pass_count`],
//! [`RtdgiRenderer::use_raytraced_reservoir_visibility`]; the compile-time
//! settings are in `crate::shared::passes::rtdgi`.

use super::super::{GbufferDepth, PingPongTemporalResource, extent_inv_extent, half_res};
use super::ircache::{IrcacheRenderState, gbuffer_and_shadow_miss, gbuffer_hit};
use super::wrc::WrcRenderState;
use crate::shared::passes::common::ExtentConstants;
use crate::shared::passes::rtdgi::{
    RtdgiGbufferConstants, RtdgiGbufferOutputConstants, RtdgiRestirSpatialConstants,
    RtdgiTemporalFilterConstants,
};
use kajiya_backend::pipeline::DescriptorSet;
use kajiya_backend::{Format, Image, ImageDesc, ImageUsage, RayTracingAcceleration};
use kajiya_rg::{Handle, RenderGraphError, SimpleRenderPass, TemporalRenderGraph};

/// The half-resolution candidates of the diffuse rays, reused by the
/// reflections (`RendererSettings::reflections.reuse_rtdgi_rays`), which
/// also write their own candidates into them.
pub struct RtdgiCandidates {
    /// RGBA16F radiance.
    pub candidate_radiance_tex: Handle<Image>,
    /// RGBA8 snorm hit normal.
    pub candidate_normal_tex: Handle<Image>,
    /// RGBA16F hit offset and distance.
    pub candidate_hit_tex: Handle<Image>,
}

/// What the diffuse GI produces.
pub struct RtdgiOutput {
    /// Filtered irradiance at render resolution (RGBA16F).
    pub screen_irradiance_tex: Handle<Image>,
    pub candidates: RtdgiCandidates,
}

/// Last frame's GI reprojected into this frame, from
/// [`RtdgiRenderer::reproject`].
pub struct ReprojectedRtdgi {
    reprojected_history_tex: Handle<Image>,
    temporal_output_tex: Handle<Image>,
}

const COLOR_BUFFER_FORMAT: Format = Format::R16G16B16A16Sfloat;

pub struct RtdgiRenderer {
    temporal_radiance_tex: PingPongTemporalResource,
    temporal_ray_orig_tex: PingPongTemporalResource,
    temporal_ray_tex: PingPongTemporalResource,
    temporal_reservoir_tex: PingPongTemporalResource,
    temporal_candidate_tex: PingPongTemporalResource,

    temporal_invalidity_tex: PingPongTemporalResource,

    temporal2_tex: PingPongTemporalResource,
    temporal2_variance_tex: PingPongTemporalResource,
    temporal_hit_normal_tex: PingPongTemporalResource,

    /// Spatial ReSTIR passes (kajiya: 2).
    pub spatial_reuse_pass_count: u32,
    /// Trace the visibility of the final reservoir picks
    /// (`rtdgi::restir_check`) instead of only raymarching it in screen
    /// space (kajiya: off).
    pub use_raytraced_reservoir_visibility: bool,
}

impl Default for RtdgiRenderer {
    fn default() -> Self {
        Self {
            temporal_radiance_tex: PingPongTemporalResource::new("rtdgi.radiance"),
            temporal_ray_orig_tex: PingPongTemporalResource::new("rtdgi.ray_orig"),
            temporal_ray_tex: PingPongTemporalResource::new("rtdgi.ray"),
            temporal_reservoir_tex: PingPongTemporalResource::new("rtdgi.reservoir"),
            temporal_candidate_tex: PingPongTemporalResource::new("rtdgi.candidate"),
            temporal_invalidity_tex: PingPongTemporalResource::new("rtdgi.invalidity"),
            temporal2_tex: PingPongTemporalResource::new("rtdgi.temporal2"),
            temporal2_variance_tex: PingPongTemporalResource::new("rtdgi.temporal2_var"),
            temporal_hit_normal_tex: PingPongTemporalResource::new("rtdgi.hit_normal"),
            spatial_reuse_pass_count: 2,
            use_raytraced_reservoir_visibility: false,
        }
    }
}

fn storage_desc(format: Format, extent: [u32; 2]) -> ImageDesc {
    ImageDesc::new_2d(format, extent).usage(ImageUsage::SAMPLED | ImageUsage::STORAGE)
}

impl RtdgiRenderer {
    fn temporal_tex_desc(extent: [u32; 2]) -> ImageDesc {
        storage_desc(COLOR_BUFFER_FORMAT, extent)
    }

    #[allow(clippy::too_many_arguments)]
    fn temporal(
        &mut self,
        rg: &mut TemporalRenderGraph,
        input_color: &Handle<Image>,
        gbuffer_depth: &GbufferDepth,
        reprojection_map: &Handle<Image>,
        reprojected_history_tex: &Handle<Image>,
        rt_history_invalidity_tex: &Handle<Image>,
        mut temporal_output_tex: Handle<Image>,
    ) -> Result<Handle<Image>, RenderGraphError> {
        let (mut temporal_variance_output_tex, variance_history_tex) =
            self.temporal2_variance_tex.get_output_and_history(
                rg,
                storage_desc(Format::R16G16Sfloat, input_color.desc().extent_2d()),
            )?;

        let mut temporal_filtered_tex = rg.create(
            gbuffer_depth
                .gbuffer
                .desc()
                .usage(ImageUsage::empty())
                .format(Format::R16G16B16A16Sfloat),
        );

        let constants = RtdgiTemporalFilterConstants {
            output_tex_size: extent_inv_extent(temporal_output_tex.desc()),
            gbuffer_tex_size: extent_inv_extent(gbuffer_depth.gbuffer.desc()),
        };
        let extent = temporal_output_tex.desc().extent;
        SimpleRenderPass::new_compute(
            rg.add_pass("rtdgi temporal"),
            "rtdgi::temporal_filter::temporal_filter_cs",
        )
        .read(input_color)
        .read(reprojected_history_tex)
        .read(&variance_history_tex)
        .read(reprojection_map)
        .read(rt_history_invalidity_tex)
        .write(&mut temporal_filtered_tex)
        .write(&mut temporal_output_tex)
        .write(&mut temporal_variance_output_tex)
        .constants(constants)
        .dispatch(extent);

        Ok(temporal_filtered_tex)
    }

    fn spatial(
        rg: &mut TemporalRenderGraph,
        input_color: &Handle<Image>,
        gbuffer_depth: &GbufferDepth,
        ssao_tex: &Handle<Image>,
    ) -> Handle<Image> {
        let mut spatial_filtered_tex =
            rg.create(Self::temporal_tex_desc(input_color.desc().extent_2d()));

        let constants = ExtentConstants {
            output_tex_size: extent_inv_extent(spatial_filtered_tex.desc()),
        };
        let extent = spatial_filtered_tex.desc().extent;
        SimpleRenderPass::new_compute(
            rg.add_pass("rtdgi spatial"),
            "rtdgi::spatial_filter::spatial_filter_cs",
        )
        .read(input_color)
        .read(&gbuffer_depth.depth)
        .read(ssao_tex)
        .read(&gbuffer_depth.geometric_normal)
        .write(&mut spatial_filtered_tex)
        .constants(constants)
        .dispatch(extent);

        spatial_filtered_tex
    }

    /// Reprojects last frame's filtered GI into this frame; call before the
    /// passes that read [`RtdgiRenderer::render`]'s reprojected GI.
    pub fn reproject(
        &mut self,
        rg: &mut TemporalRenderGraph,
        reprojection_map: &Handle<Image>,
    ) -> Result<ReprojectedRtdgi, RenderGraphError> {
        let gbuffer_extent = reprojection_map.desc().extent_2d();

        let (temporal_output_tex, history_tex) = self
            .temporal2_tex
            .get_output_and_history(rg, Self::temporal_tex_desc(gbuffer_extent))?;

        let mut reprojected_history_tex = rg.create(Self::temporal_tex_desc(gbuffer_extent));

        let constants = ExtentConstants {
            output_tex_size: extent_inv_extent(reprojected_history_tex.desc()),
        };
        let extent = reprojected_history_tex.desc().extent;
        SimpleRenderPass::new_compute(
            rg.add_pass("rtdgi reproject"),
            "rtdgi::fullres_reproject::fullres_reproject_cs",
        )
        .read(&history_tex)
        .read(reprojection_map)
        .write(&mut reprojected_history_tex)
        .constants(constants)
        .dispatch(extent);

        Ok(ReprojectedRtdgi {
            reprojected_history_tex,
            temporal_output_tex,
        })
    }

    /// Traces, resamples, resolves and filters the diffuse GI. `sky_cube`
    /// is the convolved sky (kajiya's frame passes that one), `ssao_tex`
    /// the full-resolution SSAO of `passes::ssgi`. The half-resolution
    /// G-buffer must be extracted already (`GbufferDepth::half_res`).
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        rg: &mut TemporalRenderGraph,
        reprojected: ReprojectedRtdgi,
        gbuffer_depth: &GbufferDepth,
        reprojection_map: &Handle<Image>,
        sky_cube: &Handle<Image>,
        bindless_descriptor_set: DescriptorSet,
        ircache: &mut IrcacheRenderState,
        wrc: &WrcRenderState,
        tlas: &Handle<RayTracingAcceleration>,
        ssao_tex: &Handle<Image>,
    ) -> Result<RtdgiOutput, RenderGraphError> {
        let ReprojectedRtdgi {
            reprojected_history_tex,
            temporal_output_tex,
        } = reprojected;

        let half_ssao_tex = half_res::extract_half_res_ssao(rg, ssao_tex);

        let gbuffer_desc = *gbuffer_depth.gbuffer.desc();
        let half_extent = gbuffer_desc.half_res().extent_2d();
        let gbuffer_constants = RtdgiGbufferConstants {
            gbuffer_tex_size: extent_inv_extent(&gbuffer_desc),
        };

        let (mut hit_normal_output_tex, hit_normal_history_tex) = self
            .temporal_hit_normal_tex
            .get_output_and_history(rg, storage_desc(Format::R8G8B8A8Unorm, half_extent))?;

        let (mut candidate_output_tex, candidate_history_tex) = self
            .temporal_candidate_tex
            .get_output_and_history(rg, storage_desc(Format::R16G16B16A16Sfloat, half_extent))?;

        let half_desc = gbuffer_desc.usage(ImageUsage::empty()).half_res();

        let mut candidate_radiance_tex = rg.create(half_desc.format(Format::R16G16B16A16Sfloat));
        let mut candidate_normal_tex = rg.create(half_desc.format(Format::R8G8B8A8Snorm));
        let mut candidate_hit_tex = rg.create(half_desc.format(Format::R16G16B16A16Sfloat));
        let mut temporal_reservoir_packed_tex =
            rg.create(half_desc.format(Format::R32G32B32A32Uint));

        let half_depth_tex = gbuffer_depth.half_depth();
        let half_view_normal_tex = gbuffer_depth.half_view_normal();

        let (mut invalidity_output_tex, invalidity_history_tex) = self
            .temporal_invalidity_tex
            .get_output_and_history(rg, storage_desc(Format::R16G16Sfloat, half_extent))?;

        let (radiance_tex, mut temporal_reservoir_tex) = {
            let (mut radiance_output_tex, mut radiance_history_tex) = self
                .temporal_radiance_tex
                .get_output_and_history(rg, Self::temporal_tex_desc(half_extent))?;

            let (mut ray_orig_output_tex, ray_orig_history_tex) =
                self.temporal_ray_orig_tex.get_output_and_history(
                    rg,
                    storage_desc(Format::R32G32B32A32Sfloat, half_extent),
                )?;

            let (mut ray_output_tex, ray_history_tex) =
                self.temporal_ray_tex.get_output_and_history(
                    rg,
                    storage_desc(Format::R16G16B16A16Sfloat, half_extent),
                )?;

            let mut rt_history_validity_pre_input_tex =
                rg.create(half_desc.format(Format::R8Unorm));

            let (mut reservoir_output_tex, mut reservoir_history_tex) = self
                .temporal_reservoir_tex
                .get_output_and_history(rg, storage_desc(Format::R32G32Uint, half_extent))?;

            let trace_extent = candidate_radiance_tex.desc().extent;

            SimpleRenderPass::new_rt(
                rg.add_pass("rtdgi validate"),
                "rtdgi::diffuse_validate::diffuse_validate_rgen",
                gbuffer_and_shadow_miss(),
                gbuffer_hit(),
            )
            .read(half_view_normal_tex)
            .read(&gbuffer_depth.depth)
            .read(&reprojected_history_tex)
            .write(&mut reservoir_history_tex)
            .read(&ray_history_tex)
            .read(reprojection_map)
            .bind_mut(ircache)
            .bind(wrc)
            .read(sky_cube)
            .write(&mut radiance_history_tex)
            .read(&ray_orig_history_tex)
            .write(&mut rt_history_validity_pre_input_tex)
            .constants(gbuffer_constants)
            .raw_descriptor_set(1, bindless_descriptor_set)
            .trace_rays(tlas, trace_extent);

            let mut rt_history_validity_input_tex = rg.create(half_desc.format(Format::R8Unorm));

            SimpleRenderPass::new_rt(
                rg.add_pass("rtdgi trace"),
                "rtdgi::trace_diffuse::trace_diffuse_rgen",
                gbuffer_and_shadow_miss(),
                gbuffer_hit(),
            )
            .read(half_view_normal_tex)
            .read(&gbuffer_depth.depth)
            .read(&reprojected_history_tex)
            .read(reprojection_map)
            .bind_mut(ircache)
            .bind(wrc)
            .read(sky_cube)
            .read(&ray_orig_history_tex)
            .write(&mut candidate_radiance_tex)
            .write(&mut candidate_normal_tex)
            .write(&mut candidate_hit_tex)
            .read(&rt_history_validity_pre_input_tex)
            .write(&mut rt_history_validity_input_tex)
            .constants(gbuffer_constants)
            .raw_descriptor_set(1, bindless_descriptor_set)
            .trace_rays(tlas, trace_extent);

            let constants = RtdgiGbufferOutputConstants {
                gbuffer_tex_size: extent_inv_extent(&gbuffer_desc),
                output_tex_size: extent_inv_extent(invalidity_output_tex.desc()),
            };
            let extent = invalidity_output_tex.desc().extent;
            SimpleRenderPass::new_compute(
                rg.add_pass("validity integrate"),
                "rtdgi::temporal_validity_integrate::temporal_validity_integrate_cs",
            )
            .read(&rt_history_validity_input_tex)
            .read(&invalidity_history_tex)
            .read(reprojection_map)
            .read(half_view_normal_tex)
            .read(half_depth_tex)
            .write(&mut invalidity_output_tex)
            .constants(constants)
            .dispatch(extent);

            let extent = radiance_output_tex.desc().extent;
            SimpleRenderPass::new_compute(
                rg.add_pass("restir temporal"),
                "rtdgi::restir_temporal::restir_temporal_cs",
            )
            .read(half_view_normal_tex)
            .read(&gbuffer_depth.depth)
            .read(&candidate_radiance_tex)
            .read(&candidate_normal_tex)
            .read(&candidate_hit_tex)
            .read(&radiance_history_tex)
            .read(&ray_orig_history_tex)
            .read(&ray_history_tex)
            .read(&reservoir_history_tex)
            .read(reprojection_map)
            .read(&hit_normal_history_tex)
            .read(&candidate_history_tex)
            .read(&invalidity_output_tex)
            .write(&mut radiance_output_tex)
            .write(&mut ray_orig_output_tex)
            .write(&mut ray_output_tex)
            .write(&mut hit_normal_output_tex)
            .write(&mut reservoir_output_tex)
            .write(&mut candidate_output_tex)
            .write(&mut temporal_reservoir_packed_tex)
            .constants(gbuffer_constants)
            .dispatch(extent);

            (radiance_output_tex, reservoir_output_tex)
        };

        let irradiance_tex = {
            let storage_half_desc = gbuffer_desc
                .usage(ImageUsage::SAMPLED | ImageUsage::STORAGE)
                .half_res();

            let mut reservoir_output_tex0 = rg.create(storage_half_desc.format(Format::R32G32Uint));
            let mut reservoir_output_tex1 = rg.create(storage_half_desc.format(Format::R32G32Uint));

            // Only needed with `RTDGI_RESTIR_SPATIAL_USE_RAYMARCH_COLOR_BOUNCE`
            // (off; the shaders do not declare them). Consider making that a
            // CPU-side setting too.
            let mut bounced_radiance_output_tex0 =
                rg.create(storage_half_desc.format(Format::B10G11R11UfloatPack32));
            let mut bounced_radiance_output_tex1 =
                rg.create(storage_half_desc.format(Format::B10G11R11UfloatPack32));

            let mut reservoir_input_tex = &mut temporal_reservoir_tex;
            let mut bounced_radiance_input_tex = &radiance_tex;

            for spatial_reuse_pass_idx in 0..self.spatial_reuse_pass_count {
                // Only check occlusion in the last resampling pass;
                // otherwise darkening accumulates.
                let perform_occlusion_raymarch =
                    u32::from(spatial_reuse_pass_idx + 1 == self.spatial_reuse_pass_count);

                let occlusion_raymarch_importance_only =
                    u32::from(self.use_raytraced_reservoir_visibility);

                let constants = RtdgiRestirSpatialConstants {
                    gbuffer_tex_size: extent_inv_extent(&gbuffer_desc),
                    output_tex_size: extent_inv_extent(reservoir_output_tex0.desc()),
                    spatial_reuse_pass_idx,
                    perform_occlusion_raymarch,
                    occlusion_raymarch_importance_only,
                    pad: 0,
                };
                let extent = reservoir_output_tex0.desc().extent;
                SimpleRenderPass::new_compute(
                    rg.add_pass("restir spatial"),
                    "rtdgi::restir_spatial::restir_spatial_cs",
                )
                .read(reservoir_input_tex)
                .read(bounced_radiance_input_tex)
                .read(half_view_normal_tex)
                .read(half_depth_tex)
                .read(&gbuffer_depth.depth)
                .read(&half_ssao_tex)
                .read(&temporal_reservoir_packed_tex)
                .read(&reprojected_history_tex)
                .write(&mut reservoir_output_tex0)
                .write(&mut bounced_radiance_output_tex0)
                .constants(constants)
                .dispatch(extent);

                std::mem::swap(&mut reservoir_output_tex0, &mut reservoir_output_tex1);
                std::mem::swap(
                    &mut bounced_radiance_output_tex0,
                    &mut bounced_radiance_output_tex1,
                );

                reservoir_input_tex = &mut reservoir_output_tex1;
                bounced_radiance_input_tex = &bounced_radiance_output_tex1;
            }

            if self.use_raytraced_reservoir_visibility {
                SimpleRenderPass::new_rt(
                    rg.add_pass("restir check"),
                    "rtdgi::restir_check::restir_check_rgen",
                    gbuffer_and_shadow_miss(),
                    gbuffer_hit(),
                )
                .read(half_depth_tex)
                .read(&temporal_reservoir_packed_tex)
                .write(reservoir_input_tex)
                .constants(gbuffer_constants)
                .raw_descriptor_set(1, bindless_descriptor_set)
                .trace_rays(tlas, candidate_radiance_tex.desc().extent);
            }

            let mut irradiance_output_tex = rg.create(
                gbuffer_desc
                    .usage(ImageUsage::empty())
                    .format(COLOR_BUFFER_FORMAT),
            );

            let constants = RtdgiGbufferOutputConstants {
                gbuffer_tex_size: extent_inv_extent(&gbuffer_desc),
                output_tex_size: extent_inv_extent(irradiance_output_tex.desc()),
            };
            let extent = irradiance_output_tex.desc().extent;
            SimpleRenderPass::new_compute(
                rg.add_pass("restir resolve"),
                "rtdgi::restir_resolve::restir_resolve_cs",
            )
            .read(&radiance_tex)
            .read(reservoir_input_tex)
            .read(&gbuffer_depth.gbuffer)
            .read(&gbuffer_depth.depth)
            .read(half_view_normal_tex)
            .read(half_depth_tex)
            .read(ssao_tex)
            .read(&candidate_radiance_tex)
            .read(&candidate_hit_tex)
            .read(&temporal_reservoir_packed_tex)
            .read(bounced_radiance_input_tex)
            .write(&mut irradiance_output_tex)
            .raw_descriptor_set(1, bindless_descriptor_set)
            .constants(constants)
            .dispatch(extent);

            irradiance_output_tex
        };

        let filtered_tex = self.temporal(
            rg,
            &irradiance_tex,
            gbuffer_depth,
            reprojection_map,
            &reprojected_history_tex,
            &invalidity_output_tex,
            temporal_output_tex,
        )?;

        let filtered_tex = Self::spatial(rg, &filtered_tex, gbuffer_depth, ssao_tex);

        Ok(RtdgiOutput {
            screen_irradiance_tex: filtered_tex,
            candidates: RtdgiCandidates {
                candidate_radiance_tex,
                candidate_normal_tex,
                candidate_hit_tex,
            },
        })
    }
}
