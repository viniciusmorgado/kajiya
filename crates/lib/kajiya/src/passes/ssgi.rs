//! Screen-space ambient occlusion (kajiya's "SSGI", run in its AO-only
//! configuration): half-resolution horizon-based AO, a spatial filter, a
//! depth-aware upsample and a temporal filter.
//!
//! Derived from kajiya's `renderers/ssgi.rs` (Embark Studios, MIT OR
//! Apache-2.0).

use super::{GbufferDepth, PingPongTemporalResource, extent_constants, extent_inv_extent};
use crate::shared::passes::ssgi::SsgiConstants;
use kajiya_backend::{Format, Image, ImageDesc, ImageUsage};
use kajiya_rg::{Handle, RenderGraph, RenderGraphError, SimpleRenderPass, TemporalRenderGraph};

const INTERNAL_TEX_FMT: Format = Format::R16Sfloat;
const FINAL_TEX_FMT: Format = Format::R8Unorm;

pub struct SsgiRenderer {
    ssgi_tex: PingPongTemporalResource,
}

impl Default for SsgiRenderer {
    fn default() -> Self {
        Self {
            ssgi_tex: PingPongTemporalResource::new("ssgi"),
        }
    }
}

impl SsgiRenderer {
    /// The ambient occlusion at full resolution (R8, 1 = unoccluded).
    pub fn render(
        &mut self,
        rg: &mut TemporalRenderGraph,
        gbuffer_depth: &mut GbufferDepth,
        reprojection_map: &Handle<Image>,
        prev_radiance: &Handle<Image>,
    ) -> Result<Handle<Image>, RenderGraphError> {
        let gbuffer_desc = *gbuffer_depth.gbuffer.desc();
        let gbuffer_depth = gbuffer_depth.half_res(rg);

        let mut ssgi_tex = rg.create(
            gbuffer_desc
                .usage(ImageUsage::empty())
                .half_res()
                .format(INTERNAL_TEX_FMT),
        );

        let constants = SsgiConstants::default_with_size(
            extent_inv_extent(&gbuffer_desc),
            extent_inv_extent(ssgi_tex.desc()),
        );
        let extent = ssgi_tex.desc().extent;
        SimpleRenderPass::new_compute(rg.add_pass("ssao"), "ssgi::ssgi::ssgi_cs")
            .read(&gbuffer_depth.gbuffer)
            .read(gbuffer_depth.half_depth())
            .read(gbuffer_depth.half_view_normal())
            .read(prev_radiance)
            .read(reprojection_map)
            .write(&mut ssgi_tex)
            .constants(constants)
            .dispatch(extent);

        Self::filter_ssgi(
            rg,
            &ssgi_tex,
            gbuffer_depth,
            reprojection_map,
            &mut self.ssgi_tex,
        )
    }

    fn filter_ssgi(
        rg: &mut TemporalRenderGraph,
        input: &Handle<Image>,
        gbuffer_depth: &GbufferDepth,
        reprojection_map: &Handle<Image>,
        temporal_tex: &mut PingPongTemporalResource,
    ) -> Result<Handle<Image>, RenderGraphError> {
        let gbuffer_desc = *gbuffer_depth.gbuffer.desc();

        let upsampled_tex = {
            let mut spatially_filtered_tex = rg.create(
                gbuffer_desc
                    .usage(ImageUsage::empty())
                    .half_res()
                    .format(INTERNAL_TEX_FMT),
            );

            let constants = extent_constants(spatially_filtered_tex.desc());
            let extent = spatially_filtered_tex.desc().extent;
            SimpleRenderPass::new_compute(
                rg.add_pass("ssao spatial"),
                "ssgi::spatial_filter::spatial_filter_cs",
            )
            .read(input)
            .read(gbuffer_depth.half_depth())
            .read(gbuffer_depth.half_view_normal())
            .write(&mut spatially_filtered_tex)
            .constants(constants)
            .dispatch(extent);

            Self::upsample_ssgi(
                rg,
                &spatially_filtered_tex,
                &gbuffer_depth.depth,
                &gbuffer_depth.gbuffer,
            )
        };

        let (mut history_output_tex, history_tex) = temporal_tex
            .get_output_and_history(rg, Self::temporal_tex_desc(gbuffer_desc.extent_2d()))?;

        let mut filtered_output_tex = rg.create(gbuffer_desc.format(FINAL_TEX_FMT));

        let constants = extent_constants(history_output_tex.desc());
        let extent = history_output_tex.desc().extent;
        SimpleRenderPass::new_compute(
            rg.add_pass("ssao temporal"),
            "ssgi::temporal_filter::temporal_filter_cs",
        )
        .read(&upsampled_tex)
        .read(&history_tex)
        .read(reprojection_map)
        .write(&mut filtered_output_tex)
        .write(&mut history_output_tex)
        .constants(constants)
        .dispatch(extent);

        Ok(filtered_output_tex)
    }

    fn temporal_tex_desc(extent: [u32; 2]) -> ImageDesc {
        ImageDesc::new_2d(INTERNAL_TEX_FMT, extent).usage(ImageUsage::SAMPLED | ImageUsage::STORAGE)
    }

    fn upsample_ssgi(
        rg: &mut RenderGraph,
        ssgi: &Handle<Image>,
        depth: &Handle<Image>,
        gbuffer: &Handle<Image>,
    ) -> Handle<Image> {
        let mut output_tex = rg.create(
            gbuffer
                .desc()
                .usage(ImageUsage::empty())
                .format(INTERNAL_TEX_FMT),
        );
        let constants = extent_constants(output_tex.desc());
        let extent = output_tex.desc().extent;
        SimpleRenderPass::new_compute(rg.add_pass("ssao upsample"), "ssgi::upsample::upsample_cs")
            .read(ssgi)
            .read(depth)
            .read(gbuffer)
            .write(&mut output_tex)
            .constants(constants)
            .dispatch(extent);
        output_tex
    }
}
