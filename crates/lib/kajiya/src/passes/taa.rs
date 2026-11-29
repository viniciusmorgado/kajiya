//! Temporal anti-aliasing and upscaling.
//!
//! Derived from kajiya's `renderers/taa.rs` (Embark Studios, MIT OR
//! Apache-2.0).

use super::{
    PingPongTemporalResource, extent_constants, extent_inv_extent, input_output_extent_constants,
};
use crate::shared::passes::common::InputOutputExtentConstants;
use glam::Vec2;
use kajiya_backend::{Format, Image, ImageDesc, ImageUsage};
use kajiya_rg::{Handle, ReadOnlyHandle, RenderGraphError, SimpleRenderPass, TemporalRenderGraph};

pub struct TaaRenderer {
    temporal_tex: PingPongTemporalResource,
    temporal_velocity_tex: PingPongTemporalResource,
    temporal_smooth_var_tex: PingPongTemporalResource,
    /// The sub-pixel jitter of this frame, in pixels.
    pub current_supersample_offset: Vec2,
}

impl Default for TaaRenderer {
    fn default() -> Self {
        Self::new()
    }
}

pub struct TaaOutput {
    /// The accumulated history (kept for the next frame).
    pub temporal_out: ReadOnlyHandle<Image>,
    /// The anti-aliased image to display.
    pub this_frame_out: Handle<Image>,
}

impl TaaRenderer {
    pub fn new() -> Self {
        Self {
            temporal_tex: PingPongTemporalResource::new("taa"),
            temporal_velocity_tex: PingPongTemporalResource::new("taa.velocity"),
            temporal_smooth_var_tex: PingPongTemporalResource::new("taa.smooth_var"),
            current_supersample_offset: Vec2::ZERO,
        }
    }

    fn temporal_tex_desc(extent: [u32; 2]) -> ImageDesc {
        ImageDesc::new_2d(Format::R16G16B16A16Sfloat, extent)
            .usage(ImageUsage::SAMPLED | ImageUsage::STORAGE)
    }

    /// Resolves `input_tex` (render resolution) into `output_extent`
    /// (the temporal upscale resolution).
    pub fn render(
        &mut self,
        rg: &mut TemporalRenderGraph,
        input_tex: &Handle<Image>,
        reprojection_map: &Handle<Image>,
        depth_tex: &Handle<Image>,
        output_extent: [u32; 2],
    ) -> Result<TaaOutput, RenderGraphError> {
        let input_desc = *input_tex.desc();

        let (mut temporal_output_tex, history_tex) = self
            .temporal_tex
            .get_output_and_history(rg, Self::temporal_tex_desc(output_extent))?;

        let (mut temporal_velocity_output_tex, velocity_history_tex) =
            self.temporal_velocity_tex.get_output_and_history(
                rg,
                ImageDesc::new_2d(Format::R16G16Sfloat, output_extent)
                    .usage(ImageUsage::SAMPLED | ImageUsage::STORAGE),
            )?;

        let mut reprojected_history_img = rg.create(Self::temporal_tex_desc(output_extent));
        let mut closest_velocity_img =
            rg.create(ImageDesc::new_2d(Format::R16G16Sfloat, output_extent));

        let constants = InputOutputExtentConstants {
            input_tex_size: extent_inv_extent(&input_desc),
            output_tex_size: extent_inv_extent(reprojected_history_img.desc()),
        };
        let extent = reprojected_history_img.desc().extent;
        SimpleRenderPass::new_compute(
            rg.add_pass("reproject taa"),
            "taa::reproject_history::reproject_history_cs",
        )
        .read(&history_tex)
        .read(reprojection_map)
        .read(depth_tex)
        .write(&mut reprojected_history_img)
        .write(&mut closest_velocity_img)
        .constants(constants)
        .dispatch(extent);

        let (mut smooth_var_output_tex, smooth_var_history_tex) =
            self.temporal_smooth_var_tex.get_output_and_history(
                rg,
                ImageDesc::new_2d(Format::R16G16B16A16Sfloat, output_extent)
                    .usage(ImageUsage::SAMPLED | ImageUsage::STORAGE),
            )?;

        let mut filtered_input_img = rg.create(ImageDesc::new_2d(
            Format::R16G16B16A16Sfloat,
            input_desc.extent_2d(),
        ));
        let mut filtered_input_deviation_img = rg.create(ImageDesc::new_2d(
            Format::R16G16B16A16Sfloat,
            input_desc.extent_2d(),
        ));

        let extent = filtered_input_img.desc().extent;
        SimpleRenderPass::new_compute(
            rg.add_pass("taa filter input"),
            "taa::filter_input::filter_input_cs",
        )
        .read(input_tex)
        .read(depth_tex)
        .write(&mut filtered_input_img)
        .write(&mut filtered_input_deviation_img)
        .dispatch(extent);

        let mut filtered_history_img = rg.create(ImageDesc::new_2d(
            Format::R16G16B16A16Sfloat,
            filtered_input_img.desc().extent_2d(),
        ));
        let constants = input_output_extent_constants(reprojected_history_img.desc(), &input_desc);
        let extent = filtered_history_img.desc().extent;
        SimpleRenderPass::new_compute(
            rg.add_pass("taa filter history"),
            "taa::filter_history::filter_history_cs",
        )
        .read(&reprojected_history_img)
        .write(&mut filtered_history_img)
        .constants(constants)
        .dispatch(extent);

        let input_prob_img = {
            let mut input_prob_img =
                rg.create(ImageDesc::new_2d(Format::R16Sfloat, input_desc.extent_2d()));
            let extent = input_prob_img.desc().extent;
            SimpleRenderPass::new_compute(
                rg.add_pass("taa input prob"),
                "taa::input_prob::input_prob_cs",
            )
            .read(input_tex)
            .read(&filtered_input_img)
            .read(&filtered_input_deviation_img)
            .read(&reprojected_history_img)
            .read(&filtered_history_img)
            .read(reprojection_map)
            .read(depth_tex)
            .read(&smooth_var_history_tex)
            .read(&velocity_history_tex)
            .write(&mut input_prob_img)
            // The input size, in the `output_tex_size` field.
            .constants(extent_constants(&input_desc))
            .dispatch(extent);

            let mut prob_filtered1_img = rg.create(*input_prob_img.desc());
            SimpleRenderPass::new_compute(
                rg.add_pass("taa prob filter"),
                "taa::filter_prob::filter_prob_cs",
            )
            .read(&input_prob_img)
            .write(&mut prob_filtered1_img)
            .dispatch(extent);

            let mut prob_filtered2_img = rg.create(*input_prob_img.desc());
            SimpleRenderPass::new_compute(
                rg.add_pass("taa prob filter2"),
                "taa::filter_prob2::filter_prob2_cs",
            )
            .read(&prob_filtered1_img)
            .write(&mut prob_filtered2_img)
            .dispatch(extent);

            prob_filtered2_img
        };

        let mut this_frame_output_img = rg.create(Self::temporal_tex_desc(output_extent));
        let constants = input_output_extent_constants(&input_desc, temporal_output_tex.desc());
        let extent = temporal_output_tex.desc().extent;
        SimpleRenderPass::new_compute(rg.add_pass("taa"), "taa::taa::taa_cs")
            .read(input_tex)
            .read(&reprojected_history_img)
            .read(reprojection_map)
            .read(&closest_velocity_img)
            .read(&velocity_history_tex)
            .read(depth_tex)
            .read(&smooth_var_history_tex)
            .read(&input_prob_img)
            .write(&mut temporal_output_tex)
            .write(&mut this_frame_output_img)
            .write(&mut smooth_var_output_tex)
            .write(&mut temporal_velocity_output_tex)
            .constants(constants)
            .dispatch(extent);

        Ok(TaaOutput {
            temporal_out: temporal_output_tex.into(),
            this_frame_out: this_frame_output_img,
        })
    }
}
