//! The reprojection map: for every pixel, the UV offset to the same surface
//! in the previous frame and how valid that history is.
//!
//! Derived from kajiya's `renderers/reprojection.rs` (Embark Studios, MIT
//! OR Apache-2.0).

use super::{GbufferDepth, extent_constants, temporal_image};
use kajiya_backend::{Format, Image, ImageUsage};
use kajiya_rg::{Handle, RenderGraphError, SimpleRenderPass, TemporalRenderGraph};

/// The reprojection map (RGBA16 snorm): `xy` UV offset to the previous
/// frame, `z` validity, `w` accuracy. Keeps this frame's depth for the next
/// one.
pub fn calculate_reprojection_map(
    rg: &mut TemporalRenderGraph,
    gbuffer_depth: &GbufferDepth,
    velocity_img: &Handle<Image>,
) -> Result<Handle<Image>, RenderGraphError> {
    let depth_desc = *gbuffer_depth.depth.desc();
    let mut output_tex = rg.create(
        depth_desc
            .usage(ImageUsage::empty())
            .format(Format::R16G16B16A16Snorm),
    );

    let mut prev_depth = temporal_image(
        rg,
        "reprojection.prev_depth",
        depth_desc
            .format(Format::R32Sfloat)
            .usage(ImageUsage::SAMPLED | ImageUsage::STORAGE),
    )?;

    let constants = extent_constants(output_tex.desc());
    let extent = output_tex.desc().extent;
    SimpleRenderPass::new_compute(
        rg.add_pass("reprojection map"),
        "reprojection::calculate_reprojection_map::calculate_reprojection_map_cs",
    )
    .read(&gbuffer_depth.depth)
    .read(&gbuffer_depth.geometric_normal)
    .read(&prev_depth)
    .read(velocity_img)
    .write(&mut output_tex)
    .constants(constants)
    .dispatch(extent);

    let extent = prev_depth.desc().extent;
    SimpleRenderPass::new_compute(
        rg.add_pass("copy depth"),
        "reprojection::copy_depth_to_r::copy_depth_to_r_cs",
    )
    .read(&gbuffer_depth.depth)
    .write(&mut prev_depth)
    .dispatch(extent);

    Ok(output_tex)
}
