//! Tile-based motion blur from the reprojection map.
//!
//! Derived from kajiya's `renderers/motion_blur.rs` (Embark Studios, MIT OR
//! Apache-2.0).

use super::extent_inv_extent;
use crate::shared::passes::motion_blur::MotionBlurConstants;
use kajiya_backend::{Format, Image};
use kajiya_rg::{Handle, RenderGraph, SimpleRenderPass};

/// Pixels per velocity tile, per axis.
pub const VELOCITY_TILE_SIZE: u32 = 16;

/// `input` blurred along the screen-space motion of `reprojection_map`.
pub fn motion_blur(
    rg: &mut RenderGraph,
    input: &Handle<Image>,
    depth: &Handle<Image>,
    reprojection_map: &Handle<Image>,
) -> Handle<Image> {
    let mut velocity_reduced_x = rg.create(
        reprojection_map
            .desc()
            .div_up_extent([VELOCITY_TILE_SIZE, 1, 1])
            .format(Format::R16G16Sfloat),
    );
    let extent = velocity_reduced_x.desc().extent;
    SimpleRenderPass::new_compute(
        rg.add_pass("velocity reduce x"),
        "motion_blur::velocity_reduce_x_cs",
    )
    .read(reprojection_map)
    .write(&mut velocity_reduced_x)
    .dispatch(extent);

    let mut velocity_reduced_y =
        rg.create(
            velocity_reduced_x
                .desc()
                .div_up_extent([1, VELOCITY_TILE_SIZE, 1]),
        );
    // kajiya dispatches the x-reduced extent here; the y-reduced one covers
    // every output texel without writing out of bounds.
    let extent = velocity_reduced_y.desc().extent;
    SimpleRenderPass::new_compute(
        rg.add_pass("velocity reduce y"),
        "motion_blur::velocity_reduce_y_cs",
    )
    .read(&velocity_reduced_x)
    .write(&mut velocity_reduced_y)
    .dispatch(extent);

    let mut velocity_dilated = rg.create(*velocity_reduced_y.desc());
    SimpleRenderPass::new_compute(
        rg.add_pass("velocity dilate"),
        "motion_blur::velocity_dilate_cs",
    )
    .read(&velocity_reduced_y)
    .write(&mut velocity_dilated)
    .dispatch(extent);

    let mut output = rg.create(*input.desc());

    // TODO: account for the frame rate, like kajiya's HLSL version did.
    let motion_blur_scale: f32 = 1.0;

    let constants = MotionBlurConstants {
        depth_tex_size: extent_inv_extent(depth.desc()),
        output_tex_size: extent_inv_extent(output.desc()),
        motion_blur_scale,
        pad: [0; 3],
    };
    let extent = output.desc().extent;
    SimpleRenderPass::new_compute(rg.add_pass("motion blur"), "motion_blur::motion_blur_cs")
        .read(input)
        .read(reprojection_map)
        .read(&velocity_dilated)
        .read(depth)
        .write(&mut output)
        .constants(constants)
        .dispatch(extent);

    output
}
