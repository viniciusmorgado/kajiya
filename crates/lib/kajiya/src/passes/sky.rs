//! The procedural sky cube map and its convolution.
//!
//! Derived from kajiya's `renderers/sky.rs` (Embark Studios, MIT OR
//! Apache-2.0).

use crate::shared::passes::sky::{CONVOLVED_SKY_CUBE_WIDTH, CubeConstants, SKY_CUBE_WIDTH};
use kajiya_backend::{Format, Image, ImageDesc, ImageViewDesc, ImageViewType};
use kajiya_rg::{Handle, RenderGraph, SimpleRenderPass};

/// The view a cube map is written through: its faces as a 2D array.
pub(crate) fn cube_faces_view() -> ImageViewDesc {
    ImageViewDesc::default().view_type(ImageViewType::Tex2dArray)
}

/// The atmosphere, for the frame's sun, in a 64x64 cube map (RGBA16F,
/// pre-exposed).
pub fn render_sky_cube(rg: &mut RenderGraph) -> Handle<Image> {
    let width = SKY_CUBE_WIDTH;
    let mut sky_tex = rg.create(ImageDesc::new_cube(Format::R16G16B16A16Sfloat, width));

    SimpleRenderPass::new_compute(rg.add_pass("sky cube"), "sky::comp_cube::comp_cube_cs")
        .write_view(&mut sky_tex, cube_faces_view())
        .constants(CubeConstants::new(width))
        .dispatch([width, width, 6]);

    sky_tex
}

/// `input` convolved with a narrow cone, in a 16x16 cube map.
pub fn convolve_cube(rg: &mut RenderGraph, input: &Handle<Image>) -> Handle<Image> {
    let width = CONVOLVED_SKY_CUBE_WIDTH;
    let mut sky_tex = rg.create(ImageDesc::new_cube(Format::R16G16B16A16Sfloat, width));

    SimpleRenderPass::new_compute(
        rg.add_pass("convolve sky"),
        "sky::convolve_cube::convolve_cube_cs",
    )
    .read(input)
    .write_view(&mut sky_tex, cube_faces_view())
    .constants(CubeConstants::new(width))
    .dispatch([width, width, 6]);

    sky_tex
}
