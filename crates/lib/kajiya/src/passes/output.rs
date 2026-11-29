//! The last step of a frame: the post-processed image, sRGB-encoded (and
//! resampled when the sizes differ) into the output image, e.g. a swapchain
//! image or a texture shown by a user interface.

use super::extent_inv_extent;
use crate::shared::passes::output::FinalBlitConstants;
use kajiya_backend::Image;
use kajiya_rg::{Handle, RenderGraph, SimpleRenderPass};

/// Writes `input` into `output` (a storage-capable UNORM image) with the
/// sRGB transfer function.
pub fn final_blit(rg: &mut RenderGraph, input: &Handle<Image>, output: &mut Handle<Image>) {
    let constants = FinalBlitConstants {
        main_tex_size: extent_inv_extent(input.desc()),
        output_tex_size: extent_inv_extent(output.desc()),
    };
    let extent = output.desc().extent;
    SimpleRenderPass::new_compute(
        rg.add_pass("final blit"),
        "output::final_blit::final_blit_cs",
    )
    .read(input)
    .write(output)
    .constants(constants)
    .dispatch(extent);
}
