//! Half-resolution versions of the G-buffer normal and depth, used by the
//! screen-space and denoising passes.
//!
//! Derived from kajiya's `renderers/half_res.rs` (Embark Studios, MIT OR
//! Apache-2.0).

use super::input_output_extent_constants;
use kajiya_backend::{Format, Image, ImageUsage};
use kajiya_rg::{Handle, RenderGraph, SimpleRenderPass};

/// View-space normals at half resolution (RGBA8 snorm).
pub fn extract_half_res_gbuffer_view_normal_rgba8(
    rg: &mut RenderGraph,
    gbuffer: &Handle<Image>,
) -> Handle<Image> {
    let mut output_tex = rg.create(
        gbuffer
            .desc()
            .half_res()
            .usage(ImageUsage::empty())
            .format(Format::R8G8B8A8Snorm),
    );
    let constants = input_output_extent_constants(gbuffer.desc(), output_tex.desc());
    let extent = output_tex.desc().extent;
    SimpleRenderPass::new_compute(
        rg.add_pass("extract view normal/2"),
        "half_res::extract_half_res_gbuffer_view_normal_rgba8::extract_half_res_gbuffer_view_normal_rgba8_cs",
    )
    .read(gbuffer)
    .write(&mut output_tex)
    .constants(constants)
    .dispatch(extent);
    output_tex
}

/// Depth at half resolution (R32F), one sub-sample per 2x2 quad.
pub fn extract_half_res_depth(rg: &mut RenderGraph, depth: &Handle<Image>) -> Handle<Image> {
    let mut output_tex = rg.create(
        depth
            .desc()
            .half_res()
            .usage(ImageUsage::empty())
            .format(Format::R32Sfloat),
    );
    let constants = input_output_extent_constants(depth.desc(), output_tex.desc());
    let extent = output_tex.desc().extent;
    SimpleRenderPass::new_compute(
        rg.add_pass("extract half depth"),
        "half_res::extract_half_res_depth::extract_half_res_depth_cs",
    )
    .read(depth)
    .write(&mut output_tex)
    .constants(constants)
    .dispatch(extent);
    output_tex
}

/// The SSAO at half resolution (R8 snorm), sampled like the other
/// half-resolution extractions (`FrameConstants::halfres_subsample_offset`).
/// Ported from kajiya's "extract ssao/2" pass of `renderers/rtdgi.rs`.
pub fn extract_half_res_ssao(rg: &mut RenderGraph, ssao: &Handle<Image>) -> Handle<Image> {
    let mut output_tex = rg.create(
        ssao.desc()
            .half_res()
            .usage(ImageUsage::empty())
            .format(Format::R8Snorm),
    );
    let constants = input_output_extent_constants(ssao.desc(), output_tex.desc());
    let extent = output_tex.desc().extent;
    SimpleRenderPass::new_compute(
        rg.add_pass("extract ssao/2"),
        "half_res::extract_half_res_ssao::extract_half_res_ssao_cs",
    )
    .read(ssao)
    .write(&mut output_tex)
    .constants(constants)
    .dispatch(extent);
    output_tex
}
