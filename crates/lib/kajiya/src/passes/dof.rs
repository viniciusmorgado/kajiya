//! Depth of field: circle of confusion, then a gather blur. Not part of the
//! default frame (kajiya has it commented out too); call it between the
//! lighting and TAA to try it.
//!
//! Derived from kajiya's `renderers/dof.rs` (Embark Studios, MIT OR
//! Apache-2.0).

use super::extent_constants;
use crate::shared::passes::dof::COC_TILE_SIZE;
use kajiya_backend::{Format, Image, ImageDesc};
use kajiya_rg::{Handle, RenderGraph, SimpleRenderPass};

/// `input` with a depth of field focused on the depth at the screen center.
pub fn dof(rg: &mut RenderGraph, input: &Handle<Image>, depth: &Handle<Image>) -> Handle<Image> {
    let mut coc = rg.create(ImageDesc::new_2d(
        Format::R16Sfloat,
        input.desc().extent_2d(),
    ));
    let mut coc_tiles = rg.create(ImageDesc::new_2d(
        Format::R16Sfloat,
        coc.desc()
            .div_up_extent([COC_TILE_SIZE, COC_TILE_SIZE, 1])
            .extent_2d(),
    ));

    let extent = coc.desc().extent;
    SimpleRenderPass::new_compute(rg.add_pass("coc"), "dof::coc::coc_cs")
        .read(depth)
        .write(&mut coc)
        .write(&mut coc_tiles)
        .dispatch(extent);

    let mut dof = rg.create(ImageDesc::new_2d(
        Format::R16G16B16A16Sfloat,
        input.desc().extent_2d(),
    ));
    let constants = extent_constants(dof.desc());
    let extent = dof.desc().extent;
    SimpleRenderPass::new_compute(rg.add_pass("dof gather"), "dof::gather::gather_cs")
        .read(depth)
        .read(input)
        .read(&coc)
        .read(&coc_tiles)
        .write(&mut dof)
        .constants(constants)
        .dispatch(extent);

    dof
}
