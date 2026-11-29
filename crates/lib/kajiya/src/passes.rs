//! The render passes of the world renderer, one module per pass family
//! (kajiya's `renderers/*.rs`).
//!
//! Each module exposes free functions or a small renderer struct (for
//! families with temporal state) that add passes to a
//! [`TemporalRenderGraph`] and return the handles of their outputs; the
//! frame is assembled from them in [`world_renderer`](super::world_renderer).
//! Shader entry points live in the Rust-GPU package under the same family
//! name (`crates/lib/kajiya-shaders/src/<family>`), and their constant
//! blocks in `crate::shared::passes::<family>`.
//!
//! The ray-traced families are in [`rt`]; without ray tracing the frame
//! uses the fallbacks kajiya uses in that case.
//!
//! Derived from kajiya's `renderers` (Embark Studios, MIT OR Apache-2.0).

pub mod dof;
pub mod half_res;
pub mod ibl;
pub mod lighting;
pub mod lut;
pub mod motion_blur;
pub mod output;
pub mod post;
pub mod prefix_scan;
pub mod raster;
pub mod reprojection;
pub mod rt;
pub mod sky;
pub mod ssgi;
pub mod taa;

use crate::shared::passes::common::{ExtentConstants, InputOutputExtentConstants};
use glam::Vec4;
use kajiya_backend::{Image, ImageDesc, ImageUsage};
use kajiya_rg::{
    GetOrCreateTemporal, Handle, RenderGraphError, TemporalRenderGraph, TemporalResourceKey,
    imageops,
};

/// `(w, h, 1/w, 1/h)` of an image.
pub(crate) fn extent_inv_extent(desc: &ImageDesc) -> Vec4 {
    Vec4::from_array(desc.extent_inv_extent_2d())
}

pub(crate) fn extent_constants(desc: &ImageDesc) -> ExtentConstants {
    ExtentConstants {
        output_tex_size: extent_inv_extent(desc),
    }
}

pub(crate) fn input_output_extent_constants(
    input: &ImageDesc,
    output: &ImageDesc,
) -> InputOutputExtentConstants {
    InputOutputExtentConstants {
        input_tex_size: extent_inv_extent(input),
        output_tex_size: extent_inv_extent(output),
    }
}

/// The temporal image under `key`, cleared to zero the first time it is
/// created, so history reads of the first frame see black rather than
/// undefined memory (kajiya leaves them undefined). It gets
/// `TRANSFER_DST` usage for the clear.
///
/// If a frame that created the image is never drawn, the image stays
/// undefined (the graph keeps it, uncleared); this only happens when a
/// frame fails.
pub fn temporal_image(
    rg: &mut TemporalRenderGraph,
    key: impl Into<TemporalResourceKey>,
    desc: ImageDesc,
) -> Result<Handle<Image>, RenderGraphError> {
    let key = key.into();
    let created = !rg.contains_temporal(key.clone());
    let desc = desc.usage(desc.usage | ImageUsage::TRANSFER_DST);
    let mut image = rg.get_or_create_temporal(key, desc)?;
    if created {
        imageops::clear_color(rg, &mut image, [0.0; 4]);
    }
    Ok(image)
}

/// The G-buffer images, plus their half-resolution versions, extracted on
/// demand by [`GbufferDepth::half_res`].
pub struct GbufferDepth {
    /// View-space geometric normal, `* 2 - 1` to decode (A2R10G10B10).
    pub geometric_normal: Handle<Image>,
    /// Packed [`crate::shared::gbuffer::GbufferDataPacked`] as the
    /// bits of an RGBA32F texel.
    pub gbuffer: Handle<Image>,
    /// Reverse-Z depth (D32).
    pub depth: Handle<Image>,
    half_view_normal: Option<Handle<Image>>,
    half_depth: Option<Handle<Image>>,
}

impl GbufferDepth {
    pub fn new(
        geometric_normal: Handle<Image>,
        gbuffer: Handle<Image>,
        depth: Handle<Image>,
    ) -> Self {
        Self {
            geometric_normal,
            gbuffer,
            depth,
            half_view_normal: None,
            half_depth: None,
        }
    }

    /// Extracts the half-resolution view normal and depth (once per frame);
    /// call before [`GbufferDepth::half_view_normal`] and
    /// [`GbufferDepth::half_depth`].
    pub fn half_res(&mut self, rg: &mut TemporalRenderGraph) -> &Self {
        if self.half_view_normal.is_none() {
            self.half_view_normal = Some(half_res::extract_half_res_gbuffer_view_normal_rgba8(
                rg,
                &self.gbuffer,
            ));
        }
        if self.half_depth.is_none() {
            self.half_depth = Some(half_res::extract_half_res_depth(rg, &self.depth));
        }
        self
    }

    /// # Panics
    /// Before [`GbufferDepth::half_res`].
    pub fn half_view_normal(&self) -> &Handle<Image> {
        self.half_view_normal
            .as_ref()
            .expect("call GbufferDepth::half_res first")
    }

    /// # Panics
    /// Before [`GbufferDepth::half_res`].
    pub fn half_depth(&self) -> &Handle<Image> {
        self.half_depth
            .as_ref()
            .expect("call GbufferDepth::half_res first")
    }
}

/// Two temporal images that swap roles every frame: one is written, the
/// other holds the previous frame's output.
pub struct PingPongTemporalResource {
    output_tex: TemporalResourceKey,
    history_tex: TemporalResourceKey,
}

impl PingPongTemporalResource {
    pub fn new(name: &str) -> Self {
        Self {
            output_tex: format!("{name}:0").into(),
            history_tex: format!("{name}:1").into(),
        }
    }

    /// `(output, history)` for this frame (both cleared when created).
    pub fn get_output_and_history(
        &mut self,
        rg: &mut TemporalRenderGraph,
        desc: ImageDesc,
    ) -> Result<(Handle<Image>, Handle<Image>), RenderGraphError> {
        let output_tex = temporal_image(rg, self.output_tex.clone(), desc)?;
        let history_tex = temporal_image(rg, self.history_tex.clone(), desc)?;
        std::mem::swap(&mut self.output_tex, &mut self.history_tex);
        Ok((output_tex, history_tex))
    }
}
