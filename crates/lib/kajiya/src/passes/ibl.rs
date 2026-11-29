//! Image-based lighting: an equirectangular HDR image replaces the
//! procedural sky.
//!
//! Derived from kajiya's `renderers/ibl.rs` (Embark Studios, MIT OR
//! Apache-2.0). File loading (EXR / HDR) is left to the application, which
//! hands over linear RGBA texels; they are uploaded as RGBA32F instead of
//! RGBA16F, so no half-float conversion is needed here.

use super::sky::cube_faces_view;
use crate::error::RendererError;
use crate::shared::passes::sky::{CubeConstants, IBL_CUBE_WIDTH};
use kajiya_backend::{AccessType, Format, Image, ImageDesc, ImageSubResourceData, ImageUsage};
use kajiya_rg::{Handle, SimpleRenderPass, TemporalRenderGraph};
use std::sync::Arc;

/// A linear HDR environment in equirectangular projection.
#[derive(Clone, Debug)]
pub struct IblImage {
    pub extent: [u32; 2],
    /// Row-major RGBA texels, top row first.
    pub texels: Vec<[f32; 4]>,
}

#[derive(Default)]
pub struct IblRenderer {
    image: Option<IblImage>,
    texture: Option<Arc<Image>>,
}

impl IblRenderer {
    /// Uses `image` from the next frame on.
    pub fn set_image(&mut self, image: IblImage) -> Result<(), RendererError> {
        if image.extent.contains(&0)
            || image.texels.len() != (image.extent[0] * image.extent[1]) as usize
        {
            return Err(RendererError::InvalidImage(format!(
                "{} texels for a {}x{} IBL image",
                image.texels.len(),
                image.extent[0],
                image.extent[1]
            )));
        }
        self.image = Some(image);
        self.texture = None;
        Ok(())
    }

    /// Back to the procedural sky.
    pub fn unload_image(&mut self) {
        self.image = None;
        self.texture = None;
    }

    /// The environment as a pre-exposed cube map, or `None` without one.
    pub fn render(
        &mut self,
        rg: &mut TemporalRenderGraph,
    ) -> Result<Option<Handle<Image>>, RendererError> {
        if self.texture.is_none()
            && let Some(image) = self.image.take()
        {
            let row_pitch = image.extent[0] as usize * 16;
            self.texture = Some(Arc::new(
                rg.device().create_image(
                    ImageDesc::new_2d(Format::R32G32B32A32Sfloat, image.extent)
                        .usage(ImageUsage::SAMPLED),
                    &[ImageSubResourceData {
                        data: bytemuck::cast_slice(&image.texels),
                        row_pitch,
                        slice_pitch: row_pitch * image.extent[1] as usize,
                    }],
                )?,
            ));
        }

        let Some(texture) = self.texture.clone() else {
            return Ok(None);
        };

        let width = IBL_CUBE_WIDTH;
        let mut cube_tex = rg.create(ImageDesc::new_cube(Format::R16G16B16A16Sfloat, width));
        let texture = rg.import(
            texture,
            AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
        );

        SimpleRenderPass::new_compute(rg.add_pass("ibl cube"), "ibl::ibl_cube_cs")
            .read(&texture)
            .write_view(&mut cube_tex, cube_faces_view())
            .constants(CubeConstants::new(width))
            .dispatch([width, width, 6]);

        Ok(Some(cube_tex))
    }
}
