//! Sun shadow denoiser.
//!
//! Ported from kajiya's `renderers/shadow_denoise.rs` (Embark Studios, MIT
//! OR Apache-2.0), itself built on AMD's FidelityFX shadow denoiser (MIT,
//! see `LICENSES/AMD-FidelityFX-MIT.txt`), with kajiya's
//! changes to its temporal accumulation.
//!
//! The ray-traced sun shadow mask ([`super::shadows::trace_sun_shadow_mask`])
//! is denoised in five passes:
//! 1. `shadow_denoise::bitpack_shadow_mask::bitpack_shadow_mask_cs` packs it
//!    into one bit per pixel, 8x4 pixels per `R32_UINT` texel;
//! 2. `shadow_denoise::megakernel::megakernel_cs` classifies 8x8 tiles
//!    (tiles whose 7-pixel surroundings are fully lit or fully shadowed are
//!    skipped and flagged in a metadata image), and accumulates the other
//!    pixels over time through the reprojection map, clamped to their
//!    local neighborhood (temporal moments in `shadow_denoise_moments`);
//! 3. `shadow_denoise::spatial_filter::spatial_filter_cs` runs three times,
//!    an edge-aware 3x3 a-trous filter with steps 1, 2 and 4; the output of
//!    the first one is the history of the next frame
//!    (`shadow_denoise_accum`).
//!
//! The result is an `R16G16_SFLOAT` image of the G-buffer's size whose `x`
//! is the sun visibility (its `y` is the filtered variance). kajiya runs it
//! after tracing the shadow mask, only when the sun size multiplier is above
//! zero (a point sun gives hard, noise-free shadows); the lighting pass then
//! reads the denoised mask instead of the raw one. There are no knobs.

use super::super::{GbufferDepth, PingPongTemporalResource, extent_inv_extent};
use crate::shared::passes::shadow_denoise::{ShadowDenoiseConstants, ShadowSpatialFilterConstants};
use kajiya_backend::{Format, Image, ImageDesc, ImageUsage};
use kajiya_rg::{Handle, RenderGraphError, SimpleRenderPass, TemporalRenderGraph};

/// Temporal state of the sun shadow denoiser.
pub struct ShadowDenoiseRenderer {
    accum: PingPongTemporalResource,
    moments: PingPongTemporalResource,
}

impl Default for ShadowDenoiseRenderer {
    fn default() -> Self {
        Self {
            accum: PingPongTemporalResource::new("shadow_denoise_accum"),
            moments: PingPongTemporalResource::new("shadow_denoise_moments"),
        }
    }
}

impl ShadowDenoiseRenderer {
    /// Denoises `shadow_mask` (sun visibility in `x`, at the G-buffer's
    /// size). Returns an `R16G16_SFLOAT` image whose `x` is the denoised
    /// visibility.
    pub fn render(
        &mut self,
        rg: &mut TemporalRenderGraph,
        gbuffer_depth: &GbufferDepth,
        shadow_mask: &Handle<Image>,
        reprojection_map: &Handle<Image>,
    ) -> Result<Handle<Image>, RenderGraphError> {
        let gbuffer_desc = *gbuffer_depth.gbuffer.desc();

        let bitpacked_shadow_mask_extent = gbuffer_desc.div_up_extent([8, 4, 1]).extent_2d();
        let mut bitpacked_shadows_image = rg.create(ImageDesc::new_2d(
            Format::R32Uint,
            bitpacked_shadow_mask_extent,
        ));

        let constants = ShadowDenoiseConstants {
            input_tex_size: extent_inv_extent(&gbuffer_desc),
            bitpacked_shadow_mask_extent,
            pad: [0; 2],
        };

        // Each 8x4 group packs 4x4 tiles.
        SimpleRenderPass::new_compute(
            rg.add_pass("shadow bitpack"),
            "shadow_denoise::bitpack_shadow_mask::bitpack_shadow_mask_cs",
        )
        .read(shadow_mask)
        .write(&mut bitpacked_shadows_image)
        .constants(constants)
        .dispatch([
            bitpacked_shadow_mask_extent[0] * 2,
            bitpacked_shadow_mask_extent[1],
            1,
        ]);

        let (mut moments_image, prev_moments_image) = self.moments.get_output_and_history(
            rg,
            gbuffer_desc
                .usage(ImageUsage::SAMPLED | ImageUsage::STORAGE)
                .format(Format::R16G16B16A16Sfloat),
        )?;

        let spatial_image_desc = ImageDesc::new_2d(Format::R16G16Sfloat, gbuffer_desc.extent_2d());

        let (mut accum_image, prev_accum_image) = self.accum.get_output_and_history(
            rg,
            spatial_image_desc.usage(ImageUsage::SAMPLED | ImageUsage::STORAGE),
        )?;

        let mut spatial_input_image = rg.create(spatial_image_desc);
        let mut metadata_image = rg.create(ImageDesc::new_2d(
            Format::R32Uint,
            bitpacked_shadow_mask_extent,
        ));

        SimpleRenderPass::new_compute(
            rg.add_pass("shadow temporal"),
            "shadow_denoise::megakernel::megakernel_cs",
        )
        .read(shadow_mask)
        .read(&bitpacked_shadows_image)
        .read(&prev_moments_image)
        .read(&prev_accum_image)
        .read(reprojection_map)
        .write(&mut moments_image)
        .write(&mut spatial_input_image)
        .write(&mut metadata_image)
        .constants(constants)
        .dispatch(gbuffer_desc.extent);

        let mut temp = rg.create(spatial_image_desc);
        Self::filter_spatial(
            rg,
            1,
            &spatial_input_image,
            &mut accum_image,
            &metadata_image,
            gbuffer_depth,
            bitpacked_shadow_mask_extent,
        );

        Self::filter_spatial(
            rg,
            2,
            &accum_image,
            &mut temp,
            &metadata_image,
            gbuffer_depth,
            bitpacked_shadow_mask_extent,
        );

        Self::filter_spatial(
            rg,
            4,
            &temp,
            &mut spatial_input_image,
            &metadata_image,
            gbuffer_depth,
            bitpacked_shadow_mask_extent,
        );

        Ok(spatial_input_image)
    }

    fn filter_spatial(
        rg: &mut TemporalRenderGraph,
        step_size: u32,
        input_image: &Handle<Image>,
        output_image: &mut Handle<Image>,
        metadata_image: &Handle<Image>,
        gbuffer_depth: &GbufferDepth,
        bitpacked_shadow_mask_extent: [u32; 2],
    ) {
        let output_desc = *output_image.desc();
        SimpleRenderPass::new_compute(
            rg.add_pass("shadow spatial"),
            "shadow_denoise::spatial_filter::spatial_filter_cs",
        )
        .read(input_image)
        .read(metadata_image)
        .read(&gbuffer_depth.geometric_normal)
        .read(&gbuffer_depth.depth)
        .write(output_image)
        .constants(ShadowSpatialFilterConstants {
            input_tex_size: extent_inv_extent(&output_desc),
            bitpacked_shadow_mask_extent,
            step_size,
            pad: 0,
        })
        .dispatch(output_desc.extent);
    }
}
