//! Lookup tables computed once on the GPU, then sampled through fixed
//! bindless slots (`crate::shared::constants::bindless`).
//!
//! Derived from kajiya's `image_lut.rs` and `lut_renderers.rs` (Embark
//! Studios, MIT OR Apache-2.0).

use crate::error::RendererError;
use crate::shared::brdf::BRDF_FG_LUT_DIMS;
use crate::shared::passes::lut::BEZOLD_BRUCKE_LUT_WIDTH;
use kajiya_backend::{AccessType, Device, Format, Image, ImageDesc, ImageUsage};
use kajiya_rg::{Handle, RenderGraph, SimpleRenderPass};
use std::sync::Arc;

/// How a lookup table is created and filled.
pub trait ComputeImageLut: Send {
    /// The (uninitialized) backing image.
    fn create(&self, device: &Arc<Device>) -> Result<Image, RendererError>;
    /// Adds the passes that fill `image`.
    fn compute(&self, rg: &mut RenderGraph, image: &mut Handle<Image>);
}

/// A lookup table and whether it was computed already.
pub struct ImageLut {
    image: Arc<Image>,
    computer: Box<dyn ComputeImageLut>,
    computed: bool,
}

impl ImageLut {
    pub fn new(
        device: &Arc<Device>,
        computer: Box<dyn ComputeImageLut>,
    ) -> Result<Self, RendererError> {
        Ok(Self {
            image: Arc::new(computer.create(device)?),
            computer,
            computed: false,
        })
    }

    /// Adds the passes that fill the table, the first time only. They run
    /// before any pass of the frame that samples the table.
    pub fn compute_if_needed(&mut self, rg: &mut RenderGraph) {
        if self.computed {
            return;
        }
        let mut image = rg.import(self.image.clone(), AccessType::Nothing);
        self.computer.compute(rg, &mut image);
        rg.export(
            image,
            AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
        );
        self.computed = true;
    }

    /// The table's image; undefined until the first frame computed it.
    pub fn backing_image(&self) -> Arc<Image> {
        self.image.clone()
    }
}

fn lut_image(
    device: &Arc<Device>,
    format: Format,
    extent: [u32; 2],
) -> Result<Image, RendererError> {
    Ok(device.create_image(
        ImageDesc::new_2d(format, extent).usage(ImageUsage::STORAGE | ImageUsage::SAMPLED),
        &[],
    )?)
}

/// The pre-integrated FG table of the GGX BRDF (`LUT_BRDF_FG`).
pub struct BrdfFgLutComputer;

impl ComputeImageLut for BrdfFgLutComputer {
    fn create(&self, device: &Arc<Device>) -> Result<Image, RendererError> {
        lut_image(
            device,
            Format::R16G16B16A16Sfloat,
            BRDF_FG_LUT_DIMS.to_array(),
        )
    }

    fn compute(&self, rg: &mut RenderGraph, image: &mut Handle<Image>) {
        let extent = image.desc().extent;
        SimpleRenderPass::new_compute(rg.add_pass("brdf_fg lut"), "lut::brdf_fg::brdf_fg_cs")
            .write(image)
            .dispatch(extent);
    }
}

/// The Bezold-Brücke hue shift table of the display transform
/// (`LUT_BEZOLD_BRUCKE`).
pub struct BezoldBruckeLutComputer;

impl ComputeImageLut for BezoldBruckeLutComputer {
    fn create(&self, device: &Arc<Device>) -> Result<Image, RendererError> {
        lut_image(device, Format::R16G16Sfloat, [BEZOLD_BRUCKE_LUT_WIDTH, 1])
    }

    fn compute(&self, rg: &mut RenderGraph, image: &mut Handle<Image>) {
        let extent = image.desc().extent;
        SimpleRenderPass::new_compute(
            rg.add_pass("bezold_brucke lut"),
            "lut::bezold_brucke::bezold_brucke_cs",
        )
        .write(image)
        .dispatch(extent);
    }
}
