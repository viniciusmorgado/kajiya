//! What a pass render closure works with: the command buffer, the frame's
//! resources, and pipeline binding.
//!
//! Derived from kajiya's `kajiya-rg` (Embark Studios, MIT OR Apache-2.0);
//! render passes and framebuffers are replaced by dynamic rendering
//! ([`RenderPassApi::begin_rendering`]).

use crate::error::RenderGraphError;
use crate::graph::{RgComputePipelineHandle, RgRasterPipelineHandle, RgRtPipelineHandle};
use crate::resource::{GpuRt, GpuSrv, GpuUav, GraphRawResourceHandle, Ref};
use crate::resource_registry::ResourceRegistry;
use kajiya_backend::{
    Buffer, CommandBuffer, ComputePipeline, Device, Image, ImageView, ImageViewDesc,
    RasterPipeline, RayTracingAcceleration, RayTracingPipeline, command::ColorAttachment,
    command::DepthAttachment, dynamic_constants::DynamicConstants,
    dynamic_constants::MAX_DYNAMIC_CONSTANTS_BYTES_PER_DISPATCH,
    dynamic_constants::MAX_DYNAMIC_CONSTANTS_STORAGE_BUFFER_BYTES, pipeline::DescriptorSet,
    pipeline::DescriptorSetBinding, pipeline::PipelineCommon,
};
use std::sync::Arc;

/// Handed to a pass render closure.
pub struct RenderPassApi<'a, 'cb, 'exec> {
    pub cb: &'a mut CommandBuffer<'cb>,
    pub resources: &'a mut ResourceRegistry<'exec>,
}

/// Bindings of one pipeline bind: descriptor sets built from graph
/// resources, plus long-lived sets bound as they are.
#[derive(Default)]
pub struct RenderPassCommonShaderPipelineBinding<'a> {
    bindings: Vec<(u32, &'a [RenderPassBinding])>,
    raw_bindings: Vec<(u32, DescriptorSet)>,
}

pub struct RenderPassPipelineBinding<'a, HandleType> {
    pipeline: HandleType,
    binding: RenderPassCommonShaderPipelineBinding<'a>,
}

impl<'a, HandleType> RenderPassPipelineBinding<'a, HandleType> {
    pub fn new(pipeline: HandleType) -> Self {
        Self {
            pipeline,
            binding: Default::default(),
        }
    }

    /// Fills set `set_idx`; element `i` of `bindings` is binding `i`.
    pub fn descriptor_set(mut self, set_idx: u32, bindings: &'a [RenderPassBinding]) -> Self {
        self.binding.bindings.push((set_idx, bindings));
        self
    }

    /// Binds a long-lived set (e.g. the bindless set 1) as set `set_idx`.
    pub fn raw_descriptor_set(mut self, set_idx: u32, set: DescriptorSet) -> Self {
        self.binding.raw_bindings.push((set_idx, set));
        self
    }
}

pub trait IntoRenderPassPipelineBinding: Sized {
    fn into_binding<'a>(self) -> RenderPassPipelineBinding<'a, Self>;
}

impl IntoRenderPassPipelineBinding for RgComputePipelineHandle {
    fn into_binding<'a>(self) -> RenderPassPipelineBinding<'a, Self> {
        RenderPassPipelineBinding::new(self)
    }
}

impl IntoRenderPassPipelineBinding for RgRasterPipelineHandle {
    fn into_binding<'a>(self) -> RenderPassPipelineBinding<'a, Self> {
        RenderPassPipelineBinding::new(self)
    }
}

impl IntoRenderPassPipelineBinding for RgRtPipelineHandle {
    fn into_binding<'a>(self) -> RenderPassPipelineBinding<'a, Self> {
        RenderPassPipelineBinding::new(self)
    }
}

/// How a color attachment starts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColorLoadOp {
    /// Keep the previous contents.
    Load,
    /// Clear to this color.
    Clear([f32; 4]),
    /// The previous contents are not needed.
    DontCare,
}

/// A color attachment of [`RenderPassApi::begin_rendering`].
#[derive(Clone, Copy, Debug)]
pub struct RenderPassColorAttachment {
    pub image: Ref<Image, GpuRt>,
    pub view_desc: ImageViewDesc,
    pub load_op: ColorLoadOp,
}

impl RenderPassColorAttachment {
    pub fn load(image: Ref<Image, GpuRt>) -> Self {
        Self {
            image,
            view_desc: ImageViewDesc::default(),
            load_op: ColorLoadOp::Load,
        }
    }

    pub fn clear(image: Ref<Image, GpuRt>, color: [f32; 4]) -> Self {
        Self {
            load_op: ColorLoadOp::Clear(color),
            ..Self::load(image)
        }
    }

    pub fn dont_care(image: Ref<Image, GpuRt>) -> Self {
        Self {
            load_op: ColorLoadOp::DontCare,
            ..Self::load(image)
        }
    }

    pub fn view_desc(mut self, view_desc: ImageViewDesc) -> Self {
        self.view_desc = view_desc;
        self
    }
}

/// The depth attachment of [`RenderPassApi::begin_rendering`].
#[derive(Clone, Copy, Debug)]
pub struct RenderPassDepthAttachment {
    pub image: Ref<Image, GpuRt>,
    pub view_desc: ImageViewDesc,
    /// Clear to this depth; `None` keeps the previous contents.
    pub clear: Option<f32>,
    /// Depth test only (declare it with
    /// [`PassBuilder::raster_read`](super::PassBuilder::raster_read)).
    pub read_only: bool,
}

impl RenderPassDepthAttachment {
    pub fn load(image: Ref<Image, GpuRt>) -> Self {
        Self {
            image,
            view_desc: ImageViewDesc::default(),
            clear: None,
            read_only: false,
        }
    }

    pub fn clear(image: Ref<Image, GpuRt>, depth: f32) -> Self {
        Self {
            clear: Some(depth),
            ..Self::load(image)
        }
    }

    pub fn read_only(mut self) -> Self {
        self.read_only = true;
        self
    }

    pub fn view_desc(mut self, view_desc: ImageViewDesc) -> Self {
        self.view_desc = view_desc;
        self
    }
}

impl<'a, 'cb, 'exec> RenderPassApi<'a, 'cb, 'exec> {
    pub fn device(&self) -> &Arc<Device> {
        self.resources.execution_params.device
    }

    pub fn dynamic_constants(&mut self) -> &mut DynamicConstants {
        self.resources.dynamic_constants
    }

    pub fn bind_compute_pipeline<'s>(
        &'s mut self,
        binding: RenderPassPipelineBinding<'_, RgComputePipelineHandle>,
    ) -> Result<BoundComputePipeline<'s, 'a, 'cb, 'exec>, RenderGraphError> {
        let pipeline = self.resources.compute_pipeline(binding.pipeline);
        self.cb.bind_compute_pipeline(&pipeline);
        bind_pipeline_common(self.cb, self.resources, &pipeline.common, &binding.binding)?;
        Ok(BoundComputePipeline {
            api: self,
            pipeline,
        })
    }

    pub fn bind_raster_pipeline<'s>(
        &'s mut self,
        binding: RenderPassPipelineBinding<'_, RgRasterPipelineHandle>,
    ) -> Result<BoundRasterPipeline<'s, 'a, 'cb, 'exec>, RenderGraphError> {
        let pipeline = self.resources.raster_pipeline(binding.pipeline);
        self.cb.bind_raster_pipeline(&pipeline);
        bind_pipeline_common(self.cb, self.resources, &pipeline.common, &binding.binding)?;
        Ok(BoundRasterPipeline {
            api: self,
            pipeline,
        })
    }

    pub fn bind_ray_tracing_pipeline<'s>(
        &'s mut self,
        binding: RenderPassPipelineBinding<'_, RgRtPipelineHandle>,
    ) -> Result<BoundRayTracingPipeline<'s, 'a, 'cb, 'exec>, RenderGraphError> {
        let pipeline = self.resources.ray_tracing_pipeline(binding.pipeline);
        self.cb.bind_ray_tracing_pipeline(&pipeline);
        bind_pipeline_common(self.cb, self.resources, &pipeline.common, &binding.binding)?;
        Ok(BoundRayTracingPipeline {
            api: self,
            pipeline,
        })
    }

    /// Starts dynamic rendering into the given attachments (declared with
    /// [`PassBuilder::raster`](super::PassBuilder::raster) / `raster_read`). The bound raster
    /// pipeline's attachment formats must match.
    pub fn begin_rendering(
        &mut self,
        extent: [u32; 2],
        color_attachments: &[RenderPassColorAttachment],
        depth_attachment: Option<RenderPassDepthAttachment>,
    ) -> Result<(), RenderGraphError> {
        let color = color_attachments
            .iter()
            .map(|a| {
                Ok(ColorAttachment {
                    view: self.resources.image_view(a.image.handle, &a.view_desc)?,
                    clear: match a.load_op {
                        ColorLoadOp::Clear(color) => Some(color),
                        _ => None,
                    },
                    load: a.load_op == ColorLoadOp::Load,
                })
            })
            .collect::<Result<Vec<_>, RenderGraphError>>()?;
        let depth = depth_attachment
            .map(|a| -> Result<_, RenderGraphError> {
                Ok(DepthAttachment {
                    view: self.resources.image_view(a.image.handle, &a.view_desc)?,
                    clear: a.clear,
                    read_only: a.read_only,
                })
            })
            .transpose()?;
        self.cb.begin_rendering(extent, &color, depth);
        Ok(())
    }

    pub fn end_rendering(&mut self) {
        self.cb.end_rendering();
    }

    /// Full-target viewport (Y up) and scissor.
    pub fn set_default_view_and_scissor(&mut self, extent: [u32; 2]) {
        self.cb.set_default_viewport_and_scissor(extent);
    }
}

fn bind_pipeline_common(
    cb: &mut CommandBuffer<'_>,
    resources: &ResourceRegistry<'_>,
    pipeline: &PipelineCommon,
    binding: &RenderPassCommonShaderPipelineBinding<'_>,
) -> Result<(), RenderGraphError> {
    // Frame constants.
    if pipeline.uses_set(2) {
        let layout = resources.execution_params.frame_constants_layout;
        cb.bind_raw_descriptor_set(
            pipeline,
            2,
            resources.execution_params.frame_descriptor_set,
            &[
                layout.globals_offset,
                layout.instance_dynamic_parameters_offset,
                layout.triangle_lights_offset,
            ],
        );
    }

    for &(set_idx, bindings) in &binding.bindings {
        // Image arrays need storage that outlives the binding list.
        let arrays = bindings
            .iter()
            .filter_map(|b| match b {
                RenderPassBinding::ImageArray(images) => Some(
                    images
                        .iter()
                        .map(|image| resources.image_view(image.handle, &image.view_desc))
                        .collect::<Result<Vec<ImageView>, _>>(),
                ),
                _ => None,
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut arrays = arrays.iter();

        let mut resolved: Vec<DescriptorSetBinding<'_>> = Vec::with_capacity(bindings.len());
        for b in bindings {
            resolved.push(match b {
                RenderPassBinding::Image(image) => {
                    let view = resources.image_view(image.handle, &image.view_desc)?;
                    if image.storage {
                        DescriptorSetBinding::StorageImage(view)
                    } else {
                        DescriptorSetBinding::SampledImage(view)
                    }
                }
                RenderPassBinding::ImageArray(images) => {
                    let views = arrays.next().expect("one view list per image array");
                    if images.first().is_some_and(|i| i.storage) {
                        DescriptorSetBinding::StorageImageArray(views)
                    } else {
                        DescriptorSetBinding::SampledImageArray(views)
                    }
                }
                RenderPassBinding::Buffer(buffer) => DescriptorSetBinding::StorageBuffer(
                    resources.buffer_from_raw_handle(buffer.handle),
                ),
                RenderPassBinding::RayTracingAcceleration(accel) => {
                    DescriptorSetBinding::AccelerationStructure(
                        resources.rt_acceleration_from_raw_handle(accel.handle),
                    )
                }
                RenderPassBinding::DynamicConstants(offset) => {
                    DescriptorSetBinding::DynamicUniform {
                        buffer: &resources.dynamic_constants.buffer,
                        range: MAX_DYNAMIC_CONSTANTS_BYTES_PER_DISPATCH as u64,
                        offset: *offset,
                    }
                }
                RenderPassBinding::DynamicConstantsStorageBuffer(offset) => {
                    DescriptorSetBinding::DynamicStorage {
                        buffer: &resources.dynamic_constants.buffer,
                        range: MAX_DYNAMIC_CONSTANTS_STORAGE_BUFFER_BYTES as u64,
                        offset: *offset,
                    }
                }
            });
        }
        cb.bind_descriptor_set(pipeline, set_idx, &resolved)?;
    }

    for &(set_idx, set) in &binding.raw_bindings {
        cb.bind_raw_descriptor_set(pipeline, set_idx, set, &[]);
    }

    Ok(())
}

pub struct BoundComputePipeline<'api, 'a, 'cb, 'exec> {
    api: &'api mut RenderPassApi<'a, 'cb, 'exec>,
    pipeline: Arc<ComputePipeline>,
}

impl BoundComputePipeline<'_, '_, '_, '_> {
    pub fn pipeline(&self) -> &Arc<ComputePipeline> {
        &self.pipeline
    }

    /// Dispatches enough workgroups to cover `threads` invocations.
    pub fn dispatch(&mut self, threads: [u32; 3]) {
        self.api.cb.dispatch(&self.pipeline, threads);
    }

    pub fn dispatch_indirect(&mut self, args_buffer: Ref<Buffer, GpuSrv>, args_buffer_offset: u64) {
        let api = &mut *self.api;
        api.cb
            .dispatch_indirect(api.resources.buffer(args_buffer), args_buffer_offset);
    }

    pub fn push_constants(&mut self, offset: u32, constants: &[u8]) {
        self.api
            .cb
            .push_constants(&self.pipeline.common, offset, constants);
    }
}

pub struct BoundRasterPipeline<'api, 'a, 'cb, 'exec> {
    api: &'api mut RenderPassApi<'a, 'cb, 'exec>,
    pipeline: Arc<RasterPipeline>,
}

impl<'cb> BoundRasterPipeline<'_, '_, 'cb, '_> {
    pub fn pipeline(&self) -> &Arc<RasterPipeline> {
        &self.pipeline
    }

    pub fn push_constants(&mut self, offset: u32, constants: &[u8]) {
        self.api
            .cb
            .push_constants(&self.pipeline.common, offset, constants);
    }

    /// The command buffer, for draws.
    pub fn cb(&mut self) -> &mut CommandBuffer<'cb> {
        self.api.cb
    }

    /// The frame's resources, e.g. to fetch index or argument buffers.
    pub fn resources(&self) -> &ResourceRegistry<'_> {
        self.api.resources
    }
}

pub struct BoundRayTracingPipeline<'api, 'a, 'cb, 'exec> {
    api: &'api mut RenderPassApi<'a, 'cb, 'exec>,
    pipeline: Arc<RayTracingPipeline>,
}

impl BoundRayTracingPipeline<'_, '_, '_, '_> {
    pub fn pipeline(&self) -> &Arc<RayTracingPipeline> {
        &self.pipeline
    }

    pub fn trace_rays(&mut self, threads: [u32; 3]) {
        self.api.cb.trace_rays(&self.pipeline, threads);
    }

    pub fn trace_rays_indirect(
        &mut self,
        args_buffer: Ref<Buffer, GpuSrv>,
        args_buffer_offset: u64,
    ) {
        let api = &mut *self.api;
        api.cb.trace_rays_indirect(
            &self.pipeline,
            api.resources.buffer(args_buffer),
            args_buffer_offset,
        );
    }
}

pub struct RenderPassImageBinding {
    handle: GraphRawResourceHandle,
    view_desc: ImageViewDesc,
    /// Bound as a storage image (written) rather than a sampled one.
    storage: bool,
}

pub struct RenderPassBufferBinding {
    handle: GraphRawResourceHandle,
}

pub struct RenderPassRayTracingAccelerationBinding {
    handle: GraphRawResourceHandle,
}

/// One slot of a descriptor set built from graph resources.
pub enum RenderPassBinding {
    Image(RenderPassImageBinding),
    ImageArray(Vec<RenderPassImageBinding>),
    Buffer(RenderPassBufferBinding),
    RayTracingAcceleration(RenderPassRayTracingAccelerationBinding),
    /// A uniform block in the dynamic constants buffer, at this offset.
    DynamicConstants(u32),
    /// A storage block in the dynamic constants buffer, at this offset.
    DynamicConstantsStorageBuffer(u32),
}

/// A pass reference that can fill a descriptor slot.
pub trait BindRgRef {
    fn bind(&self) -> RenderPassBinding;
}

impl BindRgRef for Ref<Image, GpuSrv> {
    fn bind(&self) -> RenderPassBinding {
        self.bind_view(ImageViewDesc::default())
    }
}

impl Ref<Image, GpuSrv> {
    pub fn bind_view(&self, view_desc: ImageViewDesc) -> RenderPassBinding {
        RenderPassBinding::Image(RenderPassImageBinding {
            handle: self.handle,
            view_desc,
            storage: false,
        })
    }
}

impl BindRgRef for Vec<Ref<Image, GpuSrv>> {
    fn bind(&self) -> RenderPassBinding {
        RenderPassBinding::ImageArray(
            self.iter()
                .map(|image| RenderPassImageBinding {
                    handle: image.handle,
                    view_desc: ImageViewDesc::default(),
                    storage: false,
                })
                .collect(),
        )
    }
}

impl BindRgRef for Ref<Image, GpuUav> {
    fn bind(&self) -> RenderPassBinding {
        self.bind_view(ImageViewDesc::default())
    }
}

impl Ref<Image, GpuUav> {
    pub fn bind_view(&self, view_desc: ImageViewDesc) -> RenderPassBinding {
        RenderPassBinding::Image(RenderPassImageBinding {
            handle: self.handle,
            view_desc,
            storage: true,
        })
    }
}

impl BindRgRef for Ref<Buffer, GpuSrv> {
    fn bind(&self) -> RenderPassBinding {
        RenderPassBinding::Buffer(RenderPassBufferBinding {
            handle: self.handle,
        })
    }
}

impl BindRgRef for Ref<Buffer, GpuUav> {
    fn bind(&self) -> RenderPassBinding {
        RenderPassBinding::Buffer(RenderPassBufferBinding {
            handle: self.handle,
        })
    }
}

impl BindRgRef for Ref<RayTracingAcceleration, GpuSrv> {
    fn bind(&self) -> RenderPassBinding {
        RenderPassBinding::RayTracingAcceleration(RenderPassRayTracingAccelerationBinding {
            handle: self.handle,
        })
    }
}
