//! The resources of an executing graph and their tracked states.
//!
//! Derived from kajiya's `kajiya-rg` (Embark Studios, MIT OR Apache-2.0).

use crate::error::RenderGraphError;
use crate::graph::{
    RenderGraphExecutionParams, RenderGraphPipelines, RgComputePipelineHandle,
    RgRasterPipelineHandle, RgRtPipelineHandle,
};
use crate::resource::{GpuViewType, GraphRawResourceHandle, Ref};
use crate::sync::{PassResourceAccessType, ResourceState};
use kajiya_backend::{
    Buffer, CommandBuffer, ComputePipeline, Image, ImageView, ImageViewDesc, RasterPipeline,
    RayTracingAcceleration, RayTracingPipeline, dynamic_constants::DynamicConstants,
};
use std::sync::Arc;

/// A resource owned or borrowed by an executing graph.
pub enum AnyRenderResource {
    OwnedImage(Image),
    ImportedImage(Arc<Image>),
    OwnedBuffer(Buffer),
    ImportedBuffer(Arc<Buffer>),
    ImportedRayTracingAcceleration(Arc<RayTracingAcceleration>),
    /// The swapchain image of a present target, known only once it is
    /// acquired. Replaced before any pass that uses it runs.
    PendingSwapchainImage {
        target_index: usize,
    },
}

impl AnyRenderResource {
    #[track_caller]
    pub fn borrow(&self) -> AnyRenderResourceRef<'_> {
        match self {
            Self::OwnedImage(inner) => AnyRenderResourceRef::Image(inner),
            Self::ImportedImage(inner) => AnyRenderResourceRef::Image(inner),
            Self::OwnedBuffer(inner) => AnyRenderResourceRef::Buffer(inner),
            Self::ImportedBuffer(inner) => AnyRenderResourceRef::Buffer(inner),
            Self::ImportedRayTracingAcceleration(inner) => {
                AnyRenderResourceRef::RayTracingAcceleration(inner)
            }
            Self::PendingSwapchainImage { target_index } => panic!(
                "the swapchain image of present target {target_index} was used before it was acquired"
            ),
        }
    }
}

pub enum AnyRenderResourceRef<'a> {
    Image(&'a Image),
    Buffer(&'a Buffer),
    RayTracingAcceleration(&'a RayTracingAcceleration),
}

pub(crate) struct RegistryResource {
    pub resource: AnyRenderResource,
    pub state: ResourceState,
}

/// Resources, pipelines and per-frame constants of an executing graph, as
/// seen by pass render closures.
pub struct ResourceRegistry<'exec> {
    pub execution_params: RenderGraphExecutionParams<'exec>,
    pub(crate) resources: Vec<RegistryResource>,
    pub dynamic_constants: &'exec mut DynamicConstants,
    pub(crate) pipelines: RenderGraphPipelines,
}

impl ResourceRegistry<'_> {
    pub fn image<ViewType: GpuViewType>(&self, resource: Ref<Image, ViewType>) -> &Image {
        self.image_from_raw_handle(resource.handle)
    }

    pub(crate) fn image_from_raw_handle(&self, handle: GraphRawResourceHandle) -> &Image {
        match self.resources[handle.id as usize].resource.borrow() {
            AnyRenderResourceRef::Image(image) => image,
            _ => unreachable!("the resource is not an image"),
        }
    }

    pub fn buffer<ViewType: GpuViewType>(&self, resource: Ref<Buffer, ViewType>) -> &Buffer {
        self.buffer_from_raw_handle(resource.handle)
    }

    pub(crate) fn buffer_from_raw_handle(&self, handle: GraphRawResourceHandle) -> &Buffer {
        match self.resources[handle.id as usize].resource.borrow() {
            AnyRenderResourceRef::Buffer(buffer) => buffer,
            _ => unreachable!("the resource is not a buffer"),
        }
    }

    pub fn rt_acceleration<ViewType: GpuViewType>(
        &self,
        resource: Ref<RayTracingAcceleration, ViewType>,
    ) -> &RayTracingAcceleration {
        self.rt_acceleration_from_raw_handle(resource.handle)
    }

    pub(crate) fn rt_acceleration_from_raw_handle(
        &self,
        handle: GraphRawResourceHandle,
    ) -> &RayTracingAcceleration {
        match self.resources[handle.id as usize].resource.borrow() {
            AnyRenderResourceRef::RayTracingAcceleration(accel) => accel,
            _ => unreachable!("the resource is not an acceleration structure"),
        }
    }

    /// A view of an image of the graph (cached by the image).
    pub fn image_view(
        &self,
        handle: GraphRawResourceHandle,
        view_desc: &ImageViewDesc,
    ) -> Result<ImageView, RenderGraphError> {
        Ok(self.image_from_raw_handle(handle).view(view_desc)?)
    }

    pub fn compute_pipeline(&self, pipeline: RgComputePipelineHandle) -> Arc<ComputePipeline> {
        self.pipelines.compute[pipeline.id].clone()
    }

    pub fn raster_pipeline(&self, pipeline: RgRasterPipelineHandle) -> Arc<RasterPipeline> {
        self.pipelines.raster[pipeline.id].clone()
    }

    pub fn ray_tracing_pipeline(&self, pipeline: RgRtPipelineHandle) -> Arc<RayTracingPipeline> {
        self.pipelines.rt[pipeline.id].clone()
    }

    /// Moves resource `index` to `access`, recording the barrier if needed.
    pub(crate) fn transition(
        &mut self,
        cb: &mut CommandBuffer<'_>,
        index: usize,
        access: PassResourceAccessType,
    ) {
        let resource = &mut self.resources[index];
        let Some(t) = resource.state.transition(access) else {
            return;
        };
        match resource.resource.borrow() {
            AnyRenderResourceRef::Image(image) => {
                cb.transition_image(image, t.prev, t.next, t.discard);
            }
            AnyRenderResourceRef::Buffer(_) | AnyRenderResourceRef::RayTracingAcceleration(_) => {
                cb.memory_barrier(&[t.prev], &[t.next]);
            }
        }
    }
}
