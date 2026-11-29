//! Declaring a pass: its resource accesses, pipelines and render closure.
//!
//! Derived from kajiya's `kajiya-rg` (Embark Studios, MIT OR Apache-2.0).

use crate::error::RenderGraphError;
use crate::graph::{
    PassResourceRef, RecordedPass, RenderGraph, RgComputePipelineHandle, RgRasterPipelineHandle,
    RgRtPipelineHandle, TypeEquals,
};
use crate::pass_api::RenderPassApi;
use crate::resource::*;
use crate::sync::{PassResourceAccessSyncType, PassResourceAccessType};
use kajiya_backend::{AccessType, ComputePipelineDesc, RasterPipelineDesc, RayTracingPipelineDesc};
use std::marker::PhantomData;

/// Builds one pass. Dropping it records the pass into the graph.
pub struct PassBuilder<'rg> {
    pub(crate) rg: &'rg mut RenderGraph,
    pub(crate) pass: Option<RecordedPass>,
}

impl Drop for PassBuilder<'_> {
    fn drop(&mut self) {
        if let Some(pass) = self.pass.take() {
            self.rg.record_pass(pass);
        }
    }
}

fn is_valid_write(access: AccessType) -> bool {
    use AccessType::*;
    matches!(
        access,
        VertexShaderWrite
            | FragmentShaderWrite
            | ComputeShaderWrite
            | RayTracingShaderWrite
            | AnyShaderWrite
            | TransferWrite
            | HostWrite
            | ColorAttachmentReadWrite
            | AccelerationStructureBuildWrite
            | General
    )
}

fn is_valid_raster(access: AccessType) -> bool {
    use AccessType::*;
    matches!(
        access,
        ColorAttachmentWrite
            | DepthStencilAttachmentWrite
            | DepthAttachmentWriteStencilReadOnly
            | StencilAttachmentWriteDepthReadOnly
    )
}

fn is_valid_read(access: AccessType) -> bool {
    access != AccessType::Nothing && !access.is_write()
}

impl PassBuilder<'_> {
    fn pass(&mut self) -> &mut RecordedPass {
        self.pass.as_mut().expect("the pass was already recorded")
    }

    /// A transient resource (same as [`RenderGraph::create`]).
    pub fn create<Desc>(&mut self, desc: Desc) -> Handle<<Desc as ResourceDesc>::Resource>
    where
        Desc:
            ResourceDesc + TypeEquals<Other = <<Desc as ResourceDesc>::Resource as Resource>::Desc>,
    {
        self.rg.create(desc)
    }

    /// Declares a write with an explicit sync type; prefer [`Self::write`],
    /// [`Self::write_no_sync`] and [`Self::raster`].
    pub fn write_impl<Res: Resource, ViewType: GpuViewType>(
        &mut self,
        handle: &mut Handle<Res>,
        access_type: AccessType,
        sync_type: PassResourceAccessSyncType,
    ) -> Ref<Res, ViewType> {
        let pass = self.pass();
        // Several writes, or reads and writes, of one resource are allowed:
        // passes may use non-overlapping views of it.
        pass.write.push(PassResourceRef {
            handle: handle.raw,
            access: PassResourceAccessType::new(access_type, sync_type),
        });
        pass.resource_ids.push(handle.raw.id);

        Ref {
            desc: handle.desc.clone(),
            handle: handle.raw.next_version(),
            marker: PhantomData,
        }
    }

    /// Declares a write by shaders or transfers, synchronized with any
    /// earlier access.
    ///
    /// # Panics
    /// When `access_type` is not a write.
    pub fn write<Res: Resource>(
        &mut self,
        handle: &mut Handle<Res>,
        access_type: AccessType,
    ) -> Ref<Res, GpuUav> {
        assert!(
            is_valid_write(access_type),
            "invalid write access type: {access_type:?}"
        );
        self.write_impl(handle, access_type, PassResourceAccessSyncType::AlwaysSync)
    }

    /// Like [`Self::write`], but no barrier separates it from an earlier
    /// write of the same access type: passes may overlap (they must write
    /// disjoint parts of the resource).
    pub fn write_no_sync<Res: Resource>(
        &mut self,
        handle: &mut Handle<Res>,
        access_type: AccessType,
    ) -> Ref<Res, GpuUav> {
        assert!(
            is_valid_write(access_type),
            "invalid write access type: {access_type:?}"
        );
        self.write_impl(
            handle,
            access_type,
            PassResourceAccessSyncType::SkipSyncIfSameAccessType,
        )
    }

    /// Declares a raster attachment write.
    pub fn raster<Res: Resource>(
        &mut self,
        handle: &mut Handle<Res>,
        access_type: AccessType,
    ) -> Ref<Res, GpuRt> {
        assert!(
            is_valid_raster(access_type),
            "invalid raster access type: {access_type:?}"
        );
        self.write_impl(handle, access_type, PassResourceAccessSyncType::AlwaysSync)
    }

    fn read_impl<Res: Resource, ViewType: GpuViewType>(
        &mut self,
        handle: &Handle<Res>,
        access_type: AccessType,
    ) -> Ref<Res, ViewType> {
        let pass = self.pass();
        pass.read.push(PassResourceRef {
            handle: handle.raw,
            access: PassResourceAccessType::new(
                access_type,
                PassResourceAccessSyncType::SkipSyncIfSameAccessType,
            ),
        });
        pass.resource_ids.push(handle.raw.id);

        Ref {
            desc: handle.desc.clone(),
            handle: handle.raw,
            marker: PhantomData,
        }
    }

    /// Declares a read.
    ///
    /// # Panics
    /// When `access_type` is not a read.
    pub fn read<Res: Resource>(
        &mut self,
        handle: &Handle<Res>,
        access_type: AccessType,
    ) -> Ref<Res, GpuSrv> {
        assert!(
            is_valid_read(access_type),
            "invalid read access type: {access_type:?}"
        );
        self.read_impl(handle, access_type)
    }

    /// Declares a read-only raster attachment (depth test without writes).
    pub fn raster_read<Res: Resource>(
        &mut self,
        handle: &Handle<Res>,
        access_type: AccessType,
    ) -> Ref<Res, GpuRt> {
        assert!(
            matches!(
                access_type,
                AccessType::ColorAttachmentRead | AccessType::DepthStencilAttachmentRead
            ),
            "invalid raster read access type: {access_type:?}"
        );
        self.read_impl(handle, access_type)
    }

    /// Registers a compute pipeline for the shader entry `entry` (e.g.
    /// `"post::blur::blur_cs"`).
    pub fn register_compute_pipeline(&mut self, entry: &str) -> RgComputePipelineHandle {
        self.register_compute_pipeline_with_desc(ComputePipelineDesc::new(entry))
    }

    pub fn register_compute_pipeline_with_desc(
        &mut self,
        desc: ComputePipelineDesc,
    ) -> RgComputePipelineHandle {
        let id = self.rg.compute_pipelines.len();
        self.rg.compute_pipelines.push(desc);
        RgComputePipelineHandle { id }
    }

    /// Registers a raster pipeline; its attachment formats must match the
    /// attachments given to [`RenderPassApi::begin_rendering`].
    pub fn register_raster_pipeline(&mut self, desc: RasterPipelineDesc) -> RgRasterPipelineHandle {
        let id = self.rg.raster_pipelines.len();
        self.rg.raster_pipelines.push(desc);
        RgRasterPipelineHandle { id }
    }

    pub fn register_ray_tracing_pipeline(
        &mut self,
        desc: RayTracingPipelineDesc,
    ) -> RgRtPipelineHandle {
        let id = self.rg.rt_pipelines.len();
        self.rg.rt_pipelines.push(desc);
        RgRtPipelineHandle { id }
    }

    /// Sets the closure that records the pass's commands and records the
    /// pass. All barriers for the declared accesses are already in place
    /// when it runs. An error is reported by [`Renderer::draw_frame`](super::Renderer::draw_frame)
    /// after the frame; the closure must leave the command buffer in a valid
    /// state (e.g. not inside `begin_rendering`) when it fails.
    pub fn render(
        mut self,
        render: impl FnOnce(&mut RenderPassApi<'_, '_, '_>) -> Result<(), RenderGraphError> + 'static,
    ) {
        let prev = self.pass().render_fn.replace(Box::new(render));
        assert!(prev.is_none(), "a pass has one render closure");
    }
}
