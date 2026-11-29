//! The render graph: recording, compilation, execution and retirement.
//!
//! See the module documentation for the lifecycle. Derived from kajiya's
//! `kajiya-rg` (Embark Studios, MIT OR Apache-2.0).

use crate::error::RenderGraphError;
use crate::pass_api::RenderPassApi;
use crate::pass_builder::PassBuilder;
use crate::pipeline_cache::{PipelineCache, PredefinedDescriptorSet, apply_predefined_sets};
use crate::renderer::FrameConstantsLayout;
use crate::resource::*;
use crate::resource_registry::{AnyRenderResource, RegistryResource, ResourceRegistry};
use crate::sync::{
    self, PassResourceAccessSyncType, PassResourceAccessType, ResourceState,
    buffer_usage_for_access, image_usage_for_access,
};
use crate::transient_resource_cache::TransientResourceCache;
use kajiya_backend::{
    AccessType, Buffer, BufferUsage, CommandBuffer, ComputePipeline, ComputePipelineDesc, Device,
    Format, Image, ImageDesc, ImageUsage, RasterPipeline, RasterPipelineDesc,
    RayTracingAcceleration, RayTracingPipeline, RayTracingPipelineDesc,
    dynamic_constants::DynamicConstants, pipeline::DescriptorSet,
};
use std::collections::{HashMap, VecDeque};
use std::marker::PhantomData;
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct GraphResourceCreateInfo {
    pub desc: GraphResourceDesc,
}

#[derive(Clone)]
pub(crate) enum GraphResourceImportInfo {
    Image {
        resource: Arc<Image>,
        access_type: AccessType,
    },
    Buffer {
        resource: Arc<Buffer>,
        access_type: AccessType,
    },
    RayTracingAcceleration {
        resource: Arc<RayTracingAcceleration>,
        access_type: AccessType,
    },
    /// The image of present target `target_index`, acquired at execution.
    SwapchainImage {
        target_index: usize,
        desc: ImageDesc,
    },
}

#[derive(Clone)]
pub(crate) enum GraphResourceInfo {
    Created(GraphResourceCreateInfo),
    Imported(GraphResourceImportInfo),
}

impl GraphResourceInfo {
    fn swapchain_target(&self) -> Option<usize> {
        match self {
            Self::Imported(GraphResourceImportInfo::SwapchainImage { target_index, .. }) => {
                Some(*target_index)
            }
            _ => None,
        }
    }
}

pub(crate) enum ExportableGraphResource {
    Image(Handle<Image>),
    Buffer(Handle<Buffer>),
}

impl ExportableGraphResource {
    pub(crate) fn raw(&self) -> GraphRawResourceHandle {
        match self {
            Self::Image(h) => h.raw,
            Self::Buffer(h) => h.raw,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RgComputePipelineHandle {
    pub(crate) id: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct RgRasterPipelineHandle {
    pub(crate) id: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct RgRtPipelineHandle {
    pub(crate) id: usize,
}

/// A frame being recorded.
pub struct RenderGraph {
    pub(crate) passes: Vec<RecordedPass>,
    pub(crate) resources: Vec<GraphResourceInfo>,
    pub(crate) exported_resources: Vec<(ExportableGraphResource, AccessType)>,
    pub(crate) compute_pipelines: Vec<ComputePipelineDesc>,
    pub(crate) raster_pipelines: Vec<RasterPipelineDesc>,
    pub(crate) rt_pipelines: Vec<RayTracingPipelineDesc>,
    /// Descriptor sets with an engine-defined layout, by set index. Every
    /// pipeline registered in this graph that uses such a set gets this
    /// layout. The renderer predefines set 2 (frame constants).
    pub predefined_descriptor_set_layouts: HashMap<u32, PredefinedDescriptorSet>,
}

/// Import and export of long-lived resources.
pub trait ImportExportToRenderGraph
where
    Self: Resource + Sized,
{
    fn import(
        self: Arc<Self>,
        rg: &mut RenderGraph,
        access_type_at_import_time: AccessType,
    ) -> Handle<Self>;

    fn export(
        resource: Handle<Self>,
        rg: &mut RenderGraph,
        access_type: AccessType,
    ) -> ExportedHandle<Self>;
}

impl ImportExportToRenderGraph for Image {
    fn import(
        self: Arc<Self>,
        rg: &mut RenderGraph,
        access_type_at_import_time: AccessType,
    ) -> Handle<Self> {
        let desc = self.desc;
        let raw = rg.push_resource(GraphResourceInfo::Imported(
            GraphResourceImportInfo::Image {
                resource: self,
                access_type: access_type_at_import_time,
            },
        ));
        Handle {
            raw,
            desc,
            marker: PhantomData,
        }
    }

    fn export(
        resource: Handle<Self>,
        rg: &mut RenderGraph,
        access_type: AccessType,
    ) -> ExportedHandle<Self> {
        assert!(
            rg.resources[resource.raw.id as usize]
                .swapchain_target()
                .is_none(),
            "swapchain images are presented and cannot be exported"
        );
        let handle = ExportedHandle {
            raw: resource.raw,
            marker: PhantomData,
        };
        rg.exported_resources
            .push((ExportableGraphResource::Image(resource), access_type));
        handle
    }
}

impl ImportExportToRenderGraph for Buffer {
    fn import(
        self: Arc<Self>,
        rg: &mut RenderGraph,
        access_type_at_import_time: AccessType,
    ) -> Handle<Self> {
        let desc = self.desc;
        let raw = rg.push_resource(GraphResourceInfo::Imported(
            GraphResourceImportInfo::Buffer {
                resource: self,
                access_type: access_type_at_import_time,
            },
        ));
        Handle {
            raw,
            desc,
            marker: PhantomData,
        }
    }

    fn export(
        resource: Handle<Self>,
        rg: &mut RenderGraph,
        access_type: AccessType,
    ) -> ExportedHandle<Self> {
        let handle = ExportedHandle {
            raw: resource.raw,
            marker: PhantomData,
        };
        rg.exported_resources
            .push((ExportableGraphResource::Buffer(resource), access_type));
        handle
    }
}

impl ImportExportToRenderGraph for RayTracingAcceleration {
    fn import(
        self: Arc<Self>,
        rg: &mut RenderGraph,
        access_type_at_import_time: AccessType,
    ) -> Handle<Self> {
        let raw = rg.push_resource(GraphResourceInfo::Imported(
            GraphResourceImportInfo::RayTracingAcceleration {
                resource: self,
                access_type: access_type_at_import_time,
            },
        ));
        Handle {
            raw,
            desc: RayTracingAccelerationDesc,
            marker: PhantomData,
        }
    }

    /// Acceleration structures are owned outside the graph; keep the `Arc`
    /// that was imported instead.
    fn export(
        _resource: Handle<Self>,
        _rg: &mut RenderGraph,
        _access_type: AccessType,
    ) -> ExportedHandle<Self> {
        unimplemented!("acceleration structures cannot be exported from a render graph")
    }
}

/// Type-level equality, used to tie a description to its resource type.
pub trait TypeEquals {
    type Other;
    fn same(value: Self) -> Self::Other;
}

impl<T: Sized> TypeEquals for T {
    type Other = Self;
    fn same(value: Self) -> Self::Other {
        value
    }
}

impl Default for RenderGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderGraph {
    pub fn new() -> Self {
        Self {
            passes: Vec::new(),
            resources: Vec::new(),
            exported_resources: Vec::new(),
            compute_pipelines: Vec::new(),
            raster_pipelines: Vec::new(),
            rt_pipelines: Vec::new(),
            predefined_descriptor_set_layouts: HashMap::new(),
        }
    }

    fn push_resource(&mut self, info: GraphResourceInfo) -> GraphRawResourceHandle {
        let raw = GraphRawResourceHandle {
            id: self.resources.len() as u32,
            version: 0,
        };
        self.resources.push(info);
        raw
    }

    /// A transient resource, alive for this frame only. Its usage flags are
    /// the description's plus whatever the declared accesses need.
    pub fn create<Desc>(&mut self, desc: Desc) -> Handle<<Desc as ResourceDesc>::Resource>
    where
        Desc:
            ResourceDesc + TypeEquals<Other = <<Desc as ResourceDesc>::Resource as Resource>::Desc>,
    {
        let raw = self.push_resource(GraphResourceInfo::Created(GraphResourceCreateInfo {
            desc: desc.clone().into(),
        }));
        Handle {
            raw,
            desc: TypeEquals::same(desc),
            marker: PhantomData,
        }
    }

    /// Brings a long-lived resource into the graph. `access_type_at_import_time`
    /// is how the GPU last accessed it.
    pub fn import<Res: ImportExportToRenderGraph>(
        &mut self,
        resource: Arc<Res>,
        access_type_at_import_time: AccessType,
    ) -> Handle<Res> {
        ImportExportToRenderGraph::import(resource, self, access_type_at_import_time)
    }

    /// Keeps a resource available after the frame, transitioned to
    /// `access_type` at its end (`AccessType::Nothing` leaves it as the last
    /// pass used it).
    pub fn export<Res: ImportExportToRenderGraph>(
        &mut self,
        resource: Handle<Res>,
        access_type: AccessType,
    ) -> ExportedHandle<Res> {
        ImportExportToRenderGraph::export(resource, self, access_type)
    }

    /// The image of present target `target_index` (one per OS window) for
    /// this frame. `extent` and `format` must match the swapchain given to
    /// [`Renderer::draw_frame`](super::Renderer::draw_frame) at that index; when they no longer do,
    /// drawing fails with a swapchain-out-of-date error.
    ///
    /// # Panics
    /// When called twice for the same target in one graph.
    pub fn get_swap_chain(
        &mut self,
        target_index: usize,
        extent: [u32; 2],
        format: Format,
    ) -> Handle<Image> {
        assert!(
            !self
                .resources
                .iter()
                .any(|r| r.swapchain_target() == Some(target_index)),
            "get_swap_chain({target_index}) called twice in one frame"
        );
        let desc = ImageDesc::new_2d(format, extent)
            .usage(ImageUsage::STORAGE | ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_DST);
        let raw = self.push_resource(GraphResourceInfo::Imported(
            GraphResourceImportInfo::SwapchainImage { target_index, desc },
        ));
        Handle {
            raw,
            desc,
            marker: PhantomData,
        }
    }

    /// Starts a pass. Accesses are declared on the returned builder; the
    /// pass is recorded when the builder is dropped.
    pub fn add_pass<'s>(&'s mut self, name: &str) -> PassBuilder<'s> {
        PassBuilder {
            rg: self,
            pass: Some(RecordedPass::new(name)),
        }
    }

    pub(crate) fn record_pass(&mut self, pass: RecordedPass) {
        self.passes.push(pass);
    }

    fn calculate_resource_info(&self) -> ResourceInfo {
        let mut image_usage = vec![ImageUsage::empty(); self.resources.len()];
        let mut buffer_usage = vec![BufferUsage::empty(); self.resources.len()];

        for (index, resource) in self.resources.iter().enumerate() {
            match resource {
                GraphResourceInfo::Created(GraphResourceCreateInfo {
                    desc: GraphResourceDesc::Image(desc),
                }) => image_usage[index] = desc.usage,
                GraphResourceInfo::Created(GraphResourceCreateInfo {
                    desc: GraphResourceDesc::Buffer(desc),
                }) => buffer_usage[index] = desc.usage,
                _ => {}
            }
        }

        let accesses = self
            .passes
            .iter()
            .flat_map(|pass| pass.read.iter().chain(&pass.write))
            .map(|r| (r.handle.id as usize, r.access.access_type))
            .chain(
                self.exported_resources
                    .iter()
                    .map(|(res, access)| (res.raw().id as usize, *access)),
            );
        for (index, access) in accesses {
            image_usage[index] |= image_usage_for_access(access);
            buffer_usage[index] |= buffer_usage_for_access(access);
        }

        ResourceInfo {
            image_usage,
            buffer_usage,
        }
    }

    /// Derives transient resource usage and resolves the registered
    /// pipelines (created on first use by `pipeline_cache`).
    pub fn compile(
        self,
        pipeline_cache: &mut PipelineCache,
    ) -> Result<CompiledRenderGraph, RenderGraphError> {
        let resource_info = self.calculate_resource_info();
        let library = *pipeline_cache.device().shader_library();
        let predefined = &self.predefined_descriptor_set_layouts;

        let compute = self
            .compute_pipelines
            .iter()
            .map(|desc| {
                let mut desc = desc.clone();
                apply_predefined_sets(
                    &mut desc.descriptor_set_opts,
                    [&desc.source],
                    &library,
                    predefined,
                );
                pipeline_cache.get_or_create_compute(&desc)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let raster = self
            .raster_pipelines
            .iter()
            .map(|desc| {
                let mut desc = desc.clone();
                let sources = [desc.vertex.clone(), desc.fragment.clone()];
                apply_predefined_sets(
                    &mut desc.descriptor_set_opts,
                    &sources,
                    &library,
                    predefined,
                );
                pipeline_cache.get_or_create_raster(&desc)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let rt = self
            .rt_pipelines
            .iter()
            .map(|desc| {
                let mut desc = desc.clone();
                let sources: Vec<_> = desc
                    .raygen
                    .iter()
                    .chain(&desc.miss)
                    .chain(&desc.closest_hit)
                    .cloned()
                    .collect();
                apply_predefined_sets(
                    &mut desc.descriptor_set_opts,
                    &sources,
                    &library,
                    predefined,
                );
                pipeline_cache.get_or_create_ray_tracing(&desc)
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(CompiledRenderGraph {
            rg: self,
            resource_info,
            pipelines: RenderGraphPipelines {
                compute,
                raster,
                rt,
            },
        })
    }
}

struct ResourceInfo {
    image_usage: Vec<ImageUsage>,
    buffer_usage: Vec<BufferUsage>,
}

/// What passes need from the frame besides their own resources.
pub struct RenderGraphExecutionParams<'a> {
    pub device: &'a Arc<Device>,
    /// The frame constants set, bound as set 2.
    pub frame_descriptor_set: DescriptorSet,
    pub frame_constants_layout: FrameConstantsLayout,
}

/// The pipelines of a compiled graph, by registration index.
pub struct RenderGraphPipelines {
    pub(crate) compute: Vec<Arc<ComputePipeline>>,
    pub(crate) raster: Vec<Arc<RasterPipeline>>,
    pub(crate) rt: Vec<Arc<RayTracingPipeline>>,
}

/// A graph ready to execute.
pub struct CompiledRenderGraph {
    rg: RenderGraph,
    resource_info: ResourceInfo,
    pipelines: RenderGraphPipelines,
}

impl CompiledRenderGraph {
    /// `(target index, recorded description)` of every swapchain image the
    /// graph uses, by target index.
    pub fn present_targets(&self) -> Vec<(usize, ImageDesc)> {
        let mut targets: Vec<_> = self
            .rg
            .resources
            .iter()
            .filter_map(|r| match r {
                GraphResourceInfo::Imported(GraphResourceImportInfo::SwapchainImage {
                    target_index,
                    desc,
                }) => Some((*target_index, *desc)),
                _ => None,
            })
            .collect();
        targets.sort_by_key(|(index, _)| *index);
        targets
    }

    /// Creates (or recycles) the transient resources and starts execution.
    pub fn begin_execute<'exec>(
        self,
        params: RenderGraphExecutionParams<'exec>,
        transient_resource_cache: &mut TransientResourceCache,
        dynamic_constants: &'exec mut DynamicConstants,
    ) -> Result<ExecutingRenderGraph<'exec>, RenderGraphError> {
        let device = params.device;
        let mut resources = Vec::with_capacity(self.rg.resources.len());
        for (index, resource) in self.rg.resources.iter().enumerate() {
            let registry_resource = match resource {
                GraphResourceInfo::Created(create_info) => match create_info.desc {
                    GraphResourceDesc::Image(mut desc) => {
                        desc.usage = self.resource_info.image_usage[index];
                        let (image, last_access) = match transient_resource_cache.get_image(&desc) {
                            Some(cached) => cached,
                            None => (device.create_image(desc, &[])?, AccessType::Nothing),
                        };
                        RegistryResource {
                            resource: AnyRenderResource::OwnedImage(image),
                            state: ResourceState::discarding(last_access),
                        }
                    }
                    GraphResourceDesc::Buffer(mut desc) => {
                        desc.usage = self.resource_info.buffer_usage[index];
                        let (buffer, last_access) = match transient_resource_cache.get_buffer(&desc)
                        {
                            Some(cached) => cached,
                            None => (
                                device.create_buffer(desc, "render graph buffer", None)?,
                                AccessType::Nothing,
                            ),
                        };
                        RegistryResource {
                            resource: AnyRenderResource::OwnedBuffer(buffer),
                            state: ResourceState::discarding(last_access),
                        }
                    }
                    GraphResourceDesc::RayTracingAcceleration(_) => {
                        unimplemented!(
                            "acceleration structures cannot be created by the render graph"
                        )
                    }
                },
                GraphResourceInfo::Imported(import_info) => match import_info {
                    GraphResourceImportInfo::Image {
                        resource,
                        access_type,
                    } => RegistryResource {
                        resource: AnyRenderResource::ImportedImage(resource.clone()),
                        state: ResourceState::new(*access_type),
                    },
                    GraphResourceImportInfo::Buffer {
                        resource,
                        access_type,
                    } => RegistryResource {
                        resource: AnyRenderResource::ImportedBuffer(resource.clone()),
                        state: ResourceState::new(*access_type),
                    },
                    GraphResourceImportInfo::RayTracingAcceleration {
                        resource,
                        access_type,
                    } => RegistryResource {
                        resource: AnyRenderResource::ImportedRayTracingAcceleration(
                            resource.clone(),
                        ),
                        state: ResourceState::new(*access_type),
                    },
                    GraphResourceImportInfo::SwapchainImage { target_index, .. } => {
                        RegistryResource {
                            resource: AnyRenderResource::PendingSwapchainImage {
                                target_index: *target_index,
                            },
                            state: ResourceState::discarding(AccessType::Nothing),
                        }
                    }
                },
            };
            resources.push(registry_resource);
        }

        let first_presentation_pass = sync::first_presentation_pass(
            self.rg.passes.iter().map(|p| p.resource_ids.as_slice()),
            |id| self.rg.resources[id as usize].swapchain_target().is_some(),
        );

        Ok(ExecutingRenderGraph {
            passes: self.rg.passes.into(),
            resources: self.rg.resources,
            exported_resources: self.rg.exported_resources,
            registry: ResourceRegistry {
                execution_params: params,
                resources,
                dynamic_constants,
                pipelines: self.pipelines,
            },
            first_presentation_pass,
            recorded_passes: 0,
            pass_error: None,
        })
    }
}

/// A graph whose command buffers are being recorded.
pub struct ExecutingRenderGraph<'exec> {
    /// Passes not recorded yet.
    passes: VecDeque<RecordedPass>,
    resources: Vec<GraphResourceInfo>,
    exported_resources: Vec<(ExportableGraphResource, AccessType)>,
    registry: ResourceRegistry<'exec>,
    first_presentation_pass: usize,
    recorded_passes: usize,
    pass_error: Option<RenderGraphError>,
}

impl ExecutingRenderGraph<'_> {
    /// Indices of the present targets whose images the graph uses.
    pub fn present_target_indices(&self) -> Vec<usize> {
        let mut targets: Vec<usize> = self
            .resources
            .iter()
            .filter_map(GraphResourceInfo::swapchain_target)
            .collect();
        targets.sort_unstable();
        targets
    }

    /// Records every pass that runs before the first use of a swapchain
    /// image (all of them in an offscreen frame). Resources these passes use
    /// are first transitioned, together, to the access they are first used
    /// with.
    pub fn record_main_cb(&mut self, cb: &mut CommandBuffer<'_>) {
        let count = self
            .first_presentation_pass
            .saturating_sub(self.recorded_passes)
            .min(self.passes.len());

        let firsts = sync::first_accesses(
            self.passes
                .range_mut(..count)
                .flat_map(|p| p.read.iter_mut().chain(p.write.iter_mut()))
                .map(|r| (r.handle.id, &mut r.access)),
        );
        for (id, access_type) in firsts {
            self.registry.transition(
                cb,
                id as usize,
                PassResourceAccessType::new(
                    access_type,
                    PassResourceAccessSyncType::SkipSyncIfSameAccessType,
                ),
            );
        }

        for pass in self.passes.drain(..count) {
            Self::record_pass_cb(pass, &mut self.registry, cb, &mut self.pass_error);
        }
        self.recorded_passes += count;
    }

    /// Records the remaining passes with the acquired swapchain images
    /// (`(target index, image)`), then transitions exported resources to
    /// their export access and swapchain images to presentation.
    #[must_use]
    pub fn record_presentation_cb(
        mut self,
        cb: &mut CommandBuffer<'_>,
        swapchain_images: &[(usize, Arc<Image>)],
    ) -> RetiredRenderGraph {
        for resource in &mut self.registry.resources {
            if let AnyRenderResource::PendingSwapchainImage { target_index } = resource.resource {
                let image = swapchain_images
                    .iter()
                    .find(|(index, _)| *index == target_index)
                    .unwrap_or_else(|| {
                        panic!("no swapchain image was acquired for present target {target_index}")
                    });
                resource.resource = AnyRenderResource::ImportedImage(image.1.clone());
            }
        }

        let passes = std::mem::take(&mut self.passes);
        for pass in passes {
            Self::record_pass_cb(pass, &mut self.registry, cb, &mut self.pass_error);
        }

        self.transition_exports(cb);
        for index in 0..self.resources.len() {
            if self.resources[index].swapchain_target().is_some() {
                self.registry.transition(
                    cb,
                    index,
                    PassResourceAccessType::new(
                        AccessType::Present,
                        PassResourceAccessSyncType::AlwaysSync,
                    ),
                );
            }
        }
        self.retire()
    }

    /// Ends the frame without the passes that need swapchain images (their
    /// acquisition failed). Exported resources are still transitioned, so
    /// the retired graph describes what the GPU actually did.
    #[must_use]
    pub fn abandon(mut self, cb: &mut CommandBuffer<'_>) -> RetiredRenderGraph {
        if !self.passes.is_empty() {
            log::warn!(
                "skipping {} render graph passes: their swapchain images were not acquired",
                self.passes.len()
            );
        }
        self.passes.clear();
        self.transition_exports(cb);
        self.retire()
    }

    fn transition_exports(&mut self, cb: &mut CommandBuffer<'_>) {
        for (resource, access_type) in &self.exported_resources {
            if *access_type != AccessType::Nothing {
                self.registry.transition(
                    cb,
                    resource.raw().id as usize,
                    PassResourceAccessType::new(
                        *access_type,
                        PassResourceAccessSyncType::SkipSyncIfSameAccessType,
                    ),
                );
            }
        }
    }

    fn retire(self) -> RetiredRenderGraph {
        let resources = self
            .registry
            .resources
            .into_iter()
            .map(|r| match r.resource {
                // A swapchain target that was never acquired (abandoned frame).
                AnyRenderResource::PendingSwapchainImage { .. } => None,
                resource => Some((resource, r.state.access_type)),
            })
            .collect();
        RetiredRenderGraph {
            resources,
            exported: self
                .exported_resources
                .iter()
                .map(|(r, _)| r.raw().id)
                .collect(),
            pass_error: self.pass_error,
        }
    }

    fn record_pass_cb(
        pass: RecordedPass,
        registry: &mut ResourceRegistry<'_>,
        cb: &mut CommandBuffer<'_>,
        pass_error: &mut Option<RenderGraphError>,
    ) {
        cb.begin_label(&pass.name);
        let scope = cb.begin_gpu_scope(&pass.name);

        // Reads first, then writes: a resource both read and written (through
        // different views) ends up in the write state.
        for resource_ref in pass.read.iter().chain(&pass.write) {
            registry.transition(cb, resource_ref.handle.id as usize, resource_ref.access);
        }

        if let Some(render_fn) = pass.render_fn {
            let mut api = RenderPassApi {
                cb: &mut *cb,
                resources: &mut *registry,
            };
            if let Err(err) = render_fn(&mut api) {
                log::error!("render graph pass {:?} failed: {err}", pass.name);
                pass_error.get_or_insert(RenderGraphError::PassFailed {
                    pass: pass.name.clone(),
                    source: Box::new(err),
                });
            }
        }

        cb.end_gpu_scope(scope);
        cb.end_label();
    }
}

/// An executed graph: its resources and their final accesses.
pub struct RetiredRenderGraph {
    /// `None` for swapchain targets that were never acquired.
    resources: Vec<Option<(AnyRenderResource, AccessType)>>,
    exported: Vec<u32>,
    pass_error: Option<RenderGraphError>,
}

impl RetiredRenderGraph {
    /// An exported resource and the access it was left in.
    pub fn exported_resource<Res: Resource>(
        &self,
        handle: ExportedHandle<Res>,
    ) -> (&Res, AccessType) {
        let (resource, access) = self.resources[handle.raw.id as usize]
            .as_ref()
            .expect("exported resources are never pending");
        (<Res as Resource>::borrow_resource(resource), *access)
    }

    /// The first error returned by a pass render closure, if any. The frame
    /// was still recorded and submitted without that pass's remaining work.
    pub fn take_pass_error(&mut self) -> Option<RenderGraphError> {
        self.pass_error.take()
    }

    /// Returns transient resources to the cache and hands out exported ones.
    pub fn release_resources(
        self,
        transient_resource_cache: &mut TransientResourceCache,
    ) -> ExportedResources {
        let mut exports = ExportedResources::default();
        for (id, entry) in self.resources.into_iter().enumerate() {
            let Some((resource, access)) = entry else {
                continue;
            };
            let id = id as u32;
            let exported = self.exported.contains(&id);
            match resource {
                AnyRenderResource::OwnedImage(image) if exported => {
                    exports.images.insert(id, (Arc::new(image), access));
                }
                AnyRenderResource::ImportedImage(image) if exported => {
                    exports.images.insert(id, (image, access));
                }
                AnyRenderResource::OwnedBuffer(buffer) if exported => {
                    exports.buffers.insert(id, (Arc::new(buffer), access));
                }
                AnyRenderResource::ImportedBuffer(buffer) if exported => {
                    exports.buffers.insert(id, (buffer, access));
                }
                AnyRenderResource::OwnedImage(image) => {
                    transient_resource_cache.insert_image(image, access)
                }
                AnyRenderResource::OwnedBuffer(buffer) => {
                    transient_resource_cache.insert_buffer(buffer, access)
                }
                AnyRenderResource::ImportedImage(_)
                | AnyRenderResource::ImportedBuffer(_)
                | AnyRenderResource::ImportedRayTracingAcceleration(_)
                | AnyRenderResource::PendingSwapchainImage { .. } => {}
            }
        }
        exports
    }
}

/// Resources exported by a frame, valid after it was submitted. Wait for
/// the frame's submission before reading them on the CPU.
#[derive(Default)]
pub struct ExportedResources {
    images: HashMap<u32, (Arc<Image>, AccessType)>,
    buffers: HashMap<u32, (Arc<Buffer>, AccessType)>,
}

impl ExportedResources {
    /// An exported image and the access it was left in.
    pub fn image(&self, handle: ExportedHandle<Image>) -> Option<(&Arc<Image>, AccessType)> {
        self.images
            .get(&handle.raw.id)
            .map(|(image, access)| (image, *access))
    }

    /// An exported buffer and the access it was left in.
    pub fn buffer(&self, handle: ExportedHandle<Buffer>) -> Option<(&Arc<Buffer>, AccessType)> {
        self.buffers
            .get(&handle.raw.id)
            .map(|(buffer, access)| (buffer, *access))
    }

    pub fn is_empty(&self) -> bool {
        self.images.is_empty() && self.buffers.is_empty()
    }
}

pub(crate) type DynRenderFn =
    dyn FnOnce(&mut RenderPassApi<'_, '_, '_>) -> Result<(), RenderGraphError>;

pub(crate) struct PassResourceRef {
    pub handle: GraphRawResourceHandle,
    pub access: PassResourceAccessType,
}

pub(crate) struct RecordedPass {
    pub read: Vec<PassResourceRef>,
    pub write: Vec<PassResourceRef>,
    /// Ids of every resource the pass declared, for scheduling.
    pub resource_ids: Vec<u32>,
    pub render_fn: Option<Box<DynRenderFn>>,
    pub name: String,
}

impl RecordedPass {
    fn new(name: &str) -> Self {
        Self {
            read: Vec::new(),
            write: Vec::new(),
            resource_ids: Vec::new(),
            render_fn: None,
            name: name.to_owned(),
        }
    }
}
