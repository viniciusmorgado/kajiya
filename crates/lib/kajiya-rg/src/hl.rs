//! [`SimpleRenderPass`]: compute and ray tracing passes whose set 0 is
//! filled in builder order.
//!
//! Derived from kajiya's `kajiya-rg` (Embark Studios, MIT OR Apache-2.0).
//! Shaders are named by entry (`"post::blur::blur_cs"`); kajiya's
//! `new_compute_rust` and HLSL paths are gone.

use crate::graph::{RgComputePipelineHandle, RgRtPipelineHandle};
use crate::pass_api::{
    BindRgRef, IntoRenderPassPipelineBinding, RenderPassApi, RenderPassBinding,
    RenderPassPipelineBinding,
};
use crate::pass_builder::PassBuilder;
use crate::resource::{GpuSrv, GpuUav, Handle, Ref, Resource};
use kajiya_backend::{
    AccessType, Buffer, ComputePipelineDesc, Image, ImageViewDesc, RayTracingAcceleration,
    RayTracingPipelineDesc, ShaderSource, dynamic_constants::DynamicConstants,
    pipeline::DescriptorSet,
};

/// Data a pass copies into the dynamic constants buffer when it runs.
pub trait ConstBlob {
    /// Copies the data and returns its offset in the buffer.
    fn push_self(self: Box<Self>, dynamic_constants: &mut DynamicConstants) -> u32;
}

impl<T: bytemuck::Pod> ConstBlob for T {
    fn push_self(self: Box<Self>, dynamic_constants: &mut DynamicConstants) -> u32 {
        dynamic_constants.push_bytes(bytemuck::bytes_of(self.as_ref()), align_of::<T>())
    }
}

struct VecBlob<T>(Vec<T>);

impl<T: bytemuck::Pod> ConstBlob for VecBlob<T> {
    fn push_self(self: Box<Self>, dynamic_constants: &mut DynamicConstants) -> u32 {
        dynamic_constants.push_from_iter(self.0.into_iter())
    }
}

/// Bindings and constants of a simple pass, resolved when it runs.
pub struct SimpleRenderPassState<RgPipelineHandle> {
    pipeline: RgPipelineHandle,
    bindings: Vec<RenderPassBinding>,
    const_blobs: Vec<(usize, Box<dyn ConstBlob>)>,
    raw_descriptor_sets: Vec<(u32, DescriptorSet)>,
}

impl<RgPipelineHandle> SimpleRenderPassState<RgPipelineHandle>
where
    RgPipelineHandle: IntoRenderPassPipelineBinding + Copy,
{
    pub fn new(pipeline: RgPipelineHandle) -> Self {
        Self {
            pipeline,
            bindings: Vec::new(),
            const_blobs: Vec::new(),
            raw_descriptor_sets: Vec::new(),
        }
    }

    /// Pushes the constant blocks and patches their binding offsets.
    fn patch_const_blobs(&mut self, api: &mut RenderPassApi<'_, '_, '_>) {
        let dynamic_constants = api.dynamic_constants();
        for (binding_idx, blob) in std::mem::take(&mut self.const_blobs) {
            let offset = ConstBlob::push_self(blob, dynamic_constants);
            match &mut self.bindings[binding_idx] {
                RenderPassBinding::DynamicConstants(o)
                | RenderPassBinding::DynamicConstantsStorageBuffer(o) => *o = offset,
                _ => unreachable!("constant blobs only patch constant bindings"),
            }
        }
    }

    fn create_pipeline_binding(&self) -> RenderPassPipelineBinding<'_, RgPipelineHandle> {
        let mut binding = self
            .pipeline
            .into_binding()
            .descriptor_set(0, &self.bindings);
        for &(set_idx, set) in &self.raw_descriptor_sets {
            binding = binding.raw_descriptor_set(set_idx, set);
        }
        binding
    }
}

/// A compute or ray tracing pass in one expression:
///
/// ```ignore
/// SimpleRenderPass::new_compute(rg.add_pass("blur"), "post::blur::blur_cs")
///     .read(&input)
///     .write(&mut output)
///     .constants(params)
///     .dispatch(output.desc().extent);
/// ```
///
/// Each `read`/`write`/`constants` call fills the next binding of set 0.
pub struct SimpleRenderPass<'rg, RgPipelineHandle> {
    pass: PassBuilder<'rg>,
    state: SimpleRenderPassState<RgPipelineHandle>,
}

impl<'rg> SimpleRenderPass<'rg, RgComputePipelineHandle> {
    /// A compute pass running the shader entry `entry`.
    pub fn new_compute(pass: PassBuilder<'rg>, entry: &str) -> Self {
        Self::new_compute_with_desc(pass, ComputePipelineDesc::new(entry))
    }

    pub fn new_compute_with_desc(mut pass: PassBuilder<'rg>, desc: ComputePipelineDesc) -> Self {
        let pipeline = pass.register_compute_pipeline_with_desc(desc);
        Self {
            pass,
            state: SimpleRenderPassState::new(pipeline),
        }
    }

    pub fn dispatch(self, extent: [u32; 3]) {
        let mut state = self.state;
        self.pass.render(move |api| {
            state.patch_const_blobs(api);
            let mut pipeline = api.bind_compute_pipeline(state.create_pipeline_binding())?;
            pipeline.dispatch(extent);
            Ok(())
        });
    }

    pub fn dispatch_indirect(mut self, args_buffer: &Handle<Buffer>, args_buffer_offset: u64) {
        let args_buffer_ref = self.pass.read(args_buffer, AccessType::IndirectBuffer);
        let mut state = self.state;
        self.pass.render(move |api| {
            state.patch_const_blobs(api);
            let mut pipeline = api.bind_compute_pipeline(state.create_pipeline_binding())?;
            pipeline.dispatch_indirect(args_buffer_ref, args_buffer_offset);
            Ok(())
        });
    }
}

impl<'rg> SimpleRenderPass<'rg, RgRtPipelineHandle> {
    /// A ray tracing pass; the TLAS is bound to set 3 by [`Self::trace_rays`].
    pub fn new_rt(
        mut pass: PassBuilder<'rg>,
        rgen: impl Into<ShaderSource>,
        miss: impl IntoIterator<Item = ShaderSource>,
        hit: impl IntoIterator<Item = ShaderSource>,
    ) -> Self {
        let pipeline = pass.register_ray_tracing_pipeline(
            RayTracingPipelineDesc::new([rgen.into()], miss, hit)
                .max_pipeline_ray_recursion_depth(1),
        );
        Self {
            pass,
            state: SimpleRenderPassState::new(pipeline),
        }
    }

    pub fn trace_rays(mut self, tlas: &Handle<RayTracingAcceleration>, extent: [u32; 3]) {
        let tlas_ref = self
            .pass
            .read(tlas, AccessType::RayTracingShaderReadAccelerationStructure);
        let mut state = self.state;
        self.pass.render(move |api| {
            state.patch_const_blobs(api);
            let tlas_binding = [tlas_ref.bind()];
            let mut pipeline = api.bind_ray_tracing_pipeline(
                state
                    .create_pipeline_binding()
                    .descriptor_set(3, &tlas_binding),
            )?;
            pipeline.trace_rays(extent);
            Ok(())
        });
    }

    pub fn trace_rays_indirect(
        mut self,
        tlas: &Handle<RayTracingAcceleration>,
        args_buffer: &Handle<Buffer>,
        args_buffer_offset: u64,
    ) {
        let args_buffer_ref = self.pass.read(args_buffer, AccessType::IndirectBuffer);
        let tlas_ref = self
            .pass
            .read(tlas, AccessType::RayTracingShaderReadAccelerationStructure);
        let mut state = self.state;
        self.pass.render(move |api| {
            state.patch_const_blobs(api);
            let tlas_binding = [tlas_ref.bind()];
            let mut pipeline = api.bind_ray_tracing_pipeline(
                state
                    .create_pipeline_binding()
                    .descriptor_set(3, &tlas_binding),
            )?;
            pipeline.trace_rays_indirect(args_buffer_ref, args_buffer_offset);
            Ok(())
        });
    }
}

impl<'rg, RgPipelineHandle> SimpleRenderPass<'rg, RgPipelineHandle> {
    /// Binds a sampled image or a storage buffer for reading.
    pub fn read<Res>(mut self, handle: &Handle<Res>) -> Self
    where
        Res: Resource + 'static,
        Ref<Res, GpuSrv>: BindRgRef,
    {
        let handle_ref = self.pass.read(
            handle,
            AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
        );
        self.state.bindings.push(BindRgRef::bind(&handle_ref));
        self
    }

    /// Binds an array of sampled images.
    pub fn read_array(mut self, handles: &[Handle<Image>]) -> Self {
        assert!(!handles.is_empty(), "image arrays cannot be empty");
        let handle_refs = handles
            .iter()
            .map(|handle| {
                self.pass.read(
                    handle,
                    AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
                )
            })
            .collect::<Vec<_>>();
        self.state.bindings.push(BindRgRef::bind(&handle_refs));
        self
    }

    /// Binds a view (mip range, layers, format) of a sampled image. For
    /// depth-stencil formats the default view reads depth.
    pub fn read_view(mut self, handle: &Handle<Image>, view_desc: ImageViewDesc) -> Self {
        let handle_ref = self.pass.read(
            handle,
            AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
        );
        self.state.bindings.push(handle_ref.bind_view(view_desc));
        self
    }

    /// Binds a storage image or buffer for writing.
    pub fn write<Res>(mut self, handle: &mut Handle<Res>) -> Self
    where
        Res: Resource + 'static,
        Ref<Res, GpuUav>: BindRgRef,
    {
        let handle_ref = self.pass.write(handle, AccessType::AnyShaderWrite);
        self.state.bindings.push(BindRgRef::bind(&handle_ref));
        self
    }

    /// Like [`Self::write`], without a barrier against an earlier write of
    /// the same kind.
    pub fn write_no_sync<Res>(mut self, handle: &mut Handle<Res>) -> Self
    where
        Res: Resource + 'static,
        Ref<Res, GpuUav>: BindRgRef,
    {
        let handle_ref = self.pass.write_no_sync(handle, AccessType::AnyShaderWrite);
        self.state.bindings.push(BindRgRef::bind(&handle_ref));
        self
    }

    pub fn write_view(mut self, handle: &mut Handle<Image>, view_desc: ImageViewDesc) -> Self {
        let handle_ref = self.pass.write(handle, AccessType::AnyShaderWrite);
        self.state.bindings.push(handle_ref.bind_view(view_desc));
        self
    }

    /// Binds a uniform block, copied into the dynamic constants buffer when
    /// the pass runs.
    pub fn constants<T: ConstBlob + 'static>(mut self, consts: T) -> Self {
        let binding_idx = self.state.bindings.len();
        self.state
            .bindings
            .push(RenderPassBinding::DynamicConstants(0));
        self.state.const_blobs.push((binding_idx, Box::new(consts)));
        self
    }

    /// Binds a block as a dynamic storage buffer.
    pub fn dynamic_storage_buffer<T: ConstBlob + 'static>(mut self, consts: T) -> Self {
        let binding_idx = self.state.bindings.len();
        self.state
            .bindings
            .push(RenderPassBinding::DynamicConstantsStorageBuffer(0));
        self.state.const_blobs.push((binding_idx, Box::new(consts)));
        self
    }

    /// Binds an array of items as a dynamic storage buffer.
    pub fn dynamic_storage_buffer_vec<T: bytemuck::Pod>(mut self, consts: Vec<T>) -> Self {
        let binding_idx = self.state.bindings.len();
        self.state
            .bindings
            .push(RenderPassBinding::DynamicConstantsStorageBuffer(0));
        self.state
            .const_blobs
            .push((binding_idx, Box::new(VecBlob(consts))));
        self
    }

    /// Binds a long-lived descriptor set (e.g. bindless set 1). Its layout
    /// must be declared in
    /// [`super::RenderGraph::predefined_descriptor_set_layouts`].
    pub fn raw_descriptor_set(mut self, set_idx: u32, set: DescriptorSet) -> Self {
        self.state.raw_descriptor_sets.push((set_idx, set));
        self
    }

    pub fn bind<Binding>(self, binding: &Binding) -> Self
    where
        Binding: BindToSimpleRenderPass<'rg, RgPipelineHandle>,
    {
        binding.bind(self)
    }

    pub fn bind_mut<Binding>(self, binding: &mut Binding) -> Self
    where
        Binding: BindMutToSimpleRenderPass<'rg, RgPipelineHandle>,
    {
        binding.bind_mut(self)
    }
}

/// Renderer types that bind several resources at once.
pub trait BindToSimpleRenderPass<'rg, RgPipelineHandle> {
    fn bind(
        &self,
        pass: SimpleRenderPass<'rg, RgPipelineHandle>,
    ) -> SimpleRenderPass<'rg, RgPipelineHandle>;
}

pub trait BindMutToSimpleRenderPass<'rg, RgPipelineHandle> {
    fn bind_mut(
        &mut self,
        pass: SimpleRenderPass<'rg, RgPipelineHandle>,
    ) -> SimpleRenderPass<'rg, RgPipelineHandle>;
}
