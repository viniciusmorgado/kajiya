//! Pipelines: their descriptions, the pipelines created from the offline
//! shader library, and descriptor binding.
//!
//! Descriptor set layouts come from the bindings the shader builder
//! reflected. Conventions inherited from kajiya:
//! - set 0 holds per-pass resources, visible to the pipeline's stages; other
//!   sets are visible to all stages;
//! - uniform buffers are bound as *dynamic* uniform buffers (constants live
//!   in a per-frame ring buffer), and storage buffers whose variable name ends
//!   in `_dyn` are dynamic storage buffers;
//! - samplers named `sampler_<spec>` are immutable samplers (see
//!   [`SamplerDesc::from_binding_name`]);
//! - unbounded sampled image arrays are bindless (update-after-bind,
//!   partially bound, variable count).

use crate::command::CommandBuffer;
use crate::error::{BackendError, Result};
use crate::format::Format;
use crate::image::ImageView;
use crate::logical_device::Device;
use crate::release::Releasable;
use crate::shader::{DescriptorBinding, ShaderSource};
use crate::{
    Buffer, DescriptorCount, DescriptorKind, MAX_COLOR_ATTACHMENTS, MAX_DESCRIPTOR_SETS,
    RayTracingAcceleration, SamplerDesc, ShaderModuleInfo, convert,
};
use ash::vk;
use std::collections::BTreeMap;
use std::ffi::CString;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
    RayGen,
    RayMiss,
    RayClosestHit,
    RayAnyHit,
}

/// Overrides for one descriptor set of a pipeline.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct DescriptorSetLayoutOpts {
    /// Use these bindings instead of the reflected ones (e.g. the global
    /// bindless set, which shaders only partially declare).
    pub replace: Option<Vec<DescriptorBinding>>,
    /// The set is updated after being bound (bindless).
    pub update_after_bind: bool,
}

/// Per-set overrides, `(set index, options)`.
pub type DescriptorSetOpts = [Option<(u32, DescriptorSetLayoutOpts)>; MAX_DESCRIPTOR_SETS];

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ComputePipelineDesc {
    pub source: ShaderSource,
    pub descriptor_set_opts: DescriptorSetOpts,
    pub push_constants_bytes: u32,
}

impl ComputePipelineDesc {
    pub fn new(source: impl Into<ShaderSource>) -> Self {
        Self {
            source: source.into(),
            descriptor_set_opts: Default::default(),
            push_constants_bytes: 0,
        }
    }

    pub fn descriptor_set_opts(mut self, opts: DescriptorSetOpts) -> Self {
        self.descriptor_set_opts = opts;
        self
    }

    pub fn push_constants_bytes(mut self, bytes: u32) -> Self {
        self.push_constants_bytes = bytes;
        self
    }
}

/// Blending of one color attachment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlendMode {
    #[default]
    Opaque,
    /// Premultiplied alpha: `src + dst * (1 - src.a)`.
    PremultipliedAlpha,
    /// Straight alpha: `src * src.a + dst * (1 - src.a)`.
    Alpha,
    Additive,
    /// Scales the destination by the source alpha on every channel,
    /// `dst * src.a`, ignoring the source color (masks over premultiplied
    /// images, e.g. rounded window corners).
    MultiplyBySourceAlpha,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CullMode {
    None,
    Back,
    Front,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareOp {
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
}

/// Depth test and write. kajiya uses reverse Z, so the usual test is
/// [`CompareOp::GreaterOrEqual`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthState {
    pub format: Format,
    pub test: bool,
    pub write: bool,
    pub compare: CompareOp,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RasterPipelineDesc {
    pub vertex: ShaderSource,
    pub fragment: ShaderSource,
    pub descriptor_set_opts: DescriptorSetOpts,
    pub push_constants_bytes: u32,
    /// Formats and blending of the color attachments, in order.
    pub color_attachments: Vec<(Format, BlendMode)>,
    pub depth: Option<DepthState>,
    pub cull_mode: CullMode,
    /// Counter-clockwise front faces (the default) or clockwise.
    pub front_face_ccw: bool,
    /// Vertex buffers are not used: vertices are fetched in the shader from
    /// storage buffers. `true` when the pipeline reads one interleaved vertex
    /// buffer described by `vertex_attributes` (used by the UI pass).
    pub vertex_attributes: Vec<VertexAttribute>,
    pub vertex_stride: u32,
}

/// One attribute of the (optional) vertex buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexAttribute {
    pub location: u32,
    pub format: Format,
    pub offset: u32,
}

impl RasterPipelineDesc {
    pub fn new(vertex: impl Into<ShaderSource>, fragment: impl Into<ShaderSource>) -> Self {
        Self {
            vertex: vertex.into(),
            fragment: fragment.into(),
            descriptor_set_opts: Default::default(),
            push_constants_bytes: 0,
            color_attachments: Vec::new(),
            depth: None,
            cull_mode: CullMode::None,
            front_face_ccw: true,
            vertex_attributes: Vec::new(),
            vertex_stride: 0,
        }
    }

    pub fn color_attachment(mut self, format: Format, blend: BlendMode) -> Self {
        assert!(self.color_attachments.len() < MAX_COLOR_ATTACHMENTS);
        self.color_attachments.push((format, blend));
        self
    }

    pub fn depth(mut self, depth: DepthState) -> Self {
        self.depth = Some(depth);
        self
    }

    pub fn cull_mode(mut self, cull_mode: CullMode) -> Self {
        self.cull_mode = cull_mode;
        self
    }

    pub fn descriptor_set_opts(mut self, opts: DescriptorSetOpts) -> Self {
        self.descriptor_set_opts = opts;
        self
    }

    pub fn push_constants_bytes(mut self, bytes: u32) -> Self {
        self.push_constants_bytes = bytes;
        self
    }

    pub fn vertex_input(mut self, stride: u32, attributes: Vec<VertexAttribute>) -> Self {
        self.vertex_stride = stride;
        self.vertex_attributes = attributes;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RayTracingPipelineDesc {
    pub raygen: Vec<ShaderSource>,
    pub miss: Vec<ShaderSource>,
    pub closest_hit: Vec<ShaderSource>,
    pub descriptor_set_opts: DescriptorSetOpts,
    pub max_pipeline_ray_recursion_depth: u32,
}

impl RayTracingPipelineDesc {
    pub fn new(
        raygen: impl IntoIterator<Item = ShaderSource>,
        miss: impl IntoIterator<Item = ShaderSource>,
        closest_hit: impl IntoIterator<Item = ShaderSource>,
    ) -> Self {
        Self {
            raygen: raygen.into_iter().collect(),
            miss: miss.into_iter().collect(),
            closest_hit: closest_hit.into_iter().collect(),
            descriptor_set_opts: Default::default(),
            max_pipeline_ray_recursion_depth: 1,
        }
    }

    pub fn descriptor_set_opts(mut self, opts: DescriptorSetOpts) -> Self {
        self.descriptor_set_opts = opts;
        self
    }

    pub fn max_pipeline_ray_recursion_depth(mut self, depth: u32) -> Self {
        self.max_pipeline_ray_recursion_depth = depth;
        self
    }
}

/// Layout data shared by every pipeline kind.
pub struct PipelineCommon {
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) bind_point: vk::PipelineBindPoint,
    pub(crate) set_layouts: Vec<vk::DescriptorSetLayout>,
    /// Per set: binding index → descriptor type.
    pub(crate) set_bindings: Vec<BTreeMap<u32, vk::DescriptorType>>,
    pub(crate) pool_sizes: Vec<vk::DescriptorPoolSize>,
    pub(crate) push_constant_stages: vk::ShaderStageFlags,
    device: Arc<Device>,
}

impl PipelineCommon {
    /// Whether the pipeline declares descriptor set `set` with any binding.
    pub fn uses_set(&self, set: u32) -> bool {
        self.set_bindings
            .get(set as usize)
            .is_some_and(|b| !b.is_empty())
    }
}

impl Drop for PipelineCommon {
    fn drop(&mut self) {
        self.device.release(Releasable::Pipeline(
            self.pipeline,
            self.layout,
            std::mem::take(&mut self.set_layouts),
        ));
    }
}

pub struct ComputePipeline {
    pub common: PipelineCommon,
    pub group_size: [u32; 3],
}

pub struct RasterPipeline {
    pub common: PipelineCommon,
}

/// Descriptor set layouts plus, per set, binding index → descriptor type.
pub(crate) type SetLayouts = (
    Vec<vk::DescriptorSetLayout>,
    Vec<BTreeMap<u32, vk::DescriptorType>>,
);

/// Merges the bindings of several stages (sets keyed by index).
pub(crate) fn merge_stage_bindings(
    modules: &[&ShaderModuleInfo],
) -> Result<BTreeMap<u32, BTreeMap<u32, DescriptorBinding>>> {
    let mut sets: BTreeMap<u32, BTreeMap<u32, DescriptorBinding>> = BTreeMap::new();
    for module in modules {
        for set in module.descriptor_sets {
            let entry = sets.entry(set.set).or_default();
            for binding in set.bindings {
                match entry.get(&binding.binding) {
                    Some(existing) if existing.kind != binding.kind => {
                        return Err(BackendError::InvalidPipeline(format!(
                            "{}: set {} binding {} is {:?} in one stage and {:?} in another",
                            module.name, set.set, binding.binding, existing.kind, binding.kind
                        )));
                    }
                    Some(_) => {}
                    None => {
                        entry.insert(binding.binding, *binding);
                    }
                }
            }
        }
    }
    Ok(sets)
}

pub(crate) fn create_set_layouts(
    device: &Device,
    reflected: &BTreeMap<u32, BTreeMap<u32, DescriptorBinding>>,
    stage_flags: vk::ShaderStageFlags,
    opts: &DescriptorSetOpts,
) -> Result<SetLayouts> {
    let opt_for = |set: u32| {
        opts.iter()
            .flatten()
            .find(|(index, _)| *index == set)
            .map(|(_, o)| o)
    };

    let set_count = reflected
        .keys()
        .copied()
        .chain(opts.iter().flatten().map(|(i, _)| *i))
        .map(|i| i + 1)
        .max()
        .unwrap_or(0);
    assert!(set_count as usize <= MAX_DESCRIPTOR_SETS);

    let mut layouts = Vec::with_capacity(set_count as usize);
    let mut infos = Vec::with_capacity(set_count as usize);

    for set_index in 0..set_count {
        let set_stage_flags = if set_index == 0 {
            stage_flags
        } else {
            vk::ShaderStageFlags::ALL
        };
        let opt = opt_for(set_index);
        let bindings: Vec<DescriptorBinding> = match opt.and_then(|o| o.replace.as_ref()) {
            Some(replace) => replace.clone(),
            None => reflected
                .get(&set_index)
                .map(|b| b.values().copied().collect())
                .unwrap_or_default(),
        };

        let mut vk_bindings = Vec::with_capacity(bindings.len());
        let mut binding_flags = Vec::with_capacity(bindings.len());
        let mut immutable_samplers: Vec<[vk::Sampler; 1]> = Vec::with_capacity(bindings.len());
        let mut layout_flags = vk::DescriptorSetLayoutCreateFlags::empty();
        if opt.is_some_and(|o| o.update_after_bind) {
            layout_flags |= vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL;
        }
        let mut info = BTreeMap::new();

        // Immutable sampler arrays must outlive the create call; collect them first.
        for binding in &bindings {
            if binding.kind == DescriptorKind::Sampler {
                let desc = SamplerDesc::from_binding_name(binding.name).ok_or_else(|| {
                    BackendError::InvalidPipeline(format!(
                        "sampler binding {:?} does not follow the sampler_<spec> naming",
                        binding.name
                    ))
                })?;
                immutable_samplers.push([device.sampler(desc)]);
            } else {
                immutable_samplers.push([vk::Sampler::null()]);
            }
        }

        for (binding, sampler) in bindings.iter().zip(&immutable_samplers) {
            // Constant buffers live in the per-frame ring and are always bound
            // with a dynamic offset.
            let kind = match binding.kind {
                DescriptorKind::UniformBuffer => DescriptorKind::UniformBufferDynamic,
                DescriptorKind::StorageBuffer if binding.name.ends_with("_dyn") => {
                    DescriptorKind::StorageBufferDynamic
                }
                k => k,
            };
            let ty = convert::descriptor_type(kind);
            let (count, flags) = match binding.count {
                DescriptorCount::One => (1, vk::DescriptorBindingFlags::PARTIALLY_BOUND),
                DescriptorCount::Array(n) => (n, vk::DescriptorBindingFlags::PARTIALLY_BOUND),
                DescriptorCount::Runtime => {
                    layout_flags |= vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL;
                    (
                        device.capabilities().max_bindless_descriptors,
                        vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
                            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING
                            | vk::DescriptorBindingFlags::PARTIALLY_BOUND
                            | vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT,
                    )
                }
            };
            let mut vk_binding = vk::DescriptorSetLayoutBinding::default()
                .binding(binding.binding)
                .descriptor_type(ty)
                .descriptor_count(count)
                .stage_flags(set_stage_flags);
            if kind == DescriptorKind::Sampler {
                vk_binding = vk_binding.immutable_samplers(sampler);
            }
            vk_bindings.push(vk_binding);
            binding_flags.push(flags);
            info.insert(binding.binding, ty);
        }

        // UPDATE_AFTER_BIND bindings are only allowed in UPDATE_AFTER_BIND
        // sets, and dynamic buffers are not allowed there at all.
        if !layout_flags.contains(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL) {
            for f in &mut binding_flags {
                *f &= !vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
            }
        }

        let mut flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let create_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(layout_flags)
            .bindings(&vk_bindings)
            .push_next(&mut flags_info);
        let layout = unsafe {
            device
                .raw
                .create_descriptor_set_layout(&create_info, None)?
        };
        layouts.push(layout);
        infos.push(info);
    }

    Ok((layouts, infos))
}

fn pool_sizes(infos: &[BTreeMap<u32, vk::DescriptorType>]) -> Vec<vk::DescriptorPoolSize> {
    let mut sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
    for ty in infos.iter().flat_map(|set| set.values()) {
        match sizes.iter_mut().find(|s| s.ty == *ty) {
            Some(s) => s.descriptor_count += 1,
            None => sizes.push(vk::DescriptorPoolSize {
                ty: *ty,
                descriptor_count: 1,
            }),
        }
    }
    sizes
}

pub(crate) fn create_shader_module(
    device: &Device,
    module: &ShaderModuleInfo,
) -> Result<vk::ShaderModule> {
    if !module.spirv.len().is_multiple_of(4) {
        return Err(BackendError::InvalidPipeline(format!(
            "{}: SPIR-V size is not a multiple of 4",
            module.name
        )));
    }
    let words: Vec<u32> = module
        .spirv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    Ok(unsafe { device.raw.create_shader_module(&info, None)? })
}

impl Device {
    pub(crate) fn shader_module_info(&self, name: &str) -> Result<&'static ShaderModuleInfo> {
        self.shader_library
            .get(name)
            .ok_or_else(|| BackendError::ShaderNotFound(name.to_owned()))
    }

    fn pipeline_layout(
        &self,
        set_layouts: &[vk::DescriptorSetLayout],
        push_constants_bytes: u32,
        push_constant_stages: vk::ShaderStageFlags,
    ) -> Result<vk::PipelineLayout> {
        let ranges = [vk::PushConstantRange {
            stage_flags: push_constant_stages,
            offset: 0,
            size: push_constants_bytes,
        }];
        let mut info = vk::PipelineLayoutCreateInfo::default().set_layouts(set_layouts);
        if push_constants_bytes > 0 {
            info = info.push_constant_ranges(&ranges);
        }
        Ok(unsafe { self.raw.create_pipeline_layout(&info, None)? })
    }

    pub fn create_compute_pipeline(
        self: &Arc<Self>,
        desc: &ComputePipelineDesc,
    ) -> Result<ComputePipeline> {
        self.profiling.events.pipeline_created();
        let module = self.shader_module_info(&desc.source.entry)?;
        if module.stage != ShaderStage::Compute {
            return Err(BackendError::InvalidPipeline(format!(
                "{} is a {:?} shader, not compute",
                module.name, module.stage
            )));
        }
        let reflected = merge_stage_bindings(&[module])?;
        let (set_layouts, set_bindings) = create_set_layouts(
            self,
            &reflected,
            vk::ShaderStageFlags::COMPUTE,
            &desc.descriptor_set_opts,
        )?;
        let push_bytes = desc.push_constants_bytes.max(module.push_constants_bytes);
        let layout =
            self.pipeline_layout(&set_layouts, push_bytes, vk::ShaderStageFlags::COMPUTE)?;

        let shader = create_shader_module(self, module)?;
        let entry = CString::new(module.entry_point).unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(&entry);
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let result = unsafe {
            self.raw
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
        };
        unsafe { self.raw.destroy_shader_module(shader, None) };
        let pipeline = result.map_err(|(_, err)| err)?[0];
        self.set_name(pipeline, module.name);

        Ok(ComputePipeline {
            common: PipelineCommon {
                pipeline,
                layout,
                bind_point: vk::PipelineBindPoint::COMPUTE,
                pool_sizes: pool_sizes(&set_bindings),
                set_layouts,
                set_bindings,
                push_constant_stages: vk::ShaderStageFlags::COMPUTE,
                device: self.clone(),
            },
            group_size: module.workgroup_size,
        })
    }

    pub fn create_raster_pipeline(
        self: &Arc<Self>,
        desc: &RasterPipelineDesc,
    ) -> Result<RasterPipeline> {
        self.profiling.events.pipeline_created();
        let vs = self.shader_module_info(&desc.vertex.entry)?;
        let fs = self.shader_module_info(&desc.fragment.entry)?;
        if vs.stage != ShaderStage::Vertex || fs.stage != ShaderStage::Fragment {
            return Err(BackendError::InvalidPipeline(format!(
                "{} / {}: expected a vertex and a fragment shader",
                vs.name, fs.name
            )));
        }
        let reflected = merge_stage_bindings(&[vs, fs])?;
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let (set_layouts, set_bindings) =
            create_set_layouts(self, &reflected, stages, &desc.descriptor_set_opts)?;
        let push_bytes = desc
            .push_constants_bytes
            .max(vs.push_constants_bytes)
            .max(fs.push_constants_bytes);
        let layout = self.pipeline_layout(&set_layouts, push_bytes, stages)?;

        let vs_module = create_shader_module(self, vs)?;
        let fs_module = create_shader_module(self, fs)?;
        let vs_entry = CString::new(vs.entry_point).unwrap();
        let fs_entry = CString::new(fs.entry_point).unwrap();
        let stage_infos = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs_module)
                .name(&vs_entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs_module)
                .name(&fs_entry),
        ];

        let vertex_bindings = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: desc.vertex_stride,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let vertex_attributes: Vec<_> = desc
            .vertex_attributes
            .iter()
            .map(|a| vk::VertexInputAttributeDescription {
                location: a.location,
                binding: 0,
                format: convert::format(a.format),
                offset: a.offset,
            })
            .collect();
        let vertex_input = if desc.vertex_attributes.is_empty() {
            vk::PipelineVertexInputStateCreateInfo::default()
        } else {
            vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&vertex_bindings)
                .vertex_attribute_descriptions(&vertex_attributes)
        };
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(convert::cull_mode(desc.cull_mode))
            .front_face(if desc.front_face_ccw {
                vk::FrontFace::COUNTER_CLOCKWISE
            } else {
                vk::FrontFace::CLOCKWISE
            })
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil = match &desc.depth {
            Some(d) => vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(d.test)
                .depth_write_enable(d.write)
                .depth_compare_op(convert::compare_op(d.compare))
                .max_depth_bounds(1.0),
            None => vk::PipelineDepthStencilStateCreateInfo::default(),
        };
        let blend_attachments: Vec<_> = desc
            .color_attachments
            .iter()
            .map(|(_, blend)| convert::blend_attachment(*blend))
            .collect();
        let blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let color_formats: Vec<vk::Format> = desc
            .color_attachments
            .iter()
            .map(|(f, _)| convert::format(*f))
            .collect();
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(
                desc.depth
                    .map(|d| convert::format(d.format))
                    .unwrap_or(vk::Format::UNDEFINED),
            );

        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stage_infos)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .push_next(&mut rendering);
        let result = unsafe {
            self.raw
                .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
        };
        unsafe {
            self.raw.destroy_shader_module(vs_module, None);
            self.raw.destroy_shader_module(fs_module, None);
        }
        let pipeline = result.map_err(|(_, err)| err)?[0];
        self.set_name(pipeline, vs.name);

        Ok(RasterPipeline {
            common: PipelineCommon {
                pipeline,
                layout,
                bind_point: vk::PipelineBindPoint::GRAPHICS,
                pool_sizes: pool_sizes(&set_bindings),
                set_layouts,
                set_bindings,
                push_constant_stages: stages,
                device: self.clone(),
            },
        })
    }

    pub(crate) fn new_pipeline_common(
        self: &Arc<Self>,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        bind_point: vk::PipelineBindPoint,
        set_layouts: Vec<vk::DescriptorSetLayout>,
        set_bindings: Vec<BTreeMap<u32, vk::DescriptorType>>,
        push_constant_stages: vk::ShaderStageFlags,
    ) -> PipelineCommon {
        PipelineCommon {
            pipeline,
            layout,
            bind_point,
            pool_sizes: pool_sizes(&set_bindings),
            set_layouts,
            set_bindings,
            push_constant_stages,
            device: self.clone(),
        }
    }

    pub(crate) fn pipeline_layout_for(
        &self,
        set_layouts: &[vk::DescriptorSetLayout],
    ) -> Result<vk::PipelineLayout> {
        self.pipeline_layout(set_layouts, 0, vk::ShaderStageFlags::ALL)
    }
}

/// One resource bound to a descriptor set slot. Slot `i` of the slice given
/// to [`CommandBuffer::bind_descriptor_set`] is binding `i`.
#[derive(Clone, Copy)]
pub enum DescriptorSetBinding<'a> {
    /// Sampled image (`ShaderReadOnly` layout).
    SampledImage(ImageView),
    /// Storage image (`General` layout).
    StorageImage(ImageView),
    SampledImageArray(&'a [ImageView]),
    StorageImageArray(&'a [ImageView]),
    StorageBuffer(&'a Buffer),
    /// A range of the dynamic constants buffer bound as a dynamic uniform
    /// buffer; `offset` is the dynamic offset.
    DynamicUniform {
        buffer: &'a Buffer,
        range: u64,
        offset: u32,
    },
    /// A range of the dynamic constants buffer bound as a dynamic storage
    /// buffer.
    DynamicStorage {
        buffer: &'a Buffer,
        range: u64,
        offset: u32,
    },
    AccelerationStructure(&'a RayTracingAcceleration),
}

/// A descriptor set allocated outside of a pass (e.g. the frame constants
/// set), bound with [`CommandBuffer::bind_raw_descriptor_set`].
#[derive(Clone, Copy, Debug)]
pub struct DescriptorSet(pub(crate) vk::DescriptorSet);

impl CommandBuffer<'_> {
    /// Allocates, fills and binds descriptor set `set_index` of `pipeline`.
    /// Bindings the pipeline does not declare are skipped.
    pub fn bind_descriptor_set(
        &mut self,
        pipeline: &PipelineCommon,
        set_index: u32,
        bindings: &[DescriptorSetBinding<'_>],
    ) -> Result<()> {
        let Some(declared) = pipeline.set_bindings.get(set_index as usize) else {
            return Ok(());
        };
        if declared.is_empty() {
            return Ok(());
        }
        let device = self.device;

        let pool = unsafe {
            device.raw.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pipeline.pool_sizes),
                None,
            )?
        };
        device.release(Releasable::DescriptorPool(pool));
        let layouts = [pipeline.set_layouts[set_index as usize]];
        let set = unsafe {
            device.raw.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )?[0]
        };

        // Backing storage for the write structs; sized up front so the
        // pointers taken below stay valid.
        let mut image_infos: Vec<Vec<vk::DescriptorImageInfo>> = Vec::with_capacity(bindings.len());
        let mut buffer_infos: Vec<[vk::DescriptorBufferInfo; 1]> =
            Vec::with_capacity(bindings.len());
        let mut accel_handles: Vec<[vk::AccelerationStructureKHR; 1]> =
            Vec::with_capacity(bindings.len());
        let mut dynamic_offsets: Vec<u32> = Vec::new();
        let mut kinds = Vec::with_capacity(bindings.len());

        for (index, binding) in bindings.iter().enumerate() {
            let index = index as u32;
            let Some(&ty) = declared.get(&index) else {
                continue;
            };
            match *binding {
                DescriptorSetBinding::SampledImage(view) => image_infos.push(vec![
                    vk::DescriptorImageInfo::default()
                        .image_view(view.0)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                ]),
                DescriptorSetBinding::StorageImage(view) => image_infos.push(vec![
                    vk::DescriptorImageInfo::default()
                        .image_view(view.0)
                        .image_layout(vk::ImageLayout::GENERAL),
                ]),
                DescriptorSetBinding::SampledImageArray(views) => image_infos.push(
                    views
                        .iter()
                        .map(|v| {
                            vk::DescriptorImageInfo::default()
                                .image_view(v.0)
                                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        })
                        .collect(),
                ),
                DescriptorSetBinding::StorageImageArray(views) => image_infos.push(
                    views
                        .iter()
                        .map(|v| {
                            vk::DescriptorImageInfo::default()
                                .image_view(v.0)
                                .image_layout(vk::ImageLayout::GENERAL)
                        })
                        .collect(),
                ),
                DescriptorSetBinding::StorageBuffer(buffer) => {
                    buffer_infos.push([vk::DescriptorBufferInfo::default()
                        .buffer(buffer.raw)
                        .range(vk::WHOLE_SIZE)])
                }
                DescriptorSetBinding::DynamicUniform {
                    buffer,
                    range,
                    offset,
                }
                | DescriptorSetBinding::DynamicStorage {
                    buffer,
                    range,
                    offset,
                } => {
                    dynamic_offsets.push(offset);
                    buffer_infos.push([vk::DescriptorBufferInfo::default()
                        .buffer(buffer.raw)
                        .range(range)]);
                }
                DescriptorSetBinding::AccelerationStructure(accel) => {
                    accel_handles.push([accel.raw]);
                }
            }
            kinds.push((index, ty, *binding));
        }

        let mut accel_writes: Vec<vk::WriteDescriptorSetAccelerationStructureKHR<'_>> =
            accel_handles
                .iter()
                .map(|h| {
                    vk::WriteDescriptorSetAccelerationStructureKHR::default()
                        .acceleration_structures(h)
                })
                .collect();

        let mut writes = Vec::with_capacity(kinds.len());
        let (mut ii, mut bi) = (0, 0);
        let mut accel_iter = accel_writes.iter_mut();
        for (index, ty, binding) in kinds {
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(index)
                .dst_array_element(0)
                .descriptor_type(ty);
            let write = match binding {
                DescriptorSetBinding::SampledImage(_)
                | DescriptorSetBinding::StorageImage(_)
                | DescriptorSetBinding::SampledImageArray(_)
                | DescriptorSetBinding::StorageImageArray(_) => {
                    let w = write.image_info(&image_infos[ii]);
                    ii += 1;
                    w
                }
                DescriptorSetBinding::StorageBuffer(_)
                | DescriptorSetBinding::DynamicUniform { .. }
                | DescriptorSetBinding::DynamicStorage { .. } => {
                    let w = write.buffer_info(&buffer_infos[bi]);
                    bi += 1;
                    w
                }
                DescriptorSetBinding::AccelerationStructure(_) => {
                    let mut w = write.push_next(accel_iter.next().unwrap());
                    w.descriptor_count = 1;
                    w
                }
            };
            writes.push(write);
        }

        unsafe {
            device.raw.update_descriptor_sets(&writes, &[]);
            device.raw.cmd_bind_descriptor_sets(
                self.raw,
                pipeline.bind_point,
                pipeline.layout,
                set_index,
                &[set],
                &dynamic_offsets,
            );
        }
        Ok(())
    }

    /// Binds a descriptor set allocated elsewhere.
    pub fn bind_raw_descriptor_set(
        &mut self,
        pipeline: &PipelineCommon,
        set_index: u32,
        set: DescriptorSet,
        dynamic_offsets: &[u32],
    ) {
        if pipeline.set_layouts.len() <= set_index as usize {
            return;
        }
        unsafe {
            self.device.raw.cmd_bind_descriptor_sets(
                self.raw,
                pipeline.bind_point,
                pipeline.layout,
                set_index,
                &[set.0],
                dynamic_offsets,
            )
        };
    }
}
