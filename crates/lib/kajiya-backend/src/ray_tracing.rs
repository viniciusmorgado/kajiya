//! Acceleration structures, ray tracing pipelines and shader binding tables:
//! their descriptions and the Vulkan objects created from them.

use crate::command::CommandBuffer;
use crate::error::{BackendError, Result};
use crate::format::Format;
use crate::logical_device::Device;
use crate::pipeline::{
    PipelineCommon, create_set_layouts, create_shader_module, merge_stage_bindings,
};
use crate::release::Releasable;
use crate::{
    AccessType, Buffer, BufferDesc, BufferUsage, RayTracingPipelineDesc, ShaderStage, convert,
};
use ash::vk;
use glam::Affine3A;
use std::ffi::CString;
use std::sync::{Arc, Mutex};

/// One triangle range of a bottom-level acceleration structure.
#[derive(Clone, Copy, Debug)]
pub struct RayTracingGeometryPart {
    pub index_count: usize,
    /// Byte offset into the index buffer.
    pub index_offset: usize,
    /// Highest vertex index referenced by this part.
    pub max_vertex: u32,
}

/// Triangle geometry, addressed through buffer device addresses.
#[derive(Clone, Debug)]
pub struct RayTracingGeometryDesc {
    pub vertex_buffer_address: u64,
    pub index_buffer_address: u64,
    pub vertex_format: Format,
    pub vertex_stride: usize,
    pub parts: Vec<RayTracingGeometryPart>,
}

#[derive(Clone, Debug)]
pub struct RayTracingBottomAccelerationDesc {
    pub geometries: Vec<RayTracingGeometryDesc>,
}

/// Row-major 3x4 object-to-world transform of a TLAS instance.
pub type InstanceTransform = [f32; 12];

/// Number of shader table entries of each kind.
#[derive(Clone, Copy, Debug)]
pub struct RayTracingShaderTableDesc {
    pub raygen_entry_count: u32,
    pub hit_entry_count: u32,
    pub miss_entry_count: u32,
}

/// Size of the shared scratch buffer used for per-frame TLAS rebuilds.
pub const RT_TLAS_SCRATCH_BUFFER_SIZE: usize = 256 * 1024;

pub struct RayTracingAcceleration {
    pub(crate) raw: vk::AccelerationStructureKHR,
    backing_buffer: Buffer,
    device: Arc<Device>,
}

impl RayTracingAcceleration {
    pub fn device_address(&self) -> u64 {
        let info = vk::AccelerationStructureDeviceAddressInfoKHR::default()
            .acceleration_structure(self.raw);
        unsafe {
            self.device
                .ray_tracing
                .as_ref()
                .expect("acceleration structures require ray tracing")
                .acceleration_structure
                .get_acceleration_structure_device_address(&info)
        }
    }

    /// Size of the backing buffer, the most a rebuild can use.
    pub fn capacity(&self) -> usize {
        self.backing_buffer.desc.size
    }
}

impl Drop for RayTracingAcceleration {
    fn drop(&mut self) {
        self.device
            .release(Releasable::AccelerationStructure(self.raw));
    }
}

/// Scratch memory for acceleration structure builds, reused every frame.
#[derive(Clone)]
pub struct RayTracingAccelerationScratchBuffer {
    buffer: Arc<Mutex<Buffer>>,
}

/// One TLAS instance.
#[derive(Clone)]
pub struct RayTracingInstanceDesc {
    pub blas: Arc<RayTracingAcceleration>,
    pub transformation: Affine3A,
    /// Custom index the shaders read (`InstanceCustomIndexKHR`); the mesh
    /// index in the renderer.
    pub mesh_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GeometryInstance {
    transform: [f32; 12],
    instance_id_and_mask: u32,
    instance_sbt_offset_and_flags: u32,
    blas_address: u64,
}

impl GeometryInstance {
    fn new(desc: &RayTracingInstanceDesc) -> Self {
        let t = &desc.transformation;
        let transform = [
            t.x_axis.x,
            t.y_axis.x,
            t.z_axis.x,
            t.translation.x,
            t.x_axis.y,
            t.y_axis.y,
            t.z_axis.y,
            t.translation.y,
            t.x_axis.z,
            t.y_axis.z,
            t.z_axis.z,
            t.translation.z,
        ];
        let flags = vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE.as_raw();
        Self {
            transform,
            instance_id_and_mask: (desc.mesh_index & 0x00ff_ffff) | (0xff << 24),
            instance_sbt_offset_and_flags: flags << 24,
            blas_address: desc.blas.device_address(),
        }
    }
}

/// Shader binding table regions of a ray tracing pipeline.
pub struct RayTracingShaderTable {
    _buffers: Vec<Buffer>,
    pub(crate) raygen: vk::StridedDeviceAddressRegionKHR,
    pub(crate) miss: vk::StridedDeviceAddressRegionKHR,
    pub(crate) hit: vk::StridedDeviceAddressRegionKHR,
    pub(crate) callable: vk::StridedDeviceAddressRegionKHR,
}

pub struct RayTracingPipeline {
    pub common: PipelineCommon,
    pub(crate) sbt: RayTracingShaderTable,
}

impl Device {
    pub fn create_ray_tracing_acceleration_scratch_buffer(
        self: &Arc<Self>,
    ) -> Result<RayTracingAccelerationScratchBuffer> {
        let buffer = self.create_buffer(
            BufferDesc::new_gpu_only(
                RT_TLAS_SCRATCH_BUFFER_SIZE,
                BufferUsage::STORAGE | BufferUsage::DEVICE_ADDRESS,
            )
            .alignment(256),
            "acceleration structure scratch",
            None,
        )?;
        Ok(RayTracingAccelerationScratchBuffer {
            buffer: Arc::new(Mutex::new(buffer)),
        })
    }

    pub fn create_ray_tracing_bottom_acceleration(
        self: &Arc<Self>,
        desc: &RayTracingBottomAccelerationDesc,
    ) -> Result<RayTracingAcceleration> {
        self.ray_tracing_ext()?;
        let geometries: Vec<vk::AccelerationStructureGeometryKHR<'_>> = desc
            .geometries
            .iter()
            .map(|g| {
                let part = g.parts[0];
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR {
                        triangles: vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                            .vertex_data(vk::DeviceOrHostAddressConstKHR {
                                device_address: g.vertex_buffer_address,
                            })
                            .vertex_stride(g.vertex_stride as u64)
                            .max_vertex(part.max_vertex)
                            .vertex_format(convert::format(g.vertex_format))
                            .index_data(vk::DeviceOrHostAddressConstKHR {
                                device_address: g.index_buffer_address + part.index_offset as u64,
                            })
                            .index_type(vk::IndexType::UINT32),
                    })
                    .flags(vk::GeometryFlagsKHR::OPAQUE)
            })
            .collect();
        let primitive_counts: Vec<u32> = desc
            .geometries
            .iter()
            .map(|g| g.parts[0].index_count as u32 / 3)
            .collect();
        let ranges: Vec<_> = primitive_counts
            .iter()
            .map(|&c| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(c))
            .collect();
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometries);
        self.build_acceleration(
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            info,
            &ranges,
            &primitive_counts,
            0,
        )
    }

    /// Creates a TLAS large enough for `max_instances`, initially holding
    /// `instances`. Rebuild it each frame with
    /// [`CommandBuffer::rebuild_ray_tracing_top_acceleration`].
    pub fn create_ray_tracing_top_acceleration(
        self: &Arc<Self>,
        instances: &[RayTracingInstanceDesc],
        preallocate_bytes: usize,
    ) -> Result<RayTracingAcceleration> {
        self.ray_tracing_ext()?;
        let instance_data: Vec<GeometryInstance> =
            instances.iter().map(GeometryInstance::new).collect();
        let instance_bytes = as_bytes(&instance_data);
        let instance_buffer = self.create_buffer(
            BufferDesc::new_gpu_only(
                instance_bytes
                    .len()
                    .max(std::mem::size_of::<GeometryInstance>()),
                BufferUsage::DEVICE_ADDRESS | BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
            ),
            "TLAS instances",
            (!instance_bytes.is_empty()).then_some(instance_bytes),
        )?;
        let geometry = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default().data(
                    vk::DeviceOrHostAddressConstKHR {
                        device_address: instance_buffer.device_address(),
                    },
                ),
            })];
        let counts = [instances.len() as u32];
        let ranges = [vk::AccelerationStructureBuildRangeInfoKHR::default()
            .primitive_count(instances.len() as u32)];
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometry);
        self.build_acceleration(
            vk::AccelerationStructureTypeKHR::TOP_LEVEL,
            info,
            &ranges,
            &counts,
            preallocate_bytes,
        )
    }

    fn build_acceleration(
        self: &Arc<Self>,
        ty: vk::AccelerationStructureTypeKHR,
        mut info: vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
        ranges: &[vk::AccelerationStructureBuildRangeInfoKHR],
        max_primitive_counts: &[u32],
        preallocate_bytes: usize,
    ) -> Result<RayTracingAcceleration> {
        let rt = self.ray_tracing_ext()?;
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            rt.acceleration_structure
                .get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &info,
                    max_primitive_counts,
                    &mut sizes,
                )
        };
        let backing_size = preallocate_bytes.max(sizes.acceleration_structure_size as usize);
        let backing_buffer = self.create_buffer(
            BufferDesc::new_gpu_only(
                backing_size,
                BufferUsage::ACCELERATION_STRUCTURE_STORAGE | BufferUsage::DEVICE_ADDRESS,
            ),
            "acceleration structure",
            None,
        )?;
        let create_info = vk::AccelerationStructureCreateInfoKHR::default()
            .ty(ty)
            .buffer(backing_buffer.raw)
            .size(backing_size as u64);
        let raw = unsafe {
            rt.acceleration_structure
                .create_acceleration_structure(&create_info, None)?
        };
        let accel = RayTracingAcceleration {
            raw,
            backing_buffer,
            device: self.clone(),
        };

        let scratch = self.create_buffer(
            BufferDesc::new_gpu_only(
                (sizes.build_scratch_size as usize).max(1),
                BufferUsage::STORAGE | BufferUsage::DEVICE_ADDRESS,
            )
            .alignment(256),
            "acceleration structure build scratch",
            None,
        )?;
        info = info
            .dst_acceleration_structure(raw)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch.device_address(),
            });

        self.with_setup_cb(|cb| {
            unsafe {
                rt.acceleration_structure.cmd_build_acceleration_structures(
                    cb.raw,
                    std::slice::from_ref(&info),
                    &[ranges],
                )
            };
            cb.memory_barrier(
                &[AccessType::AccelerationStructureBuildWrite],
                &[AccessType::AccelerationStructureBuildRead],
            );
            Ok(())
        })?;
        Ok(accel)
    }

    pub fn create_ray_tracing_pipeline(
        self: &Arc<Self>,
        desc: &RayTracingPipelineDesc,
    ) -> Result<RayTracingPipeline> {
        self.profiling.events.pipeline_created();
        let rt = self.ray_tracing_ext()?;
        if desc.raygen.is_empty() || desc.miss.is_empty() {
            return Err(BackendError::InvalidPipeline(
                "a ray tracing pipeline needs at least one raygen and one miss shader".into(),
            ));
        }

        let groups_in_order: Vec<(&crate::ShaderSource, ShaderStage)> = desc
            .raygen
            .iter()
            .map(|s| (s, ShaderStage::RayGen))
            .chain(desc.miss.iter().map(|s| (s, ShaderStage::RayMiss)))
            .chain(
                desc.closest_hit
                    .iter()
                    .map(|s| (s, ShaderStage::RayClosestHit)),
            )
            .collect();

        let mut modules = Vec::with_capacity(groups_in_order.len());
        for (source, expected) in &groups_in_order {
            let info = self.shader_module_info(&source.entry)?;
            if info.stage != *expected {
                return Err(BackendError::InvalidPipeline(format!(
                    "{} is a {:?} shader, expected {:?}",
                    info.name, info.stage, expected
                )));
            }
            modules.push(info);
        }

        let reflected = merge_stage_bindings(&modules)?;
        let (set_layouts, set_bindings) = create_set_layouts(
            self,
            &reflected,
            vk::ShaderStageFlags::ALL,
            &desc.descriptor_set_opts,
        )?;
        let layout = self.pipeline_layout_for(&set_layouts)?;

        let entry_names: Vec<CString> = modules
            .iter()
            .map(|m| CString::new(m.entry_point).unwrap())
            .collect();
        let shader_modules = modules
            .iter()
            .map(|m| create_shader_module(self, m))
            .collect::<Result<Vec<_>>>()?;

        let stages: Vec<_> = modules
            .iter()
            .zip(&shader_modules)
            .zip(&entry_names)
            .map(|((m, module), name)| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(convert::shader_stage(m.stage))
                    .module(*module)
                    .name(name)
            })
            .collect();
        let groups: Vec<_> = modules
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let group = vk::RayTracingShaderGroupCreateInfoKHR::default()
                    .general_shader(vk::SHADER_UNUSED_KHR)
                    .closest_hit_shader(vk::SHADER_UNUSED_KHR)
                    .any_hit_shader(vk::SHADER_UNUSED_KHR)
                    .intersection_shader(vk::SHADER_UNUSED_KHR);
                match m.stage {
                    ShaderStage::RayClosestHit => group
                        .ty(vk::RayTracingShaderGroupTypeKHR::TRIANGLES_HIT_GROUP)
                        .closest_hit_shader(i as u32),
                    _ => group
                        .ty(vk::RayTracingShaderGroupTypeKHR::GENERAL)
                        .general_shader(i as u32),
                }
            })
            .collect();

        let create_info = vk::RayTracingPipelineCreateInfoKHR::default()
            .stages(&stages)
            .groups(&groups)
            .max_pipeline_ray_recursion_depth(desc.max_pipeline_ray_recursion_depth)
            .layout(layout);
        let result = unsafe {
            rt.pipeline.create_ray_tracing_pipelines(
                vk::DeferredOperationKHR::null(),
                vk::PipelineCache::null(),
                &[create_info],
                None,
            )
        };
        unsafe {
            for m in shader_modules {
                self.raw.destroy_shader_module(m, None);
            }
        }
        let pipeline = result.map_err(|(_, err)| err)?[0];

        let common = self.new_pipeline_common(
            pipeline,
            layout,
            vk::PipelineBindPoint::RAY_TRACING_KHR,
            set_layouts,
            set_bindings,
            vk::ShaderStageFlags::ALL,
        );
        let sbt = self.create_shader_table(
            &RayTracingShaderTableDesc {
                raygen_entry_count: desc.raygen.len() as u32,
                miss_entry_count: desc.miss.len() as u32,
                hit_entry_count: desc.closest_hit.len() as u32,
            },
            pipeline,
        )?;
        Ok(RayTracingPipeline { common, sbt })
    }

    fn create_shader_table(
        self: &Arc<Self>,
        desc: &RayTracingShaderTableDesc,
        pipeline: vk::Pipeline,
    ) -> Result<RayTracingShaderTable> {
        let rt = self.ray_tracing_ext()?;
        let props = &rt.pipeline_properties;
        let handle_size = props.shader_group_handle_size as usize;
        let stride = (handle_size).next_multiple_of(props.shader_group_handle_alignment as usize);
        let group_count =
            (desc.raygen_entry_count + desc.miss_entry_count + desc.hit_entry_count) as usize;
        let handles = unsafe {
            rt.pipeline.get_ray_tracing_shader_group_handles(
                pipeline,
                0,
                group_count as u32,
                group_count * handle_size,
            )?
        };

        let mut buffers = Vec::new();
        let mut table = |first: u32, count: u32| -> Result<vk::StridedDeviceAddressRegionKHR> {
            if count == 0 {
                return Ok(vk::StridedDeviceAddressRegionKHR::default());
            }
            let mut data = vec![0u8; count as usize * stride];
            for i in 0..count as usize {
                let src = (first as usize + i) * handle_size;
                data[i * stride..i * stride + handle_size]
                    .copy_from_slice(&handles[src..src + handle_size]);
            }
            let buffer = self.create_buffer(
                BufferDesc::new_gpu_only(
                    data.len(),
                    BufferUsage::DEVICE_ADDRESS | BufferUsage::SHADER_BINDING_TABLE,
                ),
                "shader binding table",
                Some(&data),
            )?;
            let region = vk::StridedDeviceAddressRegionKHR {
                device_address: buffer.device_address(),
                stride: stride as u64,
                size: data.len() as u64,
            };
            buffers.push(buffer);
            Ok(region)
        };

        // The raygen region's size must equal its stride.
        let mut raygen = table(0, desc.raygen_entry_count)?;
        raygen.size = raygen.stride;
        let miss = table(desc.raygen_entry_count, desc.miss_entry_count)?;
        let hit = table(
            desc.raygen_entry_count + desc.miss_entry_count,
            desc.hit_entry_count,
        )?;

        Ok(RayTracingShaderTable {
            _buffers: buffers,
            raygen,
            miss,
            hit,
            callable: vk::StridedDeviceAddressRegionKHR::default(),
        })
    }
}

impl CommandBuffer<'_> {
    pub fn bind_ray_tracing_pipeline(&mut self, pipeline: &RayTracingPipeline) {
        self.bind_pipeline(&pipeline.common);
    }

    pub fn trace_rays(&mut self, pipeline: &RayTracingPipeline, threads: [u32; 3]) {
        self.device.profiling.counters.trace_rays();
        let rt = self.device.ray_tracing.as_ref().expect("ray tracing");
        unsafe {
            rt.pipeline.cmd_trace_rays(
                self.raw,
                &pipeline.sbt.raygen,
                &pipeline.sbt.miss,
                &pipeline.sbt.hit,
                &pipeline.sbt.callable,
                threads[0],
                threads[1],
                threads[2],
            )
        };
    }

    /// Indirect trace; `args` holds a `VkTraceRaysIndirectCommandKHR` at `offset`.
    pub fn trace_rays_indirect(
        &mut self,
        pipeline: &RayTracingPipeline,
        args: &Buffer,
        offset: u64,
    ) {
        self.device.profiling.counters.trace_rays();
        let rt = self.device.ray_tracing.as_ref().expect("ray tracing");
        unsafe {
            rt.pipeline.cmd_trace_rays_indirect(
                self.raw,
                &pipeline.sbt.raygen,
                &pipeline.sbt.miss,
                &pipeline.sbt.hit,
                &pipeline.sbt.callable,
                args.device_address() + offset,
            )
        };
    }

    /// Writes the TLAS instance records for `instances` into the dynamic
    /// constants buffer and returns their device address.
    pub fn write_tlas_instances(
        dynamic_constants: &mut crate::dynamic_constants::DynamicConstants,
        instances: &[RayTracingInstanceDesc],
    ) -> u64 {
        let address = dynamic_constants.current_device_address();
        dynamic_constants.push_from_iter(instances.iter().map(GeometryInstance::new));
        address
    }

    /// Rebuilds `tlas` in place from instance records at `instance_address`.
    pub fn rebuild_ray_tracing_top_acceleration(
        &mut self,
        instance_address: u64,
        instance_count: usize,
        tlas: &RayTracingAcceleration,
        scratch: &RayTracingAccelerationScratchBuffer,
    ) -> Result<()> {
        let rt = self.device.ray_tracing_ext()?;
        let geometry = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default().data(
                    vk::DeviceOrHostAddressConstKHR {
                        device_address: instance_address,
                    },
                ),
            })];
        let counts = [instance_count as u32];
        let ranges = [vk::AccelerationStructureBuildRangeInfoKHR::default()
            .primitive_count(instance_count as u32)];
        let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometry);

        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            rt.acceleration_structure
                .get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &info,
                    &counts,
                    &mut sizes,
                )
        };
        if sizes.acceleration_structure_size as usize > tlas.capacity() {
            return Err(BackendError::ResourceAccess(format!(
                "TLAS needs {} bytes, but only {} were preallocated",
                sizes.acceleration_structure_size,
                tlas.capacity()
            )));
        }
        let scratch = scratch.buffer.lock().unwrap();
        if sizes.build_scratch_size as usize > scratch.desc.size {
            return Err(BackendError::ResourceAccess(format!(
                "TLAS rebuild needs {} bytes of scratch, {} available",
                sizes.build_scratch_size, scratch.desc.size
            )));
        }
        info = info
            .dst_acceleration_structure(tlas.raw)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch.device_address(),
            });
        unsafe {
            rt.acceleration_structure.cmd_build_acceleration_structures(
                self.raw,
                std::slice::from_ref(&info),
                &[&ranges],
            )
        };
        self.memory_barrier(
            &[AccessType::AccelerationStructureBuildWrite],
            &[AccessType::AccelerationStructureBuildRead],
        );
        Ok(())
    }
}

fn as_bytes<T: Copy>(items: &[T]) -> &[u8] {
    // SAFETY: plain `repr(C)` data; the slice covers exactly `items`.
    unsafe { std::slice::from_raw_parts(items.as_ptr().cast::<u8>(), std::mem::size_of_val(items)) }
}
