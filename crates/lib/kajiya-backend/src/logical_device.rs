//! Logical device: queue, memory allocator, samplers, submission and the
//! timeline semaphore that drives deferred destruction, plus the device
//! capabilities and the initial data of images.

use crate::command::CommandBuffer;
use crate::error::{BackendError, Result};
use crate::instance::Instance;
use crate::physical_device::{PhysicalDevice, QueueFamily, enumerate_physical_devices};
use crate::profiler::{GpuProfiler, Profiling};
use crate::release::{Releasable, ReleaseQueue};
use crate::{SamplerDesc, ShaderLibrary, convert, error};
use ash::vk;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use std::collections::HashMap;
use std::ffi::CStr;
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex};

/// Timestamp query slots: at least the frames in flight of the render graph.
const PROFILER_SLOTS: usize = 4;

/// Optional features a device may expose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceCapabilities {
    /// Hardware ray tracing (acceleration structures + ray tracing pipelines).
    pub ray_tracing: bool,
    /// Inline ray queries from any shader stage.
    pub ray_query: bool,
    /// Largest image dimension supported for 2D images.
    pub max_image_dimension_2d: u32,
    /// Largest unbounded descriptor array the bindless set may use.
    pub max_bindless_descriptors: u32,
    /// Largest range of a storage buffer binding, in bytes.
    pub max_storage_buffer_range: u32,
}

/// Initial data of one mip level of an image.
pub struct ImageSubResourceData<'a> {
    pub data: &'a [u8],
    pub row_pitch: usize,
    pub slice_pitch: usize,
}

/// Descriptors reserved below the bindless maximum, so bindless and regular
/// bindings of one stage never overflow the device limit together.
pub const RESERVED_DESCRIPTOR_COUNT: u32 = 32;

pub struct Queue {
    pub(crate) raw: vk::Queue,
    pub(crate) family: QueueFamily,
}

/// Ray tracing entry points and properties, present when the device
/// supports hardware ray tracing.
pub struct RayTracingExt {
    pub(crate) acceleration_structure: ash::khr::acceleration_structure::Device,
    pub(crate) pipeline: ash::khr::ray_tracing_pipeline::Device,
    pub(crate) pipeline_properties: vk::PhysicalDeviceRayTracingPipelinePropertiesKHR<'static>,
}

/// How to create a [`Device`].
pub struct DeviceDesc {
    pub instance: Arc<Instance>,
    /// Index into the list of Vulkan 1.3 devices; `None` picks the best one.
    pub device_index: Option<usize>,
    /// Compiled shaders pipelines are created from.
    pub shader_library: ShaderLibrary,
    /// Refuse devices without hardware ray tracing.
    pub require_ray_tracing: bool,
}

struct PooledCommandBuffer {
    pool: vk::CommandPool,
    raw: vk::CommandBuffer,
    /// Timeline value of the last submission that used it.
    last_submission: u64,
}

pub struct Device {
    pub(crate) raw: ash::Device,
    pub(crate) pdevice: Arc<PhysicalDevice>,
    /// Keeps the instance alive until the device is destroyed.
    pub(crate) instance: Arc<Instance>,
    pub(crate) queue: Queue,
    /// Dropped by hand before the device is destroyed.
    pub(crate) allocator: ManuallyDrop<Mutex<Allocator>>,
    pub(crate) samplers: HashMap<SamplerDesc, vk::Sampler>,
    pub(crate) release_queue: ReleaseQueue,
    pub(crate) swapchain_ext: Option<ash::khr::swapchain::Device>,
    pub(crate) ray_tracing: Option<RayTracingExt>,
    pub(crate) debug_utils: Option<ash::ext::debug_utils::Device>,
    pub(crate) shader_library: ShaderLibrary,
    timeline: vk::Semaphore,
    pub(crate) profiling: Profiling,
    command_buffers: Mutex<Vec<PooledCommandBuffer>>,
    queue_lock: Mutex<()>,
    capabilities: DeviceCapabilities,
}

impl Device {
    pub fn new(desc: DeviceDesc) -> Result<Arc<Self>> {
        let mut candidates = enumerate_physical_devices(&desc.instance)?;
        for pd in &candidates {
            log::info!("Vulkan 1.3 device: {pd:?}");
        }
        if desc.require_ray_tracing {
            candidates.retain(supports_ray_tracing);
        }
        let pdevice = match desc.device_index {
            Some(i) if i < candidates.len() => candidates.swap_remove(i),
            Some(i) => {
                return Err(BackendError::NoSuitableDevice(format!(
                    "device index {i} out of range ({} devices)",
                    candidates.len()
                )));
            }
            None => {
                // Stable: on equal scores keep the enumeration order.
                let best = candidates
                    .iter()
                    .enumerate()
                    .max_by_key(|(i, pd)| (pd.score(), usize::MAX - i))
                    .map(|(i, _)| i)
                    .ok_or_else(|| {
                        BackendError::NoSuitableDevice("no Vulkan 1.3 device found".into())
                    })?;
                candidates.swap_remove(best)
            }
        };
        log::info!("Selected device: {pdevice:?}");
        Self::create(Arc::new(pdevice), desc.instance, desc.shader_library)
    }

    fn create(
        pdevice: Arc<PhysicalDevice>,
        instance: Arc<Instance>,
        shader_library: ShaderLibrary,
    ) -> Result<Arc<Self>> {
        let supported = device_extensions(&pdevice)?;
        let has = |name: &CStr| supported.iter().any(|s| s.as_c_str() == name);

        let mut extensions: Vec<&CStr> = Vec::new();
        if instance.presentation {
            if !has(ash::khr::swapchain::NAME) {
                return Err(BackendError::NoSuitableDevice(
                    "VK_KHR_swapchain is not supported".into(),
                ));
            }
            extensions.push(ash::khr::swapchain::NAME);
        }
        if has(ash::khr::portability_subset::NAME) {
            extensions.push(ash::khr::portability_subset::NAME);
        }

        let ray_tracing_extensions = [
            ash::khr::deferred_host_operations::NAME,
            ash::khr::acceleration_structure::NAME,
            ash::khr::ray_tracing_pipeline::NAME,
        ];
        let ray_tracing = ray_tracing_extensions.iter().all(|e| has(e));
        let ray_query = ray_tracing && has(ash::khr::ray_query::NAME);
        if ray_tracing {
            extensions.extend_from_slice(&ray_tracing_extensions);
            if ray_query {
                extensions.push(ash::khr::ray_query::NAME);
            }
            log::info!("Hardware ray tracing is available (ray query: {ray_query})");
        } else {
            log::info!("Hardware ray tracing is not available on this device");
        }

        // Query what the device supports.
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut accel_f = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut rt_f = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
        let mut rq_f = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        {
            let mut features2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13);
            if ray_tracing {
                features2 = features2.push_next(&mut accel_f).push_next(&mut rt_f);
            }
            if ray_query {
                features2 = features2.push_next(&mut rq_f);
            }
            unsafe {
                instance
                    .raw
                    .get_physical_device_features2(pdevice.raw, &mut features2)
            };
            let core = features2.features;
            check_required(&[
                ("dynamicRendering", f13.dynamic_rendering),
                ("synchronization2", f13.synchronization2),
                ("timelineSemaphore", f12.timeline_semaphore),
                ("bufferDeviceAddress", f12.buffer_device_address),
                ("descriptorIndexing", f12.descriptor_indexing),
                ("runtimeDescriptorArray", f12.runtime_descriptor_array),
                (
                    "descriptorBindingPartiallyBound",
                    f12.descriptor_binding_partially_bound,
                ),
                (
                    "descriptorBindingVariableDescriptorCount",
                    f12.descriptor_binding_variable_descriptor_count,
                ),
                (
                    "descriptorBindingSampledImageUpdateAfterBind",
                    f12.descriptor_binding_sampled_image_update_after_bind,
                ),
                (
                    "descriptorBindingUpdateUnusedWhilePending",
                    f12.descriptor_binding_update_unused_while_pending,
                ),
                (
                    "shaderSampledImageArrayNonUniformIndexing",
                    f12.shader_sampled_image_array_non_uniform_indexing,
                ),
                ("scalarBlockLayout", f12.scalar_block_layout),
                ("shaderInt8", f12.shader_int8),
                ("vulkanMemoryModel", f12.vulkan_memory_model),
                (
                    "shaderStorageImageWriteWithoutFormat",
                    core.shader_storage_image_write_without_format,
                ),
                (
                    "shaderStorageImageReadWithoutFormat",
                    core.shader_storage_image_read_without_format,
                ),
            ])?;
        }

        // Enable exactly what the renderer uses.
        let core_features = vk::PhysicalDeviceFeatures::default()
            .shader_storage_image_write_without_format(true)
            .shader_storage_image_read_without_format(true)
            .sampler_anisotropy(true)
            .image_cube_array(true)
            .independent_blend(true)
            .fragment_stores_and_atomics(true)
            .shader_int16(true)
            .shader_int64(true);
        let mut e11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(f11.storage_buffer16_bit_access == vk::TRUE)
            .shader_draw_parameters(f11.shader_draw_parameters == vk::TRUE);
        let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .buffer_device_address(true)
            .descriptor_indexing(true)
            .runtime_descriptor_array(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_variable_descriptor_count(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .descriptor_binding_update_unused_while_pending(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .shader_storage_image_array_non_uniform_indexing(
                f12.shader_storage_image_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_storage_buffer_array_non_uniform_indexing(
                f12.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE,
            )
            .scalar_block_layout(true)
            .shader_int8(true)
            .shader_float16(f12.shader_float16 == vk::TRUE)
            .storage_buffer8_bit_access(f12.storage_buffer8_bit_access == vk::TRUE)
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(f12.vulkan_memory_model_device_scope == vk::TRUE);
        let mut e13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .maintenance4(f13.maintenance4 == vk::TRUE);
        let mut e_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(true)
            .descriptor_binding_acceleration_structure_update_after_bind(
                accel_f.descriptor_binding_acceleration_structure_update_after_bind == vk::TRUE,
            );
        let mut e_rt = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default()
            .ray_tracing_pipeline(true)
            .ray_tracing_pipeline_trace_rays_indirect(
                rt_f.ray_tracing_pipeline_trace_rays_indirect == vk::TRUE,
            );
        let mut e_rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);

        let queue_family = pdevice
            .queue_families
            .iter()
            .find(|qf| {
                qf.properties
                    .queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .copied()
            .ok_or_else(|| BackendError::NoSuitableDevice("no graphics queue".into()))?;

        let priorities = [1.0];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family.index)
            .queue_priorities(&priorities)];
        let extension_ptrs: Vec<*const i8> = extensions.iter().map(|e| e.as_ptr()).collect();

        let mut create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&extension_ptrs)
            .enabled_features(&core_features)
            .push_next(&mut e11)
            .push_next(&mut e12)
            .push_next(&mut e13);
        if ray_tracing {
            create_info = create_info.push_next(&mut e_accel).push_next(&mut e_rt);
        }
        if ray_query {
            create_info = create_info.push_next(&mut e_rq);
        }

        let raw = unsafe {
            instance
                .raw
                .create_device(pdevice.raw, &create_info, None)?
        };
        log::info!("Created the Vulkan device");

        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.raw.clone(),
            device: raw.clone(),
            physical_device: pdevice.raw,
            debug_settings: Default::default(),
            buffer_device_address: true,
            allocation_sizes: Default::default(),
        })
        .map_err(|inner| BackendError::Allocation {
            inner,
            name: "allocator".into(),
        })?;

        let queue = Queue {
            raw: unsafe { raw.get_device_queue(queue_family.index, 0) },
            family: queue_family,
        };

        let samplers = create_samplers(&raw)?;

        let mut timeline_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let timeline = unsafe {
            raw.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut timeline_type),
                None,
            )?
        };

        let swapchain_ext = instance
            .presentation
            .then(|| ash::khr::swapchain::Device::new(&instance.raw, &raw));

        let ray_tracing_ext = if ray_tracing {
            let mut pipeline_properties =
                vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
            {
                let mut props2 =
                    vk::PhysicalDeviceProperties2::default().push_next(&mut pipeline_properties);
                unsafe {
                    instance
                        .raw
                        .get_physical_device_properties2(pdevice.raw, &mut props2)
                };
            }
            // The struct no longer borrows anything after the query.
            pipeline_properties.p_next = std::ptr::null_mut();
            Some(RayTracingExt {
                acceleration_structure: ash::khr::acceleration_structure::Device::new(
                    &instance.raw,
                    &raw,
                ),
                pipeline: ash::khr::ray_tracing_pipeline::Device::new(&instance.raw, &raw),
                pipeline_properties,
            })
        } else {
            None
        };

        let debug_utils = instance
            .debug_utils
            .as_ref()
            .map(|_| ash::ext::debug_utils::Device::new(&instance.raw, &raw));

        let limits = pdevice.properties.limits;
        let capabilities = DeviceCapabilities {
            ray_tracing,
            ray_query,
            max_image_dimension_2d: limits.max_image_dimension2_d,
            max_storage_buffer_range: limits.max_storage_buffer_range,
            max_bindless_descriptors: (512 * 1024)
                .min(limits.max_per_stage_descriptor_sampled_images - RESERVED_DESCRIPTOR_COUNT),
        };

        let profiling = Profiling {
            counters: Default::default(),
            events: Default::default(),
            gpu: GpuProfiler::new(
                &raw,
                &limits,
                queue.family.properties.timestamp_valid_bits,
                PROFILER_SLOTS,
            )
            .map(Mutex::new),
        };

        Ok(Arc::new(Self {
            raw,
            pdevice,
            instance,
            queue,
            allocator: ManuallyDrop::new(Mutex::new(allocator)),
            samplers,
            release_queue: ReleaseQueue::new(),
            swapchain_ext,
            ray_tracing: ray_tracing_ext,
            debug_utils,
            shader_library,
            timeline,
            command_buffers: Mutex::new(Vec::new()),
            queue_lock: Mutex::new(()),
            capabilities,
            profiling,
        }))
    }

    pub fn capabilities(&self) -> DeviceCapabilities {
        self.capabilities
    }

    pub fn ray_tracing_enabled(&self) -> bool {
        self.capabilities.ray_tracing
    }

    /// The instance the device was created from.
    pub fn instance(&self) -> &Arc<Instance> {
        &self.instance
    }

    pub fn physical_device(&self) -> &PhysicalDevice {
        &self.pdevice
    }

    pub fn shader_library(&self) -> &ShaderLibrary {
        &self.shader_library
    }

    pub(crate) fn sampler(&self, desc: SamplerDesc) -> vk::Sampler {
        self.samplers[&desc]
    }

    pub(crate) fn release(&self, item: Releasable) {
        self.release_queue.release(item);
    }

    pub(crate) fn ray_tracing_ext(&self) -> Result<&RayTracingExt> {
        self.ray_tracing
            .as_ref()
            .ok_or(BackendError::RayTracingUnsupported)
    }

    /// Timeline value the GPU has finished.
    pub fn completed_submission(&self) -> Result<u64> {
        Ok(unsafe { self.raw.get_semaphore_counter_value(self.timeline)? })
    }

    /// Blocks until the GPU has finished submission `value`.
    pub fn wait_for_submission(&self, value: u64) -> Result<()> {
        let semaphores = [self.timeline];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        unsafe { self.raw.wait_semaphores(&info, u64::MAX)? };
        Ok(())
    }

    /// Destroys released resources the GPU is done with. Call once per frame.
    pub fn retire(&self) -> Result<()> {
        let completed = self.completed_submission()?;
        self.release_queue.collect(
            completed,
            &self.raw,
            &self.allocator,
            self.ray_tracing
                .as_ref()
                .map(|rt| &rt.acceleration_structure),
        );
        Ok(())
    }

    /// A command buffer in the recording state, recycled from earlier frames
    /// when the GPU is done with it.
    pub fn begin_command_buffer(&self) -> Result<CommandBuffer<'_>> {
        let completed = self.completed_submission()?;
        let recycled = {
            let mut pool = self.command_buffers.lock().unwrap();
            pool.iter()
                .position(|cb| cb.last_submission <= completed)
                .map(|i| pool.swap_remove(i))
        };
        let pooled = match recycled {
            Some(cb) => {
                unsafe {
                    self.raw
                        .reset_command_pool(cb.pool, vk::CommandPoolResetFlags::empty())?
                };
                cb
            }
            None => {
                let pool = unsafe {
                    self.raw.create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                            .queue_family_index(self.queue.family.index),
                        None,
                    )?
                };
                let raw = unsafe {
                    self.raw.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(1),
                    )?[0]
                };
                PooledCommandBuffer {
                    pool,
                    raw,
                    last_submission: 0,
                }
            }
        };
        unsafe {
            self.raw.begin_command_buffer(
                pooled.raw,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?
        };
        Ok(CommandBuffer::new(self, pooled.pool, pooled.raw))
    }

    /// Ends and submits `cb`. Waits on the given binary semaphores (e.g.
    /// swapchain acquisition), signals the given binary semaphores (e.g.
    /// "ready to present"), and returns the timeline value the submission
    /// signals.
    pub fn submit(
        &self,
        cb: CommandBuffer<'_>,
        wait: &[(vk::Semaphore, vk::PipelineStageFlags2)],
        signal: &[vk::Semaphore],
    ) -> Result<u64> {
        let (pool, raw) = cb.finish()?;

        let _queue = self.queue_lock.lock().unwrap();
        let value = self.release_queue.begin_submission();

        let wait_infos: Vec<_> = wait
            .iter()
            .map(|&(semaphore, stage)| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(semaphore)
                    .stage_mask(stage)
            })
            .collect();
        let mut signal_infos: Vec<_> = signal
            .iter()
            .map(|&semaphore| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(semaphore)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            })
            .collect();
        signal_infos.push(
            vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        );
        let cb_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(raw)];
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .command_buffer_infos(&cb_infos)
            .signal_semaphore_infos(&signal_infos);

        unsafe {
            self.raw
                .queue_submit2(self.queue.raw, &[submit], vk::Fence::null())?
        };

        self.command_buffers
            .lock()
            .unwrap()
            .push(PooledCommandBuffer {
                pool,
                raw,
                last_submission: value,
            });
        Ok(value)
    }

    /// Records commands with `record`, submits them and waits for the GPU.
    /// For uploads and other setup work outside the frame loop.
    pub fn with_setup_cb<R>(
        &self,
        record: impl FnOnce(&mut CommandBuffer<'_>) -> Result<R>,
    ) -> Result<R> {
        let mut cb = self.begin_command_buffer()?;
        let result = record(&mut cb)?;
        let value = self.submit(cb, &[], &[])?;
        let wait_start = std::time::Instant::now();
        self.wait_for_submission(value)?;
        self.profiling.events.setup_submit(wait_start.elapsed());
        Ok(result)
    }

    pub(crate) fn queue_present(&self, info: &vk::PresentInfoKHR<'_>) -> vk::Result {
        let Some(swapchain_ext) = &self.swapchain_ext else {
            return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
        };
        let _queue = self.queue_lock.lock().unwrap();
        match unsafe { swapchain_ext.queue_present(self.queue.raw, info) } {
            Ok(false) => vk::Result::SUCCESS,
            Ok(true) => vk::Result::SUBOPTIMAL_KHR,
            Err(err) => err,
        }
    }

    pub fn wait_idle(&self) -> Result<()> {
        self.profiling.events.wait_idle();
        let _queue = self.queue_lock.lock().unwrap();
        unsafe { self.raw.device_wait_idle()? };
        Ok(())
    }

    /// Attaches a debug name to an API object (visible in RenderDoc and in
    /// validation messages).
    pub(crate) fn set_name<H: vk::Handle>(&self, handle: H, name: &str) {
        let Some(debug_utils) = &self.debug_utils else {
            return;
        };
        let Ok(name) = std::ffi::CString::new(name) else {
            return;
        };
        let info = vk::DebugUtilsObjectNameInfoEXT::default()
            .object_handle(handle)
            .object_name(&name);
        unsafe {
            let _ = debug_utils.set_debug_utils_object_name(&info);
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            let _ = self.raw.device_wait_idle();
        }
        self.release_queue.collect_all(
            &self.raw,
            &self.allocator,
            self.ray_tracing
                .as_ref()
                .map(|rt| &rt.acceleration_structure),
        );
        unsafe {
            for cb in self.command_buffers.get_mut().unwrap().drain(..) {
                self.raw.destroy_command_pool(cb.pool, None);
            }
            for (_, sampler) in self.samplers.drain() {
                self.raw.destroy_sampler(sampler, None);
            }
            self.raw.destroy_semaphore(self.timeline, None);
            if let Some(gpu) = self.profiling.gpu.as_mut() {
                gpu.get_mut().unwrap().destroy(&self.raw);
            }
        }
        // The allocator frees its memory blocks; it must go before the device.
        unsafe { ManuallyDrop::drop(&mut self.allocator) };
        unsafe { self.raw.destroy_device(None) };
    }
}

fn check_required(features: &[(&str, vk::Bool32)]) -> Result<()> {
    let missing: Vec<&str> = features
        .iter()
        .filter(|(_, v)| *v != vk::TRUE)
        .map(|(name, _)| *name)
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(BackendError::NoSuitableDevice(format!(
            "missing features: {}",
            missing.join(", ")
        )))
    }
}

fn device_extensions(pdevice: &PhysicalDevice) -> Result<Vec<std::ffi::CString>> {
    let props = unsafe {
        pdevice
            .instance
            .raw
            .enumerate_device_extension_properties(pdevice.raw)?
    };
    Ok(props
        .iter()
        .filter_map(|p| p.extension_name_as_c_str().ok().map(|n| n.to_owned()))
        .collect())
}

fn supports_ray_tracing(pdevice: &PhysicalDevice) -> bool {
    device_extensions(pdevice)
        .map(|exts| {
            [
                ash::khr::acceleration_structure::NAME,
                ash::khr::ray_tracing_pipeline::NAME,
            ]
            .iter()
            .all(|n| exts.iter().any(|e| e.as_c_str() == *n))
        })
        .unwrap_or(false)
}

fn create_samplers(device: &ash::Device) -> error::Result<HashMap<SamplerDesc, vk::Sampler>> {
    let mut result = HashMap::new();
    for desc in SamplerDesc::all() {
        let filter = convert::filter(desc.texel_filter);
        let address = convert::address_mode(desc.address_mode);
        let anisotropy = desc.texel_filter == crate::Filter::Linear;
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(filter)
            .min_filter(filter)
            .mipmap_mode(convert::mipmap_mode(desc.mipmap_mode))
            .address_mode_u(address)
            .address_mode_v(address)
            .address_mode_w(address)
            .max_lod(vk::LOD_CLAMP_NONE)
            .anisotropy_enable(anisotropy)
            .max_anisotropy(16.0)
            .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
        let sampler = unsafe { device.create_sampler(&info, None)? };
        result.insert(desc, sampler);
    }
    Ok(result)
}
