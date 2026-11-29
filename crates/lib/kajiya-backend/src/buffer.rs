//! Buffers: their descriptions and the GPU buffers created from them.

use crate::error::{BackendError, Result};
use crate::logical_device::Device;
use crate::release::Releasable;
use crate::{CommandBuffer, convert};
use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme};
use std::sync::Arc;

/// Where a resource's memory lives.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum MemoryLocation {
    /// Device local, not visible to the CPU.
    GpuOnly,
    /// CPU writes, GPU reads (uploads, per-frame constants).
    CpuToGpu,
    /// GPU writes, CPU reads (readbacks).
    GpuToCpu,
}

/// How a buffer is used. A small bit set; combine with `|`.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub struct BufferUsage(pub u32);

impl BufferUsage {
    pub const TRANSFER_SRC: Self = Self(1 << 0);
    pub const TRANSFER_DST: Self = Self(1 << 1);
    pub const UNIFORM: Self = Self(1 << 2);
    pub const STORAGE: Self = Self(1 << 3);
    pub const INDEX: Self = Self(1 << 4);
    pub const VERTEX: Self = Self(1 << 5);
    pub const INDIRECT: Self = Self(1 << 6);
    pub const DEVICE_ADDRESS: Self = Self(1 << 7);
    pub const ACCELERATION_STRUCTURE_STORAGE: Self = Self(1 << 8);
    pub const ACCELERATION_STRUCTURE_BUILD_INPUT: Self = Self(1 << 9);
    pub const SHADER_BINDING_TABLE: Self = Self(1 << 10);
    pub const UNIFORM_TEXEL: Self = Self(1 << 11);
    pub const STORAGE_TEXEL: Self = Self(1 << 12);

    pub const fn empty() -> Self {
        Self(0)
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl core::ops::BitOr for BufferUsage {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl core::ops::BitOrAssign for BufferUsage {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct BufferDesc {
    pub size: usize,
    pub usage: BufferUsage,
    pub memory_location: MemoryLocation,
    /// Extra alignment of the allocation, on top of what the API requires.
    pub alignment: Option<u64>,
}

impl BufferDesc {
    pub fn new_gpu_only(size: usize, usage: BufferUsage) -> Self {
        Self {
            size,
            usage,
            memory_location: MemoryLocation::GpuOnly,
            alignment: None,
        }
    }

    pub fn new_cpu_to_gpu(size: usize, usage: BufferUsage) -> Self {
        Self {
            size,
            usage,
            memory_location: MemoryLocation::CpuToGpu,
            alignment: None,
        }
    }

    pub fn new_gpu_to_cpu(size: usize, usage: BufferUsage) -> Self {
        Self {
            size,
            usage,
            memory_location: MemoryLocation::GpuToCpu,
            alignment: None,
        }
    }

    pub fn alignment(mut self, alignment: u64) -> Self {
        self.alignment = Some(alignment);
        self
    }
}

/// A GPU buffer. Destruction is deferred until the GPU is done with it.
pub struct Buffer {
    pub(crate) raw: vk::Buffer,
    pub desc: BufferDesc,
    allocation: Option<Allocation>,
    device: Arc<Device>,
}

impl Buffer {
    /// GPU virtual address (requires [`BufferUsage::DEVICE_ADDRESS`]).
    pub fn device_address(&self) -> u64 {
        unsafe {
            self.device
                .raw
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(self.raw))
        }
    }

    /// CPU view of host-visible memory.
    pub fn mapped_slice(&self) -> Option<&[u8]> {
        self.allocation.as_ref()?.mapped_slice()
    }

    /// Mutable CPU view of host-visible memory.
    pub fn mapped_slice_mut(&mut self) -> Option<&mut [u8]> {
        self.allocation.as_mut()?.mapped_slice_mut()
    }

    pub fn size(&self) -> usize {
        self.desc.size
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(allocation) = self.allocation.take() {
            self.device
                .release(Releasable::Buffer(self.raw, allocation));
        }
    }
}

impl Device {
    pub fn create_buffer(
        self: &Arc<Self>,
        mut desc: BufferDesc,
        name: &str,
        initial_data: Option<&[u8]>,
    ) -> Result<Buffer> {
        if initial_data.is_some() {
            desc.usage |= BufferUsage::TRANSFER_DST;
        }
        let buffer = self.create_buffer_raw(desc, name)?;

        if let Some(initial_data) = initial_data {
            assert!(
                initial_data.len() <= desc.size,
                "initial data larger than buffer"
            );
            let mut staging = self.create_buffer_raw(
                BufferDesc::new_cpu_to_gpu(initial_data.len().max(1), BufferUsage::TRANSFER_SRC),
                &format!("{name} (staging)"),
            )?;
            staging
                .mapped_slice_mut()
                .expect("staging buffers are host visible")[..initial_data.len()]
                .copy_from_slice(initial_data);
            self.with_setup_cb(|cb| {
                cb.copy_buffer(&staging, &buffer, 0, 0, initial_data.len() as u64);
                Ok(())
            })?;
        }

        Ok(buffer)
    }

    fn create_buffer_raw(self: &Arc<Self>, desc: BufferDesc, name: &str) -> Result<Buffer> {
        self.profiling.events.buffer_created();
        let mut usage = convert::buffer_usage(desc.usage);
        // Every buffer can be addressed; the renderer relies on it widely.
        if desc.memory_location == MemoryLocation::GpuOnly
            || desc.usage.contains(BufferUsage::DEVICE_ADDRESS)
        {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        let info = vk::BufferCreateInfo::default()
            .size(desc.size.max(1) as u64)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let raw = unsafe { self.raw.create_buffer(&info, None)? };

        let mut requirements = unsafe { self.raw.get_buffer_memory_requirements(raw) };
        if let Some(alignment) = desc.alignment {
            requirements.alignment = requirements.alignment.max(alignment);
        }
        if desc.usage.contains(BufferUsage::SHADER_BINDING_TABLE) {
            let base_alignment = self
                .ray_tracing
                .as_ref()
                .map(|rt| rt.pipeline_properties.shader_group_base_alignment as u64)
                .unwrap_or(64);
            requirements.alignment = requirements.alignment.max(base_alignment);
        }

        let allocation = self
            .allocator
            .lock()
            .unwrap()
            .allocate(&AllocationCreateDesc {
                name,
                requirements,
                location: convert::memory_location(desc.memory_location),
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|inner| {
                unsafe { self.raw.destroy_buffer(raw, None) };
                BackendError::Allocation {
                    inner,
                    name: name.to_owned(),
                }
            })?;

        unsafe {
            self.raw
                .bind_buffer_memory(raw, allocation.memory(), allocation.offset())?
        };
        self.set_name(raw, name);

        Ok(Buffer {
            raw,
            desc,
            allocation: Some(allocation),
            device: self.clone(),
        })
    }
}

impl CommandBuffer<'_> {
    pub fn copy_buffer(
        &mut self,
        src: &Buffer,
        dst: &Buffer,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    ) {
        let region = vk::BufferCopy::default()
            .src_offset(src_offset)
            .dst_offset(dst_offset)
            .size(size);
        unsafe {
            self.device
                .raw
                .cmd_copy_buffer(self.raw, src.raw, dst.raw, &[region])
        };
    }

    /// Fills `size` bytes of `dst` at `offset` with the 32-bit word `data`.
    pub fn fill_buffer(&mut self, dst: &Buffer, offset: u64, size: u64, data: u32) {
        unsafe {
            self.device
                .raw
                .cmd_fill_buffer(self.raw, dst.raw, offset, size, data)
        };
    }
}
