//! Per-frame ring buffer of shader constants.
//!
//! Passes push their constant blocks here; descriptor sets reference the
//! buffer with a dynamic offset. The buffer is split into
//! [`DYNAMIC_CONSTANTS_BUFFER_COUNT`] regions, one per frame in flight.

use crate::error::Result;
use crate::logical_device::Device;
use crate::{Buffer, BufferDesc, BufferUsage};
use std::mem::{align_of, size_of};
use std::sync::Arc;

pub const DYNAMIC_CONSTANTS_SIZE_BYTES: usize = 1024 * 1024 * 16;
pub const DYNAMIC_CONSTANTS_BUFFER_COUNT: usize = 2;
/// Largest constant block one dispatch may bind as a uniform buffer.
pub const MAX_DYNAMIC_CONSTANTS_BYTES_PER_DISPATCH: usize = 16384;
/// Every push starts at a multiple of this (>= minUniformBufferOffsetAlignment).
pub const DYNAMIC_CONSTANTS_ALIGNMENT: usize = 256;
/// Largest block bound as a dynamic storage buffer.
pub const MAX_DYNAMIC_CONSTANTS_STORAGE_BUFFER_BYTES: usize = 1024 * 1024;

pub struct DynamicConstants {
    pub buffer: Buffer,
    frame_offset_bytes: usize,
    frame_parity: usize,
}

impl DynamicConstants {
    pub fn new(device: &Arc<Device>) -> Result<Self> {
        let buffer = device.create_buffer(
            BufferDesc::new_cpu_to_gpu(
                DYNAMIC_CONSTANTS_SIZE_BYTES * DYNAMIC_CONSTANTS_BUFFER_COUNT,
                BufferUsage::UNIFORM
                    | BufferUsage::STORAGE
                    | BufferUsage::DEVICE_ADDRESS
                    | BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
            ),
            "dynamic constants",
            None,
        )?;
        Ok(Self {
            buffer,
            frame_offset_bytes: 0,
            frame_parity: 0,
        })
    }

    /// Switches to the next region. The caller must make sure the GPU is
    /// done with the frame that used it last (frames in flight <= regions).
    pub fn advance_frame(&mut self) {
        self.frame_parity = (self.frame_parity + 1) % DYNAMIC_CONSTANTS_BUFFER_COUNT;
        self.frame_offset_bytes = 0;
    }

    pub fn current_offset(&self) -> u32 {
        (self.frame_parity * DYNAMIC_CONSTANTS_SIZE_BYTES + self.frame_offset_bytes) as u32
    }

    pub fn current_device_address(&self) -> u64 {
        self.buffer.device_address() + self.current_offset() as u64
    }

    /// Copies `t` and returns its offset in the buffer.
    pub fn push<T: Copy>(&mut self, t: &T) -> u32 {
        self.push_bytes(as_bytes(t), align_of::<T>())
    }

    /// Copies raw bytes and returns their offset in the buffer.
    pub fn push_bytes(&mut self, bytes: &[u8], align: usize) -> u32 {
        assert!(DYNAMIC_CONSTANTS_ALIGNMENT.is_multiple_of(align.max(1)));
        assert!(
            self.frame_offset_bytes + bytes.len() < DYNAMIC_CONSTANTS_SIZE_BYTES,
            "dynamic constants buffer exhausted"
        );
        let offset = self.current_offset() as usize;
        self.buffer
            .mapped_slice_mut()
            .expect("dynamic constants are host visible")[offset..offset + bytes.len()]
            .copy_from_slice(bytes);
        self.frame_offset_bytes += bytes.len().next_multiple_of(DYNAMIC_CONSTANTS_ALIGNMENT);
        offset as u32
    }

    /// Copies every item of `iter` tightly packed (by `T`'s alignment) and
    /// returns the offset of the first.
    pub fn push_from_iter<T: Copy, I: Iterator<Item = T>>(&mut self, iter: I) -> u32 {
        let t_size = size_of::<T>();
        let t_align = align_of::<T>();
        assert!(DYNAMIC_CONSTANTS_ALIGNMENT.is_multiple_of(t_align));

        let start = self.current_offset() as usize;
        let mut dst = start;
        {
            let mapped = self
                .buffer
                .mapped_slice_mut()
                .expect("dynamic constants are host visible");
            for t in iter {
                assert!(
                    dst + t_size - start + self.frame_offset_bytes < DYNAMIC_CONSTANTS_SIZE_BYTES,
                    "dynamic constants buffer exhausted"
                );
                mapped[dst..dst + t_size].copy_from_slice(as_bytes(&t));
                dst = (dst + t_size).next_multiple_of(t_align);
            }
        }
        self.frame_offset_bytes =
            (self.frame_offset_bytes + (dst - start)).next_multiple_of(DYNAMIC_CONSTANTS_ALIGNMENT);
        start as u32
    }
}

fn as_bytes<T: Copy>(t: &T) -> &[u8] {
    // SAFETY: `T: Copy` values are plain data; the slice covers exactly `t`.
    // Padding bytes may be uninitialized, which the GPU never interprets.
    unsafe { std::slice::from_raw_parts((t as *const T).cast::<u8>(), size_of::<T>()) }
}
