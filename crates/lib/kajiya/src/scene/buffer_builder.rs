//! Packs several arrays into one byte blob, each aligned to its element
//! type, and uploads the blob into a GPU buffer through a staging buffer.
//!
//! Derived from kajiya's `buffer_builder.rs` (Embark Studios, MIT OR
//! Apache-2.0): the data is copied into one `Vec<u8>` up front (no unsafe
//! byte views), and the staging buffer is created per upload and released
//! afterwards.

use crate::error::RendererError;
use kajiya_backend::{AccessType, Buffer, BufferDesc, BufferUsage, Device};
use std::sync::Arc;

/// Largest staging buffer an upload uses; bigger blobs go in chunks.
const STAGING_BYTES: usize = 16 * 1024 * 1024;

#[derive(Default)]
pub struct BufferBuilder {
    bytes: Vec<u8>,
}

impl BufferBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends `data` aligned to `align_of::<T>()`; returns its byte offset.
    pub fn append<T: bytemuck::Pod>(&mut self, data: &[T]) -> u64 {
        let alignment = align_of::<T>();
        let start = self.bytes.len().next_multiple_of(alignment);
        self.bytes.resize(start, 0);
        self.bytes.extend_from_slice(bytemuck::cast_slice(data));
        start as u64
    }

    pub fn current_offset(&self) -> u64 {
        self.bytes.len() as u64
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Copies the blob to `target` at `target_offset` and waits for the
    /// copy. Afterwards the data is visible to shaders, index fetches and
    /// acceleration structure builds.
    pub fn upload(
        &self,
        device: &Arc<Device>,
        target: &Buffer,
        target_offset: u64,
    ) -> Result<(), RendererError> {
        let needed = target_offset as usize + self.bytes.len();
        if needed > target.desc.size {
            return Err(RendererError::CapacityExceeded {
                what: "vertex buffer",
                needed,
                capacity: target.desc.size,
            });
        }
        if self.bytes.is_empty() {
            return Ok(());
        }

        let mut staging = device.create_buffer(
            BufferDesc::new_cpu_to_gpu(
                STAGING_BYTES.min(self.bytes.len()),
                BufferUsage::TRANSFER_SRC,
            ),
            "buffer builder staging",
            None,
        )?;

        for (chunk_index, chunk) in self.bytes.chunks(STAGING_BYTES).enumerate() {
            staging
                .mapped_slice_mut()
                .expect("staging buffers are host visible")[..chunk.len()]
                .copy_from_slice(chunk);
            let dst_offset = target_offset + (chunk_index * STAGING_BYTES) as u64;
            device.with_setup_cb(|cb| {
                cb.copy_buffer(&staging, target, 0, dst_offset, chunk.len() as u64);
                cb.memory_barrier(
                    &[AccessType::TransferWrite],
                    &[
                        AccessType::AnyShaderReadOther,
                        AccessType::IndexBuffer,
                        AccessType::AccelerationStructureBuildRead,
                    ],
                );
                Ok(())
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appends_with_alignment() {
        let mut builder = BufferBuilder::new();
        assert_eq!(builder.append(&[1u8, 2, 3]), 0);
        assert_eq!(builder.append(&[7u32]), 4);
        assert_eq!(builder.append(&[[1.0f32; 2]]), 8);
        assert_eq!(builder.current_offset(), 16);
        assert_eq!(&builder.bytes()[4..8], &7u32.to_ne_bytes());
        assert_eq!(builder.append::<u64>(&[]), 16);
    }
}
