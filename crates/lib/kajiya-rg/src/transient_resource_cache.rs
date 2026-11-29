//! Transient resources kept across frames, keyed by description.
//!
//! Simplified from kajiya's `kajiya-backend` (Embark Studios, MIT OR
//! Apache-2.0). Each resource keeps the access it was last used with, so the
//! next frame's first barrier waits for the previous frame's last use of it
//! (the GPU may still be running that frame).

use kajiya_backend::{AccessType, Buffer, BufferDesc, Image, ImageDesc};
use std::collections::HashMap;

#[derive(Default)]
pub struct TransientResourceCache {
    images: HashMap<ImageDesc, Vec<(Image, AccessType)>>,
    buffers: HashMap<BufferDesc, Vec<(Buffer, AccessType)>>,
}

impl TransientResourceCache {
    pub fn get_image(&mut self, desc: &ImageDesc) -> Option<(Image, AccessType)> {
        self.images.get_mut(desc)?.pop()
    }

    pub fn insert_image(&mut self, image: Image, last_access: AccessType) {
        self.images
            .entry(image.desc)
            .or_default()
            .push((image, last_access));
    }

    pub fn get_buffer(&mut self, desc: &BufferDesc) -> Option<(Buffer, AccessType)> {
        self.buffers.get_mut(desc)?.pop()
    }

    pub fn insert_buffer(&mut self, buffer: Buffer, last_access: AccessType) {
        self.buffers
            .entry(buffer.desc)
            .or_default()
            .push((buffer, last_access));
    }

    /// Drops every cached resource (destruction is deferred until the GPU is
    /// done with them).
    pub fn clear(&mut self) {
        self.images.clear();
        self.buffers.clear();
    }
}
