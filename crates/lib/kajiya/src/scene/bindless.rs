//! The bindless descriptor set (set 1): mesh records, vertex data, texture
//! sizes and the texture array every pass can sample.
//!
//! Derived from kajiya's `bindless_descriptor_set.rs` (Embark Studios, MIT
//! OR Apache-2.0). The set itself is a
//! [`PersistentDescriptorSet`] of the device module.

use crate::error::RendererError;
use crate::shared::constants::{bindless, sets};
use kajiya_backend::{
    Buffer, BufferDesc, BufferUsage, DescriptorBinding, DescriptorCount, DescriptorKind, Device,
    Image, ImageViewDesc, bindless::PersistentDescriptorSet, pipeline::DescriptorSet,
};
use kajiya_rg::PredefinedDescriptorSet;
use std::sync::Arc;

/// A texture in the bindless array; the value is its index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BindlessImageHandle(pub u32);

/// The layout of the bindless set (see
/// `crate::shared::constants::bindless`).
pub fn bindless_descriptor_set_layout() -> Vec<DescriptorBinding> {
    vec![
        DescriptorBinding {
            binding: bindless::MESHES_BINDING,
            kind: DescriptorKind::StorageBuffer,
            count: DescriptorCount::One,
            name: "meshes",
        },
        DescriptorBinding {
            binding: bindless::VERTICES_BINDING,
            kind: DescriptorKind::StorageBuffer,
            count: DescriptorCount::One,
            name: "vertices",
        },
        DescriptorBinding {
            binding: bindless::TEXTURE_SIZES_BINDING,
            kind: DescriptorKind::StorageBuffer,
            count: DescriptorCount::One,
            name: "bindless_texture_sizes",
        },
        DescriptorBinding {
            binding: bindless::TEXTURES_BINDING,
            kind: DescriptorKind::SampledImage,
            count: DescriptorCount::Runtime,
            name: "bindless_textures",
        },
    ]
}

/// The layout to register as `rg.predefined_descriptor_set_layouts[1]`, so
/// every pipeline that uses set 1 is compatible with the one bindless set.
pub fn bindless_predefined_set() -> (u32, PredefinedDescriptorSet) {
    (
        sets::BINDLESS,
        PredefinedDescriptorSet {
            bindings: bindless_descriptor_set_layout(),
            update_after_bind: true,
        },
    )
}

pub struct BindlessDescriptorSet {
    set: PersistentDescriptorSet,
    /// `(w, h, 1/w, 1/h)` per texture.
    texture_sizes: Buffer,
    /// Keeps every bindless image alive.
    images: Vec<Arc<Image>>,
    capacity: u32,
}

impl BindlessDescriptorSet {
    /// A set pointing at the scene's mesh and vertex buffers.
    pub fn new(
        device: &Arc<Device>,
        mesh_buffer: &Buffer,
        vertex_buffer: &Buffer,
    ) -> Result<Self, RendererError> {
        let capacity = device.capabilities().max_bindless_descriptors;
        let set = PersistentDescriptorSet::new(device, &bindless_descriptor_set_layout())?;
        let texture_sizes = device.create_buffer(
            BufferDesc::new_cpu_to_gpu(
                capacity as usize * size_of::<[f32; 4]>(),
                BufferUsage::STORAGE,
            ),
            "bindless texture sizes",
            None,
        )?;
        set.write_buffer(bindless::MESHES_BINDING, mesh_buffer, None);
        set.write_buffer(bindless::VERTICES_BINDING, vertex_buffer, None);
        set.write_buffer(bindless::TEXTURE_SIZES_BINDING, &texture_sizes, None);
        Ok(Self {
            set,
            texture_sizes,
            images: Vec::new(),
            capacity,
        })
    }

    pub fn raw(&self) -> DescriptorSet {
        self.set.raw()
    }

    /// Number of textures added so far.
    pub fn image_count(&self) -> u32 {
        self.images.len() as u32
    }

    /// Adds `image` to the array (its whole default view, which shaders
    /// sample in the shader-read state).
    pub fn add_image(&mut self, image: Arc<Image>) -> Result<BindlessImageHandle, RendererError> {
        let index = self.images.len() as u32;
        if index >= self.capacity {
            return Err(RendererError::CapacityExceeded {
                what: "bindless texture array",
                needed: index as usize + 1,
                capacity: self.capacity as usize,
            });
        }
        let view = image.view(&ImageViewDesc::default())?;
        self.set
            .write_sampled_images(bindless::TEXTURES_BINDING, index, &[view]);

        let size = image.desc.extent_inv_extent_2d();
        let sizes = self
            .texture_sizes
            .mapped_slice_mut()
            .expect("the texture size buffer is host visible");
        sizes[index as usize * 16..][..16].copy_from_slice(bytemuck::cast_slice(&size));

        self.images.push(image);
        Ok(BindlessImageHandle(index))
    }
}
