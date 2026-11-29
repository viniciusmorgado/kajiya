//! Long-lived descriptor sets: the bindless set (meshes, vertices, textures)
//! and the per-frame constants set.

use crate::error::Result;
use crate::image::ImageView;
use crate::logical_device::Device;
use crate::pipeline::{DescriptorSet, create_set_layouts};
use crate::{
    Buffer, DescriptorBinding, DescriptorCount, DescriptorSetLayoutOpts, RayTracingAcceleration,
};
use ash::vk;
use std::collections::BTreeMap;
use std::sync::Arc;

/// A descriptor set that outlives frames, with its own pool and layout.
pub struct PersistentDescriptorSet {
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    types: BTreeMap<u32, vk::DescriptorType>,
    device: Arc<Device>,
}

impl PersistentDescriptorSet {
    /// Creates a set with `bindings`. Unbounded arrays get the device's
    /// bindless capacity.
    pub fn new(device: &Arc<Device>, bindings: &[DescriptorBinding]) -> Result<Self> {
        let update_after_bind = bindings.iter().any(|b| b.count == DescriptorCount::Runtime);
        let reflected: BTreeMap<u32, BTreeMap<u32, DescriptorBinding>> =
            [(0, bindings.iter().map(|b| (b.binding, *b)).collect())].into();
        let opts = [
            Some((
                0,
                DescriptorSetLayoutOpts {
                    replace: None,
                    update_after_bind,
                },
            )),
            None,
            None,
            None,
        ];
        let (mut layouts, mut types) =
            create_set_layouts(device, &reflected, vk::ShaderStageFlags::ALL, &opts)?;
        let layout = layouts.remove(0);
        let types = types.remove(0);

        let bindless_count = device.capabilities().max_bindless_descriptors;
        let mut pool_sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
        for (binding, ty) in &types {
            let count = match bindings
                .iter()
                .find(|b| b.binding == *binding)
                .unwrap()
                .count
            {
                DescriptorCount::One => 1,
                DescriptorCount::Array(n) => n,
                DescriptorCount::Runtime => bindless_count,
            };
            match pool_sizes.iter_mut().find(|s| s.ty == *ty) {
                Some(s) => s.descriptor_count += count,
                None => pool_sizes.push(vk::DescriptorPoolSize {
                    ty: *ty,
                    descriptor_count: count,
                }),
            }
        }

        let pool = unsafe {
            device.raw.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(if update_after_bind {
                        vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND
                    } else {
                        vk::DescriptorPoolCreateFlags::empty()
                    })
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };

        let counts = [bindless_count];
        let mut variable_count = vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
            .descriptor_counts(&counts);
        let layouts_arr = [layout];
        let mut alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts_arr);
        if update_after_bind {
            alloc = alloc.push_next(&mut variable_count);
        }
        let set = unsafe { device.raw.allocate_descriptor_sets(&alloc)?[0] };

        Ok(Self {
            pool,
            layout,
            set,
            types,
            device: device.clone(),
        })
    }

    pub fn raw(&self) -> DescriptorSet {
        DescriptorSet(self.set)
    }

    fn ty(&self, binding: u32) -> vk::DescriptorType {
        *self
            .types
            .get(&binding)
            .unwrap_or_else(|| panic!("binding {binding} is not part of this set"))
    }

    /// Binds a whole buffer (storage or dynamic, per the layout) with `range`
    /// bytes visible (`None` = whole buffer).
    pub fn write_buffer(&self, binding: u32, buffer: &Buffer, range: Option<u64>) {
        let infos = [vk::DescriptorBufferInfo::default()
            .buffer(buffer.raw)
            .range(range.unwrap_or(vk::WHOLE_SIZE))];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(binding)
            .descriptor_type(self.ty(binding))
            .buffer_info(&infos);
        unsafe { self.device.raw.update_descriptor_sets(&[write], &[]) };
    }

    /// Writes sampled images into an array binding starting at `first`.
    pub fn write_sampled_images(&self, binding: u32, first: u32, views: &[ImageView]) {
        if views.is_empty() {
            return;
        }
        let infos: Vec<_> = views
            .iter()
            .map(|v| {
                vk::DescriptorImageInfo::default()
                    .image_view(v.0)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            })
            .collect();
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(binding)
            .dst_array_element(first)
            .descriptor_type(self.ty(binding))
            .image_info(&infos);
        unsafe { self.device.raw.update_descriptor_sets(&[write], &[]) };
    }

    pub fn write_acceleration_structure(&self, binding: u32, accel: &RayTracingAcceleration) {
        let handles = [accel.raw];
        let mut accel_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&handles);
        let mut write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .push_next(&mut accel_write);
        write.descriptor_count = 1;
        unsafe { self.device.raw.update_descriptor_sets(&[write], &[]) };
    }
}

impl Drop for PersistentDescriptorSet {
    fn drop(&mut self) {
        // Long-lived sets are only dropped at shutdown or on a rebuild; wait
        // for the GPU rather than tracking the last use.
        unsafe {
            self.device.profiling.events.wait_idle();
            let _ = self.device.raw.device_wait_idle();
            self.device.raw.destroy_descriptor_pool(self.pool, None);
            self.device
                .raw
                .destroy_descriptor_set_layout(self.layout, None);
        }
    }
}
