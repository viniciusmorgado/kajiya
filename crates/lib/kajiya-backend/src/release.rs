//! Deferred destruction of API objects.
//!
//! The borrow checker does not know what the GPU still uses. Dropping a
//! resource enqueues its handles here, tagged with the timeline value of the
//! most recent submission; [`ReleaseQueue::collect`] destroys them once the
//! GPU has signaled that value.

use ash::vk;
use gpu_allocator::vulkan::{Allocation, Allocator};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) enum Releasable {
    Buffer(vk::Buffer, Allocation),
    Image(vk::Image, Option<Allocation>, Vec<vk::ImageView>),
    DescriptorPool(vk::DescriptorPool),
    Pipeline(
        vk::Pipeline,
        vk::PipelineLayout,
        Vec<vk::DescriptorSetLayout>,
    ),
    AccelerationStructure(vk::AccelerationStructureKHR),
}

pub(crate) struct ReleaseQueue {
    /// Timeline value the next submission will signal.
    next_submission: AtomicU64,
    pending: Mutex<Vec<(u64, Releasable)>>,
}

impl ReleaseQueue {
    pub fn new() -> Self {
        Self {
            next_submission: AtomicU64::new(1),
            pending: Mutex::new(Vec::new()),
        }
    }

    /// Timeline value that the next submission must signal.
    pub fn next_submission_value(&self) -> u64 {
        self.next_submission.load(Ordering::Acquire)
    }

    /// Reserves the timeline value of a submission about to be made.
    pub fn begin_submission(&self) -> u64 {
        self.next_submission.fetch_add(1, Ordering::AcqRel)
    }

    /// Queues `item` until the submissions that may use it are done.
    pub fn release(&self, item: Releasable) {
        // Anything recorded so far is at most part of the next submission.
        let value = self.next_submission_value();
        self.pending.lock().unwrap().push((value, item));
    }

    /// Destroys everything whose submission has completed.
    pub fn collect(
        &self,
        completed: u64,
        device: &ash::Device,
        allocator: &Mutex<Allocator>,
        accel: Option<&ash::khr::acceleration_structure::Device>,
    ) {
        let ready: Vec<Releasable> = {
            let mut pending = self.pending.lock().unwrap();
            let mut ready = Vec::new();
            pending.retain_mut(|(value, item)| {
                if *value <= completed {
                    // Swap out the item; it is removed right after.
                    let taken = std::mem::replace(
                        item,
                        Releasable::DescriptorPool(vk::DescriptorPool::null()),
                    );
                    ready.push(taken);
                    false
                } else {
                    true
                }
            });
            ready
        };
        for item in ready {
            destroy(item, device, allocator, accel);
        }
    }

    /// Destroys everything, regardless of GPU progress. Only valid once the
    /// device is idle.
    pub fn collect_all(
        &self,
        device: &ash::Device,
        allocator: &Mutex<Allocator>,
        accel: Option<&ash::khr::acceleration_structure::Device>,
    ) {
        self.collect(u64::MAX, device, allocator, accel);
    }
}

fn destroy(
    item: Releasable,
    device: &ash::Device,
    allocator: &Mutex<Allocator>,
    accel: Option<&ash::khr::acceleration_structure::Device>,
) {
    unsafe {
        match item {
            Releasable::Buffer(buffer, allocation) => {
                device.destroy_buffer(buffer, None);
                if let Err(err) = allocator.lock().unwrap().free(allocation) {
                    log::error!("Failed to free buffer memory: {err}");
                }
            }
            Releasable::Image(image, allocation, views) => {
                for view in views {
                    device.destroy_image_view(view, None);
                }
                // Swapchain images have no allocation and are not ours.
                if let Some(allocation) = allocation {
                    device.destroy_image(image, None);
                    if let Err(err) = allocator.lock().unwrap().free(allocation) {
                        log::error!("Failed to free image memory: {err}");
                    }
                }
            }
            Releasable::DescriptorPool(pool) => {
                if pool != vk::DescriptorPool::null() {
                    device.destroy_descriptor_pool(pool, None);
                }
            }
            Releasable::Pipeline(pipeline, layout, set_layouts) => {
                device.destroy_pipeline(pipeline, None);
                device.destroy_pipeline_layout(layout, None);
                for set_layout in set_layouts {
                    device.destroy_descriptor_set_layout(set_layout, None);
                }
            }
            Releasable::AccelerationStructure(accel_struct) => {
                if let Some(accel) = accel {
                    accel.destroy_acceleration_structure(accel_struct, None);
                }
            }
        }
    }
}
