//! Automatic synchronization2 barriers from [`AccessType`]s.
//!
//! The access table is the one of `vk-sync` (as kept by kajiya), expressed
//! with `VkPipelineStageFlags2`/`VkAccessFlags2`, plus ray tracing and
//! acceleration structure accesses.

use crate::{AccessType, convert};
use ash::vk;

/// Stage, access and layout of one [`AccessType`].
#[derive(Clone, Copy, Debug)]
pub struct AccessInfo {
    pub stage_mask: vk::PipelineStageFlags2,
    pub access_mask: vk::AccessFlags2,
    pub image_layout: vk::ImageLayout,
}

pub fn access_info(access: AccessType) -> AccessInfo {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;

    let (stage_mask, access_mask) = match access {
        AccessType::Nothing => (S::NONE, A::NONE),
        AccessType::IndirectBuffer => (S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ),
        AccessType::IndexBuffer => (S::INDEX_INPUT, A::INDEX_READ),
        AccessType::VertexBuffer => (S::VERTEX_ATTRIBUTE_INPUT, A::VERTEX_ATTRIBUTE_READ),
        AccessType::VertexShaderReadUniformBuffer => (S::VERTEX_SHADER, A::UNIFORM_READ),
        AccessType::VertexShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::VertexShaderReadOther => (S::VERTEX_SHADER, A::SHADER_READ),
        AccessType::FragmentShaderReadUniformBuffer => (S::FRAGMENT_SHADER, A::UNIFORM_READ),
        AccessType::FragmentShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::FragmentShaderReadOther => (S::FRAGMENT_SHADER, A::SHADER_READ),
        AccessType::FragmentShaderReadColorInputAttachment
        | AccessType::FragmentShaderReadDepthStencilInputAttachment => {
            (S::FRAGMENT_SHADER, A::INPUT_ATTACHMENT_READ)
        }
        AccessType::ColorAttachmentRead => (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_READ),
        AccessType::DepthStencilAttachmentRead => (
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_READ,
        ),
        AccessType::ComputeShaderReadUniformBuffer => (S::COMPUTE_SHADER, A::UNIFORM_READ),
        AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::ComputeShaderReadOther => (S::COMPUTE_SHADER, A::SHADER_READ),
        AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::RayTracingShaderReadOther => (S::RAY_TRACING_SHADER_KHR, A::SHADER_READ),
        AccessType::RayTracingShaderReadAccelerationStructure => (
            S::RAY_TRACING_SHADER_KHR | S::COMPUTE_SHADER | S::FRAGMENT_SHADER,
            A::ACCELERATION_STRUCTURE_READ_KHR,
        ),
        AccessType::AnyShaderReadUniformBuffer => (S::ALL_COMMANDS, A::UNIFORM_READ),
        AccessType::AnyShaderReadUniformBufferOrVertexBuffer => {
            (S::ALL_COMMANDS, A::UNIFORM_READ | A::VERTEX_ATTRIBUTE_READ)
        }
        AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::AnyShaderReadOther => (S::ALL_COMMANDS, A::SHADER_READ),
        AccessType::TransferRead => (S::ALL_TRANSFER, A::TRANSFER_READ),
        AccessType::HostRead => (S::HOST, A::HOST_READ),
        AccessType::Present => (S::NONE, A::NONE),
        AccessType::VertexShaderWrite => (S::VERTEX_SHADER, A::SHADER_WRITE),
        AccessType::FragmentShaderWrite => (S::FRAGMENT_SHADER, A::SHADER_WRITE),
        AccessType::ColorAttachmentWrite => (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE),
        AccessType::DepthStencilAttachmentWrite => (
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        AccessType::DepthAttachmentWriteStencilReadOnly
        | AccessType::StencilAttachmentWriteDepthReadOnly => (
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_READ,
        ),
        AccessType::ComputeShaderWrite => (S::COMPUTE_SHADER, A::SHADER_WRITE),
        AccessType::RayTracingShaderWrite => (S::RAY_TRACING_SHADER_KHR, A::SHADER_WRITE),
        AccessType::AnyShaderWrite => (S::ALL_COMMANDS, A::SHADER_WRITE),
        AccessType::TransferWrite => (S::ALL_TRANSFER, A::TRANSFER_WRITE),
        AccessType::HostWrite => (S::HOST, A::HOST_WRITE),
        AccessType::AccelerationStructureBuildWrite => (
            S::ACCELERATION_STRUCTURE_BUILD_KHR,
            A::ACCELERATION_STRUCTURE_WRITE_KHR,
        ),
        AccessType::AccelerationStructureBuildRead => (
            S::ACCELERATION_STRUCTURE_BUILD_KHR,
            A::ACCELERATION_STRUCTURE_READ_KHR | A::SHADER_READ,
        ),
        AccessType::ColorAttachmentReadWrite => (
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
        ),
        AccessType::General => (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE),
    };

    AccessInfo {
        stage_mask,
        access_mask,
        image_layout: convert::image_layout(access.image_layout()),
    }
}

/// Folds several accesses into one.
fn combined_info(accesses: &[AccessType]) -> AccessInfo {
    let mut info = AccessInfo {
        stage_mask: vk::PipelineStageFlags2::NONE,
        access_mask: vk::AccessFlags2::NONE,
        image_layout: vk::ImageLayout::UNDEFINED,
    };
    for &a in accesses {
        let a_info = access_info(a);
        info.stage_mask |= a_info.stage_mask;
        info.access_mask |= a_info.access_mask;
        // All accesses of one barrier side must agree on the layout; the
        // first non-undefined one wins.
        if info.image_layout == vk::ImageLayout::UNDEFINED {
            info.image_layout = a_info.image_layout;
        }
    }
    info
}

/// A transition of a whole image (all mips, all layers).
#[derive(Clone, Copy, Debug)]
pub struct ImageBarrier {
    pub image: vk::Image,
    pub prev_access: AccessType,
    pub next_access: AccessType,
    pub aspect_mask: vk::ImageAspectFlags,
    /// The previous contents may be discarded (transition from UNDEFINED).
    pub discard: bool,
}

impl ImageBarrier {
    pub fn new(
        image: vk::Image,
        prev_access: AccessType,
        next_access: AccessType,
        aspect_mask: vk::ImageAspectFlags,
    ) -> Self {
        Self {
            image,
            prev_access,
            next_access,
            aspect_mask,
            discard: false,
        }
    }

    pub fn with_discard(mut self, discard: bool) -> Self {
        self.discard = discard;
        self
    }

    pub(crate) fn to_vk(self, queue_family: u32) -> vk::ImageMemoryBarrier2<'static> {
        let prev = combined_info(&[self.prev_access]);
        let next = combined_info(&[self.next_access]);

        // Read-after-read needs no memory dependency, only an execution one.
        let src_access_mask = if self.prev_access.is_write() {
            prev.access_mask
        } else {
            vk::AccessFlags2::NONE
        };

        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(prev.stage_mask)
            .src_access_mask(src_access_mask)
            .dst_stage_mask(next.stage_mask)
            .dst_access_mask(next.access_mask)
            .old_layout(if self.discard {
                vk::ImageLayout::UNDEFINED
            } else {
                prev.image_layout
            })
            .new_layout(next.image_layout)
            .src_queue_family_index(queue_family)
            .dst_queue_family_index(queue_family)
            .image(self.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: self.aspect_mask,
                base_mip_level: 0,
                level_count: vk::REMAINING_MIP_LEVELS,
                base_array_layer: 0,
                layer_count: vk::REMAINING_ARRAY_LAYERS,
            })
    }
}

/// A global memory barrier between two sets of accesses (used for buffers
/// and acceleration structures, which have no layouts).
pub fn memory_barrier(prev: &[AccessType], next: &[AccessType]) -> vk::MemoryBarrier2<'static> {
    let prev_info = combined_info(prev);
    let next_info = combined_info(next);
    let src_access_mask = if prev.iter().any(|a| a.is_write()) {
        prev_info.access_mask
    } else {
        vk::AccessFlags2::NONE
    };
    vk::MemoryBarrier2::default()
        .src_stage_mask(prev_info.stage_mask)
        .src_access_mask(src_access_mask)
        .dst_stage_mask(next_info.stage_mask)
        .dst_access_mask(next_info.access_mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_write_to_sampled_read() {
        let b = ImageBarrier::new(
            vk::Image::null(),
            AccessType::ComputeShaderWrite,
            AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
            vk::ImageAspectFlags::COLOR,
        )
        .to_vk(0);
        assert_eq!(b.old_layout, vk::ImageLayout::GENERAL);
        assert_eq!(b.new_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(b.src_access_mask, vk::AccessFlags2::SHADER_WRITE);
        assert_eq!(b.src_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
    }

    #[test]
    fn read_after_read_has_no_memory_dependency() {
        let b = memory_barrier(
            &[AccessType::AnyShaderReadOther],
            &[AccessType::ComputeShaderReadOther],
        );
        assert_eq!(b.src_access_mask, vk::AccessFlags2::NONE);
    }

    #[test]
    fn discard_uses_undefined_layout() {
        let b = ImageBarrier::new(
            vk::Image::null(),
            AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::TransferWrite,
            vk::ImageAspectFlags::COLOR,
        )
        .with_discard(true)
        .to_vk(0);
        assert_eq!(b.old_layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(b.new_layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
    }
}
