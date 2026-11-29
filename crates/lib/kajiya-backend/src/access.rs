//! Resource access types, the vocabulary of automatic barriers.
//!
//! Instead of stage masks, access masks and image layouts, passes declare
//! *how* they use a resource; the backend derives the synchronization
//! (the scheme of `vk-sync`, which kajiya used).

/// How a resource is accessed by a command.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum AccessType {
    /// No access. Useful as the initial state of a resource.
    Nothing,

    // Reads
    IndirectBuffer,
    IndexBuffer,
    VertexBuffer,
    VertexShaderReadUniformBuffer,
    VertexShaderReadSampledImageOrUniformTexelBuffer,
    VertexShaderReadOther,
    FragmentShaderReadUniformBuffer,
    FragmentShaderReadSampledImageOrUniformTexelBuffer,
    FragmentShaderReadColorInputAttachment,
    FragmentShaderReadDepthStencilInputAttachment,
    FragmentShaderReadOther,
    ColorAttachmentRead,
    DepthStencilAttachmentRead,
    ComputeShaderReadUniformBuffer,
    ComputeShaderReadSampledImageOrUniformTexelBuffer,
    ComputeShaderReadOther,
    RayTracingShaderReadSampledImageOrUniformTexelBuffer,
    RayTracingShaderReadOther,
    RayTracingShaderReadAccelerationStructure,
    AnyShaderReadUniformBuffer,
    AnyShaderReadUniformBufferOrVertexBuffer,
    AnyShaderReadSampledImageOrUniformTexelBuffer,
    AnyShaderReadOther,
    TransferRead,
    HostRead,
    Present,

    // Writes
    VertexShaderWrite,
    FragmentShaderWrite,
    ColorAttachmentWrite,
    DepthStencilAttachmentWrite,
    DepthAttachmentWriteStencilReadOnly,
    StencilAttachmentWriteDepthReadOnly,
    ComputeShaderWrite,
    RayTracingShaderWrite,
    AnyShaderWrite,
    TransferWrite,
    HostWrite,
    AccelerationStructureBuildWrite,

    // Read-write
    ColorAttachmentReadWrite,
    AccelerationStructureBuildRead,
    /// Any access, any stage. Slow; for debugging.
    General,
}

impl AccessType {
    /// Whether this access writes to the resource.
    pub fn is_write(self) -> bool {
        matches!(
            self,
            AccessType::VertexShaderWrite
                | AccessType::FragmentShaderWrite
                | AccessType::ColorAttachmentWrite
                | AccessType::DepthStencilAttachmentWrite
                | AccessType::DepthAttachmentWriteStencilReadOnly
                | AccessType::StencilAttachmentWriteDepthReadOnly
                | AccessType::ComputeShaderWrite
                | AccessType::RayTracingShaderWrite
                | AccessType::AnyShaderWrite
                | AccessType::TransferWrite
                | AccessType::HostWrite
                | AccessType::AccelerationStructureBuildWrite
                | AccessType::ColorAttachmentReadWrite
                | AccessType::General
        )
    }

    /// The image layout class this access needs. Backends with explicit
    /// layouts map it 1:1; others ignore it.
    pub fn image_layout(self) -> ImageLayout {
        use AccessType::*;
        match self {
            Nothing
            | IndirectBuffer
            | IndexBuffer
            | VertexBuffer
            | VertexShaderReadUniformBuffer
            | FragmentShaderReadUniformBuffer
            | ComputeShaderReadUniformBuffer
            | AnyShaderReadUniformBuffer
            | AnyShaderReadUniformBufferOrVertexBuffer
            | RayTracingShaderReadAccelerationStructure
            | AccelerationStructureBuildWrite
            | AccelerationStructureBuildRead => ImageLayout::Undefined,
            VertexShaderReadSampledImageOrUniformTexelBuffer
            | FragmentShaderReadSampledImageOrUniformTexelBuffer
            | FragmentShaderReadColorInputAttachment
            | ComputeShaderReadSampledImageOrUniformTexelBuffer
            | RayTracingShaderReadSampledImageOrUniformTexelBuffer
            | AnyShaderReadSampledImageOrUniformTexelBuffer => ImageLayout::ShaderReadOnly,
            FragmentShaderReadDepthStencilInputAttachment | DepthStencilAttachmentRead => {
                ImageLayout::DepthStencilReadOnly
            }
            VertexShaderReadOther
            | FragmentShaderReadOther
            | ComputeShaderReadOther
            | RayTracingShaderReadOther
            | AnyShaderReadOther
            | HostRead
            | VertexShaderWrite
            | FragmentShaderWrite
            | ComputeShaderWrite
            | RayTracingShaderWrite
            | AnyShaderWrite
            | HostWrite
            | General => ImageLayout::General,
            ColorAttachmentRead | ColorAttachmentWrite | ColorAttachmentReadWrite => {
                ImageLayout::ColorAttachment
            }
            DepthStencilAttachmentWrite => ImageLayout::DepthStencilAttachment,
            DepthAttachmentWriteStencilReadOnly => ImageLayout::DepthAttachmentStencilReadOnly,
            StencilAttachmentWriteDepthReadOnly => ImageLayout::DepthReadOnlyStencilAttachment,
            TransferRead => ImageLayout::TransferSrc,
            TransferWrite => ImageLayout::TransferDst,
            Present => ImageLayout::Present,
        }
    }
}

/// Image layout classes, see [`AccessType::image_layout`].
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum ImageLayout {
    Undefined,
    General,
    ShaderReadOnly,
    ColorAttachment,
    DepthStencilAttachment,
    DepthStencilReadOnly,
    DepthAttachmentStencilReadOnly,
    DepthReadOnlyStencilAttachment,
    TransferSrc,
    TransferDst,
    Present,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_are_classified() {
        assert!(AccessType::ComputeShaderWrite.is_write());
        assert!(!AccessType::AnyShaderReadOther.is_write());
        assert_eq!(
            AccessType::ColorAttachmentWrite.image_layout(),
            ImageLayout::ColorAttachment
        );
    }
}
