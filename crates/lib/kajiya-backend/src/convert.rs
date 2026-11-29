//! Conversions from the device descriptions to Vulkan enums.

use crate::{
    AddressMode, BlendMode, BufferUsage, CompareOp, CullMode, DescriptorKind, Filter, Format,
    FormatAspect, ImageFlags, ImageType, ImageUsage, ImageViewType, MemoryLocation, MipmapMode,
    ShaderStage, access::ImageLayout,
};
use ash::vk;

pub fn format(f: Format) -> vk::Format {
    match f {
        Format::R8Unorm => vk::Format::R8_UNORM,
        Format::R8Snorm => vk::Format::R8_SNORM,
        Format::R16Sfloat => vk::Format::R16_SFLOAT,
        Format::R32Uint => vk::Format::R32_UINT,
        Format::R32Sfloat => vk::Format::R32_SFLOAT,
        Format::R8G8B8A8Unorm => vk::Format::R8G8B8A8_UNORM,
        Format::R8G8B8A8Snorm => vk::Format::R8G8B8A8_SNORM,
        Format::R8G8B8A8Srgb => vk::Format::R8G8B8A8_SRGB,
        Format::B8G8R8A8Unorm => vk::Format::B8G8R8A8_UNORM,
        Format::B8G8R8A8Srgb => vk::Format::B8G8R8A8_SRGB,
        Format::A2R10G10B10UnormPack32 => vk::Format::A2R10G10B10_UNORM_PACK32,
        Format::B10G11R11UfloatPack32 => vk::Format::B10G11R11_UFLOAT_PACK32,
        Format::R16G16Sfloat => vk::Format::R16G16_SFLOAT,
        Format::R32G32Uint => vk::Format::R32G32_UINT,
        Format::R32G32Sfloat => vk::Format::R32G32_SFLOAT,
        Format::R16G16B16A16Sfloat => vk::Format::R16G16B16A16_SFLOAT,
        Format::R16G16B16A16Snorm => vk::Format::R16G16B16A16_SNORM,
        Format::R32G32B32Sfloat => vk::Format::R32G32B32_SFLOAT,
        Format::R32G32B32A32Sfloat => vk::Format::R32G32B32A32_SFLOAT,
        Format::R32G32B32A32Uint => vk::Format::R32G32B32A32_UINT,
        Format::D16Unorm => vk::Format::D16_UNORM,
        Format::D32Sfloat => vk::Format::D32_SFLOAT,
        Format::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
        Format::D32SfloatS8Uint => vk::Format::D32_SFLOAT_S8_UINT,
        Format::Bc1RgbUnorm => vk::Format::BC1_RGB_UNORM_BLOCK,
        Format::Bc1RgbSrgb => vk::Format::BC1_RGB_SRGB_BLOCK,
        Format::Bc3Unorm => vk::Format::BC3_UNORM_BLOCK,
        Format::Bc3Srgb => vk::Format::BC3_SRGB_BLOCK,
        Format::Bc5Unorm => vk::Format::BC5_UNORM_BLOCK,
        Format::Bc5Snorm => vk::Format::BC5_SNORM_BLOCK,
        Format::Bc7Unorm => vk::Format::BC7_UNORM_BLOCK,
        Format::Bc7Srgb => vk::Format::BC7_SRGB_BLOCK,
    }
}

/// The reverse mapping, for swapchain formats chosen by the surface.
pub fn format_from_vk(f: vk::Format) -> Option<Format> {
    Some(match f {
        vk::Format::B8G8R8A8_UNORM => Format::B8G8R8A8Unorm,
        vk::Format::B8G8R8A8_SRGB => Format::B8G8R8A8Srgb,
        vk::Format::R8G8B8A8_UNORM => Format::R8G8B8A8Unorm,
        vk::Format::R8G8B8A8_SRGB => Format::R8G8B8A8Srgb,
        vk::Format::A2R10G10B10_UNORM_PACK32 => Format::A2R10G10B10UnormPack32,
        _ => return None,
    })
}

pub fn aspect_mask(f: Format) -> vk::ImageAspectFlags {
    match f.aspect() {
        FormatAspect::Color => vk::ImageAspectFlags::COLOR,
        FormatAspect::Depth => vk::ImageAspectFlags::DEPTH,
        FormatAspect::DepthStencil => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
    }
}

/// Aspect of image *views*: sampling a depth-stencil image reads depth only.
pub fn view_aspect_mask(f: Format) -> vk::ImageAspectFlags {
    match f.aspect() {
        FormatAspect::Color => vk::ImageAspectFlags::COLOR,
        FormatAspect::Depth | FormatAspect::DepthStencil => vk::ImageAspectFlags::DEPTH,
    }
}

pub fn image_usage(u: ImageUsage) -> vk::ImageUsageFlags {
    let mut r = vk::ImageUsageFlags::empty();
    let pairs = [
        (ImageUsage::TRANSFER_SRC, vk::ImageUsageFlags::TRANSFER_SRC),
        (ImageUsage::TRANSFER_DST, vk::ImageUsageFlags::TRANSFER_DST),
        (ImageUsage::SAMPLED, vk::ImageUsageFlags::SAMPLED),
        (ImageUsage::STORAGE, vk::ImageUsageFlags::STORAGE),
        (
            ImageUsage::COLOR_ATTACHMENT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ),
        (
            ImageUsage::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        ),
    ];
    for (ours, theirs) in pairs {
        if u.contains(ours) {
            r |= theirs;
        }
    }
    r
}

pub fn image_flags(f: ImageFlags) -> vk::ImageCreateFlags {
    let mut r = vk::ImageCreateFlags::empty();
    if f.contains(ImageFlags::CUBE_COMPATIBLE) {
        r |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    if f.contains(ImageFlags::MUTABLE_FORMAT) {
        r |= vk::ImageCreateFlags::MUTABLE_FORMAT;
    }
    r
}

pub fn buffer_usage(u: BufferUsage) -> vk::BufferUsageFlags {
    let mut r = vk::BufferUsageFlags::empty();
    let pairs = [
        (
            BufferUsage::TRANSFER_SRC,
            vk::BufferUsageFlags::TRANSFER_SRC,
        ),
        (
            BufferUsage::TRANSFER_DST,
            vk::BufferUsageFlags::TRANSFER_DST,
        ),
        (BufferUsage::UNIFORM, vk::BufferUsageFlags::UNIFORM_BUFFER),
        (BufferUsage::STORAGE, vk::BufferUsageFlags::STORAGE_BUFFER),
        (BufferUsage::INDEX, vk::BufferUsageFlags::INDEX_BUFFER),
        (BufferUsage::VERTEX, vk::BufferUsageFlags::VERTEX_BUFFER),
        (BufferUsage::INDIRECT, vk::BufferUsageFlags::INDIRECT_BUFFER),
        (
            BufferUsage::DEVICE_ADDRESS,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        ),
        (
            BufferUsage::ACCELERATION_STRUCTURE_STORAGE,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
        ),
        (
            BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        ),
        (
            BufferUsage::SHADER_BINDING_TABLE,
            vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR,
        ),
        (
            BufferUsage::UNIFORM_TEXEL,
            vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER,
        ),
        (
            BufferUsage::STORAGE_TEXEL,
            vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER,
        ),
    ];
    for (ours, theirs) in pairs {
        if u.contains(ours) {
            r |= theirs;
        }
    }
    r
}

pub fn memory_location(l: MemoryLocation) -> gpu_allocator::MemoryLocation {
    match l {
        MemoryLocation::GpuOnly => gpu_allocator::MemoryLocation::GpuOnly,
        MemoryLocation::CpuToGpu => gpu_allocator::MemoryLocation::CpuToGpu,
        MemoryLocation::GpuToCpu => gpu_allocator::MemoryLocation::GpuToCpu,
    }
}

pub fn image_type(t: ImageType) -> vk::ImageType {
    match t {
        ImageType::Tex1d | ImageType::Tex1dArray => vk::ImageType::TYPE_1D,
        ImageType::Tex3d => vk::ImageType::TYPE_3D,
        ImageType::Tex2d | ImageType::Tex2dArray | ImageType::Cube | ImageType::CubeArray => {
            vk::ImageType::TYPE_2D
        }
    }
}

pub fn image_view_type(t: ImageViewType) -> vk::ImageViewType {
    match t {
        ImageViewType::Tex1d => vk::ImageViewType::TYPE_1D,
        ImageViewType::Tex1dArray => vk::ImageViewType::TYPE_1D_ARRAY,
        ImageViewType::Tex2d => vk::ImageViewType::TYPE_2D,
        ImageViewType::Tex2dArray => vk::ImageViewType::TYPE_2D_ARRAY,
        ImageViewType::Tex3d => vk::ImageViewType::TYPE_3D,
        ImageViewType::Cube => vk::ImageViewType::CUBE,
        ImageViewType::CubeArray => vk::ImageViewType::CUBE_ARRAY,
    }
}

pub fn image_layout(l: ImageLayout) -> vk::ImageLayout {
    match l {
        ImageLayout::Undefined => vk::ImageLayout::UNDEFINED,
        ImageLayout::General => vk::ImageLayout::GENERAL,
        ImageLayout::ShaderReadOnly => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        ImageLayout::ColorAttachment => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        ImageLayout::DepthStencilAttachment => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        ImageLayout::DepthStencilReadOnly => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        ImageLayout::DepthAttachmentStencilReadOnly => {
            vk::ImageLayout::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL
        }
        ImageLayout::DepthReadOnlyStencilAttachment => {
            vk::ImageLayout::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL
        }
        ImageLayout::TransferSrc => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        ImageLayout::TransferDst => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        ImageLayout::Present => vk::ImageLayout::PRESENT_SRC_KHR,
    }
}

pub fn filter(f: Filter) -> vk::Filter {
    match f {
        Filter::Nearest => vk::Filter::NEAREST,
        Filter::Linear => vk::Filter::LINEAR,
    }
}

pub fn mipmap_mode(m: MipmapMode) -> vk::SamplerMipmapMode {
    match m {
        MipmapMode::Nearest => vk::SamplerMipmapMode::NEAREST,
        MipmapMode::Linear => vk::SamplerMipmapMode::LINEAR,
    }
}

pub fn address_mode(a: AddressMode) -> vk::SamplerAddressMode {
    match a {
        AddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
        AddressMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
        AddressMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        AddressMode::ClampToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    }
}

pub fn shader_stage(s: ShaderStage) -> vk::ShaderStageFlags {
    match s {
        ShaderStage::Vertex => vk::ShaderStageFlags::VERTEX,
        ShaderStage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        ShaderStage::Compute => vk::ShaderStageFlags::COMPUTE,
        ShaderStage::RayGen => vk::ShaderStageFlags::RAYGEN_KHR,
        ShaderStage::RayMiss => vk::ShaderStageFlags::MISS_KHR,
        ShaderStage::RayClosestHit => vk::ShaderStageFlags::CLOSEST_HIT_KHR,
        ShaderStage::RayAnyHit => vk::ShaderStageFlags::ANY_HIT_KHR,
    }
}

pub fn descriptor_type(k: DescriptorKind) -> vk::DescriptorType {
    match k {
        DescriptorKind::Sampler => vk::DescriptorType::SAMPLER,
        DescriptorKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        DescriptorKind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
        DescriptorKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
        DescriptorKind::UniformBufferDynamic => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
        DescriptorKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        DescriptorKind::StorageBufferDynamic => vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
        DescriptorKind::UniformTexelBuffer => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        DescriptorKind::StorageTexelBuffer => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        DescriptorKind::AccelerationStructure => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
    }
}

pub fn blend_attachment(b: BlendMode) -> vk::PipelineColorBlendAttachmentState {
    let base = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .color_blend_op(vk::BlendOp::ADD)
        .alpha_blend_op(vk::BlendOp::ADD);
    match b {
        BlendMode::Opaque => base.blend_enable(false),
        BlendMode::PremultipliedAlpha => base
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .src_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_DST_ALPHA)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE),
        BlendMode::Alpha => base
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA),
        BlendMode::Additive => base
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE),
        BlendMode::MultiplyBySourceAlpha => base
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ZERO)
            .dst_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .src_alpha_blend_factor(vk::BlendFactor::ZERO)
            .dst_alpha_blend_factor(vk::BlendFactor::SRC_ALPHA),
    }
}

pub fn cull_mode(c: CullMode) -> vk::CullModeFlags {
    match c {
        CullMode::None => vk::CullModeFlags::NONE,
        CullMode::Back => vk::CullModeFlags::BACK,
        CullMode::Front => vk::CullModeFlags::FRONT,
    }
}

pub fn compare_op(c: CompareOp) -> vk::CompareOp {
    match c {
        CompareOp::Never => vk::CompareOp::NEVER,
        CompareOp::Less => vk::CompareOp::LESS,
        CompareOp::Equal => vk::CompareOp::EQUAL,
        CompareOp::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
        CompareOp::Greater => vk::CompareOp::GREATER,
        CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
        CompareOp::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
        CompareOp::Always => vk::CompareOp::ALWAYS,
    }
}
