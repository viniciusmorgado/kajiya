//! The Vulkan device: what the render graph and the renderer describe, and
//! the Vulkan objects that execute it.
//!
//! Two kinds of items live here:
//!
//! - **Descriptions**, plain data the layers above use to ask for resources
//!   and pipelines ([`BufferDesc`], [`ImageDesc`], [`ComputePipelineDesc`],
//!   [`AccessType`], [`Format`], [`ShaderLibrary`], ...). They name no
//!   Vulkan type, so the render graph and the renderer stay readable and the
//!   vocabulary can be shared by another backend later.
//! - **Device objects**, built from those descriptions: [`Device`],
//!   [`Buffer`], [`Image`], pipelines, acceleration structures, swapchains,
//!   and a small, safe command recording API ([`command::CommandBuffer`]),
//!   so the layers above never see a raw Vulkan handle.
//!
//! This is the only crate of the renderer that uses `ash`.
//!
//! Baseline: Vulkan 1.3 (dynamic rendering, synchronization2, timeline
//! semaphores, buffer device address, descriptor indexing). Hardware ray
//! tracing is enabled when the device exposes the KHR ray tracing extensions.
//!
//! Resource lifetime: resources are reference counted. When the last
//! reference drops, the API objects go to a release queue tagged with the
//! timeline value of the latest submission; they are destroyed once the GPU
//! has passed that value ([`logical_device::Device::retire`]).
//!
//! # Safety
//!
//! Every Vulkan call is unsafe, so this is the only crate of the renderer
//! where `unsafe` code is allowed. The invariants it keeps:
//! - a handle is destroyed only after the GPU finished every submission that
//!   may use it (release queue + timeline semaphore, or `device_wait_idle`);
//! - mapped memory is written only through bounds-checked slices;
//! - descriptor writes reference resources the caller keeps alive for the
//!   duration of the command buffer (the render graph owns them for the
//!   frame).
//!
//! Derived from the original `kajiya-backend` (Embark Studios, MIT OR
//! Apache-2.0), ported from ash 0.33 to ash 0.38, from render passes to
//! dynamic rendering, from `vk-sync` to synchronization2, and from runtime
//! shader compilation to the offline shader library; its Vulkan enums are
//! replaced by the descriptions above.

pub mod access;
pub mod barrier;
pub mod bindless;
pub mod buffer;
pub mod command;
pub mod convert;
pub mod dynamic_constants;
pub mod error;
pub mod format;
pub mod image;
pub mod instance;
pub mod logical_device;
pub mod physical_device;
pub mod pipeline;
pub mod profiler;
pub mod ray_tracing;
pub mod release;
pub mod sampler;
pub mod shader;
pub mod surface;
pub mod swapchain;

pub use access::{AccessType, ImageLayout};
pub use buffer::{Buffer, BufferDesc, BufferUsage, MemoryLocation};
pub use command::CommandBuffer;
pub use error::BackendError;
pub use format::{Format, FormatAspect};
pub use image::{
    Image, ImageDesc, ImageFlags, ImageType, ImageUsage, ImageView, ImageViewDesc, ImageViewType,
};
pub use instance::Instance;
pub use logical_device::{Device, DeviceCapabilities, DeviceDesc, ImageSubResourceData};
pub use pipeline::{
    BlendMode, CompareOp, ComputePipeline, ComputePipelineDesc, CullMode, DepthState,
    DescriptorSetLayoutOpts, DescriptorSetOpts, RasterPipeline, RasterPipelineDesc,
    RayTracingPipelineDesc, ShaderStage, VertexAttribute,
};
pub use profiler::{CommandStats, FrameEvents, GpuFrameProfile, GpuScope, GpuScopeTime};
pub use ray_tracing::{RayTracingAcceleration, RayTracingPipeline};
pub use sampler::{AddressMode, Filter, MipmapMode, SamplerDesc};
pub use shader::{
    DescriptorBinding, DescriptorCount, DescriptorKind, DescriptorSetInfo, ShaderLibrary,
    ShaderModuleInfo, ShaderSource,
};
pub use surface::Surface;
pub use swapchain::{Swapchain, SwapchainDesc, SwapchainImage};

/// Maximum number of descriptor sets a pipeline may use.
pub const MAX_DESCRIPTOR_SETS: usize = 4;

/// Maximum number of color attachments of a raster pass.
pub const MAX_COLOR_ATTACHMENTS: usize = 8;
