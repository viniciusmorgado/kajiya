//! kajiya: a real-time global illumination renderer. A GPU scene, a G-buffer
//! rasterizer, deferred lighting, screen-space AO, temporal anti-aliasing
//! and post-processing, recorded into the render graph every frame.
//!
//! Every raster and compute pass and the ray-traced families in
//! [`passes::rt`] (sun shadows and their denoiser, the irradiance and world
//! radiance caches, ReSTIR diffuse GI and reflections, triangle light
//! sampling, the reference path tracer) keep the design of the original
//! kajiya (Embark Studios, MIT OR Apache-2.0). Without hardware ray tracing
//! the renderer follows the "ray tracing disabled" path.
//!
//! The crate re-exports the layers it is built on: [`backend`] (the Vulkan
//! device, `kajiya-backend`), [`rg`] (the render graph, `kajiya-rg`) and
//! [`shared`] (the CPU/GPU types, `kajiya-shared`).
//!
//! # Architecture
//!
//! ```text
//! kajiya
//! ├── settings     RendererSettings: every user knob, kajiya's defaults
//! ├── scene        GpuScene: vertex/mesh buffers, bindless set (set 1),
//! │                instances, BLAS/TLAS; MeshData packing
//! ├── frame        WorldFrameDesc, exposure state, TAA jitter
//! ├── camera       lens and camera matrices (reverse-Z)
//! ├── passes       one module per pass family (kajiya's `renderers`),
//! │   └── rt       ray-traced families and their fallbacks
//! └── world_renderer  WorldRenderer: owns the above, assembles the frame
//! ```
//!
//! The renderer never calls Vulkan itself: resources and the long-lived
//! descriptor sets come through the render graph ([`rg`])
//! and the device ([`backend`]), pipelines are described with
//! the device's descriptions, and shaders are the precompiled Rust-GPU
//! entry points of `kajiya-shaders` ([`shader_library`]), looked up by name
//! (`"taa::taa::taa_cs"`). CPU and GPU share every constant block through
//! [`crate::shared`].
//!
//! # Frame flow
//!
//! ```ignore
//! let mut renderer = Renderer::new(&device)?;               // render graph driver
//! let mut world = WorldRenderer::new(render_extent, output_extent, &device)?;
//! let mesh = world.add_mesh(&mesh_data, AddMeshOptions::default())?;
//! world.add_instance(mesh, Affine3A::IDENTITY)?;
//!
//! loop {
//!     let frame = WorldFrameDesc { camera_matrices, render_extent, sun_direction };
//!     let mut result = Ok(());
//!     renderer.prepare_frame(|rg| {
//!         result = world.prepare_render_graph(rg, &frame).map(|image| {
//!             let mut swapchain = rg.get_swap_chain(0, output_extent, format);
//!             passes::output::final_blit(rg, &image, &mut swapchain);
//!         });
//!     })?;
//!     result?;
//!     renderer.draw_frame(
//!         |constants| world.prepare_frame_constants(constants, &frame, dt),
//!         &mut [&mut swapchain],
//!     )?;
//!     world.retire_frame();
//! }
//! ```
//!
//! Within [`WorldRenderer::prepare_render_graph`], the standard frame is:
//! lookup tables (first frame only) → sky cube (procedural or IBL) and its
//! convolution → G-buffer raster (normal, packed material, velocity, depth)
//! → reprojection map → screen-space AO → ray-traced families (or their
//! fallbacks, see [`passes::rt`]) → deferred lighting → TAA (and upscaling) → motion blur →
//! post (bloom pyramid, luminance histogram, exposure, display transform).
//! [`WorldRenderer::prepare_frame_constants`] then fills set 2 (frame
//! constants, per-instance parameters, triangle lights), and
//! [`WorldRenderer::retire_frame`] advances the temporal state.
//!
//! # Adding a pass
//!
//! 1. Write the shader in `crates/lib/kajiya-shaders/src/<family>/` (binding
//!    `i` of set 0 is the `i`-th resource the pass binds; samplers at 32+
//!    named `sampler_<spec>`; uniform blocks become dynamic uniforms)
//!    and its constant struct in `kajiya-shared` (`passes::<family>`); the
//!    build script recompiles the shaders.
//! 2. Add a function (or a renderer struct, for temporal state) in
//!    [`passes`] that creates its outputs and records it with
//!    `SimpleRenderPass::new_compute(rg.add_pass(name), "<family>::<file>::<entry>")`,
//!    binding resources in the shader's binding order. Temporal images come
//!    from [`passes::temporal_image`] or [`passes::PingPongTemporalResource`].
//! 3. Call it from the frame in [`world_renderer`]; add its knobs to
//!    [`RendererSettings`].

#![deny(unsafe_code)]

pub mod assets;
pub mod camera;
mod error;
pub mod frame;
pub mod passes;
pub mod scene;
pub mod settings;
pub mod shader_library;
pub mod world_renderer;

pub use kajiya_backend as backend;
pub use kajiya_rg as rg;
pub use kajiya_shared as shared;

pub use camera::{CameraBodyMatrices, CameraLens, LookThroughCamera};
pub use error::RendererError;
pub use frame::{ExposureState, WorldFrameDesc};
pub use scene::{
    AddMeshOptions, BindlessImageHandle, InstanceId, MaterialDesc, MeshData, MeshId, TextureData,
    TextureRef,
};
pub use settings::{RenderMode, RendererSettings, ShadingMode};
pub use world_renderer::{WorldRenderer, WorldRendererOptions};

pub use crate::shared::camera::CameraMatrices;
