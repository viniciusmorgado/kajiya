//! The kajiya render graph: a frame is described as a list of passes that
//! declare how they access resources; the graph creates the transient
//! resources, inserts the barriers between passes and records everything into
//! command buffers.
//!
//! Derived from the original `kajiya-rg` (Embark Studios, MIT OR Apache-2.0),
//! ported from `vk-sync` to [`AccessType`](kajiya_backend::AccessType) with synchronization2
//! barriers, from render passes to dynamic rendering, from runtime shader
//! compilation to the offline shader library, and with optional presentation.
//!
//! # Lifecycle of a frame
//!
//! 1. **Record** ([`Renderer::prepare_frame`]): user code receives a
//!    [`TemporalRenderGraph`] (a [`RenderGraph`] plus persistent resources)
//!    and adds passes with [`RenderGraph::add_pass`]. A pass declares every
//!    resource it touches through its [`PassBuilder`]
//!    ([`PassBuilder::read`], [`PassBuilder::write`], [`PassBuilder::raster`]
//!    ...) and receives typed references ([`Ref`]) it may use when it runs.
//!    Nothing touches the GPU yet; resources are only [`Handle`]s.
//! 2. **Compile** ([`RenderGraph::compile`]): the graph derives the usage
//!    flags of every transient resource from the declared accesses and fetches
//!    (or creates) the pipelines its passes registered from the
//!    [`PipelineCache`].
//! 3. **Execute** ([`Renderer::draw_frame`]): transient resources are taken
//!    from the [`TransientResourceCache`] (or created), then passes are
//!    recorded in order. Before each pass, every resource it declared is
//!    transitioned from its tracked access to the declared one
//!    ([`sync`]). Passes before the first use of a swapchain image go to a
//!    first command buffer, submitted before any swapchain image is acquired;
//!    the remaining passes go to a second one that waits for the acquisitions
//!    and signals presentation. Offscreen frames use a single command buffer.
//! 4. **Retire**: the executed graph becomes a [`RetiredRenderGraph`]. It
//!    knows the final access of every resource: temporal resources keep it for
//!    the next frame, transient resources go back to the cache, and exported
//!    resources are handed to the caller in [`FrameOutput`].
//!
//! # Resource states and barriers
//!
//! The graph tracks one [`AccessType`](kajiya_backend::AccessType) per resource. Every
//! declared access is either always synchronized (writes) or synchronized
//! only when the access type changes (reads, [`PassBuilder::write_no_sync`]).
//! A barrier carries the previous and next access; the backend derives stages,
//! access masks and image layouts from them. The first barrier of a freshly
//! created or recycled transient image discards its contents. Resources first
//! used before presentation are transitioned up front, at the start of the
//! frame, which removes bubbles with temporal resources.
//!
//! # Temporal resources
//!
//! [`TemporalRenderGraph::get_or_create_temporal`] returns a resource that
//! survives the frame under a string key. It is created on first use and
//! imported in its last access state on later frames; each key may be taken
//! once per frame.
//!
//! # Adding a pass
//!
//! For compute and ray tracing work, [`SimpleRenderPass`] covers the common
//! case: bindings of set 0 follow the order of the builder calls.
//!
//! ```ignore
//! let mut output = rg.create(ImageDesc::new_2d(Format::R16G16B16A16Sfloat, extent));
//! SimpleRenderPass::new_compute(rg.add_pass("blur"), "post::blur::blur_cs")
//!     .read(&input)        // binding 0
//!     .write(&mut output)  // binding 1
//!     .dispatch(output.desc().extent);
//! ```
//!
//! Anything else uses [`RenderGraph::add_pass`] directly: declare accesses,
//! register pipelines, then [`PassBuilder::render`] with a closure that binds
//! pipelines through [`RenderPassApi`] and records commands into
//! [`RenderPassApi::cb`]. See [`imageops`] for minimal examples.
//!
//! # Descriptor sets
//!
//! Set 0 holds the pass bindings. Set 2 holds the per-frame constants
//! ([`renderer::FrameConstantsLayout`]) and is bound automatically whenever a
//! pipeline uses it. Other sets with a fixed layout (the bindless set 1) are
//! declared in [`RenderGraph::predefined_descriptor_set_layouts`] and bound
//! with `raw_descriptor_set`.

#![deny(unsafe_code)]

mod error;
mod graph;
mod hl;
pub mod imageops;
mod pass_api;
mod pass_builder;
mod pipeline_cache;
pub mod renderer;
mod resource;
mod resource_registry;
pub mod sync;
mod temporal;
mod transient_resource_cache;

pub use error::RenderGraphError;
pub use graph::*;
pub use hl::*;
pub use pass_api::*;
pub use pass_builder::*;
pub use pipeline_cache::{PipelineCache, PredefinedDescriptorSet};
pub use renderer::{DrawFrameTimes, FrameConstantsLayout, FrameOutput, Renderer};
pub use resource::*;
pub use resource_registry::ResourceRegistry;
pub use sync::{PassResourceAccessSyncType, PassResourceAccessType};
pub use temporal::*;
pub use transient_resource_cache::TransientResourceCache;
