//! Rust-GPU shaders of the kajiya renderer.
//!
//! Each module mirrors a pass family of the renderer (`kajiya`). Entry points
//! are referenced by the full path of their definition inside this crate, e.g.
//! `"post::blur::blur_cs"`; re-exports do not change it.
//!
//! Binding conventions (shared with `kajiya-backend`):
//! - set 0: per-pass resources, bound in declaration order (binding `i` is
//!   the `i`-th resource the pass binds); immutable samplers use bindings 32+
//!   and are named `sampler_<spec>` (e.g. `sampler_llr`);
//! - `#[spirv(uniform)]` blocks are bound as dynamic uniform buffers from the
//!   per-frame constants ring;
//! - set 1: bindless meshes, vertices and textures; set 2: frame constants;
//!   set 3: the TLAS.
//!
//! Shared structs and math come from `kajiya-shared`, re-exported here as
//! [`shared`], so the GPU and the CPU compile the same code.
//!
//! Ported from kajiya's original HLSL shaders and its first Rust-GPU shaders
//! (Embark Studios, MIT OR Apache-2.0); see `THIRD_PARTY_NOTICES.md`.

#![cfg_attr(target_arch = "spirv", no_std)]
#![allow(clippy::too_many_arguments)]

pub use kajiya_shared as shared;

pub mod util;

pub mod dof;
pub mod half_res;
pub mod ibl;
pub mod ircache;
pub mod lighting;
pub mod lut;
pub mod motion_blur;
pub mod output;
pub mod post;
pub mod prefix_scan;
pub mod raster;
pub mod reprojection;
pub mod rt;
pub mod rtdgi;
pub mod rtr;
pub mod shadow_denoise;
pub mod sky;
pub mod ssgi;
pub mod taa;
pub mod ui;
pub mod wrc;
