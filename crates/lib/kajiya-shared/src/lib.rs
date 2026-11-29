//! CPU/GPU contract of the kajiya renderer.
//!
//! Every struct the CPU writes into a GPU buffer, and every piece of math both
//! sides must agree on (packing, hashing, sampling), lives here once. The
//! renderer uses this crate with std on the CPU; the Rust-GPU shader crate
//! (`kajiya-shaders`) depends on it and compiles it for SPIR-V, so there is no
//! hand-written mirror to keep in sync.
//!
//! Nothing here depends on a graphics API.
//!
//! Layout rules:
//! - every GPU-visible struct is `#[repr(C)]` and its size is a multiple of
//!   16 bytes when it is used in a uniform buffer;
//! - on the CPU those structs implement `bytemuck::Pod`, which also proves
//!   at compile time that they have no hidden padding;
//! - `layout` holds `const` size/offset assertions for the structs the
//!   renderer uploads.
//!
//! The GPU-independent part of the original HLSL include library is ported
//! here as well (BRDFs, spherical harmonics, reservoirs, color spaces,
//! atmosphere, ...), so it can be unit tested on the CPU; helpers that need
//! images, samplers or the TLAS are in the shader crate (`util`).

#![cfg_attr(target_arch = "spirv", no_std)]
#![deny(unsafe_code)]

#[cfg(target_arch = "spirv")]
pub use spirv_std::glam;

#[cfg(not(target_arch = "spirv"))]
pub use glam;

pub mod atmosphere;
pub mod bilinear;
pub mod blue_noise;
pub mod brdf;
pub mod camera;
pub mod color;
pub mod constants;
pub mod cube_map;
pub mod curve;
pub mod frame_constants;
pub mod gbuffer;
pub mod hash;
pub mod layered_brdf;
pub mod layout;
pub mod lights;
pub mod math;
pub mod mesh;
pub mod morton;
pub mod pack;
pub mod passes;
pub mod ray_cone;
pub mod render_overrides;
pub mod reservoir;
pub mod rt;
pub mod sampling;
pub mod sh;
pub mod soft_color_clamp;
pub mod sun;
pub mod view_constants;
pub mod view_ray;
pub mod working_color_space;

/// `use crate::prelude::*;` brings glam and the float
/// methods (`sqrt`, `exp2`, ...) that `no_std` targets get from `num_traits`.
pub mod prelude {
    pub use crate::glam::*;
    pub use crate::math::FloatExt;
    #[cfg(target_arch = "spirv")]
    pub use spirv_std::num_traits::Float;
}
