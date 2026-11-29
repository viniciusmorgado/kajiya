//! Compile-time settings shared by the renderer and its shaders.
//!
//! In kajiya these were `#define`s in HLSL headers, duplicated by hand on the
//! Rust side. Keeping them here makes the CPU and the GPU agree by
//! construction. Changing one of them requires recompiling the shaders.

/// Number of irradiance cache cascades.
pub const IRCACHE_CASCADE_COUNT: usize = 12;
/// Voxels per side of one irradiance cache cascade.
pub const IRCACHE_CASCADE_SIZE: u32 = 32;
/// World size of a voxel in the first irradiance cache cascade.
pub const IRCACHE_GRID_CELL_DIAMETER: f32 = 0.16 * 0.125;
/// Upper bound of live irradiance cache entries.
pub const MAX_IRCACHE_ENTRIES: u32 = 1024 * 64;
/// Upper bound of meshes the GPU scene can reference.
pub const MAX_GPU_MESHES: u32 = 1024;
/// Binding index of the bindless texture array in the bindless set.
pub const BINDLESS_TEXTURES_BINDING_INDEX: u32 = 3;

/// Descriptor set numbers. Must match the render graph of each backend.
pub mod sets {
    /// Per-pass resources.
    pub const PASS: u32 = 0;
    /// Bindless meshes, vertices and textures.
    pub const BINDLESS: u32 = 1;
    /// Frame constants and per-frame dynamic buffers.
    pub const FRAME: u32 = 2;
    /// Ray tracing acceleration structure.
    pub const TLAS: u32 = 3;
}

/// Bindings of the bindless set ([`sets::BINDLESS`]) and the fixed slots
/// of the bindless texture array, as in kajiya's `bindless.hlsl` and
/// `bindless_textures.hlsl`.
pub mod bindless {
    /// `MeshDescriptor` storage buffer.
    pub const MESHES_BINDING: u32 = 0;
    /// Vertex data, a byte-address (`u32`) storage buffer.
    pub const VERTICES_BINDING: u32 = 1;
    /// `Vec4` size (w, h, 1/w, 1/h) of every bindless texture.
    pub const TEXTURE_SIZES_BINDING: u32 = 2;
    /// The bindless texture array.
    pub const TEXTURES_BINDING: u32 = super::BINDLESS_TEXTURES_BINDING_INDEX;

    /// Pre-integrated FG table of the GGX BRDF.
    pub const LUT_BRDF_FG: u32 = 0;
    /// 256x256 RGBA8 blue noise.
    pub const LUT_BLUE_NOISE_256_LDR_RGBA_0: u32 = 1;
    /// Bezold-Brücke hue shift table of the display transform.
    pub const LUT_BEZOLD_BRUCKE: u32 = 2;
}

/// Bindings of the frame set ([`sets::FRAME`]), as in kajiya's
/// `frame_constants.hlsl`.
pub mod frame_bindings {
    /// `FrameConstants` uniform buffer.
    pub const FRAME_CONSTANTS: u32 = 0;
    /// `InstanceDynamicConstants` storage buffer.
    pub const INSTANCE_DYNAMIC_PARAMETERS: u32 = 1;
    /// `TriangleLight` storage buffer.
    pub const TRIANGLE_LIGHTS: u32 = 2;
}

/// Material flags (`MaterialDescriptor::flags`).
pub mod material_flags {
    pub const EMISSIVE_USED_AS_LIGHT: u32 = 1;
}
