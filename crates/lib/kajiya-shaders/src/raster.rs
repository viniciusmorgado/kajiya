//! G-buffer rasterization of the scene meshes.
//!
//! Ported from kajiya's `raster_simple_vs.hlsl` and `raster_simple_ps.hlsl`
//! (Embark Studios, MIT OR Apache-2.0). Vertices are fetched from the
//! bindless vertex buffer by `vertex_index` (no vertex input attributes);
//! the index buffer is the same buffer, bound at the mesh's index offset.
//!
//! Bindings: set 0 binding 0 `instance_transforms_dyn` (one
//! [`InstanceTransform`] per draw, a dynamic storage buffer); set 1 the
//! bindless meshes, vertices and textures; set 2 the frame constants;
//! push constants [`RasterConstants`].
//!
//! [`InstanceTransform`]: crate::shared::passes::raster::InstanceTransform
//! [`RasterConstants`]: crate::shared::passes::raster::RasterConstants

pub mod raster_simple;
