//! The irradiance cache: camera-centered cascades of irradiance probes,
//! allocated on demand by the lookups of its consumers (diffuse GI,
//! reflections, the lighting pass, the cache's own tracer), aged,
//! compacted, traced and summed up into SH every frame.
//!
//! Ported from kajiya's `ircache/*.hlsl` (Embark Studios, MIT OR
//! Apache-2.0). This module holds the bindings (`bindings.hlsl`); the
//! lookup is [`lookup`], and the resource-free part (grid, sampling
//! sequence, SH evaluation, constants) is
//! `crate::shared::passes::ircache`.

pub mod age_ircache_entries;
pub mod clear_ircache_pool;
pub mod ircache_compact_entries;
pub mod ircache_validate;
pub mod lookup;
pub mod prepare_age_dispatch_args;
pub mod prepare_trace_dispatch_args;
pub mod reset_entry;
pub mod scroll_cascades;
pub mod sum_up_irradiance;
pub mod trace_accessibility;
pub mod trace_common;
pub mod trace_irradiance;

pub use lookup::{
    IrcacheLookupMaybeAllocate, IrcacheLookupParams, ircache_lookup, pack_vertex, unpack_vertex,
};

use crate::shared::prelude::*;

/// The nine buffers kajiya's `DEFINE_IRCACHE_BINDINGS` declares, in its
/// order. An entry point declares them as consecutive set 0 bindings (the
/// renderer binds them with `IrcacheRenderState`, see its
/// `passes::rt::ircache`) and gathers them here:
///
/// ```ignore
/// #[spirv(storage_buffer, descriptor_set = 0, binding = N)] ircache_meta_buf: &mut [u32],
/// #[spirv(storage_buffer, descriptor_set = 0, binding = N + 1)] ircache_pool_buf: &mut [u32],
/// #[spirv(storage_buffer, descriptor_set = 0, binding = N + 2)] ircache_reposition_proposal_buf: &mut [Vec4],
/// #[spirv(storage_buffer, descriptor_set = 0, binding = N + 3)] ircache_reposition_proposal_count_buf: &mut [u32],
/// #[spirv(storage_buffer, descriptor_set = 0, binding = N + 4)] ircache_grid_meta_buf: &mut [u32],
/// #[spirv(storage_buffer, descriptor_set = 0, binding = N + 5)] ircache_entry_cell_buf: &mut [u32],
/// #[spirv(storage_buffer, descriptor_set = 0, binding = N + 6)] ircache_spatial_buf: &[Vec4],
/// #[spirv(storage_buffer, descriptor_set = 0, binding = N + 7)] ircache_irradiance_buf: &[Vec4],
/// #[spirv(storage_buffer, descriptor_set = 0, binding = N + 8)] ircache_life_buf: &mut [u32],
/// ```
///
/// Byte-address buffers of kajiya are `u32` slices (index = byte offset /
/// 4); `VertexPacked` buffers are `Vec4` slices (position, and the packed
/// normal's bits in `w`).
pub struct IrcacheBuffers<'a> {
    /// Counters, see `crate::shared::passes::ircache::meta`.
    pub meta_buf: &'a mut [u32],
    /// Free entry indices.
    pub pool_buf: &'a mut [u32],
    pub reposition_proposal_buf: &'a mut [Vec4],
    pub reposition_proposal_count_buf: &'a mut [u32],
    /// Two words per grid cell: the entry index and the flags.
    pub grid_meta_buf: &'a mut [u32],
    pub entry_cell_buf: &'a mut [u32],
    pub spatial_buf: &'a [Vec4],
    /// `IRCACHE_IRRADIANCE_STRIDE` SH (one per color channel) per entry.
    pub irradiance_buf: &'a [Vec4],
    pub life_buf: &'a mut [u32],
}
