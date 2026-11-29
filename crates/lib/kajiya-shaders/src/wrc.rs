//! The world radiance cache: a coarse grid of radiance probes traced from
//! the TLAS, and its debug "see through" view.
//!
//! Ported from kajiya's `wrc/*.hlsl` (Embark Studios, MIT OR Apache-2.0);
//! the grid math is `crate::shared::passes::wrc`. kajiya's frame
//! does not trace the cache (its `USE_WORLD_RADIANCE_CACHE` switches are
//! off and the atlas is a 1x1 dummy), so only its debug views read it.

pub mod intersect_probe_grid;
pub mod lookup;
pub mod trace_wrc;
pub mod wrc_see_through;

pub use intersect_probe_grid::wrc_intersect_probe_grid;
pub use lookup::{WrcFarField, WrcFarFieldQuery, lookup_wrc};
