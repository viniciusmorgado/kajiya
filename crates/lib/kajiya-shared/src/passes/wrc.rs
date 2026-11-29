//! The world radiance cache: a fixed grid of radiance probes stored in an
//! octahedral atlas.
//!
//! Ported from kajiya's `wrc/wrc_settings.hlsl` (Embark Studios, MIT OR
//! Apache-2.0); kajiya's `renderers/wrc.rs` mirrors the same numbers by
//! hand, here both sides use these. The lookup (which samples the atlas)
//! is in `kajiya_shaders::wrc`.

use crate::glam::{IVec3, UVec2, UVec3, Vec3};
use crate::math::consts::M_CBRT_2;
use crate::math::frac_vec3;

/// Probes per axis.
pub const WRC_GRID_DIMS: IVec3 = IVec3::new(8, 3, 8);
/// Texels per side of one probe's octahedral map.
pub const WRC_PROBE_DIMS: i32 = 32;
/// Probes per row and column of the atlas.
pub const WRC_ATLAS_PROBE_COUNT: UVec2 = UVec2::new(16, 16);
/// World size of the grid (one unit per probe).
pub const WRC_GRID_WORLD_SIZE: Vec3 = Vec3::new(8.0, 3.0, 8.0);
/// Radius of the sphere a probe's parallax correction uses.
pub const WRC_MIN_TRACE_DIST: f32 = M_CBRT_2;

/// Total probe count.
pub const WRC_PROBE_COUNT: u32 = (WRC_GRID_DIMS.x * WRC_GRID_DIMS.y * WRC_GRID_DIMS.z) as u32;

/// Size of the radiance atlas in texels.
pub const WRC_ATLAS_EXTENT: [u32; 2] = [
    WRC_ATLAS_PROBE_COUNT.x * WRC_PROBE_DIMS as u32,
    WRC_ATLAS_PROBE_COUNT.y * WRC_PROBE_DIMS as u32,
];

/// The grid's center: hardcoded in kajiya (a spot in one of its test
/// scenes); kept for parity.
pub fn wrc_grid_center() -> Vec3 {
    Vec3::new(-3.378_669_7, 0.0, -37.032_25)
}

pub fn wrc_probe_center(probe_idx: IVec3) -> Vec3 {
    probe_idx.as_vec3() - WRC_GRID_DIMS.as_vec3() * 0.5 + Vec3::splat(0.5) + wrc_grid_center()
}

pub fn wrc_probe_idx_to_atlas_tile(probe_idx: u32) -> UVec2 {
    UVec2::new(
        probe_idx % WRC_ATLAS_PROBE_COUNT.x,
        probe_idx / WRC_ATLAS_PROBE_COUNT.x,
    )
}

pub fn wrc_probe_idx_to_coord(probe_idx: u32) -> UVec3 {
    let dims = WRC_GRID_DIMS.as_uvec3();
    UVec3::new(
        probe_idx % dims.x,
        (probe_idx / dims.x) % dims.y,
        probe_idx / (dims.x * dims.y),
    )
}

pub fn probe_coord_to_idx(probe_coord: UVec3) -> u32 {
    let dims = WRC_GRID_DIMS.as_uvec3();
    probe_coord.x + probe_coord.y * dims.x + probe_coord.z * (dims.x * dims.y)
}

pub fn wrc_world_pos_to_coord(pos: Vec3) -> IVec3 {
    (pos - wrc_grid_center() + WRC_GRID_DIMS.as_vec3() * 0.5)
        .floor()
        .as_ivec3()
}

pub fn wrc_world_pos_to_interp_frac(pos: Vec3) -> Vec3 {
    frac_vec3(pos - wrc_grid_center() + WRC_GRID_DIMS.as_vec3() * 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_indices_round_trip() {
        for idx in 0..WRC_PROBE_COUNT {
            assert_eq!(probe_coord_to_idx(wrc_probe_idx_to_coord(idx)), idx);
            let tile = wrc_probe_idx_to_atlas_tile(idx);
            assert!(tile.x < WRC_ATLAS_PROBE_COUNT.x && tile.y < WRC_ATLAS_PROBE_COUNT.y);
        }
        let center = wrc_probe_center(IVec3::new(2, 1, 5));
        assert_eq!(wrc_world_pos_to_coord(center), IVec3::new(2, 1, 5));
    }
}
