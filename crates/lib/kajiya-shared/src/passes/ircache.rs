//! The irradiance cache: settings, the cascaded grid, the sampling
//! sequence of the probes, and the SH evaluation used by the lookups.
//!
//! Ported from kajiya's `ircache/ircache_constants.hlsl`,
//! `ircache_grid.hlsl`, `ircache_sampler_common.inc.hlsl` and the
//! resource-free part of `lookup.hlsl` (Embark Studios, MIT OR
//! Apache-2.0). The buffer-touching lookup is in
//! `kajiya_shaders::ircache`.
//!
//! The cascade sizes are in [`crate::constants`]
//! (`IRCACHE_CASCADE_COUNT`, `IRCACHE_CASCADE_SIZE`,
//! `IRCACHE_GRID_CELL_DIAMETER`, `MAX_IRCACHE_ENTRIES`) since the CPU
//! needs them too.

use crate::constants::{IRCACHE_CASCADE_COUNT, IRCACHE_CASCADE_SIZE, IRCACHE_GRID_CELL_DIAMETER};
use crate::frame_constants::FrameConstants;
use crate::glam::{IVec3, UVec2, UVec3, Vec2, Vec3, Vec4, Vec4Swizzles};
use crate::hash::hash1;
use crate::pack::octa_decode;
use crate::sampling::r2_sequence;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

pub const IRCACHE_USE_TRILINEAR: bool = false;
pub const IRCACHE_USE_POSITION_VOTING: bool = true;
pub const IRCACHE_USE_UNIFORM_VOTING: bool = true;
pub const IRCACHE_FREEZE: bool = false;
pub const IRCACHE_USE_SPHERICAL_HARMONICS: bool = true;

/// Byte offsets of the counters in the meta buffer.
pub mod meta {
    /// The allocation count frozen when the ray tracing dispatch arguments
    /// are prepared.
    pub const TRACING_ALLOC_COUNT: u32 = 0;
    pub const ENTRY_COUNT: u32 = 2 * 4;
    pub const ALLOC_COUNT: u32 = 3 * 4;
}

/// Flags of a grid cell (second word of the cell's `uint2`).
pub const IRCACHE_ENTRY_META_OCCUPIED: u32 = 1;
pub const IRCACHE_ENTRY_META_JUST_ALLOCATED: u32 = 2;

pub const IRCACHE_ENTRY_LIFE_RECYCLE: u32 = 0x800_0000;
pub const IRCACHE_ENTRY_LIFE_RECYCLED: u32 = IRCACHE_ENTRY_LIFE_RECYCLE + 1;

pub const IRCACHE_ENTRY_LIFE_PER_RANK: u32 = 4;
pub const IRCACHE_ENTRY_RANK_COUNT: u32 = 3;

pub fn is_ircache_entry_life_valid(life: u32) -> bool {
    life < IRCACHE_ENTRY_LIFE_PER_RANK * IRCACHE_ENTRY_RANK_COUNT
}

pub fn ircache_entry_life_to_rank(life: u32) -> u32 {
    life / IRCACHE_ENTRY_LIFE_PER_RANK
}

pub fn ircache_entry_life_for_rank(rank: u32) -> u32 {
    rank * IRCACHE_ENTRY_LIFE_PER_RANK
}

pub const IRCACHE_OCTA_DIMS: u32 = 4;
pub const IRCACHE_OCTA_DIMS2: u32 = IRCACHE_OCTA_DIMS * IRCACHE_OCTA_DIMS;
/// `Vec4`s per entry in the irradiance buffer (one SH per color channel).
pub const IRCACHE_IRRADIANCE_STRIDE: u32 = 3;
/// `Vec4`s per entry in the auxiliary buffer: per octahedral texel, a
/// reservoir, its radiance, and two more slots used by the tracer.
pub const IRCACHE_AUX_STRIDE: u32 = 4 * IRCACHE_OCTA_DIMS2;

pub const IRCACHE_SAMPLES_PER_FRAME: u32 = 4;
pub const IRCACHE_VALIDATION_SAMPLES_PER_FRAME: u32 = 4;
pub const IRCACHE_RESTIR_M_CLAMP: u32 = 30;

/// Words `ircache::clear_ircache_pool::clear_buffer_cs` clears per row of
/// its dispatch (`[CLEAR_BUFFER_ROW_WORDS, rows, 1]`), keeping the group
/// count of each dimension within Vulkan's guaranteed 65535.
pub const CLEAR_BUFFER_ROW_WORDS: u32 = 64 * 1024;

/// Offset cells half a cell along the normal (so queries can reach the
/// edge of a cascade, one cell is reserved).
pub const IRCACHE_USE_NORMAL_BASED_CELL_OFFSET: bool = true;

/// Maximum number of entries an [`IrcacheLookup`] blends.
pub const IRCACHE_LOOKUP_MAX: usize = 1;

/// A cell of the cascaded grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IrcacheCoord {
    pub coord: UVec3,
    pub cascade: u32,
}

impl IrcacheCoord {
    pub fn from_coord_cascade(coord: UVec3, cascade: u32) -> Self {
        Self {
            coord: coord.min(UVec3::splat(IRCACHE_CASCADE_SIZE - 1)),
            cascade: cascade.min(IRCACHE_CASCADE_COUNT as u32 - 1),
        }
    }

    /// Index of the cell in the grid buffers.
    pub fn cell_idx(&self) -> u32 {
        self.coord.x
            + self.coord.y * IRCACHE_CASCADE_SIZE
            + self.coord.z * IRCACHE_CASCADE_SIZE * IRCACHE_CASCADE_SIZE
            + self.cascade * IRCACHE_CASCADE_SIZE * IRCACHE_CASCADE_SIZE * IRCACHE_CASCADE_SIZE
    }
}

/// The cascade covering `local_pos` (relative to the grid center).
pub fn ws_local_pos_to_cascade_idx(local_pos: Vec3, reserved_cells: u32) -> u32 {
    let fcoord = local_pos / IRCACHE_GRID_CELL_DIAMETER;
    let max_coord = fcoord.x.abs().max(fcoord.y.abs().max(fcoord.z.abs()));
    let cascade_float = (max_coord / (IRCACHE_CASCADE_SIZE / 2 - reserved_cells) as f32).log2();
    cascade_float
        .max(0.0)
        .ceil()
        .clamp(0.0, (IRCACHE_CASCADE_COUNT - 1) as f32) as u32
}

/// The cell of a world-space point; `jitter` (in cells, zero for none)
/// interpolates stochastically.
pub fn ws_pos_to_ircache_coord(
    frame_constants: &FrameConstants,
    mut pos: Vec3,
    normal: Vec3,
    jitter: Vec3,
) -> IrcacheCoord {
    let center = frame_constants.ircache_grid_center.xyz();

    let reserved_cells = if IRCACHE_USE_NORMAL_BASED_CELL_OFFSET {
        1
    } else {
        0
    };

    let mut cell_offset = Vec3::ZERO;

    // Stochastic interpolation (a no-op if the jitter is zero).
    {
        let cascade = ws_local_pos_to_cascade_idx(pos - center, reserved_cells);
        let cell_diameter = IRCACHE_GRID_CELL_DIAMETER * (1u32 << cascade) as f32;
        pos += cell_diameter * jitter;
    }

    let cascade = ws_local_pos_to_cascade_idx(pos - center, reserved_cells);
    let cell_diameter = IRCACHE_GRID_CELL_DIAMETER * (1u32 << cascade) as f32;

    let cascade_origin = frame_constants.ircache_cascades[cascade as usize]
        .origin
        .xyz();

    if IRCACHE_USE_NORMAL_BASED_CELL_OFFSET {
        cell_offset += normal * cell_diameter * 0.5;
    }

    let coord = ((pos + cell_offset) / cell_diameter).floor().as_ivec3() - cascade_origin;

    IrcacheCoord {
        cascade,
        coord: coord
            .clamp(IVec3::ZERO, IVec3::splat(IRCACHE_CASCADE_SIZE as i32 - 1))
            .as_uvec3(),
    }
}

pub fn ircache_grid_cell_diameter_in_cascade(cascade: u32) -> f32 {
    IRCACHE_GRID_CELL_DIAMETER * (1u32 << cascade) as f32
}

/// Length of the R2 sequence the probe samples cycle through.
pub const SAMPLER_SEQUENCE_LENGTH: u32 = 1024;

/// One sample of a probe: its octahedral texel and a random number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleParams {
    pub value: u32,
}

impl SampleParams {
    pub fn from_spf_entry_sample_frame(
        samples_per_frame: u32,
        entry_idx: u32,
        sample_idx: u32,
        frame_idx: u32,
    ) -> Self {
        let period = IRCACHE_OCTA_DIMS2 / samples_per_frame;

        let mut xy = sample_idx * period + (frame_idx % period);

        // Checkerboard.
        xy ^= (xy & 4) >> 2;

        Self {
            value: xy
                .wrapping_add(((frame_idx << 16) ^ entry_idx).wrapping_mul(IRCACHE_OCTA_DIMS2)),
        }
    }

    pub fn from_raw(raw: u32) -> Self {
        Self { value: raw }
    }

    pub fn raw(&self) -> u32 {
        self.value
    }

    pub fn octa_idx(&self) -> u32 {
        self.value % IRCACHE_OCTA_DIMS2
    }

    pub fn octa_quant(&self) -> UVec2 {
        let oi = self.octa_idx();
        UVec2::new(oi % IRCACHE_OCTA_DIMS, oi / IRCACHE_OCTA_DIMS)
    }

    pub fn rng(&self) -> u32 {
        hash1(self.value >> 4)
    }

    pub fn octa_uv(&self) -> Vec2 {
        let oq = self.octa_quant();
        let r = self.rng();
        let urand = r2_sequence(r % SAMPLER_SEQUENCE_LENGTH);
        (oq.as_vec2() + urand) / 4.0
    }

    /// The direction of the sample (with the octahedral distortion).
    pub fn direction(&self) -> Vec3 {
        octa_decode(self.octa_uv())
    }
}

/// The entries a lookup blends.
#[derive(Clone, Copy, Debug)]
pub struct IrcacheLookup {
    pub entry_idx: [u32; IRCACHE_LOOKUP_MAX],
    pub weight: [f32; IRCACHE_LOOKUP_MAX],
    pub count: u32,
}

pub fn eval_sh_simplified(sh: Vec4, normal: Vec3) -> f32 {
    let lobe_sh = Vec4::new(
        0.8862,
        1.0233 * normal.x,
        1.0233 * normal.y,
        1.0233 * normal.z,
    );
    sh.dot(lobe_sh)
}

/// Geomerics' non-linear reconstruction of diffuse lighting from L1 SH
/// ("Reconstructing Diffuse Lighting from Spherical Harmonic Data").
///
/// Unlike kajiya, the degenerate cases (no light, or no directionality)
/// are handled explicitly instead of producing a NaN that HLSL's `max`
/// would later hide.
pub fn eval_sh_geometrics(sh: Vec4, normal: Vec3) -> f32 {
    let r0 = sh.x;
    if r0 <= 0.0 {
        return 0.0;
    }
    let r1 = 0.5 * Vec3::new(sh.y, sh.z, sh.w);
    let len_r1 = r1.length();
    if len_r1 <= 0.0 {
        return r0;
    }

    let q = 0.5 * (1.0 + (r1 / len_r1).dot(normal));

    let p = 1.0 + 2.0 * len_r1 / r0;
    let a = (1.0 - len_r1 / r0) / (1.0 + len_r1 / r0);

    r0 * (a + (1.0 - a) * (p + 1.0) * q.powf(p))
}

pub fn eval_sh_nope(sh: Vec4, _normal: Vec3) -> f32 {
    sh.x / (0.282095 * 4.0)
}

/// The SH evaluation of the lookups (kajiya's `eval_sh`).
pub fn eval_sh(sh: Vec4, normal: Vec3) -> f32 {
    if IRCACHE_USE_SPHERICAL_HARMONICS {
        eval_sh_geometrics(sh, normal)
    } else {
        eval_sh_nope(sh, normal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_constants() -> FrameConstants {
        let mut fc: FrameConstants = bytemuck::Zeroable::zeroed();
        for (cascade, c) in fc.ircache_cascades.iter_mut().enumerate() {
            let cell = ircache_grid_cell_diameter_in_cascade(cascade as u32);
            let center = (Vec3::ZERO / cell).floor().as_ivec3();
            c.origin = (center - IVec3::splat(IRCACHE_CASCADE_SIZE as i32 / 2)).extend(0);
        }
        fc
    }

    #[test]
    fn cascades_grow_with_distance() {
        assert_eq!(ws_local_pos_to_cascade_idx(Vec3::ZERO, 1), 0);
        let near = ws_local_pos_to_cascade_idx(Vec3::new(0.1, 0.0, 0.0), 1);
        let far = ws_local_pos_to_cascade_idx(Vec3::new(10.0, 0.0, 0.0), 1);
        assert!(far > near);
        assert_eq!(
            ws_local_pos_to_cascade_idx(Vec3::splat(1e9), 1),
            IRCACHE_CASCADE_COUNT as u32 - 1
        );
    }

    #[test]
    fn coords_stay_in_the_grid() {
        let fc = frame_constants();
        for p in [Vec3::ZERO, Vec3::new(3.0, -1.0, 7.0), Vec3::splat(-500.0)] {
            let c = ws_pos_to_ircache_coord(&fc, p, Vec3::Y, Vec3::ZERO);
            assert!(c.coord.max_element() < IRCACHE_CASCADE_SIZE);
            assert!(c.cell_idx() < IRCACHE_CASCADE_SIZE.pow(3) * IRCACHE_CASCADE_COUNT as u32);
        }
    }

    #[test]
    fn sample_params_cover_the_octahedron() {
        let mut seen = [false; IRCACHE_OCTA_DIMS2 as usize];
        for frame in 0..4 {
            for sample in 0..IRCACHE_SAMPLES_PER_FRAME {
                let s = SampleParams::from_spf_entry_sample_frame(
                    IRCACHE_SAMPLES_PER_FRAME,
                    7,
                    sample,
                    frame,
                );
                seen[s.octa_idx() as usize] = true;
                assert!((s.direction().length() - 1.0).abs() < 1e-4);
            }
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn sh_of_constant_radiance_is_flat() {
        let sh = Vec4::new(1.0, 0.0, 0.0, 0.0);
        assert!((eval_sh_simplified(sh, Vec3::Y) - 0.8862).abs() < 1e-4);
        assert_eq!(eval_sh_geometrics(sh, Vec3::Y), 1.0);
        assert_eq!(eval_sh_geometrics(Vec4::ZERO, Vec3::Y), 0.0);
        let directional = eval_sh_geometrics(Vec4::new(1.0, 0.5, 0.0, 0.0), Vec3::X);
        let away = eval_sh_geometrics(Vec4::new(1.0, 0.5, 0.0, 0.0), Vec3::NEG_X);
        assert!(directional.is_finite() && directional > away);
        assert!((eval_sh_nope(sh, Vec3::Y) - 1.0 / (0.282095 * 4.0)).abs() < 1e-4);
    }
}
