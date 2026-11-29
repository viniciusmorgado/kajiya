//! Irradiance cache lookups.
//!
//! Ported from kajiya's `ircache/lookup.hlsl` (Embark Studios, MIT OR
//! Apache-2.0). kajiya selects variants with defines; here they are a
//! field of [`IrcacheLookupParams`] (`keep_alive`: false is kajiya's
//! `IRCACHE_LOOKUP_DONT_KEEP_ALIVE`) and a separate
//! [`IrcacheLookupParams::lookup_precise`] (`IRCACHE_LOOKUP_PRECISE`).

use super::IrcacheBuffers;
use crate::shared::constants::MAX_IRCACHE_ENTRIES;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::hash::{hash1_mut, uint_to_u01_float};
use crate::shared::mesh::Vertex;
use crate::shared::passes::ircache::{
    IRCACHE_AUX_STRIDE, IRCACHE_ENTRY_LIFE_RECYCLE, IRCACHE_ENTRY_META_JUST_ALLOCATED,
    IRCACHE_ENTRY_META_OCCUPIED, IRCACHE_ENTRY_RANK_COUNT, IRCACHE_FREEZE,
    IRCACHE_IRRADIANCE_STRIDE, IRCACHE_LOOKUP_MAX, IRCACHE_OCTA_DIMS2,
    IRCACHE_USE_SPHERICAL_HARMONICS, IRCACHE_USE_UNIFORM_VOTING, IrcacheLookup, SampleParams,
    eval_sh, ircache_entry_life_for_rank, ircache_entry_life_to_rank,
    ircache_grid_cell_diameter_in_cascade, meta, ws_pos_to_ircache_coord,
};
use crate::shared::prelude::*;
use crate::shared::reservoir::Reservoir1spp;
use crate::util::atomic::{atomic_add, atomic_and, atomic_max, atomic_min, atomic_or, atomic_sub};

/// HLSL `pack_vertex`.
pub fn pack_vertex(v: Vertex) -> Vec4 {
    let p = v.pack();
    Vec4::new(
        f32::from_bits(p[0]),
        f32::from_bits(p[1]),
        f32::from_bits(p[2]),
        f32::from_bits(p[3]),
    )
}

/// HLSL `unpack_vertex`.
pub fn unpack_vertex(p: Vec4) -> Vertex {
    Vertex::unpack([p.x.to_bits(), p.y.to_bits(), p.z.to_bits(), p.w.to_bits()])
}

/// The result of [`IrcacheLookupParams::lookup_maybe_allocate`].
#[derive(Clone, Copy)]
pub struct IrcacheLookupMaybeAllocate {
    pub lookup: IrcacheLookup,
    pub proposal: Vertex,
    pub just_allocated: bool,
}

/// A query of the cache at `pt_ws`, made from `query_from_ws`.
#[derive(Clone, Copy)]
pub struct IrcacheLookupParams {
    pub query_from_ws: Vec3,
    pub pt_ws: Vec3,
    pub normal_ws: Vec3,
    /// 0 for queries from the eye, higher for indirect ones; entries keep
    /// the lowest rank they are queried with.
    pub query_rank: u32,
    pub stochastic_interpolation: bool,
    /// Allocate missing entries and keep the found ones alive (false is
    /// kajiya's `IRCACHE_LOOKUP_DONT_KEEP_ALIVE`).
    pub keep_alive: bool,
}

impl IrcacheLookupParams {
    pub fn create(query_from_ws: Vec3, pt_ws: Vec3, normal_ws: Vec3) -> Self {
        Self {
            query_from_ws,
            pt_ws,
            normal_ws,
            query_rank: 0,
            stochastic_interpolation: false,
            keep_alive: true,
        }
    }

    pub fn with_query_rank(mut self, v: u32) -> Self {
        self.query_rank = v;
        self
    }

    pub fn with_stochastic_interpolation(mut self, v: bool) -> Self {
        self.stochastic_interpolation = v;
        self
    }

    pub fn with_keep_alive(mut self, v: bool) -> Self {
        self.keep_alive = v;
        self
    }

    /// Finds the entry of the point's cell, allocating it if needed (and
    /// allowed), and proposes a new probe position for it.
    pub fn lookup_maybe_allocate(
        &self,
        bufs: &mut IrcacheBuffers<'_>,
        frame_constants: &FrameConstants,
        rng: &mut u32,
    ) -> IrcacheLookupMaybeAllocate {
        let mut allocated_by_us = false;
        let mut just_allocated = false;

        let jitter = if self.stochastic_interpolation {
            Vec3::new(
                uint_to_u01_float(hash1_mut(rng)),
                uint_to_u01_float(hash1_mut(rng)),
                uint_to_u01_float(hash1_mut(rng)),
            ) - Vec3::splat(0.5)
        } else {
            Vec3::ZERO
        };

        if self.keep_alive && !IRCACHE_FREEZE {
            let rcoord =
                ws_pos_to_ircache_coord(frame_constants, self.pt_ws, self.normal_ws, jitter);

            let scroll_offset = frame_constants.ircache_cascades[rcoord.cascade as usize]
                .voxels_scrolled_this_frame
                .xyz();
            let coord = rcoord.coord.as_ivec3();
            let size = crate::shared::constants::IRCACHE_CASCADE_SIZE as i32;
            // Per axis (no dynamic vector indexing: Rust-GPU would need
            // variable pointers).
            let scrolled_in = |offset: i32, c: i32| {
                if offset > 0 {
                    c + offset >= size
                } else {
                    c < -offset
                }
            };
            let was_just_scrolled_in = scrolled_in(scroll_offset.x, coord.x)
                || scrolled_in(scroll_offset.y, coord.y)
                || scrolled_in(scroll_offset.z, coord.z);

            // A voxel just scrolled into a cascade is likely to leak if
            // indirect rays allocate it; wait a frame for a primary ray.
            let skip_allocation = self.query_rank >= IRCACHE_ENTRY_RANK_COUNT
                || (was_just_scrolled_in && self.query_rank > 0);

            let cell_idx = rcoord.cell_idx();
            let entry_flags = bufs.grid_meta_buf[cell_idx as usize * 2 + 1];

            just_allocated = (entry_flags & IRCACHE_ENTRY_META_JUST_ALLOCATED) != 0;

            if !skip_allocation && (entry_flags & IRCACHE_ENTRY_META_OCCUPIED) == 0 {
                let prev = atomic_or(
                    &mut bufs.grid_meta_buf[cell_idx as usize * 2 + 1],
                    IRCACHE_ENTRY_META_OCCUPIED | IRCACHE_ENTRY_META_JUST_ALLOCATED,
                );

                if (prev & IRCACHE_ENTRY_META_OCCUPIED) == 0 {
                    // We've allocated it!
                    just_allocated = true;
                    allocated_by_us = true;

                    let alloc_idx =
                        atomic_add(&mut bufs.meta_buf[(meta::ALLOC_COUNT / 4) as usize], 1);

                    if alloc_idx >= MAX_IRCACHE_ENTRIES {
                        atomic_sub(&mut bufs.meta_buf[(meta::ALLOC_COUNT / 4) as usize], 1);
                        atomic_and(
                            &mut bufs.grid_meta_buf[cell_idx as usize * 2 + 1],
                            !(IRCACHE_ENTRY_META_OCCUPIED | IRCACHE_ENTRY_META_JUST_ALLOCATED),
                        );
                    } else {
                        let entry_idx = bufs.pool_buf[alloc_idx as usize];
                        atomic_max(
                            &mut bufs.meta_buf[(meta::ENTRY_COUNT / 4) as usize],
                            entry_idx + 1,
                        );

                        // Clear the dead state, mark used.
                        bufs.life_buf[entry_idx as usize] =
                            ircache_entry_life_for_rank(self.query_rank);
                        bufs.entry_cell_buf[entry_idx as usize] = cell_idx;
                        bufs.grid_meta_buf[cell_idx as usize * 2] = entry_idx;
                    }
                }
            }
        }

        let lookup = ircache_lookup(bufs, frame_constants, self.pt_ws, self.normal_ws, jitter);

        let cascade =
            ws_pos_to_ircache_coord(frame_constants, self.pt_ws, self.normal_ws, jitter).cascade;
        let cell_diameter = ircache_grid_cell_diameter_in_cascade(cascade);

        let mut offset_towards_query = self.query_from_ws - self.pt_ws;
        let max_offset = cell_diameter; // world units
        let max_offset_as_frac = 0.5; // fraction of the distance from the query point
        offset_towards_query *=
            max_offset / (max_offset / max_offset_as_frac).max(offset_towards_query.length());

        let proposal = Vertex {
            position: if IRCACHE_USE_SPHERICAL_HARMONICS {
                // Probes.
                self.pt_ws + offset_towards_query
            } else {
                // Surface points.
                self.pt_ws
            },
            normal: self.normal_ws,
        };

        if allocated_by_us {
            let mut i = 0;
            while i < IRCACHE_LOOKUP_MAX {
                if (i as u32) < lookup.count {
                    let entry_idx = lookup.entry_idx[i];
                    bufs.reposition_proposal_buf[entry_idx as usize] = pack_vertex(proposal);
                }
                i += 1;
            }
        }

        IrcacheLookupMaybeAllocate {
            lookup,
            proposal,
            just_allocated,
        }
    }

    /// The irradiance at the point, from the SH of the entries.
    pub fn lookup(
        &self,
        bufs: &mut IrcacheBuffers<'_>,
        frame_constants: &FrameConstants,
        rng: &mut u32,
    ) -> Vec3 {
        // The auxiliary buffer is unused; any slice will do.
        let unused_aux: &[Vec4] = bufs.irradiance_buf;
        self.lookup_impl(bufs, unused_aux, false, frame_constants, rng)
    }

    /// The irradiance at the point, from the per-direction radiance of the
    /// entries in the auxiliary buffer (kajiya's `IRCACHE_LOOKUP_PRECISE`).
    pub fn lookup_precise(
        &self,
        bufs: &mut IrcacheBuffers<'_>,
        aux_buf: &[Vec4],
        frame_constants: &FrameConstants,
        rng: &mut u32,
    ) -> Vec3 {
        self.lookup_impl(bufs, aux_buf, true, frame_constants, rng)
    }

    fn lookup_impl(
        &self,
        bufs: &mut IrcacheBuffers<'_>,
        aux_buf: &[Vec4],
        precise: bool,
        frame_constants: &FrameConstants,
        rng: &mut u32,
    ) -> Vec3 {
        // (An `Option<&[Vec4]>` would not compile: Rust-GPU cannot turn
        // pointers into enum discriminants.)
        let lookup = self.lookup_maybe_allocate(bufs, frame_constants, rng);

        if lookup.just_allocated {
            return Vec3::ZERO;
        }

        let mut irradiance_sum = Vec3::ZERO;

        let mut i = 0;
        while i < IRCACHE_LOOKUP_MAX {
            if (i as u32) < lookup.lookup.count {
                let entry_idx = lookup.lookup.entry_idx[i];

                let mut irradiance = Vec3::ZERO;
                if precise {
                    let mut weight_sum = 0.0;
                    let mut octa_idx = 0;
                    while octa_idx < IRCACHE_OCTA_DIMS2 {
                        let base = (entry_idx * IRCACHE_AUX_STRIDE) as usize;
                        let raw = aux_buf[base + octa_idx as usize];
                        let r =
                            Reservoir1spp::from_raw(UVec2::new(raw.x.to_bits(), raw.y.to_bits()));
                        let dir = SampleParams::from_raw(r.payload).direction();

                        let wt = dir.dot(self.normal_ws);
                        if wt > 0.0 {
                            let contrib = aux_buf[base + (IRCACHE_OCTA_DIMS2 + octa_idx) as usize];
                            irradiance += contrib.xyz() * wt * contrib.w;
                            weight_sum += wt;
                        }
                        octa_idx += 1;
                    }
                    irradiance /= weight_sum.max(1.0);
                } else {
                    let base = (entry_idx * IRCACHE_IRRADIANCE_STRIDE) as usize;
                    irradiance = Vec3::new(
                        eval_sh(bufs.irradiance_buf[base], self.normal_ws),
                        eval_sh(bufs.irradiance_buf[base + 1], self.normal_ws),
                        eval_sh(bufs.irradiance_buf[base + 2], self.normal_ws),
                    );
                }

                irradiance = irradiance.max(Vec3::ZERO);
                irradiance_sum += irradiance * lookup.lookup.weight[i];

                if self.keep_alive && !IRCACHE_FREEZE {
                    let prev_life = bufs.life_buf[entry_idx as usize];

                    if prev_life < IRCACHE_ENTRY_LIFE_RECYCLE {
                        let new_life = ircache_entry_life_for_rank(self.query_rank);
                        if new_life < prev_life {
                            atomic_min(&mut bufs.life_buf[entry_idx as usize], new_life);
                        }

                        let prev_rank = ircache_entry_life_to_rank(prev_life);
                        if self.query_rank <= prev_rank {
                            let prev_vote_count = atomic_add(
                                &mut bufs.reposition_proposal_count_buf[entry_idx as usize],
                                1,
                            );

                            let dart = uint_to_u01_float(hash1_mut(rng));
                            let prob = 1.0 / (prev_vote_count as f32 + 1.0);

                            if !IRCACHE_USE_UNIFORM_VOTING || dart <= prob {
                                bufs.reposition_proposal_buf[entry_idx as usize] =
                                    pack_vertex(lookup.proposal);
                            }
                        }
                    }
                }
            }
            i += 1;
        }

        irradiance_sum
    }
}

/// The occupied entry of the point's cell, if any (no allocation).
pub fn ircache_lookup(
    bufs: &IrcacheBuffers<'_>,
    frame_constants: &FrameConstants,
    pt_ws: Vec3,
    normal_ws: Vec3,
    jitter: Vec3,
) -> IrcacheLookup {
    let mut result = IrcacheLookup {
        entry_idx: [0; IRCACHE_LOOKUP_MAX],
        weight: [0.0; IRCACHE_LOOKUP_MAX],
        count: 0,
    };

    let rcoord = ws_pos_to_ircache_coord(frame_constants, pt_ws, normal_ws, jitter);
    let cell_idx = rcoord.cell_idx() as usize;
    let entry_idx = bufs.grid_meta_buf[cell_idx * 2];
    let flags = bufs.grid_meta_buf[cell_idx * 2 + 1];

    if (flags & IRCACHE_ENTRY_META_OCCUPIED) != 0 {
        result.entry_idx[0] = entry_idx;
        result.weight[0] = 1.0;
        result.count = 1;
    }

    result
}
