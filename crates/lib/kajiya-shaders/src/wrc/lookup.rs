//! World radiance cache lookups.
//!
//! Ported from kajiya's `wrc/lookup.hlsl` (Embark Studios, MIT OR
//! Apache-2.0); the grid math is
//! `crate::shared::passes::wrc`. kajiya's frame does not trace the
//! cache (its `USE_WORLD_RADIANCE_CACHE` switches are off and the atlas is
//! a 1x1 dummy), so only its debug views read it.

use crate::shared::math::{Aabb, Sphere};
use crate::shared::pack::octa_encode;
use crate::shared::passes::wrc::{
    WRC_ATLAS_PROBE_COUNT, WRC_GRID_DIMS, WRC_GRID_WORLD_SIZE, WRC_MIN_TRACE_DIST, WRC_PROBE_DIMS,
    probe_coord_to_idx, wrc_grid_center, wrc_probe_center, wrc_probe_idx_to_atlas_tile,
    wrc_world_pos_to_coord, wrc_world_pos_to_interp_frac,
};
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::Sampler;

/// Radiance (rgb) and the probe's hit distance (a) towards `dir`;
/// `sampler_llc` is the linear/linear/clamp sampler.
pub fn lookup_wrc(
    wrc_radiance_atlas_tex: &Tex2d,
    sampler_llc: &Sampler,
    probe_coord: UVec3,
    dir: Vec3,
) -> Vec4 {
    let probe_idx = probe_coord_to_idx(probe_coord);
    let tile = wrc_probe_idx_to_atlas_tile(probe_idx).as_vec2();
    let tile_uv = octa_encode(dir);
    let half_texel = 0.5 / WRC_PROBE_DIMS as f32;
    let atlas_uv = (tile + tile_uv.clamp(Vec2::splat(half_texel), Vec2::splat(1.0 - half_texel)))
        / WRC_ATLAS_PROBE_COUNT.as_vec2();
    wrc_radiance_atlas_tex.sample_by_lod(*sampler_llc, atlas_uv, 0.0)
}

/// Radiance from the cache's far field along a ray.
#[derive(Clone, Copy, Debug)]
pub struct WrcFarField {
    pub radiance: Vec3,
    pub probe_t: f32,
    pub approx_surface_t: f32,
    pub inv_pdf: f32,
}

impl WrcFarField {
    pub fn create_miss() -> Self {
        Self {
            radiance: Vec3::ZERO,
            probe_t: -1.0,
            approx_surface_t: -1.0,
            inv_pdf: 1.0,
        }
    }

    pub fn is_hit(&self) -> bool {
        self.probe_t >= 0.0
    }
}

/// A far field query (HLSL `WrcFarFieldQuery`).
#[derive(Clone, Copy, Debug)]
pub struct WrcFarFieldQuery {
    pub ray_origin: Vec3,
    pub ray_direction: Vec3,
    pub interpolation_urand: Vec3,
    pub query_normal: Vec3,
}

impl WrcFarFieldQuery {
    pub fn from_ray(ray_origin: Vec3, ray_direction: Vec3) -> Self {
        Self {
            ray_origin,
            ray_direction,
            interpolation_urand: Vec3::splat(0.5),
            query_normal: Vec3::ZERO,
        }
    }

    pub fn with_interpolation_urand(mut self, v: Vec3) -> Self {
        self.interpolation_urand = v;
        self
    }

    pub fn with_query_normal(mut self, v: Vec3) -> Self {
        self.query_normal = v;
        self
    }

    /// Trilinear blend of the eight probes around the ray's entry into the
    /// grid, each parallax-corrected (kajiya's non-stochastic path).
    pub fn query(&self, wrc_radiance_atlas_tex: &Tex2d, sampler_llc: &Sampler) -> WrcFarField {
        // Note: kajiya starts `approx_surface_t` at -1 here too.
        let mut res = WrcFarField::create_miss();

        let wrc_grid_box =
            Aabb::from_center_half_extent(wrc_grid_center(), WRC_GRID_WORLD_SIZE * 0.5);
        let wrc_grid_intersection = wrc_grid_box.intersect_ray(self.ray_origin, self.ray_direction);

        if wrc_grid_intersection.is_hit() {
            let origin_in_box =
                self.ray_origin + self.ray_direction * wrc_grid_intersection.t_min.max(0.0);
            let mut total_weight = 0.0;

            let mut i = 0;
            while i < 8 {
                let probe_offset =
                    Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, (i >> 2) as f32);
                // HLSL `lerp(1 - probe_offset, probe_offset, frac)`.
                let frac = wrc_world_pos_to_interp_frac(origin_in_box);
                let from = Vec3::ONE - probe_offset;
                let interp_frac = from + (probe_offset - from) * frac;
                let interp_weight = interp_frac.x * interp_frac.y * interp_frac.z;

                let probe_coord = wrc_world_pos_to_coord(origin_in_box + probe_offset)
                    .clamp(IVec3::ZERO, WRC_GRID_DIMS - IVec3::ONE);
                let probe_center = wrc_probe_center(probe_coord);

                let probe_sphere = Sphere::from_center_radius(probe_center, WRC_MIN_TRACE_DIST);
                let parallax =
                    probe_sphere.intersect_ray_inside(self.ray_origin, self.ray_direction);
                if parallax.is_hit() {
                    total_weight += interp_weight;

                    let out_value = lookup_wrc(
                        wrc_radiance_atlas_tex,
                        sampler_llc,
                        probe_coord.as_uvec3(),
                        parallax.normal,
                    );

                    // With parallax correction, the query origin moves
                    // within a sphere around the probe; some texels shrink
                    // and others expand. Keep energy from being biased
                    // towards the texels moved towards.
                    let distance_to_box = (origin_in_box - self.ray_origin).length();
                    let parallax_pos = self.ray_origin + self.ray_direction * parallax.t;
                    let offset_from_query_pt = parallax_pos - self.ray_origin;
                    let offset_from_probe_center = parallax_pos - probe_center;
                    let parallax_dist2 = offset_from_query_pt.dot(offset_from_query_pt);

                    let mut jacobian = 1.0;
                    // HLSL `all(query_normal) != 0`.
                    if self.query_normal.x != 0.0
                        && self.query_normal.y != 0.0
                        && self.query_normal.z != 0.0
                    {
                        let dist = distance_to_box + WRC_MIN_TRACE_DIST;
                        jacobian *= parallax_dist2
                            / (dist * dist)
                            / self.ray_direction.dot(offset_from_probe_center.normalize());

                        // The change in the pdf of the lighting.
                        jacobian *= self.query_normal.dot(offset_from_probe_center.normalize())
                            / self.query_normal.dot(self.ray_direction);
                    }

                    // Pushing the jacobian into the radiance is not quite
                    // right, but works (as kajiya notes).
                    res.radiance += out_value.xyz() * jacobian.max(0.0) * interp_weight;
                    res.inv_pdf = 1.0;

                    let texel_footprint_fudge = 0.25;
                    res.probe_t = res.probe_t.max(parallax.t + texel_footprint_fudge);
                    res.approx_surface_t +=
                        parallax.t + out_value.w - WRC_MIN_TRACE_DIST * interp_weight;
                }
                i += 1;
            }

            res.radiance /= total_weight;
            res.approx_surface_t /= total_weight;
        }

        res
    }
}
