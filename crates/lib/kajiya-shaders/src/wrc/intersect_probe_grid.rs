//! Ray marching through the world radiance cache's probe grid, drawing
//! each probe as a small mirror ball (the `debug_show_wrc` view of the
//! lighting pass).
//!
//! Ported from kajiya's `wrc/wrc_intersect_probe_grid.hlsl` (Embark
//! Studios, MIT OR Apache-2.0): the DDA path (after
//! <https://www.shadertoy.com/view/4dX3zl>); kajiya's disabled brute force
//! variant is not ported.

use super::lookup::lookup_wrc;
use crate::shared::math::{Aabb, Sphere, reflect, sign};
use crate::shared::passes::wrc::{
    WRC_GRID_DIMS, WRC_GRID_WORLD_SIZE, wrc_grid_center, wrc_probe_center, wrc_world_pos_to_coord,
};
use crate::shared::prelude::*;
use crate::util::image::Tex2d;
use spirv_std::Sampler;

fn sign_vec3(v: Vec3) -> Vec3 {
    Vec3::new(sign(v.x), sign(v.y), sign(v.z))
}

fn in_grid(coord: IVec3) -> bool {
    coord == coord.clamp(IVec3::ZERO, WRC_GRID_DIMS - IVec3::ONE)
}

/// The radiance reflected by the first probe the ray hits before `max_t`
/// (alpha: the probe's hit distance), or zero. `sampler_llc` is the
/// linear/linear/clamp sampler.
pub fn wrc_intersect_probe_grid(
    wrc_radiance_atlas_tex: &Tex2d,
    sampler_llc: &Sampler,
    ray_origin: Vec3,
    ray_dir: Vec3,
    max_t: f32,
) -> Vec4 {
    let mut hit_color = Vec4::ZERO;

    let wrc_grid_box = Aabb::from_center_half_extent(wrc_grid_center(), WRC_GRID_WORLD_SIZE * 0.5);
    let wrc_grid_intersection = wrc_grid_box.intersect_ray(ray_origin, ray_dir);

    if wrc_grid_intersection.is_hit() {
        let ray_pos = ray_origin + ray_dir * wrc_grid_intersection.t_min.max(0.0);

        let mut coord =
            wrc_world_pos_to_coord(ray_pos).clamp(IVec3::ZERO, WRC_GRID_DIMS - IVec3::ONE);
        let ray_len = ray_dir.length();
        let delta_dist = Vec3::new(
            (ray_len / ray_dir.x).abs(),
            (ray_len / ray_dir.y).abs(),
            (ray_len / ray_dir.z).abs(),
        );
        let dir_sign = sign_vec3(ray_dir);
        let ray_step = dir_sign.as_ivec3();
        let mut side_dist = (dir_sign * (wrc_probe_center(coord) - Vec3::splat(0.5) - ray_pos)
            + dir_sign * 0.5
            + Vec3::splat(0.5))
            * delta_dist;

        let max_steps = WRC_GRID_DIMS.x + WRC_GRID_DIMS.y + WRC_GRID_DIMS.z;
        let mut step = 0;
        while step < max_steps && in_grid(coord) {
            let s = Sphere::from_center_radius(wrc_probe_center(coord), 0.1);
            let s_hit = s.intersect_ray(ray_origin, ray_dir);

            if s_hit.is_hit() {
                if s_hit.t < max_t {
                    let refl = reflect(ray_dir, s_hit.normal);
                    hit_color =
                        lookup_wrc(wrc_radiance_atlas_tex, sampler_llc, coord.as_uvec3(), refl);
                }

                break;
            }

            // HLSL `side_dist.xyz <= min(side_dist.yzx, side_dist.zxy)`.
            let mask = Vec3::new(
                (side_dist.x <= side_dist.y.min(side_dist.z)) as u32 as f32,
                (side_dist.y <= side_dist.z.min(side_dist.x)) as u32 as f32,
                (side_dist.z <= side_dist.x.min(side_dist.y)) as u32 as f32,
            );
            side_dist += mask * delta_dist;
            coord += mask.as_ivec3() * ray_step;
            step += 1;
        }
    }

    hit_color
}
