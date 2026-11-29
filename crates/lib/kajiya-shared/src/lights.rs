//! Emissive triangles sampled as area lights.
//!
//! Sampling ported from kajiya's `lights/triangle.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).

use crate::color::luminance;
use crate::glam::{Vec2, Vec3};
use crate::hash::{hash1_mut, uint_to_u01_float};
use crate::math::abs_f32;
use crate::passes::lighting::TRIANGLE_LIGHT_RIS_CANDIDATES;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

/// A triangle as one vertex and two edges.
#[derive(Clone, Copy, Debug)]
pub struct Triangle {
    pub v: Vec3,
    pub e0: Vec3,
    pub e1: Vec3,
}

/// One emissive triangle in world space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct TriangleLight {
    pub verts: [[f32; 3]; 3],
    pub radiance: [f32; 3],
}

impl TriangleLight {
    pub fn vertex(&self, i: usize) -> Vec3 {
        Vec3::from_array(self.verts[i])
    }

    pub fn radiance(&self) -> Vec3 {
        Vec3::from_array(self.radiance)
    }

    pub fn e0(&self) -> Vec3 {
        self.vertex(1) - self.vertex(0)
    }

    pub fn e1(&self) -> Vec3 {
        self.vertex(2) - self.vertex(0)
    }

    pub fn as_triangle(&self) -> Triangle {
        Triangle {
            v: self.vertex(0),
            e0: self.e0(),
            e1: self.e1(),
        }
    }

    pub fn area(&self) -> f32 {
        let a = self.vertex(0);
        (self.vertex(1) - a).cross(self.vertex(2) - a).length() * 0.5
    }

    /// Applies a rigid transform (`rotation` then `translation`).
    pub fn transform(
        self,
        translation: Vec3,
        rotation: impl core::ops::Mul<Vec3, Output = Vec3> + Copy,
    ) -> Self {
        Self {
            verts: [
                (rotation * self.vertex(0) + translation).to_array(),
                (rotation * self.vertex(1) + translation).to_array(),
                (rotation * self.vertex(2) + translation).to_array(),
            ],
            radiance: self.radiance,
        }
    }

    pub fn scale_radiance(self, scale: Vec3) -> Self {
        Self {
            verts: self.verts,
            radiance: (self.radiance() * scale).to_array(),
        }
    }
}

/// Uniform point on a triangle (square-root parameterization).
pub fn sample_point_on_triangle(tri: Triangle, urand: Vec2) -> Vec3 {
    let su0 = urand.x.sqrt();
    let b0 = 1.0 - su0;
    let b1 = urand.y * su0;
    tri.v + b0 * tri.e0 + b1 * tri.e1
}

/// A pdf with respect to the area measure.
#[derive(Clone, Copy, Debug)]
pub struct PdfArea {
    pub value: f32,
}

/// A pdf with respect to the solid angle measure.
#[derive(Clone, Copy, Debug)]
pub struct PdfSolAng {
    pub value: f32,
}

impl PdfArea {
    /// Converts to the projected solid angle measure at a shading point
    /// with cosines `ndotl` (receiver) and `lndotl` (light), at squared
    /// distance `sqdist`.
    pub fn to_projected_solid_angle_measure(self, ndotl: f32, lndotl: f32, sqdist: f32) -> f32 {
        self.value * sqdist / ndotl / lndotl
    }
}

impl PdfSolAng {
    /// Converts to the projected solid angle measure (see
    /// [`PdfArea::to_projected_solid_angle_measure`]).
    pub fn to_projected_solid_angle_measure(self, ndotl: f32, _lndotl: f32, _sqdist: f32) -> f32 {
        self.value / ndotl
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LightSampleResultArea {
    pub pos: Vec3,
    pub normal: Vec3,
    pub pdf: PdfArea,
}

#[derive(Clone, Copy, Debug)]
pub struct LightSampleResultSolAng {
    pub pos: Vec3,
    pub normal: Vec3,
    pub pdf: PdfSolAng,
}

/// Uniform point on the triangle; the pdf is `1 / area`.
pub fn sample_triangle_light(tri: Triangle, urand: Vec2) -> LightSampleResultArea {
    let perp = tri.e0.cross(tri.e1);
    let perp_inv_len = 1.0 / perp.dot(perp).sqrt();

    LightSampleResultArea {
        pos: sample_point_on_triangle(tri, urand),
        normal: perp * perp_inv_len,
        pdf: PdfArea {
            value: 2.0 * perp_inv_len,
        },
    }
}

/// Uniform point on a triangle from a single number (Basu and Owen,
/// "Low discrepancy constructions in the triangle"): each base-4 digit of
/// `u` picks one of four sub-triangles.
pub fn sample_point_on_triangle_basu_owen(tri: Triangle, u: f32) -> Vec3 {
    let mut a = Vec2::new(1.0, 0.0);
    let mut b = Vec2::new(0.0, 1.0);
    let mut c = Vec2::new(0.0, 0.0);

    // Fixed point.
    let uf = (u * 4_294_967_295.0) as u32;

    let mut i = 0u32;
    while i < 16 {
        let d = (uf >> (2 * (15 - i))) & 0x3;

        let (an, bn, cn) = if d == 0 {
            ((b + c) / 2.0, (a + c) / 2.0, (a + b) / 2.0)
        } else if d == 1 {
            (a, (a + b) / 2.0, (a + c) / 2.0)
        } else if d == 2 {
            ((b + a) / 2.0, b, (b + c) / 2.0)
        } else {
            ((c + a) / 2.0, (c + b) / 2.0, c)
        };
        a = an;
        b = bn;
        c = cn;
        i += 1;
    }

    let r = (a + b + c) / 3.0;
    tri.v + tri.e0 * r.x + tri.e1 * r.y
}

/// [`sample_triangle_light`] with [`sample_point_on_triangle_basu_owen`].
pub fn sample_triangle_light_basu_owen(tri: Triangle, urand: f32) -> LightSampleResultArea {
    let perp = tri.e0.cross(tri.e1);
    let perp_inv_len = 1.0 / perp.dot(perp).sqrt();

    LightSampleResultArea {
        pos: sample_point_on_triangle_basu_owen(tri, urand),
        normal: perp * perp_inv_len,
        pdf: PdfArea {
            value: 2.0 * perp_inv_len,
        },
    }
}

/// Intersection of the line `o + t * dir` with a plane.
pub fn intersect_ray_plane(normal: Vec3, plane_pt: Vec3, o: Vec3, dir: Vec3) -> Vec3 {
    o - dir * ((o - plane_pt).dot(normal) / dir.dot(normal))
}

/// Solid angle of the spherical triangle with unit vertices `a`, `b`, `c`
/// (Van Oosterom and Strackee, "The Solid Angle of a Plane Triangle").
pub fn spherical_triangle_area(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let numer = abs_f32(a.dot(b.cross(c)));
    let denom = 1.0 + a.dot(b) + a.dot(c) + b.dot(c);
    numer.atan2(denom) * 2.0
}

/// Approximately solid-angle-uniform point on the triangle as seen from
/// `pt`, by sampling the triangle spanned by the projected vertices
/// ("Sampling for Triangular Luminaire", Graphics Gems III p. 312).
pub fn sample_light_sol_ang(pt: Vec3, tri: Triangle, urand: Vec2) -> LightSampleResultSolAng {
    let normal = tri.e0.cross(tri.e1).normalize();

    let p1_sph = (tri.v - pt).normalize();
    let p2_sph = (tri.v + tri.e0 - pt).normalize();
    let p3_sph = (tri.v + tri.e1 - pt).normalize();

    let s = (1.0 - urand.x).sqrt();
    let uv = Vec2::new(1.0 - s, urand.y * s);
    let x_sph = p1_sph + uv.x * (p2_sph - p1_sph) + uv.y * (p3_sph - p1_sph);

    let sample_sqdist = x_sph.dot(x_sph);

    let x = intersect_ray_plane(normal, tri.v, pt, x_sph);

    let proj_tri_norm = (p2_sph - p1_sph).cross(p3_sph - p1_sph);
    let proj_tri_norm_len = proj_tri_norm.dot(proj_tri_norm).sqrt();
    let area = 0.5 * proj_tri_norm_len;
    let proj_tri_norm = proj_tri_norm / proj_tri_norm_len;

    let l2ndotl = -proj_tri_norm.dot(x_sph) / sample_sqdist.sqrt();

    LightSampleResultSolAng {
        pos: x,
        normal,
        pdf: PdfSolAng {
            value: sample_sqdist / (l2ndotl * area),
        },
    }
}

/// A triangle light chosen by [`select_triangle_light`]: where to trace the
/// shadow ray, and the light it carries if the ray is unoccluded.
#[derive(Clone, Copy, Debug)]
pub struct TriangleLightSelection {
    /// Unit direction from the shading point to the light sample.
    pub to_light_norm: Vec3,
    /// Distance to the light sample.
    pub distance: f32,
    /// `Le * cos_surface * cos_light / distance²`, divided by the
    /// probability of the choice: multiply by the BRDF and by the
    /// visibility of the shadow ray. Zero when no light faces the point.
    pub contribution: Vec3,
}

/// Picks one of the first `count` `lights` for a shading point at `position`
/// with normal `normal`, by resampled importance sampling (Talbot 2005;
/// Bitterli et al. 2020): candidates are drawn without tracing rays, and one
/// is kept with probability proportional to its unoccluded luminance
/// `luminance(Le) * cos_surface * cos_light / distance²`. The estimate is
/// unbiased: the visibility the caller applies is the only term left out
/// of the target.
///
/// With more than [`TRIANGLE_LIGHT_RIS_CANDIDATES`] lights, that many
/// candidates are drawn uniformly (index, then a point on the triangle);
/// otherwise every light is one candidate.
pub fn select_triangle_light(
    lights: &[TriangleLight],
    count: u32,
    position: Vec3,
    normal: Vec3,
    rng: &mut u32,
) -> TriangleLightSelection {
    let mut selection = TriangleLightSelection {
        to_light_norm: normal,
        distance: 0.0,
        contribution: Vec3::ZERO,
    };
    // Never read past the end of the light buffer, whatever the count says.
    let count = count.min(lights.len() as u32);
    if count == 0 {
        return selection;
    }

    let every_light = count <= TRIANGLE_LIGHT_RIS_CANDIDATES;
    let candidates = if every_light {
        count
    } else {
        TRIANGLE_LIGHT_RIS_CANDIDATES
    };
    // Probability of picking a light index for one candidate.
    let index_pmf = if every_light { 1.0 } else { 1.0 / count as f32 };

    let mut weight_sum = 0.0;
    let mut selected_target = 0.0;
    let mut selected_unoccluded = Vec3::ZERO;

    let mut i = 0;
    while i < candidates {
        let light_idx = if every_light {
            i
        } else {
            hash1_mut(rng) % count
        };
        let urand = Vec2::new(
            uint_to_u01_float(hash1_mut(rng)),
            uint_to_u01_float(hash1_mut(rng)),
        );
        let pick = uint_to_u01_float(hash1_mut(rng));

        let light = lights[light_idx as usize];
        let sample = sample_triangle_light(light.as_triangle(), urand);
        let to_light = sample.pos - position;
        let dist2 = to_light.dot(to_light);
        if dist2 > 0.0 {
            let dist = dist2.sqrt();
            let dir = to_light / dist;
            let to_psa_metric = dir.dot(normal).max(0.0) * dir.dot(-sample.normal).max(0.0) / dist2;
            let unoccluded = light.radiance() * to_psa_metric;
            let target = luminance(unoccluded);
            // Degenerate triangles (zero area) have an infinite pdf and a NaN
            // normal: their weight is zero or NaN, and they are skipped.
            let weight = target / (index_pmf * sample.pdf.value);
            if target > 0.0 && weight > 0.0 && weight.is_finite() {
                weight_sum += weight;
                if pick * weight_sum < weight {
                    selected_target = target;
                    selected_unoccluded = unoccluded;
                    selection.to_light_norm = dir;
                    selection.distance = dist;
                }
            }
        }
        i += 1;
    }

    if selected_target > 0.0 {
        // Independent draws average their weights; one candidate per light
        // sums them (each estimates its own light).
        let normalization = if every_light { 1.0 } else { candidates as f32 };
        selection.contribution =
            selected_unoccluded * (weight_sum / normalization / selected_target);
        if !selection.contribution.is_finite() {
            selection.contribution = Vec3::ZERO;
        }
    }
    selection
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri() -> Triangle {
        Triangle {
            v: Vec3::new(0.0, 0.0, 2.0),
            e0: Vec3::new(1.0, 0.0, 0.0),
            e1: Vec3::new(0.0, 1.0, 0.0),
        }
    }

    fn inside(p: Vec3) -> bool {
        let t = tri();
        let local = p - t.v;
        (local.z).abs() < 1e-5
            && local.x >= -1e-5
            && local.y >= -1e-5
            && local.x + local.y <= 1.0 + 1e-5
    }

    #[test]
    fn area_sampling() {
        let s = sample_triangle_light(tri(), Vec2::new(0.3, 0.8));
        assert!(inside(s.pos));
        assert!((s.pdf.value - 2.0).abs() < 1e-6); // area 0.5
        assert!((s.normal - Vec3::Z).length() < 1e-6);
        let light = TriangleLight {
            verts: [[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 1.0, 2.0]],
            radiance: [1.0; 3],
        };
        let t = light.as_triangle();
        assert_eq!((t.v, t.e0, t.e1), (tri().v, tri().e0, tri().e1));
    }

    #[test]
    fn basu_owen_points_are_inside_and_spread() {
        let mut centroid = Vec3::ZERO;
        let n = 256;
        for i in 0..n {
            let p = sample_point_on_triangle_basu_owen(tri(), (i as f32 + 0.5) / n as f32);
            assert!(inside(p), "{p:?}");
            centroid += p;
        }
        centroid /= n as f32;
        let expected = tri().v + (tri().e0 + tri().e1) / 3.0;
        assert!((centroid - expected).length() < 0.02, "{centroid:?}");
        assert!(inside(sample_triangle_light_basu_owen(tri(), 0.37).pos));
    }

    #[test]
    fn solid_angle_sampling() {
        // An octant of the unit sphere has solid angle 4 pi / 8.
        let area = spherical_triangle_area(Vec3::X, Vec3::Y, Vec3::Z);
        assert!((area - core::f32::consts::FRAC_PI_2).abs() < 1e-5);

        // The triangle's normal (+Z) faces the shading point.
        let pt = Vec3::new(0.2, 0.2, 4.0);
        let s = sample_light_sol_ang(pt, tri(), Vec2::new(0.4, 0.5));
        assert!(inside(s.pos), "{:?}", s.pos);
        assert!(s.pdf.value.is_finite() && s.pdf.value > 0.0);
        // The pdf is close to 1 / (solid angle of the triangle).
        let t = tri();
        let omega = spherical_triangle_area(
            (t.v - pt).normalize(),
            (t.v + t.e0 - pt).normalize(),
            (t.v + t.e1 - pt).normalize(),
        );
        assert!(
            (s.pdf.value * omega - 1.0).abs() < 0.3,
            "{} vs {}",
            s.pdf.value,
            1.0 / omega
        );
        assert!(
            (s.pdf.to_projected_solid_angle_measure(0.5, 1.0, 1.0) - 2.0 * s.pdf.value).abs()
                < 1e-5
        );
    }

    /// Lights scattered above a floor, facing down, with different colors.
    fn ceiling_lights(n: usize) -> Vec<TriangleLight> {
        (0..n)
            .map(|i| {
                let f = i as f32;
                let c = Vec3::new(
                    -3.0 + f * 0.7,
                    2.0 + (f * 1.3).sin(),
                    -1.0 + (f * 0.9).cos(),
                );
                TriangleLight {
                    // e0 x e1 = -Y: the lights face down, towards the floor.
                    verts: [
                        c.to_array(),
                        (c + Vec3::new(0.4, 0.0, 0.0)).to_array(),
                        (c + Vec3::new(0.0, 0.0, 0.4)).to_array(),
                    ],
                    radiance: [1.0 + f, 2.0, 0.5 + 0.3 * f],
                }
            })
            .collect()
    }

    /// The mean of the exhaustive estimator: one uniform sample per light,
    /// summed.
    fn exhaustive_mean(lights: &[TriangleLight], position: Vec3, normal: Vec3, n: u32) -> Vec3 {
        let mut sum = Vec3::ZERO;
        for i in 0..n {
            let mut rng = crate::hash::hash1(i ^ 0x9e37_79b9);
            for light in lights {
                let urand = Vec2::new(
                    uint_to_u01_float(hash1_mut(&mut rng)),
                    uint_to_u01_float(hash1_mut(&mut rng)),
                );
                let s = sample_triangle_light(light.as_triangle(), urand);
                let to_light = s.pos - position;
                let d2 = to_light.dot(to_light);
                let dir = to_light / d2.sqrt();
                let psa = dir.dot(normal).max(0.0) * dir.dot(-s.normal).max(0.0) / d2;
                sum += light.radiance() * psa / s.pdf.value;
            }
        }
        sum / n as f32
    }

    fn ris_mean(lights: &[TriangleLight], position: Vec3, normal: Vec3, n: u32) -> Vec3 {
        let mut sum = Vec3::ZERO;
        for i in 0..n {
            let mut rng = crate::hash::hash1(i.wrapping_mul(747_796_405) ^ 0x1234_5678);
            sum += select_triangle_light(lights, lights.len() as u32, position, normal, &mut rng)
                .contribution;
        }
        sum / n as f32
    }

    fn assert_close(a: Vec3, b: Vec3, tolerance: f32) {
        assert!(b.min_element() > 0.0, "the reference sees no light: {b:?}");
        let err = ((a - b).abs() / b.abs().max(Vec3::splat(1e-6))).max_element();
        assert!(err < tolerance, "{a:?} vs {b:?} (relative error {err})");
    }

    #[test]
    fn ris_selection_is_unbiased_with_many_lights() {
        let lights = ceiling_lights(12);
        assert!(lights.len() as u32 > TRIANGLE_LIGHT_RIS_CANDIDATES);
        let (p, n) = (Vec3::new(0.3, 0.0, 0.2), Vec3::Y);
        assert_close(
            ris_mean(&lights, p, n, 400_000),
            exhaustive_mean(&lights, p, n, 40_000),
            0.02,
        );
    }

    #[test]
    fn ris_selection_is_unbiased_with_few_lights() {
        let lights = ceiling_lights(3);
        assert!(lights.len() as u32 <= TRIANGLE_LIGHT_RIS_CANDIDATES);
        let (p, n) = (
            Vec3::new(-1.0, 0.0, 0.5),
            Vec3::new(0.3, 1.0, 0.0).normalize(),
        );
        assert_close(
            ris_mean(&lights, p, n, 200_000),
            exhaustive_mean(&lights, p, n, 40_000),
            0.02,
        );
    }

    #[test]
    fn ris_selection_without_visible_lights_is_zero() {
        let mut rng = 7;
        let none = select_triangle_light(&[], 0, Vec3::ZERO, Vec3::Y, &mut rng);
        assert_eq!(none.contribution, Vec3::ZERO);
        // The lights are above; a surface facing down cannot see them.
        let lights = ceiling_lights(8);
        for _ in 0..100 {
            let s = select_triangle_light(&lights, 8, Vec3::ZERO, -Vec3::Y, &mut rng);
            assert_eq!(s.contribution, Vec3::ZERO);
        }
    }

    #[test]
    fn ris_selection_skips_degenerate_lights() {
        let mut lights = ceiling_lights(6);
        // A zero-area triangle (all vertices equal) and a collinear one.
        lights.push(TriangleLight {
            verts: [[0.0, 2.0, 0.0]; 3],
            radiance: [100.0; 3],
        });
        lights.push(TriangleLight {
            verts: [[0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [2.0, 2.0, 0.0]],
            radiance: [100.0; 3],
        });
        let (p, n) = (Vec3::new(0.3, 0.0, 0.2), Vec3::Y);
        let mut rng = 3;
        for _ in 0..10_000 {
            let s = select_triangle_light(&lights, lights.len() as u32, p, n, &mut rng);
            assert!(s.contribution.is_finite(), "{s:?}");
            assert!(s.to_light_norm.is_finite(), "{s:?}");
        }
        // A count larger than the buffer is clamped to it.
        let s = select_triangle_light(&lights[..2], 1000, p, n, &mut rng);
        assert!(s.contribution.is_finite());
    }
}
