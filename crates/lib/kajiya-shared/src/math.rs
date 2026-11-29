//! Scalar and vector helpers that behave the same on the CPU and in SPIR-V.
//!
//! Ported from kajiya's `math.hlsl`, `math_const.hlsl` and `uv.hlsl`
//! (Embark Studios, MIT OR Apache-2.0).

use crate::glam::{IVec2, Mat3, UVec2, Vec2, Vec3, Vec4, Vec4Swizzles};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

pub use crate::cube_map::CUBE_MAP_FACE_ROTATIONS;

/// Constants of `math_const.hlsl`.
pub mod consts {
    pub const M_PI: f32 = core::f32::consts::PI;
    pub const M_TAU: f32 = core::f32::consts::TAU;
    pub const M_FRAC_PI_2: f32 = core::f32::consts::FRAC_PI_2;
    pub const M_FRAC_PI_3: f32 = core::f32::consts::FRAC_PI_3;
    pub const M_FRAC_PI_4: f32 = core::f32::consts::FRAC_PI_4;
    pub const M_FRAC_PI_6: f32 = core::f32::consts::FRAC_PI_6;
    pub const M_FRAC_PI_8: f32 = core::f32::consts::FRAC_PI_8;
    pub const M_FRAC_1_PI: f32 = core::f32::consts::FRAC_1_PI;
    pub const M_FRAC_2_PI: f32 = core::f32::consts::FRAC_2_PI;
    pub const M_FRAC_2_SQRT_PI: f32 = core::f32::consts::FRAC_2_SQRT_PI;
    pub const M_SQRT_2: f32 = core::f32::consts::SQRT_2;
    pub const M_CBRT_2: f32 = 1.259_921;
    pub const M_FRAC_1_SQRT_2: f32 = core::f32::consts::FRAC_1_SQRT_2;
    pub const M_E: f32 = core::f32::consts::E;
    pub const M_LOG2_E: f32 = core::f32::consts::LOG2_E;
    pub const M_LOG2_10: f32 = core::f32::consts::LOG2_10;
    pub const M_LOG10_E: f32 = core::f32::consts::LOG10_E;
    pub const M_LOG10_2: f32 = core::f32::consts::LOG10_2;
    pub const M_LN_2: f32 = core::f32::consts::LN_2;
    pub const M_LN_10: f32 = core::f32::consts::LN_10;
    /// Golden ratio (`f32::consts::GOLDEN_RATIO` is not stable yet).
    #[allow(clippy::approx_constant)]
    pub const M_PHI: f32 = 1.618_034;
    /// Plastic number (used by the R2 sequence).
    pub const M_PLASTIC: f32 = 1.324_718;
    pub const FLT_MAX: f32 = f32::MAX;
    /// Smallest positive (subnormal) half float.
    pub const FP16_MIN_POS: f32 = 0.000_000_059_604_645;
    pub const FP16_MAX: f32 = 65504.0;
    pub const GOLDEN_ANGLE: f32 = 2.399_963_2;
}

/// Float methods HLSL has built in and glam/`core` do not.
pub trait FloatExt {
    fn saturate(self) -> Self;
    fn lerp(self, other: Self, t: Self) -> Self;
}

impl FloatExt for f32 {
    #[inline]
    fn saturate(self) -> Self {
        self.clamp(0.0, 1.0)
    }

    #[inline]
    fn lerp(self, other: Self, t: Self) -> Self {
        self + (other - self) * t
    }
}

/// UV of the center of pixel `pix`, given `tex_size = (w, h, 1/w, 1/h)`.
pub fn get_uv_u(pix: UVec2, tex_size: Vec4) -> Vec2 {
    (pix.as_vec2() + Vec2::splat(0.5)) * tex_size.zw()
}

/// [`get_uv_u`] for signed pixel coordinates.
pub fn get_uv_i(pix: IVec2, tex_size: Vec4) -> Vec2 {
    (pix.as_vec2() + Vec2::splat(0.5)) * tex_size.zw()
}

/// [`get_uv_u`] for fractional pixel coordinates.
pub fn get_uv(pix: Vec2, tex_size: Vec4) -> Vec2 {
    (pix + Vec2::splat(0.5)) * tex_size.zw()
}

/// HLSL `frac`: `x - floor(x)`, always in `[0, 1)`. Not Rust's `fract`,
/// which truncates towards zero.
pub fn frac(x: f32) -> f32 {
    x - x.floor()
}

pub fn frac_vec2(v: Vec2) -> Vec2 {
    v - v.floor()
}

pub fn frac_vec3(v: Vec3) -> Vec3 {
    v - v.floor()
}

/// HLSL `rcp`.
pub fn rcp(x: f32) -> f32 {
    1.0 / x
}

/// HLSL `reflect(i, n)`: `i - 2 * dot(n, i) * n`.
pub fn reflect(i: Vec3, n: Vec3) -> Vec3 {
    i - 2.0 * n.dot(i) * n
}

/// HLSL `smoothstep`.
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).saturate();
    t * t * (3.0 - 2.0 * t)
}

/// HLSL `step(edge, x)`: 1 when `x >= edge`, else 0.
pub fn step(edge: f32, x: f32) -> f32 {
    if x >= edge { 1.0 } else { 0.0 }
}

pub fn max3(x: f32, y: f32, z: f32) -> f32 {
    x.max(y.max(z))
}

/// Builds a matrix from its rows, the way HLSL `float3x3(...)` reads, so
/// `mat3_from_rows(m) * v` equals HLSL `mul(float3x3(m), v)`.
pub const fn mat3_from_rows(m: [f32; 9]) -> Mat3 {
    Mat3::from_cols(
        Vec3::new(m[0], m[3], m[6]),
        Vec3::new(m[1], m[4], m[7]),
        Vec3::new(m[2], m[5], m[8]),
    )
}

/// Sign-preserving cube root.
pub fn cbrt(x: f32) -> f32 {
    sign(x) * abs_f32(x).powf(1.0 / 3.0)
}

pub fn degrees_to_radians(degrees: f32) -> f32 {
    degrees * core::f32::consts::PI / 180.0
}

pub fn radians_to_degrees(radians: f32) -> f32 {
    radians * (180.0 / core::f32::consts::PI)
}

pub fn inverse_lerp(minv: f32, maxv: f32, v: f32) -> f32 {
    (v - minv) / (maxv - minv)
}

/// Returns `d` such that `lerp(a, d.rgb, d.a)` equals
/// `lerp(lerp(a, b.rgb, b.a), c.rgb, c.a)`.
pub fn prelerp(b: Vec4, c: Vec4) -> Vec4 {
    let denom = b.w + c.w * (1.0 - b.w);
    if denom > 1e-5 {
        ((b.xyz() * (b.w * (1.0 - c.w)) + c.xyz() * c.w) / denom)
            .extend(1.0 - (1.0 - b.w) * (1.0 - c.w))
    } else {
        Vec4::ZERO
    }
}

pub fn inverse_depth_relative_diff(primary_depth: f32, secondary_depth: f32) -> f32 {
    abs_f32(primary_depth.max(1e-20) / secondary_depth.max(1e-20) - 1.0)
}

/// Encodes a scalar in a space which heavily favors small values.
pub fn exponential_squish(len: f32, squish_scale: f32) -> f32 {
    (-(squish_scale * len).clamp(0.0, 100.0)).exp2()
}

/// Inverse of [`exponential_squish`].
pub fn exponential_unsquish(len: f32, squish_scale: f32) -> f32 {
    (-1.0 / squish_scale * (1e-30 + len).log2()).max(0.0)
}

/// Branchy `abs`: early Rust-GPU versions miscompiled `f32::abs`
/// (rust-gpu#468); kept because it is also what the shaders were tuned with.
pub fn abs_f32(x: f32) -> f32 {
    if x >= 0.0 { x } else { -x }
}

pub fn abs_vec2(v: Vec2) -> Vec2 {
    Vec2::new(abs_f32(v.x), abs_f32(v.y))
}

pub fn abs_vec3(v: Vec3) -> Vec3 {
    Vec3::new(abs_f32(v.x), abs_f32(v.y), abs_f32(v.z))
}

pub fn abs_vec4(v: Vec4) -> Vec4 {
    Vec4::new(abs_f32(v.x), abs_f32(v.y), abs_f32(v.z), abs_f32(v.w))
}

pub fn signum_f32(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// HLSL `sign()`.
pub fn sign(val: f32) -> f32 {
    ((0.0 < val) as i32 - (val < 0.0) as i32) as f32
}

pub fn fast_sqrt(x: f32) -> f32 {
    f32::from_bits(0x1fbd_1df5_u32.wrapping_add(x.to_bits() >> 1))
}

pub fn fast_sqrt_vec3(v: Vec3) -> Vec3 {
    Vec3::new(fast_sqrt(v.x), fast_sqrt(v.y), fast_sqrt(v.z))
}

/// Eberly 2014.
pub fn fast_acos(x: f32) -> f32 {
    let abs_x = abs_f32(x);
    let mut res = -0.156583 * abs_x + core::f32::consts::FRAC_PI_2;
    res *= fast_sqrt(1.0 - abs_x);
    if x >= 0.0 {
        res
    } else {
        core::f32::consts::PI - res
    }
}

/// Clip space xy → UV (y down).
pub fn cs_to_uv(cs: Vec2) -> Vec2 {
    cs * Vec2::new(0.5, -0.5) + Vec2::new(0.5, 0.5)
}

/// UV (y down) → clip space xy.
pub fn uv_to_cs(uv: Vec2) -> Vec2 {
    (uv - Vec2::new(0.5, 0.5)) * Vec2::new(2.0, -2.0)
}

/// Building an Orthonormal Basis, Revisited (JCGT 2017).
pub fn build_orthonormal_basis(n: Vec3) -> Mat3 {
    let (b1, b2) = if n.z < 0.0 {
        let a = 1.0 / (1.0 - n.z);
        let b = n.x * n.y * a;
        (
            Vec3::new(1.0 - n.x * n.x * a, -b, n.x),
            Vec3::new(b, n.y * n.y * a - 1.0, -n.y),
        )
    } else {
        let a = 1.0 / (1.0 + n.z);
        let b = -n.x * n.y * a;
        (
            Vec3::new(1.0 - n.x * n.x * a, b, -n.x),
            Vec3::new(b, 1.0 - n.y * n.y * a, -n.y),
        )
    };
    Mat3::from_cols(b1, b2, n)
}

pub fn square(x: f32) -> f32 {
    x * x
}

pub fn exp2_vec3(v: Vec3) -> Vec3 {
    Vec3::new(v.x.exp2(), v.y.exp2(), v.z.exp2())
}

pub fn exp_vec3(v: Vec3) -> Vec3 {
    Vec3::new(v.x.exp(), v.y.exp(), v.z.exp())
}

pub fn powf_vec3(v: Vec3, p: f32) -> Vec3 {
    Vec3::new(v.x.powf(p), v.y.powf(p), v.z.powf(p))
}

pub fn sqrt_vec3(v: Vec3) -> Vec3 {
    Vec3::new(v.x.sqrt(), v.y.sqrt(), v.z.sqrt())
}

/// Ray-sphere hit; `t` is NaN when the ray misses.
#[derive(Clone, Copy, Debug)]
pub struct RaySphereIntersection {
    pub t: f32,
    pub normal: Vec3,
}

impl RaySphereIntersection {
    pub fn is_hit(&self) -> bool {
        self.t >= 0.0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Sphere {
    pub center: Vec3,
    pub radius: f32,
}

impl Sphere {
    pub fn from_center_radius(center: Vec3, radius: f32) -> Self {
        Self { center, radius }
    }

    /// Nearest intersection from outside the sphere.
    pub fn intersect_ray(&self, ray_origin: Vec3, ray_dir: Vec3) -> RaySphereIntersection {
        self.intersect(ray_origin, ray_dir, -1.0)
    }

    /// Far intersection, for rays starting inside the sphere.
    pub fn intersect_ray_inside(&self, ray_origin: Vec3, ray_dir: Vec3) -> RaySphereIntersection {
        self.intersect(ray_origin, ray_dir, 1.0)
    }

    fn intersect(&self, ray_origin: Vec3, ray_dir: Vec3, root_sign: f32) -> RaySphereIntersection {
        let oc = ray_origin - self.center;
        let a = ray_dir.dot(ray_dir);
        let b = 2.0 * oc.dot(ray_dir);
        let c = oc.dot(oc) - self.radius * self.radius;
        let h = b * b - 4.0 * a * c;
        let t = (-b + root_sign * h.sqrt()) / (2.0 * a);
        RaySphereIntersection {
            t,
            normal: (ray_origin + t * ray_dir - self.center).normalize(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RayBoxIntersection {
    pub t_min: f32,
    pub t_max: f32,
}

impl RayBoxIntersection {
    pub fn is_hit(&self) -> bool {
        self.t_min <= self.t_max && self.t_max >= 0.0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub pmin: Vec3,
    pub pmax: Vec3,
}

impl Aabb {
    pub fn from_min_max(pmin: Vec3, pmax: Vec3) -> Self {
        Self { pmin, pmax }
    }

    pub fn from_center_half_extent(center: Vec3, half_extent: Vec3) -> Self {
        Self {
            pmin: center - half_extent,
            pmax: center + half_extent,
        }
    }

    /// Slab test (github.com/tigrazone/glslppm).
    pub fn intersect_ray(&self, ray_origin: Vec3, ray_dir: Vec3) -> RayBoxIntersection {
        let min_interval = (self.pmax - ray_origin) / ray_dir;
        let max_interval = (self.pmin - ray_origin) / ray_dir;
        let a = min_interval.min(max_interval);
        let b = min_interval.max(max_interval);
        RayBoxIntersection {
            t_min: a.x.max(a.y).max(a.z),
            t_max: b.x.min(b.y).min(b.z),
        }
    }

    pub fn contains_point(&self, p: Vec3) -> bool {
        p.cmpge(self.pmin).all() && p.cmple(self.pmax).all()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uv_and_clip_space_round_trip() {
        let uv = Vec2::new(0.25, 0.75);
        assert!((cs_to_uv(uv_to_cs(uv)) - uv).length() < 1e-6);
        assert_eq!(uv_to_cs(Vec2::new(0.0, 0.0)), Vec2::new(-1.0, 1.0));
    }

    #[test]
    fn orthonormal_basis_is_orthonormal() {
        for n in [Vec3::X, Vec3::NEG_Z, Vec3::new(1.0, 2.0, -3.0).normalize()] {
            let m = build_orthonormal_basis(n);
            assert!(m.x_axis.dot(m.y_axis).abs() < 1e-5);
            assert!(m.x_axis.dot(n).abs() < 1e-5);
            assert!((m.x_axis.length() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn mat3_from_rows_matches_hlsl_mul() {
        let m = mat3_from_rows([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        // mul(M, v) = (dot(row0, v), dot(row1, v), dot(row2, v)).
        assert_eq!(m * Vec3::new(1.0, 0.0, 1.0), Vec3::new(4.0, 10.0, 16.0));
    }

    #[test]
    fn frac_floors_negative_values() {
        assert!((frac(-0.25) - 0.75).abs() < 1e-6);
        assert!((frac(1.25) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn prelerp_composes_lerps() {
        let a = Vec3::new(0.1, 0.2, 0.3);
        let b = Vec4::new(0.9, 0.5, 0.1, 0.3);
        let c = Vec4::new(0.2, 0.8, 0.4, 0.6);
        let two_step = a.lerp(b.xyz(), b.w).lerp(c.xyz(), c.w);
        let d = prelerp(b, c);
        assert!((a.lerp(d.xyz(), d.w) - two_step).abs().max_element() < 1e-5);
    }

    #[test]
    fn squish_round_trip() {
        for v in [0.0, 0.5, 3.0, 20.0] {
            let back = exponential_unsquish(exponential_squish(v, 0.25), 0.25);
            assert!((back - v).abs() < 1e-3, "{v} -> {back}");
        }
    }

    #[test]
    fn ray_sphere_and_box() {
        let s = Sphere::from_center_radius(Vec3::new(0.0, 0.0, 5.0), 1.0);
        let hit = s.intersect_ray(Vec3::ZERO, Vec3::Z);
        assert!(hit.is_hit() && (hit.t - 4.0).abs() < 1e-5);
        assert!((hit.normal - Vec3::NEG_Z).length() < 1e-5);
        let inside = s.intersect_ray_inside(Vec3::new(0.0, 0.0, 5.0), Vec3::Z);
        assert!((inside.t - 1.0).abs() < 1e-5);
        assert!(!s.intersect_ray(Vec3::ZERO, Vec3::X).is_hit());

        let b = Aabb::from_center_half_extent(Vec3::new(0.0, 0.0, 5.0), Vec3::ONE);
        let hit = b.intersect_ray(Vec3::ZERO, Vec3::new(0.01, 0.01, 1.0).normalize());
        assert!(hit.is_hit() && hit.t_min > 3.9 && hit.t_min < 4.1);
        assert!(b.contains_point(Vec3::new(0.5, -0.5, 4.5)));
        assert!(!b.intersect_ray(Vec3::ZERO, Vec3::NEG_Z).is_hit());
    }

    #[test]
    fn fast_acos_is_close() {
        for i in -10..=10 {
            let x = i as f32 / 10.0;
            // First-order fit on top of `fast_sqrt`: a few hundredths off.
            assert!((fast_acos(x) - x.acos()).abs() < 0.1, "{x}");
        }
    }
}
