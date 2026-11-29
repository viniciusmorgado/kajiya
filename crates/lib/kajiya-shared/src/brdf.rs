//! Lambertian diffuse and GGX specular BRDFs in tangent space (+Z is the
//! surface normal), with VNDF sampling and height-correlated Smith masking.
//!
//! Ported from kajiya's `brdf.hlsl` (Embark Studios, MIT OR Apache-2.0).
//! Values and pdfs are defined with respect to the projected solid angle
//! measure, so `value_over_pdf` already includes the cosine term.

use crate::glam::{UVec2, Vec2, Vec3};
use crate::math::consts::{M_FRAC_1_PI, M_PI, M_TAU};
use crate::math::{FloatExt, frac, reflect};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

/// Size of the pre-integrated GGX FG lookup table.
pub const BRDF_FG_LUT_DIMS: UVec2 = UVec2::new(64, 64);
/// Scale and bias that map `(ndotv, roughness)` in `[0, 1]` to texel
/// centers of the FG LUT.
pub const BRDF_FG_LUT_UV_SCALE: Vec2 = Vec2::new(63.0 / 64.0, 63.0 / 64.0);
pub const BRDF_FG_LUT_UV_BIAS: Vec2 = Vec2::new(0.5 / 64.0, 0.5 / 64.0);

/// Samples whose cosines fall below this are rejected.
pub const BRDF_SAMPLING_MIN_COS: f32 = 1e-5;

/// UV of `(ndotv, roughness)` in the FG LUT.
pub fn brdf_fg_lut_uv(ndotv: f32, roughness: f32) -> Vec2 {
    Vec2::new(ndotv, roughness) * BRDF_FG_LUT_UV_SCALE + BRDF_FG_LUT_UV_BIAS
}

/// A BRDF evaluated for one pair of directions.
#[derive(Clone, Copy, Debug, Default)]
pub struct BrdfValue {
    pub value_over_pdf: Vec3,
    pub value: Vec3,
    pub pdf: f32,
    /// Fraction of energy that passes through this layer to the one below.
    pub transmission_fraction: Vec3,
}

impl BrdfValue {
    pub fn invalid() -> Self {
        Self::default()
    }
}

/// A sampled direction with its BRDF value.
#[derive(Clone, Copy, Debug)]
pub struct BrdfSample {
    pub value_over_pdf: Vec3,
    pub value: Vec3,
    pub pdf: f32,
    pub transmission_fraction: Vec3,
    pub wi: Vec3,
    /// For filtering / firefly suppression.
    pub approx_roughness: f32,
}

impl BrdfSample {
    pub fn invalid() -> Self {
        Self {
            value_over_pdf: Vec3::ZERO,
            value: Vec3::ZERO,
            pdf: 0.0,
            transmission_fraction: Vec3::ZERO,
            wi: Vec3::NEG_Z,
            approx_roughness: 0.0,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.wi.z > 1e-6
    }

    /// The evaluation part of this sample.
    pub fn as_value(&self) -> BrdfValue {
        BrdfValue {
            value_over_pdf: self.value_over_pdf,
            value: self.value,
            pdf: self.pdf,
            transmission_fraction: self.transmission_fraction,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DiffuseBrdf {
    pub albedo: Vec3,
}

impl DiffuseBrdf {
    /// Cosine-weighted hemisphere sample.
    pub fn sample(&self, _wo: Vec3, urand: Vec2) -> BrdfSample {
        let phi = urand.x * M_TAU;
        let cos_theta = (1.0 - urand.y).max(0.0).sqrt();
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();

        let pdf = M_FRAC_1_PI;
        BrdfSample {
            wi: Vec3::new(phi.cos() * sin_theta, phi.sin() * sin_theta, cos_theta),
            pdf,
            value_over_pdf: self.albedo,
            value: self.albedo * pdf,
            transmission_fraction: Vec3::ZERO,
            approx_roughness: 1.0,
        }
    }

    pub fn evaluate(&self, _wo: Vec3, wi: Vec3) -> BrdfValue {
        let pdf = if wi.z > 0.0 { M_FRAC_1_PI } else { 0.0 };
        let value_over_pdf = if wi.z > 0.0 { self.albedo } else { Vec3::ZERO };
        BrdfValue {
            pdf,
            value_over_pdf,
            value: value_over_pdf * pdf,
            transmission_fraction: Vec3::ZERO,
        }
    }

    /// The `urand` that [`DiffuseBrdf::sample`] maps to `wi`.
    pub fn wi_to_primary_sample_space(&self, wi: Vec3) -> Vec2 {
        let cos_theta = wi.z;
        let y = (1.0 - cos_theta * cos_theta).saturate();
        let x = frac(wi.y.atan2(wi.x) / M_TAU);
        Vec2::new(x, y)
    }
}

/// Schlick's Fresnel approximation.
pub fn eval_fresnel_schlick(f0: Vec3, f90: Vec3, cos_theta: f32) -> Vec3 {
    let t = (1.0 - cos_theta).max(0.0);
    let t2 = t * t;
    f0.lerp(f90, t2 * t2 * t)
}

/// A sampled microfacet normal.
#[derive(Clone, Copy, Debug)]
pub struct NdfSample {
    pub m: Vec3,
    pub pdf: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct SmithShadowingMasking {
    pub g: f32,
    pub g_over_g1_wo: f32,
}

impl SmithShadowingMasking {
    pub fn g_smith_ggx_correlated(ndotv: f32, ndotl: f32, a2: f32) -> f32 {
        let lambda_v = ndotl * ((-ndotv * a2 + ndotv) * ndotv + a2).sqrt();
        let lambda_l = ndotv * ((-ndotl * a2 + ndotl) * ndotl + a2).sqrt();
        2.0 * ndotl * ndotv / (lambda_v + lambda_l)
    }

    pub fn g_smith_ggx1(ndotv: f32, a2: f32) -> f32 {
        let tan2_v = (1.0 - ndotv * ndotv) / (ndotv * ndotv);
        2.0 / (1.0 + (1.0 + a2 * tan2_v).sqrt())
    }

    pub fn g_smith_ggx(ndotv: f32, ndotl: f32, a2: f32) -> f32 {
        Self::g_smith_ggx_correlated(ndotv, ndotl, a2)
    }

    pub fn eval(ndotv: f32, ndotl: f32, a2: f32) -> Self {
        let g = Self::g_smith_ggx_correlated(ndotv, ndotl, a2);
        Self {
            g,
            g_over_g1_wo: g / Self::g_smith_ggx1(ndotv, a2),
        }
    }
}

/// GGX microfacet reflection. `roughness` is the GGX alpha (perceptual
/// roughness squared, as stored in [`crate::gbuffer::GbufferData`]).
#[derive(Clone, Copy, Debug)]
pub struct SpecularBrdf {
    pub roughness: f32,
    /// Fresnel reflectance at normal incidence (F0).
    pub albedo: Vec3,
}

impl SpecularBrdf {
    pub fn ggx_ndf(a2: f32, cos_theta: f32) -> f32 {
        let denom_sqrt = cos_theta * cos_theta * (a2 - 1.0) + 1.0;
        a2 / (M_PI * denom_sqrt * denom_sqrt)
    }

    /// The GGX NDF scaled to peak at 1. Never quite reaches zero.
    pub fn ggx_ndf_0_1(a2: f32, cos_theta: f32) -> f32 {
        let denom_sqrt = cos_theta * cos_theta * (a2 - 1.0) + 1.0;
        a2 * a2 / (denom_sqrt * denom_sqrt)
    }

    pub fn pdf_ggx(a2: f32, cos_theta: f32) -> f32 {
        Self::ggx_ndf(a2, cos_theta) * cos_theta
    }

    /// Pdf of the visible-normal distribution.
    pub fn pdf_ggx_vn(a2: f32, wo: Vec3, h: Vec3) -> f32 {
        let g1 = SmithShadowingMasking::g_smith_ggx1(wo.z, a2);
        let d = Self::ggx_ndf(a2, h.z);
        g1 * d * wo.dot(h).max(0.0) / wo.z
    }

    /// Samples the full NDF (not used by [`SpecularBrdf::sample`]).
    pub fn sample_ndf(&self, urand: Vec2) -> NdfSample {
        let a2 = self.roughness * self.roughness;

        let cos2_theta = (1.0 - urand.x) / (1.0 - urand.x + a2 * urand.x);
        let cos_theta = cos2_theta.sqrt();
        let phi = M_TAU * urand.y;

        let sin_theta = (1.0 - cos2_theta).max(0.0).sqrt();

        NdfSample {
            m: Vec3::new(phi.cos() * sin_theta, phi.sin() * sin_theta, cos_theta),
            pdf: Self::pdf_ggx(a2, cos_theta),
        }
    }

    /// Visible-normal sampling (Heitz 2018, jcgt.org/published/0007/04/01;
    /// after Falcor's `Microfacet.slang`).
    pub fn sample_vndf(&self, alpha: f32, wo: Vec3, urand: Vec2) -> NdfSample {
        let alpha_x = alpha;
        let alpha_y = alpha;
        let a2 = alpha_x * alpha_y;

        // The view vector in the hemisphere configuration.
        let vh = Vec3::new(alpha_x * wo.x, alpha_y * wo.y, wo.z).normalize();

        // Orthonormal basis (vh, t1, t2).
        let t1 = if vh.z < 0.9999 {
            Vec3::Z.cross(vh).normalize()
        } else {
            Vec3::X
        };
        let t2 = vh.cross(t1);

        // Parameterization of the projected area of the hemisphere.
        let r = urand.x.sqrt();
        let phi = M_TAU * urand.y;
        let pt1 = r * phi.cos();
        let mut pt2 = r * phi.sin();
        let s = 0.5 * (1.0 + vh.z);
        pt2 = (1.0 - s) * (1.0 - pt1 * pt1).sqrt() + s * pt2;

        // Reproject onto the hemisphere.
        let nh = pt1 * t1 + pt2 * t2 + (1.0 - pt1 * pt1 - pt2 * pt2).max(0.0).sqrt() * vh;

        // Back to the ellipsoid configuration: the half vector.
        let h = Vec3::new(alpha_x * nh.x, alpha_y * nh.y, nh.z.max(0.0)).normalize();

        NdfSample {
            m: h,
            pdf: Self::pdf_ggx_vn(a2, wo, h),
        }
    }

    pub fn sample(&self, wo: Vec3, urand: Vec2) -> BrdfSample {
        let ndf_sample = self.sample_vndf(self.roughness, wo, urand);

        let wi = reflect(-wo, ndf_sample.m);

        if ndf_sample.m.z <= BRDF_SAMPLING_MIN_COS
            || wi.z <= BRDF_SAMPLING_MIN_COS
            || wo.z <= BRDF_SAMPLING_MIN_COS
        {
            return BrdfSample::invalid();
        }

        // Change of variables from the half vector to the light direction.
        let jacobian = 1.0 / (4.0 * wi.dot(ndf_sample.m));

        let fresnel = eval_fresnel_schlick(self.albedo, Vec3::ONE, ndf_sample.m.dot(wi));
        let a2 = self.roughness * self.roughness;
        let cos_theta = ndf_sample.m.z;

        let shadowing_masking = SmithShadowingMasking::eval(wo.z, wi.z, a2);

        BrdfSample {
            pdf: ndf_sample.pdf * jacobian / wi.z,
            wi,
            transmission_fraction: Vec3::ONE - fresnel,
            approx_roughness: self.roughness,
            value_over_pdf: fresnel * shadowing_masking.g_over_g1_wo,
            value: fresnel * shadowing_masking.g * Self::ggx_ndf(a2, cos_theta)
                / (4.0 * wo.z * wi.z),
        }
    }

    pub fn evaluate(&self, wo: Vec3, wi: Vec3) -> BrdfValue {
        if wi.z <= 0.0 || wo.z <= 0.0 {
            return BrdfValue::invalid();
        }

        let a2 = self.roughness * self.roughness;
        let m = (wo + wi).normalize();
        let cos_theta = m.z;

        let pdf_h = Self::pdf_ggx_vn(a2, wo, m);
        let jacobian = 1.0 / (4.0 * wi.dot(m));

        let fresnel = eval_fresnel_schlick(self.albedo, Vec3::ONE, m.dot(wi));
        let shadowing_masking = SmithShadowingMasking::eval(wo.z, wi.z, a2);

        BrdfValue {
            pdf: pdf_h * jacobian / wi.z,
            transmission_fraction: Vec3::ONE - fresnel,
            value_over_pdf: fresnel * shadowing_masking.g_over_g1_wo,
            value: fresnel * shadowing_masking.g * Self::ggx_ndf(a2, cos_theta)
                / (4.0 * wo.z * wi.z),
        }
    }
}

/// Dominant direction of the specular lobe ("Moving Frostbite to PBR").
pub fn specular_dominant_direction(n: Vec3, v: Vec3, roughness: f32) -> Vec3 {
    let r = reflect(-v, n);
    let f = (1.0 - roughness) * ((1.0 - roughness).sqrt() + roughness);
    n.lerp(r, f).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::sample_cosine_hemisphere;

    fn grid(n: u32) -> impl Iterator<Item = Vec2> {
        (0..n * n).map(move |i| {
            Vec2::new(
                ((i % n) as f32 + 0.5) / n as f32,
                ((i / n) as f32 + 0.5) / n as f32,
            )
        })
    }

    fn dir(theta: f32, phi: f32) -> Vec3 {
        Vec3::new(
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        )
    }

    #[test]
    fn diffuse_sample_matches_evaluate() {
        let brdf = DiffuseBrdf {
            albedo: Vec3::new(0.8, 0.5, 0.2),
        };
        let wo = dir(0.3, 0.0);
        for u in grid(8) {
            let s = brdf.sample(wo, u);
            assert!(s.is_valid());
            let e = brdf.evaluate(wo, s.wi);
            assert!((e.value - s.value).abs().max_element() < 1e-6);
            let back = brdf.wi_to_primary_sample_space(s.wi);
            assert!((back - u).abs().max_element() < 1e-4, "{u:?} -> {back:?}");
        }
    }

    #[test]
    fn specular_is_reciprocal_and_consistent() {
        for roughness in [0.05f32, 0.3, 0.8] {
            let brdf = SpecularBrdf {
                roughness,
                albedo: Vec3::new(0.04, 0.5, 1.0),
            };
            let a = dir(0.4, 0.3);
            let b = dir(1.1, 2.5);
            let ab = brdf.evaluate(a, b);
            let ba = brdf.evaluate(b, a);
            // value is defined per projected solid angle, so f(a, b) *
            // cos(a) cos(b) is what is symmetric; value includes 1/(wo.z wi.z).
            assert!(
                (ab.value - ba.value).abs().max_element() < 1e-4,
                "{roughness}"
            );

            for u in grid(8) {
                let s = brdf.sample(a, u);
                if !s.is_valid() {
                    continue;
                }
                let e = brdf.evaluate(a, s.wi);
                assert!((e.pdf - s.pdf).abs() <= s.pdf * 1e-3, "{roughness} {u:?}");
                assert!((e.value - s.value).abs().max_element() <= 1e-3 * s.value.max_element());
                // value_over_pdf is consistent with value / pdf.
                let ratio = s.value / s.pdf;
                assert!(
                    ((ratio - s.value_over_pdf) / s.value_over_pdf)
                        .abs()
                        .max_element()
                        < 1e-3
                );
            }
        }
    }

    #[test]
    fn specular_energy_is_bounded_and_pdf_normalized() {
        // With F0 = 1, the directional albedo of a single-scattering GGX
        // lobe is at most 1 (energy is lost, never gained), and the
        // sampling pdf integrates to (nearly) 1 over the hemisphere.
        for roughness in [0.1f32, 0.5, 1.0] {
            let brdf = SpecularBrdf {
                roughness,
                albedo: Vec3::ONE,
            };
            for theta in [0.0f32, 0.7, 1.3] {
                let wo = dir(theta, 0.0);
                let n = 64;
                let mut albedo = 0.0;
                let mut valid = 0;
                for u in grid(n) {
                    let s = brdf.sample(wo, u);
                    if s.is_valid() {
                        albedo += s.value_over_pdf.x;
                        valid += 1;
                    }
                }
                albedo /= (n * n) as f32;
                let valid_fraction = valid as f32 / (n * n) as f32;
                // Very rough GGX loses well over half of the energy to
                // single scattering (that is what layered_brdf compensates).
                assert!(
                    albedo <= 1.0 + 1e-3 && albedo > 0.25,
                    "{roughness} {theta}: {albedo}"
                );

                // The pdf (projected solid angle) integrates to the fraction
                // of samples that reflect above the horizon. Integrated with
                // cosine-distributed directions; noisy for sharp lobes.
                if roughness >= 0.5 {
                    let m = 128;
                    let mut pdf_integral = 0.0;
                    for u in grid(m) {
                        let wi = sample_cosine_hemisphere(u);
                        pdf_integral += brdf.evaluate(wo, wi).pdf / M_FRAC_1_PI;
                    }
                    pdf_integral /= (m * m) as f32;
                    assert!(
                        (pdf_integral - valid_fraction).abs() < 0.05,
                        "{roughness} {theta}: {pdf_integral} vs {valid_fraction}"
                    );
                }
            }
        }
    }

    #[test]
    fn helpers() {
        assert_eq!(
            eval_fresnel_schlick(Vec3::splat(0.04), Vec3::ONE, 1.0),
            Vec3::splat(0.04)
        );
        assert_eq!(
            eval_fresnel_schlick(Vec3::splat(0.04), Vec3::ONE, 0.0),
            Vec3::ONE
        );
        let d = specular_dominant_direction(Vec3::Z, dir(0.5, 0.0), 0.0);
        assert!((d - reflect(-dir(0.5, 0.0), Vec3::Z)).length() < 1e-6);
        assert!((brdf_fg_lut_uv(0.0, 0.0) - Vec2::splat(0.5 / 64.0)).length() < 1e-7);
        assert!((brdf_fg_lut_uv(1.0, 1.0) - Vec2::splat(63.5 / 64.0)).length() < 1e-7);
        assert!((SpecularBrdf::ggx_ndf_0_1(0.25, 1.0) - 1.0).abs() < 1e-6);
    }
}
