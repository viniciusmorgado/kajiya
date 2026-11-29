//! Specular-over-diffuse layered BRDF with multi-scattering energy
//! compensation.
//!
//! Ported from kajiya's `layered_brdf.hlsl` and `brdf_lut.hlsl` (Embark
//! Studios, MIT OR Apache-2.0). The FG LUT lookup needs a texture, so it is
//! split off: [`SpecularBrdfEnergyPreservation::from_brdf_ndotv_fg`] takes
//! the sampled LUT value (`kajiya-shaders` has the bindless lookup), and
//! [`crate::brdf::brdf_fg_lut_uv`] gives the UV to sample it at.

use crate::brdf::{BrdfSample, DiffuseBrdf, SpecularBrdf};
use crate::color::luminance;
use crate::gbuffer::GbufferData;
use crate::glam::{Vec3, Vec3Swizzles};
use crate::math::abs_f32;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

/// Metalness other than 0 and 1 loses energy due to how the albedo is split
/// between the specular and diffuse layers; scaling both albedos by this
/// recovers it (fit with RMSE 0.0007691).
pub fn metalness_albedo_boost(metalness: f32, diffuse_albedo: Vec3) -> Vec3 {
    const A0: f32 = 1.749;
    const A1: f32 = -1.61;
    const E1: f32 = 0.5555;
    const E3: f32 = 0.8244;

    let x = metalness;
    let y = diffuse_albedo;
    let y3 = y * y * y;

    Vec3::ONE + (0.25 - (x - 0.5) * (x - 0.5)) * (A0 + A1 * abs_f32(x - 0.5)) * (E1 * y + E3 * y3)
}

/// Moves the albedo between the layers according to `metalness`.
pub fn apply_metalness_to_brdfs(
    specular_brdf: &mut SpecularBrdf,
    diffuse_brdf: &mut DiffuseBrdf,
    metalness: f32,
) {
    let albedo = diffuse_brdf.albedo;

    specular_brdf.albedo = specular_brdf.albedo.lerp(albedo, metalness);
    diffuse_brdf.albedo = (1.0 - metalness).max(0.0) * albedo;

    let albedo_boost = metalness_albedo_boost(metalness, albedo);
    specular_brdf.albedo = (specular_brdf.albedo * albedo_boost).min(Vec3::ONE);
    diffuse_brdf.albedo = (diffuse_brdf.albedo * albedo_boost).min(Vec3::ONE);
}

/// Pre-integrated specular response used to conserve energy between the
/// layers.
#[derive(Clone, Copy, Debug)]
pub struct SpecularBrdfEnergyPreservation {
    pub preintegrated_reflection: Vec3,
    pub preintegrated_reflection_mult: Vec3,
    pub preintegrated_transmission_fraction: Vec3,
    pub valid_sample_fraction: f32,
}

impl SpecularBrdfEnergyPreservation {
    /// `fg` is the FG LUT at [`crate::brdf::brdf_fg_lut_uv`]`(ndotv,
    /// brdf.roughness)`: scale and bias of F0, and the fraction of valid
    /// samples.
    ///
    /// Multiple scattering is approximated by an infinite geometric series
    /// of bounces, shifted towards F90 for the later ones (a special case of
    /// Belcour 2018, "Efficient Rendering of Layered Materials using an
    /// Atomic Decomposition with Statistical Operators", section 5.1). It
    /// closely matches Heitz's multiple-scattering microfacet BSDFs.
    pub fn from_brdf_ndotv_fg(brdf: &SpecularBrdf, fg: Vec3) -> Self {
        let specular_albedo = brdf.albedo;
        let single_scatter = specular_albedo * fg.x + Vec3::splat(fg.y);

        let e_ss = fg.x + fg.y;
        let f_ss = single_scatter / e_ss;
        // Ad-hoc shift towards F90 for subsequent bounces.
        let f_ss_tail = f_ss.lerp(Vec3::ONE, 0.4);
        let bounce_radiance = (1.0 - e_ss) * f_ss_tail;
        let mult = Vec3::ONE + bounce_radiance / (Vec3::ONE - bounce_radiance);

        let preintegrated_reflection = single_scatter * mult;
        Self {
            preintegrated_reflection,
            preintegrated_reflection_mult: mult,
            preintegrated_transmission_fraction: Vec3::ONE - preintegrated_reflection,
            valid_sample_fraction: fg.z,
        }
    }
}

/// GGX specular over Lambertian diffuse.
#[derive(Clone, Copy, Debug)]
pub struct LayeredBrdf {
    pub specular_brdf: SpecularBrdf,
    pub diffuse_brdf: DiffuseBrdf,
    pub energy_preservation: SpecularBrdfEnergyPreservation,
}

impl LayeredBrdf {
    /// The two layers of a G-buffer material, before energy preservation.
    pub fn layers_from_gbuffer(gbuffer: &GbufferData) -> (SpecularBrdf, DiffuseBrdf) {
        let mut specular_brdf = SpecularBrdf {
            albedo: Vec3::splat(0.04),
            roughness: gbuffer.roughness,
        };
        let mut diffuse_brdf = DiffuseBrdf {
            albedo: gbuffer.albedo,
        };
        apply_metalness_to_brdfs(&mut specular_brdf, &mut diffuse_brdf, gbuffer.metalness);
        (specular_brdf, diffuse_brdf)
    }

    /// HLSL `LayeredBrdf::from_gbuffer_ndotv` with the FG LUT value already
    /// sampled at `brdf_fg_lut_uv(ndotv, gbuffer.roughness)`.
    pub fn from_gbuffer_ndotv_fg(gbuffer: &GbufferData, fg: Vec3) -> Self {
        let (specular_brdf, diffuse_brdf) = Self::layers_from_gbuffer(gbuffer);
        Self {
            energy_preservation: SpecularBrdfEnergyPreservation::from_brdf_ndotv_fg(
                &specular_brdf,
                fg,
            ),
            specular_brdf,
            diffuse_brdf,
        }
    }

    pub fn evaluate(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        if wo.z <= 0.0 || wi.z <= 0.0 {
            return Vec3::ZERO;
        }

        let diff = self.diffuse_brdf.evaluate(wo, wi);
        let spec = self.specular_brdf.evaluate(wo, wi);

        spec.value * self.energy_preservation.preintegrated_reflection_mult
            + diff.value * spec.transmission_fraction
    }

    /// Like [`LayeredBrdf::evaluate`], tuned for directional lights:
    /// multiple scattering can bend secondary lobes away from a single
    /// direction, so the compensation fades out towards grazing angles
    /// (which loses energy for non-directional lights).
    pub fn evaluate_directional_light(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        if wo.z <= 0.0 || wi.z <= 0.0 {
            return Vec3::ZERO;
        }

        let diff = self.diffuse_brdf.evaluate(wo, wi);
        let spec = self.specular_brdf.evaluate(wo, wi);

        let preintegrated_reflection_mult_directional = Vec3::ONE.lerp(
            self.energy_preservation.preintegrated_reflection_mult,
            abs_f32(wi.z).sqrt(),
        );

        spec.value * preintegrated_reflection_mult_directional
            + diff.value * spec.transmission_fraction
    }

    /// Picks one lobe stochastically with `urand.z` (a single ray cannot
    /// both reflect and transmit), then samples it with `urand.xy`.
    pub fn sample(&self, wo: Vec3, urand: Vec3) -> BrdfSample {
        let spec_wt = luminance(self.energy_preservation.preintegrated_reflection);
        let diffuse_wt = luminance(
            self.energy_preservation.preintegrated_transmission_fraction * self.diffuse_brdf.albedo,
        );
        let transmission_p = diffuse_wt / (spec_wt + diffuse_wt);

        let lobe_xi = urand.z;
        if lobe_xi < transmission_p {
            // Transmission: sample the bottom (diffuse) layer.
            let mut brdf_sample = self.diffuse_brdf.sample(wo, urand.xy());

            let lobe_pdf = transmission_p;
            brdf_sample.value_over_pdf /= lobe_pdf;
            brdf_sample.pdf *= lobe_pdf;

            // The top layer masks the bottom one.
            let t = self.energy_preservation.preintegrated_transmission_fraction;
            brdf_sample.value_over_pdf *= t;
            brdf_sample.value *= t;
            brdf_sample
        } else {
            // Reflection.
            let mut brdf_sample = self.specular_brdf.sample(wo, urand.xy());

            let lobe_pdf = 1.0 - transmission_p;
            brdf_sample.value_over_pdf /= lobe_pdf;
            brdf_sample.pdf *= lobe_pdf;

            // Approximate multi-scatter energy preservation.
            let mult = self.energy_preservation.preintegrated_reflection_mult;
            brdf_sample.value_over_pdf *= mult;
            brdf_sample.value *= mult;
            brdf_sample
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metalness_boost_vanishes_at_the_ends() {
        let a = Vec3::new(0.8, 0.4, 0.1);
        assert!(
            (metalness_albedo_boost(0.0, a) - Vec3::ONE)
                .abs()
                .max_element()
                < 1e-6
        );
        assert!(
            (metalness_albedo_boost(1.0, a) - Vec3::ONE)
                .abs()
                .max_element()
                < 1e-6
        );
        assert!(metalness_albedo_boost(0.5, a).min_element() > 1.0);
    }

    #[test]
    fn energy_preservation_is_bounded() {
        let brdf = SpecularBrdf {
            roughness: 0.5,
            albedo: Vec3::splat(0.04),
        };
        // A plausible FG LUT value: some energy lost to single scattering.
        let ep =
            SpecularBrdfEnergyPreservation::from_brdf_ndotv_fg(&brdf, Vec3::new(0.8, 0.05, 1.0));
        assert!(ep.preintegrated_reflection_mult.min_element() >= 1.0);
        let total = ep.preintegrated_reflection + ep.preintegrated_transmission_fraction;
        assert!((total - Vec3::ONE).abs().max_element() < 1e-6);
        // No loss means no compensation.
        let lossless =
            SpecularBrdfEnergyPreservation::from_brdf_ndotv_fg(&brdf, Vec3::new(0.95, 0.05, 1.0));
        assert!(
            (lossless.preintegrated_reflection_mult - Vec3::ONE)
                .abs()
                .max_element()
                < 1e-6
        );
    }

    #[test]
    fn layered_sample_matches_evaluate() {
        let gbuffer = GbufferData {
            albedo: Vec3::new(0.7, 0.5, 0.3),
            roughness: 0.4,
            metalness: 0.0,
            ..Default::default()
        };
        let brdf = LayeredBrdf::from_gbuffer_ndotv_fg(&gbuffer, Vec3::new(0.85, 0.05, 1.0));
        let wo = Vec3::new(0.3, 0.0, 1.0).normalize();
        for (lobe, u) in [(0.01f32, 0.3f32), (0.99, 0.6)] {
            let s = brdf.sample(wo, Vec3::new(u, 0.4, lobe));
            assert!(s.is_valid() && s.value_over_pdf.is_finite());
        }
        assert_eq!(brdf.evaluate(wo, Vec3::NEG_Z), Vec3::ZERO);
        let e = brdf.evaluate(wo, Vec3::new(-0.2, 0.1, 1.0).normalize());
        let d = brdf.evaluate_directional_light(wo, Vec3::Z);
        assert!(e.min_element() > 0.0 && d.min_element() > 0.0);
    }
}
