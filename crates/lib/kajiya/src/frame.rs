//! Per-frame inputs and the exposure state carried between frames.
//!
//! Derived from kajiya's `frame_desc.rs` and the exposure part of
//! `world_renderer.rs` (Embark Studios, MIT OR Apache-2.0).

use crate::settings::{DynamicExposure, RenderMode};
use crate::shared::camera::CameraMatrices;
use glam::{Vec2, Vec3};

/// What changes every frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldFrameDesc {
    pub camera_matrices: CameraMatrices,
    /// Internal render resolution, before any temporal upsampling.
    pub render_extent: [u32; 2],
    /// Direction towards the sun.
    pub sun_direction: Vec3,
}

/// Exposure compensation is split in two: a pre-exposure applied to
/// lighting early, so values fit small texture formats, and the rest
/// applied in post.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExposureState {
    /// Multiplies all lighting early in the pipeline.
    pub pre_mult: f32,
    /// The remaining multiplier, applied in post.
    pub post_mult: f32,
    /// The pre-multiplier of the previous frame.
    pub pre_mult_prev: f32,
    /// `pre_mult / pre_mult_prev`.
    pub pre_mult_delta: f32,
}

impl Default for ExposureState {
    fn default() -> Self {
        Self {
            pre_mult: 1.0,
            post_mult: 1.0,
            pre_mult_prev: 1.0,
            pre_mult_delta: 1.0,
        }
    }
}

impl ExposureState {
    /// Moves towards the exposure `ev_mult` (a linear multiplier).
    pub fn update(&mut self, render_mode: RenderMode, ev_mult: f32) {
        self.pre_mult_prev = self.pre_mult;
        match render_mode {
            RenderMode::Standard => {
                // Blend the pre-exposure smoothly; the rest goes to post.
                self.pre_mult = self.pre_mult * 0.9 + ev_mult * 0.1;
                self.post_mult = ev_mult / self.pre_mult;
            }
            RenderMode::Reference => {
                // The path tracer does not need pre-exposure.
                self.pre_mult = 1.0;
                self.post_mult = ev_mult;
            }
        }
        self.pre_mult_delta = self.pre_mult / self.pre_mult_prev;
    }
}

/// Bias of the automatic exposure, in EV.
const DYNAMIC_EXPOSURE_BIAS: f32 = -2.0;

/// The smoothed image luminance automatic exposure follows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DynamicExposureState {
    ev_fast: f32,
    ev_slow: f32,
}

impl DynamicExposureState {
    /// The exposure correction in EV (0 when disabled).
    pub fn ev_smoothed(&self, settings: &DynamicExposure) -> f32 {
        if settings.enabled {
            (self.ev_slow + self.ev_fast) * 0.5 + DYNAMIC_EXPOSURE_BIAS
        } else {
            0.0
        }
    }

    /// Adapts towards `ev` over `dt` seconds.
    pub fn update(&mut self, settings: &DynamicExposure, ev: f32, dt: f32) {
        if !settings.enabled {
            return;
        }
        let ev = ev.clamp(-16.0, 16.0);
        let dt = dt * settings.speed_log2.exp2();

        let t_fast = 1.0 - (-dt).exp();
        self.ev_fast = (ev - self.ev_fast) * t_fast + self.ev_fast;

        let t_slow = 1.0 - (-0.25 * dt).exp();
        self.ev_slow = (ev - self.ev_slow) * t_slow + self.ev_slow;
    }
}

/// Radical inverse of `n` in `base` (Halton sequence).
pub(crate) fn radical_inverse(mut n: u32, base: u32) -> f32 {
    let mut val = 0.0f32;
    let inv_base = 1.0f32 / base as f32;
    let mut inv_bi = inv_base;
    while n > 0 {
        let d_i = n % base;
        val += d_i as f32 * inv_bi;
        n /= base;
        inv_bi *= inv_base;
    }
    val
}

/// kajiya's TAA jitter: 128 points of the (2, 3) Halton sequence, centered
/// on the pixel.
pub(crate) fn supersample_offsets() -> Vec<Vec2> {
    (1..=128)
        .map(|i| Vec2::new(radical_inverse(i, 2) - 0.5, radical_inverse(i, 3) - 0.5))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton_jitter_is_centered() {
        let offsets = supersample_offsets();
        assert_eq!(offsets.len(), 128);
        assert_eq!(offsets[0], Vec2::new(0.0, 1.0 / 3.0 - 0.5));
        let mean = offsets.iter().sum::<Vec2>() / offsets.len() as f32;
        assert!(mean.length() < 0.02, "{mean}");
        assert!(offsets.iter().all(|o| o.abs().max_element() <= 0.5));
    }

    #[test]
    fn exposure_converges_and_splits() {
        let mut state = ExposureState::default();
        for _ in 0..200 {
            state.update(RenderMode::Standard, 4.0);
        }
        assert!((state.pre_mult - 4.0).abs() < 1e-3);
        assert!((state.pre_mult * state.post_mult - 4.0).abs() < 1e-3);
        assert!((state.pre_mult_delta - 1.0).abs() < 1e-3);

        state.update(RenderMode::Reference, 2.0);
        assert_eq!((state.pre_mult, state.post_mult), (1.0, 2.0));
    }

    #[test]
    fn dynamic_exposure_only_when_enabled() {
        let mut settings = DynamicExposure::default();
        let mut state = DynamicExposureState::default();
        state.update(&settings, 3.0, 1.0);
        assert_eq!(state.ev_smoothed(&settings), 0.0);

        settings.enabled = true;
        for _ in 0..100 {
            state.update(&settings, 3.0, 1.0);
        }
        assert!((state.ev_smoothed(&settings) - (3.0 + DYNAMIC_EXPOSURE_BIAS)).abs() < 1e-2);
    }
}
