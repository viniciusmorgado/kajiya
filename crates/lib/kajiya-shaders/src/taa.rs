//! Temporal anti-aliasing (and temporal upsampling).
//!
//! The passes run in this order (see the renderer's `passes::taa`):
//! [`reproject_history`] → [`filter_input`] → [`filter_history`] →
//! [`input_prob`] → [`filter_prob`] → [`filter_prob2`] → [`taa`].
//!
//! The color mapping helpers below are ported from kajiya's
//! `taa/taa_common.hlsl` (Embark Studios, MIT OR Apache-2.0), with its
//! active settings: square-root nonlinearity (`TAA_NONLINEARITY_TYPE 1`)
//! applied to the largest color component (`TAA_COLOR_MAPPING_MODE 1`).

use crate::shared::math::max3;
use crate::shared::prelude::*;

pub mod filter_history;
pub mod filter_input;
pub mod filter_prob;
pub mod filter_prob2;
pub mod input_prob;
pub mod reproject_history;
#[allow(clippy::module_inception)]
pub mod taa;

/// Maps linear values to the perceptual space the history is blended in.
pub fn linear_to_perceptual(a: f32) -> f32 {
    a.max(0.0).sqrt()
}

/// Inverse of [`linear_to_perceptual`].
pub fn perceptual_to_linear(a: f32) -> f32 {
    a * a
}

/// Linear color → TAA working color (perceptual brightness, same hue).
pub fn decode_rgb(v: Vec3) -> Vec3 {
    let max_comp = max3(v.x, v.y, v.z);
    v * linear_to_perceptual(max_comp) / max_comp.max(1e-20)
}

/// Inverse of [`decode_rgb`].
pub fn encode_rgb(v: Vec3) -> Vec3 {
    let max_comp = max3(v.x, v.y, v.z);
    v * perceptual_to_linear(max_comp) / max_comp.max(1e-20)
}
