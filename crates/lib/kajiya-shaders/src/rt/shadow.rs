//! The miss shader of shadow rays.
//!
//! Ported from kajiya's `rt/shadow.rmiss.hlsl` (Embark Studios, MIT OR
//! Apache-2.0).

use crate::shared::rt::ShadowRayPayload;
use spirv_std::spirv;

/// Nothing was hit: the ray is not shadowed.
#[spirv(miss)]
pub fn shadow_rmiss(#[spirv(incoming_ray_payload)] payload: &mut ShadowRayPayload) {
    payload.is_shadowed = 0;
}
