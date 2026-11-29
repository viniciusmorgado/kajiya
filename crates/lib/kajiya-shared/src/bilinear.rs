//! Bilinear footprint with custom weights, from "Fast Denoising with Self
//! Stabilizing Recurrent Blurs".
//!
//! Ported from kajiya's `bilinear.hlsl` (Embark Studios, MIT OR Apache-2.0).

use crate::glam::{IVec2, Vec2, Vec4};

#[derive(Clone, Copy, Debug)]
pub struct Bilinear {
    /// Texel of the top-left tap.
    pub origin: Vec2,
    /// Fractional position between the taps.
    pub weights: Vec2,
}

impl Bilinear {
    /// HLSL `get_bilinear_filter`.
    pub fn new(uv: Vec2, tex_size: Vec2) -> Self {
        let p = uv * tex_size - Vec2::splat(0.5);
        Self {
            origin: p.trunc(),
            // HLSL `frac`, not Rust's `fract`.
            weights: p - p.floor(),
        }
    }

    pub fn px0(&self) -> IVec2 {
        self.origin.as_ivec2()
    }

    pub fn px1(&self) -> IVec2 {
        self.origin.as_ivec2() + IVec2::new(1, 0)
    }

    pub fn px2(&self) -> IVec2 {
        self.origin.as_ivec2() + IVec2::new(0, 1)
    }

    pub fn px3(&self) -> IVec2 {
        self.origin.as_ivec2() + IVec2::new(1, 1)
    }

    /// Weights of `px0..px3`, multiplied by `custom_weights`
    /// (HLSL `get_bilinear_custom_weights`).
    pub fn custom_weights(&self, custom_weights: Vec4) -> Vec4 {
        let w = self.weights;
        Vec4::new(
            (1.0 - w.x) * (1.0 - w.y),
            w.x * (1.0 - w.y),
            (1.0 - w.x) * w.y,
            w.x * w.y,
        ) * custom_weights
    }
}

/// Blends the four taps with weights `w`, optionally renormalizing.
pub fn apply_bilinear_custom_weights(
    s00: Vec4,
    s10: Vec4,
    s01: Vec4,
    s11: Vec4,
    w: Vec4,
    normalize: bool,
) -> Vec4 {
    let r = s00 * w.x + s10 * w.y + s01 * w.z + s11 * w.w;
    if normalize { r / w.dot(Vec4::ONE) } else { r }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_matches_hardware_filtering() {
        let size = Vec2::new(8.0, 4.0);
        // Halfway between texel centers 2 and 3 in x, on texel 1 in y.
        let f = Bilinear::new(Vec2::new(3.0 / 8.0, 1.5 / 4.0), size);
        assert_eq!(f.px0(), IVec2::new(2, 1));
        assert_eq!(f.px3(), IVec2::new(3, 2));
        let w = f.custom_weights(Vec4::ONE);
        assert!((w - Vec4::new(0.5, 0.5, 0.0, 0.0)).abs().max_element() < 1e-6);
        let r = apply_bilinear_custom_weights(
            Vec4::splat(1.0),
            Vec4::splat(3.0),
            Vec4::ZERO,
            Vec4::ZERO,
            w * 2.0,
            true,
        );
        assert!((r - Vec4::splat(2.0)).abs().max_element() < 1e-6);
    }
}
