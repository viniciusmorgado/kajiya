//! Ray cones for texture LOD selection (Akenine-Möller et al., "Texture
//! Level of Detail Strategies for Real-Time Ray Tracing", Ray Tracing Gems
//! chapter 20).
//!
//! Ported from kajiya's `ray_cone.hlsl` (Embark Studios, MIT OR Apache-2.0).

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct RayCone {
    pub width: f32,
    pub spread_angle: f32,
}

impl RayCone {
    pub fn from_spread_angle(spread_angle: f32) -> Self {
        Self {
            width: 0.0,
            spread_angle,
        }
    }

    pub fn from_width_spread_angle(width: f32, spread_angle: f32) -> Self {
        Self {
            width,
            spread_angle,
        }
    }

    /// The cone after traveling `hit_t` and hitting a surface that widens
    /// it by `surface_spread_angle`.
    pub fn propagate(&self, surface_spread_angle: f32, hit_t: f32) -> Self {
        Self {
            width: self.spread_angle * hit_t + self.width,
            spread_angle: self.spread_angle + surface_spread_angle,
        }
    }

    pub fn width_at_t(&self, hit_t: f32) -> f32 {
        self.width + self.spread_angle * hit_t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn propagation() {
        let c = RayCone::from_spread_angle(0.01).propagate(0.02, 10.0);
        assert!((c.width - 0.1).abs() < 1e-6);
        assert!((c.spread_angle - 0.03).abs() < 1e-6);
        assert!((c.width_at_t(10.0) - 0.4).abs() < 1e-6);
    }
}
