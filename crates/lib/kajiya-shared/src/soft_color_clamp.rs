//! Soft neighborhood clamp for temporal filters.
//!
//! Ported from kajiya's `soft_color_clamp.hlsl` (Embark Studios,
//! MIT OR Apache-2.0).

use crate::glam::Vec3;
use crate::math::{abs_vec3, smoothstep};

/// Like a color bounding-box clamp, but instead of a hard clamp (which does
/// nothing once a noisy neighborhood makes the box huge) it smoothly pulls
/// `history` towards the box around `center`, reducing disocclusion
/// artifacts over time. `ex` is the neighborhood mean, `dev` its deviation.
pub fn soft_color_clamp(center: Vec3, history: Vec3, ex: Vec3, dev: Vec3) -> Vec3 {
    let history_dist = abs_vec3(history - ex) / abs_vec3(history * 0.1).max(dev);
    let closest_pt = history.clamp(center - dev, center + dev);
    Vec3::new(
        history.x + (closest_pt.x - history.x) * smoothstep(1.0, 3.0, history_dist.x),
        history.y + (closest_pt.y - history.y) * smoothstep(1.0, 3.0, history_dist.y),
        history.z + (closest_pt.z - history.z) * smoothstep(1.0, 3.0, history_dist.z),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_history_is_kept_and_outliers_are_clamped() {
        let center = Vec3::splat(0.5);
        let dev = Vec3::splat(0.1);
        let near = Vec3::splat(0.52);
        assert_eq!(soft_color_clamp(center, near, center, dev), near);
        let far = Vec3::splat(5.0);
        let clamped = soft_color_clamp(center, far, center, dev);
        assert!(
            (clamped - Vec3::splat(0.6)).abs().max_element() < 1e-5,
            "{clamped:?}"
        );
    }
}
