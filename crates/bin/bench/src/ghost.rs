//! The ghosting test: at a captured frame the flight freezes (camera, sun
//! and lights) until the temporal passes converge. The converged image has
//! no motion and so no ghosting; its difference to the image captured in
//! motion measures the error motion causes (ghosting, smearing, lag). One
//! more frozen frame measures shimmer: the frame-to-frame change of a
//! still image.

use serde::Serialize;

/// Frozen frames rendered before the settled capture.
pub const SETTLE_FRAMES: u32 = 64;

/// Results of one captured frame, in 8-bit levels (0–255) of the sRGB
/// output, averaged over the color channels.
#[derive(Clone, Debug, Serialize)]
pub struct GhostFrame {
    pub frame: u32,
    /// Mean of |moving − settled| over the pixels.
    pub ghost_mean: f64,
    /// 99th percentile of |moving − settled|.
    pub ghost_p99: f64,
    /// Mean of |settled − next frame| over the pixels.
    pub shimmer_mean: f64,
}

/// Per-pixel difference of two RGBA8 images: mean of the RGB channels.
fn pixel_diffs(a: &[u8], b: &[u8]) -> Vec<f64> {
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .map(|(pa, pb)| {
            (0..3)
                .map(|c| (pa[c] as f64 - pb[c] as f64).abs())
                .sum::<f64>()
                / 3.0
        })
        .collect()
}

/// Mean and 99th percentile of the per-pixel difference.
pub fn diff_stats(a: &[u8], b: &[u8]) -> (f64, f64) {
    let mut diffs = pixel_diffs(a, b);
    if diffs.is_empty() {
        return (0.0, 0.0);
    }
    let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
    diffs.sort_by(|x, y| x.total_cmp(y));
    let p99 = diffs[((diffs.len() - 1) as f64 * 0.99).round() as usize];
    (mean, p99)
}

/// A heat map of the difference (black: none, white: 64 levels or more),
/// as RGBA8.
pub fn heat_map(a: &[u8], b: &[u8]) -> Vec<u8> {
    pixel_diffs(a, b)
        .into_iter()
        .flat_map(|d| {
            let v = (d * 4.0).min(255.0) as u8;
            [v, v, v, 255]
        })
        .collect()
}

pub fn evaluate(frame: u32, moving: &[u8], settled: &[u8], next: &[u8]) -> GhostFrame {
    let (ghost_mean, ghost_p99) = diff_stats(moving, settled);
    let (shimmer_mean, _) = diff_stats(settled, next);
    GhostFrame {
        frame,
        ghost_mean,
        ghost_p99,
        shimmer_mean,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_images_have_no_error() {
        let a = vec![10, 20, 30, 255, 40, 50, 60, 255];
        let r = evaluate(1, &a, &a, &a);
        assert_eq!((r.ghost_mean, r.ghost_p99, r.shimmer_mean), (0.0, 0.0, 0.0));
    }

    #[test]
    fn differences_are_averaged_over_channels() {
        let a = vec![0, 0, 0, 255, 0, 0, 0, 255];
        let b = vec![30, 0, 0, 255, 90, 90, 90, 255];
        let (mean, p99) = diff_stats(&a, &b);
        assert!((mean - (10.0 + 90.0) / 2.0).abs() < 1e-9);
        assert_eq!(p99, 90.0);
        assert_eq!(heat_map(&a, &b)[4], 255);
    }
}
