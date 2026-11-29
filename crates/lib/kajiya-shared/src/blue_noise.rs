//! Blue-noise sampler of Heitz et al. 2019, "A Low-Discrepancy Sampler that
//! Distributes Monte Carlo Errors as a Blue Noise in Screen Space" (tables
//! from the `blue-noise-sampler` crate).
//!
//! Ported from kajiya's `blue_noise.hlsl` (Embark Studios,
//! MIT OR Apache-2.0). The table buffers are passed in as slices, so this is
//! the same code on the CPU and the GPU; the blue noise *texture* lookup is
//! in `kajiya_shaders::util::blue_noise`.

/// One sample of dimension `sample_dimension` for sample `sample_index` of
/// pixel `(pixel_i, pixel_j)`, in `(0, 1)`. Arguments wrap (128x128 pixels,
/// 256 samples, 256 dimensions).
pub fn blue_noise_sampler(
    pixel_i: i32,
    pixel_j: i32,
    sample_index: i32,
    sample_dimension: i32,
    ranking_tile: &[u32],
    scrambling_tile: &[u32],
    sobol: &[u32],
) -> f32 {
    let pixel_i = pixel_i & 127;
    let pixel_j = pixel_j & 127;
    let sample_index = sample_index & 255;
    let sample_dimension = sample_dimension & 255;
    let pixel = (pixel_i + pixel_j * 128) * 8;

    // XOR the index with the optimized ranking.
    let ranked_sample_index =
        sample_index ^ ranking_tile[(sample_dimension + pixel) as usize] as i32;

    // Fetch the value in the sequence.
    let mut value = sobol[(sample_dimension + ranked_sample_index * 256) as usize] as i32;

    // XOR with the optimized scrambling.
    value ^= scrambling_tile[((sample_dimension % 8) + pixel) as usize] as i32;

    (0.5 + value as f32) / 256.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_tables_give_sobol_values() {
        let ranking = vec![0u32; 128 * 128 * 8];
        let scrambling = vec![0u32; 128 * 128 * 8];
        let sobol: Vec<u32> = (0..256 * 256).map(|i| (i % 256) as u32).collect();
        let v = blue_noise_sampler(5, 7, 3, 9, &ranking, &scrambling, &sobol);
        assert_eq!(v, 9.5 / 256.0);
        // Pixels and indices wrap.
        assert_eq!(
            v,
            blue_noise_sampler(133, 135, 259, 265, &ranking, &scrambling, &sobol)
        );
    }
}
