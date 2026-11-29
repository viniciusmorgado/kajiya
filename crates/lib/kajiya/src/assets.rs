//! Data files compiled into the renderer.
//!
//! # Blue noise
//!
//! `assets/images/bluenoise/256_256/LDR_RGBA_0.png` (Christoph Peters' "Free
//! blue noise textures", CC0; see `LICENSES/blue-noise-CC0.txt`) is the only
//! blue noise texture the renderer uses. The build script decodes it, so the
//! renderer needs no image decoder at run time: 256x256 texels, RGBA8, rows
//! top to bottom with no padding (262144 bytes). It is uploaded as linear
//! `R8G8B8A8_UNORM`, without mips.

/// Extent of [`BLUE_NOISE_256_LDR_RGBA_0`].
pub const BLUE_NOISE_EXTENT: [u32; 2] = [256, 256];

/// The blue noise texture of bindless slot
/// `crate::shared::constants::bindless::LUT_BLUE_NOISE_256_LDR_RGBA_0`.
pub static BLUE_NOISE_256_LDR_RGBA_0: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/bluenoise_256_ldr_rgba_0.bin"));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blue_noise_is_256x256_rgba8() {
        assert_eq!(
            BLUE_NOISE_256_LDR_RGBA_0.len(),
            (BLUE_NOISE_EXTENT[0] * BLUE_NOISE_EXTENT[1] * 4) as usize
        );
        // Blue noise covers the whole range in every channel, evenly.
        for channel in 0..4 {
            let values = BLUE_NOISE_256_LDR_RGBA_0
                .iter()
                .skip(channel)
                .step_by(4)
                .map(|&v| v as u64);
            let (sum, min, max) =
                values.fold((0, 255, 0), |(s, lo, hi), v| (s + v, lo.min(v), hi.max(v)));
            let mean = sum as f64 / (256.0 * 256.0);
            assert!((mean - 127.5).abs() < 2.0, "channel {channel} mean {mean}");
            assert_eq!((min, max), (0, 255));
        }
    }
}
