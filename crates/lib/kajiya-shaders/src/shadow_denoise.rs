//! Sun shadow denoiser: the AMD FidelityFX shadow denoiser as adapted by
//! kajiya. The ray-traced mask is bit-packed into 8x4 tiles, a "megakernel"
//! classifies 8x8 tiles (skipping fully lit / fully shadowed ones) and
//! accumulates the mask temporally with a neighborhood clamp, then three
//! edge-aware a-trous spatial passes (steps 1, 2, 4) filter it.
//!
//! Ported from kajiya's `shadow_denoise/*.hlsl` (Embark Studios, MIT OR
//! Apache-2.0), which wrap AMD's FidelityFX shadow denoiser
//! (`shadow_denoise/ffx/*.hlsl`, MIT; see
//! `LICENSES/AMD-FidelityFX-MIT.txt`). The resource-free
//! parts live in `crate::shared::passes::shadow_denoise::ffx`.
//!
//! Unlike the original, no pass relies on wave intrinsics or on a wave size
//! (AMD's code assumed 32- or 64-wide waves): group-wide reductions go
//! through workgroup memory, so the shaders are correct for any subgroup
//! size. Loads and stores outside of the images are guarded explicitly.

pub mod bitpack_shadow_mask;
pub mod megakernel;
pub mod spatial_filter;
