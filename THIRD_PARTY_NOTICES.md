# Third-party notices

kajiya is dual licensed under MIT OR Apache-2.0 ([`LICENSE-MIT`](LICENSE-MIT),
[`LICENSE-APACHE`](LICENSE-APACHE)). It contains or is derived from the works
below, under their own licenses. The full texts are in [`LICENSES/`](LICENSES/).

## Atmosphere (Felix Westin)

- [MinimalAtmosphere](https://github.com/Fewes/MinimalAtmosphere).
- Copyright (c) 2021 Felix Westin.
- License: MIT ([`LICENSES/felix-westin-atmosphere-MIT.txt`](LICENSES/felix-westin-atmosphere-MIT.txt)).
- Used by the sky: `kajiya-shared` (`atmosphere`).

## Oklab (Björn Ottosson)

- Copyright (c) 2021 Björn Ottosson.
- License: MIT ([`LICENSES/oklab-MIT.txt`](LICENSES/oklab-MIT.txt)).
- `kajiya-shared` (`color::oklab`).

## AMD FidelityFX shadow denoiser

- [FidelityFX Denoiser](https://gpuopen.com/fidelityfx-denoiser/).
- Copyright (c) 2021 Advanced Micro Devices, Inc.
- License: MIT ([`LICENSES/AMD-FidelityFX-MIT.txt`](LICENSES/AMD-FidelityFX-MIT.txt)).
- The shadow denoising passes: `kajiya-shared` (`passes::shadow_denoise`) and
  `kajiya-shaders` (`shadow_denoise`), ported to Rust-GPU from the HLSL
  version kajiya used to bundle. The wave intrinsics of the original are
  replaced by workgroup-memory reductions.

## Blue noise textures

- Christoph Peters, "Free blue noise textures"
  (<http://momentsingraphics.de/?p=127>).
- License: CC0 1.0 ([`LICENSES/blue-noise-CC0.txt`](LICENSES/blue-noise-CC0.txt)).
- `assets/images/bluenoise/`; the renderer embeds
  `256_256/LDR_RGBA_0.png`, decoded by the build script of `kajiya`.

## Blue noise sampler tables

- The [`blue-noise-sampler`](https://crates.io/crates/blue-noise-sampler)
  crate (Jasper Bekkers), tables of Heitz et al. 2019, "A Low-Discrepancy
  Sampler that Distributes Monte Carlo Errors as a Blue Noise in Screen
  Space".
- License: MIT (a Cargo dependency).
- Uploaded by `kajiya` for the ray-traced reflections.

## Sample meshes

The meshes in `assets/meshes/` keep the license files that came with them in
their own directories.

## Sponza (benchmark scene)

- Crytek Sponza (Frank Meinl, Crytek; original by Marko Dabrovic), as
  packaged in the [Khronos glTF sample assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza).
- Not part of this repository: `bench` downloads it on the first run into
  `assets/meshes/sponza/`, under the terms stated in that sample's README.
