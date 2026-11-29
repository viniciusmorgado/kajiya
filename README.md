<!-- Allow this file to not have a first line heading -->
<!-- markdownlint-disable-file MD041 -->

<!-- inline html -->
<!-- markdownlint-disable-file MD033 -->

<div align="center">

# 💡 kajiya

**Experimental real-time global illumination renderer made with Rust and Vulkan**

[![dependency status](https://deps.rs/repo/github/viniciusmorgado/kajiya/status.svg)](https://deps.rs/repo/github/viniciusmorgado/kajiya)
[![Build status](https://github.com/viniciusmorgado/kajiya/workflows/CI/badge.svg)](https://github.com/viniciusmorgado/kajiya/actions)
</div>

> **Change of maintainer.** kajiya was created at Embark Studios by Tomasz
> Stachowiak ([original repository](https://github.com/EmbarkStudios/kajiya)),
> and Embark no longer maintains it. It is now maintained
> independently by Vinicius Morgado, who is not affiliated with Embark
> Studios; this repository is not endorsed by or connected to Embark. The
> history, licenses and contributors of the original project are kept
> ([`AUTHORS.md`](AUTHORS.md)).
>
> Since the change, every shader is written in Rust and compiled with
> Rust-GPU as part of the build (no HLSL, no DXC), and the renderer runs on
> Vulkan 1.3 with ash 0.38. See the [changelog](CHANGELOG.md).

_(Click for YouTube vids)_

<p align="center">
  <a href="https://www.youtube.com/watch?v=_1g-XhlI_5A">
    <img src="https://img.youtube.com/vi/_1g-XhlI_5A/0.jpg" width="45%" alt="New global illumination in kajiya 0.2">
  </a>
  <a href="https://www.youtube.com/watch?v=e7zTtLm2c8A">
    <img src="https://img.youtube.com/vi/e7zTtLm2c8A/0.jpg" width="45%" alt="New irradiance cache (kajiya renderer)">
  </a>
</p>

---

Its general goal is to get as close as possible to path-traced reference at real-time rates in dynamic scenes, without any precomputed light transport, or manually placed light probes.

`kajiya` does not currently aim to be a fully-featured renderer used to ship games, support all sorts of scenes, lighting phenomena, or a wide range of hardware. It's a hobby project, takes a lot of shortcuts, and is perpetually a work in progress.

For more context on its origins, check out the [announcement article on Embark's Medium](https://medium.com/embarkstudios/homegrown-rendering-with-rust-1e39068e56a7), which also covers how `kajiya` connects to the [`rust-gpu`](https://github.com/Rust-GPU/rust-gpu) project.

![image (5)](https://user-images.githubusercontent.com/16522064/146789417-0cc84f60-157d-4a7d-99f5-79122c1fa982.png)
_Ruins environment rendered in kajiya. [Scene](https://www.unrealengine.com/marketplace/en-US/product/modular-ruins-c) by Crebotoly_

## Features

* Hybrid rendering using a mixture of raster, compute, and ray-tracing
* Dynamic global illumination
  * Fully dynamic geometry and lighting without precomputation
  * Volumetric temporally-recurrent irradiance cache for "infinite" bounces
  * Ray-traced diffuse final gather for high-frequency details
  * Ray-traced specular, falling back to diffuse after the first hit
* Sun with ray-traced soft shadows
* Standard PBR with GGX and roughness/metalness
  * Energy-preserving multi-scattering BRDF
* Reference path-tracing mode
* Temporal super-resolution and anti-aliasing
* Natural tone mapping
* Physically-based glare
* Basic motion blur
* Contrast-adaptive sharpening
* glTF mesh loading (no animations yet)
* A render graph running it all
* Shaders written entirely in Rust ([Rust-GPU](https://github.com/Rust-GPU/rust-gpu)), sharing their types with the CPU

## Technical details

* [Global illumination overview](docs/gi-overview.md)
* Repository highlights:
  * Rust shaders: [`crates/lib/kajiya-shaders/`](crates/lib/kajiya-shaders)
  * Types and math shared by the CPU and the GPU: [`crates/lib/kajiya-shared/`](crates/lib/kajiya-shared)
  * Main render graph passes: [`world_renderer.rs`](crates/lib/kajiya/src/world_renderer.rs) and [`passes/`](crates/lib/kajiya/src/passes)

## Primary platforms

`kajiya` currently works on a limited range of operating systems and hardware.

Hardware:

* Nvidia RTX series
* Nvidia GTX 1060 and newer _with 6+ GB of VRAM_ (slow: driver-emulated ray-tracing)
* AMD Radeon RX 6000 series

Operating systems:

* Windows
* Linux

## Secondary Platforms

`kajiya` has a rudimentary "RTX Off" mode which runs on a wider range of systems, but most of its visual features are disabled. It is also used when the viewer runs with `--no-ray-tracing`.

Hardware:

* GPUs with support for Vulkan 1.3

Operating systems:

* macOS (via MoltenVK; untested since the change of maintainer)

## Dependencies

* [`rustup`](https://rustup.rs/). The shaders are compiled with Rust-GPU, which needs a specific nightly toolchain; the build installs it through `rustup` the first time (pinned in [`crates/lib/kajiya-shader-builder/rust-toolchain.toml`](crates/lib/kajiya-shader-builder/rust-toolchain.toml)). The rest of the project builds on stable Rust.
* A Vulkan 1.3 driver. The Khronos validation layer is optional (`--graphics-debugging`).

### (Some) Linux dependencies

* A C toolchain and linker (e.g. `build-essential` on Debian and Ubuntu)

## Building and running

To build `kajiya` [you need Rust](https://www.rust-lang.org/tools/install).

Once Rust is installed, open a command prompt in the project folder, then build and run the viewer app via:

```
cargo run --bin view --release
```

This will compile a binary in the `target/release` folder, and then run it. The first build also compiles the Rust-GPU shader compiler and the shaders, which takes a while; later builds only recompile the shaders when they change.

For a list of supported command-line switches see `--help`. In order to pass it through `cargo` to the renderer, you need to separate the `cargo` arguments from `view` arguments using `--` e.g.:

```
cargo run --bin view --release -- --help
```

## Loading assets

`kajiya` supports meshes in the [glTF 2.0](https://github.com/KhronosGroup/glTF) format, and also has its own tiny [RON](https://github.com/ron-rs/ron)-based scene format which can refer to multiple glTF 2.0 meshes.

To load either, simply drag-n-drop the `.gltf`, `.glb`, or `.ron` file onto the window of the `view` app, or pass it with `--scene` (`.ron`) or `--mesh` (`.gltf` / `.glb`). See the `assets/` folder for a few bundled examples, e.g.:

```
cargo run --bin view --release -- --scene assets/scenes/car.ron
```

Meshes are loaded directly from the glTF files: textures are decoded and get their mip chains on the CPU.

Please note that only the roughness-metalness workflow in glTF is supported. In Blender that corresponds to _Principled BSDF_.

`kajiya` can also load image-based lights ([examples](http://www.hdrlabs.com/sibl/archive.html)). To do so, drag-n-drop an `.exr` or `.hdr` file onto window of the `view` app.

The loaded assets can be manipulated in the `Scene` section of the UI. The app state is persisted in `view_state.ron`.

## Controls in the `view` app

* WSAD, QE - movement
* Mouse + RMB - rotate the camera
* Mouse + LMB - rotate the sun
* Shift - move faster
* Ctrl - move slower
* Space - switch to reference path tracing
* Tab - show/hide the UI

The keys can be changed in [`keymap.toml`](crates/bin/view/keymap.toml), using [winit's key codes](https://docs.rs/winit/0.30/winit/keyboard/enum.KeyCode.html); pass another file with `--keymap`.

## Resolution scaling

### DPI

For the `view` app, DPI scaling in the operating system affects the physical number of pixels of the rendering output. The `--width` and `--height` parameters correspond to _logical_ window size **and** the internal rendering resolution. Suppose the OS uses DPI scaling of `1.5`, and the app is launched with `--width 1000`, the actual physical width of the window will be `1500` px. Rendering will still happen at `1000` px, with upscaling to `1500` px at the very end, via a Catmull-Rom kernel. Resizing the window changes the rendering resolution the same way.

### Temporal upsampling

`kajiya` can also render at a reduced internal resolution, and reconstruct a larger image via temporal upsampling, trading quality for performance. A custom temporal super-resolution algorithm is used. It results in better quality than what could be achieved by simply spatially scaling up the image at the end.

For example, `--width 1920 --height 1080 --temporal-upsampling 1.5` will produce a `1920x1080` image by upsampling by a factor of `1.5` from `1280x720`. Most of the rendering will then happen with `1.5 * 1.5 = 2.25` times fewer pixels, resulting in an _almost_ 2x speedup.

## Benchmark

```
cargo run --bin bench --release
```

Flies through Sponza (downloaded on the first run) with moving lights, shows FPS, GPU pass times and draw calls on screen, and writes a report to `bench-results/`. See [the benchmark guide](docs/benchmark.md).

## Technical guides

* [Working on Rust shaders](docs/rust-shaders.md)
* [Using `kajiya` as a crate](docs/using-kajiya.md)
* [Benchmark](docs/benchmark.md)

## Known issues

* There are hard limit on mesh data and instance counts. Exceeding those limits will result in errors and Vulkan validation errors / driver crashes.
* Meshes added to the renderer are never released; only instances can be removed.
* Denoising needs more work (always).

## Acknowledgments

This project is made possible by the awesome open source Rust community, and benefits from a multitude of crates 💖🦀

Special shout-outs go to:

* Tomasz Stachowiak, who created `kajiya`, and everyone who contributed to it at and around Embark Studios ([`AUTHORS.md`](AUTHORS.md)).
* Felix Westin for his [MinimalAtmosphere](https://github.com/Fewes/MinimalAtmosphere), which this project uses for sky rendering.
* AMD, especially Dominik Baumeister and Guillaume Boissé for the [FidelityFX Shadow Denoiser](https://gpuopen.com/fidelityfx-denoiser/), which forms the basis of shadow denoising in `kajiya`.
* Maik Klein for the Vulkan wrapper [ash](https://github.com/ash-rs/ash), making it easy for `kajiya` to talk to the GPU.
* The [Rust-GPU](https://github.com/Rust-GPU/rust-gpu) project, which compiles every shader of `kajiya`.
* Traverse Research and Jasper Bekkers for a number of highly relevant crates:
  * Vulkan memory management: [gpu-allocator](https://github.com/Traverse-Research/gpu-allocator)
  * Blue noise sampling: [blue-noise-sampler](https://github.com/Jasper-Bekkers/blue-noise-sampler)
* Troy Sobotka for guidance and mind-bending discussions about color.

Third-party code and data and their licenses are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Contribution

[![Contributor Covenant](https://img.shields.io/badge/contributor%20covenant-v1.4-ff69b4.svg)](CODE_OF_CONDUCT.md)

We welcome community contributions to this project.

Please read our [Contributor Guide](CONTRIBUTING.md) for more information on how to get started. Questions, bug reports and proposals go to the [issue tracker](https://github.com/viniciusmorgado/kajiya/issues).

Any contribution intentionally submitted for inclusion in this project shall comply with the Rust standard licensing model (MIT OR Apache 2.0) and therefore be dual licensed as described below, without any additional terms or conditions:

### License

This contribution is dual licensed under EITHER OF

* Apache License, Version 2.0, ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
* MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.

For clarity, "your" refers to the kajiya maintainers or any other licensee/user of the contribution.
