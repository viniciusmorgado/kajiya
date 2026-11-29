# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - 0.3.0

### Changed

- Rough dielectrics (roughness above 0.4) reuse the diffuse GI rays as
  their reflection candidates instead of tracing reflection rays; metals
  keep the former limit of 0.6.
- Triangle lights at secondary hits (diffuse GI, reflections, irradiance
  cache, world radiance cache) are picked by resampled importance sampling
  and traced with one shadow ray per hit; the diffuse GI and reflection
  tracers used to trace one shadow ray per light, so their cost no longer
  grows with the number of lights. The reference path tracer keeps its
  uniform light sampling.
- New maintainer: the project is maintained independently of Embark Studios.
- Every shader is written in Rust (`kajiya-shaders`) and compiled with
  Rust-GPU by the build script of `kajiya`; HLSL, GLSL and committed SPIR-V
  are gone, and so are DXC and its bundled libraries.
- CPU/GPU types and math live in `kajiya-shared`, used by both sides.
- The Vulkan layer (`kajiya-backend`) moved to ash 0.38, gpu-allocator 0.28
  and Vulkan 1.3: dynamic rendering, synchronization2, timeline semaphores,
  deferred destruction of resources, headless devices and offline shader
  reflection.
- The render graph (`kajiya-rg`) uses synchronization2 barriers and dynamic
  rendering, with typed errors and optional presentation.
- The world renderer takes meshes and textures as CPU data, with generational
  handles and every setting gathered in `RendererSettings`; the window can be
  resized.
- The UI uses egui (`kajiya-egui`) instead of Dear ImGui; `kajiya-simple`
  runs on winit 0.30.
- `kajiya-asset` loads glTF meshes directly (no `bake` step or `cache/`),
  and `.hdr` / `.exr` environments.

### Fixed

- Irradiance cache compaction off-by-one, explicit bounds and NaN guards in
  the ray-traced passes, temporal images cleared on creation.

### Added

- `bench --capture`: saves chosen measured frames of headless runs as PNG,
  to compare image quality between builds.
- `bench`: a deterministic flight through Sponza with moving lights, an
  on-screen overlay and Markdown/JSON reports.
- Frame statistics: GPU timestamps per render graph pass and counters of
  draw calls, dispatches, ray tracing launches and triangles.
- An optional sky ambient term, occluded by SSAO, when ray tracing is not
  available.
- GPU integration tests that run headless (a CPU Vulkan driver such as
  lavapipe is enough).

### Removed

- DLSS support (`ngx_dlss`), the `bake` tool and `kajiya-asset-pipe`, the
  virtual file system, shader hot reloading and the GPU profiler.
