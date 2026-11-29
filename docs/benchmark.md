# Benchmark

`bench` flies a camera through [Sponza](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza)
(Crytek's version, from the Khronos glTF sample assets) while the sun turns
and colored lights circle the atrium, and reports how fast kajiya renders it.

```
cargo run --bin bench --release
```

On the first run, Sponza (about 50 MB) is downloaded into
`assets/meshes/sponza/`, which git ignores; the model is not redistributed
with kajiya. Pass `--no-download` to fail instead, or `--scene-dir` to use a
copy elsewhere.

## What it measures

The run renders `--warmup` frames (120) at the start position, so pipelines
are created, temporal effects converge and the exposure adapts, then
`--frames` frames (1800) along the flight. Every frame is identical on every
machine: the camera, the sun and the lights advance by frame index, not by
wall-clock time. V-sync is off unless `--vsync` is given.

The overlay (hide it with `--no-overlay`) shows, live:

* FPS and frame time;
* GPU time: the sum of the render graph passes, and the span from the first
  pass to the last one (which also counts idle gaps, e.g. waiting for a
  swapchain image);
* the commands recorded for the frame: draw calls, triangles, compute
  dispatches, ray tracing launches, render graph passes and pipeline binds;
* the slowest GPU passes.

GPU times come from Vulkan timestamp queries written around every render
graph pass; they are read back a couple of frames late.

At the end, a report is printed and written to `bench-results/` (`--output`)
as Markdown and JSON:

* device, driver, ray tracing on/off, resolutions, scene and light counts,
  load time;
* average FPS, 1% and 0.1% low FPS (average FPS over the slowest 1% / 0.1%
  of frames);
* min / mean / median / p95 / p99 / max of the CPU frame time and of the GPU
  time;
* stutter: how many frames take over 25, 33.3 and 50 ms, for the CPU frame
  time and for the GPU time. A count of slow frames varies less between runs
  than a single worst frame;
* the 20 worst CPU frames: frame, position along the flight, frame time, GPU
  time of the same frame, the CPU time of each phase of the frame, and the
  stalling events of the frame;
* the 20 worst GPU frames, each with the three passes that took the most time
  over their own average;
* mean, p99 and max of each CPU phase;
* the stalling events over the run, and how many frames had each;
* commands per frame;
* the average GPU time of every pass, slowest first.

The CPU phases of a frame are:

| Phase | |
|---|---|
| app | the frame callback (moving the camera and the lights) |
| egui | finishing the overlay: layout, font texture uploads, tessellation |
| prepare | building and compiling the render graph; pipelines are created here the first time a pass uses them |
| GPU wait | waiting for the GPU to finish the frame from two frames ago: high when GPU-bound |
| record | writing the frame constants, creating transient resources, recording the passes |
| submit | submitting the passes |
| acquire | acquiring the swapchain image: high when presentation is the bottleneck |
| present | recording, submitting and presenting the final image |
| retire | releasing the frame's resources |
| other | the rest of the frame time: the window event loop and the start of the next frame |

The stalling events are blocking uploads (the CPU waits for the GPU to run
them), waits for an idle GPU, and creation of images, buffers and pipelines.

The JSON also lists every measured frame with its times, phases and events.

Closing the window before the end writes no report.

## Comparing image quality

`--capture` saves measured frames as PNG next to the report
(`kajiya-bench-<run>-frame<n>.png`). Every run renders the same frames, so
captures of two builds can be compared pixel by pixel, e.g. before and after a
change that trades quality for time:

```
cargo run --bin bench --release -- --headless --capture 300,900,1500
```

Captures need `--headless`. Each one waits for the GPU, so the frame after it
is left out of the measurements. Measure times without
`--graphics-debugging`: with the validation layer, runs with captures are
much slower.

## Options

| Option | Default | |
|---|---|---|
| `--width`, `--height` | 1920x1080 | Logical window size and render resolution |
| `--temporal-upsampling` | 1.0 | Render at 1/x of the resolution, reconstruct with TAA |
| `--frames` | 1800 | Measured frames |
| `--warmup` | 120 | Frames before measuring |
| `--lights` | 18 | Moving lights (8 triangle lights each) |
| `--light-intensity` | 40 | Emitted radiance of the lights |
| `--no-ray-tracing` | | Force the "RTX off" path |
| `--vsync` | | Wait for v-sync |
| `--fullscreen` | | Borderless full screen |
| `--no-overlay` | | Hide the statistics window |
| `--capture` | | Measured frames to save as PNG, e.g. `300,900,1500` (`--headless` only) |
| `--graphics-debugging` | | Vulkan validation layer (slow) |

The moving lights are emissive meshes turned into triangle lights. They light
the scene through the ray-traced passes; without ray tracing they only show
as glowing objects. Comparing results only makes sense with the same
options, resolution and ray tracing mode.
