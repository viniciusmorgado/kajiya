//! kajiya benchmark: a deterministic camera flight through Sponza, lit by
//! the sun and by moving colored lights, with an on-screen overlay and a
//! report of frame times, GPU pass times and recorded commands.
//!
//! ```text
//! cargo run --bin bench --release
//! ```
//!
//! Sponza is downloaded on the first run into `assets/meshes/sponza/`.
//! Every frame is the same on every machine: the camera, the sun and the
//! lights advance by frame index, not by wall-clock time. The report goes to
//! `bench-results/` as Markdown and JSON. `--headless` renders offscreen,
//! without a window (e.g. on CI machines).

mod capture;
mod download;
mod ghost;
mod scene;
mod stats;

use clap::Parser;
use kajiya::backend::instance::InstanceDesc;
use kajiya::backend::{AccessType, Device, DeviceDesc, Format, ImageDesc, Instance};
use kajiya::passes::output::final_blit;
use kajiya::rg::Renderer;
use kajiya::{AddMeshOptions, InstanceId, WorldRendererOptions};
use kajiya_simple::egui::{self, Color32, RichText};
use kajiya_simple::*;
use scene::Bounds;
use stats::{Collector, RunInfo};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Parser)]
#[command(name = "bench", about = "kajiya benchmark: a flight through Sponza.")]
struct Opt {
    #[arg(long, default_value_t = 1920)]
    width: u32,

    #[arg(long, default_value_t = 1080)]
    height: u32,

    /// Frames measured along the flight.
    #[arg(long, default_value_t = 1800)]
    frames: u32,

    /// Frames rendered at the start position before measuring (pipeline
    /// creation, temporal accumulation, exposure adaptation).
    #[arg(long, default_value_t = 120)]
    warmup: u32,

    /// Moving lights (each is an emissive octahedron of 8 triangle lights).
    #[arg(long, default_value_t = 18)]
    lights: usize,

    /// Emitted radiance of the lights.
    #[arg(long, default_value_t = 40.0)]
    light_intensity: f32,

    #[arg(long, default_value_t = 1.0)]
    temporal_upsampling: f32,

    /// Waits for v-sync (off by default, to measure the renderer).
    #[arg(long)]
    vsync: bool,

    /// Disables hardware ray tracing even when the device supports it.
    #[arg(long)]
    no_ray_tracing: bool,

    /// Renders offscreen, without a window or overlay.
    #[arg(long)]
    headless: bool,

    /// Hides the statistics overlay.
    #[arg(long)]
    no_overlay: bool,

    #[arg(long)]
    fullscreen: bool,

    #[arg(long)]
    physical_device_index: Option<usize>,

    /// Enables the Vulkan validation layer, when it is installed.
    #[arg(long)]
    graphics_debugging: bool,

    /// Where Sponza is (or is downloaded to).
    #[arg(long, default_value = "assets/meshes/sponza")]
    scene_dir: PathBuf,

    /// Fails instead of downloading Sponza when it is missing.
    #[arg(long)]
    no_download: bool,

    /// Where the report is written.
    #[arg(long, default_value = "bench-results")]
    output: PathBuf,

    /// Measured frames to save as PNG next to the report, e.g. `300,900,1500`
    /// (headless runs only). Frames are deterministic, so captures of two
    /// runs can be compared pixel by pixel.
    #[arg(long, value_delimiter = ',')]
    capture: Vec<u32>,

    /// At every `--capture` frame, freeze the scene until the temporal
    /// passes converge and report how far the moving image was from the
    /// converged one (ghosting) and the shimmer of the still image (headless
    /// runs only; the timings of such runs are not meaningful).
    #[arg(long)]
    ghost_test: bool,

    /// Turns motion blur off (it hides ghosting in captures).
    #[arg(long)]
    no_motion_blur: bool,
}

/// Simulated time step of the lights, as if the run was at 60 FPS.
const SIMULATED_DT: f32 = 1.0 / 60.0;

/// Adaptation speed (log2) that keeps the automatic exposure still.
const EXPOSURE_FROZEN_SPEED_LOG2: f32 = -100.0;

/// The scene and the measurements of a run.
struct Bench {
    /// Render the last frame's scene again, without advancing or measuring
    /// (the ghosting test).
    frozen: bool,
    ghost_frames: Vec<ghost::GhostFrame>,
    /// Unix time of the start of the run, in the file names of its outputs.
    stamp: u64,
    /// The next frame time includes a capture's stall; leave it out.
    skip_next_sample: bool,
    bounds: Bounds,
    lights: Vec<InstanceId>,
    warmup: u32,
    frames: u32,
    collector: Collector,
    info: RunInfo,
    frame_count: u32,
    last_frame: Instant,
    fps_smoothed: f64,
}

impl Bench {
    /// Loads Sponza and the lights into `world`.
    fn new(
        world: &mut WorldRenderer,
        opt: &Opt,
        gltf_path: &std::path::Path,
    ) -> anyhow::Result<Self> {
        let load_start = Instant::now();
        println!("Loading {gltf_path:?}...");
        let sponza = kajiya_asset::load_gltf(gltf_path, 1.0)?;
        let bounds = Bounds::of(&sponza);
        let sponza_mesh = world.add_mesh(&sponza, AddMeshOptions::new())?;
        world.add_instance(sponza_mesh, Affine3A::IDENTITY)?;

        let light_meshes = scene::light_meshes(opt.light_intensity)
            .iter()
            .map(|mesh| world.add_mesh(mesh, AddMeshOptions::new().use_lights(true)))
            .collect::<Result<Vec<_>, _>>()?;
        let lights: Vec<InstanceId> = (0..opt.lights)
            .map(|i| {
                world.add_instance(
                    light_meshes[scene::light_mesh_index(i)],
                    Affine3A::from_translation(scene::light_position(&bounds, i, opt.lights, 0.0)),
                )
            })
            .collect::<Result<_, _>>()?;
        let load_seconds = load_start.elapsed().as_secs_f64();
        println!(
            "Loaded {} triangles and {} textures in {load_seconds:.2} s",
            sponza.indices.len() / 3,
            sponza.textures.len()
        );

        let exposure = &mut world.settings_mut().exposure;
        exposure.dynamic_exposure.enabled = true;
        exposure.dynamic_exposure.histogram_clipping.low = 0.1;
        exposure.dynamic_exposure.histogram_clipping.high = 0.1;
        world.settings_mut().motion_blur = !opt.no_motion_blur;

        let ray_tracing = world.ray_traced_passes_active();
        let device = world.device().physical_device();
        let info = RunInfo {
            kajiya_version: env!("CARGO_PKG_VERSION"),
            device: device.name(),
            driver_version: driver_version(
                device.properties.vendor_id,
                device.properties.driver_version,
            ),
            ray_tracing,
            headless: opt.headless,
            output_extent: [opt.width, opt.height],
            render_extent: world.render_extent(),
            temporal_upsampling: opt.temporal_upsampling,
            vsync: opt.vsync && !opt.headless,
            frames: opt.frames,
            warmup_frames: opt.warmup,
            lights: opt.lights,
            scene_triangles: (sponza.indices.len() / 3 + opt.lights * 8) as u64,
            scene_meshes: 1 + light_meshes.len(),
            scene_instances: 1 + lights.len(),
            triangle_lights: if ray_tracing { opt.lights * 8 } else { 0 },
            scene_textures: sponza.textures.len(),
            load_seconds,
        };

        Ok(Self {
            bounds,
            lights,
            warmup: opt.warmup,
            frames: opt.frames,
            collector: Collector::default(),
            info,
            frame_count: 0,
            stamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or_default(),
            skip_next_sample: false,
            frozen: false,
            ghost_frames: Vec::new(),
            last_frame: Instant::now(),
            fps_smoothed: 0.0,
        })
    }

    fn total_frames(&self) -> u32 {
        self.warmup + self.frames
    }

    /// The measured index of the frame [`Self::frame`] last returned, if it
    /// is measured.
    fn last_measured_frame(&self) -> Option<u32> {
        (self.frame_count > self.warmup).then(|| self.frame_count - 1 - self.warmup)
    }

    /// Advances the scene by one frame and records the previous one.
    /// Returns what to render and whether this is the last frame.
    fn frame(
        &mut self,
        world: &mut WorldRenderer,
        stats: &FrameStats,
        render_extent: [u32; 2],
        output_extent: [u32; 2],
    ) -> (WorldFrameDesc, bool) {
        let now = Instant::now();
        let frame_ms = (now - self.last_frame).as_secs_f64() * 1000.0;
        self.last_frame = now;

        if self.frozen {
            // The scene of the last frame again: nothing advances or counts.
            let k = self
                .frame_count
                .saturating_sub(1)
                .saturating_sub(self.warmup);
            let desc = self.scene(world, k, true, render_extent);
            return (desc, false);
        }

        let measuring = self.frame_count >= self.warmup;
        let k = self.frame_count.saturating_sub(self.warmup);

        // The first measured frame's time includes the warm-up's last one.
        if measuring && k > 0 && !std::mem::take(&mut self.skip_next_sample) {
            self.collector.add(k - 1, frame_ms, stats);
        }
        if k == 0 {
            self.info.output_extent = output_extent;
            self.info.render_extent = render_extent;
        }
        if frame_ms > 0.0 {
            let instant_fps = 1000.0 / frame_ms;
            self.fps_smoothed = if self.fps_smoothed == 0.0 {
                instant_fps
            } else {
                self.fps_smoothed * 0.95 + instant_fps * 0.05
            };
        }

        let desc = self.scene(world, k, measuring, render_extent);
        self.frame_count += 1;
        let done = self.frame_count > self.total_frames();
        (desc, done)
    }

    /// Places the lights for measured frame `k` (or the start, during the
    /// warm-up) and returns the view to render.
    fn scene(
        &self,
        world: &mut WorldRenderer,
        k: u32,
        measuring: bool,
        render_extent: [u32; 2],
    ) -> WorldFrameDesc {
        let t = if measuring {
            k as f32 / self.frames.max(1) as f32
        } else {
            0.0
        };

        let light_time = k as f32 * SIMULATED_DT;
        for (i, &light) in self.lights.iter().enumerate() {
            let _ = world.set_instance_transform(
                light,
                Affine3A::from_translation(scene::light_position(
                    &self.bounds,
                    i,
                    self.lights.len(),
                    light_time,
                )),
            );
        }

        let pose = scene::camera_at(&self.bounds, t);
        let lens = CameraLens {
            aspect_ratio: render_extent[0] as f32 / render_extent[1].max(1) as f32,
            vertical_fov: 62.0,
            ..Default::default()
        };
        WorldFrameDesc {
            camera_matrices: CameraBodyMatrices::look_at(pose.position, pose.target).through(&lens),
            render_extent,
            sun_direction: scene::sun_direction(t),
        }
    }

    /// Writes the report; `false` when the run did not finish.
    fn finish(self, output: &std::path::Path) -> anyhow::Result<()> {
        // Frames are counted, not samples: frames after a capture are left
        // out of the samples.
        if self.frame_count <= self.total_frames() {
            println!(
                "The run was interrupted after {} of {} frames; no report written.",
                self.frame_count.saturating_sub(self.warmup),
                self.frames
            );
            return Ok(());
        }
        let mut report = self.collector.finish(self.info);
        report.ghost_test = self.ghost_frames;
        let path = report.write(output, self.stamp)?;
        println!("\n{}", report.to_markdown());
        println!("Report written to {path:?} (and .json)");
        Ok(())
    }
}

fn main() -> anyhow::Result<()> {
    let opt = Opt::parse();
    if opt.ghost_test && (!opt.headless || opt.capture.is_empty()) {
        anyhow::bail!("--ghost-test needs --headless and --capture");
    }
    if !opt.capture.is_empty() && !opt.headless {
        anyhow::bail!("--capture needs --headless");
    }
    let gltf_path = download::ensure_sponza(&opt.scene_dir, !opt.no_download)?;
    if opt.headless {
        run_headless(&opt, &gltf_path)
    } else {
        run_windowed(&opt, &gltf_path)
    }
}

fn run_windowed(opt: &Opt, gltf_path: &std::path::Path) -> anyhow::Result<()> {
    let mut kajiya = SimpleMainLoop::builder()
        .resolution([opt.width, opt.height])
        .vsync(opt.vsync)
        .graphics_debugging(opt.graphics_debugging)
        .physical_device_index(opt.physical_device_index)
        .temporal_upsampling(opt.temporal_upsampling)
        .ray_tracing(!opt.no_ray_tracing)
        .default_log_level(log::LevelFilter::Info)
        .fullscreen(opt.fullscreen.then_some(FullscreenMode::Borderless))
        .build(WindowAttributes::default().with_title("kajiya benchmark — Sponza"))?;

    let mut bench = Bench::new(&mut kajiya.world_renderer, opt, gltf_path)?;
    let overlay = !opt.no_overlay;

    kajiya.run(|ctx| {
        let size = ctx.window.inner_size();
        let (desc, done) = bench.frame(
            ctx.world_renderer,
            ctx.stats,
            ctx.render_extent,
            [size.width, size.height],
        );
        if overlay {
            draw_overlay(&ctx, &bench);
        }
        if done {
            ctx.request_exit();
        }
        desc
    })?;

    bench.finish(&opt.output)
}

fn run_headless(opt: &Opt, gltf_path: &std::path::Path) -> anyhow::Result<()> {
    env_logger_init();
    let instance = Instance::new(InstanceDesc {
        validation: opt.graphics_debugging,
        display: None,
    })?;
    let device = Device::new(DeviceDesc {
        instance,
        device_index: opt.physical_device_index,
        shader_library: kajiya::shader_library::library(),
        require_ray_tracing: false,
    })?;
    println!("Device: {}", device.physical_device().name());

    let output_extent = [opt.width.max(1), opt.height.max(1)];
    let render_extent =
        output_extent.map(|v| ((v as f32 / opt.temporal_upsampling.max(1.0)) as u32).max(1));
    let mut world = WorldRenderer::new_with_options(
        render_extent,
        output_extent,
        &device,
        WorldRendererOptions {
            allow_ray_tracing: !opt.no_ray_tracing,
            ..Default::default()
        },
    )?;
    let mut graph = Renderer::new(&device)?;
    let mut bench = Bench::new(&mut world, opt, gltf_path)?;

    let mut stats = FrameStats::default();
    // One frame more than warm-up + measured: the last sample is the time
    // between the last two frames.
    let total = bench.total_frames() + 1;
    let mut next_progress = 0;
    let mut ghost: Option<GhostState> = None;
    loop {
        // Time-dependent effects (exposure adaptation, motion blur) advance by
        // a fixed step, so headless runs render the same images every time.
        let dt = SIMULATED_DT;

        let app_start = Instant::now();
        let (desc, done) = bench.frame(&mut world, &stats, render_extent, output_extent);
        let mut cpu = CpuFrameTimes {
            frame_fn_ms: elapsed_ms(app_start),
            ..Default::default()
        };

        // A capture in motion, or, during a ghosting test, the settled frame
        // and the one after it.
        let capture_frame = match &ghost {
            None => bench
                .last_measured_frame()
                .filter(|frame| opt.capture.contains(frame)),
            Some(g) => (g.frozen_frames + 1 >= ghost::SETTLE_FRAMES).then_some(g.frame),
        };

        let mut recorded: anyhow::Result<()> = Ok(());
        let mut exported = None;
        let prepare_start = Instant::now();
        graph.prepare_frame(|rg| {
            recorded = (|| {
                let image = world.prepare_render_graph(rg, &desc)?;
                let mut target = rg.create(ImageDesc::new_2d(Format::R8G8B8A8Unorm, output_extent));
                final_blit(rg, &image, &mut target);
                if capture_frame.is_some() {
                    exported = Some(rg.export(target, AccessType::TransferRead));
                }
                Ok(())
            })();
        })?;
        cpu.prepare_ms = elapsed_ms(prepare_start);
        if let Err(err) = recorded {
            graph.discard_prepared_frame();
            return Err(err);
        }
        let output = graph.draw_frame(
            |constants| world.prepare_frame_constants(constants, &desc, dt),
            &mut [],
        )?;
        world.retire_frame();
        stats.commands = output.stats;
        stats.gpu = device.last_gpu_profile();
        stats.frame_index += 1;
        cpu.draw = output.cpu;
        stats.cpu = cpu;
        stats.gpu_frame = output.gpu_frame;

        let captured = match (capture_frame, exported) {
            (Some(_), Some(exported)) => {
                device.wait_for_submission(output.submission)?;
                match output.exports.image(exported) {
                    Some((image, _)) => Some(capture::read(&device, image)?),
                    None => None,
                }
            }
            _ => None,
        };
        let file = |frame: u32, suffix: &str| {
            opt.output.join(format!(
                "kajiya-bench-{}-frame{frame}{suffix}.png",
                bench.stamp
            ))
        };

        match ghost.take() {
            None => {
                if let (Some(frame), Some(image)) = (capture_frame, captured) {
                    let path = file(frame, "");
                    capture::write_png(&path, image.width, image.height, &image.texels)?;
                    println!("  captured {path:?}");
                    if opt.ghost_test {
                        // Freeze the scene until it settles, with the exposure
                        // held where it is: the test measures the temporal
                        // passes, not the exposure adaptation.
                        bench.frozen = true;
                        world.settings_mut().exposure.dynamic_exposure.speed_log2 =
                            EXPOSURE_FROZEN_SPEED_LOG2;
                        ghost = Some(GhostState {
                            frame,
                            moving: image,
                            settled: None,
                            frozen_frames: 0,
                        });
                    }
                    bench.skip_next_sample = true;
                }
            }
            Some(mut g) => {
                g.frozen_frames += 1;
                match (captured, g.settled.take()) {
                    // The settled frame.
                    (Some(image), None) => {
                        g.settled = Some(image);
                        ghost = Some(g);
                    }
                    // The frame after it: evaluate and resume the flight.
                    (Some(next), Some(settled)) => {
                        let result = ghost::evaluate(
                            g.frame,
                            &g.moving.texels,
                            &settled.texels,
                            &next.texels,
                        );
                        let (w, h) = (settled.width, settled.height);
                        capture::write_png(&file(g.frame, "-settled"), w, h, &settled.texels)?;
                        capture::write_png(
                            &file(g.frame, "-ghost"),
                            w,
                            h,
                            &ghost::heat_map(&g.moving.texels, &settled.texels),
                        )?;
                        println!(
                            "  ghosting at frame {}: mean {:.2}, p99 {:.1}, shimmer {:.2} (8-bit levels)",
                            result.frame, result.ghost_mean, result.ghost_p99, result.shimmer_mean
                        );
                        bench.ghost_frames.push(result);
                        bench.frozen = false;
                        world.settings_mut().exposure.dynamic_exposure.speed_log2 = 0.0;
                        bench.skip_next_sample = true;
                    }
                    (None, settled) => {
                        g.settled = settled;
                        ghost = Some(g);
                    }
                }
            }
        }

        stats.events = device.take_frame_events();

        let done_frames = stats.frame_index as u32;
        if done_frames * 10 >= next_progress * total {
            println!(
                "  {:>3}% ({done_frames}/{total} frames, {:.1} FPS)",
                next_progress * 10,
                bench.fps_smoothed
            );
            next_progress += 1;
        }
        if done {
            break;
        }
    }
    device.wait_idle()?;
    drop(world);
    bench.finish(&opt.output)
}

/// A capture waiting for the scene to settle (`--ghost-test`).
struct GhostState {
    frame: u32,
    moving: capture::Capture,
    settled: Option<capture::Capture>,
    /// Frozen frames rendered so far.
    frozen_frames: u32,
}

fn env_logger_init() {
    kajiya_simple::init_logging(log::LevelFilter::Warn);
}

fn draw_overlay(ctx: &FrameContext, bench: &Bench) {
    let (collector, fps, frame, warmup, total) = (
        &bench.collector,
        bench.fps_smoothed,
        bench.frame_count,
        bench.warmup,
        bench.total_frames(),
    );
    let stats = ctx.stats;
    egui::Window::new("kajiya benchmark")
        .anchor(egui::Align2::LEFT_TOP, [10.0, 10.0])
        .resizable(false)
        .collapsible(false)
        .show(ctx.egui, |ui| {
            let (phase, done, of) = if frame < warmup {
                ("warm-up", frame, warmup)
            } else {
                ("measuring", frame - warmup, total - warmup)
            };
            ui.label(format!("{phase}: {done}/{of}"));
            ui.add(egui::ProgressBar::new(done as f32 / of.max(1) as f32));

            ui.label(
                RichText::new(format!("{fps:.1} FPS"))
                    .size(22.0)
                    .color(Color32::WHITE),
            );
            ui.label(format!(
                "frame {:.2} ms   render {}x{}",
                1000.0 / fps.max(1e-6),
                ctx.render_extent[0],
                ctx.render_extent[1]
            ));
            if let Some(gpu) = &stats.gpu {
                ui.label(format!(
                    "GPU {:.2} ms (span {:.2} ms)",
                    gpu.sum_ms, gpu.span_ms
                ));
            }

            let c = &stats.commands;
            egui::Grid::new("commands").show(ui, |ui| {
                for (name, value) in [
                    ("draw calls", c.draw_calls),
                    ("triangles", c.triangles),
                    ("dispatches", c.dispatches),
                    ("trace rays", c.trace_rays),
                    ("passes", c.passes),
                    ("pipeline binds", c.pipeline_binds),
                ] {
                    ui.label(name);
                    ui.label(value.to_string());
                    ui.end_row();
                }
            });

            if let Some(gpu) = &stats.gpu {
                ui.separator();
                ui.label("slowest passes (ms)");
                let mut scopes: Vec<_> = gpu.scopes.iter().collect();
                scopes.sort_by(|a, b| b.ms.total_cmp(&a.ms));
                egui::Grid::new("passes").show(ui, |ui| {
                    for scope in scopes.iter().take(10) {
                        ui.label(&scope.name);
                        ui.label(format!("{:.3}", scope.ms));
                        ui.end_row();
                    }
                });
            }
            if collector.frames() > 0 {
                ui.separator();
                ui.label(format!("{} frames measured", collector.frames()));
            }
        });
}

/// The driver version in the vendor's own numbering.
fn driver_version(vendor_id: u32, version: u32) -> String {
    const NVIDIA: u32 = 0x10de;
    if vendor_id == NVIDIA {
        format!(
            "{}.{}.{}",
            version >> 22,
            (version >> 14) & 0xff,
            (version >> 6) & 0xff
        )
    } else {
        format!(
            "{}.{}.{}",
            version >> 22,
            (version >> 12) & 0x3ff,
            version & 0xfff
        )
    }
}

fn elapsed_ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}
