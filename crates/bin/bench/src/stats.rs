//! Per-frame samples and the benchmark report.

use kajiya_simple::{CommandStats, GpuFrameProfile};
use serde::Serialize;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// What is known about the run before it starts.
#[derive(Clone, Debug, Serialize)]
pub struct RunInfo {
    pub kajiya_version: &'static str,
    pub device: String,
    pub driver_version: String,
    pub ray_tracing: bool,
    pub headless: bool,
    pub output_extent: [u32; 2],
    pub render_extent: [u32; 2],
    pub temporal_upsampling: f32,
    pub vsync: bool,
    pub frames: u32,
    pub warmup_frames: u32,
    pub lights: usize,
    pub scene_triangles: u64,
    pub scene_meshes: usize,
    pub scene_instances: usize,
    pub triangle_lights: usize,
    pub scene_textures: usize,
    pub load_seconds: f64,
}

#[derive(Default)]
pub struct Collector {
    /// CPU frame times (presented frame to presented frame), ms.
    frame_ms: Vec<f64>,
    gpu_sum_ms: Vec<f64>,
    gpu_span_ms: Vec<f64>,
    commands: Vec<CommandStats>,
    /// Pass name → (total ms, samples), in first-seen order.
    passes: Vec<(String, f64, u32)>,
    pass_index: HashMap<String, usize>,
}

impl Collector {
    pub fn add(&mut self, frame_ms: f64, commands: CommandStats, gpu: Option<&GpuFrameProfile>) {
        self.frame_ms.push(frame_ms);
        self.commands.push(commands);
        if let Some(gpu) = gpu {
            self.gpu_sum_ms.push(gpu.sum_ms);
            self.gpu_span_ms.push(gpu.span_ms);
            for scope in &gpu.scopes {
                let index = *self
                    .pass_index
                    .entry(scope.name.clone())
                    .or_insert_with(|| {
                        self.passes.push((scope.name.clone(), 0.0, 0));
                        self.passes.len() - 1
                    });
                self.passes[index].1 += scope.ms;
                self.passes[index].2 += 1;
            }
        }
    }

    pub fn frames(&self) -> usize {
        self.frame_ms.len()
    }

    pub fn finish(&self, info: RunInfo) -> Report {
        let total_seconds = self.frame_ms.iter().sum::<f64>() / 1000.0;
        let frame = Distribution::of(&self.frame_ms);
        let fps = |ms: f64| if ms > 0.0 { 1000.0 / ms } else { 0.0 };

        // "1% low": the average FPS over the slowest 1% of frames.
        let low = |fraction: f64| {
            let mut sorted = self.frame_ms.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let n =
                ((sorted.len() as f64 * fraction).ceil() as usize).clamp(1, sorted.len().max(1));
            fps(mean(&sorted[..n.min(sorted.len())]))
        };

        let avg_commands = |f: fn(&CommandStats) -> u64| {
            if self.commands.is_empty() {
                0.0
            } else {
                self.commands.iter().map(|c| f(c) as f64).sum::<f64>() / self.commands.len() as f64
            }
        };

        let mut passes: Vec<PassReport> = self
            .passes
            .iter()
            .map(|(name, total, samples)| PassReport {
                name: name.clone(),
                avg_ms: total / (*samples).max(1) as f64,
            })
            .collect();
        passes.sort_by(|a, b| b.avg_ms.total_cmp(&a.avg_ms));

        Report {
            info,
            measured_frames: self.frame_ms.len(),
            total_seconds,
            avg_fps: if total_seconds > 0.0 {
                self.frame_ms.len() as f64 / total_seconds
            } else {
                0.0
            },
            low_1_percent_fps: low(0.01),
            low_0_1_percent_fps: low(0.001),
            frame_ms: frame,
            gpu_ms: (!self.gpu_sum_ms.is_empty()).then(|| Distribution::of(&self.gpu_sum_ms)),
            gpu_span_ms: (!self.gpu_span_ms.is_empty())
                .then(|| Distribution::of(&self.gpu_span_ms)),
            per_frame: CommandAverages {
                draw_calls: avg_commands(|c| c.draw_calls),
                triangles: avg_commands(|c| c.triangles),
                dispatches: avg_commands(|c| c.dispatches),
                trace_rays: avg_commands(|c| c.trace_rays),
                passes: avg_commands(|c| c.passes),
                pipeline_binds: avg_commands(|c| c.pipeline_binds),
            },
            passes,
            ghost_test: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Distribution {
    pub min: f64,
    pub mean: f64,
    pub median: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

impl Distribution {
    fn of(values: &[f64]) -> Self {
        if values.is_empty() {
            return Self::default();
        }
        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
        Self {
            min: sorted[0],
            mean: mean(&sorted),
            median: at(0.5),
            p95: at(0.95),
            p99: at(0.99),
            max: sorted[sorted.len() - 1],
        }
    }
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct CommandAverages {
    pub draw_calls: f64,
    pub triangles: f64,
    pub dispatches: f64,
    pub trace_rays: f64,
    pub passes: f64,
    pub pipeline_binds: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct PassReport {
    pub name: String,
    pub avg_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub info: RunInfo,
    pub measured_frames: usize,
    pub total_seconds: f64,
    pub avg_fps: f64,
    pub low_1_percent_fps: f64,
    pub low_0_1_percent_fps: f64,
    /// CPU frame times, ms.
    pub frame_ms: Distribution,
    /// Sum of the GPU pass times, ms.
    pub gpu_ms: Option<Distribution>,
    /// GPU time from the first pass to the last one, ms.
    pub gpu_span_ms: Option<Distribution>,
    /// Commands recorded per frame, on average.
    pub per_frame: CommandAverages,
    /// Average GPU time per pass, slowest first.
    pub passes: Vec<PassReport>,
    /// Results of `--ghost-test`, one per captured frame.
    pub ghost_test: Vec<crate::ghost::GhostFrame>,
}

impl Report {
    pub fn to_markdown(&self) -> String {
        let i = &self.info;
        let mut s = String::new();
        let _ = writeln!(s, "# kajiya benchmark — Sponza\n");
        let _ = writeln!(s, "| | |\n|---|---|");
        let _ = writeln!(s, "| kajiya | {} |", i.kajiya_version);
        let _ = writeln!(s, "| Device | {} (driver {}) |", i.device, i.driver_version);
        let _ = writeln!(
            s,
            "| Ray tracing | {} |",
            if i.ray_tracing {
                "on"
            } else {
                "off (RTX off path)"
            }
        );
        let _ = writeln!(
            s,
            "| Output / render resolution | {}x{} / {}x{} (temporal upsampling {}) |",
            i.output_extent[0],
            i.output_extent[1],
            i.render_extent[0],
            i.render_extent[1],
            i.temporal_upsampling
        );
        let _ = writeln!(s, "| V-sync | {} |", if i.vsync { "on" } else { "off" });
        if i.headless {
            let _ = writeln!(s, "| Mode | headless (offscreen, no presentation) |");
        }
        let _ = writeln!(
            s,
            "| Frames | {} measured, {} warm-up |",
            self.measured_frames, i.warmup_frames
        );
        let _ = writeln!(
            s,
            "| Scene | {} triangles, {} meshes, {} instances, {} textures |",
            i.scene_triangles, i.scene_meshes, i.scene_instances, i.scene_textures
        );
        let _ = writeln!(
            s,
            "| Lights | sun + {} moving lights ({} triangle lights) |",
            i.lights, i.triangle_lights
        );
        let _ = writeln!(s, "| Scene load | {:.2} s |\n", i.load_seconds);

        let _ = writeln!(s, "## Results\n");
        let _ = writeln!(s, "| | |\n|---|---|");
        let _ = writeln!(s, "| Average FPS | **{:.1}** |", self.avg_fps);
        let _ = writeln!(s, "| 1% low FPS | {:.1} |", self.low_1_percent_fps);
        let _ = writeln!(s, "| 0.1% low FPS | {:.1} |", self.low_0_1_percent_fps);
        let _ = writeln!(s, "| Duration | {:.2} s |\n", self.total_seconds);

        let _ = writeln!(s, "| ms | min | mean | median | p95 | p99 | max |");
        let _ = writeln!(s, "|---|---|---|---|---|---|---|");
        let mut row = |name: &str, d: &Distribution| {
            let _ = writeln!(
                s,
                "| {name} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |",
                d.min, d.mean, d.median, d.p95, d.p99, d.max
            );
        };
        row("Frame (CPU)", &self.frame_ms);
        if let Some(gpu) = &self.gpu_ms {
            row("GPU (passes)", gpu);
        }
        if let Some(gpu) = &self.gpu_span_ms {
            row("GPU (span)", gpu);
        }

        let c = &self.per_frame;
        let _ = writeln!(s, "\n## Per frame\n");
        let _ = writeln!(s, "| | average |\n|---|---|");
        let _ = writeln!(s, "| Draw calls | {:.0} |", c.draw_calls);
        let _ = writeln!(s, "| Triangles drawn | {:.0} |", c.triangles);
        let _ = writeln!(s, "| Compute dispatches | {:.0} |", c.dispatches);
        let _ = writeln!(s, "| Ray tracing launches | {:.0} |", c.trace_rays);
        let _ = writeln!(s, "| Render graph passes | {:.0} |", c.passes);
        let _ = writeln!(s, "| Pipeline binds | {:.0} |", c.pipeline_binds);

        if !self.ghost_test.is_empty() {
            let _ = writeln!(s, "\n## Ghosting test\n");
            let _ = writeln!(
                s,
                "Difference between the image in motion and the same view frozen until\nit settles (ghosting), and between two settled frames (shimmer), in\n8-bit levels. Timings of a ghosting test run are not meaningful.\n"
            );
            let _ = writeln!(
                s,
                "| Frame | Ghosting, mean | Ghosting, p99 | Shimmer, mean |"
            );
            let _ = writeln!(s, "|---|---|---|---|");
            for g in &self.ghost_test {
                let _ = writeln!(
                    s,
                    "| {} | {:.2} | {:.1} | {:.2} |",
                    g.frame, g.ghost_mean, g.ghost_p99, g.shimmer_mean
                );
            }
            let n = self.ghost_test.len() as f64;
            let _ = writeln!(
                s,
                "| **Average** | **{:.2}** | **{:.1}** | **{:.2}** |",
                self.ghost_test.iter().map(|g| g.ghost_mean).sum::<f64>() / n,
                self.ghost_test.iter().map(|g| g.ghost_p99).sum::<f64>() / n,
                self.ghost_test.iter().map(|g| g.shimmer_mean).sum::<f64>() / n
            );
        }

        if !self.passes.is_empty() {
            let _ = writeln!(s, "\n## GPU time per pass (average)\n");
            let _ = writeln!(s, "| Pass | ms |\n|---|---|");
            for pass in &self.passes {
                let _ = writeln!(s, "| {} | {:.3} |", pass.name, pass.avg_ms);
            }
        }
        s
    }

    /// Writes `<dir>/kajiya-bench-<stamp>.{md,json}` (`stamp`: the Unix time
    /// the run started); returns the Markdown path.
    pub fn write(&self, dir: &Path, stamp: u64) -> anyhow::Result<PathBuf> {
        std::fs::create_dir_all(dir)?;
        let base = dir.join(format!("kajiya-bench-{stamp}"));
        let md = base.with_extension("md");
        std::fs::write(&md, self.to_markdown())?;
        std::fs::write(
            base.with_extension("json"),
            serde_json::to_string_pretty(self)?,
        )?;
        Ok(md)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distribution_and_lows() {
        let mut c = Collector::default();
        for i in 0..100 {
            let ms = if i == 0 { 100.0 } else { 10.0 };
            c.add(ms, CommandStats::default(), None);
        }
        let info = RunInfo {
            kajiya_version: "test",
            device: String::new(),
            driver_version: String::new(),
            ray_tracing: false,
            headless: true,
            output_extent: [1, 1],
            render_extent: [1, 1],
            temporal_upsampling: 1.0,
            vsync: false,
            frames: 100,
            warmup_frames: 0,
            lights: 0,
            scene_triangles: 0,
            scene_meshes: 0,
            scene_instances: 0,
            triangle_lights: 0,
            scene_textures: 0,
            load_seconds: 0.0,
        };
        let r = c.finish(info);
        assert_eq!(r.frame_ms.median, 10.0);
        assert_eq!(r.frame_ms.max, 100.0);
        assert!((r.low_1_percent_fps - 10.0).abs() < 1e-9);
        assert!((r.avg_fps - 100.0 / 1.09).abs() < 1e-6);
    }
}
