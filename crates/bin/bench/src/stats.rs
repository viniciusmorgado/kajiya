//! Per-frame samples and the benchmark report.

use kajiya_simple::{CommandStats, FrameStats};
use serde::Serialize;
use std::collections::HashMap;

pub const STUTTER_THRESHOLDS_MS: [f64; 3] = [25.0, 33.3, 50.0];

pub const WORST_FRAMES: usize = 20;

const WORST_FRAME_PASSES: usize = 3;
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

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Phases {
    pub app: f64,
    pub egui: f64,
    pub prepare: f64,
    pub gpu_wait: f64,
    pub record: f64,
    pub submit: f64,
    pub acquire: f64,
    pub present: f64,
    pub retire: f64,
    pub other: f64,
}

impl Phases {
    pub fn named(&self) -> [(&'static str, f64); 10] {
        [
            ("app", self.app),
            ("egui", self.egui),
            ("prepare", self.prepare),
            ("GPU wait", self.gpu_wait),
            ("record", self.record),
            ("submit", self.submit),
            ("acquire", self.acquire),
            ("present", self.present),
            ("retire", self.retire),
            ("other", self.other),
        ]
    }

    fn of(stats: &FrameStats, frame_ms: f64) -> Self {
        let c = &stats.cpu;
        let d = &c.draw;
        let mut p = Self {
            app: c.frame_fn_ms,
            egui: c.egui_ms,
            prepare: c.prepare_ms,
            gpu_wait: d.gpu_wait_ms,
            record: d.record_ms,
            submit: d.submit_ms,
            acquire: d.acquire_ms,
            present: d.present_ms,
            retire: d.retire_ms,
            other: 0.0,
        };
        let measured: f64 = p.named().iter().map(|(_, ms)| ms).sum();
        p.other = (frame_ms - measured).max(0.0);
        p
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Events {
    pub setup_submits: u64,
    pub setup_wait_ms: f64,
    pub wait_idles: u64,
    pub images_created: u64,
    pub buffers_created: u64,
    pub pipelines_created: u64,
}

impl Events {
    fn of(stats: &FrameStats) -> Self {
        let e = &stats.events;
        Self {
            setup_submits: e.setup_submits,
            setup_wait_ms: e.setup_wait_ms,
            wait_idles: e.wait_idles,
            images_created: e.images_created,
            buffers_created: e.buffers_created,
            pipelines_created: e.pipelines_created,
        }
    }

    fn add(&mut self, other: &Self) {
        self.setup_submits += other.setup_submits;
        self.setup_wait_ms += other.setup_wait_ms;
        self.wait_idles += other.wait_idles;
        self.images_created += other.images_created;
        self.buffers_created += other.buffers_created;
        self.pipelines_created += other.pipelines_created;
    }

    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        let plural = |n: u64, what: &str| format!("{n} {what}{}", if n == 1 { "" } else { "s" });
        if self.setup_submits > 0 {
            parts.push(format!(
                "{} ({:.1} ms)",
                plural(self.setup_submits, "upload"),
                self.setup_wait_ms
            ));
        }
        if self.wait_idles > 0 {
            parts.push(plural(self.wait_idles, "idle wait"));
        }
        if self.pipelines_created > 0 {
            parts.push(plural(self.pipelines_created, "pipeline"));
        }
        if self.images_created > 0 {
            parts.push(plural(self.images_created, "image"));
        }
        if self.buffers_created > 0 {
            parts.push(plural(self.buffers_created, "buffer"));
        }
        if parts.is_empty() {
            "—".into()
        } else {
            parts.join(", ")
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct FrameRecord {
    pub frame: u32,
    pub frame_ms: f64,
    pub gpu_ms: Option<f64>,
    pub phases: Phases,
    pub events: Events,
    #[serde(skip)]
    gpu_frame: Option<u64>,
}

struct GpuSample {
    sum_ms: f64,
    passes: Vec<(usize, f64)>,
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
    records: Vec<FrameRecord>,
    gpu_frames: HashMap<u64, GpuSample>,
}

impl Collector {
    pub fn add(&mut self, frame: u32, frame_ms: f64, stats: &FrameStats) {
        self.frame_ms.push(frame_ms);
        self.commands.push(stats.commands);
        if let Some(gpu) = &stats.gpu {
            self.gpu_sum_ms.push(gpu.sum_ms);
            self.gpu_span_ms.push(gpu.span_ms);
            let mut passes = Vec::with_capacity(gpu.scopes.len());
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
                passes.push((index, scope.ms));
            }
            self.gpu_frames.entry(gpu.frame).or_insert(GpuSample {
                sum_ms: gpu.sum_ms,
                passes,
            });
        }
        self.records.push(FrameRecord {
            frame,
            frame_ms,
            gpu_ms: None,
            phases: Phases::of(stats, frame_ms),
            events: Events::of(stats),
            gpu_frame: stats.gpu_frame,
        });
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

        let records: Vec<FrameRecord> = self
            .records
            .iter()
            .map(|r| FrameRecord {
                gpu_ms: r
                    .gpu_frame
                    .and_then(|f| self.gpu_frames.get(&f))
                    .map(|g| g.sum_ms),
                ..r.clone()
            })
            .collect();
        let flight = |frame: u32| frame as f64 * 100.0 / info.frames.max(1) as f64;

        let gpu_times: Vec<f64> = records.iter().filter_map(|r| r.gpu_ms).collect();
        let stutter = Stutter {
            thresholds_ms: STUTTER_THRESHOLDS_MS,
            cpu: StutterCounts::of(&self.frame_ms),
            gpu: StutterCounts::of(&gpu_times),
        };

        let worst_cpu_frames = worst(&records, |r| Some(r.frame_ms))
            .into_iter()
            .map(|r| WorstCpuFrame {
                frame: r.frame,
                flight_percent: flight(r.frame),
                frame_ms: r.frame_ms,
                gpu_ms: r.gpu_ms,
                phases: r.phases,
                events: r.events,
            })
            .collect();

        let measured_gpu: Vec<&GpuSample> = self
            .records
            .iter()
            .filter_map(|r| r.gpu_frame.and_then(|f| self.gpu_frames.get(&f)))
            .collect();
        let mut pass_avg = vec![0.0; self.passes.len()];
        for sample in &measured_gpu {
            for &(index, ms) in &sample.passes {
                pass_avg[index] += ms;
            }
        }
        for avg in &mut pass_avg {
            *avg /= measured_gpu.len().max(1) as f64;
        }
        let worst_gpu_frames = worst(&records, |r| r.gpu_ms)
            .into_iter()
            .map(|r| {
                let sample = &self.gpu_frames[&r.gpu_frame.expect("frames with GPU times")];
                WorstGpuFrame {
                    frame: r.frame,
                    flight_percent: flight(r.frame),
                    gpu_ms: sample.sum_ms,
                    frame_ms: r.frame_ms,
                    passes: largest_excess(sample, &pass_avg, &self.passes),
                }
            })
            .collect();

        let phases = {
            let named: Vec<[(&'static str, f64); 10]> =
                records.iter().map(|r| r.phases.named()).collect();
            (0..10)
                .map(|i| {
                    let values: Vec<f64> = named.iter().map(|n| n[i].1).collect();
                    let d = Distribution::of(&values);
                    PhaseStats {
                        name: Phases::default().named()[i].0,
                        mean_ms: d.mean,
                        p99_ms: d.p99,
                        max_ms: d.max,
                    }
                })
                .collect()
        };

        let mut event_totals = EventTotals::default();
        for r in &records {
            event_totals.total.add(&r.events);
            let e = &r.events;
            let f = &mut event_totals.frames_with;
            f.setup_submits += (e.setup_submits > 0) as u64;
            f.wait_idles += (e.wait_idles > 0) as u64;
            f.images_created += (e.images_created > 0) as u64;
            f.buffers_created += (e.buffers_created > 0) as u64;
            f.pipelines_created += (e.pipelines_created > 0) as u64;
        }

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
            stutter,
            worst_cpu_frames,
            worst_gpu_frames,
            phases,
            events: event_totals,
            frames: records,
        }
    }
}

fn worst(records: &[FrameRecord], key: impl Fn(&FrameRecord) -> Option<f64>) -> Vec<&FrameRecord> {
    let mut keyed: Vec<(f64, &FrameRecord)> = records
        .iter()
        .filter_map(|r| key(r).map(|k| (k, r)))
        .collect();
    keyed.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.frame.cmp(&b.1.frame)));
    keyed
        .into_iter()
        .take(WORST_FRAMES)
        .map(|(_, r)| r)
        .collect()
}

fn largest_excess(
    sample: &GpuSample,
    pass_avg: &[f64],
    passes: &[(String, f64, u32)],
) -> Vec<PassExcess> {
    let mut per_pass: Vec<(usize, f64)> = Vec::new();
    for &(index, ms) in &sample.passes {
        match per_pass.iter_mut().find(|(i, _)| *i == index) {
            Some((_, total)) => *total += ms,
            None => per_pass.push((index, ms)),
        }
    }
    let mut excess: Vec<PassExcess> = per_pass
        .into_iter()
        .map(|(index, ms)| PassExcess {
            name: passes[index].0.clone(),
            ms,
            avg_ms: pass_avg[index],
        })
        .collect();
    excess.sort_by(|a, b| (b.ms - b.avg_ms).total_cmp(&(a.ms - a.avg_ms)));
    excess.truncate(WORST_FRAME_PASSES);
    excess
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct StutterCounts {
    pub frames_over: [usize; 3],
}

impl StutterCounts {
    fn of(times_ms: &[f64]) -> Self {
        Self {
            frames_over: STUTTER_THRESHOLDS_MS
                .map(|limit| times_ms.iter().filter(|&&ms| ms > limit).count()),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Stutter {
    pub thresholds_ms: [f64; 3],
    pub cpu: StutterCounts,
    pub gpu: StutterCounts,
}

#[derive(Clone, Debug, Serialize)]
pub struct WorstCpuFrame {
    pub frame: u32,
    pub flight_percent: f64,
    pub frame_ms: f64,
    pub gpu_ms: Option<f64>,
    pub phases: Phases,
    pub events: Events,
}

#[derive(Clone, Debug, Serialize)]
pub struct PassExcess {
    pub name: String,
    pub ms: f64,
    pub avg_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct WorstGpuFrame {
    pub frame: u32,
    pub flight_percent: f64,
    pub gpu_ms: f64,
    pub frame_ms: f64,
    pub passes: Vec<PassExcess>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PhaseStats {
    pub name: &'static str,
    pub mean_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct EventTotals {
    pub total: Events,
    pub frames_with: Events,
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
    pub stutter: Stutter,
    pub worst_cpu_frames: Vec<WorstCpuFrame>,
    pub worst_gpu_frames: Vec<WorstGpuFrame>,
    pub phases: Vec<PhaseStats>,
    pub events: EventTotals,
    pub frames: Vec<FrameRecord>,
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
        self.write_stutter(&mut s);
        self.write_worst_cpu_frames(&mut s);
        self.write_worst_gpu_frames(&mut s);
        self.write_phases(&mut s);
        self.write_events(&mut s);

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

    fn write_stutter(&self, s: &mut String) {
        let t = &self.stutter;
        let _ = writeln!(s, "\n## Stutter\n");
        let _ = writeln!(
            s,
            "| Frames over | {:.1} ms | {:.1} ms | {:.1} ms |",
            t.thresholds_ms[0], t.thresholds_ms[1], t.thresholds_ms[2]
        );
        let _ = writeln!(s, "|---|---|---|---|");
        for (name, counts) in [("CPU frame", &t.cpu), ("GPU", &t.gpu)] {
            let [a, b, c] = counts.frames_over;
            let _ = writeln!(s, "| {name} | {a} | {b} | {c} |");
        }
    }

    fn write_worst_cpu_frames(&self, s: &mut String) {
        if self.worst_cpu_frames.is_empty() {
            return;
        }
        let names = Phases::default().named().map(|(name, _)| name);
        let _ = writeln!(s, "\n## Worst CPU frames\n");
        let _ = writeln!(
            s,
            "| Frame | Flight | Frame ms | GPU ms | {} | Events |",
            names.join(" | ")
        );
        let _ = writeln!(s, "|{}", "---|".repeat(names.len() + 5));
        for w in &self.worst_cpu_frames {
            let phases: Vec<String> = w
                .phases
                .named()
                .iter()
                .map(|(_, ms)| format!("{ms:.2}"))
                .collect();
            let _ = writeln!(
                s,
                "| {} | {:.1}% | {:.2} | {} | {} | {} |",
                w.frame,
                w.flight_percent,
                w.frame_ms,
                w.gpu_ms.map_or("—".into(), |ms| format!("{ms:.2}")),
                phases.join(" | "),
                w.events.describe()
            );
        }
    }

    fn write_worst_gpu_frames(&self, s: &mut String) {
        if self.worst_gpu_frames.is_empty() {
            return;
        }
        let _ = writeln!(s, "\n## Worst GPU frames\n");
        let _ = writeln!(
            s,
            "| Frame | Flight | GPU ms | Frame ms | Passes over their average |"
        );
        let _ = writeln!(s, "|---|---|---|---|---|");
        for w in &self.worst_gpu_frames {
            let passes: Vec<String> = w
                .passes
                .iter()
                .map(|p| format!("{} {:.2} (avg {:.2})", p.name, p.ms, p.avg_ms))
                .collect();
            let _ = writeln!(
                s,
                "| {} | {:.1}% | {:.2} | {:.2} | {} |",
                w.frame,
                w.flight_percent,
                w.gpu_ms,
                w.frame_ms,
                passes.join(", ")
            );
        }
    }

    fn write_phases(&self, s: &mut String) {
        let _ = writeln!(s, "\n## CPU frame phases\n");
        let _ = writeln!(s, "| Phase | mean ms | p99 ms | max ms |");
        let _ = writeln!(s, "|---|---|---|---|");
        for p in &self.phases {
            let _ = writeln!(
                s,
                "| {} | {:.3} | {:.3} | {:.3} |",
                p.name, p.mean_ms, p.p99_ms, p.max_ms
            );
        }
    }

    fn write_events(&self, s: &mut String) {
        let (t, f) = (&self.events.total, &self.events.frames_with);
        let _ = writeln!(s, "\n## Stalling events\n");
        let _ = writeln!(s, "| Event | total | frames with it |");
        let _ = writeln!(s, "|---|---|---|");
        let _ = writeln!(
            s,
            "| Blocking uploads | {} ({:.1} ms waited) | {} |",
            t.setup_submits, t.setup_wait_ms, f.setup_submits
        );
        for (name, total, frames) in [
            ("Idle waits", t.wait_idles, f.wait_idles),
            (
                "Pipelines created",
                t.pipelines_created,
                f.pipelines_created,
            ),
            ("Images created", t.images_created, f.images_created),
            ("Buffers created", t.buffers_created, f.buffers_created),
        ] {
            let _ = writeln!(s, "| {name} | {total} | {frames} |");
        }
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
    use kajiya_simple::{GpuFrameProfile, GpuScopeTime};

    const GPU_LAG: u64 = 2;

    fn info(frames: u32) -> RunInfo {
        RunInfo {
            kajiya_version: "test",
            device: String::new(),
            driver_version: String::new(),
            ray_tracing: false,
            headless: true,
            output_extent: [1, 1],
            render_extent: [1, 1],
            temporal_upsampling: 1.0,
            vsync: false,
            frames,
            warmup_frames: 0,
            lights: 0,
            scene_triangles: 0,
            scene_meshes: 0,
            scene_instances: 0,
            triangle_lights: 0,
            scene_textures: 0,
            load_seconds: 0.0,
        }
    }

    fn profile(frame: u64, passes: &[(&str, f64)]) -> GpuFrameProfile {
        GpuFrameProfile {
            frame,
            scopes: passes
                .iter()
                .map(|&(name, ms)| GpuScopeTime {
                    name: name.into(),
                    ms,
                })
                .collect(),
            sum_ms: passes.iter().map(|(_, ms)| ms).sum(),
            span_ms: 0.0,
        }
    }

    fn collect(frame_ms: &[f64], gpu_passes: impl Fn(u64) -> Vec<(&'static str, f64)>) -> Report {
        let mut c = Collector::default();
        for (i, &ms) in frame_ms.iter().enumerate() {
            let frame = i as u64;
            let stats = FrameStats {
                gpu: frame
                    .checked_sub(GPU_LAG)
                    .map(|done| profile(done, &gpu_passes(done))),
                gpu_frame: Some(frame),
                ..Default::default()
            };
            c.add(i as u32, ms, &stats);
        }
        c.finish(info(frame_ms.len() as u32))
    }

    #[test]
    fn distribution_and_lows() {
        let mut frame_ms = vec![10.0; 100];
        frame_ms[0] = 100.0;
        let r = collect(&frame_ms, |_| Vec::new());
        assert_eq!(r.frame_ms.median, 10.0);
        assert_eq!(r.frame_ms.max, 100.0);
        assert!((r.low_1_percent_fps - 10.0).abs() < 1e-9);
        assert!((r.avg_fps - 100.0 / 1.09).abs() < 1e-6);
    }

    #[test]
    fn stutter_counts_frames_strictly_over_each_threshold() {
        let r = collect(&[10.0, 25.0, 25.1, 33.3, 40.0, 50.0, 60.0], |_| Vec::new());
        assert_eq!(r.stutter.cpu.frames_over, [5, 3, 1]);
    }

    #[test]
    fn worst_cpu_frames_are_the_slowest_first() {
        let frame_ms: Vec<f64> = (0..30)
            .map(|i| if i % 2 == 0 { 30.0 + i as f64 } else { 5.0 })
            .collect();
        let r = collect(&frame_ms, |_| Vec::new());
        assert_eq!(r.worst_cpu_frames.len(), WORST_FRAMES);
        assert_eq!(r.worst_cpu_frames[0].frame, 28);
        assert_eq!(r.worst_cpu_frames[0].frame_ms, 58.0);
        assert!(
            r.worst_cpu_frames
                .windows(2)
                .all(|w| w[0].frame_ms >= w[1].frame_ms)
        );
        assert!((r.worst_cpu_frames[0].flight_percent - 28.0 * 100.0 / 30.0).abs() < 1e-9);
    }

    #[test]
    fn gpu_times_join_their_own_frame() {
        let r = collect(&[10.0; 6], |frame| vec![("pass", frame as f64)]);
        let gpu: Vec<Option<f64>> = r.frames.iter().map(|f| f.gpu_ms).collect();
        assert_eq!(
            gpu,
            [Some(0.0), Some(1.0), Some(2.0), Some(3.0), None, None]
        );
        assert_eq!(r.stutter.gpu.frames_over, [0, 0, 0]);
    }

    #[test]
    fn worst_gpu_frames_name_the_passes_over_their_average() {
        let r = collect(&[10.0; 12], |frame| {
            let spike = if frame == 5 { 20.0 } else { 0.0 };
            vec![
                ("steady", 4.0),
                ("spiky", 1.0 + spike),
                ("twice", 1.0),
                ("twice", 1.0),
            ]
        });
        let worst = &r.worst_gpu_frames[0];
        assert_eq!(worst.frame, 5);
        assert_eq!(worst.gpu_ms, 27.0);
        assert_eq!(worst.passes[0].name, "spiky");
        assert_eq!(worst.passes[0].ms, 21.0);
        assert!((worst.passes[0].avg_ms - 3.0).abs() < 1e-9);
        let twice = worst.passes.iter().find(|p| p.name == "twice").unwrap();
        assert_eq!((twice.ms, twice.avg_ms), (2.0, 2.0));
    }

    #[test]
    fn unmeasured_frame_time_is_other() {
        let mut c = Collector::default();
        let mut stats = FrameStats::default();
        stats.cpu.frame_fn_ms = 1.0;
        stats.cpu.prepare_ms = 2.0;
        stats.cpu.draw.gpu_wait_ms = 3.0;
        stats.events.pipelines_created = 2;
        c.add(0, 10.0, &stats);
        let r = c.finish(info(1));
        let phases = r.frames[0].phases;
        assert_eq!(phases.other, 4.0);
        assert_eq!(r.events.total.pipelines_created, 2);
        assert_eq!(r.events.frames_with.pipelines_created, 1);
        assert_eq!(r.frames[0].events.describe(), "2 pipelines");
    }
}
