//! Frame statistics: counters of the recorded commands, and GPU timestamps
//! around named scopes (the render graph opens one per pass).
//!
//! Timestamps go to a query pool split into one slot per frame in flight.
//! The owner of the frame loop calls [`Device::begin_profiler_frame`] once
//! the previous submission that used the slot finished; the results of that
//! earlier frame become [`Device::last_gpu_profile`]. Profiles therefore lag
//! a couple of frames behind the commands being recorded.

use crate::command::CommandBuffer;
use crate::logical_device::Device;
use ash::vk;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Timestamp scopes one frame may open.
const MAX_SCOPES_PER_FRAME: u32 = 512;

/// Commands recorded since the last [`Device::take_command_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommandStats {
    /// Render graph passes (timestamp scopes).
    pub passes: u64,
    /// Draw calls, direct and indirect (an indirect call counts once).
    pub draw_calls: u64,
    /// Triangles submitted by direct indexed draws.
    pub triangles: u64,
    /// Compute dispatches, direct and indirect.
    pub dispatches: u64,
    /// Ray tracing launches, direct and indirect.
    pub trace_rays: u64,
    /// Pipeline binds.
    pub pipeline_binds: u64,
}

#[derive(Default)]
pub(crate) struct CommandCounters {
    passes: AtomicU64,
    draw_calls: AtomicU64,
    triangles: AtomicU64,
    dispatches: AtomicU64,
    trace_rays: AtomicU64,
    pipeline_binds: AtomicU64,
}

impl CommandCounters {
    pub(crate) fn pass(&self) {
        self.passes.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn draw(&self, triangles: u64) {
        self.draw_calls.fetch_add(1, Ordering::Relaxed);
        self.triangles.fetch_add(triangles, Ordering::Relaxed);
    }

    pub(crate) fn dispatch(&self) {
        self.dispatches.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn trace_rays(&self) {
        self.trace_rays.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn pipeline_bind(&self) {
        self.pipeline_binds.fetch_add(1, Ordering::Relaxed);
    }

    fn take(&self) -> CommandStats {
        CommandStats {
            passes: self.passes.swap(0, Ordering::Relaxed),
            draw_calls: self.draw_calls.swap(0, Ordering::Relaxed),
            triangles: self.triangles.swap(0, Ordering::Relaxed),
            dispatches: self.dispatches.swap(0, Ordering::Relaxed),
            trace_rays: self.trace_rays.swap(0, Ordering::Relaxed),
            pipeline_binds: self.pipeline_binds.swap(0, Ordering::Relaxed),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameEvents {
    pub setup_submits: u64,
    pub setup_wait_ms: f64,
    pub wait_idles: u64,
    pub images_created: u64,
    pub buffers_created: u64,
    pub pipelines_created: u64,
}

#[derive(Default)]
pub(crate) struct EventCounters {
    setup_submits: AtomicU64,
    setup_wait_ns: AtomicU64,
    wait_idles: AtomicU64,
    images_created: AtomicU64,
    buffers_created: AtomicU64,
    pipelines_created: AtomicU64,
}

impl EventCounters {
    pub(crate) fn setup_submit(&self, wait: std::time::Duration) {
        self.setup_submits.fetch_add(1, Ordering::Relaxed);
        self.setup_wait_ns
            .fetch_add(wait.as_nanos() as u64, Ordering::Relaxed);
    }

    pub(crate) fn wait_idle(&self) {
        self.wait_idles.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn image_created(&self) {
        self.images_created.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn buffer_created(&self) {
        self.buffers_created.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn pipeline_created(&self) {
        self.pipelines_created.fetch_add(1, Ordering::Relaxed);
    }

    fn take(&self) -> FrameEvents {
        FrameEvents {
            setup_submits: self.setup_submits.swap(0, Ordering::Relaxed),
            setup_wait_ms: self.setup_wait_ns.swap(0, Ordering::Relaxed) as f64 * 1e-6,
            wait_idles: self.wait_idles.swap(0, Ordering::Relaxed),
            images_created: self.images_created.swap(0, Ordering::Relaxed),
            buffers_created: self.buffers_created.swap(0, Ordering::Relaxed),
            pipelines_created: self.pipelines_created.swap(0, Ordering::Relaxed),
        }
    }
}

/// GPU time of one scope.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuScopeTime {
    pub name: String,
    pub ms: f64,
}

/// GPU times of one frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuFrameProfile {
    pub frame: u64,
    /// Scopes in recording order.
    pub scopes: Vec<GpuScopeTime>,
    /// Sum of the scope times.
    pub sum_ms: f64,
    /// From the start of the first scope to the end of the last one,
    /// including idle time between submissions (e.g. waiting for a
    /// swapchain image).
    pub span_ms: f64,
}

struct Slot {
    names: Vec<String>,
    frame: u64,
    /// Queries written by the frame that used this slot last.
    used: u32,
}

pub(crate) struct GpuProfiler {
    pool: vk::QueryPool,
    slots: Vec<Slot>,
    current: Option<usize>,
    /// Nanoseconds per timestamp tick.
    period_ns: f64,
    valid_mask: u64,
    last: Option<GpuFrameProfile>,
    next_frame: u64,
}

impl GpuProfiler {
    /// `None` when the queue cannot write timestamps.
    pub(crate) fn new(
        device: &ash::Device,
        limits: &vk::PhysicalDeviceLimits,
        timestamp_valid_bits: u32,
        slot_count: usize,
    ) -> Option<Self> {
        if timestamp_valid_bits == 0 || limits.timestamp_period <= 0.0 {
            return None;
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(MAX_SCOPES_PER_FRAME * 2 * slot_count as u32);
        let pool = unsafe { device.create_query_pool(&info, None) }.ok()?;
        let valid_mask = if timestamp_valid_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << timestamp_valid_bits) - 1
        };
        Some(Self {
            pool,
            slots: (0..slot_count)
                .map(|_| Slot {
                    names: Vec::new(),
                    frame: 0,
                    used: 0,
                })
                .collect(),
            current: None,
            period_ns: limits.timestamp_period as f64,
            valid_mask,
            last: None,
            next_frame: 0,
        })
    }

    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        unsafe { device.destroy_query_pool(self.pool, None) };
    }

    fn base(&self, slot: usize) -> u32 {
        slot as u32 * MAX_SCOPES_PER_FRAME * 2
    }

    fn read_slot(&mut self, device: &ash::Device, slot: usize) -> Option<GpuFrameProfile> {
        let used = self.slots[slot].used;
        if used == 0 {
            return None;
        }
        // (value, availability) pairs.
        let mut data = vec![[0u64; 2]; used as usize];
        unsafe {
            device.get_query_pool_results(
                self.pool,
                self.base(slot),
                &mut data,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        }
        .ok()?;

        let mut profile = GpuFrameProfile {
            frame: self.slots[slot].frame,
            ..Default::default()
        };
        let mut first = None;
        let mut last = None;
        for (i, name) in self.slots[slot].names.iter().enumerate() {
            let (Some(begin), Some(end)) = (data.get(i * 2), data.get(i * 2 + 1)) else {
                break;
            };
            if begin[1] == 0 || end[1] == 0 {
                // Not executed (e.g. an abandoned frame).
                continue;
            }
            let (begin, end) = (begin[0] & self.valid_mask, end[0] & self.valid_mask);
            let ms = end.wrapping_sub(begin) as f64 * self.period_ns * 1e-6;
            profile.sum_ms += ms;
            first = Some(first.map_or(begin, |f: u64| f.min(begin)));
            last = Some(last.map_or(end, |l: u64| l.max(end)));
            profile.scopes.push(GpuScopeTime {
                name: name.clone(),
                ms,
            });
        }
        if let (Some(first), Some(last)) = (first, last) {
            profile.span_ms = last.wrapping_sub(first) as f64 * self.period_ns * 1e-6;
        }
        Some(profile)
    }
}

pub(crate) struct Profiling {
    pub(crate) counters: CommandCounters,
    pub(crate) events: EventCounters,
    pub(crate) gpu: Option<Mutex<GpuProfiler>>,
}

impl Device {
    /// The commands recorded since the previous call.
    pub fn take_command_stats(&self) -> CommandStats {
        self.profiling.counters.take()
    }

    pub fn take_frame_events(&self) -> FrameEvents {
        self.profiling.events.take()
    }

    /// Whether GPU timestamps are supported.
    pub fn gpu_profiling_supported(&self) -> bool {
        self.profiling.gpu.is_some()
    }

    /// Starts recording timestamps into `slot` (modulo the slot count).
    /// The previous submission that used the slot must have finished; its
    /// results become [`Self::last_gpu_profile`].
    pub fn begin_profiler_frame(&self, slot: usize) -> Option<u64> {
        let gpu = self.profiling.gpu.as_ref()?;
        let mut gpu = gpu.lock().unwrap();
        let slot = slot % gpu.slots.len();
        if let Some(profile) = gpu.read_slot(&self.raw, slot) {
            gpu.last = Some(profile);
        }
        let frame = gpu.next_frame;
        gpu.next_frame += 1;
        gpu.slots[slot].names.clear();
        gpu.slots[slot].used = 0;
        gpu.slots[slot].frame = frame;
        gpu.current = Some(slot);
        Some(frame)
    }

    /// GPU times of the latest frame whose results were read back.
    pub fn last_gpu_profile(&self) -> Option<GpuFrameProfile> {
        let gpu = self.profiling.gpu.as_ref()?;
        gpu.lock().unwrap().last.clone()
    }
}

/// An open timestamp scope; see [`CommandBuffer::begin_gpu_scope`].
#[must_use]
pub struct GpuScope(Option<u32>);

impl CommandBuffer<'_> {
    /// Resets the queries of the current profiler frame. Record it once per
    /// frame, before the first scope.
    pub fn reset_gpu_scopes(&mut self) {
        let Some(gpu) = &self.device.profiling.gpu else {
            return;
        };
        let gpu = gpu.lock().unwrap();
        let Some(slot) = gpu.current else {
            return;
        };
        unsafe {
            self.device.raw.cmd_reset_query_pool(
                self.raw,
                gpu.pool,
                gpu.base(slot),
                MAX_SCOPES_PER_FRAME * 2,
            )
        };
    }

    /// Writes the start timestamp of a named scope.
    pub fn begin_gpu_scope(&mut self, name: &str) -> GpuScope {
        self.device.profiling.counters.pass();
        let Some(gpu) = &self.device.profiling.gpu else {
            return GpuScope(None);
        };
        let mut gpu = gpu.lock().unwrap();
        let Some(slot) = gpu.current else {
            return GpuScope(None);
        };
        let index = gpu.slots[slot].names.len() as u32;
        if index >= MAX_SCOPES_PER_FRAME {
            return GpuScope(None);
        }
        let query = gpu.base(slot) + index * 2;
        gpu.slots[slot].names.push(name.to_owned());
        gpu.slots[slot].used = (index + 1) * 2;
        unsafe {
            self.device.raw.cmd_write_timestamp2(
                self.raw,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                gpu.pool,
                query,
            )
        };
        GpuScope(Some(query + 1))
    }

    /// Writes the end timestamp of a scope.
    pub fn end_gpu_scope(&mut self, scope: GpuScope) {
        let (Some(query), Some(gpu)) = (scope.0, &self.device.profiling.gpu) else {
            return;
        };
        let pool = gpu.lock().unwrap().pool;
        unsafe {
            self.device.raw.cmd_write_timestamp2(
                self.raw,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                pool,
                query,
            )
        };
    }
}
