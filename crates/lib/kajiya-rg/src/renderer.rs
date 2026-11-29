//! Drives the render graph frame after frame: owns the pipeline cache, the
//! transient resources, the dynamic constants and the temporal state, and
//! submits each frame with zero or more present targets.
//!
//! Derived from kajiya's `kajiya-rg` renderer (Embark Studios, MIT OR
//! Apache-2.0). Unlike kajiya, presentation is optional: a frame may draw
//! offscreen only, or into any number of windows.
//!
//! # Frames in flight
//!
//! At most [`DYNAMIC_CONSTANTS_BUFFER_COUNT`] (2) frames are in flight.
//! [`Renderer::draw_frame`] waits for frame N-2 before it writes into the
//! dynamic constants region that frame used.
//!
//! # Frame constants (set 2)
//!
//! | binding | kind                   | shader variable                    |
//! |---------|------------------------|------------------------------------|
//! | 0       | uniform, dynamic       | `frame_constants`                  |
//! | 1       | storage, dynamic       | `instance_dynamic_parameters_dyn`  |
//! | 2       | storage, dynamic       | `triangle_lights_dyn`              |
//!
//! All three point into the dynamic constants buffer; the offsets come from
//! the [`FrameConstantsLayout`] returned by the `prepare_frame_constants`
//! closure of [`Renderer::draw_frame`].

use crate::error::RenderGraphError;
use crate::graph::{CompiledRenderGraph, ExportedResources, RenderGraphExecutionParams};
use crate::pipeline_cache::{PipelineCache, PredefinedDescriptorSet};
use crate::temporal::{
    ExportedTemporalRenderGraphState, TemporalRenderGraph, TemporalRenderGraphState,
};
use crate::transient_resource_cache::TransientResourceCache;
use kajiya_backend::{
    AccessType, BackendError, CommandBuffer, CommandStats, DescriptorBinding, DescriptorCount,
    DescriptorKind, Device, Image, Swapchain, SwapchainImage, bindless::PersistentDescriptorSet,
    dynamic_constants::DYNAMIC_CONSTANTS_BUFFER_COUNT, dynamic_constants::DynamicConstants,
    dynamic_constants::MAX_DYNAMIC_CONSTANTS_BYTES_PER_DISPATCH,
    dynamic_constants::MAX_DYNAMIC_CONSTANTS_STORAGE_BUFFER_BYTES,
};
use std::sync::Arc;
use std::time::Instant;

/// Descriptor set index of the frame constants.
pub const FRAME_CONSTANTS_SET: u32 = 2;

/// Dynamic offsets of the frame constants set, in the dynamic constants
/// buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameConstantsLayout {
    pub globals_offset: u32,
    pub instance_dynamic_parameters_offset: u32,
    pub triangle_lights_offset: u32,
}

/// The layout of the frame constants set (see the module docs).
pub fn frame_constants_bindings() -> Vec<DescriptorBinding> {
    vec![
        DescriptorBinding {
            binding: 0,
            kind: DescriptorKind::UniformBufferDynamic,
            count: DescriptorCount::One,
            name: "frame_constants",
        },
        DescriptorBinding {
            binding: 1,
            kind: DescriptorKind::StorageBufferDynamic,
            count: DescriptorCount::One,
            name: "instance_dynamic_parameters_dyn",
        },
        DescriptorBinding {
            binding: 2,
            kind: DescriptorKind::StorageBufferDynamic,
            count: DescriptorCount::One,
            name: "triangle_lights_dyn",
        },
    ]
}

/// What a drawn frame leaves behind.
pub struct FrameOutput {
    /// Timeline value of the frame's last submission; wait for it
    /// (`device.wait_for_submission`) before reading exports on the CPU.
    pub submission: u64,
    /// Resources exported with [`RenderGraph::export`](super::RenderGraph::export).
    pub exports: ExportedResources,
    /// Commands recorded for the frame.
    pub stats: CommandStats,
    pub cpu: DrawFrameTimes,
    pub gpu_frame: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DrawFrameTimes {
    pub gpu_wait_ms: f64,
    pub record_ms: f64,
    pub submit_ms: f64,
    pub acquire_ms: f64,
    pub present_ms: f64,
    pub retire_ms: f64,
}

enum TemporalRg {
    Inert(TemporalRenderGraphState),
    Exported(ExportedTemporalRenderGraphState),
}

impl Default for TemporalRg {
    fn default() -> Self {
        Self::Inert(Default::default())
    }
}

pub struct Renderer {
    device: Arc<Device>,
    pipeline_cache: PipelineCache,
    transient_resource_cache: TransientResourceCache,
    dynamic_constants: DynamicConstants,
    frame_descriptor_set: PersistentDescriptorSet,
    compiled_rg: Option<CompiledRenderGraph>,
    temporal_rg_state: TemporalRg,
    /// Last submission of the frames that used each dynamic constants
    /// region.
    region_submissions: [u64; DYNAMIC_CONSTANTS_BUFFER_COUNT],
    frame_index: usize,
}

impl Renderer {
    pub fn new(device: &Arc<Device>) -> Result<Self, RenderGraphError> {
        let dynamic_constants = DynamicConstants::new(device)?;
        let frame_descriptor_set =
            PersistentDescriptorSet::new(device, &frame_constants_bindings())?;
        frame_descriptor_set.write_buffer(
            0,
            &dynamic_constants.buffer,
            Some(MAX_DYNAMIC_CONSTANTS_BYTES_PER_DISPATCH as u64),
        );
        for binding in [1, 2] {
            frame_descriptor_set.write_buffer(
                binding,
                &dynamic_constants.buffer,
                Some(MAX_DYNAMIC_CONSTANTS_STORAGE_BUFFER_BYTES as u64),
            );
        }

        Ok(Self {
            device: device.clone(),
            pipeline_cache: PipelineCache::new(device),
            transient_resource_cache: Default::default(),
            dynamic_constants,
            frame_descriptor_set,
            compiled_rg: None,
            temporal_rg_state: Default::default(),
            region_submissions: [0; DYNAMIC_CONSTANTS_BUFFER_COUNT],
            frame_index: 0,
        })
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    pub fn pipeline_cache(&mut self) -> &mut PipelineCache {
        &mut self.pipeline_cache
    }

    /// Records and compiles the next frame. The frame constants set is
    /// predefined; add other fixed sets (bindless) to
    /// `rg.predefined_descriptor_set_layouts` in the closure.
    pub fn prepare_frame(
        &mut self,
        prepare_render_graph: impl FnOnce(&mut TemporalRenderGraph),
    ) -> Result<(), RenderGraphError> {
        let state = match &self.temporal_rg_state {
            TemporalRg::Inert(state) if self.compiled_rg.is_none() => state.clone_assuming_inert(),
            _ => return Err(RenderGraphError::FrameAlreadyPrepared),
        };
        let mut rg = TemporalRenderGraph::new(state, self.device.clone());
        rg.predefined_descriptor_set_layouts.insert(
            FRAME_CONSTANTS_SET,
            PredefinedDescriptorSet {
                bindings: frame_constants_bindings(),
                update_after_bind: false,
            },
        );

        prepare_render_graph(&mut rg);
        let (rg, temporal_state) = rg.export_temporal();

        match rg.compile(&mut self.pipeline_cache) {
            Ok(compiled) => {
                self.compiled_rg = Some(compiled);
                self.temporal_rg_state = TemporalRg::Exported(temporal_state);
                Ok(())
            }
            Err(err) => {
                // Nothing will run; keep the resources created this frame
                // for the next attempt.
                self.temporal_rg_state = TemporalRg::Inert(temporal_state.revert());
                Err(err)
            }
        }
    }

    /// Drops the prepared frame without drawing it (e.g. after a swapchain
    /// was recreated and the frame must be recorded again).
    pub fn discard_prepared_frame(&mut self) {
        self.compiled_rg = None;
        self.revert_temporal_state();
    }

    /// Forgets every temporal resource, e.g. after the output size of the
    /// passes that own them changed: the next frame creates them again (as
    /// on the first frame). Frames in flight keep the old resources alive
    /// until the GPU is done with them.
    ///
    /// Fails with [`RenderGraphError::FrameAlreadyPrepared`] between
    /// [`Renderer::prepare_frame`] and [`Renderer::draw_frame`].
    pub fn reset_temporal_resources(&mut self) -> Result<(), RenderGraphError> {
        match &mut self.temporal_rg_state {
            TemporalRg::Inert(state) if self.compiled_rg.is_none() => {
                *state = TemporalRenderGraphState::default();
                Ok(())
            }
            _ => Err(RenderGraphError::FrameAlreadyPrepared),
        }
    }

    /// Back to the inert state of before `prepare_frame`, if a prepared
    /// frame did not retire.
    fn revert_temporal_state(&mut self) {
        if matches!(self.temporal_rg_state, TemporalRg::Exported(_))
            && let TemporalRg::Exported(state) = std::mem::take(&mut self.temporal_rg_state)
        {
            self.temporal_rg_state = TemporalRg::Inert(state.revert());
        }
    }

    /// Executes the prepared graph.
    ///
    /// `prepare_frame_constants` writes the frame constants into the dynamic
    /// constants buffer and returns their offsets. `present_targets[i]` is
    /// the swapchain of target `i`
    /// ([`RenderGraph::get_swap_chain`](super::RenderGraph::get_swap_chain));
    /// only the targets the graph uses are acquired and presented, and an
    /// empty slice draws offscreen.
    ///
    /// A [`BackendError::SwapchainOutOfDate`] error (see
    /// [`RenderGraphError::is_swapchain_out_of_date`]) means a swapchain must
    /// be recreated; the frame is then retired without presenting.
    pub fn draw_frame(
        &mut self,
        prepare_frame_constants: impl FnOnce(&mut DynamicConstants) -> FrameConstantsLayout,
        present_targets: &mut [&mut Swapchain],
    ) -> Result<FrameOutput, RenderGraphError> {
        let result = self.draw_frame_inner(prepare_frame_constants, present_targets);
        if result.is_err() {
            // On failures before the frame retired, nothing (or not
            // everything) ran; fall back to the import state.
            self.compiled_rg = None;
            self.revert_temporal_state();
        }
        result
    }

    fn draw_frame_inner(
        &mut self,
        prepare_frame_constants: impl FnOnce(&mut DynamicConstants) -> FrameConstantsLayout,
        present_targets: &mut [&mut Swapchain],
    ) -> Result<FrameOutput, RenderGraphError> {
        let rg = self
            .compiled_rg
            .take()
            .ok_or(RenderGraphError::NoPreparedGraph)?;

        // The graph was recorded for specific swapchain images.
        for (index, desc) in rg.present_targets() {
            let swapchain =
                present_targets
                    .get(index)
                    .ok_or(RenderGraphError::MissingPresentTarget {
                        index,
                        count: present_targets.len(),
                    })?;
            if swapchain.extent() != desc.extent_2d() || swapchain.format != desc.format {
                return Err(BackendError::SwapchainOutOfDate.into());
            }
        }

        // The dynamic constants region of this frame was last used two
        // frames ago.
        let region = self.frame_index % DYNAMIC_CONSTANTS_BUFFER_COUNT;
        let mut cpu = DrawFrameTimes::default();
        let mut step = Instant::now();
        let mut lap = |slot: &mut f64| {
            let now = Instant::now();
            *slot = (now - step).as_secs_f64() * 1000.0;
            step = now;
        };
        self.device
            .wait_for_submission(self.region_submissions[region])?;
        lap(&mut cpu.gpu_wait_ms);
        let gpu_frame = self.device.begin_profiler_frame(region);

        let frame_constants_layout = prepare_frame_constants(&mut self.dynamic_constants);

        let device = self.device.clone();
        let mut executing_rg = rg.begin_execute(
            RenderGraphExecutionParams {
                device: &device,
                frame_descriptor_set: self.frame_descriptor_set.raw(),
                frame_constants_layout,
            },
            &mut self.transient_resource_cache,
            &mut self.dynamic_constants,
        )?;

        // Count only the commands of this frame.
        let _ = device.take_command_stats();
        let mut main_cb = device.begin_command_buffer()?;
        main_cb.reset_gpu_scopes();
        executing_rg.record_main_cb(&mut main_cb);
        let targets = executing_rg.present_target_indices();

        let mut present_error = None;
        let (mut retired_rg, submission) = if targets.is_empty() {
            let retired_rg = executing_rg.record_presentation_cb(&mut main_cb, &[]);
            lap(&mut cpu.record_ms);
            let submission = device.submit(main_cb, &[], &[])?;
            lap(&mut cpu.submit_ms);
            (retired_rg, submission)
        } else {
            lap(&mut cpu.record_ms);
            // Get the GPU busy before acquiring, which may block.
            device.submit(main_cb, &[], &[])?;
            lap(&mut cpu.submit_ms);

            let mut acquired: Vec<(usize, SwapchainImage)> = Vec::with_capacity(targets.len());
            for &index in &targets {
                match present_targets[index].acquire_next_image() {
                    Ok(image) => acquired.push((index, image)),
                    Err(err) => {
                        present_error = Some(err);
                        break;
                    }
                }
            }
            lap(&mut cpu.acquire_ms);

            let mut presentation_cb = device.begin_command_buffer()?;
            let retired_rg = if present_error.is_none() {
                let images: Vec<(usize, Arc<Image>)> = acquired
                    .iter()
                    .map(|(index, image)| (*index, image.image.clone()))
                    .collect();
                executing_rg.record_presentation_cb(&mut presentation_cb, &images)
            } else {
                // Images acquired before the failure must still be presented
                // (their semaphores are pending); they show nothing new.
                for (_, image) in &acquired {
                    transition_to_present(&mut presentation_cb, &image.image);
                }
                executing_rg.abandon(&mut presentation_cb)
            };

            let images: Vec<&SwapchainImage> = acquired.iter().map(|(_, image)| image).collect();
            let submission = device.submit_for_present(presentation_cb, &images)?;
            for (index, image) in acquired {
                if let Err(err) = present_targets[index].present(image) {
                    present_error.get_or_insert(err);
                }
            }
            lap(&mut cpu.present_ms);
            (retired_rg, submission)
        };

        let stats = self.device.take_command_stats();

        // Retire the frame.
        let pass_error = retired_rg.take_pass_error();
        match std::mem::take(&mut self.temporal_rg_state) {
            TemporalRg::Exported(state) => {
                self.temporal_rg_state = TemporalRg::Inert(state.retire_temporal(&retired_rg));
            }
            TemporalRg::Inert(_) => unreachable!("a compiled graph has an exported temporal state"),
        }
        let exports = retired_rg.release_resources(&mut self.transient_resource_cache);

        self.dynamic_constants.advance_frame();
        self.region_submissions[region] = submission;
        self.frame_index += 1;
        self.device.retire()?;
        lap(&mut cpu.retire_ms);

        if let Some(err) = present_error {
            return Err(err.into());
        }
        if let Some(err) = pass_error {
            return Err(err);
        }
        Ok(FrameOutput {
            submission,
            exports,
            stats,
            cpu,
            gpu_frame,
        })
    }
}

fn transition_to_present(cb: &mut CommandBuffer<'_>, image: &Image) {
    cb.transition_image(image, AccessType::Nothing, AccessType::Present, true);
}
