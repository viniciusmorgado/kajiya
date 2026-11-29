//! Command recording.
//!
//! [`CommandBuffer`] wraps a Vulkan command buffer in the recording state and
//! exposes the commands the render graph needs, in terms of this crate's
//! resource types. Resources referenced by recorded commands must stay alive
//! until the submission completes; the render graph keeps them for the frame,
//! and dropping a resource defers its destruction anyway.

use crate::barrier::{ImageBarrier, memory_barrier};
use crate::error::Result;
use crate::image::ImageView;
use crate::logical_device::Device;
use crate::pipeline::{ComputePipeline, PipelineCommon, RasterPipeline};
use crate::{AccessType, Buffer};
use ash::vk;

pub struct CommandBuffer<'a> {
    pub(crate) device: &'a Device,
    pub(crate) pool: vk::CommandPool,
    pub(crate) raw: vk::CommandBuffer,
    finished: bool,
}

impl<'a> CommandBuffer<'a> {
    pub(crate) fn new(device: &'a Device, pool: vk::CommandPool, raw: vk::CommandBuffer) -> Self {
        Self {
            device,
            pool,
            raw,
            finished: false,
        }
    }

    pub fn device(&self) -> &'a Device {
        self.device
    }

    /// Ends recording; returns the pool and buffer for submission.
    pub(crate) fn finish(mut self) -> Result<(vk::CommandPool, vk::CommandBuffer)> {
        unsafe { self.device.raw.end_command_buffer(self.raw)? };
        self.finished = true;
        Ok((self.pool, self.raw))
    }

    pub fn image_barrier(&mut self, barrier: ImageBarrier) {
        let barriers = [barrier.to_vk(self.device.queue.family.index)];
        let info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        unsafe { self.device.raw.cmd_pipeline_barrier2(self.raw, &info) };
    }

    /// Several image transitions in one barrier command.
    pub fn image_barriers(&mut self, barriers: &[ImageBarrier]) {
        if barriers.is_empty() {
            return;
        }
        let family = self.device.queue.family.index;
        let barriers: Vec<_> = barriers.iter().map(|b| b.to_vk(family)).collect();
        let info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        unsafe { self.device.raw.cmd_pipeline_barrier2(self.raw, &info) };
    }

    /// Memory dependency for buffers and acceleration structures.
    pub fn memory_barrier(&mut self, prev: &[AccessType], next: &[AccessType]) {
        let barriers = [memory_barrier(prev, next)];
        let info = vk::DependencyInfo::default().memory_barriers(&barriers);
        unsafe { self.device.raw.cmd_pipeline_barrier2(self.raw, &info) };
    }

    pub fn bind_compute_pipeline(&mut self, pipeline: &ComputePipeline) {
        self.bind_pipeline(&pipeline.common);
    }

    pub fn bind_raster_pipeline(&mut self, pipeline: &RasterPipeline) {
        self.bind_pipeline(&pipeline.common);
    }

    pub(crate) fn bind_pipeline(&mut self, pipeline: &PipelineCommon) {
        self.device.profiling.counters.pipeline_bind();
        unsafe {
            self.device
                .raw
                .cmd_bind_pipeline(self.raw, pipeline.bind_point, pipeline.pipeline)
        };
    }

    /// Dispatches enough workgroups to cover `threads` invocations.
    pub fn dispatch(&mut self, pipeline: &ComputePipeline, threads: [u32; 3]) {
        self.device.profiling.counters.dispatch();
        let g = pipeline.group_size;
        unsafe {
            self.device.raw.cmd_dispatch(
                self.raw,
                threads[0].div_ceil(g[0]),
                threads[1].div_ceil(g[1]),
                threads[2].div_ceil(g[2]),
            )
        };
    }

    pub fn dispatch_indirect(&mut self, args: &Buffer, offset: u64) {
        self.device.profiling.counters.dispatch();
        unsafe {
            self.device
                .raw
                .cmd_dispatch_indirect(self.raw, args.raw, offset)
        };
    }

    pub fn push_constants(&mut self, pipeline: &PipelineCommon, offset: u32, data: &[u8]) {
        unsafe {
            self.device.raw.cmd_push_constants(
                self.raw,
                pipeline.layout,
                pipeline.push_constant_stages,
                offset,
                data,
            )
        };
    }

    /// Begins dynamic rendering into the given attachments.
    pub fn begin_rendering(
        &mut self,
        extent: [u32; 2],
        color: &[ColorAttachment],
        depth: Option<DepthAttachment>,
    ) {
        let color_infos: Vec<_> = color
            .iter()
            .map(|c| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(c.view.0)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(match c.clear {
                        Some(_) => vk::AttachmentLoadOp::CLEAR,
                        None if c.load => vk::AttachmentLoadOp::LOAD,
                        None => vk::AttachmentLoadOp::DONT_CARE,
                    })
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: c.clear.unwrap_or_default(),
                        },
                    })
            })
            .collect();
        let depth_info = depth.map(|d| {
            vk::RenderingAttachmentInfo::default()
                .image_view(d.view.0)
                .image_layout(if d.read_only {
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                })
                .load_op(match d.clear {
                    Some(_) => vk::AttachmentLoadOp::CLEAR,
                    None => vk::AttachmentLoadOp::LOAD,
                })
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: d.clear.unwrap_or(0.0),
                        stencil: 0,
                    },
                })
        });
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: extent[0],
                    height: extent[1],
                },
            })
            .layer_count(1)
            .color_attachments(&color_infos);
        if let Some(depth_info) = depth_info.as_ref() {
            info = info.depth_attachment(depth_info);
        }
        unsafe { self.device.raw.cmd_begin_rendering(self.raw, &info) };
    }

    pub fn end_rendering(&mut self) {
        unsafe { self.device.raw.cmd_end_rendering(self.raw) };
    }

    /// Full-target viewport (with Y flipped, so +Y is up in clip space, as
    /// the renderer expects) and scissor.
    pub fn set_default_viewport_and_scissor(&mut self, extent: [u32; 2]) {
        let [width, height] = extent;
        self.set_viewport(0.0, height as f32, width as f32, -(height as f32));
        self.set_scissor([0, 0], extent);
    }

    pub fn set_viewport(&mut self, x: f32, y: f32, width: f32, height: f32) {
        let viewport = vk::Viewport {
            x,
            y,
            width,
            height,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        unsafe { self.device.raw.cmd_set_viewport(self.raw, 0, &[viewport]) };
    }

    pub fn set_scissor(&mut self, offset: [i32; 2], extent: [u32; 2]) {
        let scissor = vk::Rect2D {
            offset: vk::Offset2D {
                x: offset[0],
                y: offset[1],
            },
            extent: vk::Extent2D {
                width: extent[0],
                height: extent[1],
            },
        };
        unsafe { self.device.raw.cmd_set_scissor(self.raw, 0, &[scissor]) };
    }

    pub fn bind_index_buffer_u32(&mut self, buffer: &Buffer, offset: u64) {
        unsafe {
            self.device.raw.cmd_bind_index_buffer(
                self.raw,
                buffer.raw,
                offset,
                vk::IndexType::UINT32,
            )
        };
    }

    pub fn bind_vertex_buffer(&mut self, buffer: &Buffer, offset: u64) {
        unsafe {
            self.device
                .raw
                .cmd_bind_vertex_buffers(self.raw, 0, &[buffer.raw], &[offset])
        };
    }

    pub fn draw(
        &mut self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) {
        self.device
            .profiling
            .counters
            .draw(vertex_count as u64 / 3 * instance_count as u64);
        unsafe {
            self.device.raw.cmd_draw(
                self.raw,
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            )
        };
    }

    pub fn draw_indexed(
        &mut self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        self.device
            .profiling
            .counters
            .draw(index_count as u64 / 3 * instance_count as u64);
        unsafe {
            self.device.raw.cmd_draw_indexed(
                self.raw,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            )
        };
    }

    pub fn draw_indexed_indirect(
        &mut self,
        args: &Buffer,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) {
        self.device.profiling.counters.draw(0);
        unsafe {
            self.device
                .raw
                .cmd_draw_indexed_indirect(self.raw, args.raw, offset, draw_count, stride)
        };
    }

    /// Opens a named region (visible in GPU debuggers).
    pub fn begin_label(&mut self, name: &str) {
        if let Some(debug_utils) = &self.device.debug_utils
            && let Ok(name) = std::ffi::CString::new(name)
        {
            let label = vk::DebugUtilsLabelEXT::default().label_name(&name);
            unsafe { debug_utils.cmd_begin_debug_utils_label(self.raw, &label) };
        }
    }

    pub fn end_label(&mut self) {
        if let Some(debug_utils) = &self.device.debug_utils {
            unsafe { debug_utils.cmd_end_debug_utils_label(self.raw) };
        }
    }
}

impl Drop for CommandBuffer<'_> {
    fn drop(&mut self) {
        if !self.finished {
            // Never submitted: the pool is simply destroyed. The GPU never
            // saw these commands.
            unsafe {
                let _ = self.device.raw.end_command_buffer(self.raw);
                self.device.raw.destroy_command_pool(self.pool, None);
            }
        }
    }
}

/// A color attachment of a raster pass.
#[derive(Clone, Copy, Debug)]
pub struct ColorAttachment {
    pub view: ImageView,
    /// Clear to this color; `None` loads (or ignores) the previous contents.
    pub clear: Option<[f32; 4]>,
    /// When not clearing: keep the previous contents (`true`) or not care.
    pub load: bool,
}

/// The depth attachment of a raster pass.
#[derive(Clone, Copy, Debug)]
pub struct DepthAttachment {
    pub view: ImageView,
    /// Clear to this depth; `None` loads the previous contents.
    pub clear: Option<f32>,
    /// Depth test only, no writes.
    pub read_only: bool,
}
