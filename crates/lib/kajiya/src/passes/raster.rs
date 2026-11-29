//! Rasterizes every mesh instance into the G-buffer.
//!
//! Derived from kajiya's `renderers/raster_meshes.rs` (Embark Studios, MIT
//! OR Apache-2.0); render passes are replaced by dynamic rendering, and the
//! attachments are cleared rather than left undefined.

use super::GbufferDepth;
use crate::shared::passes::raster::{InstanceTransform, RasterConstants};
use kajiya_backend::pipeline::DescriptorSet;
use kajiya_backend::{
    AccessType, BlendMode, Buffer, CompareOp, CullMode, DepthState, Format, Image,
    RasterPipelineDesc,
};
use kajiya_rg::{
    Handle, IntoRenderPassPipelineBinding, RenderGraph, RenderPassBinding,
    RenderPassColorAttachment, RenderPassDepthAttachment,
};
use std::sync::Arc;

/// Formats of the G-buffer attachments, in attachment order.
pub const GEOMETRIC_NORMAL_FORMAT: Format = Format::A2R10G10B10UnormPack32;
pub const GBUFFER_FORMAT: Format = Format::R32G32B32A32Sfloat;
pub const VELOCITY_FORMAT: Format = Format::R16G16B16A16Sfloat;
pub const DEPTH_FORMAT: Format = Format::D32Sfloat;

/// One draw: a mesh's index range in the vertex buffer and the instance's
/// transforms.
#[derive(Clone, Copy, Debug)]
pub struct RasterDraw {
    pub mesh_index: u32,
    /// Byte offset of the mesh's `u32` indices in the vertex buffer.
    pub index_buffer_offset: u64,
    pub index_count: u32,
    pub transform: InstanceTransform,
}

/// What the raster pass needs from the GPU scene.
pub struct RasterMeshesData {
    /// In instance order: draw `i` uses instance `i`'s dynamic parameters.
    pub draws: Vec<RasterDraw>,
    pub vertex_buffer: Arc<Buffer>,
    pub bindless_descriptor_set: DescriptorSet,
}

/// The G-buffer raster pipeline.
pub fn gbuffer_pipeline_desc() -> RasterPipelineDesc {
    RasterPipelineDesc::new(
        "raster::raster_simple::raster_simple_vs",
        "raster::raster_simple::raster_simple_ps",
    )
    .color_attachment(GEOMETRIC_NORMAL_FORMAT, BlendMode::Opaque)
    .color_attachment(GBUFFER_FORMAT, BlendMode::Opaque)
    .color_attachment(VELOCITY_FORMAT, BlendMode::Opaque)
    .depth(DepthState {
        format: DEPTH_FORMAT,
        test: true,
        write: true,
        // Reverse Z.
        compare: CompareOp::GreaterOrEqual,
    })
    .cull_mode(CullMode::None)
    .push_constants_bytes(size_of::<RasterConstants>() as u32)
}

/// Draws every instance into the G-buffer and the velocity image (view
/// space motion, `prev - current`). All attachments are cleared first;
/// depth is cleared to 0 (the far plane).
pub fn raster_meshes(
    rg: &mut RenderGraph,
    gbuffer_depth: &mut GbufferDepth,
    velocity_img: &mut Handle<Image>,
    mesh_data: RasterMeshesData,
) {
    let mut pass = rg.add_pass("raster simple");
    let pipeline = pass.register_raster_pipeline(gbuffer_pipeline_desc());

    let depth_ref = pass.raster(
        &mut gbuffer_depth.depth,
        AccessType::DepthStencilAttachmentWrite,
    );
    let geometric_normal_ref = pass.raster(
        &mut gbuffer_depth.geometric_normal,
        AccessType::ColorAttachmentWrite,
    );
    let gbuffer_ref = pass.raster(&mut gbuffer_depth.gbuffer, AccessType::ColorAttachmentWrite);
    let velocity_ref = pass.raster(velocity_img, AccessType::ColorAttachmentWrite);

    let RasterMeshesData {
        draws,
        vertex_buffer,
        bindless_descriptor_set,
    } = mesh_data;

    pass.render(move |api| {
        let [width, height, _] = gbuffer_ref.desc().extent;
        let extent = [width, height];

        let instance_transforms_offset = api
            .dynamic_constants()
            .push_from_iter(draws.iter().map(|draw| draw.transform));

        api.begin_rendering(
            extent,
            &[
                RenderPassColorAttachment::clear(geometric_normal_ref, [0.0; 4]),
                RenderPassColorAttachment::clear(gbuffer_ref, [0.0; 4]),
                RenderPassColorAttachment::clear(velocity_ref, [0.0; 4]),
            ],
            Some(RenderPassDepthAttachment::clear(depth_ref, 0.0)),
        )?;
        api.set_default_view_and_scissor(extent);

        let result = if draws.is_empty() {
            Ok(())
        } else {
            let bindings = [RenderPassBinding::DynamicConstantsStorageBuffer(
                instance_transforms_offset,
            )];
            api.bind_raster_pipeline(
                pipeline
                    .into_binding()
                    .descriptor_set(0, &bindings)
                    .raw_descriptor_set(1, bindless_descriptor_set),
            )
            .map(|mut pipeline| {
                for (draw_index, draw) in draws.iter().enumerate() {
                    let constants = RasterConstants {
                        draw_index: draw_index as u32,
                        mesh_index: draw.mesh_index,
                    };
                    pipeline.push_constants(0, bytemuck::bytes_of(&constants));
                    let cb = pipeline.cb();
                    cb.bind_index_buffer_u32(&vertex_buffer, draw.index_buffer_offset);
                    cb.draw_indexed(draw.index_count, 1, 0, 0, 0);
                }
            })
        };

        // Leave the command buffer outside rendering even on failure.
        api.end_rendering();
        result
    });
}
