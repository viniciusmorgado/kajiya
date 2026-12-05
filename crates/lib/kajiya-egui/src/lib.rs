//! egui composition pass for the kajiya render graph.
//!
//! [`UiRenderer`] keeps egui's textures on the GPU and records egui's
//! tessellated output into any color target of a render graph: a swapchain
//! image (`rg.get_swap_chain(..)`, one per egui viewport / OS window) or an
//! offscreen image.
//!
//! # A frame
//!
//! ```ignore
//! let output = ctx.run_ui(raw_input, |ui| { /* ... */ });
//! let primitives = ctx.tessellate(output.shapes, output.pixels_per_point);
//! ui_renderer.update_textures(&output.textures_delta)?;
//! renderer.prepare_frame(|rg| {
//!     let mut target = rg.get_swap_chain(0, extent, Format::B8G8R8A8Unorm);
//!     ui_renderer
//!         .add_to_graph(rg, &mut target, &primitives, output.pixels_per_point,
//!                       Some([0.0; 4]))
//!         .unwrap;;
//! })?;
//! renderer.draw_frame(|_| FrameConstantsLayout::default(), &mut [&mut swapchain])?;
//! ```
//!
//! # Colors
//!
//! egui works in gamma space: its textures hold sRGB-encoded, premultiplied
//! texels and its vertex colors are sRGB-encoded and premultiplied. Textures are stored as `R8G8B8A8Unorm` and
//! sampled raw, the vertex color multiplies the texel, and the result is
//! blended with premultiplied alpha into a **UNORM** target, which then holds
//! exactly the gamma-space values egui intended (the swapchain should be
//! UNORM with the sRGB non-linear color space). For an sRGB target the
//! shader decodes its output to linear, so the stored values match; only the
//! blending then happens in linear space.
//!
//! # Textures
//!
//! - Managed textures (`egui::TextureId::Managed`) come from
//!   [`egui::TexturesDelta`] through [`UiRenderer::update_textures`]. New
//!   textures are uploaded when they are created; partial updates are copied
//!   right away with a blocking setup submission (ordered after every frame
//!   already submitted). Frees are deferred to the next `update_textures`
//!   call, and dropping an image defers its destruction until the GPU is done
//!   with it, so frames in flight are never affected.
//! - User textures (`egui::TextureId::User`) are renderer images, either
//!   registered long-lived images ([`UiRenderer::register_user_texture`])
//!   or images of the same render graph ([`GraphTexture`], given to
//!   [`UiRenderer::add_to_graph_with_textures`]), e.g. the 3D viewport
//!   rendered earlier in the frame. For graph textures the egui pass
//!   declares a sampled read, so the graph inserts the barrier after
//!   whatever pass wrote the image; they take precedence over a registered
//!   image with the same id.
//!
//! **Contract for registered user textures:** the image must have
//! [`ImageUsage::SAMPLED`](kajiya_backend::ImageUsage::SAMPLED) and, whenever a frame that draws it
//! executes, be in a sampled-read state (shader read-only layout), as left by
//! [`AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer`](kajiya_backend::AccessType)
//! (e.g. exported from the graph that rendered it with that access type, or
//! created with initial data). The UI pass imports it in that state, reads it
//! without a transition and leaves it in that state. Writes to it must be
//! complete (submitted earlier on the same queue, with a barrier to that
//! access type) before the frame drawing the UI is submitted.
//!
//! # Per-frame geometry
//!
//! Every [`UiRenderer::add_to_graph`] call uploads its vertices and indices
//! into a new host-visible buffer owned by the pass. The buffer is released
//! when the pass is done and destroyed only once the GPU finished the frame,
//! so it is safe with any number of frames in flight.

#![deny(unsafe_code)]

use egui::epaint::{ClippedPrimitive, ImageData, ImageDelta, Primitive, Vertex};
use egui::{TextureFilter, TextureId, TexturesDelta};
use kajiya_backend::{
    AccessType, BlendMode, Buffer, BufferDesc, BufferUsage, Device, Format, Image, ImageDesc,
    ImageSubResourceData, ImageUsage, RasterPipelineDesc, VertexAttribute,
};
use kajiya_rg::{
    BindRgRef, GpuSrv, Handle, IntoRenderPassPipelineBinding, Ref, RenderGraph, RenderGraphError,
    RenderPassApi, RenderPassColorAttachment, RgRasterPipelineHandle,
};
use kajiya_shared::glam::Vec2;
use kajiya_shared::passes::ui::EguiConstants;
use std::collections::HashMap;
use std::sync::Arc;

/// Vertex shader of the egui pass.
pub const EGUI_VS: &str = "ui::egui::egui_vs";
/// Fragment shader of the egui pass.
pub const EGUI_FS: &str = "ui::egui::egui_fs";

/// Format of egui's managed textures: sRGB-encoded bytes, sampled raw.
pub const TEXTURE_FORMAT: Format = Format::R8G8B8A8Unorm;

/// The access type sampled textures are in between frames, and the one the
/// UI pass reads them with.
pub const SAMPLED_ACCESS: AccessType = AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer;

struct Texture {
    image: Arc<Image>,
    nearest: bool,
}

/// GPU side of egui: its textures and the composition pass.
pub struct UiRenderer {
    device: Arc<Device>,
    textures: HashMap<TextureId, Texture>,
    /// Frees of the last [`TexturesDelta`], applied on the next update.
    pending_frees: Vec<TextureId>,
}

/// A user texture produced by the render graph the egui pass is recorded
/// into: egui meshes with texture `id` sample `image`, read with
/// [`SAMPLED_ACCESS`] (the graph adds the transition).
#[derive(Clone, Copy)]
pub struct GraphTexture<'a> {
    pub id: TextureId,
    pub image: &'a Handle<Image>,
}

/// Where the image of a texture slot comes from.
enum SlotSource<'a> {
    /// A managed or registered texture, imported into the graph.
    Owned(&'a Texture),
    /// A graph texture, already a handle of the graph.
    Graph(&'a Handle<Image>),
}

/// One indexed draw of the egui pass.
struct Draw {
    texture_slot: usize,
    scissor_offset: [i32; 2],
    scissor_extent: [u32; 2],
    index_count: u32,
    first_index: u32,
    vertex_offset: i32,
}

impl UiRenderer {
    pub fn new(device: &Arc<Device>) -> Self {
        Self {
            device: device.clone(),
            textures: HashMap::new(),
            pending_frees: Vec::new(),
        }
    }

    /// Applies egui's texture changes of a frame; call it before
    /// [`Self::add_to_graph`] for that frame. The textures it frees are
    /// removed on the next call (egui frees them after the frame is drawn).
    pub fn update_textures(&mut self, delta: &TexturesDelta) -> Result<(), RenderGraphError> {
        for id in self.pending_frees.drain(..) {
            self.textures.remove(&id);
        }
        for (id, image_deltas) in &delta.set {
            for image_delta in image_deltas {
                self.apply_delta(*id, image_delta)?;
            }
        }
        self.pending_frees.extend(delta.free.iter().copied());
        Ok(())
    }

    /// Makes `image` drawable by egui as `id` (an `egui::TextureId::User`),
    /// sampled with a linear filter. See the module docs for the state the
    /// image must be in. Registering an id again replaces the image.
    ///
    /// # Panics
    /// When `id` is not a user texture id.
    pub fn register_user_texture(&mut self, id: TextureId, image: Arc<Image>) {
        assert!(
            matches!(id, TextureId::User(_)),
            "{id:?} is not a user texture id"
        );
        self.textures.insert(
            id,
            Texture {
                image,
                nearest: false,
            },
        );
    }

    /// Shows `pixels` (tightly packed RGBA8 rows of `extent`, sRGB encoded
    /// like egui's textures) as the user texture `id`. The image is reused
    /// while the size stays, so this can run every frame.
    ///
    /// # Panics
    /// When `id` is not a user texture id or `pixels` is not `extent` big.
    pub fn set_user_texture_pixels(
        &mut self,
        id: TextureId,
        extent: [u32; 2],
        pixels: &[u8],
    ) -> Result<(), RenderGraphError> {
        assert!(
            matches!(id, TextureId::User(_)),
            "{id:?} is not a user texture id"
        );
        assert_eq!(pixels.len(), (extent[0] * extent[1] * 4) as usize);
        if extent.contains(&0) {
            return Ok(());
        }
        match self.textures.get(&id) {
            Some(texture) if texture.image.desc.extent_2d() == extent => {
                self.write_region(&texture.image, [0, 0], extent, pixels)
            }
            _ => {
                let image = self.device.create_image(
                    ImageDesc::new_2d(TEXTURE_FORMAT, extent).usage(ImageUsage::SAMPLED),
                    &[ImageSubResourceData {
                        data: pixels,
                        row_pitch: extent[0] as usize * 4,
                        slice_pitch: pixels.len(),
                    }],
                )?;
                self.textures.insert(
                    id,
                    Texture {
                        image: Arc::new(image),
                        nearest: false,
                    },
                );
                Ok(())
            }
        }
    }

    /// Copies `pixels` into the `extent` region of `target` at `position`.
    fn write_region(
        &self,
        target: &Image,
        position: [u32; 2],
        extent: [u32; 2],
        pixels: &[u8],
    ) -> Result<(), RenderGraphError> {
        let mut staging = self.device.create_buffer(
            BufferDesc::new_cpu_to_gpu(pixels.len(), BufferUsage::TRANSFER_SRC),
            "egui texture update",
            None,
        )?;
        staging
            .mapped_slice_mut()
            .expect("staging buffers are host visible")[..pixels.len()]
            .copy_from_slice(pixels);
        // The barrier before the copy waits for every frame already
        // submitted that samples the texture.
        self.device.with_setup_cb(|cb| {
            cb.transition_image(target, SAMPLED_ACCESS, AccessType::TransferWrite, false);
            cb.copy_buffer_to_image_region(&staging, 0, target, position, extent);
            cb.transition_image(target, AccessType::TransferWrite, SAMPLED_ACCESS, false);
            Ok(())
        })?;
        Ok(())
    }

    /// Forgets a user texture; meshes using it are no longer drawn.
    pub fn unregister_user_texture(&mut self, id: TextureId) -> Option<Arc<Image>> {
        if !matches!(id, TextureId::User(_)) {
            return None;
        }
        self.textures.remove(&id).map(|texture| texture.image)
    }

    /// The image behind a texture id, if any.
    pub fn texture(&self, id: TextureId) -> Option<&Arc<Image>> {
        self.textures.get(&id).map(|texture| &texture.image)
    }

    fn apply_delta(&mut self, id: TextureId, delta: &ImageDelta) -> Result<(), RenderGraphError> {
        let ImageData::Color(image) = &delta.image;
        let [width, height] = image.resolution();
        let (width, height) = (width as u32, height as u32);
        if width == 0 || height == 0 {
            return Ok(());
        }
        let pixels: &[u8] = bytemuck::cast_slice(image.pixels());
        let nearest = delta.options.magnification == TextureFilter::Nearest;

        match delta.pos {
            None => {
                let image = self.device.create_image(
                    ImageDesc::new_2d(TEXTURE_FORMAT, [width, height]).usage(ImageUsage::SAMPLED),
                    &[ImageSubResourceData {
                        data: pixels,
                        row_pitch: width as usize * 4,
                        slice_pitch: pixels.len(),
                    }],
                )?;
                // Replacing drops the previous image, whose destruction waits
                // for the frames that may still sample it.
                self.textures.insert(
                    id,
                    Texture {
                        image: Arc::new(image),
                        nearest,
                    },
                );
            }
            Some([x, y]) => {
                let Some(texture) = self.textures.get(&id) else {
                    return Ok(());
                };
                self.write_region(
                    &texture.image,
                    [x as u32, y as u32],
                    [width, height],
                    pixels,
                )?;
            }
        }
        Ok(())
    }

    /// Records the egui pass into `target`.
    ///
    /// `target` is any 2D color image of the graph (a swapchain image or an
    /// offscreen image); its format selects the pipelines. `clear_color`
    /// clears it first; `None` draws over its contents.
    /// Meshes with an unknown texture id and paint callbacks are skipped.
    pub fn add_to_graph(
        &mut self,
        rg: &mut RenderGraph,
        target: &mut Handle<Image>,
        primitives: &[ClippedPrimitive],
        pixels_per_point: f32,
        clear_color: Option<[f32; 4]>,
    ) -> Result<(), RenderGraphError> {
        self.add_to_graph_with_textures(rg, target, &[], primitives, pixels_per_point, clear_color)
    }

    /// [`Self::add_to_graph`], with user textures that are images of `rg`
    /// itself (see [`GraphTexture`]). Each must be a 2D color image; its
    /// sampled usage is derived from the read the pass declares.
    #[allow(clippy::too_many_arguments)]
    pub fn add_to_graph_with_textures(
        &mut self,
        rg: &mut RenderGraph,
        target: &mut Handle<Image>,
        graph_textures: &[GraphTexture<'_>],
        primitives: &[ClippedPrimitive],
        pixels_per_point: f32,
        clear_color: Option<[f32; 4]>,
    ) -> Result<(), RenderGraphError> {
        let desc = *target.desc();
        let extent = desc.extent_2d();
        let format = desc.format;

        // Texture slots used this frame, in first-use order.
        let mut slot_of: HashMap<TextureId, usize> = HashMap::new();
        let mut slots: Vec<SlotSource<'_>> = Vec::new();
        let mut draws: Vec<Draw> = Vec::new();
        let mut vertices: Vec<Vertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();

        for primitive in primitives {
            let mesh = match &primitive.primitive {
                Primitive::Mesh(mesh) if !mesh.indices.is_empty() => mesh,
                // Paint callbacks are not supported.
                _ => continue,
            };
            let graph_texture = graph_textures
                .iter()
                .find(|texture| texture.id == mesh.texture_id);
            let source = match graph_texture {
                Some(texture) => SlotSource::Graph(texture.image),
                None => match self.textures.get(&mesh.texture_id) {
                    Some(texture) => SlotSource::Owned(texture),
                    None => continue,
                },
            };
            let Some((scissor_offset, scissor_extent)) =
                scissor(primitive.clip_rect, pixels_per_point, extent)
            else {
                continue;
            };
            let texture_slot = *slot_of.entry(mesh.texture_id).or_insert_with(|| {
                slots.push(source);
                slots.len() - 1
            });
            draws.push(Draw {
                texture_slot,
                scissor_offset,
                scissor_extent,
                index_count: mesh.indices.len() as u32,
                first_index: indices.len() as u32,
                vertex_offset: vertices.len() as i32,
            });
            vertices.extend_from_slice(&mesh.vertices);
            indices.extend_from_slice(&mesh.indices);
        }

        // One buffer per call: vertices, then indices.
        let geometry = if draws.is_empty() {
            None
        } else {
            let vertex_bytes: &[u8] = bytemuck::cast_slice(&vertices);
            let index_bytes: &[u8] = bytemuck::cast_slice(&indices);
            let mut buffer = self.device.create_buffer(
                BufferDesc::new_cpu_to_gpu(
                    vertex_bytes.len() + index_bytes.len(),
                    BufferUsage::VERTEX | BufferUsage::INDEX,
                ),
                "egui geometry",
                None,
            )?;
            let mapped = buffer
                .mapped_slice_mut()
                .expect("CPU-to-GPU buffers are host visible");
            mapped[..vertex_bytes.len()].copy_from_slice(vertex_bytes);
            mapped[vertex_bytes.len()..vertex_bytes.len() + index_bytes.len()]
                .copy_from_slice(index_bytes);
            Some((Arc::new(buffer), vertex_bytes.len() as u64))
        };

        // Registered and managed textures enter the graph in the sampled
        // state they are kept in between frames.
        let imported: Vec<Option<(Handle<Image>, bool)>> = slots
            .iter()
            .map(|source| match source {
                SlotSource::Owned(texture) => Some((
                    rg.import(texture.image.clone(), SAMPLED_ACCESS),
                    texture.nearest,
                )),
                SlotSource::Graph(_) => None,
            })
            .collect();

        let mut pass = rg.add_pass("egui");
        let textures: Vec<(Ref<Image, GpuSrv>, bool)> = slots
            .iter()
            .zip(&imported)
            .map(|(source, imported)| match (source, imported) {
                (_, Some((handle, nearest))) => (pass.read(handle, SAMPLED_ACCESS), *nearest),
                (SlotSource::Graph(handle), None) => (pass.read(*handle, SAMPLED_ACCESS), false),
                (SlotSource::Owned(_), None) => unreachable!("owned textures are imported"),
            })
            .collect();
        let target_ref = pass.raster(target, AccessType::ColorAttachmentWrite);

        let egui_pipeline = pass.register_raster_pipeline(egui_pipeline_desc(format));

        let constants = EguiConstants {
            screen_size_points: Vec2::new(
                extent[0] as f32 / pixels_per_point,
                extent[1] as f32 / pixels_per_point,
            ),
            nearest_filter: 0,
            linear_output: is_srgb(format) as u32,
        };

        pass.render(move |api| {
            let attachment = match clear_color {
                Some(color) => RenderPassColorAttachment::clear(target_ref, color),
                None => RenderPassColorAttachment::load(target_ref),
            };
            api.begin_rendering(extent, &[attachment], None)?;
            let recorded = record_draws(
                api,
                extent,
                geometry
                    .as_ref()
                    .map(|(buffer, offset)| (&**buffer, *offset)),
                egui_pipeline,
                &textures,
                &draws,
                constants,
            );
            api.end_rendering();
            recorded
        });
        Ok(())
    }
}

fn record_draws(
    api: &mut RenderPassApi<'_, '_, '_>,
    extent: [u32; 2],
    geometry: Option<(&Buffer, u64)>,
    pipeline: RgRasterPipelineHandle,
    textures: &[(Ref<Image, GpuSrv>, bool)],
    draws: &[Draw],
    constants: EguiConstants,
) -> Result<(), RenderGraphError> {
    let Some((buffer, index_offset)) = geometry else {
        return Ok(());
    };
    // Not flipped: egui's origin is the top left corner.
    api.cb
        .set_viewport(0.0, 0.0, extent[0] as f32, extent[1] as f32);
    api.cb.bind_vertex_buffer(buffer, 0);
    api.cb.bind_index_buffer_u32(buffer, index_offset);

    // One pipeline bind (and descriptor set) per run of draws sharing a
    // texture.
    for run in draws.chunk_by(|a, b| a.texture_slot == b.texture_slot) {
        let (texture, nearest) = &textures[run[0].texture_slot];
        let bindings = [texture.bind()];
        let mut bound =
            api.bind_raster_pipeline(pipeline.into_binding().descriptor_set(0, &bindings))?;
        let constants = EguiConstants {
            nearest_filter: *nearest as u32,
            ..constants
        };
        bound.push_constants(0, bytemuck::bytes_of(&constants));
        for draw in run {
            let cb = bound.cb();
            cb.set_scissor(draw.scissor_offset, draw.scissor_extent);
            cb.draw_indexed(draw.index_count, 1, draw.first_index, draw.vertex_offset, 0);
        }
    }
    Ok(())
}

/// The egui pipeline for a target format: premultiplied alpha blending,
/// egui's [`Vertex`] layout.
pub fn egui_pipeline_desc(format: Format) -> RasterPipelineDesc {
    RasterPipelineDesc::new(EGUI_VS, EGUI_FS)
        .color_attachment(format, BlendMode::PremultipliedAlpha)
        .push_constants_bytes(size_of::<EguiConstants>() as u32)
        .vertex_input(
            size_of::<Vertex>() as u32,
            vec![
                VertexAttribute {
                    location: 0,
                    format: Format::R32G32Sfloat,
                    offset: std::mem::offset_of!(Vertex, pos) as u32,
                },
                VertexAttribute {
                    location: 1,
                    format: Format::R32G32Sfloat,
                    offset: std::mem::offset_of!(Vertex, uv) as u32,
                },
                VertexAttribute {
                    location: 2,
                    format: Format::R8G8B8A8Unorm,
                    offset: std::mem::offset_of!(Vertex, color) as u32,
                },
            ],
        )
}

fn is_srgb(format: Format) -> bool {
    matches!(format, Format::R8G8B8A8Srgb | Format::B8G8R8A8Srgb)
}

/// The scissor rectangle of an egui clip rect (points) in a target of
/// `extent` pixels; `None` when it is empty.
fn scissor(
    clip_rect: egui::Rect,
    pixels_per_point: f32,
    extent: [u32; 2],
) -> Option<([i32; 2], [u32; 2])> {
    let (width, height) = (extent[0] as f32, extent[1] as f32);
    let min_x = (clip_rect.min.x * pixels_per_point)
        .round()
        .clamp(0.0, width);
    let min_y = (clip_rect.min.y * pixels_per_point)
        .round()
        .clamp(0.0, height);
    let max_x = (clip_rect.max.x * pixels_per_point)
        .round()
        .clamp(min_x, width);
    let max_y = (clip_rect.max.y * pixels_per_point)
        .round()
        .clamp(min_y, height);
    if max_x <= min_x || max_y <= min_y {
        return None;
    }
    Some((
        [min_x as i32, min_y as i32],
        [(max_x - min_x) as u32, (max_y - min_y) as u32],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scissor_rounds_and_clamps_to_the_target() {
        let rect = egui::Rect::from_min_max(egui::pos2(-4.0, 1.2), egui::pos2(10.4, 100.0));
        assert_eq!(scissor(rect, 2.0, [16, 32]), Some(([0, 2], [16, 30])));
        let empty = egui::Rect::from_min_max(egui::pos2(20.0, 0.0), egui::pos2(30.0, 5.0));
        assert_eq!(scissor(empty, 1.0, [16, 16]), None);
    }

    #[test]
    fn vertex_layout_matches_the_pipeline() {
        let desc = egui_pipeline_desc(Format::B8G8R8A8Unorm);
        assert_eq!(desc.vertex_stride as usize, size_of::<Vertex>());
        assert_eq!(desc.vertex_attributes.len(), 3);
        assert_eq!(
            desc.color_attachments,
            vec![(Format::B8G8R8A8Unorm, BlendMode::PremultipliedAlpha)]
        );
    }
}
