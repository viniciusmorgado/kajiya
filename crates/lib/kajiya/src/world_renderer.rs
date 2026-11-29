//! [`WorldRenderer`]: owns the GPU scene and the state of every pass
//! family, and records one frame into a render graph.
//!
//! Derived from kajiya's `world_renderer.rs`, `world_render_passes.rs` and
//! `default_world_renderer.rs` (Embark Studios, MIT OR Apache-2.0).

use crate::assets::{BLUE_NOISE_256_LDR_RGBA_0, BLUE_NOISE_EXTENT};
use crate::error::RendererError;
use crate::frame::{DynamicExposureState, ExposureState, WorldFrameDesc, supersample_offsets};
use crate::passes::lighting::{LightGbufferInputs, LightGbufferOptions, light_gbuffer};
use crate::passes::lut::{BezoldBruckeLutComputer, BrdfFgLutComputer, ImageLut};
use crate::passes::post::{PostParams, PostProcessRenderer};
use crate::passes::raster::{
    DEPTH_FORMAT, GBUFFER_FORMAT, GEOMETRIC_NORMAL_FORMAT, VELOCITY_FORMAT,
};
use crate::passes::rt::ircache::{IrcacheRenderState, IrcacheRenderer};
use crate::passes::rt::lighting::LightingRenderer;
use crate::passes::rt::rtdgi::RtdgiRenderer;
use crate::passes::rt::rtr::RtrRenderer;
use crate::passes::rt::shadow_denoise::ShadowDenoiseRenderer;
use crate::passes::rt::{self, RAY_TRACED_PASSES_AVAILABLE};
use crate::passes::{
    GbufferDepth, ibl::IblRenderer, motion_blur::motion_blur, raster::raster_meshes,
    reprojection::calculate_reprojection_map, sky, ssgi::SsgiRenderer, taa::TaaRenderer,
    temporal_image,
};
use crate::scene::{
    AddMeshOptions, BindlessImageHandle, DEFAULT_VERTEX_BUFFER_CAPACITY, GpuScene,
    InstanceDynamicParameters, InstanceId, MeshData, MeshId, TextureData,
};
use crate::settings::{RenderMode, RendererSettings, ShadingMode};
use crate::shared::camera::CameraMatrices;
use crate::shared::constants::{IRCACHE_CASCADE_COUNT, bindless};
use crate::shared::frame_constants::{FrameConstants, IrcacheCascadeConstants};
use crate::shared::view_constants::ViewConstants;
use glam::{Affine3A, Vec2};
use kajiya_backend::{
    Device, Format, Image, ImageDesc, ImageUsage, dynamic_constants::DynamicConstants,
};
use kajiya_rg::{FrameConstantsLayout, Handle, TemporalRenderGraph, imageops};
use std::sync::Arc;

/// Jitter the camera for temporal anti-aliasing.
const USE_TAA_JITTER: bool = true;

/// Frame time assumed by the exposure adaptation until a frame reports one.
const DEFAULT_DELTA_TIME: f32 = 1.0 / 60.0;

/// Options fixed when the renderer is created.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorldRendererOptions {
    /// Use hardware ray tracing when the device supports it (BLAS per mesh,
    /// TLAS rebuilt every frame). `false` forces the non-ray-traced path
    /// and creates no acceleration structures.
    pub allow_ray_tracing: bool,
    /// Bytes reserved for the packed meshes.
    pub vertex_buffer_capacity: usize,
}

impl Default for WorldRendererOptions {
    fn default() -> Self {
        Self {
            allow_ray_tracing: true,
            vertex_buffer_capacity: DEFAULT_VERTEX_BUFFER_CAPACITY,
        }
    }
}

/// The world renderer. See the module docs for the frame flow.
pub struct WorldRenderer {
    device: Arc<Device>,
    settings: RendererSettings,
    scene: GpuScene,
    image_luts: Vec<ImageLut>,

    render_extent: [u32; 2],
    temporal_upscale_extent: [u32; 2],
    frame_idx: u32,
    prev_camera_matrices: Option<CameraMatrices>,
    supersample_offsets: Vec<Vec2>,
    delta_time_seconds: f32,

    post: PostProcessRenderer,
    ssgi: SsgiRenderer,
    taa: TaaRenderer,
    ibl: IblRenderer,
    ircache: IrcacheRenderer,
    shadow_denoise: ShadowDenoiseRenderer,
    rtdgi: RtdgiRenderer,
    rtr: RtrRenderer,
    lighting: LightingRenderer,

    dynamic_exposure: DynamicExposureState,
    /// One per render mode.
    exposure_state: [ExposureState; 2],
    reset_reference_accumulation: bool,
}

impl WorldRenderer {
    /// A renderer drawing at `render_extent` and temporally upscaling to
    /// `temporal_upscale_extent`, with the default options.
    pub fn new(
        render_extent: [u32; 2],
        temporal_upscale_extent: [u32; 2],
        device: &Arc<Device>,
    ) -> Result<Self, RendererError> {
        Self::new_with_options(
            render_extent,
            temporal_upscale_extent,
            device,
            WorldRendererOptions::default(),
        )
    }

    pub fn new_with_options(
        render_extent: [u32; 2],
        temporal_upscale_extent: [u32; 2],
        device: &Arc<Device>,
        options: WorldRendererOptions,
    ) -> Result<Self, RendererError> {
        let ray_tracing = options.allow_ray_tracing && device.ray_tracing_enabled();
        let mut scene = GpuScene::new(device, options.vertex_buffer_capacity, ray_tracing)?;

        // The fixed bindless slots, in the order of
        // `crate::shared::constants::bindless`.
        let mut image_luts = Vec::new();
        let brdf_fg = ImageLut::new(device, Box::new(BrdfFgLutComputer))?;
        let handle = scene.add_image(brdf_fg.backing_image())?;
        debug_assert_eq!(handle, BindlessImageHandle(bindless::LUT_BRDF_FG));
        image_luts.push(brdf_fg);

        let handle = scene.add_texture(&TextureData::rgba8(
            BLUE_NOISE_EXTENT,
            Format::R8G8B8A8Unorm,
            BLUE_NOISE_256_LDR_RGBA_0.to_vec(),
        ))?;
        debug_assert_eq!(
            handle,
            BindlessImageHandle(bindless::LUT_BLUE_NOISE_256_LDR_RGBA_0)
        );

        let bezold_brucke = ImageLut::new(device, Box::new(BezoldBruckeLutComputer))?;
        let handle = scene.add_image(bezold_brucke.backing_image())?;
        debug_assert_eq!(handle, BindlessImageHandle(bindless::LUT_BEZOLD_BRUCKE));
        image_luts.push(bezold_brucke);

        scene.add_default_textures()?;

        Ok(Self {
            device: device.clone(),
            settings: RendererSettings::default(),
            scene,
            image_luts,
            render_extent,
            temporal_upscale_extent,
            frame_idx: 0,
            prev_camera_matrices: None,
            supersample_offsets: supersample_offsets(),
            delta_time_seconds: DEFAULT_DELTA_TIME,
            post: PostProcessRenderer::new(device)?,
            ssgi: SsgiRenderer::default(),
            taa: TaaRenderer::new(),
            ibl: IblRenderer::default(),
            ircache: IrcacheRenderer::default(),
            shadow_denoise: ShadowDenoiseRenderer::default(),
            rtdgi: RtdgiRenderer::default(),
            rtr: RtrRenderer::new(device)?,
            lighting: LightingRenderer::default(),
            dynamic_exposure: DynamicExposureState::default(),
            exposure_state: Default::default(),
            reset_reference_accumulation: false,
        })
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    pub fn settings(&self) -> &RendererSettings {
        &self.settings
    }

    pub fn settings_mut(&mut self) -> &mut RendererSettings {
        &mut self.settings
    }

    pub fn set_settings(&mut self, settings: RendererSettings) {
        self.settings = settings;
    }

    /// The internal resolution given at creation (frames may render at
    /// another one through [`WorldFrameDesc::render_extent`]).
    pub fn render_extent(&self) -> [u32; 2] {
        self.render_extent
    }

    /// The resolution TAA resolves to, and the size of the output image.
    pub fn temporal_upscale_extent(&self) -> [u32; 2] {
        self.temporal_upscale_extent
    }

    /// Changes the render and output (temporal upscale) resolutions, e.g.
    /// when the view is resized. The temporal history no longer matches, so
    /// the caller must also drop the render graph's temporal resources
    /// (`Renderer::reset_temporal_resources`) before the next frame; the
    /// frame index and the previous camera restart too.
    pub fn set_output_extent(
        &mut self,
        render_extent: [u32; 2],
        temporal_upscale_extent: [u32; 2],
    ) {
        self.render_extent = render_extent;
        self.temporal_upscale_extent = temporal_upscale_extent;
        self.frame_idx = 0;
        self.prev_camera_matrices = None;
    }

    /// Whether this renderer uses hardware ray tracing (device support and
    /// [`WorldRendererOptions::allow_ray_tracing`]).
    pub fn ray_tracing_enabled(&self) -> bool {
        self.scene.ray_tracing_enabled()
    }

    /// Whether the frame uses the ray-traced passes (see
    /// [`passes::rt`](super::passes::rt)).
    pub fn ray_traced_passes_active(&self) -> bool {
        self.ray_tracing_enabled() && RAY_TRACED_PASSES_AVAILABLE
    }

    /// The shading mode the lighting runs with: without the ray-traced
    /// passes, the default mode falls back to RTX-off (as kajiya's default)
    /// and so does the irradiance cache view, which needs the cache.
    pub fn effective_shading_mode(&self) -> ShadingMode {
        match self.settings.debug.shading_mode {
            ShadingMode::Default | ShadingMode::Ircache if !self.ray_traced_passes_active() => {
                ShadingMode::RtxOff
            }
            mode => mode,
        }
    }

    pub fn scene(&self) -> &GpuScene {
        &self.scene
    }

    pub fn scene_mut(&mut self) -> &mut GpuScene {
        &mut self.scene
    }

    pub fn ibl_mut(&mut self) -> &mut IblRenderer {
        &mut self.ibl
    }

    pub fn add_mesh(
        &mut self,
        mesh: &MeshData,
        options: AddMeshOptions,
    ) -> Result<MeshId, RendererError> {
        self.scene.add_mesh(mesh, options)
    }

    pub fn add_instance(
        &mut self,
        mesh: MeshId,
        transform: Affine3A,
    ) -> Result<InstanceId, RendererError> {
        self.scene.add_instance(mesh, transform)
    }

    pub fn remove_instance(&mut self, instance: InstanceId) -> Result<(), RendererError> {
        self.scene.remove_instance(instance)
    }

    pub fn set_instance_transform(
        &mut self,
        instance: InstanceId,
        transform: Affine3A,
    ) -> Result<(), RendererError> {
        self.scene.set_instance_transform(instance, transform)
    }

    pub fn instance_dynamic_parameters_mut(
        &mut self,
        instance: InstanceId,
    ) -> Result<&mut InstanceDynamicParameters, RendererError> {
        self.scene.instance_dynamic_parameters_mut(instance)
    }

    /// Adds an image (in the shader-read state) to the bindless textures,
    /// for materials to reference with `TextureRef::Image`.
    pub fn add_image(&mut self, image: Arc<Image>) -> Result<BindlessImageHandle, RendererError> {
        self.scene.add_image(image)
    }

    /// Uploads a texture and adds it to the bindless textures.
    pub fn add_texture(
        &mut self,
        texture: &TextureData,
    ) -> Result<BindlessImageHandle, RendererError> {
        self.scene.add_texture(texture)
    }

    /// Restarts the reference path tracer's accumulation next frame.
    pub fn reset_reference_accumulation(&mut self) {
        self.reset_reference_accumulation = true;
    }

    /// Restarts the TAA jitter sequence and the frame index.
    pub fn reset_frame_idx(&mut self) {
        self.frame_idx = 0;
    }

    pub fn frame_idx(&self) -> u32 {
        self.frame_idx
    }

    /// The exposure of the current render mode.
    pub fn exposure_state(&self) -> ExposureState {
        self.exposure_state[self.settings.render_mode as usize]
    }

    fn update_pre_exposure(&mut self) {
        let exposure = self.settings.exposure;
        self.dynamic_exposure.update(
            &exposure.dynamic_exposure,
            -self.post.image_log2_lum,
            self.delta_time_seconds,
        );
        let ev_mult = (exposure.ev_shift
            + self
                .dynamic_exposure
                .ev_smoothed(&exposure.dynamic_exposure))
        .exp2();
        let render_mode = self.settings.render_mode;
        self.exposure_state[render_mode as usize].update(render_mode, ev_mult);
    }

    /// Records the frame into `rg` and returns the post-processed image
    /// (B10G11R11, display-referred, at the temporal upscale extent). Write
    /// it to the screen with [`passes::output::final_blit`](super::passes::output::final_blit) or
    /// export it.
    ///
    /// Call [`WorldRenderer::prepare_frame_constants`] for the same frame
    /// when the graph is drawn, then [`WorldRenderer::retire_frame`].
    pub fn prepare_render_graph(
        &mut self,
        rg: &mut TemporalRenderGraph,
        frame_desc: &WorldFrameDesc,
    ) -> Result<Handle<Image>, RendererError> {
        self.update_pre_exposure();
        self.scene.register_bindless_layout(rg);

        for image_lut in &mut self.image_luts {
            image_lut.compute_if_needed(rg);
        }

        match self.settings.render_mode {
            RenderMode::Standard => {
                self.taa.current_supersample_offset = if USE_TAA_JITTER {
                    self.supersample_offsets
                        [self.frame_idx as usize % self.supersample_offsets.len()]
                } else {
                    Vec2::ZERO
                };
                self.prepare_render_graph_standard(rg, frame_desc)
            }
            RenderMode::Reference => {
                self.taa.current_supersample_offset = Vec2::ZERO;
                self.prepare_render_graph_reference(rg, frame_desc)
            }
        }
    }

    fn post_params(&self) -> PostParams {
        PostParams {
            post_exposure_mult: self.exposure_state().post_mult,
            contrast: self.settings.exposure.contrast,
            histogram_clipping: self.settings.exposure.dynamic_exposure.histogram_clipping,
        }
    }

    fn prepare_render_graph_standard(
        &mut self,
        rg: &mut TemporalRenderGraph,
        frame_desc: &WorldFrameDesc,
    ) -> Result<Handle<Image>, RendererError> {
        let render_extent = frame_desc.render_extent;
        let bindless_descriptor_set = self.scene.bindless_descriptor_set();

        let tlas = if self.ray_traced_passes_active() {
            self.scene.prepare_top_level_acceleration(rg)
        } else {
            None
        };

        let mut accum_img = temporal_image(
            rg,
            "root.accum",
            ImageDesc::new_2d(Format::R16G16B16A16Sfloat, render_extent)
                .usage(ImageUsage::SAMPLED | ImageUsage::STORAGE),
        )?;

        let sky_cube = match self.ibl.render(rg)? {
            Some(cube) => cube,
            None => sky::render_sky_cube(rg),
        };
        let convolved_sky_cube = sky::convolve_cube(rg, &sky_cube);

        let mut gbuffer_depth = GbufferDepth::new(
            rg.create(ImageDesc::new_2d(GEOMETRIC_NORMAL_FORMAT, render_extent)),
            rg.create(ImageDesc::new_2d(GBUFFER_FORMAT, render_extent)),
            rg.create(ImageDesc::new_2d(DEPTH_FORMAT, render_extent)),
        );
        let mut velocity_img = rg.create(ImageDesc::new_2d(VELOCITY_FORMAT, render_extent));
        raster_meshes(
            rg,
            &mut gbuffer_depth,
            &mut velocity_img,
            self.scene.raster_data(),
        );

        let reprojection_map = calculate_reprojection_map(rg, &gbuffer_depth, &velocity_img)?;

        let ssao = self
            .ssgi
            .render(rg, &mut gbuffer_depth, &reprojection_map, &accum_img)?;
        // The ray-traced passes read the half-resolution G-buffer.
        gbuffer_depth.half_res(rg);

        // The ray-traced families, in kajiya's order (`passes::rt`).
        let mut ircache_state = match tlas.as_ref() {
            Some(_) => self.ircache.prepare(rg)?,
            None => IrcacheRenderState::dummy(rg),
        };

        // Like kajiya, the world radiance cache is only traced for its
        // debug views.
        let wrc = match tlas.as_ref() {
            Some(tlas) if self.settings.debug.show_wrc || self.settings.debug.wrc_see_through => {
                rt::wrc::wrc_trace(
                    rg,
                    &mut ircache_state,
                    &convolved_sky_cube,
                    bindless_descriptor_set,
                    tlas,
                )
            }
            _ => rt::wrc::allocate_dummy_output(rg),
        };

        let traced_ircache = tlas.as_ref().map(|tlas| {
            ircache_state.trace_irradiance(
                rg,
                &convolved_sky_cube,
                bindless_descriptor_set,
                tlas,
                &wrc,
            )
        });

        let sun_shadow_mask = match tlas.as_ref() {
            Some(tlas) => rt::shadows::trace_sun_shadow_mask(
                rg,
                &gbuffer_depth,
                tlas,
                bindless_descriptor_set,
            ),
            None => rt::fallback_sun_shadow_mask(rg, &gbuffer_depth),
        };

        let reprojected_rtdgi = match tlas {
            Some(_) => Some(self.rtdgi.reproject(rg, &reprojection_map)?),
            None => None,
        };

        let sun_shadow_mask = if tlas.is_some() && self.settings.sun.size_multiplier > 0.0 {
            self.shadow_denoise
                .render(rg, &gbuffer_depth, &sun_shadow_mask, &reprojection_map)?
        } else {
            sun_shadow_mask
        };

        if let Some(traced_ircache) = traced_ircache {
            ircache_state.sum_up_irradiance_for_sampling(rg, traced_ircache);
        }

        let (rtdgi, rtr) = match (tlas.as_ref(), reprojected_rtdgi) {
            (Some(tlas), Some(reprojected_rtdgi)) => {
                self.rtdgi.spatial_reuse_pass_count = self.settings.gi.rtdgi_spatial_reuse_passes;
                self.rtdgi.use_raytraced_reservoir_visibility =
                    self.settings.gi.use_raytraced_reservoir_visibility;
                let rtdgi = self.rtdgi.render(
                    rg,
                    reprojected_rtdgi,
                    &gbuffer_depth,
                    &reprojection_map,
                    &convolved_sky_cube,
                    bindless_descriptor_set,
                    &mut ircache_state,
                    &wrc,
                    tlas,
                    &ssao,
                )?;

                self.rtr.reuse_rtdgi_rays = self.settings.reflections.reuse_rtdgi_rays;
                let mut traced_rtr = self.rtr.trace(
                    rg,
                    &gbuffer_depth,
                    &reprojection_map,
                    &sky_cube,
                    bindless_descriptor_set,
                    tlas,
                    &rtdgi.screen_irradiance_tex,
                    rtdgi.candidates,
                    &mut ircache_state,
                    &wrc,
                )?;

                if self.scene.any_triangle_lights() {
                    // Into the reflections, so both are filtered together.
                    self.lighting.render_specular(
                        &mut traced_rtr.resolved_tex,
                        rg,
                        &gbuffer_depth,
                        bindless_descriptor_set,
                        tlas,
                    );
                }

                let rtr = traced_rtr.filter_temporal(rg, &gbuffer_depth, &reprojection_map);
                (rtdgi.screen_irradiance_tex, rtr)
            }
            _ => (
                rt::fallback_diffuse_gi(rg, &gbuffer_depth),
                rt::fallback_reflections(rg, &gbuffer_depth),
            ),
        };

        let mut debug_out_tex = rg.create(ImageDesc::new_2d(
            Format::R16G16B16A16Sfloat,
            gbuffer_depth.gbuffer.desc().extent_2d(),
        ));

        light_gbuffer(
            rg,
            &gbuffer_depth,
            LightGbufferInputs {
                shadow_mask: &sun_shadow_mask,
                rtr: &rtr,
                rtdgi: &rtdgi,
                sky_cube: &sky_cube,
                convolved_sky_cube: &convolved_sky_cube,
                ssao: &ssao,
                wrc: &wrc,
            },
            &mut ircache_state,
            &mut accum_img,
            &mut debug_out_tex,
            bindless_descriptor_set,
            LightGbufferOptions {
                debug_shading_mode: self.effective_shading_mode().shader_value(),
                debug_show_wrc: self.settings.debug.show_wrc && tlas.is_some(),
                sky_ambient_fallback: self.settings.gi.sky_ambient_fallback
                    && !self.ray_traced_passes_active(),
            },
        );

        let anti_aliased = self
            .taa
            .render(
                rg,
                &debug_out_tex,
                &reprojection_map,
                &gbuffer_depth.depth,
                self.temporal_upscale_extent,
            )?
            .this_frame_out;

        let mut final_post_input = if self.settings.motion_blur {
            motion_blur(rg, &anti_aliased, &gbuffer_depth.depth, &reprojection_map)
        } else {
            anti_aliased
        };

        if let Some(tlas) = tlas.as_ref()
            && self.settings.debug.wrc_see_through
        {
            wrc.see_through(
                rg,
                &convolved_sky_cube,
                &mut ircache_state,
                bindless_descriptor_set,
                tlas,
                &mut final_post_input,
            );
        }

        let params = self.post_params();
        Ok(self
            .post
            .render(rg, &final_post_input, bindless_descriptor_set, params))
    }

    fn prepare_render_graph_reference(
        &mut self,
        rg: &mut TemporalRenderGraph,
        frame_desc: &WorldFrameDesc,
    ) -> Result<Handle<Image>, RendererError> {
        // `temporal_image` clears it when created.
        let mut accum_img = temporal_image(
            rg,
            "refpt.accum",
            ImageDesc::new_2d(Format::R32G32B32A32Sfloat, frame_desc.render_extent)
                .usage(ImageUsage::SAMPLED | ImageUsage::STORAGE),
        )?;

        if self.reset_reference_accumulation {
            self.reset_reference_accumulation = false;
            imageops::clear_color(rg, &mut accum_img, [0.0; 4]);
        }

        let bindless_descriptor_set = self.scene.bindless_descriptor_set();
        if self.ray_traced_passes_active()
            && let Some(tlas) = self.scene.prepare_top_level_acceleration(rg)
        {
            rt::reference::reference_path_trace(rg, &mut accum_img, bindless_descriptor_set, &tlas);
        }

        let params = self.post_params();
        Ok(self
            .post
            .render(rg, &accum_img, bindless_descriptor_set, params))
    }

    /// Writes the frame constants, the per-instance parameters and the
    /// triangle lights into `dynamic_constants`; returns their offsets for
    /// `Renderer::draw_frame`.
    pub fn prepare_frame_constants(
        &mut self,
        dynamic_constants: &mut DynamicConstants,
        frame_desc: &WorldFrameDesc,
        delta_time_seconds: f32,
    ) -> FrameConstantsLayout {
        self.delta_time_seconds = delta_time_seconds;

        let mut view_constants = ViewConstants::builder(
            frame_desc.camera_matrices,
            self.prev_camera_matrices
                .unwrap_or(frame_desc.camera_matrices),
            frame_desc.render_extent,
        )
        .build();
        view_constants.set_pixel_offset(
            self.taa.current_supersample_offset,
            frame_desc.render_extent.into(),
        );

        let triangle_lights = self.scene.world_triangle_lights();

        // Initialized for the maximum cascade count, so the layout does not
        // depend on the count in use.
        self.ircache.enable_scroll = self.settings.gi.ircache_scroll;
        self.ircache
            .update_eye_position(view_constants.eye_position());
        let ircache_cascades: [IrcacheCascadeConstants; IRCACHE_CASCADE_COUNT] =
            self.ircache.constants();

        let real_sun_angular_radius = 0.53f32.to_radians() * 0.5;
        let exposure_state = self.exposure_state();
        let sun = self.settings.sun;

        let globals_offset = dynamic_constants.push(&FrameConstants {
            view_constants,
            sun_direction: frame_desc.sun_direction.normalize().extend(0.0),
            frame_index: self.frame_idx,
            delta_time_seconds,
            sun_angular_radius_cos: (sun.size_multiplier * real_sun_angular_radius).cos(),
            triangle_light_count: triangle_lights.len() as u32,
            sun_color_multiplier: sun.color_multiplier.extend(0.0),
            sky_ambient: self.settings.sky_ambient.extend(0.0),
            pre_exposure: exposure_state.pre_mult,
            pre_exposure_prev: exposure_state.pre_mult_prev,
            pre_exposure_delta: exposure_state.pre_mult_delta,
            pad0: 0.0,
            render_overrides: self.settings.overrides.to_gpu(),
            ircache_grid_center: self.ircache.grid_center().extend(1.0),
            ircache_cascades,
        });

        let instance_dynamic_parameters_offset =
            dynamic_constants.push_from_iter(self.scene.instance_dynamic_constants().into_iter());
        let triangle_lights_offset = dynamic_constants.push_from_iter(triangle_lights.into_iter());

        self.prev_camera_matrices = Some(frame_desc.camera_matrices);

        FrameConstantsLayout {
            globals_offset,
            instance_dynamic_parameters_offset,
            triangle_lights_offset,
        }
    }

    /// Ends the frame: advances the frame index and keeps this frame's
    /// instance transforms as the previous ones.
    pub fn retire_frame(&mut self) {
        self.frame_idx = self.frame_idx.wrapping_add(1);
        self.scene.store_prev_transforms();
    }
}
