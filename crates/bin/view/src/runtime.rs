use crate::camera::CameraRig;
use crate::keymap::KeymapConfig;
use crate::opt::Opt;
use crate::persisted::{
    MeshSource, PersistedState, SceneElement, SceneElementTransform, ShouldResetPathTracer as _,
};
use crate::scene::SceneDesc;
use crate::sequence::{CameraPlaybackSequence, MemOption, SequenceValue};
use anyhow::Context;
use kajiya::{AddMeshOptions, MeshId, WorldRenderer};
use kajiya_simple::*;
use log::{info, warn};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

pub const MAX_FPS_LIMIT: u32 = 256;

/// Scene files refer to bundled meshes as `/meshes/...`.
const MESHES_PREFIX: &str = "/meshes/";
const MESHES_DIR: &str = "assets/meshes";

pub struct RuntimeState {
    pub camera: CameraRig,
    pub mouse: MouseState,
    pub keyboard: KeyboardState,
    pub keymap_config: KeymapConfig,
    pub movement_map: KeyboardMap,

    pub show_gui: bool,
    pub sun_direction_interp: Vec3,
    pub left_click_edit_mode: LeftClickEditMode,

    pub max_fps: u32,
    pub grab_cursor_pos: winit::dpi::PhysicalPosition<f64>,

    pub reset_path_tracer: bool,

    pub active_camera_key: Option<usize>,
    sequence_playback_state: SequencePlaybackState,
    pub sequence_playback_speed: f32,

    known_meshes: HashMap<PathBuf, MeshId>,
}

enum SequencePlaybackState {
    NotPlaying,
    Playing {
        t: f32,
        sequence: CameraPlaybackSequence,
    },
}

impl RuntimeState {
    pub fn new(
        persisted: &mut PersistedState,
        world_renderer: &mut WorldRenderer,
        opt: &Opt,
    ) -> Self {
        let camera = CameraRig::new(persisted.camera.position, persisted.camera.rotation);

        let keymap_config = KeymapConfig::load(&opt.keymap).unwrap_or_else(|err| {
            warn!("Failed to load keymap: {err:#}");
            info!("Using default keymap");
            KeymapConfig::default()
        });

        let sun_direction_interp = persisted.light.sun.controller.towards_sun();

        let mut res = Self {
            camera,
            mouse: Default::default(),
            keyboard: Default::default(),
            keymap_config: keymap_config.clone(),
            movement_map: keymap_config.movement.into(),

            show_gui: false,
            sun_direction_interp,
            left_click_edit_mode: LeftClickEditMode::MoveSun,

            max_fps: MAX_FPS_LIMIT,
            grab_cursor_pos: Default::default(),

            reset_path_tracer: false,

            active_camera_key: None,
            sequence_playback_state: SequencePlaybackState::NotPlaying,
            sequence_playback_speed: 1.0,

            known_meshes: Default::default(),
        };

        // Load meshes that the persisted scene was referring to
        persisted.scene.elements.retain_mut(|elem| {
            let instance = res
                .load_mesh(world_renderer, &elem.source)
                .and_then(|mesh| {
                    Ok(world_renderer.add_instance(mesh, elem.transform.affine_transform())?)
                });
            match instance {
                Ok(instance) => {
                    elem.instance = Some(instance);
                    true
                }
                Err(err) => {
                    log::error!("Failed to load mesh {:?}: {:#}", elem.source, err);
                    false
                }
            }
        });

        // Load the IBL too
        if let Some(ibl) = persisted.scene.ibl.clone()
            && let Err(err) = load_ibl(world_renderer, &ibl)
        {
            log::error!("{err:#}");
            persisted.scene.ibl = None;
        }

        res
    }

    pub fn clear_scene(
        &mut self,
        persisted: &mut PersistedState,
        world_renderer: &mut WorldRenderer,
    ) {
        for elem in persisted.scene.elements.drain(..) {
            if let Some(instance) = elem.instance {
                let _ = world_renderer.remove_instance(instance);
            }
        }
    }

    pub fn load_scene(
        &mut self,
        persisted: &mut PersistedState,
        world_renderer: &mut WorldRenderer,
        scene_path: impl Into<PathBuf>,
    ) -> anyhow::Result<()> {
        let scene_path = scene_path.into();
        let scene_desc: SceneDesc = ron::de::from_reader(
            File::open(&scene_path)
                .with_context(|| format!("Opening scene file {scene_path:?}"))?,
        )
        .with_context(|| format!("Parsing scene file {scene_path:?}"))?;

        self.clear_scene(persisted, world_renderer);

        for instance in scene_desc.instances {
            let mesh_path = resolve_mesh_path(&scene_path, &instance.mesh);
            let source = MeshSource::File(mesh_path);
            let mesh = self
                .load_mesh(world_renderer, &source)
                .with_context(|| format!("Mesh path: {:?}", instance.mesh))?;

            let transform = SceneElementTransform {
                position: instance.position.into(),
                rotation_euler_degrees: instance.rotation.into(),
                scale: instance.scale.into(),
            };

            let render_instance =
                world_renderer.add_instance(mesh, transform.affine_transform())?;
            persisted.scene.elements.push(SceneElement {
                source,
                instance: Some(render_instance),
                transform,
            });
        }

        Ok(())
    }

    fn update_camera(&mut self, persisted: &mut PersistedState, ctx: &FrameContext) {
        let reference = ctx.world_renderer.settings().render_mode == RenderMode::Reference;
        let smoothness = if reference {
            0.0
        } else {
            persisted.movement.camera_smoothness
        };
        self.camera.position_smoothness = smoothness;
        self.camera.rotation_smoothness = smoothness;

        // When starting camera rotation, hide the mouse cursor, and capture it to the window.
        if (self.mouse.buttons_pressed & mouse_button::RIGHT) != 0 {
            if ctx.window.set_cursor_grab(CursorGrabMode::Locked).is_err() {
                let _ = ctx.window.set_cursor_grab(CursorGrabMode::Confined);
            }
            self.grab_cursor_pos = self.mouse.physical_position;
            ctx.window.set_cursor_visible(false);
        }

        // When ending camera rotation, release the cursor.
        if (self.mouse.buttons_released & mouse_button::RIGHT) != 0 {
            let _ = ctx.window.set_cursor_grab(CursorGrabMode::None);
            ctx.window.set_cursor_visible(true);
        }

        let input = self.movement_map.map(&self.keyboard, ctx.dt_filtered);
        let axis = |name: &str| input.get(name).copied().unwrap_or_default();
        let move_vec = self.camera.final_rotation
            * Vec3::new(axis("move_right"), axis("move_up"), -axis("move_fwd"))
                .clamp_length_max(1.0)
            * 4.0f32.powf(axis("boost"));

        if (self.mouse.buttons_held & mouse_button::RIGHT) != 0 {
            // While we're rotating, the cursor should not move, so that upon revealing it,
            // it will be where we started the rotation motion at.
            let _ = ctx
                .window
                .set_cursor_position(winit::dpi::PhysicalPosition::new(
                    self.grab_cursor_pos.x,
                    self.grab_cursor_pos.y,
                ));

            let sensitivity = 0.1;
            self.camera.rotate_yaw_pitch(
                -sensitivity * self.mouse.delta.x,
                -sensitivity * self.mouse.delta.y,
            );
        }

        self.camera
            .translate(move_vec * ctx.dt_filtered * persisted.movement.camera_speed);

        if let SequencePlaybackState::Playing { t, sequence } = &mut self.sequence_playback_state {
            let smoothness = if *t <= 0.0 {
                0.0
            } else {
                persisted.movement.camera_smoothness
            };
            self.camera.position_smoothness = smoothness;
            self.camera.rotation_smoothness = smoothness;

            if let Some(value) = sequence.sample(t.max(0.0)) {
                self.camera.position = value.camera_position;
                self.camera.look_along(value.camera_direction);
                persisted
                    .light
                    .sun
                    .controller
                    .set_towards_sun(value.towards_sun);

                *t += ctx.dt_filtered * self.sequence_playback_speed;
            } else {
                self.sequence_playback_state = SequencePlaybackState::NotPlaying;
            }
        }

        self.camera.update(ctx.dt_filtered);

        persisted.camera.position = self.camera.final_position;
        persisted.camera.rotation = self.camera.final_rotation;

        if self
            .keyboard
            .was_just_pressed(self.keymap_config.misc.print_camera_transform)
        {
            println!(
                "position: {}, look_at: {}",
                persisted.camera.position,
                persisted.camera.position + persisted.camera.rotation * -Vec3::Z,
            );
        }
    }

    fn update_sun(&mut self, persisted: &mut PersistedState, ctx: &mut FrameContext) {
        if self.mouse.buttons_held & mouse_button::LEFT != 0 {
            let delta_x =
                (self.mouse.delta.x / ctx.render_extent[0] as f32) * std::f32::consts::TAU;
            let delta_y = (self.mouse.delta.y / ctx.render_extent[1] as f32) * std::f32::consts::PI;

            match self.left_click_edit_mode {
                LeftClickEditMode::MoveSun => {
                    let ref_frame = Quat::from_xyzw(
                        0.0,
                        persisted.camera.rotation.y,
                        0.0,
                        persisted.camera.rotation.w,
                    )
                    .normalize();

                    persisted
                        .light
                        .sun
                        .controller
                        .view_space_rotate(&ref_frame, delta_x, delta_y);
                }
            }
        }

        let sun_direction = persisted.light.sun.controller.towards_sun();
        if (sun_direction.dot(self.sun_direction_interp) - 1.0).abs() > 1e-5 {
            self.reset_path_tracer = true;
        }

        let sun_interp_t = if ctx.world_renderer.settings().render_mode == RenderMode::Reference {
            1.0
        } else {
            (-persisted.movement.sun_rotation_smoothness).exp2()
        };

        self.sun_direction_interp =
            Vec3::lerp(self.sun_direction_interp, sun_direction, sun_interp_t).normalize();

        ctx.world_renderer.settings_mut().sun.size_multiplier = persisted.light.sun.size_multiplier;
    }

    fn update_lights(&mut self, persisted: &mut PersistedState, ctx: &mut FrameContext) {
        if self.keyboard.was_just_pressed(
            self.keymap_config
                .rendering
                .switch_to_reference_path_tracing,
        ) {
            let settings = ctx.world_renderer.settings_mut();
            settings.render_mode = match settings.render_mode {
                RenderMode::Standard => RenderMode::Reference,
                RenderMode::Reference => RenderMode::Standard,
            };
        }

        if self
            .keyboard
            .was_just_pressed(self.keymap_config.rendering.light_enable_emissive)
        {
            persisted.light.enable_emissive = !persisted.light.enable_emissive;
        }
    }

    fn update_objects(&mut self, persisted: &mut PersistedState, ctx: &mut FrameContext) {
        let emissive_toggle_mult = if persisted.light.enable_emissive {
            1.0
        } else {
            0.0
        };

        for elem in persisted.scene.elements.iter() {
            let Some(instance) = elem.instance else {
                continue;
            };
            if let Ok(params) = ctx.world_renderer.instance_dynamic_parameters_mut(instance) {
                params.emissive_multiplier =
                    persisted.light.emissive_multiplier * emissive_toggle_mult;
            }
            let _ = ctx
                .world_renderer
                .set_instance_transform(instance, elem.transform.affine_transform());
        }
    }

    pub fn frame(
        &mut self,
        mut ctx: FrameContext,
        persisted: &mut PersistedState,
    ) -> WorldFrameDesc {
        // Limit framerate. Not particularly precise.
        if self.max_fps != MAX_FPS_LIMIT {
            std::thread::sleep(std::time::Duration::from_micros(
                1_000_000 / self.max_fps as u64,
            ));
        }

        self.keyboard.update(ctx.events);
        self.mouse.update(ctx.events);

        self.handle_file_drop_events(persisted, ctx.world_renderer, ctx.events);

        let orig_persisted_state = persisted.clone();
        let orig_overrides = ctx.world_renderer.settings().overrides;

        self.do_gui(persisted, &mut ctx);
        self.update_lights(persisted, &mut ctx);
        self.update_objects(persisted, &mut ctx);
        self.update_sun(persisted, &mut ctx);
        self.update_camera(persisted, &ctx);

        if self
            .keyboard
            .was_just_pressed(self.keymap_config.sequencer.add_keyframe)
            || (self.mouse.buttons_pressed & mouse_button::MIDDLE) != 0
        {
            self.add_sequence_keyframe(persisted);
        }

        if self
            .keyboard
            .was_just_pressed(self.keymap_config.sequencer.play)
        {
            match self.sequence_playback_state {
                SequencePlaybackState::NotPlaying => {
                    self.play_sequence(persisted);
                }
                SequencePlaybackState::Playing { .. } => {
                    self.stop_sequence();
                }
            };
        }

        {
            let exposure = &mut ctx.world_renderer.settings_mut().exposure;
            exposure.ev_shift = persisted.exposure.ev_shift;
            exposure.contrast = persisted.exposure.contrast;
            exposure.dynamic_exposure.enabled = persisted.exposure.use_dynamic_adaptation;
            exposure.dynamic_exposure.speed_log2 = persisted.exposure.dynamic_adaptation_speed;
            exposure.dynamic_exposure.histogram_clipping.low =
                persisted.exposure.dynamic_adaptation_low_clip;
            exposure.dynamic_exposure.histogram_clipping.high =
                persisted.exposure.dynamic_adaptation_high_clip;
        }

        if persisted.should_reset_path_tracer(&orig_persisted_state)
            || ctx.world_renderer.settings().overrides != orig_overrides
        {
            self.reset_path_tracer = true;
        }

        // Reset accumulation of the path tracer whenever the camera moves
        if (self.reset_path_tracer
            || self
                .keyboard
                .was_just_pressed(self.keymap_config.rendering.reset_path_tracer))
            && ctx.world_renderer.settings().render_mode == RenderMode::Reference
        {
            ctx.world_renderer.reset_reference_accumulation();
            self.reset_path_tracer = false;
        }

        let lens = CameraLens {
            aspect_ratio: ctx.aspect_ratio(),
            vertical_fov: persisted.camera.vertical_fov,
            ..Default::default()
        };

        WorldFrameDesc {
            camera_matrices: (self.camera.final_position, self.camera.final_rotation)
                .through(&lens),
            render_extent: ctx.render_extent,
            sun_direction: self.sun_direction_interp,
        }
    }

    pub fn is_sequence_playing(&self) -> bool {
        matches!(
            &self.sequence_playback_state,
            SequencePlaybackState::Playing { .. }
        )
    }

    pub fn stop_sequence(&mut self) {
        self.sequence_playback_state = SequencePlaybackState::NotPlaying;
    }

    pub fn play_sequence(&mut self, persisted: &mut PersistedState) {
        // Allow some time at the start of the playback before the camera starts moving
        const PLAYBACK_WARMUP_DURATION: f32 = 0.5;

        let t = self
            .active_camera_key
            .and_then(|i| Some(persisted.sequence.get_item(i)?.t))
            .unwrap_or(-PLAYBACK_WARMUP_DURATION);

        self.sequence_playback_state = SequencePlaybackState::Playing {
            t,
            sequence: persisted.sequence.to_playback(),
        };
    }

    pub fn add_sequence_keyframe(&mut self, persisted: &mut PersistedState) {
        persisted.sequence.add_keyframe(
            self.active_camera_key,
            SequenceValue {
                camera_position: MemOption::new(persisted.camera.position),
                camera_direction: MemOption::new(persisted.camera.rotation * -Vec3::Z),
                towards_sun: MemOption::new(persisted.light.sun.controller.towards_sun()),
            },
        );

        if let Some(idx) = &mut self.active_camera_key {
            *idx += 1;
        }
    }

    pub fn jump_to_sequence_key(&mut self, persisted: &mut PersistedState, idx: usize) {
        let Some(exact_item) = persisted.sequence.get_item(idx).cloned() else {
            return;
        };

        if let Some(value) = persisted.sequence.to_playback().sample(exact_item.t) {
            self.camera.position = exact_item
                .value
                .camera_position
                .unwrap_or(value.camera_position);
            self.camera.look_along(
                exact_item
                    .value
                    .camera_direction
                    .unwrap_or(value.camera_direction),
            );
            self.camera.update(1e10);

            persisted
                .light
                .sun
                .controller
                .set_towards_sun(exact_item.value.towards_sun.unwrap_or(value.towards_sun));
        }

        self.active_camera_key = Some(idx);
        self.sequence_playback_state = SequencePlaybackState::NotPlaying;
    }

    pub fn replace_camera_sequence_key(&mut self, persisted: &mut PersistedState, idx: usize) {
        let position = persisted.camera.position;
        let direction = persisted.camera.rotation * -Vec3::Z;
        let towards_sun = persisted.light.sun.controller.towards_sun();
        persisted.sequence.each_key(|i, item| {
            if idx != i {
                return;
            }

            item.value.camera_position = MemOption::new(position);
            item.value.camera_direction = MemOption::new(direction);
            item.value.towards_sun = MemOption::new(towards_sun);
        })
    }

    pub fn delete_camera_sequence_key(&mut self, persisted: &mut PersistedState, idx: usize) {
        persisted.sequence.delete_key(idx);
        self.active_camera_key = None;
    }

    pub(crate) fn load_mesh(
        &mut self,
        world_renderer: &mut WorldRenderer,
        source: &MeshSource,
    ) -> anyhow::Result<MeshId> {
        let MeshSource::File(path) = source;
        let key = path.canonicalize().unwrap_or_else(|_| path.clone());
        if let Some(&mesh) = self.known_meshes.get(&key) {
            return Ok(mesh);
        }

        log::info!("Loading a mesh from {path:?}");
        let mesh_data = kajiya_asset::load_gltf(path, 1.0)?;
        let mesh = world_renderer.add_mesh(&mesh_data, AddMeshOptions::new())?;
        self.known_meshes.insert(key, mesh);
        Ok(mesh)
    }

    pub(crate) fn add_mesh_instance(
        &mut self,
        persisted: &mut PersistedState,
        world_renderer: &mut WorldRenderer,
        source: MeshSource,
        transform: SceneElementTransform,
    ) -> anyhow::Result<()> {
        let mesh = self.load_mesh(world_renderer, &source)?;
        let inst = world_renderer.add_instance(mesh, transform.affine_transform())?;

        persisted.scene.elements.push(SceneElement {
            source,
            instance: Some(inst),
            transform,
        });

        Ok(())
    }

    fn handle_file_drop_events(
        &mut self,
        persisted: &mut PersistedState,
        world_renderer: &mut WorldRenderer,
        events: &[InputEvent],
    ) {
        for event in events {
            let InputEvent::Window(WindowEvent::DroppedFile(path)) = event else {
                continue;
            };

            let extension = path
                .extension()
                .map_or(String::new(), |ext| ext.to_string_lossy().to_lowercase());

            match extension.as_str() {
                "hdr" | "exr" => match load_ibl(world_renderer, path) {
                    Ok(()) => persisted.scene.ibl = Some(path.clone()),
                    Err(err) => log::error!("{err:#}"),
                },
                "ron" => {
                    if let Err(err) = self.load_scene(persisted, world_renderer, path) {
                        log::error!("Failed to load scene: {err:#}");
                    }
                }
                "gltf" | "glb" => {
                    if let Err(err) = self.add_mesh_instance(
                        persisted,
                        world_renderer,
                        MeshSource::File(path.clone()),
                        SceneElementTransform::IDENTITY,
                    ) {
                        log::error!("{err:#}");
                    }
                }
                _ => {}
            }
        }
    }
}

/// Loads an equirectangular `.hdr` / `.exr` as the image-based light.
pub fn load_ibl(world_renderer: &mut WorldRenderer, path: &Path) -> anyhow::Result<()> {
    let image = kajiya_asset::load_ibl(path)?;
    world_renderer.ibl_mut().set_image(image)?;
    Ok(())
}

/// The file a scene's mesh path refers to.
fn resolve_mesh_path(scene_path: &Path, mesh: &str) -> PathBuf {
    if let Some(rest) = mesh.strip_prefix(MESHES_PREFIX) {
        return Path::new(MESHES_DIR).join(rest);
    }
    let path = Path::new(mesh);
    if path.is_absolute() {
        path.to_owned()
    } else {
        scene_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(path)
    }
}

#[derive(PartialEq, Eq)]
pub enum LeftClickEditMode {
    MoveSun,
}
