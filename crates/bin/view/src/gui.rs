use crate::persisted::PersistedState;
use crate::runtime::{MAX_FPS_LIMIT, RuntimeState};
use kajiya_simple::egui::{self, CollapsingHeader, ComboBox, DragValue, Slider};
use kajiya_simple::*;

impl RuntimeState {
    pub fn do_gui(&mut self, persisted: &mut PersistedState, ctx: &mut FrameContext) {
        if self.keyboard.was_just_pressed(self.keymap_config.ui.toggle) {
            self.show_gui = !self.show_gui;
        }

        if !self.show_gui {
            return;
        }

        let egui_ctx = ctx.egui;
        let dt_filtered = ctx.dt_filtered;
        let world_renderer = &mut *ctx.world_renderer;
        let ray_tracing = world_renderer.ray_traced_passes_active();

        egui::Window::new("kajiya")
            .default_width(360.0)
            .vscroll(true)
            .show(egui_ctx, |ui| {
                ui.label(format!("CPU frame time: {:.3}ms", dt_filtered * 1000.0));
                if !ray_tracing {
                    ui.label("Ray tracing is not available: RTX off mode.");
                }

                CollapsingHeader::new("Tweaks")
                    .default_open(true)
                    .show(ui, |ui| {
                        let exposure = &mut persisted.exposure;
                        ui.add(Slider::new(&mut exposure.ev_shift, -8.0..=12.0).text("EV shift"));
                        ui.checkbox(&mut exposure.use_dynamic_adaptation, "Use dynamic exposure");
                        ui.add(
                            Slider::new(&mut exposure.dynamic_adaptation_speed, -4.0..=4.0)
                                .text("Adaptation speed"),
                        );
                        ui.add(
                            Slider::new(&mut exposure.dynamic_adaptation_low_clip, 0.0..=1.0)
                                .text("Luminance histogram low clip"),
                        );
                        ui.add(
                            Slider::new(&mut exposure.dynamic_adaptation_high_clip, 0.0..=1.0)
                                .text("Luminance histogram high clip"),
                        );
                        ui.add(Slider::new(&mut exposure.contrast, 1.0..=1.5).text("Contrast"));

                        ui.add(
                            Slider::new(&mut persisted.light.emissive_multiplier, 0.0..=10.0)
                                .text("Emissive multiplier"),
                        );
                        ui.checkbox(&mut persisted.light.enable_emissive, "Enable emissive");
                        ui.add(
                            Slider::new(&mut persisted.movement.camera_speed, 0.0..=10.0)
                                .text("Camera speed"),
                        );
                        ui.add(
                            Slider::new(&mut persisted.movement.camera_smoothness, 0.0..=20.0)
                                .text("Camera smoothness"),
                        );
                        ui.add(
                            Slider::new(
                                &mut persisted.movement.sun_rotation_smoothness,
                                0.0..=20.0,
                            )
                            .text("Sun rotation smoothness"),
                        );
                        ui.add(
                            Slider::new(&mut persisted.camera.vertical_fov, 1.0..=120.0)
                                .text("Field of view"),
                        );
                        ui.add(
                            Slider::new(&mut persisted.light.sun.size_multiplier, 0.0..=10.0)
                                .text("Sun size"),
                        );

                        let settings = world_renderer.settings_mut();
                        ui.checkbox(&mut settings.gi.ircache_scroll, "Scroll irradiance cache");
                        ui.add(
                            Slider::new(&mut settings.gi.rtdgi_spatial_reuse_passes, 1..=3)
                                .text("GI spatial reuse passes"),
                        );
                        ui.checkbox(
                            &mut settings.gi.use_raytraced_reservoir_visibility,
                            "Ray-traced reservoir visibility",
                        );
                        ui.checkbox(
                            &mut settings.reflections.reuse_rtdgi_rays,
                            "Allow diffuse ray reuse for reflections",
                        );
                        ui.checkbox(
                            &mut settings.gi.sky_ambient_fallback,
                            "Sky ambient without ray tracing",
                        );
                    });

                CollapsingHeader::new("Scene")
                    .default_open(true)
                    .show(ui, |ui| {
                        if let Some(ibl) = persisted.scene.ibl.as_ref() {
                            ui.label(format!("IBL: {ibl:?}"));
                            if ui.button("Unload").clicked() {
                                world_renderer.ibl_mut().unload_image();
                                persisted.scene.ibl = None;
                            }
                        } else {
                            ui.label("Drag a sphere-mapped .hdr/.exr to load as IBL");
                        }

                        let mut element_to_remove = None;
                        for (idx, elem) in persisted.scene.elements.iter_mut().enumerate() {
                            ui.add_space(10.0);
                            ui.push_id(idx, |ui| {
                                ui.label(format!("{:?}", elem.source));

                                ui.horizontal(|ui| {
                                    let mut scale = elem.transform.scale.x;
                                    ui.add(
                                        Slider::new(&mut scale, 0.001..=1000.0)
                                            .logarithmic(true)
                                            .text("scale"),
                                    );
                                    if scale != elem.transform.scale.x {
                                        elem.transform.scale = Vec3::splat(scale);
                                    }
                                    if ui.button("Delete").clicked() {
                                        element_to_remove = Some(idx);
                                    }
                                });

                                ui.horizontal(|ui| {
                                    let p = &mut elem.transform.position;
                                    ui.add(DragValue::new(&mut p.x).speed(0.01).prefix("x "));
                                    ui.add(DragValue::new(&mut p.y).speed(0.01).prefix("y "));
                                    ui.add(DragValue::new(&mut p.z).speed(0.01).prefix("z "));
                                });

                                ui.horizontal(|ui| {
                                    let r = &mut elem.transform.rotation_euler_degrees;
                                    ui.add(DragValue::new(&mut r.x).speed(0.1).prefix("rx "));
                                    ui.add(DragValue::new(&mut r.y).speed(0.1).prefix("ry "));
                                    ui.add(DragValue::new(&mut r.z).speed(0.1).prefix("rz "));
                                });
                            });
                        }

                        if let Some(idx) = element_to_remove {
                            let elem = persisted.scene.elements.remove(idx);
                            if let Some(instance) = elem.instance {
                                let _ = world_renderer.remove_instance(instance);
                            }
                        }
                    });

                CollapsingHeader::new("Overrides")
                    .default_open(false)
                    .show(ui, |ui| {
                        let overrides = &mut world_renderer.settings_mut().overrides;
                        ui.checkbox(&mut overrides.face_normals, "Force face normals");
                        ui.checkbox(&mut overrides.no_normal_maps, "No normal maps");
                        ui.checkbox(&mut overrides.flip_normal_map_yz, "Flip normal map YZ");
                        ui.checkbox(&mut overrides.no_metal, "No metal");
                        ui.add(
                            Slider::new(&mut overrides.roughness_scale, 0.0..=4.0)
                                .text("Roughness scale"),
                        );
                    });

                CollapsingHeader::new("Sequence")
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if ui.button("Add key").clicked() {
                                self.add_sequence_keyframe(persisted);
                            }

                            if self.is_sequence_playing() {
                                if ui.button("Stop").clicked() {
                                    self.stop_sequence();
                                }
                            } else if ui.button("Play").clicked() {
                                self.play_sequence(persisted);
                            }

                            ui.add(
                                DragValue::new(&mut self.sequence_playback_speed)
                                    .range(0.0..=4.0)
                                    .speed(0.01)
                                    .prefix("Speed "),
                            );

                            if self.active_camera_key.is_some()
                                && ui.button("Deselect key").clicked()
                            {
                                self.active_camera_key = None;
                            }
                        });

                        enum Cmd {
                            JumpToKey(usize),
                            DeleteKey(usize),
                            ReplaceKey(usize),
                            None,
                        }

                        let mut cmd = Cmd::None;
                        let active_key = self.active_camera_key;

                        persisted.sequence.each_key(|i, item| {
                            ui.horizontal(|ui| {
                                let label = if Some(i) == active_key {
                                    format!("-> {i}:")
                                } else {
                                    format!("{i}:")
                                };

                                if ui.button(label).clicked() {
                                    cmd = Cmd::JumpToKey(i);
                                }

                                ui.add(
                                    DragValue::new(&mut item.duration)
                                        .speed(0.01)
                                        .prefix("duration "),
                                );
                                ui.checkbox(&mut item.value.camera_position.is_some, "Pos");
                                ui.checkbox(&mut item.value.camera_direction.is_some, "Dir");
                                ui.checkbox(&mut item.value.towards_sun.is_some, "Sun");

                                if ui.button("Delete").clicked() {
                                    cmd = Cmd::DeleteKey(i);
                                }
                                if ui.button("Replace").clicked() {
                                    cmd = Cmd::ReplaceKey(i);
                                }
                            });
                        });

                        match cmd {
                            Cmd::JumpToKey(i) => self.jump_to_sequence_key(persisted, i),
                            Cmd::DeleteKey(i) => self.delete_camera_sequence_key(persisted, i),
                            Cmd::ReplaceKey(i) => self.replace_camera_sequence_key(persisted, i),
                            Cmd::None => {}
                        }
                    });

                CollapsingHeader::new("Debug")
                    .default_open(false)
                    .show(ui, |ui| {
                        let debug = &mut world_renderer.settings_mut().debug;
                        ComboBox::from_label("Shading")
                            .selected_text(shading_mode_name(debug.shading_mode))
                            .show_ui(ui, |ui| {
                                for mode in [
                                    ShadingMode::Default,
                                    ShadingMode::NoTextures,
                                    ShadingMode::DiffuseGi,
                                    ShadingMode::Reflections,
                                    ShadingMode::RtxOff,
                                    ShadingMode::Ircache,
                                ] {
                                    ui.selectable_value(
                                        &mut debug.shading_mode,
                                        mode,
                                        shading_mode_name(mode),
                                    );
                                }
                            });
                        ui.checkbox(&mut debug.show_wrc, "Show world radiance cache");

                        ui.add(Slider::new(&mut self.max_fps, 1..=MAX_FPS_LIMIT).text("Max FPS"));
                    });
            });

        // Keep the values the GUI cannot clamp in range.
        let exposure = &mut persisted.exposure;
        exposure.dynamic_adaptation_low_clip = exposure.dynamic_adaptation_low_clip.clamp(0.0, 1.0);
        exposure.dynamic_adaptation_high_clip =
            exposure.dynamic_adaptation_high_clip.clamp(0.0, 1.0);
    }
}

fn shading_mode_name(mode: ShadingMode) -> &'static str {
    match mode {
        ShadingMode::Default => "Default",
        ShadingMode::NoTextures => "No base color",
        ShadingMode::DiffuseGi => "Diffuse GI",
        ShadingMode::Reflections => "Reflections",
        ShadingMode::RtxOff => "RTX OFF",
        ShadingMode::Ircache => "Irradiance cache",
    }
}
