//! Keyboard and mouse state accumulated from window events, and a small
//! key-to-axis mapper for camera movement.

use glam::Vec2;
use std::collections::HashMap;
use winit::dpi::PhysicalPosition;
use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
use winit::keyboard::{KeyCode, PhysicalKey};

/// An input event of the last frame.
#[derive(Clone, Debug)]
pub enum InputEvent {
    Window(WindowEvent),
    Device(DeviceEvent),
}

#[derive(Clone, Debug)]
pub struct KeyState {
    /// Frames the key has been held for; 1 on the frame it was pressed.
    pub ticks: u32,
}

#[derive(Default, Clone, Debug)]
pub struct KeyboardState {
    keys_down: HashMap<KeyCode, KeyState>,
}

impl KeyboardState {
    pub fn is_down(&self, key: KeyCode) -> bool {
        self.get_down(key).is_some()
    }

    pub fn was_just_pressed(&self, key: KeyCode) -> bool {
        self.get_down(key).is_some_and(|s| s.ticks == 1)
    }

    pub fn get_down(&self, key: KeyCode) -> Option<&KeyState> {
        self.keys_down.get(&key)
    }

    /// Applies the events of a frame. Call once per frame.
    pub fn update(&mut self, events: &[InputEvent]) {
        for event in events {
            match event {
                InputEvent::Window(WindowEvent::KeyboardInput { event, .. }) => {
                    if let PhysicalKey::Code(code) = event.physical_key {
                        if event.state == ElementState::Pressed {
                            self.keys_down.entry(code).or_insert(KeyState { ticks: 0 });
                        } else {
                            self.keys_down.remove(&code);
                        }
                    }
                }
                InputEvent::Window(WindowEvent::Focused(false)) => {
                    // Releases are not delivered to an unfocused window.
                    self.keys_down.clear();
                }
                _ => {}
            }
        }

        for ks in self.keys_down.values_mut() {
            ks.ticks += 1;
        }
    }
}

/// Mouse buttons as bits of [`MouseState`]'s masks.
pub mod mouse_button {
    pub const LEFT: u32 = 1 << 0;
    pub const MIDDLE: u32 = 1 << 1;
    pub const RIGHT: u32 = 1 << 2;
}

#[derive(Clone, Copy, Debug)]
pub struct MouseState {
    pub physical_position: PhysicalPosition<f64>,
    /// Raw motion of the last frame, in device units.
    pub delta: Vec2,
    pub buttons_held: u32,
    pub buttons_pressed: u32,
    pub buttons_released: u32,
}

impl Default for MouseState {
    fn default() -> Self {
        Self {
            physical_position: PhysicalPosition { x: 0.0, y: 0.0 },
            delta: Vec2::ZERO,
            buttons_held: 0,
            buttons_pressed: 0,
            buttons_released: 0,
        }
    }
}

impl MouseState {
    /// Applies the events of a frame. Call once per frame.
    pub fn update(&mut self, events: &[InputEvent]) {
        self.buttons_pressed = 0;
        self.buttons_released = 0;
        self.delta = Vec2::ZERO;

        for event in events {
            match event {
                InputEvent::Window(WindowEvent::CursorMoved { position, .. }) => {
                    self.physical_position = *position;
                }
                InputEvent::Window(WindowEvent::MouseInput { state, button, .. }) => {
                    let bit = match button {
                        MouseButton::Left => mouse_button::LEFT,
                        MouseButton::Middle => mouse_button::MIDDLE,
                        MouseButton::Right => mouse_button::RIGHT,
                        _ => continue,
                    };

                    if let ElementState::Pressed = state {
                        self.buttons_held |= bit;
                        self.buttons_pressed |= bit;
                    } else {
                        self.buttons_held &= !bit;
                        self.buttons_released |= bit;
                    }
                }
                InputEvent::Window(WindowEvent::Focused(false)) => {
                    self.buttons_released |= self.buttons_held;
                    self.buttons_held = 0;
                }
                InputEvent::Device(DeviceEvent::MouseMotion { delta }) => {
                    self.delta.x += delta.0 as f32;
                    self.delta.y += delta.1 as f32;
                }
                _ => (),
            }
        }
    }
}

pub type InputAxis = &'static str;

/// Binds a key to an input axis.
pub struct KeyMap {
    axis: InputAxis,
    multiplier: f32,
    activation_time: f32,
}

impl KeyMap {
    pub fn new(axis: InputAxis, multiplier: f32) -> Self {
        Self {
            axis,
            multiplier,
            activation_time: 0.15,
        }
    }

    /// Seconds to ramp from 0 to full activation.
    pub fn activation_time(mut self, value: f32) -> Self {
        self.activation_time = value;
        self
    }
}

struct KeyMapState {
    map: KeyMap,
    activation: f32,
}

/// Maps held keys to smoothly ramping axis values in `[-1, 1]`.
#[derive(Default)]
pub struct KeyboardMap {
    bindings: Vec<(KeyCode, KeyMapState)>,
}

impl KeyboardMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind(mut self, key: KeyCode, map: KeyMap) -> Self {
        self.bindings.push((
            key,
            KeyMapState {
                map,
                activation: 0.0,
            },
        ));
        self
    }

    pub fn map(&mut self, keyboard: &KeyboardState, dt: f32) -> HashMap<InputAxis, f32> {
        let mut result: HashMap<InputAxis, f32> = HashMap::new();

        for (key, s) in &mut self.bindings {
            if s.map.activation_time > 1e-10 {
                let change = if keyboard.is_down(*key) { dt } else { -dt };
                s.activation = (s.activation + change / s.map.activation_time).clamp(0.0, 1.0);
            } else if keyboard.is_down(*key) {
                s.activation = 1.0;
            } else {
                s.activation = 0.0;
            }

            *result.entry(s.map.axis).or_default() += s.activation.powi(2) * s.map.multiplier;
        }

        for value in result.values_mut() {
            *value = value.clamp(-1.0, 1.0);
        }

        result
    }
}
