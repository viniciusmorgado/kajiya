use anyhow::{Context, anyhow};
use kajiya_simple::{KeyCode, KeyCode::*, KeyMap, KeyboardMap};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Serialize, Deserialize, Default, Clone)]
pub struct KeymapConfig {
    pub movement: Movement,
    pub ui: Ui,
    pub sequencer: Sequencer,
    pub rendering: Rendering,
    pub misc: Misc,
}

impl KeymapConfig {
    pub(crate) fn load(path: &Option<PathBuf>) -> anyhow::Result<Self> {
        let path = path.clone().unwrap_or("keymap.toml".into());
        let path = std::fs::canonicalize(&path).with_context(|| {
            format!("Failed to find {path:?}. Run the viewer from the directory that has it.")
        })?;
        let buffer =
            std::fs::read_to_string(&path).with_context(|| format!("Failed to read {path:?}"))?;

        // Don't use anyhow context here because it doesn't show the parsing error.
        toml::from_str(&buffer).map_err(|e| anyhow!("Failed to parse {:?}: {}", path, e))
    }
}

impl From<Movement> for KeyboardMap {
    fn from(val: Movement) -> Self {
        KeyboardMap::new()
            .bind(val.forward, KeyMap::new("move_fwd", 1.0))
            .bind(val.backward, KeyMap::new("move_fwd", -1.0))
            .bind(val.right, KeyMap::new("move_right", 1.0))
            .bind(val.left, KeyMap::new("move_right", -1.0))
            .bind(val.up, KeyMap::new("move_up", 1.0))
            .bind(val.down, KeyMap::new("move_up", -1.0))
            .bind(val.boost, KeyMap::new("boost", 1.0).activation_time(0.25))
            .bind(val.slow, KeyMap::new("boost", -1.0).activation_time(0.5))
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Movement {
    forward: KeyCode,
    backward: KeyCode,
    left: KeyCode,
    right: KeyCode,
    up: KeyCode,
    down: KeyCode,
    boost: KeyCode,
    slow: KeyCode,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Ui {
    pub toggle: KeyCode,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Sequencer {
    pub add_keyframe: KeyCode,
    pub play: KeyCode,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Rendering {
    pub switch_to_reference_path_tracing: KeyCode,
    pub reset_path_tracer: KeyCode,
    pub light_enable_emissive: KeyCode,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Misc {
    pub print_camera_transform: KeyCode,
}

impl Default for Movement {
    fn default() -> Self {
        Self {
            forward: KeyW,
            backward: KeyS,
            left: KeyA,
            right: KeyD,
            up: KeyQ,
            down: KeyE,
            boost: ShiftLeft,
            slow: ControlLeft,
        }
    }
}

impl Default for Ui {
    fn default() -> Self {
        Self { toggle: Tab }
    }
}

impl Default for Sequencer {
    fn default() -> Self {
        Self {
            add_keyframe: KeyK,
            play: KeyP,
        }
    }
}

impl Default for Rendering {
    fn default() -> Self {
        Self {
            switch_to_reference_path_tracing: Space,
            reset_path_tracer: Backspace,
            light_enable_emissive: KeyL,
        }
    }
}

impl Default for Misc {
    fn default() -> Self {
        Self {
            print_camera_transform: KeyC,
        }
    }
}
