use clap::Parser;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(name = "view", about = "kajiya scene viewer.")]
pub struct Opt {
    #[arg(long, default_value_t = 1920)]
    pub width: u32,

    #[arg(long, default_value_t = 1080)]
    pub height: u32,

    #[arg(long, default_value_t = 1.0)]
    pub temporal_upsampling: f32,

    /// A `.ron` scene to load.
    #[arg(long)]
    pub scene: Option<PathBuf>,

    /// A `.gltf` / `.glb` mesh to load.
    #[arg(long)]
    pub mesh: Option<PathBuf>,

    #[arg(long, default_value_t = 1.0)]
    pub mesh_scale: f32,

    #[arg(long)]
    pub no_vsync: bool,

    #[arg(long)]
    pub no_window_decorations: bool,

    #[arg(long)]
    pub fullscreen: bool,

    /// Enables the Vulkan validation layer, when it is installed.
    #[arg(long)]
    pub graphics_debugging: bool,

    /// Disables hardware ray tracing even when the device supports it.
    #[arg(long)]
    pub no_ray_tracing: bool,

    #[arg(long)]
    pub physical_device_index: Option<usize>,

    #[arg(long)]
    pub keymap: Option<PathBuf>,
}
