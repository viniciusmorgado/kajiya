//! A window and a main loop for kajiya applications.
//!
//! [`SimpleMainLoop`] creates the device and the
//! [`WorldRenderer`](kajiya::WorldRenderer), opens a window and calls a
//! frame callback every frame; the callback returns the
//! [`WorldFrameDesc`](kajiya::WorldFrameDesc) to render. With the `egui`
//! feature, the callback can also draw a user interface over the frame.
//!
//! ```no_run
//! use kajiya_simple::*;
//!
//! fn main() -> anyhow::Result<()> {
//!     let kajiya = SimpleMainLoop::builder()
//!         .resolution([1280, 720])
//!         .build(WindowAttributes::default().with_title("hello"))?;
//!
//!     let lens = CameraLens::default();
//!     kajiya.run(move |ctx| WorldFrameDesc {
//!         camera_matrices: (Vec3::new(0.0, 1.0, 4.0), Quat::IDENTITY).through(&CameraLens {
//!             aspect_ratio: ctx.aspect_ratio(),
//!             ..lens
//!         }),
//!         render_extent: ctx.render_extent,
//!         sun_direction: Vec3::new(1.0, 1.0, 0.5).normalize(),
//!     })
//! }
//! ```

mod input;
mod main_loop;

pub use glam::*;
pub use input::*;
pub use kajiya::backend::{CommandStats, FrameEvents, GpuFrameProfile, GpuScopeTime};
pub use kajiya::rg::DrawFrameTimes;
pub use kajiya::{
    self, CameraBodyMatrices, CameraLens, LookThroughCamera, RenderMode, RendererSettings,
    ShadingMode, WorldFrameDesc, WorldRenderer, camera::IntoCameraBodyMatrices,
};
pub use log;
pub use main_loop::*;
pub use winit::{
    self,
    event::{ElementState, MouseButton, WindowEvent},
    keyboard::KeyCode,
    window::{CursorGrabMode, WindowAttributes},
};

#[cfg(feature = "egui")]
pub use egui;
