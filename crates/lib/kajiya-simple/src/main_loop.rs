//! [`SimpleMainLoop`]: a window, the device, the world renderer and a
//! frame loop that presents its output (with an optional egui overlay).

use crate::input::InputEvent;
use anyhow::Context as _;
use kajiya::backend::instance::InstanceDesc;
use kajiya::backend::{
    CommandStats, Device, DeviceDesc, FrameEvents, GpuFrameProfile, Instance, Surface, Swapchain,
    SwapchainDesc,
};
use kajiya::passes::output::final_blit;
use kajiya::rg::{DrawFrameTimes, Renderer};
use kajiya::{WorldFrameDesc, WorldRenderer, WorldRendererOptions};
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::raw_window_handle::HasDisplayHandle as _;
use winit::window::{Fullscreen, Window, WindowAttributes, WindowId};

/// Delta times are averaged over this many frames.
const DT_FILTER_WIDTH: usize = 10;

/// What the frame callback receives every frame.
pub struct FrameContext<'a> {
    /// Frame time, averaged over the last frames to avoid stutter in
    /// animations and time-dependent effects.
    pub dt_filtered: f32,
    /// Internal rendering resolution, before temporal upsampling.
    pub render_extent: [u32; 2],
    /// Window and device events since the previous frame. Mouse events egui
    /// wants are left out.
    pub events: &'a [InputEvent],
    pub world_renderer: &'a mut WorldRenderer,
    pub window: &'a Window,
    /// Statistics of the latest drawn frames.
    pub stats: &'a FrameStats,
    /// The egui context, inside a pass begun for this frame: draw windows
    /// and panels with it, and they are composited over the frame.
    #[cfg(feature = "egui")]
    pub egui: &'a egui::Context,
    exit: &'a Cell<bool>,
}

impl FrameContext<'_> {
    pub fn aspect_ratio(&self) -> f32 {
        self.render_extent[0] as f32 / self.render_extent[1] as f32
    }

    /// Ends the main loop after this frame.
    pub fn request_exit(&self) {
        self.exit.set(true);
    }
}

/// Statistics of recently drawn frames.
#[derive(Clone, Debug, Default)]
pub struct FrameStats {
    /// Commands recorded for the previous frame.
    pub commands: CommandStats,
    /// GPU times of a recent frame (they are read back a couple of frames
    /// late), when the device supports timestamps.
    pub gpu: Option<GpuFrameProfile>,
    /// Frames presented so far.
    pub frame_index: u64,
    pub cpu: CpuFrameTimes,
    pub events: FrameEvents,
    pub gpu_frame: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CpuFrameTimes {
    pub frame_fn_ms: f64,
    pub egui_ms: f64,
    pub prepare_ms: f64,
    pub draw: DrawFrameTimes,
}

pub enum FullscreenMode {
    Borderless,
    /// The first video mode of the primary monitor.
    Exclusive,
}

pub struct SimpleMainLoopBuilder {
    resolution: [u32; 2],
    vsync: bool,
    fullscreen: Option<FullscreenMode>,
    graphics_debugging: bool,
    physical_device_index: Option<usize>,
    default_log_level: log::LevelFilter,
    temporal_upsampling: f32,
    ray_tracing: bool,
}

impl Default for SimpleMainLoopBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SimpleMainLoopBuilder {
    pub fn new() -> Self {
        SimpleMainLoopBuilder {
            resolution: [1280, 720],
            vsync: true,
            fullscreen: None,
            graphics_debugging: false,
            physical_device_index: None,
            default_log_level: log::LevelFilter::Warn,
            temporal_upsampling: 1.0,
            ray_tracing: true,
        }
    }

    /// Logical size of the window, and the rendering resolution before
    /// temporal upsampling. With OS DPI scaling, the window gets more
    /// physical pixels and the last pass resamples the image to them.
    pub fn resolution(mut self, resolution: [u32; 2]) -> Self {
        self.resolution = resolution;
        self
    }

    pub fn vsync(mut self, vsync: bool) -> Self {
        self.vsync = vsync;
        self
    }

    /// Enables the Khronos validation layer, when it is installed.
    pub fn graphics_debugging(mut self, graphics_debugging: bool) -> Self {
        self.graphics_debugging = graphics_debugging;
        self
    }

    pub fn physical_device_index(mut self, physical_device_index: Option<usize>) -> Self {
        self.physical_device_index = physical_device_index;
        self
    }

    /// Log level used unless `RUST_LOG` says otherwise.
    pub fn default_log_level(mut self, default_log_level: log::LevelFilter) -> Self {
        self.default_log_level = default_log_level;
        self
    }

    pub fn fullscreen(mut self, fullscreen: Option<FullscreenMode>) -> Self {
        self.fullscreen = fullscreen;
        self
    }

    /// Must be >= 1.0. The rendering resolution will be 1.0 / `temporal_upsampling`,
    /// and will be upscaled to the target resolution by TAA. Greater values mean faster
    /// rendering, but temporal shimmering artifacts and blurriness.
    pub fn temporal_upsampling(mut self, temporal_upsampling: f32) -> Self {
        self.temporal_upsampling = temporal_upsampling.clamp(1.0, 8.0);
        self
    }

    /// Use hardware ray tracing when the device supports it (the default).
    /// `false` forces the "RTX off" path.
    pub fn ray_tracing(mut self, ray_tracing: bool) -> Self {
        self.ray_tracing = ray_tracing;
        self
    }

    pub fn build(self, window_attributes: WindowAttributes) -> anyhow::Result<SimpleMainLoop> {
        SimpleMainLoop::build(self, window_attributes)
    }
}

/// The device, the world renderer and the window they present to. The
/// world renderer can be filled before [`SimpleMainLoop::run`]; the window
/// itself is created once the event loop starts.
pub struct SimpleMainLoop {
    pub world_renderer: WorldRenderer,
    event_loop: EventLoop<()>,
    device: Arc<Device>,
    graph: Renderer,
    builder: SimpleMainLoopBuilder,
    window_attributes: WindowAttributes,
}

impl SimpleMainLoop {
    pub fn builder() -> SimpleMainLoopBuilder {
        SimpleMainLoopBuilder::new()
    }

    fn build(
        builder: SimpleMainLoopBuilder,
        window_attributes: WindowAttributes,
    ) -> anyhow::Result<Self> {
        init_logging(builder.default_log_level);

        let event_loop = EventLoop::new().context("creating the event loop")?;
        let display = event_loop
            .display_handle()
            .context("getting the display handle")?
            .as_raw();

        let instance = Instance::new(InstanceDesc {
            validation: builder.graphics_debugging,
            display: Some(display),
        })?;
        let device = Device::new(DeviceDesc {
            instance,
            device_index: builder.physical_device_index,
            shader_library: kajiya::shader_library::library(),
            require_ray_tracing: false,
        })?;
        log::info!(
            "Device: {} (ray tracing: {})",
            device.physical_device().name(),
            device.ray_tracing_enabled()
        );

        let (render_extent, upscale_extent) =
            output_extents(builder.resolution, builder.temporal_upsampling);
        let world_renderer = WorldRenderer::new_with_options(
            render_extent,
            upscale_extent,
            &device,
            WorldRendererOptions {
                allow_ray_tracing: builder.ray_tracing,
                ..Default::default()
            },
        )?;
        let graph = Renderer::new(&device)?;

        Ok(Self {
            world_renderer,
            event_loop,
            device,
            graph,
            builder,
            window_attributes,
        })
    }

    /// Runs until the window is closed. `frame_fn` is called once per frame,
    /// before the frame is rendered, and returns what to render.
    pub fn run<FrameFn>(self, frame_fn: FrameFn) -> anyhow::Result<()>
    where
        FrameFn: FnMut(FrameContext) -> WorldFrameDesc,
    {
        let Self {
            world_renderer,
            event_loop,
            device,
            graph,
            builder,
            window_attributes,
        } = self;

        let render_extent = world_renderer.render_extent();
        let mut app = App {
            frame_fn,
            builder,
            window_attributes: Some(window_attributes),
            device,
            graph,
            world_renderer,
            window: None,
            render_extent,
            events: Vec::new(),
            last_frame_instant: Instant::now(),
            dt_queue: VecDeque::with_capacity(DT_FILTER_WIDTH),
            fake_dt_countdown: 1,
            last_error_text: None,
            error: None,
            stats: FrameStats::default(),
            exit: Cell::new(false),
            #[cfg(feature = "egui")]
            egui: None,
        };

        event_loop.set_control_flow(ControlFlow::Poll);
        event_loop.run_app(&mut app)?;
        app.device.wait_idle()?;

        match app.error.take() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

/// Logs to stderr at `default_level`, unless `RUST_LOG` says otherwise. Does
/// nothing when a logger is already installed.
pub fn init_logging(default_level: log::LevelFilter) {
    let _ = env_logger::Builder::new()
        .filter_level(default_level)
        .parse_default_env()
        .try_init();
}

/// The render and temporal upscale extents for a logical output size.
fn output_extents(logical_size: [u32; 2], temporal_upsampling: f32) -> ([u32; 2], [u32; 2]) {
    let upscale = logical_size.map(|v| v.max(1));
    let render = upscale.map(|v| ((v as f32 / temporal_upsampling) as u32).max(1));
    (render, upscale)
}

/// The window and its presentation state.
struct WindowState {
    // Dropped before the window, which the surface keeps alive.
    swapchain: Option<Swapchain>,
    surface: Arc<Surface>,
    swapchain_out_of_date: bool,
    window: Arc<Window>,
}

#[cfg(feature = "egui")]
struct EguiState {
    ctx: egui::Context,
    winit: egui_winit::State,
    renderer: kajiya_egui::UiRenderer,
}

struct App<FrameFn> {
    frame_fn: FrameFn,
    builder: SimpleMainLoopBuilder,
    window_attributes: Option<WindowAttributes>,
    device: Arc<Device>,
    graph: Renderer,
    world_renderer: WorldRenderer,
    window: Option<WindowState>,
    render_extent: [u32; 2],
    events: Vec<InputEvent>,
    last_frame_instant: Instant,
    dt_queue: VecDeque<f32>,
    fake_dt_countdown: i32,
    last_error_text: Option<String>,
    error: Option<anyhow::Error>,
    stats: FrameStats,
    exit: Cell<bool>,
    #[cfg(feature = "egui")]
    egui: Option<EguiState>,
}

impl<FrameFn> App<FrameFn>
where
    FrameFn: FnMut(FrameContext) -> WorldFrameDesc,
{
    fn create_window(&mut self, event_loop: &ActiveEventLoop) -> anyhow::Result<()> {
        let Some(mut attributes) = self.window_attributes.take() else {
            return Ok(());
        };

        attributes = attributes.with_inner_size(LogicalSize::new(
            self.builder.resolution[0] as f64,
            self.builder.resolution[1] as f64,
        ));
        if let Some(fullscreen) = &self.builder.fullscreen {
            attributes = attributes.with_fullscreen(match fullscreen {
                FullscreenMode::Borderless => Some(Fullscreen::Borderless(None)),
                FullscreenMode::Exclusive => event_loop
                    .primary_monitor()
                    .and_then(|monitor| monitor.video_modes().next())
                    .map(Fullscreen::Exclusive),
            });
        }

        let window = Arc::new(event_loop.create_window(attributes)?);
        let surface = Surface::from_window(self.device.instance(), window.clone())?;

        #[cfg(feature = "egui")]
        {
            let ctx = egui::Context::default();
            let winit = egui_winit::State::new(
                ctx.clone(),
                egui::ViewportId::ROOT,
                &window,
                Some(window.scale_factor() as f32),
                None,
                Some(self.device.capabilities().max_image_dimension_2d as usize),
            );
            self.egui = Some(EguiState {
                ctx,
                winit,
                renderer: kajiya_egui::UiRenderer::new(&self.device),
            });
        }

        self.window = Some(WindowState {
            swapchain: None,
            surface,
            swapchain_out_of_date: true,
            window,
        });
        self.update_output_extent()?;
        Ok(())
    }

    /// Follows the window size: the swapchain is recreated, and the
    /// renderer's resolutions follow the logical size.
    fn update_output_extent(&mut self) -> anyhow::Result<()> {
        let Some(state) = &mut self.window else {
            return Ok(());
        };
        state.swapchain_out_of_date = true;

        let logical = state
            .window
            .inner_size()
            .to_logical::<f64>(state.window.scale_factor());
        let logical = [logical.width.round() as u32, logical.height.round() as u32];
        if logical.contains(&0) {
            return Ok(());
        }

        let (render_extent, upscale_extent) =
            output_extents(logical, self.builder.temporal_upsampling);
        if upscale_extent != self.world_renderer.temporal_upscale_extent()
            || render_extent != self.render_extent
        {
            self.device.wait_idle()?;
            self.world_renderer
                .set_output_extent(render_extent, upscale_extent);
            self.graph.reset_temporal_resources()?;
            self.render_extent = render_extent;
        }
        Ok(())
    }

    /// Recreates the swapchain when needed. `false` when the window cannot
    /// show a frame now (minimized).
    fn prepare_swapchain(&mut self) -> anyhow::Result<bool> {
        let Some(state) = &mut self.window else {
            return Ok(false);
        };
        let size = state.window.inner_size();
        let extent = [size.width, size.height];
        if extent.contains(&0) {
            return Ok(false);
        }
        if !state.swapchain_out_of_date && state.swapchain.is_some() {
            return Ok(true);
        }

        let result = match &mut state.swapchain {
            Some(swapchain) => swapchain.recreate(extent),
            None => Swapchain::new(
                &self.device,
                &state.surface,
                SwapchainDesc {
                    extent,
                    vsync: self.builder.vsync,
                },
            )
            .map(|swapchain| state.swapchain = Some(swapchain)),
        };
        match result {
            Ok(()) => {
                state.swapchain_out_of_date = false;
                Ok(true)
            }
            Err(kajiya::backend::BackendError::SwapchainOutOfDate) => Ok(false),
            Err(err) => Err(err.into()),
        }
    }

    fn filtered_dt(&mut self) -> f32 {
        let now = Instant::now();
        let dt_raw = (now - self.last_frame_instant).as_secs_f32();
        self.last_frame_instant = now;

        // The first frame compiles pipelines, so its time is a spike.
        if self.fake_dt_countdown >= 0 {
            self.fake_dt_countdown -= 1;
            dt_raw.min(1.0 / 60.0)
        } else {
            if self.dt_queue.len() >= DT_FILTER_WIDTH {
                self.dt_queue.pop_front();
            }
            self.dt_queue.push_back(dt_raw);
            self.dt_queue.iter().copied().sum::<f32>() / self.dt_queue.len() as f32
        }
    }

    fn frame(&mut self) -> anyhow::Result<()> {
        if !self.prepare_swapchain()? {
            return Ok(());
        }
        let dt_filtered = self.filtered_dt();
        let state = self
            .window
            .as_mut()
            .expect("a prepared swapchain has a window");
        let window = state.window.clone();

        #[cfg(feature = "egui")]
        let egui = self.egui.as_mut().expect("egui is created with the window");
        #[cfg(feature = "egui")]
        egui.ctx.begin_pass(egui.winit.take_egui_input(&window));

        let mut cpu = CpuFrameTimes::default();
        let mut step = Instant::now();
        let mut lap = |slot: &mut f64| {
            let now = Instant::now();
            *slot = (now - step).as_secs_f64() * 1000.0;
            step = now;
        };

        let frame_desc = (self.frame_fn)(FrameContext {
            dt_filtered,
            render_extent: self.render_extent,
            events: &self.events,
            world_renderer: &mut self.world_renderer,
            window: &window,
            stats: &self.stats,
            #[cfg(feature = "egui")]
            egui: &egui.ctx,
            exit: &self.exit,
        });
        self.events.clear();
        lap(&mut cpu.frame_fn_ms);

        #[cfg(feature = "egui")]
        let (primitives, pixels_per_point) = {
            let output = egui.ctx.end_pass();
            egui.winit
                .handle_platform_output(&window, output.platform_output);
            egui.renderer.update_textures(&output.textures_delta)?;
            (
                egui.ctx.tessellate(output.shapes, output.pixels_per_point),
                output.pixels_per_point,
            )
        };
        #[cfg(feature = "egui")]
        lap(&mut cpu.egui_ms);

        let swapchain = state
            .swapchain
            .as_mut()
            .expect("a prepared swapchain exists");
        let swapchain_extent = swapchain.extent();
        let swapchain_format = swapchain.format;

        let world_renderer = &mut self.world_renderer;
        #[cfg(feature = "egui")]
        let ui_renderer = &mut egui.renderer;
        let mut recorded: anyhow::Result<()> = Ok(());
        self.graph.prepare_frame(|rg| {
            recorded = (|| {
                let image = world_renderer.prepare_render_graph(rg, &frame_desc)?;
                let mut target = rg.get_swap_chain(0, swapchain_extent, swapchain_format);
                final_blit(rg, &image, &mut target);
                #[cfg(feature = "egui")]
                ui_renderer.add_to_graph(rg, &mut target, &primitives, pixels_per_point, None)?;
                Ok(())
            })();
        })?;
        lap(&mut cpu.prepare_ms);
        if let Err(err) = recorded {
            self.graph.discard_prepared_frame();
            let text = format!("{err:#}");
            if self.last_error_text.as_ref() != Some(&text) {
                log::error!("{text}");
                self.last_error_text = Some(text);
            }
            return Ok(());
        }

        let result = self.graph.draw_frame(
            |constants| world_renderer.prepare_frame_constants(constants, &frame_desc, dt_filtered),
            &mut [swapchain],
        );
        // The scene passes ran before presentation, so the frame counts even
        // when presenting failed.
        world_renderer.retire_frame();
        match result {
            Ok(output) => {
                self.last_error_text = None;
                self.stats.commands = output.stats;
                self.stats.gpu = self.device.last_gpu_profile();
                self.stats.frame_index += 1;
                cpu.draw = output.cpu;
                self.stats.cpu = cpu;
                self.stats.events = self.device.take_frame_events();
                self.stats.gpu_frame = output.gpu_frame;
                Ok(())
            }
            Err(err) if err.is_swapchain_out_of_date() => {
                state.swapchain_out_of_date = true;
                Ok(())
            }
            Err(err) => Err(err.into()),
        }
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, err: anyhow::Error) {
        self.error = Some(err);
        event_loop.exit();
    }
}

impl<FrameFn> ApplicationHandler for App<FrameFn>
where
    FrameFn: FnMut(FrameContext) -> WorldFrameDesc,
{
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none()
            && let Err(err) = self.create_window(event_loop)
        {
            self.fail(event_loop, err);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        #[cfg(feature = "egui")]
        let ui_wants_mouse = match (&mut self.egui, &self.window) {
            (Some(egui), Some(state)) => {
                let _ = egui.winit.on_window_event(&state.window, &event);
                egui.ctx.egui_wants_pointer_input()
            }
            _ => false,
        };
        #[cfg(not(feature = "egui"))]
        let ui_wants_mouse = false;

        match &event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
                return;
            }
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                if let Err(err) = self.update_output_extent() {
                    self.fail(event_loop, err);
                    return;
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(err) = self.frame() {
                    self.fail(event_loop, err);
                } else if self.exit.get() {
                    event_loop.exit();
                }
                return;
            }
            WindowEvent::CursorMoved { .. }
            | WindowEvent::MouseInput { .. }
            | WindowEvent::MouseWheel { .. }
                if ui_wants_mouse =>
            {
                return;
            }
            _ => {}
        }

        self.events.push(InputEvent::Window(event));
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        #[cfg(feature = "egui")]
        if let (DeviceEvent::MouseMotion { delta }, Some(egui)) = (&event, &mut self.egui) {
            egui.winit.on_mouse_motion(*delta);
        }
        self.events.push(InputEvent::Device(event));
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = &self.window {
            state.window.request_redraw();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        let _ = self.device.wait_idle();
        if let Some(state) = &mut self.window {
            state.swapchain = None;
        }
    }
}
