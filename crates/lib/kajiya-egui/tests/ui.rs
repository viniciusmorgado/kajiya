//! Headless tests of the egui pass: real egui frames rendered offscreen
//! through the render graph and read back. They need a Vulkan 1.3 driver (a
//! CPU one such as lavapipe is enough); without one they print a notice and
//! pass. When the Khronos validation layer is installed, any validation error
//! fails the test that produced it.

use egui::epaint::{ClippedPrimitive, ImageDelta, Primitive};
use egui::{
    Color32, ColorImage, Mesh, Pos2, RawInput, Rect, TextureId, TextureOptions, TexturesDelta,
    pos2, vec2,
};
use kajiya::backend::instance::InstanceDesc;
use kajiya::backend::{
    AccessType, BufferDesc, BufferUsage, Device, DeviceDesc, Format, Image, ImageDesc,
    ImageSubResourceData, ImageUsage, Instance,
};
use kajiya::rg::{FrameConstantsLayout, Renderer, imageops};
use kajiya_egui::{GraphTexture, UiRenderer};
use std::sync::{Arc, Mutex, Once};

/// Collects validation errors reported through `log`.
struct ValidationLog;

static ERRORS: Mutex<Vec<String>> = Mutex::new(Vec::new());
static LOGGER: ValidationLog = ValidationLog;

impl log::Log for ValidationLog {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::Level::Warn
    }

    fn log(&self, record: &log::Record<'_>) {
        if record.level() == log::Level::Error {
            eprintln!("[error] {}", record.args());
            ERRORS.lock().unwrap().push(record.args().to_string());
        }
    }

    fn flush(&self) {}
}

fn device() -> Option<Arc<Device>> {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let _ = log::set_logger(&LOGGER);
        log::set_max_level(log::LevelFilter::Warn);
    });
    let instance = match Instance::new(InstanceDesc {
        validation: true,
        display: None,
    }) {
        Ok(instance) => instance,
        Err(err) => {
            eprintln!("skipping: no Vulkan instance ({err})");
            return None;
        }
    };
    match Device::new(DeviceDesc {
        instance,
        device_index: None,
        shader_library: kajiya::shader_library::library(),
        require_ray_tracing: false,
    }) {
        Ok(device) => Some(device),
        Err(err) => {
            eprintln!("skipping: no Vulkan 1.3 device ({err})");
            None
        }
    }
}

/// Fails if any test logged a validation error.
fn assert_no_validation_errors() {
    let errors = ERRORS.lock().unwrap();
    assert!(errors.is_empty(), "validation errors: {errors:#?}");
}

const EXTENT: [u32; 2] = [64, 48];

/// A frame's worth of UI input.
struct UiFrame {
    primitives: Vec<ClippedPrimitive>,
    pixels_per_point: f32,
    clear_color: Option<[f32; 4]>,
}

/// Renders one UI frame into a new `format` image and reads it back as
/// tightly packed 4-byte texels.
fn render(
    device: &Arc<Device>,
    renderer: &mut Renderer,
    ui: &mut UiRenderer,
    format: Format,
    frame: &UiFrame,
) -> Vec<[u8; 4]> {
    let mut exported = None;
    renderer
        .prepare_frame(|rg| {
            let mut target = rg.create(ImageDesc::new_2d(format, EXTENT));
            ui.add_to_graph(
                rg,
                &mut target,
                &frame.primitives,
                frame.pixels_per_point,
                frame.clear_color,
            )
            .unwrap();
            exported = Some(rg.export(target, AccessType::TransferRead));
        })
        .unwrap();
    let output = renderer
        .draw_frame(|_| FrameConstantsLayout::default(), &mut [])
        .unwrap();
    device.wait_for_submission(output.submission).unwrap();
    let (image, access) = output.exports.image(exported.unwrap()).unwrap();
    assert_eq!(access, AccessType::TransferRead);
    read_back(device, image)
}

fn read_back(device: &Arc<Device>, image: &Image) -> Vec<[u8; 4]> {
    let readback = device
        .create_buffer(
            BufferDesc::new_gpu_to_cpu(
                (EXTENT[0] * EXTENT[1] * 4) as usize,
                BufferUsage::TRANSFER_DST,
            ),
            "readback",
            None,
        )
        .unwrap();
    device
        .with_setup_cb(|cb| {
            cb.copy_image_to_buffer(image, &readback, 0);
            Ok(())
        })
        .unwrap();
    readback.mapped_slice().unwrap().as_chunks::<4>().0.to_vec()
}

fn pixel(pixels: &[[u8; 4]], x: u32, y: u32) -> [u8; 4] {
    pixels[(y * EXTENT[0] + x) as usize]
}

fn assert_pixel(pixels: &[[u8; 4]], x: u32, y: u32, expected: [u8; 4]) {
    let actual = pixel(pixels, x, y);
    for c in 0..4 {
        assert!(
            actual[c].abs_diff(expected[c]) <= 1,
            "pixel ({x}, {y}) is {actual:?}, expected {expected:?}"
        );
    }
}

/// Applies egui's texture changes; egui asserts they were handled.
fn apply(ui: &mut UiRenderer, mut delta: TexturesDelta) {
    ui.update_textures(&delta).unwrap();
    delta.clear();
}

fn unorm8(value: f32) -> u8 {
    (value * 255.0).round() as u8
}

/// A `UNORM` image `size` filled with `texel`, in the sampled state user
/// textures must be in.
fn filled_image(device: &Arc<Device>, size: [u32; 2], texel: [u8; 4]) -> Arc<Image> {
    let data: Vec<u8> = (0..size[0] * size[1]).flat_map(|_| texel).collect();
    Arc::new(
        device
            .create_image(
                ImageDesc::new_2d(Format::R8G8B8A8Unorm, size).usage(ImageUsage::SAMPLED),
                &[ImageSubResourceData {
                    data: &data,
                    row_pitch: size[0] as usize * 4,
                    slice_pitch: data.len(),
                }],
            )
            .unwrap(),
    )
}

const RECT_COLOR: Color32 = Color32::from_rgb(200, 100, 50);
const USER_TEXTURE: TextureId = TextureId::User(3);
const USER_TEXEL: [u8; 4] = [10, 220, 30, 255];
const CLEAR: [f32; 4] = [0.1, 0.2, 0.3, 1.0];
const TEXT_RECT: Rect = Rect::from_min_max(pos2(2.0, 28.0), pos2(62.0, 46.0));

/// Runs a real egui frame: a filled rectangle, an image of the user texture
/// and a label. Returns the frame and egui's texture changes.
fn egui_frame(ctx: &egui::Context) -> (UiFrame, TexturesDelta) {
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(
            Pos2::ZERO,
            vec2(EXTENT[0] as f32, EXTENT[1] as f32),
        )),
        ..Default::default()
    };
    let output = ctx.run_ui(input, |ui| {
        let painter = ui.painter();
        painter.rect_filled(
            Rect::from_min_size(pos2(8.0, 8.0), vec2(16.0, 16.0)),
            0.0,
            RECT_COLOR,
        );
        painter.image(
            USER_TEXTURE,
            Rect::from_min_size(pos2(32.0, 8.0), vec2(16.0, 16.0)),
            Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        ui.put(TEXT_RECT, egui::Label::new("Hello"));
    });
    let primitives = ctx.tessellate(output.shapes, output.pixels_per_point);
    (
        UiFrame {
            primitives,
            pixels_per_point: output.pixels_per_point,
            clear_color: Some(CLEAR),
        },
        output.textures_delta,
    )
}

#[test]
fn renders_an_egui_frame_offscreen() {
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();
    let mut ui = UiRenderer::new(&device);
    ui.register_user_texture(USER_TEXTURE, filled_image(&device, [4, 4], USER_TEXEL));

    let ctx = egui::Context::default();
    // Two frames: the first uploads the font atlas, the second reuses it.
    for _ in 0..2 {
        let (frame, delta) = egui_frame(&ctx);
        assert_eq!(frame.pixels_per_point, 1.0);
        apply(&mut ui, delta);
        let pixels = render(
            &device,
            &mut renderer,
            &mut ui,
            Format::R8G8B8A8Unorm,
            &frame,
        );

        let background = CLEAR.map(unorm8);
        assert_pixel(&pixels, 60, 2, background);
        // egui's sRGB colors land unchanged in a UNORM target.
        assert_pixel(&pixels, 16, 16, RECT_COLOR.to_array());
        // The user texture is sampled.
        assert_pixel(&pixels, 40, 16, USER_TEXEL);
        // The label drew glyphs from the font atlas.
        let text_pixels = (TEXT_RECT.min.y as u32..TEXT_RECT.max.y as u32)
            .flat_map(|y| (TEXT_RECT.min.x as u32..TEXT_RECT.max.x as u32).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let p = pixel(&pixels, x, y);
                (0..3).any(|c| p[c].abs_diff(background[c]) > 40)
            })
            .count();
        assert!(text_pixels > 10, "no text drawn ({text_pixels} pixels)");
    }
    assert_no_validation_errors();
}

#[test]
fn srgb_targets_store_the_same_colors() {
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();
    let mut ui = UiRenderer::new(&device);
    ui.register_user_texture(USER_TEXTURE, filled_image(&device, [4, 4], USER_TEXEL));

    let ctx = egui::Context::default();
    let (frame, delta) = egui_frame(&ctx);
    apply(&mut ui, delta);
    let pixels = render(
        &device,
        &mut renderer,
        &mut ui,
        Format::B8G8R8A8Srgb,
        &frame,
    );
    let [r, g, b, a] = RECT_COLOR.to_array();
    assert_pixel(&pixels, 16, 16, [b, g, r, a]);
    let [r, g, b, a] = USER_TEXEL;
    assert_pixel(&pixels, 40, 16, [b, g, r, a]);
    assert_no_validation_errors();
}

#[test]
fn managed_textures_are_patched_and_freed() {
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();
    let mut ui = UiRenderer::new(&device);
    let id = TextureId::Managed(42);
    let red = Color32::from_rgb(255, 0, 0);
    let blue = Color32::from_rgb(0, 0, 255);

    // A 4x4 red texture, then its bottom-right 2x2 quadrant patched to blue.
    let mut delta = TexturesDelta::default();
    delta.set.insert(
        id,
        [
            ImageDelta::full(ColorImage::filled([4, 4], red), TextureOptions::NEAREST),
            ImageDelta::partial(
                [2, 2],
                ColorImage::filled([2, 2], blue),
                TextureOptions::NEAREST,
            ),
        ]
        .into_iter()
        .collect(),
    );
    apply(&mut ui, delta);

    // A mesh covering the whole target with the texture.
    let mut mesh = Mesh::with_texture(id);
    mesh.add_rect_with_uv(
        Rect::from_min_size(Pos2::ZERO, vec2(EXTENT[0] as f32, EXTENT[1] as f32)),
        Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
        Color32::WHITE,
    );
    let screen = Rect::from_min_size(Pos2::ZERO, vec2(EXTENT[0] as f32, EXTENT[1] as f32));
    let frame = UiFrame {
        primitives: vec![ClippedPrimitive {
            clip_rect: screen,
            primitive: Primitive::Mesh(mesh),
        }],
        pixels_per_point: 1.0,
        clear_color: Some([0.0; 4]),
    };
    let pixels = render(
        &device,
        &mut renderer,
        &mut ui,
        Format::R8G8B8A8Unorm,
        &frame,
    );
    assert_pixel(&pixels, 4, 4, red.to_array());
    assert_pixel(&pixels, EXTENT[0] - 4, EXTENT[1] - 4, blue.to_array());
    assert_pixel(&pixels, EXTENT[0] - 4, 4, red.to_array());

    // Freed after this frame; gone on the next update.
    let mut delta = TexturesDelta::default();
    delta.free.insert(id);
    apply(&mut ui, delta);
    assert!(ui.texture(id).is_some());
    ui.update_textures(&TexturesDelta::default()).unwrap();
    assert!(ui.texture(id).is_none());
    let pixels = render(
        &device,
        &mut renderer,
        &mut ui,
        Format::R8G8B8A8Unorm,
        &frame,
    );
    assert_pixel(&pixels, 4, 4, [0; 4]);
    assert_no_validation_errors();
}

#[test]
fn user_textures_can_come_from_the_same_graph() {
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();
    let mut ui = UiRenderer::new(&device);
    // A registered image with the same id loses to the graph texture.
    ui.register_user_texture(USER_TEXTURE, filled_image(&device, [4, 4], [255; 4]));

    let ctx = egui::Context::default();
    let drawn = [0.2f32, 0.6, 1.0, 1.0];
    // Several frames, so the transient viewport image is recycled from the
    // cache in the sampled state the previous frame left it in.
    for _ in 0..3 {
        let (frame, delta) = egui_frame(&ctx);
        apply(&mut ui, delta);
        let mut exported = None;
        renderer
            .prepare_frame(|rg| {
                // Rendered earlier in the frame, like the 3D viewport.
                let mut viewport = rg.create(ImageDesc::new_2d(Format::R8G8B8A8Unorm, [8, 8]));
                imageops::clear_color(rg, &mut viewport, drawn);
                let mut target = rg.create(ImageDesc::new_2d(Format::R8G8B8A8Unorm, EXTENT));
                ui.add_to_graph_with_textures(
                    rg,
                    &mut target,
                    &[GraphTexture {
                        id: USER_TEXTURE,
                        image: &viewport,
                    }],
                    &frame.primitives,
                    frame.pixels_per_point,
                    frame.clear_color,
                )
                .unwrap();
                exported = Some(rg.export(target, AccessType::TransferRead));
            })
            .unwrap();
        let output = renderer
            .draw_frame(|_| FrameConstantsLayout::default(), &mut [])
            .unwrap();
        device.wait_for_submission(output.submission).unwrap();
        let (image, _) = output.exports.image(exported.unwrap()).unwrap();
        let pixels = read_back(&device, image);

        assert_pixel(&pixels, 16, 16, RECT_COLOR.to_array());
        // The graph image, cleared with UNORM values, sampled raw.
        assert_pixel(&pixels, 40, 16, drawn.map(unorm8));
    }
    assert_no_validation_errors();
}
