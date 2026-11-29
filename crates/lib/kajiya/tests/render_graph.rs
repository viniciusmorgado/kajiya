//! Headless render graph tests. They need a Vulkan 1.3 driver (a CPU one
//! such as lavapipe is enough); without one they print a notice and pass.
//! When the Khronos validation layer is installed, any validation error
//! fails the test that produced it.

use kajiya::backend::instance::InstanceDesc;
use kajiya::backend::{
    AccessType, BufferDesc, BufferUsage, Device, DeviceDesc, Format, Image, ImageDesc, ImageUsage,
    Instance,
};
use kajiya::rg::{
    ExportedHandle, FrameConstantsLayout, GetOrCreateTemporal, RenderGraphError, Renderer,
    SimpleRenderPass, imageops,
};
use std::sync::{Arc, Mutex, Once};

// Mirrors of the shader constant blocks (`kajiya::shared`), kept
// local so these tests only depend on the compiled shader library.

/// `output::final_blit_cs` constants.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FinalBlitConstants {
    main_tex_size: [f32; 4],
    output_tex_size: [f32; 4],
}

/// `motion_blur::motion_blur_cs` constants.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MotionBlurConstants {
    depth_tex_size: [f32; 4],
    output_tex_size: [f32; 4],
    motion_blur_scale: f32,
    pad: [u32; 3],
}

/// Zeroed frame constants: larger than the shader's block, and as large as
/// the uniform range bound for it.
const FRAME_CONSTANTS_BYTES: usize = 16384;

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

const EXTENT: [u32; 2] = [8, 8];

fn size_constant() -> [f32; 4] {
    [
        EXTENT[0] as f32,
        EXTENT[1] as f32,
        1.0 / EXTENT[0] as f32,
        1.0 / EXTENT[1] as f32,
    ]
}

/// `final_blit_cs` from `input` into a new RGBA8 image, exported for
/// readback.
fn blit_and_export(
    rg: &mut kajiya::rg::RenderGraph,
    input: &kajiya::rg::Handle<Image>,
) -> ExportedHandle<Image> {
    let mut output = rg.create(ImageDesc::new_2d(Format::R8G8B8A8Unorm, EXTENT));
    SimpleRenderPass::new_compute(
        rg.add_pass("final blit"),
        "output::final_blit::final_blit_cs",
    )
    .read(input)
    .write(&mut output)
    .constants(FinalBlitConstants {
        main_tex_size: size_constant(),
        output_tex_size: size_constant(),
    })
    .dispatch([EXTENT[0], EXTENT[1], 1]);
    rg.export(output, AccessType::TransferRead)
}

/// Copies an image left in `TransferRead` into CPU memory.
fn read_back(device: &Arc<Device>, image: &Image) -> Vec<u8> {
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
    readback.mapped_slice().unwrap().to_vec()
}

fn srgb8(linear: f32) -> u8 {
    let s = if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round() as u8
}

fn assert_pixels(pixels: &[u8], expected: [u8; 4]) {
    for px in pixels.as_chunks::<4>().0 {
        for c in 0..4 {
            assert!(
                px[c].abs_diff(expected[c]) <= 1,
                "pixel {px:?}, expected {expected:?}"
            );
        }
    }
}

#[test]
fn offscreen_frames_clear_blit_and_export() {
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();

    // Several frames: the intermediate image is recycled from the transient
    // cache and must be re-synchronized every time.
    for linear in [0.5f32, 0.25, 1.0] {
        let mut exported = None;
        renderer
            .prepare_frame(|rg| {
                let mut intermediate =
                    rg.create(ImageDesc::new_2d(Format::R32G32B32A32Sfloat, EXTENT));
                imageops::clear_color(rg, &mut intermediate, [linear, 0.0, 1.0, 1.0]);
                exported = Some(blit_and_export(rg, &intermediate));
            })
            .unwrap();
        let output = renderer
            .draw_frame(|_| FrameConstantsLayout::default(), &mut [])
            .unwrap();

        device.wait_for_submission(output.submission).unwrap();
        let (image, access) = output.exports.image(exported.unwrap()).unwrap();
        assert_eq!(access, AccessType::TransferRead);
        let usage = image.desc.usage;
        assert!(usage.contains(ImageUsage::STORAGE | ImageUsage::TRANSFER_SRC));
        assert_pixels(&read_back(&device, image), [srgb8(linear), 0, 255, 255]);
    }
    assert_no_validation_errors();
}

#[test]
fn imported_image_is_read_by_a_pass() {
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();

    let linear = 0.5f32;
    let texels: Vec<u8> = (0..EXTENT[0] * EXTENT[1])
        .flat_map(|_| bytemuck::cast::<[f32; 4], [u8; 16]>([0.0, linear, 0.0, 1.0]))
        .collect();
    let input = Arc::new(
        device
            .create_image(
                ImageDesc::new_2d(Format::R32G32B32A32Sfloat, EXTENT).usage(ImageUsage::SAMPLED),
                &[kajiya::backend::ImageSubResourceData {
                    data: &texels,
                    row_pitch: EXTENT[0] as usize * 16,
                    slice_pitch: (EXTENT[0] * EXTENT[1]) as usize * 16,
                }],
            )
            .unwrap(),
    );

    let mut exported = None;
    renderer
        .prepare_frame(|rg| {
            let input = rg.import(
                input.clone(),
                AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
            );
            exported = Some(blit_and_export(rg, &input));
        })
        .unwrap();
    let output = renderer
        .draw_frame(|_| FrameConstantsLayout::default(), &mut [])
        .unwrap();
    device.wait_for_submission(output.submission).unwrap();
    let (image, _) = output.exports.image(exported.unwrap()).unwrap();
    assert_pixels(&read_back(&device, image), [0, srgb8(linear), 0, 255]);
    assert_no_validation_errors();
}

#[test]
fn temporal_resources_persist_across_frames() {
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();
    let history_desc = ImageDesc::new_2d(Format::R32G32B32A32Sfloat, EXTENT)
        .usage(ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED);
    let color = [0.25f32, 0.75, 0.0, 1.0];

    // Frame 1: write the history.
    renderer
        .prepare_frame(|rg| {
            assert!(!rg.contains_temporal("history"));
            let mut history = rg.get_or_create_temporal("history", history_desc).unwrap();
            assert!(rg.contains_temporal("history"));
            assert!(matches!(
                rg.get_or_create_temporal("history", history_desc),
                Err(RenderGraphError::TemporalResourceTaken(_))
            ));
            imageops::clear_color(rg, &mut history, color);
        })
        .unwrap();
    renderer
        .draw_frame(|_| FrameConstantsLayout::default(), &mut [])
        .unwrap();

    // Frame 2: only read it back.
    let mut exported = None;
    renderer
        .prepare_frame(|rg| {
            assert!(matches!(
                rg.get_or_create_temporal(
                    "history",
                    BufferDesc::new_gpu_only(16, BufferUsage::STORAGE)
                ),
                Err(RenderGraphError::TemporalResourceKindMismatch { .. })
            ));
            let history = rg.get_or_create_temporal("history", history_desc).unwrap();
            exported = Some(blit_and_export(rg, &history));
        })
        .unwrap();
    let output = renderer
        .draw_frame(|_| FrameConstantsLayout::default(), &mut [])
        .unwrap();
    device.wait_for_submission(output.submission).unwrap();
    let (image, _) = output.exports.image(exported.unwrap()).unwrap();
    assert_pixels(
        &read_back(&device, image),
        [srgb8(color[0]), srgb8(color[1]), 0, 255],
    );
    assert_no_validation_errors();
}

#[test]
fn temporal_resources_can_be_reset() {
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();
    let desc = ImageDesc::new_2d(Format::R32G32B32A32Sfloat, EXTENT)
        .usage(ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED);
    let small = ImageDesc::new_2d(Format::R32G32B32A32Sfloat, [4, 4])
        .usage(ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED);

    renderer
        .prepare_frame(|rg| {
            let mut history = rg.get_or_create_temporal("history", desc).unwrap();
            imageops::clear_color(rg, &mut history, [1.0; 4]);
        })
        .unwrap();
    // Not between prepare and draw.
    assert!(matches!(
        renderer.reset_temporal_resources(),
        Err(RenderGraphError::FrameAlreadyPrepared)
    ));
    renderer
        .draw_frame(|_| FrameConstantsLayout::default(), &mut [])
        .unwrap();

    renderer.reset_temporal_resources().unwrap();
    renderer
        .prepare_frame(|rg| {
            assert!(!rg.contains_temporal("history"));
            // Created again, with the new description.
            let mut history = rg.get_or_create_temporal("history", small).unwrap();
            assert_eq!(history.desc().extent_2d(), [4, 4]);
            imageops::clear_color(rg, &mut history, [0.0; 4]);
        })
        .unwrap();
    renderer
        .draw_frame(|_| FrameConstantsLayout::default(), &mut [])
        .unwrap();
    assert_no_validation_errors();
}

#[test]
fn frame_constants_set_is_bound_automatically() {
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();

    // Two frames, so both dynamic constants regions are used.
    for _ in 0..2 {
        renderer
            .prepare_frame(|rg| {
                let mut input = rg.create(ImageDesc::new_2d(Format::R32G32B32A32Sfloat, EXTENT));
                imageops::clear_color(rg, &mut input, [0.5, 0.5, 0.5, 1.0]);
                let mut depth = rg.create(ImageDesc::new_2d(Format::R32Sfloat, EXTENT));
                imageops::clear_color(rg, &mut depth, [0.5, 0.0, 0.0, 0.0]);
                let mut output = rg.create(ImageDesc::new_2d(Format::R16G16B16A16Sfloat, EXTENT));
                // Set 2 (frame constants) is used by this shader.
                SimpleRenderPass::new_compute(
                    rg.add_pass("motion blur"),
                    "motion_blur::motion_blur_cs",
                )
                .read(&input)
                .read(&input)
                .read(&input)
                .read(&depth)
                .write(&mut output)
                .constants(MotionBlurConstants {
                    depth_tex_size: size_constant(),
                    output_tex_size: size_constant(),
                    motion_blur_scale: 1.0,
                    pad: [0; 3],
                })
                .dispatch([EXTENT[0], EXTENT[1], 1]);
                rg.export(output, AccessType::Nothing);
            })
            .unwrap();
        let output = renderer
            .draw_frame(
                |constants| {
                    let offset = constants.push_bytes(&[0; FRAME_CONSTANTS_BYTES], 16);
                    FrameConstantsLayout {
                        globals_offset: offset,
                        instance_dynamic_parameters_offset: offset,
                        triangle_lights_offset: offset,
                    }
                },
                &mut [],
            )
            .unwrap();
        device.wait_for_submission(output.submission).unwrap();
    }
    assert_no_validation_errors();
}

#[test]
fn draw_without_prepare_and_double_prepare_are_errors() {
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();
    assert!(matches!(
        renderer.draw_frame(|_| FrameConstantsLayout::default(), &mut []),
        Err(RenderGraphError::NoPreparedGraph)
    ));
    renderer.prepare_frame(|_| {}).unwrap();
    assert!(matches!(
        renderer.prepare_frame(|_| {}),
        Err(RenderGraphError::FrameAlreadyPrepared)
    ));
    // A graph that presents needs its target.
    renderer.discard_prepared_frame();
    renderer
        .prepare_frame(|rg| {
            let mut swapchain = rg.get_swap_chain(0, EXTENT, Format::B8G8R8A8Unorm);
            imageops::clear_color(rg, &mut swapchain, [0.0; 4]);
        })
        .unwrap();
    assert!(matches!(
        renderer.draw_frame(|_| FrameConstantsLayout::default(), &mut []),
        Err(RenderGraphError::MissingPresentTarget { index: 0, count: 0 })
    ));
    // The failed frame was dropped; the next one can be prepared.
    renderer.prepare_frame(|_| {}).unwrap();
    renderer
        .draw_frame(|_| FrameConstantsLayout::default(), &mut [])
        .unwrap();
    assert_no_validation_errors();
}
