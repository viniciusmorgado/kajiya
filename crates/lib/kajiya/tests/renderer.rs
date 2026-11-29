//! Headless world renderer tests. They need a Vulkan 1.3 driver (a CPU one
//! such as lavapipe is enough); without one they print a notice and pass.
//! When the Khronos validation layer is installed, any validation error
//! fails the test that produced it.

use glam::{Affine3A, Quat, Vec3};
use kajiya::backend::instance::InstanceDesc;
use kajiya::backend::{
    AccessType, BufferDesc, BufferUsage, Device, DeviceDesc, Format, Image, ImageDesc, Instance,
};
use kajiya::passes::output::final_blit;
use kajiya::rg::{ExportedHandle, FrameConstantsLayout, Renderer};
use kajiya::{
    AddMeshOptions, CameraBodyMatrices, CameraLens, LookThroughCamera, MaterialDesc, MeshData,
    MeshId, RenderMode, ShadingMode, TextureData, TextureRef, WorldFrameDesc, WorldRenderer,
    WorldRendererOptions,
};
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

fn assert_no_validation_errors() {
    let errors = ERRORS.lock().unwrap();
    assert!(errors.is_empty(), "validation errors: {errors:#?}");
}

const EXTENT: [u32; 2] = [256, 144];

/// A quad or box face: `center`, unit `normal` and `tangent`, half sizes.
fn push_face(mesh: &mut MeshData, center: Vec3, normal: Vec3, tangent: Vec3, half: [f32; 2]) {
    let bitangent = normal.cross(tangent);
    let base = mesh.positions.len() as u32;
    for (u, v) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let p = center + tangent * (u * half[0]) + bitangent * (v * half[1]);
        mesh.positions.push(p.to_array());
        mesh.normals.push(normal.to_array());
        mesh.uvs.push([(u + 1.0) * 0.5, (1.0 - v) * 0.5]);
        mesh.tangents.push(tangent.extend(1.0).to_array());
    }
    mesh.indices
        .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn unit_cube(material: MaterialDesc, textures: Vec<TextureData>) -> MeshData {
    let mut mesh = MeshData {
        materials: vec![material],
        textures,
        ..Default::default()
    };
    for (normal, tangent) in [
        (Vec3::X, Vec3::NEG_Z),
        (Vec3::NEG_X, Vec3::Z),
        (Vec3::Y, Vec3::X),
        (Vec3::NEG_Y, Vec3::X),
        (Vec3::Z, Vec3::X),
        (Vec3::NEG_Z, Vec3::NEG_X),
    ] {
        push_face(&mut mesh, normal * 0.5, normal, tangent, [0.5, 0.5]);
    }
    mesh
}

fn ground_plane() -> MeshData {
    let mut mesh = MeshData {
        materials: vec![MaterialDesc {
            base_color: [0.5, 0.5, 0.5, 1.0],
            roughness: 0.8,
            ..Default::default()
        }],
        ..Default::default()
    };
    push_face(&mut mesh, Vec3::ZERO, Vec3::Y, Vec3::X, [10.0, 10.0]);
    // Vertex colors on the ground only, to exercise the optional stream.
    mesh.colors = vec![[1.0, 0.95, 0.9, 1.0]; 4];
    mesh
}

/// A 4x4 sRGB checker with its 2x2 mip.
fn checker_texture() -> TextureData {
    let mut mip0 = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            let c = if (x + y) % 2 == 0 { 255 } else { 96 };
            mip0.extend([c, c, c, 255]);
        }
    }
    TextureData {
        extent: [4, 4],
        format: Format::R8G8B8A8Srgb,
        mips: vec![mip0, vec![175; 2 * 2 * 4]],
    }
}

struct TestScene {
    meshes: Vec<MeshId>,
}

/// A ground plane and three cubes: a textured dielectric, a metal, and an
/// emissive one in the middle (with triangle lights).
fn build_scene(world: &mut WorldRenderer) -> TestScene {
    build_scene_with_lights(world, true)
}

/// [`build_scene`]; `emissive_as_light` adds the emissive cube's triangles
/// as lights (then, as in kajiya, the diffuse GI rays ignore its emission
/// and only the light sampling sees it).
fn build_scene_with_lights(world: &mut WorldRenderer, emissive_as_light: bool) -> TestScene {
    let ground = world
        .add_mesh(&ground_plane(), AddMeshOptions::new())
        .unwrap();
    let red = world
        .add_mesh(
            &unit_cube(
                MaterialDesc {
                    base_color: [0.9, 0.15, 0.1, 1.0],
                    roughness: 0.5,
                    albedo_map: Some(TextureRef::Mesh(0)),
                    ..Default::default()
                },
                vec![checker_texture()],
            ),
            AddMeshOptions::new(),
        )
        .unwrap();
    let gold = world
        .add_mesh(
            &unit_cube(
                MaterialDesc {
                    base_color: [1.0, 0.8, 0.35, 1.0],
                    roughness: 0.3,
                    metalness: 1.0,
                    ..Default::default()
                },
                Vec::new(),
            ),
            AddMeshOptions::new(),
        )
        .unwrap();
    let emissive = world
        .add_mesh(
            &unit_cube(
                MaterialDesc {
                    base_color: [0.05, 0.05, 0.05, 1.0],
                    emissive: [0.5, 8.0, 1.0],
                    ..Default::default()
                },
                Vec::new(),
            ),
            AddMeshOptions::new().use_lights(emissive_as_light),
        )
        .unwrap();

    world.add_instance(ground, Affine3A::IDENTITY).unwrap();
    world
        .add_instance(
            red,
            Affine3A::from_rotation_translation(
                Quat::from_rotation_y(0.4),
                Vec3::new(-1.6, 0.5, 0.0),
            ),
        )
        .unwrap();
    world
        .add_instance(gold, Affine3A::from_translation(Vec3::new(1.6, 0.5, 0.0)))
        .unwrap();
    world
        .add_instance(
            emissive,
            Affine3A::from_translation(Vec3::new(0.0, 0.5, 0.0)),
        )
        .unwrap();

    TestScene {
        meshes: vec![ground, red, gold, emissive],
    }
}

fn frame_desc() -> WorldFrameDesc {
    let lens = CameraLens {
        aspect_ratio: EXTENT[0] as f32 / EXTENT[1] as f32,
        vertical_fov: 50.0,
        ..Default::default()
    };
    WorldFrameDesc {
        camera_matrices: CameraBodyMatrices::look_at(
            Vec3::new(0.0, 1.5, 4.0),
            Vec3::new(0.0, 0.5, 0.0),
        )
        .through(&lens),
        render_extent: EXTENT,
        sun_direction: Vec3::new(0.3, 0.8, 0.45).normalize(),
    }
}

/// Copies an image left in `TransferRead` (4 bytes per texel) to the CPU.
fn read_back(device: &Arc<Device>, image: &Image) -> Vec<u8> {
    let [w, h, _] = image.desc.extent;
    let readback = device
        .create_buffer(
            BufferDesc::new_gpu_to_cpu((w * h * 4) as usize, BufferUsage::TRANSFER_DST),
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

/// An unsigned float with `mantissa_bits` and a 5-bit exponent; `None` for
/// Inf and NaN.
fn decode_ufloat(bits: u32, mantissa_bits: u32) -> Option<f32> {
    let mantissa = bits & ((1 << mantissa_bits) - 1);
    let exponent = (bits >> mantissa_bits) & 0x1f;
    let m = mantissa as f32 / (1 << mantissa_bits) as f32;
    match exponent {
        0 => Some(m * 2f32.powi(-14)),
        31 => None,
        e => Some((1.0 + m) * 2f32.powi(e as i32 - 15)),
    }
}

/// `B10G11R11_UFLOAT_PACK32` texels: R in bits 0..11, G 11..22, B 22..32.
fn decode_b10g11r11(bytes: &[u8]) -> Vec<Option<[f32; 3]>> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            let v = u32::from_le_bytes(*b);
            Some([
                decode_ufloat(v & 0x7ff, 6)?,
                decode_ufloat((v >> 11) & 0x7ff, 6)?,
                decode_ufloat(v >> 22, 5)?,
            ])
        })
        .collect()
}

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Writes a PPM of the sRGB output next to the test binaries (not part of
/// the repository).
fn dump_ppm(name: &str, rgba8: &[u8]) {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let mut ppm = format!("P6\n{} {}\n255\n", EXTENT[0], EXTENT[1]).into_bytes();
    for px in rgba8.as_chunks::<4>().0 {
        ppm.extend_from_slice(&px[..3]);
    }
    if std::fs::write(&path, ppm).is_ok() {
        eprintln!("wrote {}", path.display());
    }
}

struct FrameImages {
    hdr: Vec<Option<[f32; 3]>>,
    srgb: Vec<u8>,
}

/// Renders `frames` frames and reads back the last one.
fn render_frames(
    device: &Arc<Device>,
    renderer: &mut Renderer,
    world: &mut WorldRenderer,
    frames: usize,
) -> FrameImages {
    let frame = frame_desc();
    let mut last = None;
    for _ in 0..frames {
        let mut exported: Option<(ExportedHandle<Image>, ExportedHandle<Image>)> = None;
        let mut error = None;
        renderer
            .prepare_frame(|rg| match world.prepare_render_graph(rg, &frame) {
                Ok(image) => {
                    let mut srgb = rg.create(ImageDesc::new_2d(Format::R8G8B8A8Unorm, EXTENT));
                    final_blit(rg, &image, &mut srgb);
                    exported = Some((
                        rg.export(image, AccessType::TransferRead),
                        rg.export(srgb, AccessType::TransferRead),
                    ));
                }
                Err(err) => error = Some(err),
            })
            .unwrap();
        if let Some(err) = error {
            panic!("prepare_render_graph failed: {err}");
        }
        let output = renderer
            .draw_frame(
                |constants| world.prepare_frame_constants(constants, &frame, 1.0 / 60.0),
                &mut [],
            )
            .unwrap();
        world.retire_frame();
        device.wait_for_submission(output.submission).unwrap();

        let (hdr, srgb) = exported.unwrap();
        let (hdr, access) = output.exports.image(hdr).unwrap();
        assert_eq!(access, AccessType::TransferRead);
        assert_eq!(hdr.desc.format, Format::B10G11R11UfloatPack32);
        assert_eq!(hdr.desc.extent_2d(), EXTENT);
        let (srgb, _) = output.exports.image(srgb).unwrap();
        last = Some(FrameImages {
            hdr: decode_b10g11r11(&read_back(device, hdr)),
            srgb: read_back(device, srgb),
        });
    }
    last.expect("at least one frame")
}

fn check_image(images: &FrameImages, name: &str) {
    dump_ppm(name, &images.srgb);

    // No NaN or Inf anywhere.
    let hdr: Vec<[f32; 3]> = images
        .hdr
        .iter()
        .enumerate()
        .map(|(i, px)| px.unwrap_or_else(|| panic!("NaN/Inf at pixel {i}")))
        .collect();
    assert!(hdr.iter().flatten().all(|v| v.is_finite() && *v >= 0.0));

    // Not black, not blown out, with a spread of values.
    let lum: Vec<f32> = hdr.iter().copied().map(luminance).collect();
    let mean = lum.iter().sum::<f32>() / lum.len() as f32;
    assert!(
        mean > 0.02,
        "the image is (nearly) black: mean luminance {mean}"
    );
    assert!(mean < 0.95, "the image is blown out: mean luminance {mean}");
    let mut buckets = [0usize; 16];
    for &l in &lum {
        buckets[((l.clamp(0.0, 1.0) * 15.99) as usize).min(15)] += 1;
    }
    let used_buckets = buckets.iter().filter(|&&n| n > lum.len() / 1000).count();
    assert!(used_buckets >= 4, "flat luminance histogram: {buckets:?}");
    let black = lum.iter().filter(|&&l| l < 1e-4).count();
    assert!(
        black < lum.len() / 4,
        "{black} of {} pixels are black",
        lum.len()
    );

    // The emissive cube in the middle is green and differs from the sky.
    let at = |x: u32, y: u32| hdr[(y * EXTENT[0] + x) as usize];
    let center = at(EXTENT[0] / 2, EXTENT[1] / 2 + 8);
    let sky = at(EXTENT[0] / 2, 2);
    let diff: f32 = (0..3).map(|c| (center[c] - sky[c]).abs()).sum();
    assert!(diff > 0.1, "cube {center:?} vs sky {sky:?}");
    assert!(
        center[1] > center[0] && center[1] > center[2],
        "the emissive cube is not green: {center:?}"
    );
    assert!(sky[2] > sky[0], "the sky is not blue: {sky:?}");

    // The ground below the cubes is lit.
    let ground = at(EXTENT[0] / 2, EXTENT[1] - 4);
    assert!(luminance(ground) > 0.01, "dark ground: {ground:?}");

    // The sRGB output agrees with the HDR image.
    let srgb_center =
        &images.srgb[((EXTENT[1] / 2 + 8) * EXTENT[0] + EXTENT[0] / 2) as usize * 4..][..4];
    assert!(srgb_center[1] > srgb_center[0], "{srgb_center:?}");
}

#[test]
fn renders_the_non_ray_traced_path() {
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();
    let mut world = WorldRenderer::new_with_options(
        EXTENT,
        EXTENT,
        &device,
        WorldRendererOptions {
            allow_ray_tracing: false,
            vertex_buffer_capacity: 4 * 1024 * 1024,
        },
    )
    .unwrap();
    assert!(!world.ray_tracing_enabled());
    assert_eq!(world.effective_shading_mode(), kajiya::ShadingMode::RtxOff);

    let scene = build_scene(&mut world);
    assert_eq!(world.scene().mesh_count(), scene.meshes.len());
    assert!(world.scene().any_triangle_lights());
    assert_eq!(world.scene().world_triangle_lights().len(), 12);

    let images = render_frames(&device, &mut renderer, &mut world, 6);
    check_image(&images, "renderer_non_rt.ppm");
    assert_no_validation_errors();
}

#[test]
fn instances_move_and_are_removed() {
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();
    let mut world = WorldRenderer::new_with_options(
        EXTENT,
        EXTENT,
        &device,
        WorldRendererOptions {
            allow_ray_tracing: false,
            vertex_buffer_capacity: 4 * 1024 * 1024,
        },
    )
    .unwrap();
    let scene = build_scene(&mut world);
    let extra = world
        .add_instance(
            scene.meshes[2],
            Affine3A::from_translation(Vec3::new(0.0, 2.0, -2.0)),
        )
        .unwrap();
    render_frames(&device, &mut renderer, &mut world, 2);

    // Motion between frames exercises the velocity and motion blur paths.
    world
        .set_instance_transform(extra, Affine3A::from_translation(Vec3::new(0.3, 2.0, -2.0)))
        .unwrap();
    world
        .instance_dynamic_parameters_mut(extra)
        .unwrap()
        .emissive_multiplier = 2.0;
    render_frames(&device, &mut renderer, &mut world, 1);

    world.remove_instance(extra).unwrap();
    assert!(world.remove_instance(extra).is_err());
    assert!(
        world
            .set_instance_transform(extra, Affine3A::IDENTITY)
            .is_err()
    );
    let images = render_frames(&device, &mut renderer, &mut world, 2);
    check_image(&images, "renderer_instances.ppm");
    assert_no_validation_errors();
}

/// The pixel `p` (world space) lands on in the test frame.
fn project(p: Vec3) -> [u32; 2] {
    let m = frame_desc().camera_matrices;
    let clip = m.view_to_clip * (m.world_to_view * p.extend(1.0));
    let cs = clip.truncate().truncate() / clip.w;
    let uv = cs * glam::Vec2::new(0.5, -0.5) + glam::Vec2::splat(0.5);
    [
        (uv.x * EXTENT[0] as f32) as u32,
        (uv.y * EXTENT[1] as f32) as u32,
    ]
}

/// Mean HDR color of the 3x3 pixels around the projection of `p`.
fn color_at(images: &FrameImages, p: Vec3) -> [f32; 3] {
    let [x, y] = project(p);
    assert!(
        (1..EXTENT[0] - 1).contains(&x) && (1..EXTENT[1] - 1).contains(&y),
        "{p} is off screen"
    );
    let mut sum = [0.0; 3];
    for dy in -1i32..=1 {
        for dx in -1i32..=1 {
            let px = (x as i32 + dx) as u32;
            let py = (y as i32 + dy) as u32;
            let c = images.hdr[(py * EXTENT[0] + px) as usize].expect("finite");
            for i in 0..3 {
                sum[i] += c[i] / 9.0;
            }
        }
    }
    sum
}

fn ray_traced_world(device: &Arc<Device>) -> Option<WorldRenderer> {
    ray_traced_world_with_lights(device, true)
}

fn ray_traced_world_with_lights(
    device: &Arc<Device>,
    emissive_as_light: bool,
) -> Option<WorldRenderer> {
    if !device.ray_tracing_enabled() {
        eprintln!("skipping: the device has no hardware ray tracing");
        return None;
    }
    let mut world = WorldRenderer::new_with_options(
        EXTENT,
        EXTENT,
        device,
        WorldRendererOptions {
            allow_ray_tracing: true,
            vertex_buffer_capacity: 4 * 1024 * 1024,
        },
    )
    .unwrap();
    build_scene_with_lights(&mut world, emissive_as_light);
    Some(world)
}

/// A ground point in the shadow the emissive cube casts away from the sun
/// (and visible from the camera), and an unshadowed ground point at a
/// similar distance from the cube.
const SHADOWED_GROUND: Vec3 = Vec3::new(-0.7, 0.0, 0.0);
const LIT_GROUND: Vec3 = Vec3::new(-0.7, 0.0, 1.2);
/// Lit ground next to the emissive cube, and far from every cube.
const GROUND_NEAR_EMISSIVE: Vec3 = Vec3::new(0.75, 0.0, 0.8);
const GROUND_FAR: Vec3 = Vec3::new(3.2, 0.0, -2.0);

fn green_ratio(c: [f32; 3]) -> f32 {
    c[1] / (c[0] + c[2]).max(1e-6) * 2.0
}

#[test]
fn renders_the_ray_traced_path() {
    let Some(device) = device() else { return };
    let Some(mut world) = ray_traced_world(&device) else {
        return;
    };
    let mut renderer = Renderer::new(&device).unwrap();
    assert!(world.ray_traced_passes_active());
    assert_eq!(world.effective_shading_mode(), ShadingMode::Default);

    // Enough frames for the temporal passes (ReSTIR, denoisers, TAA) and the
    // irradiance cache to converge.
    let rt = render_frames(&device, &mut renderer, &mut world, 24);
    check_image(&rt, "renderer_rt.ppm");
    assert_no_validation_errors();

    // Ray-traced sun shadows.
    let shadowed = luminance(color_at(&rt, SHADOWED_GROUND));
    let lit = luminance(color_at(&rt, LIT_GROUND));
    eprintln!("ground luminance: shadowed {shadowed}, lit {lit}");
    assert!(
        shadowed < lit * 0.6,
        "no shadow: shadowed ground {shadowed} vs lit ground {lit}"
    );

    // The same scene without ray tracing: no shadows, and no bounce light
    // from the emissive cube.
    let mut renderer_off = Renderer::new(&device).unwrap();
    let mut world_off = WorldRenderer::new_with_options(
        EXTENT,
        EXTENT,
        &device,
        WorldRendererOptions {
            allow_ray_tracing: false,
            vertex_buffer_capacity: 4 * 1024 * 1024,
        },
    )
    .unwrap();
    build_scene(&mut world_off);
    let off = render_frames(&device, &mut renderer_off, &mut world_off, 6);
    let off_shadowed = luminance(color_at(&off, SHADOWED_GROUND));
    let off_lit = luminance(color_at(&off, LIT_GROUND));
    eprintln!("RT off ground luminance: 'shadowed' {off_shadowed}, lit {off_lit}");
    assert!(off_shadowed > off_lit * 0.8, "shadows without ray tracing");

    // Diffuse GI: the emissive (green) cube tints the ground next to it,
    // most visibly in its shadow, where the sun does not dominate.
    let near_rt = color_at(&rt, SHADOWED_GROUND);
    let near_off = color_at(&off, SHADOWED_GROUND);
    eprintln!(
        "ground near the emissive cube: RT {near_rt:?} (green ratio {}), RT off {near_off:?} ({})",
        green_ratio(near_rt),
        green_ratio(near_off)
    );
    assert!(
        green_ratio(near_rt) > green_ratio(near_off) * 1.05,
        "no green bounce light: RT {near_rt:?} vs RT off {near_off:?}"
    );

    // The GI alone, with the emissive cube's emission visible to the GI
    // rays (not added as lights): green next to the cube, and greener there
    // than on the open ground far from it.
    let mut renderer_gi = Renderer::new(&device).unwrap();
    let mut world_gi = ray_traced_world_with_lights(&device, false).unwrap();
    world_gi.settings_mut().debug.shading_mode = ShadingMode::DiffuseGi;
    let gi = render_frames(&device, &mut renderer_gi, &mut world_gi, 24);
    dump_ppm("renderer_rt_diffuse_gi.ppm", &gi.srgb);
    let gi_near = color_at(&gi, GROUND_NEAR_EMISSIVE);
    let gi_far = color_at(&gi, GROUND_FAR);
    eprintln!(
        "diffuse GI: near {gi_near:?} (green ratio {}), far {gi_far:?} ({})",
        green_ratio(gi_near),
        green_ratio(gi_far)
    );
    assert!(
        green_ratio(gi_near) > green_ratio(gi_far) * 1.2,
        "GI near {gi_near:?} vs far {gi_far:?}"
    );
    assert!(
        gi_near[1] > gi_near[0],
        "GI near the cube is not green: {gi_near:?}"
    );

    // The other debug views run.
    for mode in [
        ShadingMode::Reflections,
        ShadingMode::Ircache,
        ShadingMode::NoTextures,
    ] {
        world.settings_mut().debug.shading_mode = mode;
        let images = render_frames(&device, &mut renderer, &mut world, 2);
        assert!(images.hdr.iter().all(Option::is_some), "{mode:?}: NaN/Inf");
    }
    world.settings_mut().debug.shading_mode = ShadingMode::Default;
    world.settings_mut().debug.show_wrc = true;
    world.settings_mut().debug.wrc_see_through = true;
    let images = render_frames(&device, &mut renderer, &mut world, 2);
    assert!(images.hdr.iter().all(Option::is_some), "WRC views: NaN/Inf");
    assert_no_validation_errors();
}

#[test]
fn ray_traced_settings_take_effect() {
    let Some(device) = device() else { return };
    let Some(mut world) = ray_traced_world(&device) else {
        return;
    };
    let mut renderer = Renderer::new(&device).unwrap();

    // Hard shadows skip the denoiser; more spatial reuse with ray-traced
    // reservoir visibility; no reuse of the GI rays; a fixed irradiance
    // cache with a moving camera.
    {
        let s = world.settings_mut();
        s.sun.size_multiplier = 0.0;
        s.gi.rtdgi_spatial_reuse_passes = 3;
        s.gi.use_raytraced_reservoir_visibility = true;
        s.gi.ircache_scroll = false;
        s.reflections.reuse_rtdgi_rays = false;
    }
    let images = render_frames(&device, &mut renderer, &mut world, 8);
    check_image(&images, "renderer_rt_settings.ppm");
    let shadowed = luminance(color_at(&images, SHADOWED_GROUND));
    let lit = luminance(color_at(&images, LIT_GROUND));
    assert!(shadowed < lit * 0.6, "hard shadow {shadowed} vs {lit}");
    assert_no_validation_errors();
}

/// Mean absolute difference between horizontally adjacent pixels of the
/// lower half of the image (the ground): the noise of a path tracer.
fn ground_noise(images: &FrameImages) -> f32 {
    let mut sum = 0.0;
    let mut n = 0;
    for y in EXTENT[1] * 3 / 4..EXTENT[1] {
        for x in 1..EXTENT[0] {
            let a = luminance(images.hdr[(y * EXTENT[0] + x - 1) as usize].unwrap());
            let b = luminance(images.hdr[(y * EXTENT[0] + x) as usize].unwrap());
            sum += (a - b).abs();
            n += 1;
        }
    }
    sum / n as f32
}

#[test]
fn reference_path_tracer_accumulates() {
    let Some(device) = device() else { return };
    let Some(mut world) = ray_traced_world(&device) else {
        return;
    };
    let mut renderer = Renderer::new(&device).unwrap();
    world.settings_mut().render_mode = RenderMode::Reference;

    let first = render_frames(&device, &mut renderer, &mut world, 1);
    let many = render_frames(&device, &mut renderer, &mut world, 31);
    for images in [&first, &many] {
        assert!(images.hdr.iter().all(Option::is_some), "NaN/Inf");
    }
    let lum = |images: &FrameImages| {
        images
            .hdr
            .iter()
            .map(|c| luminance(c.unwrap()))
            .sum::<f32>()
            / images.hdr.len() as f32
    };
    let (noise_1, noise_32) = (ground_noise(&first), ground_noise(&many));
    eprintln!(
        "reference: mean luminance {} -> {}, ground noise {noise_1} -> {noise_32}",
        lum(&first),
        lum(&many)
    );
    assert!(lum(&many) > 0.02, "black reference image");
    assert!(
        noise_32 < noise_1 * 0.7,
        "no accumulation: noise {noise_1} -> {noise_32}"
    );
    dump_ppm("renderer_reference.ppm", &many.srgb);

    // Resetting restarts the accumulation: noisy again.
    world.reset_reference_accumulation();
    let reset = render_frames(&device, &mut renderer, &mut world, 1);
    let noise_reset = ground_noise(&reset);
    eprintln!("reference after reset: ground noise {noise_reset}");
    assert!(
        noise_reset > noise_32 * 1.3,
        "reset did not restart the accumulation"
    );
    assert_no_validation_errors();
}

#[test]
fn ray_tracing_scene_builds_acceleration_structures() {
    let Some(device) = device() else { return };
    if !device.ray_tracing_enabled() {
        eprintln!("skipping: no ray tracing");
        return;
    }
    let mut renderer = Renderer::new(&device).unwrap();
    let mut world = WorldRenderer::new_with_options(
        EXTENT,
        EXTENT,
        &device,
        WorldRendererOptions {
            allow_ray_tracing: true,
            vertex_buffer_capacity: 4 * 1024 * 1024,
        },
    )
    .unwrap();
    assert!(world.ray_tracing_enabled());
    let scene = build_scene(&mut world);
    for mesh in &scene.meshes {
        assert!(world.scene().mesh(*mesh).unwrap().blas.is_some());
    }
    // The TLAS is rebuilt every frame.
    let images = render_frames(&device, &mut renderer, &mut world, 3);
    check_image(&images, "renderer_rt_scene.ppm");
    assert_no_validation_errors();
}

#[test]
fn frame_constants_layout_is_filled() {
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();
    let mut world = WorldRenderer::new_with_options(
        [64, 64],
        [64, 64],
        &device,
        WorldRendererOptions {
            allow_ray_tracing: false,
            vertex_buffer_capacity: 1024 * 1024,
        },
    )
    .unwrap();
    // An empty scene: only the sky.
    let mut frame = frame_desc();
    frame.render_extent = [64, 64];
    renderer
        .prepare_frame(|rg| {
            let image = world.prepare_render_graph(rg, &frame).unwrap();
            rg.export(image, AccessType::Nothing);
        })
        .unwrap();
    let mut layout = FrameConstantsLayout::default();
    renderer
        .draw_frame(
            |constants| {
                layout = world.prepare_frame_constants(constants, &frame, 1.0 / 60.0);
                layout
            },
            &mut [],
        )
        .unwrap();
    world.retire_frame();
    assert_eq!(world.frame_idx(), 1);
    assert_ne!(
        layout.globals_offset,
        layout.instance_dynamic_parameters_offset
    );
    device.wait_idle().unwrap();
    assert_no_validation_errors();
}

#[test]
fn every_shader_passes_validation() {
    let Some(device) = device() else { return };
    let mut failures = Vec::new();
    for module in device.shader_library().modules {
        if module.stage != kajiya::backend::ShaderStage::Compute {
            continue;
        }
        let before = ERRORS.lock().unwrap().len();
        let result =
            device.create_compute_pipeline(&kajiya::backend::ComputePipelineDesc::new(module.name));
        let errors = ERRORS.lock().unwrap().split_off(before);
        if result.is_err() || !errors.is_empty() {
            failures.push((module.name, result.err().map(|e| e.to_string()), errors));
        }
    }

    let before = ERRORS.lock().unwrap().len();
    let result = device.create_raster_pipeline(&kajiya::passes::raster::gbuffer_pipeline_desc());
    let errors = ERRORS.lock().unwrap().split_off(before);
    if result.is_err() || !errors.is_empty() {
        failures.push((
            "G-buffer raster",
            result.err().map(|e| e.to_string()),
            errors,
        ));
    }
    // Every ray generation shader, in a pipeline with the miss shaders and
    // the hit group the renderer uses.
    if device.ray_tracing_enabled() {
        let mut ray_gen_count = 0;
        for module in device.shader_library().modules {
            if module.stage != kajiya::backend::ShaderStage::RayGen {
                continue;
            }
            ray_gen_count += 1;
            let before = ERRORS.lock().unwrap().len();
            let desc = kajiya::backend::RayTracingPipelineDesc::new(
                [kajiya::backend::ShaderSource::new(module.name)],
                [
                    kajiya::backend::ShaderSource::new("rt::gbuffer::gbuffer_rmiss"),
                    kajiya::backend::ShaderSource::new("rt::shadow::shadow_rmiss"),
                ],
                [kajiya::backend::ShaderSource::new(
                    "rt::gbuffer::gbuffer_rchit",
                )],
            )
            .max_pipeline_ray_recursion_depth(1);
            let result = device.create_ray_tracing_pipeline(&desc);
            let errors = ERRORS.lock().unwrap().split_off(before);
            if result.is_err() || !errors.is_empty() {
                failures.push((module.name, result.err().map(|e| e.to_string()), errors));
            }
        }
        assert!(
            ray_gen_count >= 12,
            "{ray_gen_count} ray generation shaders"
        );
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn prefix_scan_sums_a_million_ones() {
    use kajiya::passes::prefix_scan::{PREFIX_SCAN_ELEMENT_COUNT, inclusive_prefix_scan_u32_1m};
    let Some(device) = device() else { return };
    let mut renderer = Renderer::new(&device).unwrap();
    let ones = vec![1u32; PREFIX_SCAN_ELEMENT_COUNT];
    let buffer = Arc::new(
        device
            .create_buffer(
                BufferDesc::new_gpu_to_cpu(
                    PREFIX_SCAN_ELEMENT_COUNT * 4,
                    BufferUsage::STORAGE | BufferUsage::TRANSFER_DST,
                ),
                "prefix scan input",
                Some(bytemuck::cast_slice(&ones)),
            )
            .unwrap(),
    );
    renderer
        .prepare_frame(|rg| {
            let mut input = rg.import(buffer.clone(), AccessType::Nothing);
            inclusive_prefix_scan_u32_1m(rg, &mut input);
            rg.export(input, AccessType::HostRead);
        })
        .unwrap();
    let output = renderer
        .draw_frame(|_| FrameConstantsLayout::default(), &mut [])
        .unwrap();
    device.wait_for_submission(output.submission).unwrap();

    let sums: &[u32] = bytemuck::cast_slice(buffer.mapped_slice().unwrap());
    for i in [
        0usize,
        1,
        511,
        512,
        1023,
        1024,
        5000,
        PREFIX_SCAN_ELEMENT_COUNT - 1,
    ] {
        assert_eq!(sums[i], i as u32 + 1, "element {i}");
    }
    assert!(sums.windows(2).all(|w| w[1] == w[0] + 1));
    assert_no_validation_errors();
}
