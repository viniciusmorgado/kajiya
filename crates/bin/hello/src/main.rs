//! A minimal kajiya application: loads the bundled car and spins it.
//!
//! Run from the repository root: `cargo run --bin hello --release`.

use kajiya::AddMeshOptions;
use kajiya_simple::*;

fn main() -> anyhow::Result<()> {
    let mut kajiya = SimpleMainLoop::builder()
        .resolution([1920, 1080])
        .build(WindowAttributes::default().with_title("hello-kajiya"))?;

    let camera = (
        Vec3::new(0.0, 1.0, 2.5),
        Quat::from_rotation_x(-18.0f32.to_radians()),
    );

    let car = kajiya_asset::load_gltf("assets/meshes/336_lrm/scene.gltf", 0.01)?;
    let car_mesh = kajiya
        .world_renderer
        .add_mesh(&car, AddMeshOptions::new())?;
    let car_inst = kajiya
        .world_renderer
        .add_instance(car_mesh, Affine3A::IDENTITY)?;

    let mut car_rot = 0.0f32;

    kajiya.run(move |ctx| {
        car_rot += 0.5 * ctx.dt_filtered;
        let _ = ctx.world_renderer.set_instance_transform(
            car_inst,
            Affine3A::from_rotation_translation(Quat::from_rotation_y(car_rot), Vec3::ZERO),
        );

        let lens = CameraLens {
            aspect_ratio: ctx.aspect_ratio(),
            ..Default::default()
        };

        WorldFrameDesc {
            camera_matrices: camera.through(&lens),
            render_extent: ctx.render_extent,
            sun_direction: Vec3::new(4.0, 1.0, 1.0).normalize(),
        }
    })
}
