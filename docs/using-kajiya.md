# Using `kajiya` as a crate

_Please note that the project is experimental. Shipping games/apps is not one of its current goals, and is not actively supported._

`kajiya` is not currently published on `crates.io`. It can be used as a git
or path dependency; the build compiles its Rust-GPU shaders (see
[Working on Rust shaders](rust-shaders.md)), which needs `rustup`.

Documentation is currently scarce, meaning that it's best to follow examples (see [`crates/bin/hello`](../crates/bin/hello)).

## Crates

- `kajiya`: the world renderer. Meshes are handed over as CPU data
  (`MeshData`, `TextureData`); the renderer re-exports its building blocks as
  `kajiya::backend` (the Vulkan device), `kajiya::rg` (the render graph) and
  `kajiya::shared` (the types shared with the shaders).
- `kajiya-asset`: loads glTF 2.0 meshes into `MeshData`, and `.hdr` / `.exr`
  environments for image-based lighting.
- `kajiya-simple`: a window and a main loop. With the `egui` feature, the
  frame callback can draw an egui interface over the image.
- `kajiya-egui`: the egui renderer on the render graph, for applications
  with their own main loop.

## A minimal application

```rust
use kajiya::AddMeshOptions;
use kajiya_simple::*;

fn main() -> anyhow::Result<()> {
    let mut kajiya = SimpleMainLoop::builder()
        .resolution([1280, 720])
        .build(WindowAttributes::default().with_title("my app"))?;

    let mesh = kajiya_asset::load_gltf("my_mesh.glb", 1.0)?;
    let mesh = kajiya.world_renderer.add_mesh(&mesh, AddMeshOptions::new())?;
    kajiya.world_renderer.add_instance(mesh, Affine3A::IDENTITY)?;

    kajiya.run(|ctx| WorldFrameDesc {
        camera_matrices: (Vec3::new(0.0, 1.0, 4.0), Quat::IDENTITY).through(&CameraLens {
            aspect_ratio: ctx.aspect_ratio(),
            ..Default::default()
        }),
        render_extent: ctx.render_extent,
        sun_direction: Vec3::new(1.0, 1.0, 0.5).normalize(),
    })
}
```

Applications with their own window and loop can drive the renderer directly:
create a `kajiya::backend::Device` with `kajiya::shader_library::library()`,
a `kajiya::rg::Renderer` and a `kajiya::WorldRenderer`, then record
`WorldRenderer::prepare_render_graph` and `kajiya::passes::output::final_blit`
into each frame (see the documentation of the `kajiya` crate).

# Larger examples

* [Cornell McRay t'Racing](https://github.com/h3r2tic/cornell-mcray) -- a simple racing game (written against the original kajiya API)
