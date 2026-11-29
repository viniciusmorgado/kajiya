# Working on Rust shaders

Every shader of kajiya is written in Rust and compiled to SPIR-V with
[Rust-GPU](https://github.com/Rust-GPU/rust-gpu). There are no HLSL or GLSL
sources, and no compiled SPIR-V is kept in the repository.

## Layout

- [`crates/lib/kajiya-shaders`](../crates/lib/kajiya-shaders): the shader
  crate. One module per pass family (`taa`, `rtdgi`, `ircache`, ...); each
  entry point is referenced by its full path, e.g. `"taa::taa::taa_cs"`.
- [`crates/lib/kajiya-shared`](../crates/lib/kajiya-shared): the structs,
  constants and math shared by the CPU and the GPU. The renderer and the
  shaders compile the same code, so a constant block has a single
  definition.
- [`crates/lib/kajiya-shader-builder`](../crates/lib/kajiya-shader-builder):
  compiles the shader crate, reflects every entry point (stage, workgroup
  size, descriptor bindings, push constants) and writes the SPIR-V modules
  plus a generated table the renderer loads its pipelines from.

The shader crate and the builder need the nightly toolchain Rust-GPU is built
against. It is pinned in
[`crates/lib/kajiya-shader-builder/rust-toolchain.toml`](../crates/lib/kajiya-shader-builder/rust-toolchain.toml),
so each of them is a workspace of its own, while the rest of kajiya builds on
stable.

## Building

Nothing to do by hand: the build script of the `kajiya` crate runs the shader
builder, and `rustup` installs the pinned nightly (with `rust-src`,
`rustc-dev` and `llvm-tools`) on first use. The compiled shaders land in the
crate's `OUT_DIR` and are embedded in the binary. The nested builds keep their
artifacts in the workspace `target/` directory, so they are incremental.

The builder can also be run directly, e.g. to inspect the output:

```
cargo run --release --manifest-path crates/lib/kajiya-shader-builder/Cargo.toml -- --out-dir <dir>
```

Set `KAJIYA_SHADER_TARGET_DIR` to move the nested build artifacts elsewhere.

## Adding a pass

1. Write the entry point in `kajiya-shaders/src/<family>/`. Bindings of set 0
   follow the order in which the pass binds its resources; immutable samplers
   use bindings 32 and up and are named `sampler_<spec>` (e.g.
   `sampler_llr`). Set 1 is the bindless set, set 2 the frame constants and
   set 3 the TLAS.
2. Put its constant block in `kajiya-shared` (`passes::<family>`), as a
   `#[repr(C)]` struct.
3. Record it from the renderer with
   `SimpleRenderPass::new_compute(rg.add_pass("name"), "<family>::<file>::<entry>")`.

The next `cargo build` recompiles the shaders.
