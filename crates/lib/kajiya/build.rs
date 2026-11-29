//! Build script of the renderer.
//!
//! - Compiles the Rust-GPU shaders (`kajiya-shaders`) by running
//!   `kajiya-shader-builder` on the nightly toolchain pinned in its
//!   `rust-toolchain.toml` (rustup installs it on first use). The SPIR-V
//!   modules and the generated `shader_table.rs` land in `OUT_DIR`; nothing
//!   compiled is kept in the repository.
//! - Decodes the blue noise texture the renderer embeds.
//!
//! The nested builds keep their artifacts in the workspace's target
//! directory (`kajiya-shader-builder/` and `kajiya-shaders/` next to the
//! profile directories), so they are incremental across builds.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let lib_dir = manifest_dir.join("..");

    decode_blue_noise(
        &manifest_dir.join("../../../assets/images/bluenoise/256_256/LDR_RGBA_0.png"),
        &out_dir.join("bluenoise_256_ldr_rgba_0.bin"),
    );

    for path in [
        "kajiya-shaders/src",
        "kajiya-shaders/Cargo.toml",
        "kajiya-shaders/Cargo.lock",
        "kajiya-shared/src",
        "kajiya-shared/Cargo.toml",
        "kajiya-shader-builder/src",
        "kajiya-shader-builder/Cargo.toml",
        "kajiya-shader-builder/Cargo.lock",
        "kajiya-shader-builder/rust-toolchain.toml",
    ] {
        println!("cargo:rerun-if-changed={}", lib_dir.join(path).display());
    }
    println!("cargo:rerun-if-env-changed=KAJIYA_SHADER_TARGET_DIR");

    build_shaders(&lib_dir.join("kajiya-shader-builder"), &out_dir);
}

/// `OUT_DIR` is `<target>/[<triple>/]<profile>/build/<pkg>-<hash>/out`;
/// the nested builds go next to `<profile>`, unless
/// `KAJIYA_SHADER_TARGET_DIR` says otherwise.
fn nested_target_dir(out_dir: &Path) -> PathBuf {
    if let Some(dir) = env::var_os("KAJIYA_SHADER_TARGET_DIR") {
        return PathBuf::from(dir);
    }
    out_dir
        .ancestors()
        .nth(4)
        .map(Path::to_owned)
        .unwrap_or_else(|| out_dir.join("nested"))
}

fn build_shaders(builder_dir: &Path, out_dir: &Path) {
    let target_dir = nested_target_dir(out_dir);

    let mut cmd = Command::new(env::var_os("KAJIYA_CARGO").unwrap_or_else(|| "cargo".into()));
    // The builder runs on its own toolchain: drop everything the outer cargo
    // and rustup set for this build, so the nested cargo picks up
    // `rust-toolchain.toml` and its own settings.
    for (key, _) in env::vars_os() {
        let Some(key) = key.to_str() else { continue };
        let inherited = key.starts_with("CARGO_")
            && !matches!(key, "CARGO_HOME")
            && !key.starts_with("CARGO_NET_")
            && !key.starts_with("CARGO_HTTP_")
            && !key.starts_with("CARGO_REGISTRIES_")
            && !key.starts_with("CARGO_REGISTRY_");
        if inherited
            || matches!(
                key,
                "CARGO"
                    | "RUSTUP_TOOLCHAIN"
                    | "RUSTC"
                    | "RUSTC_WRAPPER"
                    | "RUSTC_WORKSPACE_WRAPPER"
                    | "RUSTDOC"
                    | "RUSTFLAGS"
                    | "RUSTDOCFLAGS"
                    | "OUT_DIR"
                    | "TARGET"
                    | "HOST"
                    | "PROFILE"
                    | "OPT_LEVEL"
                    | "DEBUG"
                    | "NUM_JOBS"
                    | "RUSTC_LINKER"
            )
        {
            cmd.env_remove(key);
        }
    }

    let status = cmd
        .current_dir(builder_dir)
        .arg("run")
        .arg("--release")
        .arg("--locked")
        .arg("--target-dir")
        .arg(target_dir.join("kajiya-shader-builder"))
        .arg("--")
        .arg("--out-dir")
        .arg(out_dir)
        .arg("--target-dir")
        .arg(target_dir.join("kajiya-shaders"))
        .status()
        .unwrap_or_else(|err| panic!("failed to run cargo for kajiya-shader-builder: {err}"));

    if !status.success() {
        panic!(
            "kajiya-shader-builder failed ({status}); the shaders need the Rust-GPU \
             nightly toolchain from {} (installed by rustup)",
            builder_dir.join("rust-toolchain.toml").display()
        );
    }
}

fn decode_blue_noise(png_path: &Path, out_path: &Path) {
    println!("cargo:rerun-if-changed={}", png_path.display());
    let file =
        std::fs::File::open(png_path).unwrap_or_else(|err| panic!("{}: {err}", png_path.display()));
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info().expect("blue noise PNG header");
    let mut texels = vec![0; reader.output_buffer_size().expect("blue noise PNG size")];
    let info = reader.next_frame(&mut texels).expect("blue noise PNG data");
    assert_eq!(
        (info.width, info.height, info.color_type, info.bit_depth),
        (256, 256, png::ColorType::Rgba, png::BitDepth::Eight),
        "{} must be a 256x256 RGBA8 image",
        png_path.display()
    );
    texels.truncate(info.buffer_size());
    std::fs::write(out_path, texels).unwrap();
}
