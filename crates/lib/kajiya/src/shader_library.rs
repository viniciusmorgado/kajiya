//! The compiled shader library.
//!
//! The build script (`build.rs`) runs `kajiya-shader-builder`, which
//! compiles `kajiya-shaders` with Rust-GPU, reflects every entry point and
//! writes the SPIR-V modules and `shader_table.rs` into `OUT_DIR`. The table
//! is included here, with every module embedded in the binary.

use kajiya_backend::ShaderLibrary;

#[rustfmt::skip]
#[allow(clippy::all)]
mod shader_table {
    include!(concat!(env!("OUT_DIR"), "/shader_table.rs"));
}

/// Every compiled entry point.
pub fn library() -> ShaderLibrary {
    ShaderLibrary {
        modules: shader_table::MODULES,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_module_is_valid_spirv() {
        let library = library();
        assert!(!library.modules.is_empty());
        for module in library.modules {
            assert!(module.spirv.len() >= 20, "{}", module.name);
            assert_eq!(
                &module.spirv[..4],
                &0x0723_0203u32.to_le_bytes(),
                "{}",
                module.name
            );
        }
    }
}
