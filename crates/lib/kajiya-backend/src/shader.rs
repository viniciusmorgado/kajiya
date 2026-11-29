//! Compiled shader modules and their resource interface.
//!
//! Shaders are compiled offline by the shader builder. For every entry point
//! it records a [`ShaderModuleInfo`]: the SPIR-V, the stage, the compute
//! workgroup size and the descriptor bindings found by reflection. Pipelines
//! are created from that table; nothing is reflected or compiled at runtime.

use crate::pipeline::ShaderStage;

/// Names a shader entry point, e.g. `ShaderSource::new("post::blur::blur_cs")`.
///
/// The name is the path of the entry point's definition inside the shader
/// crate (`module::submodule::function`), or `slang/<file>::<entry>` for
/// Slang fallbacks.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct ShaderSource {
    pub entry: String,
}

impl ShaderSource {
    pub fn new(entry: impl Into<String>) -> Self {
        Self {
            entry: entry.into(),
        }
    }
}

impl From<&str> for ShaderSource {
    fn from(entry: &str) -> Self {
        Self::new(entry)
    }
}

/// What kind of resource a binding expects.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum DescriptorKind {
    Sampler,
    SampledImage,
    StorageImage,
    UniformBuffer,
    /// A uniform buffer bound with a dynamic offset (per-frame constants).
    UniformBufferDynamic,
    StorageBuffer,
    /// A storage buffer bound with a dynamic offset; by convention the
    /// shader variable name ends in `_dyn`.
    StorageBufferDynamic,
    UniformTexelBuffer,
    StorageTexelBuffer,
    AccelerationStructure,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum DescriptorCount {
    One,
    Array(u32),
    /// Unbounded (bindless) array.
    Runtime,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct DescriptorBinding {
    pub binding: u32,
    pub kind: DescriptorKind,
    pub count: DescriptorCount,
    /// Name of the shader variable, used for immutable sampler lookup and
    /// error messages.
    pub name: &'static str,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct DescriptorSetInfo {
    pub set: u32,
    pub bindings: &'static [DescriptorBinding],
}

/// One compiled entry point.
#[derive(Clone, Copy, Debug)]
pub struct ShaderModuleInfo {
    /// Entry name, as used by [`ShaderSource`].
    pub name: &'static str,
    /// Entry point name inside the SPIR-V module.
    pub entry_point: &'static str,
    pub stage: ShaderStage,
    pub spirv: &'static [u8],
    /// Compute workgroup size; `[0; 3]` for other stages.
    pub workgroup_size: [u32; 3],
    pub descriptor_sets: &'static [DescriptorSetInfo],
    /// Size of the push constant block, in bytes.
    pub push_constants_bytes: u32,
}

impl ShaderModuleInfo {
    pub fn set(&self, set: u32) -> Option<&DescriptorSetInfo> {
        self.descriptor_sets.iter().find(|s| s.set == set)
    }
}

/// A table of compiled shaders, searched by entry name.
#[derive(Clone, Copy)]
pub struct ShaderLibrary {
    pub modules: &'static [ShaderModuleInfo],
}

impl ShaderLibrary {
    pub fn get(&self, name: &str) -> Option<&'static ShaderModuleInfo> {
        self.modules.iter().find(|m| m.name == name)
    }
}
