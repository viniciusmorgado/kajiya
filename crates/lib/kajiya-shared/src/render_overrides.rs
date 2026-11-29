/// Bits of [`RenderOverrides::flags`].
pub mod render_override_flags {
    pub const FORCE_FACE_NORMALS: u32 = 1 << 0;
    pub const NO_NORMAL_MAPS: u32 = 1 << 1;
    pub const FLIP_NORMAL_MAP_YZ: u32 = 1 << 2;
    pub const NO_METAL: u32 = 1 << 3;
}

/// Debug overrides of material inputs, applied by every shader that reads
/// materials.
#[repr(C, align(16))]
#[derive(Copy, Clone, PartialEq, Debug)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct RenderOverrides {
    pub flags: u32,
    pub material_roughness_scale: f32,
    pub pad0: u32,
    pub pad1: u32,
}

impl Default for RenderOverrides {
    fn default() -> Self {
        Self {
            flags: 0,
            material_roughness_scale: 1.0,
            pad0: 0,
            pad1: 0,
        }
    }
}

impl RenderOverrides {
    pub fn has_flag(&self, flag: u32) -> bool {
        (self.flags & flag) != 0
    }

    pub fn set_flag(&mut self, flag: u32, value: bool) {
        if value {
            self.flags |= flag;
        } else {
            self.flags &= !flag;
        }
    }
}
