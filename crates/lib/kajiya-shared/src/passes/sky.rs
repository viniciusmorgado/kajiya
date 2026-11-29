//! Constants of the sky and image-based lighting passes (`sky::*`,
//! `ibl::*`).

/// Face width of the procedural sky cube map.
pub const SKY_CUBE_WIDTH: u32 = 64;
/// Face width of the convolved (diffuse) sky cube map.
pub const CONVOLVED_SKY_CUBE_WIDTH: u32 = 16;
/// Face width of the cube map an IBL image is projected onto.
pub const IBL_CUBE_WIDTH: u32 = 1024;

/// Constants of the passes that write a cube map: the face width.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct CubeConstants {
    pub face_width: u32,
    pub pad: [u32; 3],
}

impl CubeConstants {
    pub fn new(face_width: u32) -> Self {
        Self {
            face_width,
            pad: [0; 3],
        }
    }
}
