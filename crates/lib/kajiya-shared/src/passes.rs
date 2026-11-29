//! Constant blocks of individual render passes.
//!
//! kajiya passed tuples to its HLSL constant buffers and relied on HLSL
//! packing rules; here every pass gets a named `#[repr(C)]` struct that both
//! the pass (CPU) and its shader (GPU) use. Each pass family has its own
//! submodule, mirroring the renderer's `passes`; the larger families have a
//! file of their own in `passes/`.

pub mod dof;
pub mod half_res;
pub mod ircache;
pub mod lighting;
pub mod lut;
pub mod post;
pub mod prefix_scan;
pub mod reprojection;
pub mod rtdgi;
pub mod rtr;
pub mod shadow_denoise;
pub mod sky;
pub mod ssgi;
pub mod taa;
pub mod wrc;

pub mod raster {
    use crate::glam::{Vec3, Vec4};

    /// Push constants of the G-buffer raster pass.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    #[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
    pub struct RasterConstants {
        /// Index of the instance in the frame's instance list (and in
        /// `instance_transforms_dyn` / `instance_dynamic_parameters_dyn`).
        pub draw_index: u32,
        /// Index of the mesh in the bindless mesh buffer.
        pub mesh_index: u32,
    }

    /// Object-to-world transforms of one instance, this frame and the
    /// previous one, as the rows of 3x4 matrices (HLSL `row_major float3x4`).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    #[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
    pub struct InstanceTransform {
        pub current: [Vec4; 3],
        pub previous: [Vec4; 3],
    }

    /// `rows * p` for the rows of a 3x4 matrix and a homogeneous `p`.
    fn mul_rows(rows: &[Vec4; 3], p: Vec4) -> Vec3 {
        Vec3::new(rows[0].dot(p), rows[1].dot(p), rows[2].dot(p))
    }

    impl InstanceTransform {
        /// Rows of a 3x4 matrix from a column-major 3x3 linear part and a
        /// translation.
        pub fn rows(x_axis: Vec3, y_axis: Vec3, z_axis: Vec3, translation: Vec3) -> [Vec4; 3] {
            [
                Vec4::new(x_axis.x, y_axis.x, z_axis.x, translation.x),
                Vec4::new(x_axis.y, y_axis.y, z_axis.y, translation.y),
                Vec4::new(x_axis.z, y_axis.z, z_axis.z, translation.z),
            ]
        }

        pub fn transform_point(&self, p: Vec3) -> Vec3 {
            mul_rows(&self.current, p.extend(1.0))
        }

        pub fn transform_vector(&self, v: Vec3) -> Vec3 {
            mul_rows(&self.current, v.extend(0.0))
        }

        pub fn prev_transform_point(&self, p: Vec3) -> Vec3 {
            mul_rows(&self.previous, p.extend(1.0))
        }
    }
}

pub mod common {
    use crate::glam::Vec4;

    /// Constants of passes that only need one image size (usually their
    /// output): `(width, height, 1/width, 1/height)`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    #[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
    pub struct ExtentConstants {
        pub output_tex_size: Vec4,
    }

    /// Constants of passes that need their input and output sizes, each
    /// `(width, height, 1/width, 1/height)`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    #[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
    pub struct InputOutputExtentConstants {
        pub input_tex_size: Vec4,
        pub output_tex_size: Vec4,
    }
}

pub mod motion_blur {
    use crate::glam::Vec4;

    /// Constants of `motion_blur::motion_blur_cs`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    #[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
    pub struct MotionBlurConstants {
        pub depth_tex_size: Vec4,
        pub output_tex_size: Vec4,
        pub motion_blur_scale: f32,
        pub pad: [u32; 3],
    }
}

pub mod output {
    use crate::glam::Vec4;

    /// Constants of `output::final_blit_cs`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    #[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
    pub struct FinalBlitConstants {
        pub main_tex_size: Vec4,
        pub output_tex_size: Vec4,
    }
}

pub mod ui {
    use crate::glam::Vec2;

    /// Push constants of `ui::egui::egui_vs` and `ui::egui::egui_fs`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    #[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
    pub struct EguiConstants {
        /// Target size in points (pixels / pixels per point).
        pub screen_size_points: Vec2,
        /// 1: sample the texture with a nearest filter; 0: linear.
        pub nearest_filter: u32,
        /// 1: the target has an sRGB format, so the shader outputs linear
        /// values for the hardware to encode; 0: the target is UNORM and
        /// receives egui's gamma-space colors unchanged.
        pub linear_output: u32,
    }
}
