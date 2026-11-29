use crate::constants::IRCACHE_CASCADE_COUNT;
use crate::glam::{IVec4, UVec2, Vec3, Vec4, Vec4Swizzles};
use crate::ray_cone::RayCone;
use crate::render_overrides::RenderOverrides;
use crate::view_constants::ViewConstants;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

#[repr(C, align(16))]
#[derive(Copy, Clone, Default, Debug)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct IrcacheCascadeConstants {
    pub origin: IVec4,
    pub voxels_scrolled_this_frame: IVec4,
}

/// Uniform buffer bound at set 2, binding 0 for every pass.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct FrameConstants {
    pub view_constants: ViewConstants,

    pub sun_direction: Vec4,

    pub frame_index: u32,
    pub delta_time_seconds: f32,
    pub sun_angular_radius_cos: f32,
    pub triangle_light_count: u32,

    pub sun_color_multiplier: Vec4,
    pub sky_ambient: Vec4,

    pub pre_exposure: f32,
    pub pre_exposure_prev: f32,
    pub pre_exposure_delta: f32,
    pub pad0: f32,

    pub render_overrides: RenderOverrides,

    pub ircache_grid_center: Vec4,
    pub ircache_cascades: [IrcacheCascadeConstants; IRCACHE_CASCADE_COUNT],
}

/// Sub-pixel of each 2x2 quad that half-resolution passes use, cycled over
/// frames (HLSL `hi_px_subpixels`).
pub const HI_PX_SUBPIXELS: [UVec2; 4] = [
    UVec2::new(1, 1),
    UVec2::new(1, 0),
    UVec2::new(0, 0),
    UVec2::new(0, 1),
];

/// Whether half-resolution passes jitter their sub-pixel over frames.
pub const USE_HALFRES_SUBSAMPLE_JITTERING: bool = true;

/// Helpers of kajiya's `frame_constants.hlsl`, which there read the global
/// `frame_constants` buffer.
impl FrameConstants {
    pub fn eye_position(&self) -> Vec3 {
        self.view_constants.eye_position()
    }

    pub fn prev_eye_position(&self) -> Vec3 {
        self.view_constants.prev_eye_position()
    }

    pub fn direction_view_to_world(&self, v: Vec3) -> Vec3 {
        (self.view_constants.view_to_world * v.extend(0.0)).xyz()
    }

    pub fn direction_world_to_view(&self, v: Vec3) -> Vec3 {
        (self.view_constants.world_to_view * v.extend(0.0)).xyz()
    }

    pub fn position_world_to_view(&self, v: Vec3) -> Vec3 {
        (self.view_constants.world_to_view * v.extend(1.0)).xyz()
    }

    pub fn position_view_to_world(&self, v: Vec3) -> Vec3 {
        (self.view_constants.view_to_world * v.extend(1.0)).xyz()
    }

    /// World position → clip space (after the perspective divide).
    pub fn position_world_to_clip(&self, v: Vec3) -> Vec3 {
        let p =
            self.view_constants.view_to_clip * (self.view_constants.world_to_view * v.extend(1.0));
        p.xyz() / p.w
    }

    /// World position → jittered clip space (after the perspective divide).
    pub fn position_world_to_sample(&self, v: Vec3) -> Vec3 {
        let p = self.view_constants.view_to_sample
            * (self.view_constants.world_to_view * v.extend(1.0));
        p.xyz() / p.w
    }

    /// Spread angle of the cone through one pixel of an image
    /// `image_height` pixels tall.
    pub fn pixel_cone_spread_angle_from_image_height(&self, image_height: f32) -> f32 {
        // HLSL `clip_to_view._11`: row 0, column 0.
        (2.0 * self.view_constants.clip_to_view.x_axis.x / image_height).atan()
    }

    pub fn pixel_ray_cone_from_image_height(&self, image_height: f32) -> RayCone {
        RayCone::from_spread_angle(self.pixel_cone_spread_angle_from_image_height(image_height))
    }

    /// HLSL `HALFRES_SUBSAMPLE_INDEX`.
    pub fn halfres_subsample_index(&self) -> usize {
        if USE_HALFRES_SUBSAMPLE_JITTERING {
            (self.frame_index & 3) as usize
        } else {
            0
        }
    }

    /// HLSL `HALFRES_SUBSAMPLE_OFFSET`.
    pub fn halfres_subsample_offset(&self) -> UVec2 {
        HI_PX_SUBPIXELS[self.halfres_subsample_index()]
    }
}
