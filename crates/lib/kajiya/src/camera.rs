//! Building [`CameraMatrices`] from a lens and a camera position/rotation.
//!
//! Derived from kajiya's `camera.rs` (Embark Studios, MIT OR Apache-2.0).
//! The projection is infinite reverse-Z: the near plane maps to depth 1 and
//! infinity to 0.

use crate::shared::camera::CameraMatrices;
use glam::{Mat4, Quat, Vec3, Vec4};

/// Projection parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraLens {
    pub near_plane_distance: f32,
    /// Width over height.
    pub aspect_ratio: f32,
    /// Vertical field of view, in degrees.
    pub vertical_fov: f32,
}

impl Default for CameraLens {
    fn default() -> Self {
        Self {
            near_plane_distance: 0.01,
            aspect_ratio: 1.0,
            vertical_fov: 52.0,
        }
    }
}

pub struct CameraLensMatrices {
    pub view_to_clip: Mat4,
    pub clip_to_view: Mat4,
}

impl CameraLens {
    pub fn calc_matrices(&self) -> CameraLensMatrices {
        let fov = self.vertical_fov.to_radians();
        let znear = self.near_plane_distance;

        let h = (0.5 * fov).cos() / (0.5 * fov).sin();
        let w = h / self.aspect_ratio;

        let view_to_clip = Mat4::from_cols(
            Vec4::new(w, 0.0, 0.0, 0.0),
            Vec4::new(0.0, h, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, -1.0),
            Vec4::new(0.0, 0.0, znear, 0.0),
        );
        let clip_to_view = Mat4::from_cols(
            Vec4::new(1.0 / w, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0 / h, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0 / znear),
            Vec4::new(0.0, 0.0, -1.0, 0.0),
        );

        CameraLensMatrices {
            view_to_clip,
            clip_to_view,
        }
    }
}

/// Where the camera is: world-to-view and its inverse.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraBodyMatrices {
    pub world_to_view: Mat4,
    pub view_to_world: Mat4,
}

impl CameraBodyMatrices {
    /// A camera at `position` looking down its local -Z, rotated by
    /// `rotation`.
    pub fn from_position_rotation(position: Vec3, rotation: Quat) -> Self {
        let view_to_world = Mat4::from_translation(position) * Mat4::from_quat(rotation);
        let world_to_view =
            Mat4::from_quat(rotation.conjugate()) * Mat4::from_translation(-position);
        Self {
            world_to_view,
            view_to_world,
        }
    }

    /// A camera at `eye` looking at `target`, with +Y up.
    pub fn look_at(eye: Vec3, target: Vec3) -> Self {
        let forward = (target - eye).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let view_to_world = Mat4::from_cols(
            right.extend(0.0),
            up.extend(0.0),
            (-forward).extend(0.0),
            eye.extend(1.0),
        );
        Self {
            world_to_view: view_to_world.inverse(),
            view_to_world,
        }
    }
}

pub trait IntoCameraBodyMatrices {
    fn into_camera_body_matrices(self) -> CameraBodyMatrices;
}

impl IntoCameraBodyMatrices for CameraBodyMatrices {
    fn into_camera_body_matrices(self) -> CameraBodyMatrices {
        self
    }
}

impl IntoCameraBodyMatrices for (Vec3, Quat) {
    fn into_camera_body_matrices(self) -> CameraBodyMatrices {
        CameraBodyMatrices::from_position_rotation(self.0, self.1)
    }
}

/// `(position, rotation).through(&lens)` → [`CameraMatrices`].
pub trait LookThroughCamera {
    fn through(self, lens: &CameraLens) -> CameraMatrices;
}

impl<T: IntoCameraBodyMatrices> LookThroughCamera for T {
    fn through(self, lens: &CameraLens) -> CameraMatrices {
        let body = self.into_camera_body_matrices();
        let lens = lens.calc_matrices();
        CameraMatrices {
            view_to_clip: lens.view_to_clip,
            clip_to_view: lens.clip_to_view,
            world_to_view: body.world_to_view,
            view_to_world: body.view_to_world,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_z_projection() {
        let lens = CameraLens {
            aspect_ratio: 16.0 / 9.0,
            ..Default::default()
        };
        let m = lens.calc_matrices();
        assert!((m.view_to_clip * m.clip_to_view).abs_diff_eq(Mat4::IDENTITY, 1e-4));

        let project = |z: f32| {
            let p = m.view_to_clip * Vec4::new(0.0, 0.0, z, 1.0);
            p.z / p.w
        };
        assert!((project(-lens.near_plane_distance) - 1.0).abs() < 1e-5);
        assert!(project(-1000.0) < 1e-4 && project(-1000.0) > 0.0);
    }

    #[test]
    fn look_at_faces_the_target() {
        let cam = CameraBodyMatrices::look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO)
            .through(&CameraLens::default());
        assert!((cam.eye_position() - Vec3::new(0.0, 0.0, 5.0)).length() < 1e-5);
        assert!(cam.eye_direction().abs_diff_eq(Vec3::NEG_Z, 1e-5));

        let rotated = (
            Vec3::ZERO,
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
        )
            .through(&CameraLens::default());
        assert!(rotated.eye_direction().abs_diff_eq(Vec3::NEG_X, 1e-5));
    }
}
