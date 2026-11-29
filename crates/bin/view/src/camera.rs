//! A first-person camera rig: a position and yaw/pitch driven by input,
//! followed by an exponentially smoothed transform.

use kajiya_simple::{EulerRot, Quat, Vec3};

pub struct CameraRig {
    /// Where the input moved the camera.
    pub position: Vec3,
    /// Degrees around +Y.
    yaw_degrees: f32,
    /// Degrees around the camera's +X, in `[-90, 90]`.
    pitch_degrees: f32,
    /// Seconds-ish it takes the smoothed transform to catch up; 0 disables
    /// smoothing.
    pub position_smoothness: f32,
    pub rotation_smoothness: f32,
    /// The smoothed transform the frame is rendered with.
    pub final_position: Vec3,
    pub final_rotation: Quat,
}

impl CameraRig {
    pub fn new(position: Vec3, rotation: Quat) -> Self {
        let mut rig = Self {
            position,
            yaw_degrees: 0.0,
            pitch_degrees: 0.0,
            position_smoothness: 1.0,
            rotation_smoothness: 1.0,
            final_position: position,
            final_rotation: rotation,
        };
        rig.set_rotation_quat(rotation);
        rig.final_rotation = rig.rotation();
        rig
    }

    /// The unsmoothed rotation.
    pub fn rotation(&self) -> Quat {
        Quat::from_euler(
            EulerRot::YXZ,
            self.yaw_degrees.to_radians(),
            self.pitch_degrees.to_radians(),
            0.0,
        )
    }

    pub fn set_rotation_quat(&mut self, rotation: Quat) {
        let (yaw, pitch, _roll) = rotation.normalize().to_euler(EulerRot::YXZ);
        self.yaw_degrees = yaw.to_degrees();
        self.pitch_degrees = pitch.to_degrees().clamp(-90.0, 90.0);
    }

    /// Looks along `direction` (right-handed, the camera looks down -Z).
    pub fn look_along(&mut self, direction: Vec3) {
        let d = direction.normalize_or(-Vec3::Z);
        self.yaw_degrees = (-d.x).atan2(-d.z).to_degrees();
        self.pitch_degrees = d.y.clamp(-1.0, 1.0).asin().to_degrees();
    }

    pub fn rotate_yaw_pitch(&mut self, yaw_degrees: f32, pitch_degrees: f32) {
        self.yaw_degrees = (self.yaw_degrees + yaw_degrees) % 720.0;
        self.pitch_degrees = (self.pitch_degrees + pitch_degrees).clamp(-90.0, 90.0);
    }

    pub fn translate(&mut self, delta: Vec3) {
        self.position += delta;
    }

    /// Moves the smoothed transform towards the input one.
    pub fn update(&mut self, dt: f32) {
        // How fast smoothing catches up: higher means snappier at the same
        // smoothness value.
        const SMOOTHNESS_MULT: f32 = 8.0;
        let interp = |smoothness: f32| {
            if smoothness <= 0.0 {
                1.0
            } else {
                1.0 - (-SMOOTHNESS_MULT * dt / smoothness).exp()
            }
        };

        self.final_position = self
            .final_position
            .lerp(self.position, interp(self.position_smoothness));
        self.final_rotation = self
            .final_rotation
            .slerp(self.rotation(), interp(self.rotation_smoothness))
            .normalize();
    }
}
