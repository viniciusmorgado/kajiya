//! Cube map face orientations.
//!
//! Ported from kajiya's `cube_map.hlsl` (Embark Studios, MIT OR Apache-2.0).

use crate::glam::{Mat3, Vec2, Vec3};
use crate::math::{abs_vec3, cs_to_uv, mat3_from_rows, uv_to_cs};

/// Rotation of each face, in Vulkan face order (+X, -X, +Y, -Y, +Z, -Z).
/// `CUBE_MAP_FACE_ROTATIONS[face] * Vec3::new(cs.x, cs.y, -1.0)` is the
/// (unnormalized) direction through clip-space point `cs` of `face`.
///
/// Written with [`mat3_from_rows`] so the numbers read like the HLSL
/// `float3x3` rows.
pub const CUBE_MAP_FACE_ROTATIONS: [Mat3; 6] = [
    mat3_from_rows([0.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0]), // right
    mat3_from_rows([0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0]),   // left
    mat3_from_rows([1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0]),   // top
    mat3_from_rows([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0]),   // bottom
    mat3_from_rows([1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0]),  // back
    mat3_from_rows([-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0]),  // front
];

/// Normalized direction through `uv` of cube map `face`.
pub fn cube_map_face_uv_to_direction(face: usize, uv: Vec2) -> Vec3 {
    (CUBE_MAP_FACE_ROTATIONS[face] * uv_to_cs(uv).extend(-1.0)).normalize()
}

/// Inverse of [`cube_map_face_uv_to_direction`]: the face `dir` points
/// through and the UV on it.
pub fn direction_to_cube_map_face_uv(dir: Vec3) -> (usize, Vec2) {
    let a = abs_vec3(dir);
    let face = if a.x >= a.y && a.x >= a.z {
        if dir.x >= 0.0 { 0 } else { 1 }
    } else if a.y >= a.z {
        if dir.y >= 0.0 { 2 } else { 3 }
    } else if dir.z >= 0.0 {
        4
    } else {
        5
    };
    // The rotations are orthonormal, so the transpose is the inverse.
    let local = CUBE_MAP_FACE_ROTATIONS[face].transpose() * dir;
    let cs = local.truncate() / -local.z;
    (face, cs_to_uv(cs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faces_point_along_vulkan_axes() {
        let axes = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ];
        for (face, axis) in axes.iter().enumerate() {
            let m = CUBE_MAP_FACE_ROTATIONS[face];
            assert!((m.determinant().abs() - 1.0).abs() < 1e-6);
            assert!((m * m.transpose()).abs_diff_eq(Mat3::IDENTITY, 1e-6));
            let d = cube_map_face_uv_to_direction(face, Vec2::splat(0.5));
            assert!((d - *axis).length() < 1e-6, "face {face}: {d:?}");
        }
    }

    #[test]
    fn face_uv_round_trip() {
        for face in 0..6 {
            for uv in [
                Vec2::new(0.1, 0.2),
                Vec2::new(0.7, 0.4),
                Vec2::new(0.9, 0.95),
            ] {
                let d = cube_map_face_uv_to_direction(face, uv);
                let (f, back) = direction_to_cube_map_face_uv(d);
                assert_eq!(f, face);
                assert!((back - uv).length() < 1e-5, "{face} {uv:?} -> {back:?}");
            }
        }
    }
}
