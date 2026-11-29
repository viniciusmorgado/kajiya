//! The benchmark scene: Sponza, a camera flight through it and moving
//! colored lights.
//!
//! The flight and the lights are defined relative to the bounds of the
//! loaded model (`u` along its longest horizontal axis, `w` across it,
//! heights in meters above the floor), so they follow the model whatever
//! its exact extent.

use kajiya::{MaterialDesc, MeshData};
use kajiya_simple::Vec3;

/// Axis-aligned bounds of the model, with its long horizontal axis.
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub min: Vec3,
    pub max: Vec3,
}

impl Bounds {
    pub fn of(mesh: &MeshData) -> Self {
        let (min, max) = mesh.positions.iter().fold(
            (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)),
            |(min, max), &p| (min.min(Vec3::from(p)), max.max(Vec3::from(p))),
        );
        Self { min, max }
    }

    /// Whether the long horizontal axis is X (else Z).
    fn long_axis_is_x(&self) -> bool {
        let size = self.max - self.min;
        size.x >= size.z
    }

    /// The point `u` along the long axis and `w` across it (both in
    /// `[0, 1]`), `height` meters above the floor.
    pub fn point(&self, u: f32, height: f32, w: f32) -> Vec3 {
        let (along, across) = if self.long_axis_is_x() {
            (Vec3::X, Vec3::Z)
        } else {
            (Vec3::Z, Vec3::X)
        };
        let size = self.max - self.min;
        self.min
            + along * (u * along.dot(size))
            + across * (w * across.dot(size))
            + Vec3::Y * height
    }

    /// Extent across the long axis, in meters.
    pub fn width(&self) -> f32 {
        let size = self.max - self.min;
        if self.long_axis_is_x() {
            size.z
        } else {
            size.x
        }
    }

    pub fn length(&self) -> f32 {
        let size = self.max - self.min;
        if self.long_axis_is_x() {
            size.x
        } else {
            size.z
        }
    }
}

/// `(u, height, w)` of the eye and of the point it looks at.
type Shot = ([f32; 3], [f32; 3]);

/// The flight: down the atrium at eye level, across both arcades, up to the
/// end wall, back over the atrium, a look down from above, along the upper
/// gallery, and back to the start.
const FLIGHT: &[Shot] = &[
    ([0.06, 1.7, 0.50], [0.50, 2.5, 0.50]),
    ([0.25, 1.7, 0.46], [0.38, 2.2, 0.12]),
    ([0.45, 1.7, 0.54], [0.58, 2.2, 0.88]),
    ([0.70, 1.9, 0.50], [0.95, 3.5, 0.50]),
    ([0.88, 3.0, 0.50], [0.97, 5.0, 0.30]),
    ([0.80, 6.0, 0.55], [0.20, 3.0, 0.50]),
    ([0.55, 9.0, 0.50], [0.50, 0.0, 0.35]),
    ([0.30, 6.5, 0.30], [0.70, 6.0, 0.12]),
    ([0.12, 4.0, 0.60], [0.50, 1.5, 0.50]),
    ([0.06, 1.7, 0.50], [0.50, 2.5, 0.50]),
];

pub struct CameraPose {
    pub position: Vec3,
    pub target: Vec3,
}

/// The camera at `t` in `[0, 1]` along the flight.
pub fn camera_at(bounds: &Bounds, t: f32) -> CameraPose {
    let points = |f: fn(&Shot) -> [f32; 3]| -> Vec<Vec3> {
        FLIGHT
            .iter()
            .map(|shot| {
                let [u, h, w] = f(shot);
                bounds.point(u, h, w)
            })
            .collect()
    };
    CameraPose {
        position: catmull_rom(&points(|s| s.0), t),
        target: catmull_rom(&points(|s| s.1), t),
    }
}

/// Uniform Catmull-Rom through `points` at `t` in `[0, 1]`, clamped at the
/// ends.
fn catmull_rom(points: &[Vec3], t: f32) -> Vec3 {
    let segments = points.len() - 1;
    let x = t.clamp(0.0, 1.0) * segments as f32;
    let i = (x as usize).min(segments - 1);
    let u = x - i as f32;
    let p = |j: isize| points[(i as isize + j).clamp(0, points.len() as isize - 1) as usize];
    let (p0, p1, p2, p3) = (p(-1), p(0), p(1), p(2));
    let (u2, u3) = (u * u, u * u * u);
    0.5 * ((2.0 * p1)
        + (p2 - p0) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (3.0 * p1 - p0 - 3.0 * p2 + p3) * u3)
}

/// Light colors, cycled over the lights.
const LIGHT_COLORS: &[[f32; 3]] = &[
    [1.0, 0.45, 0.15],
    [0.25, 0.55, 1.0],
    [0.35, 1.0, 0.35],
    [1.0, 0.25, 0.6],
    [1.0, 0.9, 0.55],
    [0.55, 0.3, 1.0],
];

/// Radius of a light, in meters.
const LIGHT_RADIUS: f32 = 0.12;

/// One emissive octahedron per light color. They are added with triangle
/// lights enabled, so with ray tracing they light the scene.
pub fn light_meshes(intensity: f32) -> Vec<MeshData> {
    LIGHT_COLORS
        .iter()
        .map(|&color| octahedron(LIGHT_RADIUS, color.map(|c| c * intensity)))
        .collect()
}

pub fn light_mesh_index(light: usize) -> usize {
    light % LIGHT_COLORS.len()
}

/// Position of light `index` of `count` at `time` seconds: lights circle
/// the atrium on rings of different sizes, heights and speeds.
pub fn light_position(bounds: &Bounds, index: usize, count: usize, time: f32) -> Vec3 {
    let f = index as f32 / count.max(1) as f32;
    let ring = (index % 3) as f32;
    let speed = 0.25 + 0.1 * ring;
    let phase = f * std::f32::consts::TAU;
    let angle = phase + time * speed * if index.is_multiple_of(2) { 1.0 } else { -1.0 };

    let center = bounds.point(0.5, 0.0, 0.5);
    let radius_along = bounds.length() * (0.18 + 0.1 * ring);
    let radius_across = bounds.width() * (0.12 + 0.05 * ring);
    let height = 0.6 + 1.4 * ring + 0.4 * (time * 0.7 + phase).sin();

    let (along, across) = if (bounds.max - bounds.min).x >= (bounds.max - bounds.min).z {
        (Vec3::X, Vec3::Z)
    } else {
        (Vec3::Z, Vec3::X)
    };
    center
        + along * (angle.cos() * radius_along)
        + across * (angle.sin() * radius_across)
        + Vec3::Y * height
}

/// Direction towards the sun at `t` in `[0, 1]` of the flight: a low,
/// slowly turning sun that rakes through the arcades.
pub fn sun_direction(t: f32) -> Vec3 {
    let azimuth = 0.6 + t * 1.2;
    let elevation = (35.0f32 + 25.0 * (t * std::f32::consts::PI).sin()).to_radians();
    Vec3::new(
        azimuth.cos() * elevation.cos(),
        elevation.sin(),
        azimuth.sin() * elevation.cos(),
    )
    .normalize()
}

/// A flat-shaded octahedron with an emissive material.
fn octahedron(radius: f32, emissive: [f32; 3]) -> MeshData {
    let v = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z];
    let faces = [
        [0, 2, 4],
        [4, 2, 1],
        [1, 2, 5],
        [5, 2, 0],
        [4, 3, 0],
        [1, 3, 4],
        [5, 3, 1],
        [0, 3, 5],
    ];

    let mut mesh = MeshData {
        materials: vec![MaterialDesc {
            base_color: [0.0, 0.0, 0.0, 1.0],
            emissive,
            ..Default::default()
        }],
        ..Default::default()
    };
    for face in faces {
        let [a, b, c] = face.map(|i| v[i] * radius);
        let normal = (b - a).cross(c - a).normalize();
        for p in [a, b, c] {
            mesh.indices.push(mesh.positions.len() as u32);
            mesh.positions.push(p.to_array());
            mesh.normals.push(normal.to_array());
        }
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flight_starts_and_ends_at_the_keys() {
        let bounds = Bounds {
            min: Vec3::new(-10.0, 0.0, -5.0),
            max: Vec3::new(10.0, 10.0, 5.0),
        };
        let start = camera_at(&bounds, 0.0).position;
        assert!(start.abs_diff_eq(bounds.point(0.06, 1.7, 0.5), 1e-4));
        let end = camera_at(&bounds, 1.0).position;
        assert!(end.abs_diff_eq(start, 1e-4));
    }

    #[test]
    fn octahedron_faces_point_outwards() {
        let mesh = octahedron(1.0, [1.0; 3]);
        assert_eq!(mesh.indices.len(), 24);
        for tri in mesh.indices.chunks(3) {
            let center = tri
                .iter()
                .map(|&i| Vec3::from(mesh.positions[i as usize]))
                .sum::<Vec3>()
                / 3.0;
            let normal = Vec3::from(mesh.normals[tri[0] as usize]);
            assert!(normal.dot(center) > 0.0);
        }
    }
}
