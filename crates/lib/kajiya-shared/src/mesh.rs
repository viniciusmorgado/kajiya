//! GPU scene records: meshes, materials and per-instance parameters.
//!
//! Vertex data lives in one big byte-address buffer; a [`MeshDescriptor`]
//! holds the byte offsets of each vertex stream of one mesh.

use crate::glam::{Mat2, Vec2, Vec3, Vec4};
use crate::pack::{pack_unit_direction_11_10_11, unpack_unit_direction_11_10_11};

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct MeshDescriptor {
    /// Position + packed normal, 16 bytes per vertex.
    pub vertex_core_offset: u32,
    /// `Vec2` UV per vertex.
    pub vertex_uv_offset: u32,
    /// `u32` material index per vertex.
    pub vertex_mat_offset: u32,
    /// `Vec4` vertex color per vertex.
    pub vertex_aux_offset: u32,
    /// `Vec4` tangent per vertex.
    pub vertex_tangent_offset: u32,
    /// First [`MaterialDescriptor`] of the mesh.
    pub mat_data_offset: u32,
    /// `u32` indices.
    pub index_offset: u32,
}

/// Size in bytes of one [`MeshDescriptor`] in the mesh buffer.
pub const MESH_DESCRIPTOR_SIZE: u32 = core::mem::size_of::<MeshDescriptor>() as u32;

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct InstanceDynamicConstants {
    pub emissive_multiplier: f32,
    pub pad: [f32; 3],
}

impl Default for InstanceDynamicConstants {
    fn default() -> Self {
        Self {
            emissive_multiplier: 1.0,
            pad: [0.0; 3],
        }
    }
}

/// Indices of the bindless textures a material samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct TextureMaps {
    pub normal: u32,
    pub metallic_roughness: u32,
    pub albedo: u32,
    pub emissive: u32,
}

/// One material, read by shaders from a byte-address buffer at
/// `MeshDescriptor::mat_data_offset + material_index * MATERIAL_DESCRIPTOR_SIZE`.
///
/// The field order is the order of the u32 words; there is no padding.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct MaterialDescriptor {
    pub base_color_mult: [f32; 4],
    pub maps: TextureMaps,
    pub roughness_mult: f32,
    pub metalness_factor: f32,
    pub emissive: [f32; 3],
    pub flags: u32,
    /// Per map (normal, metallic-roughness, albedo, emissive): a 2x2
    /// rotation-scale matrix (row major) followed by a 2D offset.
    pub map_transforms: [[f32; 6]; 4],
}

/// Size in bytes of one [`MaterialDescriptor`].
pub const MATERIAL_DESCRIPTOR_SIZE: u32 = core::mem::size_of::<MaterialDescriptor>() as u32;

/// Identity UV transform for [`MaterialDescriptor::map_transforms`].
pub const IDENTITY_MAP_TRANSFORM: [f32; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

impl Default for MaterialDescriptor {
    fn default() -> Self {
        Self {
            base_color_mult: [1.0; 4],
            maps: TextureMaps::default(),
            roughness_mult: 1.0,
            metalness_factor: 0.0,
            emissive: [0.0; 3],
            flags: 0,
            map_transforms: [IDENTITY_MAP_TRANSFORM; 4],
        }
    }
}

impl MaterialDescriptor {
    /// Reads a material from `u32` words starting at `byte_offset`.
    pub fn load(data: &[u32], byte_offset: u32) -> Self {
        // No closures capturing `data`: Rust-GPU would build a struct of
        // pointers, which SPIR-V's logical addressing forbids.
        let o = (byte_offset >> 2) as usize;
        Self {
            base_color_mult: [
                load_f32(data, o),
                load_f32(data, o + 1),
                load_f32(data, o + 2),
                load_f32(data, o + 3),
            ],
            maps: TextureMaps {
                normal: data[o + 4],
                metallic_roughness: data[o + 5],
                albedo: data[o + 6],
                emissive: data[o + 7],
            },
            roughness_mult: load_f32(data, o + 8),
            metalness_factor: load_f32(data, o + 9),
            emissive: [
                load_f32(data, o + 10),
                load_f32(data, o + 11),
                load_f32(data, o + 12),
            ],
            flags: data[o + 13],
            map_transforms: [
                load_map_transform(data, o + 14),
                load_map_transform(data, o + 20),
                load_map_transform(data, o + 26),
                load_map_transform(data, o + 32),
            ],
        }
    }

    pub fn base_color(&self) -> Vec4 {
        Vec4::from_array(self.base_color_mult)
    }

    pub fn emissive(&self) -> Vec3 {
        Vec3::from_array(self.emissive)
    }

    /// Applies the UV transform of map `map_idx` (0 normal, 1
    /// metallic-roughness, 2 albedo, 3 emissive).
    pub fn transform_uv(&self, uv: Vec2, map_idx: usize) -> Vec2 {
        let m = &self.map_transforms[map_idx];
        // HLSL `float2x2(a, b, c, d)` is row major: rows (a, b) and (c, d).
        let rot_scl = Mat2::from_cols(Vec2::new(m[0], m[2]), Vec2::new(m[1], m[3]));
        rot_scl * uv + Vec2::new(m[4], m[5])
    }
}

fn load_f32(data: &[u32], index: usize) -> f32 {
    f32::from_bits(data[index])
}

fn load_map_transform(data: &[u32], index: usize) -> [f32; 6] {
    [
        load_f32(data, index),
        load_f32(data, index + 1),
        load_f32(data, index + 2),
        load_f32(data, index + 3),
        load_f32(data, index + 4),
        load_f32(data, index + 5),
    ]
}

/// Decoded "core" vertex: position and (nearly normalized) normal.
#[derive(Clone, Copy, Debug)]
pub struct Vertex {
    pub position: Vec3,
    pub normal: Vec3,
}

/// Size in bytes of one packed core vertex.
pub const PACKED_VERTEX_SIZE: u32 = 16;

impl Vertex {
    pub fn pack(&self) -> [u32; 4] {
        [
            self.position.x.to_bits(),
            self.position.y.to_bits(),
            self.position.z.to_bits(),
            pack_unit_direction_11_10_11(self.normal.x, self.normal.y, self.normal.z),
        ]
    }

    pub fn unpack(packed: [u32; 4]) -> Self {
        Self {
            position: Vec3::new(
                f32::from_bits(packed[0]),
                f32::from_bits(packed[1]),
                f32::from_bits(packed[2]),
            ),
            normal: unpack_unit_direction_11_10_11(packed[3]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_load_matches_memory_layout() {
        let mut material = MaterialDescriptor {
            base_color_mult: [0.1, 0.2, 0.3, 0.4],
            maps: TextureMaps {
                normal: 1,
                metallic_roughness: 2,
                albedo: 3,
                emissive: 4,
            },
            roughness_mult: 0.5,
            metalness_factor: 0.6,
            emissive: [7.0, 8.0, 9.0],
            flags: 1,
            ..Default::default()
        };
        material.map_transforms[3] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

        let words: &[u32] = bytemuck::cast_slice(core::slice::from_ref(&material));
        let mut padded = vec![0u32; 4];
        padded.extend_from_slice(words);
        let back = MaterialDescriptor::load(&padded, 16);

        assert_eq!(back.maps, material.maps);
        assert_eq!(back.emissive, material.emissive);
        assert_eq!(back.flags, material.flags);
        assert_eq!(back.map_transforms, material.map_transforms);
        assert_eq!(MATERIAL_DESCRIPTOR_SIZE, 38 * 4);
    }

    #[test]
    fn identity_uv_transform() {
        let m = MaterialDescriptor::default();
        let uv = Vec2::new(0.25, 0.5);
        assert_eq!(m.transform_uv(uv, 2), uv);
    }

    #[test]
    fn vertex_round_trip() {
        let v = Vertex {
            position: Vec3::new(1.0, -2.0, 3.0),
            normal: Vec3::Y,
        };
        let back = Vertex::unpack(v.pack());
        assert_eq!(back.position, v.position);
        assert!(back.normal.dot(Vec3::Y) > 0.99);
    }
}
