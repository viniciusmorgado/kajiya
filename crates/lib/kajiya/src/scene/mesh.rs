//! CPU-side meshes and their packing into the GPU scene's vertex buffer
//! layout.
//!
//! A [`MeshData`] is what an importer (glTF, a procedural generator, an
//! application) hands to [`WorldRenderer::add_mesh`](super::super::WorldRenderer::add_mesh).
//! It is packed the way kajiya's `kajiya-asset` packs a `TriangleMesh`
//! (Embark Studios, MIT OR Apache-2.0), minus the asset cache and the glTF
//! importer: one blob with the indices, the core vertices (position +
//! 11-10-11 packed normal), UVs, per-vertex material ids, optional colors
//! and tangents, and the materials, each at the offsets recorded in a
//! [`MeshDescriptor`].

use crate::error::RendererError;
use crate::scene::bindless::BindlessImageHandle;
use crate::scene::buffer_builder::BufferBuilder;
use crate::shared::constants::material_flags;
use crate::shared::lights::TriangleLight;
use crate::shared::mesh::{
    IDENTITY_MAP_TRANSFORM, MaterialDescriptor, MeshDescriptor, TextureMaps, Vertex,
};
use glam::Vec3;
use kajiya_backend::Format;

/// Pixels of a texture, mip 0 first.
#[derive(Clone, Debug)]
pub struct TextureData {
    pub extent: [u32; 2],
    /// An uncompressed format, usually `R8G8B8A8Srgb` for colors and
    /// `R8G8B8A8Unorm` for data (normals, metalness-roughness).
    pub format: Format,
    /// Tightly packed rows of each mip level, starting with mip 0.
    pub mips: Vec<Vec<u8>>,
}

impl TextureData {
    /// A single-mip RGBA8 texture.
    pub fn rgba8(extent: [u32; 2], format: Format, pixels: Vec<u8>) -> Self {
        Self {
            extent,
            format,
            mips: vec![pixels],
        }
    }

    /// A 1x1 texture of one color.
    pub fn solid(format: Format, rgba: [u8; 4]) -> Self {
        Self::rgba8([1, 1], format, rgba.to_vec())
    }

    pub(crate) fn validate(&self) -> Result<(), RendererError> {
        if self.format.is_block_compressed() || self.format.is_depth() {
            return Err(RendererError::InvalidImage(format!(
                "{:?} is not an uncompressed color format",
                self.format
            )));
        }
        if self.extent.contains(&0) || self.mips.is_empty() {
            return Err(RendererError::InvalidImage(
                "a texture needs a non-zero extent and at least one mip".into(),
            ));
        }
        let texel_bytes = self.format.block_bytes();
        for (level, mip) in self.mips.iter().enumerate() {
            let w = (self.extent[0] >> level).max(1) as usize;
            let h = (self.extent[1] >> level).max(1) as usize;
            if mip.len() != w * h * texel_bytes {
                return Err(RendererError::InvalidImage(format!(
                    "mip {level} holds {} bytes, {w}x{h} {:?} needs {}",
                    mip.len(),
                    self.format,
                    w * h * texel_bytes
                )));
            }
        }
        Ok(())
    }
}

/// A texture a material samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureRef {
    /// Index into [`MeshData::textures`]; uploaded with the mesh.
    Mesh(usize),
    /// An image already added with
    /// [`WorldRenderer::add_image`](super::super::WorldRenderer::add_image).
    Image(BindlessImageHandle),
}

/// One material of a mesh. Factors multiply the texels of their maps;
/// missing maps are white (and a flat normal for the normal map).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialDesc {
    /// Linear RGBA multiplier of the albedo map (alpha below 0.5 is cut out).
    pub base_color: [f32; 4],
    /// Perceptual roughness multiplier of the metalness-roughness map.
    pub roughness: f32,
    /// Metalness multiplier of the metalness-roughness map.
    pub metalness: f32,
    /// Linear emitted radiance, multiplied by the emissive map.
    pub emissive: [f32; 3],
    pub albedo_map: Option<TextureRef>,
    /// Tangent-space normal map; `xy * 2 - 1`, `z` reconstructed.
    pub normal_map: Option<TextureRef>,
    /// `x` perceptual roughness, `y` metalness (kajiya's swizzled layout,
    /// not glTF's G/B).
    pub metallic_roughness_map: Option<TextureRef>,
    pub emissive_map: Option<TextureRef>,
    /// UV transforms (row-major 2x2 then offset) as in
    /// [`MaterialDescriptor::map_transforms`]; kajiya's shaders apply
    /// transform 0 to the albedo map, 2 to the metalness-roughness map and
    /// 3 to the emissive map.
    pub map_transforms: [[f32; 6]; 4],
}

impl Default for MaterialDesc {
    fn default() -> Self {
        Self {
            base_color: [1.0; 4],
            roughness: 1.0,
            metalness: 0.0,
            emissive: [0.0; 3],
            albedo_map: None,
            normal_map: None,
            metallic_roughness_map: None,
            emissive_map: None,
            map_transforms: [IDENTITY_MAP_TRANSFORM; 4],
        }
    }
}

impl MaterialDesc {
    pub fn is_emissive(&self) -> bool {
        self.emissive.iter().any(|&e| e > 0.0)
    }
}

/// A triangle mesh, as given to [`WorldRenderer::add_mesh`](super::super::WorldRenderer::add_mesh).
#[derive(Clone, Debug, Default)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    /// One per position; normalized.
    pub normals: Vec<[f32; 3]>,
    /// One per position, or empty (all zero).
    pub uvs: Vec<[f32; 2]>,
    /// One per position (`xyz` tangent, `w` bitangent sign), or empty (the
    /// shader then uses `(1, 0, 0, 1)`).
    pub tangents: Vec<[f32; 4]>,
    /// One linear RGBA color per position, or empty (white).
    pub colors: Vec<[f32; 4]>,
    /// Triangle list, counter-clockwise front faces.
    pub indices: Vec<u32>,
    /// Material index per position (into [`MeshData::materials`]), or empty
    /// (all material 0).
    pub material_ids: Vec<u32>,
    pub materials: Vec<MaterialDesc>,
    pub textures: Vec<TextureData>,
}

/// How a mesh is added.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AddMeshOptions {
    /// Turn the emissive triangles into triangle lights (sampled by the
    /// ray-traced lighting) and flag the materials accordingly.
    pub use_lights: bool,
}

impl AddMeshOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn use_lights(mut self, v: bool) -> Self {
        self.use_lights = v;
        self
    }
}

/// Byte offsets of every stream of a packed mesh, relative to the start of
/// its blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedMeshLayout {
    pub index_offset: u64,
    pub vertex_core_offset: u64,
    pub vertex_uv_offset: u64,
    pub vertex_mat_offset: u64,
    /// `None` without vertex colors.
    pub vertex_aux_offset: Option<u64>,
    /// `None` without tangents.
    pub vertex_tangent_offset: Option<u64>,
    pub mat_data_offset: u64,
}

impl PackedMeshLayout {
    /// The GPU mesh record of a blob uploaded at `base` in the vertex
    /// buffer. Absent optional streams get offset 0, which the shaders
    /// treat as "missing" (the indices always come first, so no real
    /// stream lives at 0).
    pub fn descriptor(&self, base: u64) -> MeshDescriptor {
        let at = |offset: u64| (base + offset) as u32;
        MeshDescriptor {
            vertex_core_offset: at(self.vertex_core_offset),
            vertex_uv_offset: at(self.vertex_uv_offset),
            vertex_mat_offset: at(self.vertex_mat_offset),
            vertex_aux_offset: self.vertex_aux_offset.map_or(0, at),
            vertex_tangent_offset: self.vertex_tangent_offset.map_or(0, at),
            mat_data_offset: at(self.mat_data_offset),
            index_offset: at(self.index_offset),
        }
    }
}

/// A validated mesh in GPU layout, with its material textures still to be
/// resolved into bindless slots.
pub struct PackedMesh {
    pub blob: BufferBuilder,
    pub layout: PackedMeshLayout,
    pub index_count: u32,
    pub max_vertex: u32,
    /// Emissive triangles in object space (empty unless requested).
    pub lights: Vec<TriangleLight>,
}

/// Where the textures of each material map come from, once resolved.
pub trait ResolveTexture {
    /// The bindless slot of `texture`, or of the default for `map` when
    /// `None`.
    fn resolve(&self, texture: Option<TextureRef>, map: MaterialMap) -> u32;
}

/// The four maps of a material.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialMap {
    Normal,
    MetallicRoughness,
    Albedo,
    Emissive,
}

fn check_len(name: &str, len: usize, vertex_count: usize) -> Result<(), RendererError> {
    if len != 0 && len != vertex_count {
        return Err(RendererError::InvalidMesh(format!(
            "{len} {name} for {vertex_count} positions"
        )));
    }
    Ok(())
}

/// Validates `mesh` and packs it in kajiya's vertex buffer layout.
pub fn pack_mesh(
    mesh: &MeshData,
    options: AddMeshOptions,
    textures: &impl ResolveTexture,
) -> Result<PackedMesh, RendererError> {
    let vertex_count = mesh.positions.len();
    if vertex_count == 0 || mesh.indices.is_empty() || !mesh.indices.len().is_multiple_of(3) {
        return Err(RendererError::InvalidMesh(format!(
            "{vertex_count} positions and {} indices: a mesh needs vertices and whole triangles",
            mesh.indices.len()
        )));
    }
    if mesh.normals.len() != vertex_count {
        return Err(RendererError::InvalidMesh(format!(
            "{} normals for {vertex_count} positions",
            mesh.normals.len()
        )));
    }
    check_len("UVs", mesh.uvs.len(), vertex_count)?;
    check_len("tangents", mesh.tangents.len(), vertex_count)?;
    check_len("colors", mesh.colors.len(), vertex_count)?;
    check_len("material ids", mesh.material_ids.len(), vertex_count)?;
    if let Some(&index) = mesh.indices.iter().find(|&&i| i as usize >= vertex_count) {
        return Err(RendererError::InvalidMesh(format!(
            "index {index} out of {vertex_count} vertices"
        )));
    }
    if mesh.materials.is_empty() {
        return Err(RendererError::InvalidMesh("a mesh needs a material".into()));
    }
    if let Some(&id) = mesh
        .material_ids
        .iter()
        .find(|&&id| id as usize >= mesh.materials.len())
    {
        return Err(RendererError::InvalidMesh(format!(
            "material id {id} out of {} materials",
            mesh.materials.len()
        )));
    }
    for material in &mesh.materials {
        for map in [
            material.albedo_map,
            material.normal_map,
            material.metallic_roughness_map,
            material.emissive_map,
        ] {
            if let Some(TextureRef::Mesh(index)) = map
                && index >= mesh.textures.len()
            {
                return Err(RendererError::InvalidMesh(format!(
                    "texture {index} out of {} textures",
                    mesh.textures.len()
                )));
            }
        }
    }

    let verts: Vec<[u32; 4]> = mesh
        .positions
        .iter()
        .zip(&mesh.normals)
        .map(|(&p, &n)| {
            Vertex {
                position: Vec3::from_array(p),
                normal: Vec3::from_array(n),
            }
            .pack()
        })
        .collect();
    let uvs = if mesh.uvs.is_empty() {
        vec![[0.0f32; 2]; vertex_count]
    } else {
        mesh.uvs.clone()
    };
    let material_ids = if mesh.material_ids.is_empty() {
        vec![0u32; vertex_count]
    } else {
        mesh.material_ids.clone()
    };

    let mut materials: Vec<MaterialDescriptor> = mesh
        .materials
        .iter()
        .map(|m| MaterialDescriptor {
            base_color_mult: m.base_color,
            maps: TextureMaps {
                normal: textures.resolve(m.normal_map, MaterialMap::Normal),
                metallic_roughness: textures
                    .resolve(m.metallic_roughness_map, MaterialMap::MetallicRoughness),
                albedo: textures.resolve(m.albedo_map, MaterialMap::Albedo),
                emissive: textures.resolve(m.emissive_map, MaterialMap::Emissive),
            },
            roughness_mult: m.roughness,
            metalness_factor: m.metalness,
            emissive: m.emissive,
            flags: 0,
            map_transforms: m.map_transforms,
        })
        .collect();
    if options.use_lights {
        for material in &mut materials {
            material.flags |= material_flags::EMISSIVE_USED_AS_LIGHT;
        }
    }

    // Same stream order as kajiya; the indices come first.
    let mut blob = BufferBuilder::new();
    let index_offset = blob.append(&mesh.indices);
    let vertex_core_offset = blob.append(&verts);
    let vertex_uv_offset = blob.append(&uvs);
    let vertex_mat_offset = blob.append(&material_ids);
    let vertex_aux_offset = (!mesh.colors.is_empty()).then(|| blob.append(&mesh.colors));
    let vertex_tangent_offset = (!mesh.tangents.is_empty()).then(|| blob.append(&mesh.tangents));
    let mat_data_offset = blob.append(&materials);

    let lights = if options.use_lights {
        mesh.indices
            .as_chunks::<3>()
            .0
            .iter()
            .filter_map(|tri| {
                let material = &mesh.materials[material_ids[tri[0] as usize] as usize];
                material.is_emissive().then(|| TriangleLight {
                    verts: [
                        mesh.positions[tri[0] as usize],
                        mesh.positions[tri[1] as usize],
                        mesh.positions[tri[2] as usize],
                    ],
                    radiance: material.emissive,
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    Ok(PackedMesh {
        blob,
        layout: PackedMeshLayout {
            index_offset,
            vertex_core_offset,
            vertex_uv_offset,
            vertex_mat_offset,
            vertex_aux_offset,
            vertex_tangent_offset,
            mat_data_offset,
        },
        index_count: mesh.indices.len() as u32,
        max_vertex: mesh.indices.iter().copied().max().unwrap_or(0),
        lights,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::mesh::{MATERIAL_DESCRIPTOR_SIZE, PACKED_VERTEX_SIZE};

    struct FixedSlots;

    impl ResolveTexture for FixedSlots {
        fn resolve(&self, texture: Option<TextureRef>, map: MaterialMap) -> u32 {
            match texture {
                Some(TextureRef::Mesh(i)) => 100 + i as u32,
                Some(TextureRef::Image(h)) => h.0,
                None => match map {
                    MaterialMap::Normal => 4,
                    _ => 3,
                },
            }
        }
    }

    fn triangle() -> MeshData {
        MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: vec![0, 1, 2],
            materials: vec![MaterialDesc {
                emissive: [2.0, 1.0, 0.5],
                albedo_map: Some(TextureRef::Mesh(0)),
                ..Default::default()
            }],
            textures: vec![TextureData::solid(Format::R8G8B8A8Srgb, [255; 4])],
            ..Default::default()
        }
    }

    fn words(blob: &[u8], byte_offset: u64, count: usize) -> Vec<u32> {
        bytemuck::cast_slice::<u8, u32>(&blob[byte_offset as usize..][..count * 4]).to_vec()
    }

    #[test]
    fn packs_streams_in_kajiya_order() {
        let packed = pack_mesh(&triangle(), AddMeshOptions::new(), &FixedSlots).unwrap();
        let layout = packed.layout;
        let blob = packed.blob.bytes();

        assert_eq!(layout.index_offset, 0);
        assert_eq!(words(blob, 0, 3), vec![0, 1, 2]);
        assert_eq!(layout.vertex_core_offset, 12);
        assert_eq!(layout.vertex_uv_offset, 12 + 3 * PACKED_VERTEX_SIZE as u64);
        assert_eq!(layout.vertex_aux_offset, None);
        assert_eq!(layout.vertex_tangent_offset, None);

        // Core vertex 1: position and the packed normal.
        let v1 = words(blob, layout.vertex_core_offset + 16, 4);
        let v1 = Vertex::unpack([v1[0], v1[1], v1[2], v1[3]]);
        assert_eq!(v1.position, Vec3::X);
        assert!(v1.normal.dot(Vec3::Z) > 0.99);

        // UVs are two floats per vertex.
        let uv2 = words(blob, layout.vertex_uv_offset + 2 * 8, 2);
        assert_eq!([f32::from_bits(uv2[0]), f32::from_bits(uv2[1])], [0.0, 1.0]);

        // Material ids default to 0.
        assert_eq!(words(blob, layout.vertex_mat_offset, 3), vec![0, 0, 0]);

        // The material, readable the way the shaders read it.
        let material_words = words(
            blob,
            layout.mat_data_offset,
            MATERIAL_DESCRIPTOR_SIZE as usize / 4,
        );
        let material = MaterialDescriptor::load(&material_words, 0);
        assert_eq!(material.maps.albedo, 100);
        assert_eq!(material.maps.normal, 4);
        assert_eq!(material.maps.metallic_roughness, 3);
        assert_eq!(material.emissive, [2.0, 1.0, 0.5]);
        assert_eq!(material.flags, 0);
        assert_eq!(
            packed.blob.current_offset(),
            layout.mat_data_offset + MATERIAL_DESCRIPTOR_SIZE as u64
        );
        assert_eq!(packed.index_count, 3);
        assert_eq!(packed.max_vertex, 2);
        assert!(packed.lights.is_empty());
    }

    #[test]
    fn descriptor_adds_the_base_and_marks_missing_streams() {
        let mut mesh = triangle();
        mesh.colors = vec![[1.0; 4]; 3];
        let packed = pack_mesh(&mesh, AddMeshOptions::new(), &FixedSlots).unwrap();
        let d = packed.layout.descriptor(1000);
        assert_eq!(d.index_offset, 1000);
        assert_eq!(d.vertex_core_offset, 1012);
        assert_ne!(d.vertex_aux_offset, 0);
        assert_eq!(d.vertex_tangent_offset, 0);
    }

    #[test]
    fn emissive_triangles_become_lights() {
        let packed = pack_mesh(
            &triangle(),
            AddMeshOptions::new().use_lights(true),
            &FixedSlots,
        )
        .unwrap();
        assert_eq!(packed.lights.len(), 1);
        assert_eq!(packed.lights[0].radiance, [2.0, 1.0, 0.5]);
        let material = MaterialDescriptor::load(
            &words(
                packed.blob.bytes(),
                packed.layout.mat_data_offset,
                MATERIAL_DESCRIPTOR_SIZE as usize / 4,
            ),
            0,
        );
        assert_eq!(material.flags, material_flags::EMISSIVE_USED_AS_LIGHT);
    }

    #[test]
    fn rejects_inconsistent_meshes() {
        let ok = triangle();
        let cases: [fn(&mut MeshData); 8] = [
            |m| m.indices.push(0),
            |m| m.indices[0] = 7,
            |m| m.normals.truncate(2),
            |m| m.uvs.truncate(1),
            |m| m.material_ids = vec![0, 0, 1],
            |m| m.materials.clear(),
            |m| m.materials[0].albedo_map = Some(TextureRef::Mesh(5)),
            |m| m.positions.clear(),
        ];
        for (i, break_mesh) in cases.iter().enumerate() {
            let mut mesh = ok.clone();
            break_mesh(&mut mesh);
            assert!(
                matches!(
                    pack_mesh(&mesh, AddMeshOptions::new(), &FixedSlots),
                    Err(RendererError::InvalidMesh(_))
                ),
                "case {i} was accepted"
            );
        }
    }

    #[test]
    fn texture_validation() {
        assert!(
            TextureData::solid(Format::R8G8B8A8Unorm, [0; 4])
                .validate()
                .is_ok()
        );
        let mut t = TextureData::rgba8([2, 2], Format::R8G8B8A8Unorm, vec![0; 16]);
        assert!(t.validate().is_ok());
        t.mips.push(vec![0; 8]);
        assert!(t.validate().is_err());
        assert!(
            TextureData::rgba8([2, 2], Format::Bc1RgbUnorm, vec![0; 8])
                .validate()
                .is_err()
        );
    }
}
