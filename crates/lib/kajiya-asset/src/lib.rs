//! Asset loading for kajiya: glTF 2.0 meshes into [`MeshData`], and
//! equirectangular `.hdr` / `.exr` environments into [`IblImage`].
//!
//! A glTF scene is flattened into one mesh: every node's primitives are
//! transformed into the scene's space and appended, with one material per
//! primitive. Only the metalness-roughness workflow is supported.
//! Textures are decoded to RGBA8 and get a full mip chain built on the CPU;
//! the metalness-roughness texture is swizzled into the renderer's layout
//! (`x` roughness, `y` metalness), and missing tangents are generated with
//! MikkTSpace.

use anyhow::Context as _;
use glam::{Mat4, Vec3, Vec4};
use kajiya::backend::Format;
use kajiya::passes::ibl::IblImage;
use kajiya::shared::mesh::IDENTITY_MAP_TRANSFORM;
use kajiya::{MaterialDesc, MeshData, TextureData, TextureRef};
use std::collections::HashMap;
use std::path::Path;

/// Loads every mesh of the default scene (or the first scene) of a glTF
/// file (`.gltf` or `.glb`), scaled by `scale`.
pub fn load_gltf(path: impl AsRef<Path>, scale: f32) -> anyhow::Result<MeshData> {
    let path = path.as_ref();
    let (document, buffers, images) =
        gltf::import(path).with_context(|| format!("Loading glTF scene from {path:?}"))?;

    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next())
        .ok_or_else(|| anyhow::anyhow!("{path:?} has no scene"))?;

    let mut builder = MeshBuilder {
        mesh: MeshData::default(),
        images: &images,
        textures: HashMap::new(),
    };

    let root = Mat4::from_scale(Vec3::splat(scale));
    for node in scene.nodes() {
        builder.add_node(&node, root, &buffers)?;
    }

    Ok(builder.mesh)
}

/// Loads an equirectangular HDR environment (`.hdr` or `.exr`) for
/// image-based lighting.
pub fn load_ibl(path: impl AsRef<Path>) -> anyhow::Result<IblImage> {
    let path = path.as_ref();
    let image = image::open(path)
        .with_context(|| format!("Loading the environment {path:?}"))?
        .into_rgba32f();
    let extent = [image.width(), image.height()];
    let texels = image
        .pixels()
        .map(|p| [p.0[0], p.0[1], p.0[2], 1.0])
        .collect();
    Ok(IblImage { extent, texels })
}

/// How a glTF image is used, which decides its format and swizzle.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TextureKind {
    /// sRGB-encoded color (albedo, emissive).
    Color,
    /// Linear data (normal maps).
    Data,
    /// glTF metalness-roughness (G roughness, B metalness), swizzled to
    /// `x` roughness, `y` metalness.
    MetallicRoughness,
}

struct MeshBuilder<'a> {
    mesh: MeshData,
    images: &'a [gltf::image::Data],
    /// `(image index, kind)` → index into `mesh.textures`.
    textures: HashMap<(usize, TextureKind), usize>,
}

impl MeshBuilder<'_> {
    fn add_node(
        &mut self,
        node: &gltf::scene::Node,
        parent: Mat4,
        buffers: &[gltf::buffer::Data],
    ) -> anyhow::Result<()> {
        let xform = parent * Mat4::from_cols_array_2d(&node.transform().matrix());

        if let Some(mesh) = node.mesh() {
            for prim in mesh.primitives() {
                self.add_primitive(&prim, xform, buffers)?;
            }
        }

        for child in node.children() {
            self.add_node(&child, xform, buffers)?;
        }
        Ok(())
    }

    fn add_primitive(
        &mut self,
        prim: &gltf::Primitive,
        xform: Mat4,
        buffers: &[gltf::buffer::Data],
    ) -> anyhow::Result<()> {
        let reader = prim.reader(|buffer| Some(&buffers[buffer.index()]));

        // Positions and normals are required.
        let Some(positions) = reader.read_positions().map(|it| it.collect::<Vec<_>>()) else {
            return Ok(());
        };
        let Some(normals) = reader.read_normals().map(|it| it.collect::<Vec<_>>()) else {
            log::warn!("Skipping a glTF primitive without normals");
            return Ok(());
        };
        if positions.is_empty() {
            return Ok(());
        }

        let uvs = reader
            .read_tex_coords(0)
            .map(|it| it.into_f32().collect::<Vec<_>>());
        let colors = reader
            .read_colors(0)
            .map(|it| it.into_rgba_f32().collect::<Vec<_>>());

        if prim.mode() != gltf::mesh::Mode::Triangles {
            log::warn!(
                "Skipping a glTF primitive with unsupported mode {:?}",
                prim.mode()
            );
            return Ok(());
        }
        let mut indices: Vec<u32> = match reader.read_indices() {
            Some(it) => it.into_u32().collect(),
            None => (0..positions.len() as u32).collect(),
        };

        let flip_winding_order = xform.determinant() < 0.0;
        if flip_winding_order {
            for tri in indices.as_chunks_mut::<3>().0 {
                tri.swap(0, 2);
            }
        }

        let tangents = match (reader.read_tangents(), &uvs) {
            (Some(it), _) => it.collect::<Vec<_>>(),
            (None, Some(uvs)) => {
                let mut tangents = vec![[1.0, 0.0, 0.0, 1.0]; positions.len()];
                mikktspace::generate_tangents(&mut TangentCalcContext {
                    indices: &indices,
                    positions: &positions,
                    normals: &normals,
                    uvs,
                    tangents: &mut tangents,
                });
                tangents
            }
            (None, None) => vec![[1.0, 0.0, 0.0, 1.0]; positions.len()],
        };

        let material_index = self.mesh.materials.len() as u32;
        let material = self.load_material(&prim.material())?;
        self.mesh.materials.push(material);

        let base_index = self.mesh.positions.len() as u32;
        let vertex_count = positions.len();
        let normal_xform = Mat4::from_cols(xform.x_axis, xform.y_axis, xform.z_axis, Vec4::W)
            .inverse()
            .transpose();

        self.mesh
            .indices
            .extend(indices.iter().map(|i| i + base_index));
        self.mesh.positions.extend(
            positions
                .iter()
                .map(|&p| xform.transform_point3(Vec3::from(p)).to_array()),
        );
        self.mesh.normals.extend(normals.iter().map(|&n| {
            normal_xform
                .transform_vector3(Vec3::from(n))
                .normalize_or(Vec3::Y)
                .to_array()
        }));
        self.mesh.tangents.extend(tangents.iter().map(|&t| {
            let t = Vec4::from(t);
            xform
                .transform_vector3(t.truncate())
                .normalize_or(Vec3::X)
                .extend(t.w * if flip_winding_order { -1.0 } else { 1.0 })
                .to_array()
        }));
        match uvs {
            Some(uvs) => self.mesh.uvs.extend(uvs),
            None => self
                .mesh
                .uvs
                .extend(std::iter::repeat_n([0.0, 0.0], vertex_count)),
        }
        match colors {
            Some(colors) => self.mesh.colors.extend(colors),
            None => self
                .mesh
                .colors
                .extend(std::iter::repeat_n([1.0; 4], vertex_count)),
        }
        self.mesh
            .material_ids
            .extend(std::iter::repeat_n(material_index, vertex_count));
        Ok(())
    }

    fn load_material(&mut self, mat: &gltf::Material) -> anyhow::Result<MaterialDesc> {
        let pbr = mat.pbr_metallic_roughness();
        let mut map_transforms = [IDENTITY_MAP_TRANSFORM; 4];

        let albedo_map = match pbr.base_color_texture() {
            Some(info) => {
                map_transforms[0] = texture_transform_to_matrix(info.texture_transform());
                Some(self.texture(info.texture(), TextureKind::Color)?)
            }
            None => None,
        };
        let normal_map = match mat.normal_texture() {
            Some(info) => Some(self.texture(info.texture(), TextureKind::Data)?),
            None => None,
        };
        let metallic_roughness_map = match pbr.metallic_roughness_texture() {
            Some(info) => {
                map_transforms[2] = texture_transform_to_matrix(info.texture_transform());
                Some(self.texture(info.texture(), TextureKind::MetallicRoughness)?)
            }
            None => None,
        };
        let emissive_map = match mat.emissive_texture() {
            Some(info) => {
                map_transforms[3] = texture_transform_to_matrix(info.texture_transform());
                Some(self.texture(info.texture(), TextureKind::Color)?)
            }
            None => None,
        };

        let emissive_strength = mat.emissive_strength().unwrap_or(1.0);
        Ok(MaterialDesc {
            base_color: pbr.base_color_factor(),
            roughness: pbr.roughness_factor(),
            metalness: pbr.metallic_factor(),
            emissive: mat.emissive_factor().map(|e| e * emissive_strength),
            albedo_map,
            normal_map,
            metallic_roughness_map,
            emissive_map,
            map_transforms,
        })
    }

    fn texture(&mut self, texture: gltf::Texture, kind: TextureKind) -> anyhow::Result<TextureRef> {
        let image_index = texture.source().index();
        if let Some(&index) = self.textures.get(&(image_index, kind)) {
            return Ok(TextureRef::Mesh(index));
        }

        let image = self
            .images
            .get(image_index)
            .ok_or_else(|| anyhow::anyhow!("glTF image {image_index} is missing"))?;
        let mut rgba = to_rgba8(image)?;
        if kind == TextureKind::MetallicRoughness {
            for texel in rgba.as_chunks_mut::<4>().0 {
                let [_, roughness, metalness, a] = *texel;
                *texel = [roughness, metalness, 0, a];
            }
        }

        let format = match kind {
            TextureKind::Color => Format::R8G8B8A8Srgb,
            TextureKind::Data | TextureKind::MetallicRoughness => Format::R8G8B8A8Unorm,
        };
        let texture = TextureData {
            extent: [image.width, image.height],
            format,
            mips: build_mips(
                [image.width, image.height],
                rgba,
                kind == TextureKind::Color,
            ),
        };

        let index = self.mesh.textures.len();
        self.mesh.textures.push(texture);
        self.textures.insert((image_index, kind), index);
        Ok(TextureRef::Mesh(index))
    }
}

/// A `KHR_texture_transform` as the renderer's row-major 2x2 matrix plus
/// offset.
fn texture_transform_to_matrix(xform: Option<gltf::texture::TextureTransform>) -> [f32; 6] {
    let Some(xform) = xform else {
        return IDENTITY_MAP_TRANSFORM;
    };
    let r = xform.rotation();
    let s = xform.scale();
    let o = xform.offset();
    [
        r.cos() * s[0],
        r.sin() * s[1],
        -r.sin() * s[0],
        r.cos() * s[1],
        o[0],
        o[1],
    ]
}

/// Decoded glTF image texels as tightly packed RGBA8.
fn to_rgba8(image: &gltf::image::Data) -> anyhow::Result<Vec<u8>> {
    use gltf::image::Format as F;

    let texel_count = (image.width * image.height) as usize;
    let px = &image.pixels;
    let u16_at = |i: usize| u16::from_le_bytes([px[i * 2], px[i * 2 + 1]]);
    let f32_at =
        |i: usize| f32::from_le_bytes([px[i * 4], px[i * 4 + 1], px[i * 4 + 2], px[i * 4 + 3]]);
    let unorm16 = |v: u16| (v >> 8) as u8;
    let unorm_f32 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;

    let mut out = Vec::with_capacity(texel_count * 4);
    for i in 0..texel_count {
        let texel = match image.format {
            F::R8 => [px[i], px[i], px[i], 255],
            F::R8G8 => [px[i * 2], px[i * 2 + 1], 0, 255],
            F::R8G8B8 => [px[i * 3], px[i * 3 + 1], px[i * 3 + 2], 255],
            F::R8G8B8A8 => [px[i * 4], px[i * 4 + 1], px[i * 4 + 2], px[i * 4 + 3]],
            F::R16 => {
                let v = unorm16(u16_at(i));
                [v, v, v, 255]
            }
            F::R16G16 => [unorm16(u16_at(i * 2)), unorm16(u16_at(i * 2 + 1)), 0, 255],
            F::R16G16B16 => [
                unorm16(u16_at(i * 3)),
                unorm16(u16_at(i * 3 + 1)),
                unorm16(u16_at(i * 3 + 2)),
                255,
            ],
            F::R16G16B16A16 => [
                unorm16(u16_at(i * 4)),
                unorm16(u16_at(i * 4 + 1)),
                unorm16(u16_at(i * 4 + 2)),
                unorm16(u16_at(i * 4 + 3)),
            ],
            F::R32G32B32FLOAT => [
                unorm_f32(f32_at(i * 3)),
                unorm_f32(f32_at(i * 3 + 1)),
                unorm_f32(f32_at(i * 3 + 2)),
                255,
            ],
            F::R32G32B32A32FLOAT => [
                unorm_f32(f32_at(i * 4)),
                unorm_f32(f32_at(i * 4 + 1)),
                unorm_f32(f32_at(i * 4 + 2)),
                unorm_f32(f32_at(i * 4 + 3)),
            ],
        };
        out.extend_from_slice(&texel);
    }
    Ok(out)
}

/// A full mip chain of an RGBA8 image, mip 0 first, built with a 2x2 box
/// filter (in linear space for sRGB-encoded images).
fn build_mips(extent: [u32; 2], mip0: Vec<u8>, srgb: bool) -> Vec<Vec<u8>> {
    let levels = 32 - extent[0].max(extent[1]).max(1).leading_zeros();
    let mut mips = Vec::with_capacity(levels as usize);
    mips.push(mip0);

    // Lookup tables: decoding is exact per byte; encoding quantizes the
    // linear value to 12 bits, finer than the 8-bit output needs.
    const ENCODE_STEPS: usize = 4096;
    let decode: [f32; 256] = std::array::from_fn(|v| {
        let c = v as f32 / 255.0;
        if !srgb {
            c
        } else if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    });
    let encode: Vec<u8> = (0..=ENCODE_STEPS)
        .map(|i| {
            let c = i as f32 / ENCODE_STEPS as f32;
            let v = if !srgb {
                c
            } else if c <= 0.003_130_8 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            (v * 255.0 + 0.5) as u8
        })
        .collect();
    let to_linear = |v: u8| decode[v as usize];
    let from_linear = |c: f32| encode[(c.clamp(0.0, 1.0) * ENCODE_STEPS as f32 + 0.5) as usize];

    for level in 1..levels {
        let src = mips.last().unwrap();
        let [sw, sh] = [
            (extent[0] >> (level - 1)).max(1),
            (extent[1] >> (level - 1)).max(1),
        ];
        let [dw, dh] = [(extent[0] >> level).max(1), (extent[1] >> level).max(1)];
        let mut dst = vec![0u8; (dw * dh * 4) as usize];
        for y in 0..dh {
            for x in 0..dw {
                let mut sum = [0.0f32; 4];
                for (sx, sy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let sx = (x * 2 + sx).min(sw - 1);
                    let sy = (y * 2 + sy).min(sh - 1);
                    let i = ((sy * sw + sx) * 4) as usize;
                    for c in 0..3 {
                        sum[c] += to_linear(src[i + c]);
                    }
                    sum[3] += src[i + 3] as f32 / 255.0;
                }
                let o = ((y * dw + x) * 4) as usize;
                for c in 0..3 {
                    dst[o + c] = from_linear(sum[c] * 0.25);
                }
                dst[o + 3] = (sum[3] * 0.25 * 255.0 + 0.5) as u8;
            }
        }
        mips.push(dst);
    }
    mips
}

struct TangentCalcContext<'a> {
    indices: &'a [u32],
    positions: &'a [[f32; 3]],
    normals: &'a [[f32; 3]],
    uvs: &'a [[f32; 2]],
    tangents: &'a mut [[f32; 4]],
}

impl mikktspace::Geometry for TangentCalcContext<'_> {
    fn num_faces(&self) -> usize {
        self.indices.len() / 3
    }

    fn num_vertices_of_face(&self, _face: usize) -> usize {
        3
    }

    fn position(&self, face: usize, vert: usize) -> [f32; 3] {
        self.positions[self.indices[face * 3 + vert] as usize]
    }

    fn normal(&self, face: usize, vert: usize) -> [f32; 3] {
        self.normals[self.indices[face * 3 + vert] as usize]
    }

    fn tex_coord(&self, face: usize, vert: usize) -> [f32; 2] {
        self.uvs[self.indices[face * 3 + vert] as usize]
    }

    fn set_tangent_encoded(&mut self, tangent: [f32; 4], face: usize, vert: usize) {
        self.tangents[self.indices[face * 3 + vert] as usize] = tangent;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_chain_reaches_one_texel() {
        let mips = build_mips([5, 3], vec![128; 5 * 3 * 4], true);
        let sizes: Vec<usize> = mips.iter().map(Vec::len).collect();
        assert_eq!(sizes, vec![5 * 3 * 4, 2 * 4, 4]);
        // A constant image stays constant.
        assert!(mips.iter().flatten().all(|&v| v.abs_diff(128) <= 1));
    }
}
