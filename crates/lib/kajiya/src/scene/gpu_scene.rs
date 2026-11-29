//! The GPU scene: one vertex buffer every mesh is packed into, the mesh
//! records, the bindless textures, the instances, and the ray tracing
//! acceleration structures when the device supports them.
//!
//! Derived from the scene half of kajiya's `world_renderer.rs` (Embark
//! Studios, MIT OR Apache-2.0).

use super::bindless::{BindlessDescriptorSet, BindlessImageHandle, bindless_predefined_set};
use super::handles::{InstanceId, MeshId, RawHandle, SlotKey, SlotMap};
use super::mesh::{
    AddMeshOptions, MaterialMap, MeshData, ResolveTexture, TextureData, TextureRef, pack_mesh,
};
use crate::error::RendererError;
use crate::passes::raster::{RasterDraw, RasterMeshesData};
use crate::shared::constants::MAX_GPU_MESHES;
use crate::shared::lights::TriangleLight;
use crate::shared::mesh::{InstanceDynamicConstants, MESH_DESCRIPTOR_SIZE, PACKED_VERTEX_SIZE};
use crate::shared::passes::raster::InstanceTransform;
use glam::{Affine3A, Vec3};
use kajiya_backend::ray_tracing::{
    RayTracingBottomAccelerationDesc, RayTracingGeometryDesc, RayTracingGeometryPart,
};
use kajiya_backend::{
    AccessType, Buffer, BufferDesc, BufferUsage, CommandBuffer, Device, Format, Image, ImageDesc,
    ImageSubResourceData, ImageUsage, RayTracingAcceleration, pipeline::DescriptorSet,
    ray_tracing::RayTracingAccelerationScratchBuffer, ray_tracing::RayTracingInstanceDesc,
};
use kajiya_rg::{Handle, TemporalRenderGraph};
use std::sync::Arc;

/// Default size of the vertex buffer every mesh is packed into. kajiya
/// reserves 1 GiB; this is a smaller default, see
/// [`super::super::WorldRendererOptions::vertex_buffer_capacity`].
pub const DEFAULT_VERTEX_BUFFER_CAPACITY: usize = 256 * 1024 * 1024;

/// Space reserved for the TLAS, so it is rebuilt in place every frame.
const TLAS_PREALLOCATE_BYTES: usize = 32 * 1024 * 1024;

/// Per-instance parameters the shaders read (set 2, binding 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstanceDynamicParameters {
    pub emissive_multiplier: f32,
}

impl Default for InstanceDynamicParameters {
    fn default() -> Self {
        Self {
            emissive_multiplier: 1.0,
        }
    }
}

impl InstanceDynamicParameters {
    pub fn to_gpu(self) -> InstanceDynamicConstants {
        InstanceDynamicConstants {
            emissive_multiplier: self.emissive_multiplier,
            ..Default::default()
        }
    }
}

/// One placed mesh. `prev_transform` is last frame's transform, for motion
/// vectors.
#[derive(Clone, Copy, Debug)]
pub struct MeshInstance {
    pub transform: Affine3A,
    pub prev_transform: Affine3A,
    pub mesh: MeshId,
    pub dynamic_parameters: InstanceDynamicParameters,
}

/// A mesh in the vertex buffer.
pub struct UploadedMesh {
    /// Byte offset of its `u32` indices in the vertex buffer.
    pub index_buffer_offset: u64,
    pub index_count: u32,
    /// Emissive triangles in object space.
    pub lights: Vec<TriangleLight>,
    pub blas: Option<Arc<RayTracingAcceleration>>,
}

struct SceneRayTracing {
    tlas: Arc<RayTracingAcceleration>,
    scratch: RayTracingAccelerationScratchBuffer,
}

/// Default textures of materials without a map.
struct DefaultTextures {
    white: BindlessImageHandle,
    flat_normal: BindlessImageHandle,
}

struct Resolver<'a> {
    mesh_textures: &'a [BindlessImageHandle],
    defaults: &'a DefaultTextures,
}

impl ResolveTexture for Resolver<'_> {
    fn resolve(&self, texture: Option<TextureRef>, map: MaterialMap) -> u32 {
        match texture {
            Some(TextureRef::Mesh(index)) => self.mesh_textures[index].0,
            Some(TextureRef::Image(handle)) => handle.0,
            None if map == MaterialMap::Normal => self.defaults.flat_normal.0,
            None => self.defaults.white.0,
        }
    }
}

pub struct GpuScene {
    device: Arc<Device>,
    bindless: BindlessDescriptorSet,
    mesh_buffer: Buffer,
    vertex_buffer: Arc<Buffer>,
    vertex_buffer_written: u64,
    meshes: Vec<UploadedMesh>,
    instances: SlotMap<InstanceId, MeshInstance>,
    defaults: Option<DefaultTextures>,
    ray_tracing: Option<SceneRayTracing>,
}

impl GpuScene {
    /// An empty scene. With `ray_tracing`, meshes get a BLAS and the scene
    /// a TLAS (the device must support ray tracing).
    pub fn new(
        device: &Arc<Device>,
        vertex_buffer_capacity: usize,
        ray_tracing: bool,
    ) -> Result<Self, RendererError> {
        // The whole vertex buffer is bound as one storage buffer, so it can
        // be no larger than the device allows (128 MiB on some drivers).
        let vertex_buffer_capacity =
            vertex_buffer_capacity.min(device.capabilities().max_storage_buffer_range as usize);
        let mesh_buffer = device.create_buffer(
            BufferDesc::new_cpu_to_gpu(
                MAX_GPU_MESHES as usize * MESH_DESCRIPTOR_SIZE as usize,
                BufferUsage::STORAGE,
            ),
            "mesh buffer",
            None,
        )?;
        let vertex_buffer = Arc::new(device.create_buffer(
            BufferDesc::new_gpu_only(
                vertex_buffer_capacity,
                BufferUsage::STORAGE
                    | BufferUsage::DEVICE_ADDRESS
                    | BufferUsage::INDEX
                    | BufferUsage::TRANSFER_DST
                    | if ray_tracing {
                        BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT
                    } else {
                        BufferUsage::empty()
                    },
            ),
            "vertex buffer",
            None,
        )?);
        let bindless = BindlessDescriptorSet::new(device, &mesh_buffer, &vertex_buffer)?;

        let ray_tracing = if ray_tracing {
            Some(SceneRayTracing {
                // Empty at first; rebuilt in place every frame.
                tlas: Arc::new(
                    device.create_ray_tracing_top_acceleration(&[], TLAS_PREALLOCATE_BYTES)?,
                ),
                scratch: device.create_ray_tracing_acceleration_scratch_buffer()?,
            })
        } else {
            None
        };

        Ok(Self {
            device: device.clone(),
            bindless,
            mesh_buffer,
            vertex_buffer,
            vertex_buffer_written: 0,
            meshes: Vec::new(),
            instances: SlotMap::new(),
            defaults: None,
            ray_tracing,
        })
    }

    /// Creates the white and flat-normal textures that materials without a
    /// map sample. Call once the fixed LUT slots are taken.
    pub(crate) fn add_default_textures(&mut self) -> Result<(), RendererError> {
        let white = self.add_texture(&TextureData::solid(Format::R8G8B8A8Unorm, [255; 4]))?;
        let flat_normal = self.add_texture(&TextureData::solid(
            Format::R8G8B8A8Unorm,
            [128, 128, 255, 255],
        ))?;
        self.defaults = Some(DefaultTextures { white, flat_normal });
        Ok(())
    }

    pub fn ray_tracing_enabled(&self) -> bool {
        self.ray_tracing.is_some()
    }

    pub fn bindless_descriptor_set(&self) -> DescriptorSet {
        self.bindless.raw()
    }

    /// Adds an image to the bindless texture array. It must be in the
    /// shader-read state when frames sample it (uploaded images are).
    pub fn add_image(&mut self, image: Arc<Image>) -> Result<BindlessImageHandle, RendererError> {
        self.bindless.add_image(image)
    }

    /// Uploads `texture` and adds it to the bindless array.
    pub fn add_texture(
        &mut self,
        texture: &TextureData,
    ) -> Result<BindlessImageHandle, RendererError> {
        texture.validate()?;
        let texel_bytes = texture.format.block_bytes();
        let initial_data: Vec<ImageSubResourceData<'_>> = texture
            .mips
            .iter()
            .enumerate()
            .map(|(level, mip)| {
                let w = (texture.extent[0] >> level).max(1) as usize;
                ImageSubResourceData {
                    data: mip,
                    row_pitch: w * texel_bytes,
                    slice_pitch: mip.len(),
                }
            })
            .collect();
        let image = self.device.create_image(
            ImageDesc::new_2d(texture.format, texture.extent)
                .usage(ImageUsage::SAMPLED)
                .mip_levels(texture.mips.len() as u16),
            &initial_data,
        )?;
        self.add_image(Arc::new(image))
    }

    /// Uploads a mesh, its textures and (with ray tracing) its BLAS.
    pub fn add_mesh(
        &mut self,
        mesh: &MeshData,
        options: AddMeshOptions,
    ) -> Result<MeshId, RendererError> {
        let mesh_index = self.meshes.len();
        if mesh_index >= MAX_GPU_MESHES as usize {
            return Err(RendererError::CapacityExceeded {
                what: "GPU mesh buffer",
                needed: mesh_index + 1,
                capacity: MAX_GPU_MESHES as usize,
            });
        }
        for texture in &mesh.textures {
            texture.validate()?;
        }

        let mesh_textures = mesh
            .textures
            .iter()
            .map(|texture| self.add_texture(texture))
            .collect::<Result<Vec<_>, _>>()?;
        let defaults = self
            .defaults
            .as_ref()
            .expect("default textures are created with the scene");
        let packed = pack_mesh(
            mesh,
            options,
            &Resolver {
                mesh_textures: &mesh_textures,
                defaults,
            },
        )?;

        // Every stream is at most 16-byte aligned within the blob.
        let base = self.vertex_buffer_written.next_multiple_of(16);
        packed
            .blob
            .upload(&self.device, &self.vertex_buffer, base)?;
        self.vertex_buffer_written = base + packed.blob.current_offset();

        let descriptor = packed.layout.descriptor(base);
        let mesh_records = self
            .mesh_buffer
            .mapped_slice_mut()
            .expect("the mesh buffer is host visible");
        mesh_records[mesh_index * MESH_DESCRIPTOR_SIZE as usize..][..MESH_DESCRIPTOR_SIZE as usize]
            .copy_from_slice(bytemuck::bytes_of(&descriptor));

        let blas = if self.ray_tracing.is_some() {
            let base_address = self.vertex_buffer.device_address();
            Some(Arc::new(
                self.device.create_ray_tracing_bottom_acceleration(
                    &RayTracingBottomAccelerationDesc {
                        geometries: vec![RayTracingGeometryDesc {
                            vertex_buffer_address: base_address
                                + descriptor.vertex_core_offset as u64,
                            index_buffer_address: base_address + descriptor.index_offset as u64,
                            vertex_format: Format::R32G32B32Sfloat,
                            vertex_stride: PACKED_VERTEX_SIZE as usize,
                            parts: vec![RayTracingGeometryPart {
                                index_count: packed.index_count as usize,
                                index_offset: 0,
                                max_vertex: packed.max_vertex,
                            }],
                        }],
                    },
                )?,
            ))
        } else {
            None
        };

        self.meshes.push(UploadedMesh {
            index_buffer_offset: base + packed.layout.index_offset,
            index_count: packed.index_count,
            lights: packed.lights,
            blas,
        });
        Ok(MeshId::from_raw(RawHandle {
            index: mesh_index as u32,
            generation: 0,
        }))
    }

    pub fn mesh(&self, mesh: MeshId) -> Option<&UploadedMesh> {
        (mesh.generation() == 0)
            .then(|| self.meshes.get(mesh.index() as usize))
            .flatten()
    }

    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    /// Bytes of the vertex buffer in use.
    pub fn vertex_buffer_bytes_used(&self) -> u64 {
        self.vertex_buffer_written
    }

    pub fn add_instance(
        &mut self,
        mesh: MeshId,
        transform: Affine3A,
    ) -> Result<InstanceId, RendererError> {
        if self.mesh(mesh).is_none() {
            return Err(RendererError::InvalidHandle("mesh"));
        }
        Ok(self.instances.insert(MeshInstance {
            transform,
            prev_transform: transform,
            mesh,
            dynamic_parameters: InstanceDynamicParameters::default(),
        }))
    }

    pub fn remove_instance(&mut self, instance: InstanceId) -> Result<(), RendererError> {
        self.instances
            .remove(instance)
            .map(drop)
            .ok_or(RendererError::InvalidHandle("instance"))
    }

    fn instance_mut(&mut self, instance: InstanceId) -> Result<&mut MeshInstance, RendererError> {
        self.instances
            .get_mut(instance)
            .ok_or(RendererError::InvalidHandle("instance"))
    }

    pub fn set_instance_transform(
        &mut self,
        instance: InstanceId,
        transform: Affine3A,
    ) -> Result<(), RendererError> {
        self.instance_mut(instance)?.transform = transform;
        Ok(())
    }

    pub fn instance(&self, instance: InstanceId) -> Option<&MeshInstance> {
        self.instances.get(instance)
    }

    pub fn instance_dynamic_parameters_mut(
        &mut self,
        instance: InstanceId,
    ) -> Result<&mut InstanceDynamicParameters, RendererError> {
        Ok(&mut self.instance_mut(instance)?.dynamic_parameters)
    }

    /// Instances in draw order (the order of the per-instance buffers of a
    /// frame).
    pub fn instances(&self) -> &[MeshInstance] {
        self.instances.values()
    }

    /// The previous transforms become the current ones (end of a frame).
    pub fn store_prev_transforms(&mut self) {
        for inst in self.instances.values_mut() {
            inst.prev_transform = inst.transform;
        }
    }

    /// Whether any instance has triangle lights.
    pub fn any_triangle_lights(&self) -> bool {
        self.instances
            .values()
            .iter()
            .any(|inst| !self.meshes[inst.mesh.index() as usize].lights.is_empty())
    }

    /// The triangle lights of every instance, in world space.
    pub fn world_triangle_lights(&self) -> Vec<TriangleLight> {
        self.instances
            .values()
            .iter()
            .flat_map(|inst| {
                let (_scale, rotation, translation) =
                    inst.transform.to_scale_rotation_translation();
                let emissive_multiplier = Vec3::splat(inst.dynamic_parameters.emissive_multiplier);
                self.meshes[inst.mesh.index() as usize]
                    .lights
                    .iter()
                    .map(move |light| {
                        light
                            .transform(translation, rotation)
                            .scale_radiance(emissive_multiplier)
                    })
            })
            .collect()
    }

    /// The per-instance parameters, in draw order.
    pub fn instance_dynamic_constants(&self) -> Vec<InstanceDynamicConstants> {
        self.instances
            .values()
            .iter()
            .map(|inst| inst.dynamic_parameters.to_gpu())
            .collect()
    }

    /// What the G-buffer raster pass draws this frame.
    pub fn raster_data(&self) -> RasterMeshesData {
        let rows = |t: &Affine3A| {
            InstanceTransform::rows(
                t.matrix3.x_axis.into(),
                t.matrix3.y_axis.into(),
                t.matrix3.z_axis.into(),
                t.translation.into(),
            )
        };
        RasterMeshesData {
            draws: self
                .instances
                .values()
                .iter()
                .map(|inst| {
                    let mesh = &self.meshes[inst.mesh.index() as usize];
                    RasterDraw {
                        mesh_index: inst.mesh.index(),
                        index_buffer_offset: mesh.index_buffer_offset,
                        index_count: mesh.index_count,
                        transform: InstanceTransform {
                            current: rows(&inst.transform),
                            previous: rows(&inst.prev_transform),
                        },
                    }
                })
                .collect(),
            vertex_buffer: self.vertex_buffer.clone(),
            bindless_descriptor_set: self.bindless.raw(),
        }
    }

    /// Registers the bindless set layout with the graph.
    pub fn register_bindless_layout(&self, rg: &mut TemporalRenderGraph) {
        let (index, set) = bindless_predefined_set();
        rg.predefined_descriptor_set_layouts.insert(index, set);
    }

    /// Imports the TLAS and adds a pass that rebuilds it from the current
    /// instances. `None` without ray tracing.
    pub fn prepare_top_level_acceleration(
        &self,
        rg: &mut TemporalRenderGraph,
    ) -> Option<Handle<RayTracingAcceleration>> {
        let ray_tracing = self.ray_tracing.as_ref()?;
        let mut tlas = rg.import(ray_tracing.tlas.clone(), AccessType::AnyShaderReadOther);

        let instances: Vec<RayTracingInstanceDesc> = self
            .instances
            .values()
            .iter()
            .filter_map(|inst| {
                let mesh = &self.meshes[inst.mesh.index() as usize];
                Some(RayTracingInstanceDesc {
                    blas: mesh.blas.clone()?,
                    transformation: inst.transform,
                    mesh_index: inst.mesh.index(),
                })
            })
            .collect();
        let scratch = ray_tracing.scratch.clone();

        let mut pass = rg.add_pass("rebuild tlas");
        let tlas_ref = pass.write(&mut tlas, AccessType::AccelerationStructureBuildWrite);
        pass.render(move |api| {
            let instance_address =
                CommandBuffer::write_tlas_instances(api.dynamic_constants(), &instances);
            let tlas = api.resources.rt_acceleration(tlas_ref);
            api.cb.rebuild_ray_tracing_top_acceleration(
                instance_address,
                instances.len(),
                tlas,
                &scratch,
            )?;
            Ok(())
        });

        Some(tlas)
    }
}
