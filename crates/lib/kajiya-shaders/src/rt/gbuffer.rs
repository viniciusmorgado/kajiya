//! The G-buffer hit group and miss shader: a hit fills the payload with the
//! surface, packed like the rasterized G-buffer.
//!
//! Ported from kajiya's `rt/gbuffer.rchit.hlsl` and `rt/gbuffer.rmiss.hlsl`
//! (Embark Studios, MIT OR Apache-2.0). As in kajiya, normal maps are not
//! applied to ray-traced hits (the code is disabled there).

use crate::shared::constants::material_flags;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::gbuffer::{GbufferData, perceptual_roughness_to_roughness};
use crate::shared::math::square;
use crate::shared::mesh::{
    InstanceDynamicConstants, MATERIAL_DESCRIPTOR_SIZE, MaterialDescriptor, MeshDescriptor,
    PACKED_VERTEX_SIZE, Vertex,
};
use crate::shared::prelude::*;
use crate::shared::render_overrides::render_override_flags;
use crate::shared::rt::GbufferRayPayload;
use crate::util::bindless::{BindlessTextures, bindless_texture};
use spirv_std::matrix::Matrix4x3;
use spirv_std::{Sampler, spirv};

/// Misses leave the payload as the tracer initialized it (`t = FLT_MAX`).
#[spirv(miss)]
pub fn gbuffer_rmiss(#[spirv(incoming_ray_payload)] _payload: &mut GbufferRayPayload) {}

fn load_vec4(vertices: &[u32], byte_offset: u32) -> Vec4 {
    let i = (byte_offset >> 2) as usize;
    Vec4::new(
        f32::from_bits(vertices[i]),
        f32::from_bits(vertices[i + 1]),
        f32::from_bits(vertices[i + 2]),
        f32::from_bits(vertices[i + 3]),
    )
}

fn load_vec2(vertices: &[u32], byte_offset: u32) -> Vec2 {
    let i = (byte_offset >> 2) as usize;
    Vec2::new(f32::from_bits(vertices[i]), f32::from_bits(vertices[i + 1]))
}

fn load_vertex(vertices: &[u32], byte_offset: u32) -> Vertex {
    let core = load_vec4(vertices, byte_offset);
    Vertex::unpack([
        core.x.to_bits(),
        core.y.to_bits(),
        core.z.to_bits(),
        core.w.to_bits(),
    ])
}

fn twice_triangle_area(p0: Vec3, p1: Vec3, p2: Vec3) -> f32 {
    (p1 - p0).cross(p2 - p0).length()
}

fn twice_uv_area(t0: Vec2, t1: Vec2, t2: Vec2) -> f32 {
    ((t1.x - t0.x) * (t2.y - t0.y) - (t2.x - t0.x) * (t1.y - t0.y)).abs()
}

/// The mip level of a bindless texture for a ray cone (Ray Tracing Gems,
/// chapter 20). Sizes come from the bindless size table, as in kajiya
/// (which avoids `GetDimensions`).
fn texture_lod(
    texture_sizes: &[Vec4],
    texture_index: u32,
    triangle_constant: f32,
    ray_direction: Vec3,
    surf_normal: Vec3,
    cone_width: f32,
) -> f32 {
    let wh = texture_sizes[texture_index as usize].xy();
    let mut lambda = triangle_constant;
    lambda += cone_width.abs().log2();
    lambda += 0.5 * (wh.x * wh.y).log2();
    // Blurs a lot at grazing angles, as in kajiya.
    lambda -= ray_direction.normalize().dot(surf_normal).abs().log2();
    lambda
}

#[spirv(closest_hit)]
pub fn gbuffer_rchit(
    #[spirv(incoming_ray_payload)] payload: &mut GbufferRayPayload,
    #[spirv(hit_attribute)] bary: &mut Vec2,
    #[spirv(world_ray_origin)] world_ray_origin: Vec3,
    #[spirv(world_ray_direction)] world_ray_direction: Vec3,
    #[spirv(ray_tmax)] ray_t: f32,
    #[spirv(object_to_world)] object_to_world: Matrix4x3,
    #[spirv(instance_custom_index)] mesh_index: u32,
    #[spirv(instance_id)] instance_index: u32,
    #[spirv(primitive_id)] primitive_index: u32,
    #[spirv(storage_buffer, descriptor_set = 1, binding = 0)] meshes: &[MeshDescriptor],
    #[spirv(storage_buffer, descriptor_set = 1, binding = 1)] vertices: &[u32],
    #[spirv(storage_buffer, descriptor_set = 1, binding = 2)] texture_sizes: &[Vec4],
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(storage_buffer, descriptor_set = 2, binding = 1)]
    instance_dynamic_parameters_dyn: &[InstanceDynamicConstants],
    #[spirv(descriptor_set = 0, binding = 32)] sampler_llr: &Sampler,
) {
    let object_to_world = object_to_world.to_affine3a();
    let hit_point = world_ray_origin + world_ray_direction * ray_t;
    let hit_dist = (hit_point - world_ray_origin).length();

    let barycentrics = Vec3::new(1.0 - bary.x - bary.y, bary.x, bary.y);

    let mesh = meshes[mesh_index as usize];

    let index_base = (mesh.index_offset >> 2) as usize + primitive_index as usize * 3;
    let ind = UVec3::new(
        vertices[index_base],
        vertices[index_base + 1],
        vertices[index_base + 2],
    );

    let v0 = load_vertex(
        vertices,
        ind.x * PACKED_VERTEX_SIZE + mesh.vertex_core_offset,
    );
    let v1 = load_vertex(
        vertices,
        ind.y * PACKED_VERTEX_SIZE + mesh.vertex_core_offset,
    );
    let v2 = load_vertex(
        vertices,
        ind.z * PACKED_VERTEX_SIZE + mesh.vertex_core_offset,
    );
    let mut normal =
        v0.normal * barycentrics.x + v1.normal * barycentrics.y + v2.normal * barycentrics.z;

    let surf_normal_os = (v1.position - v0.position)
        .cross(v2.position - v0.position)
        .normalize();
    let surf_normal_ws = object_to_world
        .transform_vector3(surf_normal_os)
        .normalize();

    let overrides = &frame_constants.render_overrides;
    if overrides.has_flag(render_override_flags::FORCE_FACE_NORMALS) {
        normal = surf_normal_os;
    }

    let v_color = if mesh.vertex_aux_offset != 0 {
        load_vec4(vertices, ind.x * 16 + mesh.vertex_aux_offset) * barycentrics.x
            + load_vec4(vertices, ind.y * 16 + mesh.vertex_aux_offset) * barycentrics.y
            + load_vec4(vertices, ind.z * 16 + mesh.vertex_aux_offset) * barycentrics.z
    } else {
        Vec4::ONE
    };

    let uv0 = load_vec2(vertices, ind.x * 8 + mesh.vertex_uv_offset);
    let uv1 = load_vec2(vertices, ind.y * 8 + mesh.vertex_uv_offset);
    let uv2 = load_vec2(vertices, ind.z * 8 + mesh.vertex_uv_offset);
    let uv = uv0 * barycentrics.x + uv1 * barycentrics.y + uv2 * barycentrics.z;

    let cone_width = payload.ray_cone.width_at_t(hit_dist);
    let v0_pos_ws = object_to_world.transform_point3(v0.position);
    let v1_pos_ws = object_to_world.transform_point3(v1.position);
    let v2_pos_ws = object_to_world.transform_point3(v2.position);
    let lod_triangle_constant = 0.5
        * (twice_uv_area(uv0, uv1, uv2) / twice_triangle_area(v0_pos_ws, v1_pos_ws, v2_pos_ws))
            .log2();

    let material_id = vertices[((ind.x * 4 + mesh.vertex_mat_offset) >> 2) as usize];
    let material = MaterialDescriptor::load(
        vertices,
        mesh.mat_data_offset + material_id * MATERIAL_DESCRIPTOR_SIZE,
    );

    let albedo_uv = material.transform_uv(uv, 0);
    let albedo_lod = texture_lod(
        texture_sizes,
        material.maps.albedo,
        lod_triangle_constant,
        world_ray_direction,
        surf_normal_ws,
        cone_width,
    );
    let albedo_texel: Vec4 = bindless_texture(bindless_textures, material.maps.albedo)
        .sample_by_lod(*sampler_llr, albedo_uv, albedo_lod);
    let albedo = albedo_texel.xyz() * material.base_color().xyz() * v_color.xyz();

    let spec_uv = material.transform_uv(uv, 2);
    let spec_lod = texture_lod(
        texture_sizes,
        material.maps.metallic_roughness,
        lod_triangle_constant,
        world_ray_direction,
        surf_normal_ws,
        cone_width,
    );
    let metalness_roughness: Vec4 = bindless_texture(
        bindless_textures,
        material.maps.metallic_roughness,
    )
    .sample_by_lod(*sampler_llr, spec_uv, spec_lod);
    let perceptual_roughness = material.roughness_mult * metalness_roughness.x;
    let mut roughness = perceptual_roughness_to_roughness(perceptual_roughness).clamp(1e-4, 1.0);
    let mut metalness = metalness_roughness.y * material.metalness_factor;

    if overrides.has_flag(render_override_flags::NO_METAL) {
        metalness = 0.0;
    }

    let roughness_scale = overrides.material_roughness_scale;
    if roughness_scale <= 1.0 {
        roughness *= roughness_scale;
    } else {
        roughness = square(roughness.sqrt().lerp(1.0, 1.0 - 1.0 / roughness_scale));
    }

    let emissive_uv = material.transform_uv(uv, 3);
    let emissive_lod = texture_lod(
        texture_sizes,
        material.maps.emissive,
        lod_triangle_constant,
        world_ray_direction,
        surf_normal_ws,
        cone_width,
    );

    // Lights get no emissive, except from the eye: they are sampled
    // explicitly, but their surface must still show up on screen.
    let mut emissive = Vec3::ZERO;
    if payload.path_length == 0 || (material.flags & material_flags::EMISSIVE_USED_AS_LIGHT) == 0 {
        let emissive_texel: Vec4 = bindless_texture(bindless_textures, material.maps.emissive)
            .sample_by_lod(*sampler_llr, emissive_uv, emissive_lod);
        emissive = emissive_texel.xyz()
            * material.emissive()
            * instance_dynamic_parameters_dyn[instance_index as usize].emissive_multiplier
            * frame_constants.pre_exposure;
    }

    let mut normal_ws = object_to_world.transform_vector3(normal).normalize();

    // Force double-sided.
    if world_ray_direction.dot(normal_ws) > 0.0 {
        normal_ws = -normal_ws;
    }

    payload.gbuffer_packed = GbufferData {
        albedo,
        emissive,
        normal: normal_ws,
        roughness,
        metalness,
    }
    .pack();
    payload.t = ray_t;
}
