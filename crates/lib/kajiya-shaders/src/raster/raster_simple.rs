//! The G-buffer vertex and fragment shaders.
//!
//! Ported from kajiya's `raster_simple_vs.hlsl` and `raster_simple_ps.hlsl`
//! (Embark Studios, MIT OR Apache-2.0).

use crate::shared::frame_constants::FrameConstants;
use crate::shared::gbuffer::{GbufferData, perceptual_roughness_to_roughness};
use crate::shared::math::square;
use crate::shared::mesh::{
    InstanceDynamicConstants, MATERIAL_DESCRIPTOR_SIZE, MaterialDescriptor, MeshDescriptor,
    PACKED_VERTEX_SIZE, Vertex,
};
use crate::shared::passes::raster::{InstanceTransform, RasterConstants};
use crate::shared::prelude::*;
use crate::shared::render_overrides::render_override_flags;
use crate::util::bindless::{BindlessTextures, bindless_texture};
use spirv_std::Sampler;
use spirv_std::arch::{Derivative, kill};
use spirv_std::spirv;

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

#[spirv(vertex)]
pub fn raster_simple_vs(
    #[spirv(vertex_index)] vid: i32,
    #[spirv(push_constant)] push_constants: &RasterConstants,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)]
    instance_transforms_dyn: &[InstanceTransform],
    #[spirv(storage_buffer, descriptor_set = 1, binding = 0)] meshes: &[MeshDescriptor],
    #[spirv(storage_buffer, descriptor_set = 1, binding = 1)] vertices: &[u32],
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(position)] out_position: &mut Vec4,
    out_color: &mut Vec4,
    out_uv: &mut Vec2,
    out_normal: &mut Vec3,
    #[spirv(flat)] out_material_id: &mut u32,
    out_tangent: &mut Vec3,
    out_bitangent: &mut Vec3,
    out_vs_pos: &mut Vec3,
    out_prev_vs_pos: &mut Vec3,
) {
    let vid = vid as u32;
    let mesh = meshes[push_constants.mesh_index as usize];
    let transform = instance_transforms_dyn[push_constants.draw_index as usize];

    let core = load_vec4(vertices, vid * PACKED_VERTEX_SIZE + mesh.vertex_core_offset);
    let v = Vertex::unpack([
        core.x.to_bits(),
        core.y.to_bits(),
        core.z.to_bits(),
        core.w.to_bits(),
    ]);

    let v_color = if mesh.vertex_aux_offset != 0 {
        load_vec4(vertices, vid * 16 + mesh.vertex_aux_offset)
    } else {
        Vec4::ONE
    };

    let v_tangent_packed = if mesh.vertex_tangent_offset != 0 {
        load_vec4(vertices, vid * 16 + mesh.vertex_tangent_offset)
    } else {
        Vec4::new(1.0, 0.0, 0.0, 1.0)
    };

    let uv = load_vec2(vertices, vid * 8 + mesh.vertex_uv_offset);
    let material_id = vertices[((vid * 4 + mesh.vertex_mat_offset) >> 2) as usize];

    let view_constants = &frame_constants.view_constants;
    let ws_pos = transform.transform_point(v.position);
    let vs_pos = view_constants.world_to_view * ws_pos.extend(1.0);
    let cs_pos = view_constants.view_to_sample * vs_pos;

    let prev_ws_pos = transform.prev_transform_point(v.position);
    let prev_vs_pos = view_constants.world_to_view * prev_ws_pos.extend(1.0);

    *out_position = cs_pos;
    *out_color = v_color;
    *out_uv = uv;
    *out_normal = v.normal;
    *out_material_id = material_id;
    *out_tangent = v_tangent_packed.xyz();
    *out_bitangent = (v.normal.cross(v_tangent_packed.xyz()) * v_tangent_packed.w).normalize();
    *out_vs_pos = vs_pos.xyz() / vs_pos.w;
    *out_prev_vs_pos = prev_vs_pos.xyz() / prev_vs_pos.w;
}

#[spirv(fragment)]
pub fn raster_simple_ps(
    in_color: Vec4,
    in_uv: Vec2,
    in_normal: Vec3,
    #[spirv(flat)] in_material_id: u32,
    in_tangent: Vec3,
    in_bitangent: Vec3,
    in_vs_pos: Vec3,
    in_prev_vs_pos: Vec3,
    #[spirv(push_constant)] push_constants: &RasterConstants,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)]
    instance_transforms_dyn: &[InstanceTransform],
    #[spirv(storage_buffer, descriptor_set = 1, binding = 0)] meshes: &[MeshDescriptor],
    #[spirv(storage_buffer, descriptor_set = 1, binding = 1)] vertices: &[u32],
    #[spirv(descriptor_set = 1, binding = 3)] bindless_textures: &BindlessTextures,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(storage_buffer, descriptor_set = 2, binding = 1)]
    instance_dynamic_parameters_dyn: &[InstanceDynamicConstants],
    #[spirv(descriptor_set = 0, binding = 32)] sampler_llr: &Sampler,
    out_geometric_normal: &mut Vec4,
    out_gbuffer: &mut Vec4,
    out_velocity: &mut Vec4,
) {
    let draw_index = push_constants.draw_index as usize;
    let mesh = meshes[push_constants.mesh_index as usize];
    let material = MaterialDescriptor::load(
        vertices,
        mesh.mat_data_offset + in_material_id * MATERIAL_DESCRIPTOR_SIZE,
    );
    let overrides = &frame_constants.render_overrides;

    let lod_bias = -0.5;

    // As in kajiya: albedo uses UV transform 0, metalness-roughness 2,
    // emissive 3, and the normal map samples untransformed UVs.
    let albedo_uv = material.transform_uv(in_uv, 0);
    let albedo_texel: Vec4 = bindless_texture(bindless_textures, material.maps.albedo).sample_bias(
        *sampler_llr,
        albedo_uv,
        lod_bias,
    );
    if albedo_texel.w < 0.5 {
        kill();
    }

    let albedo = albedo_texel.xyz() * material.base_color().xyz() * in_color.xyz();

    let spec_uv = material.transform_uv(in_uv, 2);
    let metalness_roughness: Vec4 = bindless_texture(
        bindless_textures,
        material.maps.metallic_roughness,
    )
    .sample_bias(*sampler_llr, spec_uv, lod_bias);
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

    let transform = instance_transforms_dyn[draw_index];
    let mut normal_os = in_normal;
    if !overrides.has_flag(render_override_flags::NO_NORMAL_MAPS) {
        let normal_texel: Vec4 = bindless_texture(bindless_textures, material.maps.normal)
            .sample_bias(*sampler_llr, in_uv, lod_bias);
        let mut ts_normal = (normal_texel.xy() * 2.0 - Vec2::ONE).extend(0.0);
        ts_normal.z = (1.0 - ts_normal.xy().dot(ts_normal.xy())).max(0.01).sqrt();

        if overrides.has_flag(render_override_flags::FLIP_NORMAL_MAP_YZ) {
            ts_normal.y = -ts_normal.y;
            ts_normal.z = -ts_normal.z;
        }

        if in_bitangent.dot(in_bitangent) > 0.0 {
            // HLSL `mul(ts_normal, float3x3(t, b, n))`.
            normal_os =
                in_tangent * ts_normal.x + in_bitangent * ts_normal.y + in_normal * ts_normal.z;
        }
    }
    let mut normal_ws = transform.transform_vector(normal_os).normalize();

    // The geometric normal, derived from the view-space position.
    let d1 = in_vs_pos.dfdx();
    let d2 = in_vs_pos.dfdy();
    let geometric_normal_vs = d2.cross(d1).normalize();
    let geometric_normal_ws = frame_constants.direction_view_to_world(geometric_normal_vs);

    // Fix invalid normals.
    if normal_ws.dot(geometric_normal_ws) < 0.0 {
        normal_ws = -normal_ws;
    }

    if overrides.has_flag(render_override_flags::FORCE_FACE_NORMALS) {
        normal_ws = geometric_normal_ws;
    }

    let emissive_uv = material.transform_uv(in_uv, 3);
    let emissive_texel: Vec4 = bindless_texture(bindless_textures, material.maps.emissive)
        .sample_bias(*sampler_llr, emissive_uv, lod_bias);
    let emissive = emissive_texel.xyz()
        * material.emissive()
        * instance_dynamic_parameters_dyn[draw_index].emissive_multiplier
        * frame_constants.pre_exposure;

    let gbuffer = GbufferData {
        albedo,
        emissive,
        normal: normal_ws,
        roughness,
        metalness,
    }
    .pack();

    *out_geometric_normal = (geometric_normal_vs * 0.5 + Vec3::splat(0.5)).extend(0.0);
    *out_gbuffer = Vec4::new(
        f32::from_bits(gbuffer.v.x),
        f32::from_bits(gbuffer.v.y),
        f32::from_bits(gbuffer.v.z),
        f32::from_bits(gbuffer.v.w),
    );
    *out_velocity = (in_prev_vs_pos - in_vs_pos).extend(0.0);
}
