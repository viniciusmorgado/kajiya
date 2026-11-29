//! G-buffer encoding: one `RGBA32_UINT` texel per pixel.

use crate::glam::{UVec4, Vec2, Vec3, Vec4};
use crate::pack::{
    f16x2_to_vec2, float3_to_rgb9e5, pack_color_888, pack_normal_11_10_11, rgb9e5_to_float3,
    unpack_color_888, unpack_normal_11_10_11, vec2_to_f16x2,
};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GbufferDataPacked {
    pub v: UVec4,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GbufferData {
    pub albedo: Vec3,
    pub emissive: Vec3,
    pub normal: Vec3,
    pub roughness: f32,
    pub metalness: f32,
}

pub fn roughness_to_perceptual_roughness(r: f32) -> f32 {
    r.sqrt()
}

pub fn perceptual_roughness_to_roughness(r: f32) -> f32 {
    r * r
}

impl GbufferData {
    pub fn pack(&self) -> GbufferDataPacked {
        GbufferDataPacked {
            v: UVec4::new(
                pack_color_888(self.albedo),
                pack_normal_11_10_11(self.normal).to_bits(),
                vec2_to_f16x2(Vec2::new(
                    roughness_to_perceptual_roughness(self.roughness),
                    self.metalness,
                )),
                float3_to_rgb9e5(self.emissive),
            ),
        }
    }
}

impl GbufferDataPacked {
    pub fn unpack(&self) -> GbufferData {
        let roughness_metalness = f16x2_to_vec2(self.v.z);
        GbufferData {
            albedo: self.unpack_albedo(),
            emissive: self.unpack_emissive(),
            normal: self.unpack_normal(),
            roughness: perceptual_roughness_to_roughness(roughness_metalness.x),
            metalness: roughness_metalness.y,
        }
    }

    pub fn unpack_normal(&self) -> Vec3 {
        unpack_normal_11_10_11(f32::from_bits(self.v.y))
    }

    pub fn unpack_albedo(&self) -> Vec3 {
        unpack_color_888(self.v.x)
    }

    pub fn unpack_emissive(&self) -> Vec3 {
        rgb9e5_to_float3(self.v.w)
    }

    pub fn to_vec4(&self) -> Vec4 {
        Vec4::new(
            f32::from_bits(self.v.x),
            f32::from_bits(self.v.y),
            f32::from_bits(self.v.z),
            f32::from_bits(self.v.w),
        )
    }
}

impl From<UVec4> for GbufferDataPacked {
    fn from(v: UVec4) -> Self {
        Self { v }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gbuffer_round_trip() {
        let data = GbufferData {
            albedo: Vec3::new(0.5, 0.25, 0.75),
            emissive: Vec3::new(2.0, 0.0, 1.0),
            normal: Vec3::new(0.0, 1.0, 0.0),
            roughness: 0.36,
            metalness: 1.0,
        };
        let back = data.pack().unpack();
        assert!((back.albedo - data.albedo).abs().max_element() < 0.05);
        assert!((back.emissive - data.emissive).abs().max_element() < 0.02);
        assert!(back.normal.dot(data.normal) > 0.999);
        assert!((back.roughness - data.roughness).abs() < 0.01);
        assert_eq!(back.metalness, 1.0);
    }
}
