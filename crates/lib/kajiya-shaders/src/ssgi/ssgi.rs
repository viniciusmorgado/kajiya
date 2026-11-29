//! Half-resolution horizon-based ambient occlusion (and, optionally, the
//! one-bounce screen-space GI it can gather along the way).
//!
//! Ported from kajiya's `ssgi/ssgi.hlsl` (Embark Studios, MIT OR
//! Apache-2.0). kajiya ran it with `USE_AO_ONLY`; here
//! `SsgiConstants::use_ao_only` selects it at runtime. The random jitter
//! variant (blue noise from the bindless set) is not ported.

use super::load;
use crate::shared::frame_constants::FrameConstants;
use crate::shared::gbuffer::GbufferDataPacked;
use crate::shared::math::{cs_to_uv, fast_acos, frac, get_uv_u, sign, smoothstep, step};
use crate::shared::passes::ssgi::SsgiConstants;
use crate::shared::prelude::*;
use crate::shared::view_ray::ViewRayContext;
use crate::util::image::Tex2d;
use core::f32::consts::{FRAC_PI_2, PI};
use spirv_std::{Image, spirv};

const TEMPORAL_ROTATIONS: [f32; 6] = [60.0, 300.0, 180.0, 240.0, 120.0, 0.0];
const TEMPORAL_OFFSETS: [f32; 4] = [0.0, 0.5, 0.25, 0.75];

/// The images every horizon sample reads. Passed by value through the
/// sample functions: Rust-GPU cannot keep references to images in structs.
#[derive(Clone, Copy)]
struct SsgiImages<'a> {
    depth_tex: &'a Tex2d,
    half_view_normal_tex: &'a Tex2d,
    prev_radiance_tex: &'a Tex2d,
    reprojection_tex: &'a Tex2d,
}

/// Per-pixel values every horizon sample reads.
#[derive(Clone, Copy)]
struct SsgiContext {
    sample_to_view: Mat4,
    input_size: Vec2,
    output_size: Vec2,
    depth_size: IVec2,
    input_size_i: IVec2,
    center_vs: Vec3,
    normal_vs: Vec3,
    v_vs: Vec3,
    kernel_radius_ws: f32,
}

fn fetch_lighting(images: SsgiImages<'_>, ctx: &SsgiContext, uv: Vec2) -> Vec3 {
    let px = (ctx.input_size * uv).as_ivec2();
    let reproj = load(images.reprojection_tex, px, ctx.input_size_i);
    let radiance = load(
        images.prev_radiance_tex,
        (ctx.input_size * (uv + reproj.xy())).as_ivec2(),
        ctx.input_size_i,
    )
    .xyz();
    Vec3::ZERO.lerp(radiance, reproj.z)
}

fn fetch_depth(images: SsgiImages<'_>, ctx: &SsgiContext, px: IVec2) -> f32 {
    load(images.depth_tex, px, ctx.depth_size).x
}

fn fetch_normal_vs(images: SsgiImages<'_>, ctx: &SsgiContext, uv: Vec2) -> Vec3 {
    let px = (ctx.output_size * uv).as_ivec2();
    load(images.half_view_normal_tex, px, ctx.depth_size).xyz()
}

/// Updates the horizon of one slice direction with one sample; returns the
/// new horizon cosine.
fn process_sample(
    images: SsgiImages<'_>,
    ctx: &SsgiContext,
    i: u32,
    intsgn: f32,
    mut n_angle: f32,
    prev_sample_vs: &mut Vec3,
    sample_cs: Vec4,
    mut theta_cos_max: f32,
    color_accum: &mut Vec4,
) -> f32 {
    if sample_cs.z > 0.0 {
        let sample_vs4 = ctx.sample_to_view * sample_cs;
        let sample_vs = sample_vs4.xyz() / sample_vs4.w;
        let sample_vs_offset = sample_vs - ctx.center_vs;
        let sample_vs_offset_len = sample_vs_offset.length();

        let sample_theta_cos = sample_vs_offset.dot(ctx.v_vs) / sample_vs_offset_len;
        let sample_distance_normalized = sample_vs_offset_len / ctx.kernel_radius_ws;

        if sample_distance_normalized < 1.0 {
            let sample_influence = smoothstep(1.0, 0.0, sample_distance_normalized);

            let sample_visible = sample_theta_cos >= theta_cos_max;
            let theta_cos_prev = theta_cos_max;
            theta_cos_max = update_horizon_angle(theta_cos_max, sample_theta_cos, sample_influence);

            if sample_visible {
                let mut lighting = fetch_lighting(images, ctx, cs_to_uv(sample_cs.xy()));

                let sample_normal_vs = fetch_normal_vs(images, ctx, cs_to_uv(sample_cs.xy()));
                let mut theta_cos_prev_trunc = theta_cos_prev;

                // Account for the sampled surface's normal, and how it faces
                // the center pixel.
                if i > 0 {
                    let p1 = *prev_sample_vs
                        * intersect_dir_plane_onesided(
                            *prev_sample_vs,
                            sample_normal_vs,
                            sample_vs,
                        )
                        .min(intersect_dir_plane_onesided(
                            *prev_sample_vs,
                            ctx.normal_vs,
                            ctx.center_vs,
                        ));

                    theta_cos_prev_trunc = (p1 - ctx.center_vs)
                        .normalize()
                        .dot(ctx.v_vs)
                        .clamp(theta_cos_prev_trunc, theta_cos_max);
                }

                // Scale the lighting contribution by the cosine factor.
                n_angle *= -intsgn;

                let h1 = fast_acos(theta_cos_prev_trunc);
                let h2 = fast_acos(theta_cos_max);

                let h1p = n_angle + (h1 - n_angle).max(-FRAC_PI_2);
                let h2p = n_angle + (h2 - n_angle).min(FRAC_PI_2);

                let inv_ao = integrate_half_arc(h1p, n_angle) - integrate_half_arc(h2p, n_angle);
                lighting *= inv_ao;
                lighting *= step(0.0, (-sample_vs_offset.normalize()).dot(sample_normal_vs));

                *color_accum += lighting.extend(1.0);
            }
        }

        *prev_sample_vs = sample_vs;
    } else {
        // Sky; assume no occlusion.
        theta_cos_max = update_horizon_angle(theta_cos_max, -1.0, 1.0);
    }

    theta_cos_max
}

fn integrate_half_arc(h1: f32, n: f32) -> f32 {
    let a = -(2.0 * h1 - n).cos() + n.cos() + 2.0 * h1 * n.sin();
    0.25 * a
}

fn integrate_arc(h1: f32, h2: f32, n: f32) -> f32 {
    let a = -(2.0 * h1 - n).cos() + n.cos() + 2.0 * h1 * n.sin();
    let b = -(2.0 * h2 - n).cos() + n.cos() + 2.0 * h2 * n.sin();
    0.25 * (a + b)
}

fn update_horizon_angle(prev: f32, cur: f32, blend: f32) -> f32 {
    if cur > prev {
        prev.lerp(cur, blend)
    } else {
        prev
    }
}

fn intersect_dir_plane_onesided(dir: Vec3, normal: Vec3, pt: Vec3) -> f32 {
    let d = -pt.dot(normal);
    d / (-dir.dot(normal)).max(1e-5)
}

/// Pixels of the output (and of `half_depth_tex`) are half-resolution;
/// the G-buffer is full resolution.
const RES_SCALE: u32 = 2;

#[spirv(compute(threads(8, 8)))]
pub fn ssgi_cs(
    #[spirv(descriptor_set = 0, binding = 0)] gbuffer_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 1)] half_depth_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 2)] half_view_normal_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 3)] prev_radiance_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 4)] reprojection_tex: &Tex2d,
    #[spirv(descriptor_set = 0, binding = 5)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(uniform, descriptor_set = 0, binding = 6)] constants: &SsgiConstants,
    #[spirv(uniform, descriptor_set = 2, binding = 0)] frame_constants: &FrameConstants,
    #[spirv(global_invocation_id)] px: UVec3,
) {
    let px = px.truncate();
    let ipx = px.as_ivec2();
    let uv = get_uv_u(px, constants.output_tex_size);
    // The half-resolution depth and normals have the output size; the
    // G-buffer, radiance and reprojection map the input size.
    let depth_size = constants.output_tex_size.xy().as_ivec2();
    let input_size = constants.input_tex_size.xy().as_ivec2();

    let depth = load(half_depth_tex, ipx, depth_size).x;
    if depth == 0.0 {
        unsafe { output_tex.write(px, Vec4::new(0.0, 0.0, 0.0, 1.0)) };
        return;
    }

    let gbuffer_packed = load(gbuffer_tex, ipx * RES_SCALE as i32, input_size);
    let gbuffer_normal = GbufferDataPacked::from(UVec4::new(
        gbuffer_packed.x.to_bits(),
        gbuffer_packed.y.to_bits(),
        gbuffer_packed.z.to_bits(),
        gbuffer_packed.w.to_bits(),
    ))
    .unpack_normal();
    let normal_vs = (frame_constants.view_constants.world_to_view * gbuffer_normal.extend(0.0))
        .xyz()
        .normalize();

    let view_ray_context = ViewRayContext::from_uv_and_depth(uv, depth, frame_constants);
    let v_vs = -view_ray_context.ray_dir_vs().normalize();

    let ray_hit_cs = view_ray_context.ray_hit_cs;
    let ray_hit_vs = view_ray_context.ray_hit_vs();

    let spatial_direction_noise = 1.0 / 16.0 * (((((px.x + px.y) & 3) << 2) + (px.x & 3)) as f32);
    let temporal_direction_noise =
        TEMPORAL_ROTATIONS[(frame_constants.frame_index % 6) as usize] / 360.0;
    let spatial_offset_noise = (1.0 / 4.0) * ((px.y.wrapping_sub(px.x) & 3) as f32);
    let temporal_offset_noise = TEMPORAL_OFFSETS[(frame_constants.frame_index / 6 % 4) as usize];

    let ss_angle = frac(spatial_direction_noise + temporal_direction_noise) * PI;
    let rand_offset = frac(spatial_offset_noise + temporal_offset_noise);

    let mut cs_slice_dir = Vec2::new(
        ss_angle.cos() * constants.input_tex_size.y / constants.input_tex_size.x,
        ss_angle.sin(),
    );

    let mut kernel_radius_ws;
    let kernel_radius_shrinkage;
    {
        // HLSL `view_to_clip[1][1]`: row 1, column 1.
        let ws_to_cs = 0.5 / -ray_hit_vs.z * frame_constants.view_constants.view_to_clip.y_axis.y;

        // Convert the AO radius into world scale.
        let cs_kernel_radius_scaled = if constants.use_kernel_distance_scaling != 0 {
            kernel_radius_ws = constants.kernel_radius;
            kernel_radius_ws * ws_to_cs
        } else {
            let r = constants.kernel_radius * constants.output_tex_size.w;
            kernel_radius_ws = r / ws_to_cs;
            r
        };

        cs_slice_dir *= cs_kernel_radius_scaled;

        // Shrink the AO radius if the camera is too close to a surface.
        kernel_radius_shrinkage =
            1.0f32.min(constants.max_kernel_radius_cs / cs_kernel_radius_scaled);
    }

    cs_slice_dir *= kernel_radius_shrinkage;
    kernel_radius_ws *= kernel_radius_shrinkage;

    let half_sample_count = constants.ssgi_half_sample_count;
    cs_slice_dir *= 1.0 / half_sample_count as f32;
    // HLSL `mul(float4(cs_slice_dir, 0, 0), sample_to_view)`: a row vector.
    let vs_slice_dir = (frame_constants.view_constants.sample_to_view.transpose()
        * cs_slice_dir.extend(0.0).extend(0.0))
    .xy();
    let slice_normal_vs = v_vs.cross(vs_slice_dir.extend(0.0)).normalize();

    let mut proj_normal_vs = normal_vs - slice_normal_vs * slice_normal_vs.dot(normal_vs);
    let slice_contrib_weight = proj_normal_vs.length();
    proj_normal_vs /= slice_contrib_weight;

    let n_angle = fast_acos(proj_normal_vs.dot(v_vs).clamp(-1.0, 1.0))
        * sign(vs_slice_dir.dot(proj_normal_vs.xy() - v_vs.xy()));

    let mut theta_cos_max1 = (n_angle - FRAC_PI_2).cos();
    let mut theta_cos_max2 = (n_angle + FRAC_PI_2).cos();

    let images = SsgiImages {
        depth_tex: half_depth_tex,
        half_view_normal_tex,
        prev_radiance_tex,
        reprojection_tex,
    };
    let ctx = SsgiContext {
        sample_to_view: frame_constants.view_constants.sample_to_view,
        input_size: constants.input_tex_size.xy(),
        output_size: constants.output_tex_size.xy(),
        depth_size,
        input_size_i: input_size,
        center_vs: ray_hit_vs,
        normal_vs,
        v_vs,
        kernel_radius_ws,
    };

    let mut color_accum = Vec4::ZERO;

    let mut prev_sample0_vs = v_vs;
    let mut prev_sample1_vs = v_vs;

    let mut prev_sample_coord0 = ipx;
    let mut prev_sample_coord1 = ipx;

    let output_size = constants.output_tex_size.xy();

    let mut i = 0;
    while i < half_sample_count {
        {
            let t = i as f32 + rand_offset;
            let mut sample_cs = (ray_hit_cs.xy() - cs_slice_dir * t).extend(0.0).extend(1.0);
            let sample_px = (output_size * cs_to_uv(sample_cs.xy())).as_ivec2();

            if sample_px != prev_sample_coord0 {
                prev_sample_coord0 = sample_px;
                sample_cs.z = fetch_depth(images, &ctx, sample_px);
                theta_cos_max1 = process_sample(
                    images,
                    &ctx,
                    i,
                    1.0,
                    n_angle,
                    &mut prev_sample0_vs,
                    sample_cs,
                    theta_cos_max1,
                    &mut color_accum,
                );
            }
        }

        {
            let t = i as f32 + (1.0 - rand_offset);
            let mut sample_cs = (ray_hit_cs.xy() + cs_slice_dir * t).extend(0.0).extend(1.0);
            let sample_px = (output_size * cs_to_uv(sample_cs.xy())).as_ivec2();

            if sample_px != prev_sample_coord1 {
                prev_sample_coord1 = sample_px;
                sample_cs.z = fetch_depth(images, &ctx, sample_px);
                theta_cos_max2 = process_sample(
                    images,
                    &ctx,
                    i,
                    -1.0,
                    n_angle,
                    &mut prev_sample1_vs,
                    sample_cs,
                    theta_cos_max2,
                    &mut color_accum,
                );
            }
        }
        i += 1;
    }

    let h1 = -fast_acos(theta_cos_max1);
    let h2 = fast_acos(theta_cos_max2);

    let h1p = n_angle + (h1 - n_angle).max(-FRAC_PI_2);
    let h2p = n_angle + (h2 - n_angle).min(FRAC_PI_2);

    let ao = integrate_arc(h1p, h2p, n_angle).max(0.0);

    let col = if constants.use_ao_only != 0 {
        Vec4::splat(ao)
    } else {
        Vec4::new(ao, color_accum.x, color_accum.y, color_accum.z)
    } * slice_contrib_weight;

    unsafe { output_tex.write(px, col.max(Vec4::ZERO)) };
}
