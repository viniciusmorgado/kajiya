//! Headless device tests. They need a Vulkan 1.3 driver (a CPU one such as
//! lavapipe is enough); without one they print a notice and pass.

use kajiya::backend::instance::InstanceDesc;
use kajiya::backend::{
    AccessType, BufferDesc, BufferUsage, Device, DeviceDesc, Format, ImageDesc, ImageUsage,
    Instance, ShaderLibrary,
};
use std::sync::Arc;

fn device() -> Option<Arc<Device>> {
    let instance = match Instance::new(InstanceDesc {
        validation: true,
        display: None,
    }) {
        Ok(instance) => instance,
        Err(err) => {
            eprintln!("skipping: no Vulkan instance ({err})");
            return None;
        }
    };
    match Device::new(DeviceDesc {
        instance,
        device_index: None,
        shader_library: ShaderLibrary { modules: &[] },
        require_ray_tracing: false,
    }) {
        Ok(device) => Some(device),
        Err(err) => {
            eprintln!("skipping: no Vulkan 1.3 device ({err})");
            None
        }
    }
}

#[test]
fn creates_a_headless_device() {
    let Some(device) = device() else { return };
    let caps = device.capabilities();
    assert!(caps.max_image_dimension_2d >= 4096);
    eprintln!(
        "device: {} (ray tracing: {})",
        device.physical_device().name(),
        caps.ray_tracing
    );
}

#[test]
fn buffer_upload_and_readback() {
    let Some(device) = device() else { return };
    let data: Vec<u8> = (0..=255u8).cycle().take(4096).collect();

    let gpu = device
        .create_buffer(
            BufferDesc::new_gpu_only(data.len(), BufferUsage::STORAGE | BufferUsage::TRANSFER_SRC),
            "test gpu buffer",
            Some(&data),
        )
        .unwrap();
    let readback = device
        .create_buffer(
            BufferDesc::new_gpu_to_cpu(data.len(), BufferUsage::TRANSFER_DST),
            "test readback",
            None,
        )
        .unwrap();

    device
        .with_setup_cb(|cb| {
            cb.copy_buffer(&gpu, &readback, 0, 0, data.len() as u64);
            Ok(())
        })
        .unwrap();

    assert_eq!(readback.mapped_slice().unwrap(), &data[..]);
}

#[test]
fn image_clear_and_readback() {
    let Some(device) = device() else { return };
    let image = device
        .create_image(
            ImageDesc::new_2d(Format::R8G8B8A8Unorm, [16, 8])
                .usage(ImageUsage::TRANSFER_DST | ImageUsage::TRANSFER_SRC),
            &[],
        )
        .unwrap();
    let readback = device
        .create_buffer(
            BufferDesc::new_gpu_to_cpu(16 * 8 * 4, BufferUsage::TRANSFER_DST),
            "test image readback",
            None,
        )
        .unwrap();

    device
        .with_setup_cb(|cb| {
            cb.transition_image(&image, AccessType::Nothing, AccessType::TransferWrite, true);
            cb.clear_color_image(&image, [1.0, 0.5, 0.0, 1.0]);
            cb.transition_image(
                &image,
                AccessType::TransferWrite,
                AccessType::TransferRead,
                false,
            );
            cb.copy_image_to_buffer(&image, &readback, 0);
            Ok(())
        })
        .unwrap();

    let pixels = readback.mapped_slice().unwrap();
    for px in pixels.as_chunks::<4>().0 {
        assert_eq!(px[0], 255);
        assert!((127..=128).contains(&px[1]));
        assert_eq!(px[2], 0);
        assert_eq!(px[3], 255);
    }
}

#[test]
fn image_initial_data_round_trip() {
    let Some(device) = device() else { return };
    let texels: Vec<u8> = (0..4 * 4 * 4).map(|i| i as u8).collect();
    let image = device
        .create_image(
            ImageDesc::new_2d(Format::R8G8B8A8Unorm, [4, 4])
                .usage(ImageUsage::SAMPLED | ImageUsage::TRANSFER_SRC),
            &[kajiya::backend::ImageSubResourceData {
                data: &texels,
                row_pitch: 16,
                slice_pitch: 64,
            }],
        )
        .unwrap();
    let readback = device
        .create_buffer(
            BufferDesc::new_gpu_to_cpu(texels.len(), BufferUsage::TRANSFER_DST),
            "test readback",
            None,
        )
        .unwrap();
    device
        .with_setup_cb(|cb| {
            cb.transition_image(
                &image,
                AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
                AccessType::TransferRead,
                false,
            );
            cb.copy_image_to_buffer(&image, &readback, 0);
            Ok(())
        })
        .unwrap();
    assert_eq!(readback.mapped_slice().unwrap(), &texels[..]);
}

#[test]
fn released_resources_are_destroyed_after_the_gpu_is_done() {
    let Some(device) = device() else { return };
    for _ in 0..64 {
        let buffer = device
            .create_buffer(
                BufferDesc::new_gpu_only(1 << 20, BufferUsage::STORAGE),
                "churn",
                None,
            )
            .unwrap();
        drop(buffer);
    }
    // One submission so the timeline advances past the releases.
    device.with_setup_cb(|_| Ok(())).unwrap();
    device.retire().unwrap();
}

fn device_with_shaders() -> Option<Arc<Device>> {
    let instance = Instance::new(InstanceDesc {
        validation: true,
        display: None,
    })
    .ok()?;
    Device::new(DeviceDesc {
        instance,
        device_index: None,
        shader_library: kajiya::shader_library::library(),
        require_ray_tracing: false,
    })
    .ok()
}

#[test]
fn every_compute_shader_builds_a_pipeline() {
    let Some(device) = device_with_shaders() else {
        return;
    };
    for module in device.shader_library().modules {
        if module.stage == kajiya::backend::ShaderStage::Compute {
            device
                .create_compute_pipeline(&kajiya::backend::ComputePipelineDesc::new(module.name))
                .unwrap_or_else(|e| panic!("{}: {e}", module.name));
        }
    }
}

#[test]
fn final_blit_encodes_srgb() {
    use kajiya::backend::dynamic_constants::{
        DynamicConstants, MAX_DYNAMIC_CONSTANTS_BYTES_PER_DISPATCH,
    };
    use kajiya::backend::pipeline::DescriptorSetBinding;
    use kajiya::shared::glam::Vec4;
    use kajiya::shared::passes::output::FinalBlitConstants;

    let Some(device) = device_with_shaders() else {
        return;
    };
    let extent = [8u32, 8];
    let linear = 0.5f32;
    let texels: Vec<u8> = (0..extent[0] * extent[1])
        .flat_map(|_| bytemuck::cast::<[f32; 4], [u8; 16]>([linear, 0.0, 1.0, 1.0]))
        .collect();
    let input = device
        .create_image(
            ImageDesc::new_2d(Format::R32G32B32A32Sfloat, extent).usage(ImageUsage::SAMPLED),
            &[kajiya::backend::ImageSubResourceData {
                data: &texels,
                row_pitch: 8 * 16,
                slice_pitch: 64 * 16,
            }],
        )
        .unwrap();
    let output = device
        .create_image(
            ImageDesc::new_2d(Format::R8G8B8A8Unorm, extent)
                .usage(ImageUsage::STORAGE | ImageUsage::TRANSFER_SRC),
            &[],
        )
        .unwrap();
    let readback = device
        .create_buffer(
            BufferDesc::new_gpu_to_cpu(64 * 4, BufferUsage::TRANSFER_DST),
            "blit readback",
            None,
        )
        .unwrap();
    let pipeline = device
        .create_compute_pipeline(&kajiya::backend::ComputePipelineDesc::new(
            "output::final_blit::final_blit_cs",
        ))
        .unwrap();
    let mut constants = DynamicConstants::new(&device).unwrap();
    let size = Vec4::new(8.0, 8.0, 1.0 / 8.0, 1.0 / 8.0);
    let offset = constants.push(&FinalBlitConstants {
        main_tex_size: size,
        output_tex_size: size,
    });

    let input_view = input.view(&Default::default()).unwrap();
    let output_view = output.view(&Default::default()).unwrap();
    device
        .with_setup_cb(|cb| {
            cb.transition_image(
                &output,
                AccessType::Nothing,
                AccessType::ComputeShaderWrite,
                true,
            );
            cb.bind_compute_pipeline(&pipeline);
            cb.bind_descriptor_set(
                &pipeline.common,
                0,
                &[
                    DescriptorSetBinding::SampledImage(input_view),
                    DescriptorSetBinding::StorageImage(output_view),
                    DescriptorSetBinding::DynamicUniform {
                        buffer: &constants.buffer,
                        range: MAX_DYNAMIC_CONSTANTS_BYTES_PER_DISPATCH as u64,
                        offset,
                    },
                ],
            )?;
            cb.dispatch(&pipeline, [extent[0], extent[1], 1]);
            cb.transition_image(
                &output,
                AccessType::ComputeShaderWrite,
                AccessType::TransferRead,
                false,
            );
            cb.copy_image_to_buffer(&output, &readback, 0);
            Ok(())
        })
        .unwrap();

    // sRGB(0.5) = 0.7354 -> 188 in 8 bits.
    for px in readback.mapped_slice().unwrap().as_chunks::<4>().0 {
        assert!((187..=189).contains(&px[0]), "{px:?}");
        assert_eq!(px[1], 0);
        assert_eq!(px[2], 255);
        assert_eq!(px[3], 255);
    }
}
