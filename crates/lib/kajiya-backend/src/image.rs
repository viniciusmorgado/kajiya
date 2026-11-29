//! Images: image and image view descriptions, and the GPU images created
//! from them.

use crate::barrier::ImageBarrier;
use crate::error::{BackendError, Result};
use crate::format::Format;
use crate::logical_device::Device;
use crate::release::Releasable;
use crate::{
    AccessType, Buffer, BufferDesc, BufferUsage, CommandBuffer, ImageSubResourceData, convert,
};
use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum ImageType {
    Tex1d,
    Tex1dArray,
    Tex2d,
    Tex2dArray,
    Tex3d,
    Cube,
    CubeArray,
}

/// How an image is used. A small bit set; combine with `|`.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub struct ImageUsage(pub u32);

impl ImageUsage {
    pub const TRANSFER_SRC: Self = Self(1 << 0);
    pub const TRANSFER_DST: Self = Self(1 << 1);
    pub const SAMPLED: Self = Self(1 << 2);
    pub const STORAGE: Self = Self(1 << 3);
    pub const COLOR_ATTACHMENT: Self = Self(1 << 4);
    pub const DEPTH_STENCIL_ATTACHMENT: Self = Self(1 << 5);

    pub const fn empty() -> Self {
        Self(0)
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl core::ops::BitOr for ImageUsage {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl core::ops::BitOrAssign for ImageUsage {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Image creation flags. A small bit set; combine with `|`.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub struct ImageFlags(pub u32);

impl ImageFlags {
    pub const CUBE_COMPATIBLE: Self = Self(1 << 0);
    pub const MUTABLE_FORMAT: Self = Self(1 << 1);

    pub const fn empty() -> Self {
        Self(0)
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl core::ops::BitOr for ImageFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct ImageDesc {
    pub image_type: ImageType,
    pub usage: ImageUsage,
    pub flags: ImageFlags,
    pub format: Format,
    pub extent: [u32; 3],
    /// Linear tiling (CPU readable layout) instead of optimal.
    pub linear_tiling: bool,
    pub mip_levels: u16,
    pub array_elements: u32,
}

fn mip_count_1d(extent: u32) -> u16 {
    // floor(log2(extent)) + 1
    (32 - extent.leading_zeros()) as u16
}

impl ImageDesc {
    pub fn new(format: Format, image_type: ImageType, extent: [u32; 3]) -> Self {
        Self {
            image_type,
            usage: ImageUsage::empty(),
            flags: ImageFlags::empty(),
            format,
            extent,
            linear_tiling: false,
            mip_levels: 1,
            array_elements: 1,
        }
    }

    pub fn new_1d(format: Format, extent: u32) -> Self {
        Self::new(format, ImageType::Tex1d, [extent, 1, 1])
    }

    pub fn new_2d(format: Format, extent: [u32; 2]) -> Self {
        Self::new(format, ImageType::Tex2d, [extent[0], extent[1], 1])
    }

    pub fn new_3d(format: Format, extent: [u32; 3]) -> Self {
        Self::new(format, ImageType::Tex3d, extent)
    }

    pub fn new_cube(format: Format, width: u32) -> Self {
        Self {
            image_type: ImageType::Cube,
            flags: ImageFlags::CUBE_COMPATIBLE,
            array_elements: 6,
            ..Self::new(format, ImageType::Cube, [width, width, 1])
        }
    }

    pub fn image_type(mut self, image_type: ImageType) -> Self {
        self.image_type = image_type;
        self
    }

    pub fn usage(mut self, usage: ImageUsage) -> Self {
        self.usage = usage;
        self
    }

    pub fn flags(mut self, flags: ImageFlags) -> Self {
        self.flags = flags;
        self
    }

    pub fn format(mut self, format: Format) -> Self {
        self.format = format;
        self
    }

    pub fn extent(mut self, extent: [u32; 3]) -> Self {
        self.extent = extent;
        self
    }

    pub fn linear_tiling(mut self, linear: bool) -> Self {
        self.linear_tiling = linear;
        self
    }

    pub fn mip_levels(mut self, mip_levels: u16) -> Self {
        self.mip_levels = mip_levels;
        self
    }

    pub fn all_mip_levels(mut self) -> Self {
        self.mip_levels = mip_count_1d(self.extent[0])
            .max(mip_count_1d(self.extent[1]).max(mip_count_1d(self.extent[2])));
        self
    }

    pub fn array_elements(mut self, array_elements: u32) -> Self {
        self.array_elements = array_elements;
        self
    }

    /// Divides the extent, rounding up, never below 1.
    pub fn div_up_extent(mut self, div_extent: [u32; 3]) -> Self {
        for (extent, &div) in self.extent.iter_mut().zip(&div_extent) {
            *extent = extent.div_ceil(div).max(1);
        }
        self
    }

    /// Divides the extent, rounding down, never below 1.
    pub fn div_extent(mut self, div_extent: [u32; 3]) -> Self {
        for (extent, &div) in self.extent.iter_mut().zip(&div_extent) {
            *extent = (*extent / div).max(1);
        }
        self
    }

    pub fn half_res(self) -> Self {
        self.div_up_extent([2, 2, 2])
    }

    /// `[w, h, 1/w, 1/h]`, the usual "texture size" shader constant.
    pub fn extent_inv_extent_2d(&self) -> [f32; 4] {
        [
            self.extent[0] as f32,
            self.extent[1] as f32,
            1.0 / self.extent[0] as f32,
            1.0 / self.extent[1] as f32,
        ]
    }

    pub fn extent_2d(&self) -> [u32; 2] {
        [self.extent[0], self.extent[1]]
    }

    /// Number of array layers of the API object (6 per cube).
    pub fn layer_count(&self) -> u32 {
        match self.image_type {
            ImageType::Tex1dArray | ImageType::Tex2dArray => self.array_elements,
            ImageType::Cube => 6,
            ImageType::CubeArray => 6 * self.array_elements,
            _ => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum ImageViewType {
    Tex1d,
    Tex1dArray,
    Tex2d,
    Tex2dArray,
    Tex3d,
    Cube,
    CubeArray,
}

impl From<ImageType> for ImageViewType {
    fn from(t: ImageType) -> Self {
        match t {
            ImageType::Tex1d => ImageViewType::Tex1d,
            ImageType::Tex1dArray => ImageViewType::Tex1dArray,
            ImageType::Tex2d => ImageViewType::Tex2d,
            ImageType::Tex2dArray => ImageViewType::Tex2dArray,
            ImageType::Tex3d => ImageViewType::Tex3d,
            ImageType::Cube => ImageViewType::Cube,
            ImageType::CubeArray => ImageViewType::CubeArray,
        }
    }
}

/// A view of a subset of an image. `None` fields default to the image's own.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub struct ImageViewDesc {
    pub view_type: Option<ImageViewType>,
    pub format: Option<Format>,
    pub base_mip_level: u32,
    pub level_count: Option<u32>,
    pub base_array_layer: u32,
    pub layer_count: Option<u32>,
}

impl ImageViewDesc {
    pub fn view_type(mut self, view_type: ImageViewType) -> Self {
        self.view_type = Some(view_type);
        self
    }

    pub fn format(mut self, format: Format) -> Self {
        self.format = Some(format);
        self
    }

    pub fn base_mip_level(mut self, level: u32) -> Self {
        self.base_mip_level = level;
        self
    }

    pub fn level_count(mut self, count: u32) -> Self {
        self.level_count = Some(count);
        self
    }

    pub fn base_array_layer(mut self, layer: u32) -> Self {
        self.base_array_layer = layer;
        self
    }

    pub fn layer_count(mut self, count: u32) -> Self {
        self.layer_count = Some(count);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mips_and_extent_helpers() {
        let d = ImageDesc::new_2d(Format::R8Unorm, [1024, 300]).all_mip_levels();
        assert_eq!(d.mip_levels, 11);
        assert_eq!(d.half_res().extent, [512, 150, 1]);
        assert_eq!(d.div_up_extent([3, 7, 1]).extent, [342, 43, 1]);
        assert_eq!(ImageDesc::new_cube(Format::R8Unorm, 16).layer_count(), 6);
    }
}

/// An image view. Copyable; owned (and destroyed) by its [`Image`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageView(pub(crate) vk::ImageView);

/// A GPU image with a cache of its views. Destruction is deferred until the
/// GPU is done with it.
pub struct Image {
    pub(crate) raw: vk::Image,
    pub desc: ImageDesc,
    allocation: Option<Allocation>,
    /// Swapchain images are owned by the swapchain.
    owned: bool,
    views: Mutex<HashMap<ImageViewDesc, vk::ImageView>>,
    device: Arc<Device>,
}

impl Image {
    pub fn view(&self, desc: &ImageViewDesc) -> Result<ImageView> {
        let mut views = self.views.lock().unwrap();
        if let Some(view) = views.get(desc) {
            return Ok(ImageView(*view));
        }
        let view = create_view(&self.device, self.raw, &self.desc, desc)?;
        views.insert(*desc, view);
        Ok(ImageView(view))
    }

    pub(crate) fn aspect_mask(&self) -> vk::ImageAspectFlags {
        convert::aspect_mask(self.desc.format)
    }

    /// Wraps an image owned by someone else (a swapchain).
    pub(crate) fn from_external(device: &Arc<Device>, raw: vk::Image, desc: ImageDesc) -> Self {
        Self {
            raw,
            desc,
            allocation: None,
            owned: false,
            views: Default::default(),
            device: device.clone(),
        }
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        let views: Vec<vk::ImageView> = self
            .views
            .get_mut()
            .unwrap()
            .drain()
            .map(|(_, v)| v)
            .collect();
        let allocation = if self.owned {
            self.allocation.take()
        } else {
            None
        };
        self.device
            .release(Releasable::Image(self.raw, allocation, views));
    }
}

fn create_view(
    device: &Device,
    image: vk::Image,
    image_desc: &ImageDesc,
    desc: &ImageViewDesc,
) -> Result<vk::ImageView> {
    let format = desc.format.unwrap_or(image_desc.format);
    let view_type = desc
        .view_type
        .unwrap_or_else(|| ImageViewType::from(image_desc.image_type));
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .format(convert::format(format))
        .view_type(convert::image_view_type(view_type))
        .components(vk::ComponentMapping::default())
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: convert::view_aspect_mask(format),
            base_mip_level: desc.base_mip_level,
            level_count: desc
                .level_count
                .unwrap_or(image_desc.mip_levels as u32 - desc.base_mip_level),
            base_array_layer: desc.base_array_layer,
            layer_count: desc
                .layer_count
                .unwrap_or(image_desc.layer_count() - desc.base_array_layer),
        });
    Ok(unsafe { device.raw.create_image_view(&info, None)? })
}

impl Device {
    pub fn create_image(
        self: &Arc<Self>,
        mut desc: ImageDesc,
        initial_data: &[ImageSubResourceData<'_>],
    ) -> Result<Image> {
        self.profiling.events.image_created();
        if !initial_data.is_empty() {
            desc.usage |= ImageUsage::TRANSFER_DST;
        }
        let extent = match desc.image_type {
            crate::ImageType::Tex1d | crate::ImageType::Tex1dArray => vk::Extent3D {
                width: desc.extent[0],
                height: 1,
                depth: 1,
            },
            crate::ImageType::Tex3d => vk::Extent3D {
                width: desc.extent[0],
                height: desc.extent[1],
                depth: desc.extent[2],
            },
            _ => vk::Extent3D {
                width: desc.extent[0],
                height: desc.extent[1],
                depth: 1,
            },
        };
        let info = vk::ImageCreateInfo::default()
            .flags(convert::image_flags(desc.flags))
            .image_type(convert::image_type(desc.image_type))
            .format(convert::format(desc.format))
            .extent(extent)
            .mip_levels(desc.mip_levels as u32)
            .array_layers(desc.layer_count())
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(if desc.linear_tiling {
                vk::ImageTiling::LINEAR
            } else {
                vk::ImageTiling::OPTIMAL
            })
            .usage(convert::image_usage(desc.usage))
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let raw = unsafe { self.raw.create_image(&info, None)? };
        let requirements = unsafe { self.raw.get_image_memory_requirements(raw) };

        let allocation = self
            .allocator
            .lock()
            .unwrap()
            .allocate(&AllocationCreateDesc {
                name: "image",
                requirements,
                location: gpu_allocator::MemoryLocation::GpuOnly,
                linear: desc.linear_tiling,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|inner| {
                unsafe { self.raw.destroy_image(raw, None) };
                BackendError::Allocation {
                    inner,
                    name: format!("image {desc:?}"),
                }
            })?;
        unsafe {
            self.raw
                .bind_image_memory(raw, allocation.memory(), allocation.offset())?
        };

        let image = Image {
            raw,
            desc,
            allocation: Some(allocation),
            owned: true,
            views: Default::default(),
            device: self.clone(),
        };

        if !initial_data.is_empty() {
            self.upload_image_data(&image, initial_data)?;
        }

        Ok(image)
    }

    fn upload_image_data(
        self: &Arc<Self>,
        image: &Image,
        initial_data: &[ImageSubResourceData<'_>],
    ) -> Result<()> {
        let block_bytes = image.desc.format.block_bytes();
        let total: usize = initial_data
            .iter()
            .map(|d| d.data.len().next_multiple_of(block_bytes))
            .sum();
        let mut staging = self.create_buffer(
            BufferDesc::new_cpu_to_gpu(total.max(1), BufferUsage::TRANSFER_SRC),
            "image upload staging",
            None,
        )?;

        let mut regions = Vec::with_capacity(initial_data.len());
        {
            let mapped = staging
                .mapped_slice_mut()
                .expect("staging buffers are host visible");
            let mut offset = 0usize;
            for (level, sub) in initial_data.iter().enumerate() {
                mapped[offset..offset + sub.data.len()].copy_from_slice(sub.data);
                let d = &image.desc;
                regions.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset as u64)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(image.aspect_mask())
                                .mip_level(level as u32)
                                .base_array_layer(0)
                                .layer_count(d.layer_count()),
                        )
                        .image_extent(vk::Extent3D {
                            width: (d.extent[0] >> level).max(1),
                            height: (d.extent[1] >> level).max(1),
                            depth: (d.extent[2] >> level).max(1),
                        }),
                );
                offset += sub.data.len().next_multiple_of(block_bytes);
            }
        }

        self.with_setup_cb(|cb| {
            cb.image_barrier(
                ImageBarrier::new(
                    image.raw,
                    AccessType::Nothing,
                    AccessType::TransferWrite,
                    image.aspect_mask(),
                )
                .with_discard(true),
            );
            unsafe {
                self.raw.cmd_copy_buffer_to_image(
                    cb.raw,
                    staging_raw(&staging),
                    image.raw,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &regions,
                )
            };
            cb.image_barrier(ImageBarrier::new(
                image.raw,
                AccessType::TransferWrite,
                AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
                image.aspect_mask(),
            ));
            Ok(())
        })
    }
}

fn staging_raw(buffer: &Buffer) -> vk::Buffer {
    buffer.raw
}

impl CommandBuffer<'_> {
    /// Copies `src` into mip 0 of `dst`, which must be in the transfer
    /// destination state.
    pub fn copy_buffer_to_image(&mut self, src: &Buffer, src_offset: u64, dst: &Image) {
        let d = &dst.desc;
        let region = vk::BufferImageCopy::default()
            .buffer_offset(src_offset)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(dst.aspect_mask())
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(d.layer_count()),
            )
            .image_extent(vk::Extent3D {
                width: d.extent[0],
                height: d.extent[1],
                depth: d.extent[2],
            });
        unsafe {
            self.device.raw.cmd_copy_buffer_to_image(
                self.raw,
                src.raw,
                dst.raw,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            )
        };
    }

    /// Copies tightly packed texels from `src` into the rectangle at
    /// `offset` of size `extent` in mip 0, layer 0 of the 2D image `dst`,
    /// which must be in the transfer destination state.
    pub fn copy_buffer_to_image_region(
        &mut self,
        src: &Buffer,
        src_offset: u64,
        dst: &Image,
        offset: [u32; 2],
        extent: [u32; 2],
    ) {
        let region = vk::BufferImageCopy::default()
            .buffer_offset(src_offset)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(dst.aspect_mask())
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D {
                x: offset[0] as i32,
                y: offset[1] as i32,
                z: 0,
            })
            .image_extent(vk::Extent3D {
                width: extent[0],
                height: extent[1],
                depth: 1,
            });
        unsafe {
            self.device.raw.cmd_copy_buffer_to_image(
                self.raw,
                src.raw,
                dst.raw,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            )
        };
    }

    /// Copies mip 0 of `src` (transfer source state) into `dst`.
    pub fn copy_image_to_buffer(&mut self, src: &Image, dst: &Buffer, dst_offset: u64) {
        let d = &src.desc;
        let region = vk::BufferImageCopy::default()
            .buffer_offset(dst_offset)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(src.aspect_mask())
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(d.layer_count()),
            )
            .image_extent(vk::Extent3D {
                width: d.extent[0],
                height: d.extent[1],
                depth: d.extent[2],
            });
        unsafe {
            self.device.raw.cmd_copy_image_to_buffer(
                self.raw,
                src.raw,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst.raw,
                &[region],
            )
        };
    }

    /// Clears a color image in the transfer destination state.
    pub fn clear_color_image(&mut self, image: &Image, color: [f32; 4]) {
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: vk::REMAINING_MIP_LEVELS,
            base_array_layer: 0,
            layer_count: vk::REMAINING_ARRAY_LAYERS,
        };
        unsafe {
            self.device.raw.cmd_clear_color_image(
                self.raw,
                image.raw,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue { float32: color },
                &[range],
            )
        };
    }

    /// Clears an integer color image in the transfer destination state.
    pub fn clear_color_image_u32(&mut self, image: &Image, value: [u32; 4]) {
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: vk::REMAINING_MIP_LEVELS,
            base_array_layer: 0,
            layer_count: vk::REMAINING_ARRAY_LAYERS,
        };
        unsafe {
            self.device.raw.cmd_clear_color_image(
                self.raw,
                image.raw,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue { uint32: value },
                &[range],
            )
        };
    }

    /// Clears a depth image in the transfer destination state.
    pub fn clear_depth_image(&mut self, image: &Image, depth: f32) {
        let range = vk::ImageSubresourceRange {
            aspect_mask: image.aspect_mask(),
            base_mip_level: 0,
            level_count: vk::REMAINING_MIP_LEVELS,
            base_array_layer: 0,
            layer_count: vk::REMAINING_ARRAY_LAYERS,
        };
        unsafe {
            self.device.raw.cmd_clear_depth_stencil_image(
                self.raw,
                image.raw,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearDepthStencilValue { depth, stencil: 0 },
                &[range],
            )
        };
    }

    /// Transitions `image` between two accesses.
    pub fn transition_image(
        &mut self,
        image: &Image,
        prev: AccessType,
        next: AccessType,
        discard: bool,
    ) {
        self.image_barrier(
            ImageBarrier::new(image.raw, prev, next, image.aspect_mask()).with_discard(discard),
        );
    }
}
