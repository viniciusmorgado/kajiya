//! Swapchains, one per OS window.
//!
//! Each swapchain image has its own "acquired" and "rendering done" binary
//! semaphores. A frame acquires an image, the device submission waits on the
//! acquire semaphore and signals the rendering semaphore, and presentation
//! waits on that.

use crate::error::{BackendError, Result};
use crate::image::Image;
use crate::logical_device::Device;
use crate::surface::Surface;
use crate::{Format, ImageDesc, ImageUsage, convert};
use ash::vk;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct SwapchainDesc {
    pub extent: [u32; 2],
    pub vsync: bool,
}

/// An acquired swapchain image, to be rendered and presented this frame.
pub struct SwapchainImage {
    pub image: Arc<Image>,
    pub index: u32,
    /// Signaled when the image is ready to be written.
    pub acquired: vk::Semaphore,
    /// To be signaled by the frame submission; presentation waits on it.
    pub rendering_done: vk::Semaphore,
}

pub struct Swapchain {
    raw: vk::SwapchainKHR,
    pub desc: SwapchainDesc,
    pub format: Format,
    images: Vec<Arc<Image>>,
    acquire_semaphores: Vec<vk::Semaphore>,
    rendering_semaphores: Vec<vk::Semaphore>,
    next_semaphore: usize,
    surface: Arc<Surface>,
    device: Arc<Device>,
}

impl Swapchain {
    pub fn new(device: &Arc<Device>, surface: &Arc<Surface>, desc: SwapchainDesc) -> Result<Self> {
        let mut swapchain = Self {
            raw: vk::SwapchainKHR::null(),
            desc,
            format: Format::B8G8R8A8Unorm,
            images: Vec::new(),
            acquire_semaphores: Vec::new(),
            rendering_semaphores: Vec::new(),
            next_semaphore: 0,
            surface: surface.clone(),
            device: device.clone(),
        };
        swapchain.recreate(desc.extent)?;
        Ok(swapchain)
    }

    pub fn extent(&self) -> [u32; 2] {
        self.desc.extent
    }

    /// Rebuilds the swapchain for a new window size.
    pub fn recreate(&mut self, extent: [u32; 2]) -> Result<()> {
        let device = self.device.clone();
        let device = &device;
        let swapchain_ext = device.swapchain_ext.as_ref().ok_or_else(|| {
            BackendError::NoSuitableDevice("the instance was created without presentation".into())
        })?;
        let surface = self.surface.clone();
        let pdevice = device.pdevice.raw;

        let supported = unsafe {
            surface.fns.get_physical_device_surface_support(
                pdevice,
                device.queue.family.index,
                surface.raw,
            )?
        };
        if !supported {
            return Err(BackendError::NoSuitableDevice(
                "the queue cannot present to this surface".into(),
            ));
        }

        let caps = unsafe {
            surface
                .fns
                .get_physical_device_surface_capabilities(pdevice, surface.raw)?
        };
        let formats = unsafe {
            surface
                .fns
                .get_physical_device_surface_formats(pdevice, surface.raw)?
        };
        let surface_format = formats
            .iter()
            .find(|f| {
                f.format == vk::Format::B8G8R8A8_UNORM
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .or_else(|| {
                formats.iter().find(|f| {
                    convert::format_from_vk(f.format).is_some()
                        && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                })
            })
            .copied()
            .ok_or_else(|| BackendError::NoSuitableDevice("no usable surface format".into()))?;
        let format = convert::format_from_vk(surface_format.format).unwrap();

        let present_modes = unsafe {
            surface
                .fns
                .get_physical_device_surface_present_modes(pdevice, surface.raw)?
        };
        let present_mode = if self.desc.vsync {
            vk::PresentModeKHR::FIFO
        } else {
            [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE]
                .into_iter()
                .find(|m| present_modes.contains(m))
                .unwrap_or(vk::PresentModeKHR::FIFO)
        };

        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: extent[0].clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: extent[1].clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        if extent.width == 0 || extent.height == 0 {
            // Minimized window: keep the old swapchain until it has a size.
            return Err(BackendError::SwapchainOutOfDate);
        }

        let mut image_count = caps.min_image_count.max(3);
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }

        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_DST
            | (caps.supported_usage_flags & vk::ImageUsageFlags::STORAGE);
        let old = self.raw;
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface.raw)
            .min_image_count(image_count)
            .image_format(surface_format.format)
            .image_color_space(surface_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
            .composite_alpha(
                if caps
                    .supported_composite_alpha
                    .contains(vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED)
                {
                    vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
                } else {
                    vk::CompositeAlphaFlagsKHR::OPAQUE
                },
            )
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old);

        // The previous images may still be in use by in-flight frames.
        device.wait_idle()?;
        let raw = unsafe { swapchain_ext.create_swapchain(&info, None)? };
        self.destroy_resources();
        if old != vk::SwapchainKHR::null() {
            unsafe { swapchain_ext.destroy_swapchain(old, None) };
        }

        let vk_images = unsafe { swapchain_ext.get_swapchain_images(raw)? };
        let mut desc_usage = ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_DST;
        if usage.contains(vk::ImageUsageFlags::STORAGE) {
            desc_usage |= ImageUsage::STORAGE;
        }
        let image_desc = ImageDesc::new_2d(format, [extent.width, extent.height]).usage(desc_usage);
        self.images = vk_images
            .into_iter()
            .map(|raw| Arc::new(Image::from_external(device, raw, image_desc)))
            .collect();

        let semaphore = || unsafe {
            device
                .raw
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        };
        // One more acquire semaphore than images: the next acquire may run
        // before we know which image it returns.
        self.acquire_semaphores = (0..=self.images.len())
            .map(|_| semaphore())
            .collect::<std::result::Result<_, _>>()?;
        self.rendering_semaphores = (0..self.images.len())
            .map(|_| semaphore())
            .collect::<std::result::Result<_, _>>()?;
        self.next_semaphore = 0;

        self.raw = raw;
        self.format = format;
        self.desc.extent = [extent.width, extent.height];
        Ok(())
    }

    /// Acquires the next image. [`BackendError::SwapchainOutOfDate`] means
    /// the caller must [`Swapchain::recreate`] it.
    pub fn acquire_next_image(&mut self) -> Result<SwapchainImage> {
        let swapchain_ext = self.device.swapchain_ext.as_ref().unwrap();
        let acquired = self.acquire_semaphores[self.next_semaphore];
        let result = unsafe {
            swapchain_ext.acquire_next_image(self.raw, u64::MAX, acquired, vk::Fence::null())
        };
        let index = match result {
            Ok((index, _suboptimal)) => index,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Err(BackendError::SwapchainOutOfDate),
            Err(err) => return Err(err.into()),
        };
        self.next_semaphore = (self.next_semaphore + 1) % self.acquire_semaphores.len();
        Ok(SwapchainImage {
            image: self.images[index as usize].clone(),
            index,
            acquired,
            rendering_done: self.rendering_semaphores[index as usize],
        })
    }

    /// Presents an image whose rendering was submitted with
    /// `image.rendering_done` as a signal semaphore.
    pub fn present(&mut self, image: SwapchainImage) -> Result<()> {
        let swapchains = [self.raw];
        let indices = [image.index];
        let waits = [image.rendering_done];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        match self.device.queue_present(&info) {
            vk::Result::SUCCESS => Ok(()),
            vk::Result::SUBOPTIMAL_KHR | vk::Result::ERROR_OUT_OF_DATE_KHR => {
                Err(BackendError::SwapchainOutOfDate)
            }
            err => Err(err.into()),
        }
    }

    fn destroy_resources(&mut self) {
        self.images.clear();
        unsafe {
            for s in self.acquire_semaphores.drain(..) {
                self.device.raw.destroy_semaphore(s, None);
            }
            for s in self.rendering_semaphores.drain(..) {
                self.device.raw.destroy_semaphore(s, None);
            }
        }
    }
}

impl Device {
    /// Ends and submits a command buffer that writes acquired swapchain
    /// images: no command of `cb` starts before every image's `acquired`
    /// semaphore is signaled, and every image's `rendering_done` semaphore is
    /// signaled when `cb` completes, so the images can then be handed to
    /// [`Swapchain::present`]. Returns the timeline value of the submission.
    ///
    /// With no images this is a plain [`Device::submit`].
    pub fn submit_for_present(
        &self,
        cb: crate::CommandBuffer<'_>,
        images: &[&SwapchainImage],
    ) -> Result<u64> {
        // Waiting at ALL_COMMANDS keeps the first barrier on each image
        // (which discards its contents) behind the acquisition.
        let waits: Vec<_> = images
            .iter()
            .map(|image| (image.acquired, vk::PipelineStageFlags2::ALL_COMMANDS))
            .collect();
        let signals: Vec<_> = images.iter().map(|image| image.rendering_done).collect();
        self.submit(cb, &waits, &signals)
    }
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        let _ = self.device.wait_idle();
        self.destroy_resources();
        if let Some(ext) = &self.device.swapchain_ext {
            unsafe { ext.destroy_swapchain(self.raw, None) };
        }
    }
}
