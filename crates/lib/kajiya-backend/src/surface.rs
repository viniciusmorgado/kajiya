//! Presentation surfaces, one per OS window.
//!
//! [`Surface::from_window`] is the safe way to create one: it keeps a
//! reference to the window, so the window cannot be destroyed while the
//! surface exists. [`Surface::new`] takes raw handles and leaves that
//! guarantee to the caller.

use crate::error::{BackendError, Result};
use crate::instance::Instance;
use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use std::any::Any;
use std::sync::Arc;

/// A presentation surface of one OS window.
pub struct Surface {
    pub(crate) raw: vk::SurfaceKHR,
    pub(crate) fns: ash::khr::surface::Instance,
    _instance: Arc<Instance>,
    /// The window the surface presents to, when created with
    /// [`Surface::from_window`]. Fields drop after [`Drop::drop`] ran, so
    /// the window outlives the Vulkan surface.
    _window: Option<Arc<dyn Any + Send + Sync>>,
}

impl Surface {
    /// A surface for `window`, which the surface keeps alive until it is
    /// destroyed.
    pub fn from_window<W>(instance: &Arc<Instance>, window: Arc<W>) -> Result<Arc<Self>>
    where
        W: HasDisplayHandle + HasWindowHandle + Send + Sync + 'static,
    {
        let display = window
            .display_handle()
            .map_err(|err| BackendError::WindowHandle(err.to_string()))?
            .as_raw();
        let raw_window = window
            .window_handle()
            .map_err(|err| BackendError::WindowHandle(err.to_string()))?
            .as_raw();
        // SAFETY: `window` is stored in the surface and only released after
        // the Vulkan surface is destroyed (see the `_window` field).
        let raw = unsafe { Self::create_raw(instance, display, raw_window)? };
        Ok(Arc::new(Self {
            raw,
            fns: ash::khr::surface::Instance::new(&instance.entry, &instance.raw),
            _instance: instance.clone(),
            _window: Some(window),
        }))
    }

    /// # Safety
    /// The window behind the handles must outlive the surface.
    pub unsafe fn new(
        instance: &Arc<Instance>,
        display: RawDisplayHandle,
        window: RawWindowHandle,
    ) -> Result<Arc<Self>> {
        let raw = unsafe { Self::create_raw(instance, display, window)? };
        Ok(Arc::new(Self {
            raw,
            fns: ash::khr::surface::Instance::new(&instance.entry, &instance.raw),
            _instance: instance.clone(),
            _window: None,
        }))
    }

    /// # Safety
    /// The window behind the handles must outlive the returned surface.
    unsafe fn create_raw(
        instance: &Instance,
        display: RawDisplayHandle,
        window: RawWindowHandle,
    ) -> Result<vk::SurfaceKHR> {
        if !instance.presentation {
            return Err(BackendError::NoSuitableDevice(
                "the instance was created without a display".into(),
            ));
        }
        Ok(unsafe {
            ash_window::create_surface(&instance.entry, &instance.raw, display, window, None)?
        })
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe { self.fns.destroy_surface(self.raw, None) };
    }
}
