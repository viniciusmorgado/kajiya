use crate::error::{BackendError, Result};
use ash::vk;
use raw_window_handle::RawDisplayHandle;
use std::ffi::{CStr, c_void};
use std::sync::{Arc, OnceLock};

/// Vulkan instance plus the optional validation messenger.
pub struct Instance {
    pub(crate) entry: ash::Entry,
    pub(crate) raw: ash::Instance,
    pub(crate) debug_utils: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: vk::DebugUtilsMessengerEXT,
    /// Whether surface extensions were enabled (a display handle was given).
    pub(crate) presentation: bool,
}

/// The Vulkan loader, loaded once per process. Loading and unloading it with
/// every instance unloads the drivers while other instances may still be
/// alive in other threads, which some drivers (llvmpipe) do not survive.
fn vulkan_entry() -> Result<ash::Entry> {
    static ENTRY: OnceLock<std::result::Result<ash::Entry, String>> = OnceLock::new();
    ENTRY
        .get_or_init(|| unsafe { ash::Entry::load() }.map_err(|err| err.to_string()))
        .clone()
        .map_err(BackendError::LoaderUnavailable)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct InstanceDesc {
    /// Enable the Khronos validation layer and debug messenger, when present.
    pub validation: bool,
    /// Display the instance must be able to present to. `None` creates a
    /// headless instance (offscreen rendering and tests).
    pub display: Option<RawDisplayHandle>,
}

impl Instance {
    pub fn new(desc: InstanceDesc) -> Result<Arc<Self>> {
        let entry = vulkan_entry()?;

        let mut extensions: Vec<*const i8> = Vec::new();
        if let Some(display) = desc.display {
            extensions.extend_from_slice(ash_window::enumerate_required_extensions(display)?);
        }

        let available_layers = unsafe { entry.enumerate_instance_layer_properties()? };
        let validation_name = c"VK_LAYER_KHRONOS_validation";
        let validation = desc.validation
            && available_layers
                .iter()
                .any(|layer| layer.layer_name_as_c_str().ok() == Some(validation_name));
        if desc.validation && !validation {
            log::warn!("Vulkan validation requested, but the layer is not installed");
        }

        let available_extensions = unsafe { entry.enumerate_instance_extension_properties(None)? };
        let has_extension = |name: &CStr| {
            available_extensions
                .iter()
                .any(|e| e.extension_name_as_c_str().ok() == Some(name))
        };

        let debug_utils_available = has_extension(ash::ext::debug_utils::NAME);
        if debug_utils_available {
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }

        // MoltenVK is a "portability" implementation.
        let portability = has_extension(ash::khr::portability_enumeration::NAME);
        if portability {
            extensions.push(ash::khr::portability_enumeration::NAME.as_ptr());
        }

        let layers: Vec<*const i8> = if validation {
            vec![validation_name.as_ptr()]
        } else {
            Vec::new()
        };

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"kajiya")
            .engine_name(c"kajiya")
            .api_version(vk::API_VERSION_1_3);

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions)
            .flags(if portability {
                vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR
            } else {
                vk::InstanceCreateFlags::empty()
            });

        let raw = unsafe { entry.create_instance(&create_info, None)? };
        log::info!("Created a Vulkan 1.3 instance (validation: {validation})");

        let (debug_utils, debug_messenger) = if debug_utils_available {
            let debug_utils = ash::ext::debug_utils::Instance::new(&entry, &raw);
            let messenger = if validation {
                let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(
                        vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                            | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                    )
                    .message_type(
                        vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                            | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                            | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                    )
                    .pfn_user_callback(Some(debug_callback));
                unsafe { debug_utils.create_debug_utils_messenger(&info, None)? }
            } else {
                vk::DebugUtilsMessengerEXT::null()
            };
            (Some(debug_utils), messenger)
        } else {
            (None, vk::DebugUtilsMessengerEXT::null())
        };

        Ok(Arc::new(Self {
            entry,
            raw,
            debug_utils,
            debug_messenger,
            presentation: desc.display.is_some(),
        }))
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        unsafe {
            if let Some(debug_utils) = &self.debug_utils
                && self.debug_messenger != vk::DebugUtilsMessengerEXT::null()
            {
                debug_utils.destroy_debug_utils_messenger(self.debug_messenger, None);
            }
            self.raw.destroy_instance(None);
        }
    }
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user_data: *mut c_void,
) -> vk::Bool32 {
    let message = unsafe {
        data.as_ref()
            .and_then(|d| d.message_as_c_str())
            .map(|m| m.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        log::error!("{message}");
    } else {
        log::warn!("{message}");
    }
    vk::FALSE
}
