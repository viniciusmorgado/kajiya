use crate::error::Result;
use crate::instance::Instance;
use ash::vk;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct QueueFamily {
    pub index: u32,
    pub properties: vk::QueueFamilyProperties,
}

pub struct PhysicalDevice {
    pub(crate) instance: Arc<Instance>,
    pub(crate) raw: vk::PhysicalDevice,
    pub(crate) queue_families: Vec<QueueFamily>,
    pub properties: vk::PhysicalDeviceProperties,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    /// `VkPhysicalDeviceIDProperties::deviceUUID`: the same GPU seen from
    /// another API (OpenGL's `GL_DEVICE_UUID_EXT`) reports it too.
    pub device_uuid: [u8; vk::UUID_SIZE],
}

impl PhysicalDevice {
    pub fn name(&self) -> String {
        self.properties
            .device_name_as_c_str()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    pub fn device_type(&self) -> vk::PhysicalDeviceType {
        self.properties.device_type
    }

    /// Ranking used to pick a default device: discrete beats integrated
    /// beats everything else (including CPU implementations like lavapipe).
    pub fn score(&self) -> u32 {
        match self.properties.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 200,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 10,
            vk::PhysicalDeviceType::CPU => 1,
            _ => 0,
        }
    }
}

impl std::fmt::Debug for PhysicalDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhysicalDevice")
            .field("name", &self.name())
            .field("type", &self.properties.device_type)
            .field("api_version", &self.properties.api_version)
            .finish()
    }
}

pub fn enumerate_physical_devices(instance: &Arc<Instance>) -> Result<Vec<PhysicalDevice>> {
    let raw_devices = unsafe { instance.raw.enumerate_physical_devices()? };
    Ok(raw_devices
        .into_iter()
        .map(|raw| unsafe {
            let properties = instance.raw.get_physical_device_properties(raw);
            let queue_families = instance
                .raw
                .get_physical_device_queue_family_properties(raw)
                .into_iter()
                .enumerate()
                .map(|(index, properties)| QueueFamily {
                    index: index as u32,
                    properties,
                })
                .collect();
            let memory_properties = instance.raw.get_physical_device_memory_properties(raw);
            let mut id_properties = vk::PhysicalDeviceIDProperties::default();
            let mut properties2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut id_properties);
            instance
                .raw
                .get_physical_device_properties2(raw, &mut properties2);
            let device_uuid = id_properties.device_uuid;
            PhysicalDevice {
                instance: instance.clone(),
                raw,
                queue_families,
                properties,
                memory_properties,
                device_uuid,
            }
        })
        .filter(|pd| pd.properties.api_version >= vk::API_VERSION_1_3)
        .collect())
}
