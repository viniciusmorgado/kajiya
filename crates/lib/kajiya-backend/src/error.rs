use ash::vk;

#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    #[error("Vulkan loader not available: {0}")]
    Loading(#[from] ash::LoadingError),
    #[error("the Vulkan loader is unavailable: {0}")]
    LoaderUnavailable(String),

    #[error("Vulkan call failed: {0}")]
    Vulkan(#[from] vk::Result),

    #[error("GPU memory allocation failed for {name:?}: {inner}")]
    Allocation {
        inner: gpu_allocator::AllocationError,
        name: String,
    },

    #[error("no Vulkan device with the required features: {0}")]
    NoSuitableDevice(String),

    #[error("shader {0:?} is not in the shader library")]
    ShaderNotFound(String),

    #[error("invalid pipeline description: {0}")]
    InvalidPipeline(String),

    #[error("invalid resource access: {0}")]
    ResourceAccess(String),

    #[error("the window handle is not available: {0}")]
    WindowHandle(String),

    #[error("the swapchain is out of date and must be recreated")]
    SwapchainOutOfDate,

    #[error("ray tracing is not supported by this device")]
    RayTracingUnsupported,
}

pub type Result<T, E = BackendError> = std::result::Result<T, E>;
