//! The GPU scene: meshes packed into one vertex buffer, their materials and
//! textures in the bindless set, and the instances drawn every frame.
//!
//! Meshes are added from CPU data ([`MeshData`]), packed in kajiya's layout
//! (see [`mesh`]) and referenced by [`MeshId`]; instances place them with a
//! transform and are referenced by [`InstanceId`]. Both are generational
//! handles ([`handles`]): a removed instance's handle is rejected rather
//! than aliasing a newer instance. Meshes cannot be removed yet: the vertex
//! buffer is append-only, as in kajiya.

pub mod bindless;
pub mod buffer_builder;
pub mod gpu_scene;
pub mod handles;
pub mod mesh;

pub use bindless::{BindlessImageHandle, bindless_descriptor_set_layout};
pub use gpu_scene::{
    DEFAULT_VERTEX_BUFFER_CAPACITY, GpuScene, InstanceDynamicParameters, MeshInstance, UploadedMesh,
};
pub use handles::{InstanceId, MeshId, SlotKey, SlotMap};
pub use mesh::{AddMeshOptions, MaterialDesc, MeshData, TextureData, TextureRef};
