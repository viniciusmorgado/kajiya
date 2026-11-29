//! The RON scene format: a list of glTF meshes with their transforms.

#[derive(serde::Deserialize)]
pub struct SceneDesc {
    pub instances: Vec<SceneInstanceDesc>,
}

fn default_instance_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

#[derive(serde::Deserialize)]
pub struct SceneInstanceDesc {
    pub position: [f32; 3],
    #[serde(default = "default_instance_scale")]
    pub scale: [f32; 3],
    /// Euler angles in degrees.
    #[serde(default)]
    pub rotation: [f32; 3],
    /// Path of a `.gltf` / `.glb` file. Paths starting with `/meshes/` are
    /// relative to `assets/meshes`; other relative paths are relative to
    /// the scene file.
    pub mesh: String,
}
