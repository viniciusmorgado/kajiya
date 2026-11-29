//! Temporal resources: images and buffers that persist across frames under a
//! string key (history buffers, accumulation targets, ...).
//!
//! A temporal resource moves through three states every frame:
//! `Inert` (between frames, with the access it was left in) → `Imported`
//! (taken by the graph being recorded) → `Exported` (the graph was compiled
//! and will report its final access) → `Inert` again once the frame retired.
//!
//! Derived from kajiya's `kajiya-rg` (Embark Studios, MIT OR Apache-2.0).

use crate::error::RenderGraphError;
use crate::graph::{ExportableGraphResource, RenderGraph, RetiredRenderGraph, TypeEquals};
use crate::resource::{ExportedHandle, Handle, Resource, ResourceDesc};
use kajiya_backend::{AccessType, Buffer, BufferDesc, Device, Image, ImageDesc};
use std::collections::{HashMap, hash_map};
use std::sync::Arc;

/// A handle that may only be read.
pub struct ReadOnlyHandle<ResType: Resource>(Handle<ResType>);

impl<ResType: Resource> std::ops::Deref for ReadOnlyHandle<ResType> {
    type Target = Handle<ResType>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<ResType: Resource> From<Handle<ResType>> for ReadOnlyHandle<ResType> {
    fn from(h: Handle<ResType>) -> Self {
        Self(h)
    }
}

#[derive(Hash, PartialEq, Eq, Debug, Clone)]
pub struct TemporalResourceKey(String);

impl From<&str> for TemporalResourceKey {
    fn from(s: &str) -> Self {
        TemporalResourceKey(String::from(s))
    }
}

impl From<String> for TemporalResourceKey {
    fn from(s: String) -> Self {
        TemporalResourceKey(s)
    }
}

#[derive(Clone)]
pub(crate) enum TemporalResource {
    Image(Arc<Image>),
    Buffer(Arc<Buffer>),
}

impl TemporalResource {
    fn kind(&self) -> &'static str {
        match self {
            Self::Image(_) => "image",
            Self::Buffer(_) => "buffer",
        }
    }
}

pub(crate) enum ExportedResourceHandle {
    Image(ExportedHandle<Image>),
    Buffer(ExportedHandle<Buffer>),
}

pub(crate) enum TemporalResourceState {
    Inert {
        resource: TemporalResource,
        access_type: AccessType,
    },
    Imported {
        resource: TemporalResource,
        handle: ExportableGraphResource,
        /// The access at import time, to revert to if the frame never runs.
        import_access: AccessType,
    },
    Exported {
        resource: TemporalResource,
        handle: ExportedResourceHandle,
        import_access: AccessType,
    },
}

/// Temporal resources between frames.
#[derive(Default)]
pub struct TemporalRenderGraphState {
    pub(crate) resources: HashMap<TemporalResourceKey, TemporalResourceState>,
}

impl TemporalRenderGraphState {
    pub(crate) fn clone_assuming_inert(&self) -> Self {
        Self {
            resources: self
                .resources
                .iter()
                .map(|(k, v)| match v {
                    TemporalResourceState::Inert {
                        resource,
                        access_type,
                    } => (
                        k.clone(),
                        TemporalResourceState::Inert {
                            resource: resource.clone(),
                            access_type: *access_type,
                        },
                    ),
                    TemporalResourceState::Imported { .. }
                    | TemporalResourceState::Exported { .. } => {
                        panic!("temporal resource {k:?} is still in use by a frame")
                    }
                })
                .collect(),
        }
    }

    /// Number of temporal resources.
    pub fn len(&self) -> usize {
        self.resources.len()
    }

    pub fn is_empty(&self) -> bool {
        self.resources.is_empty()
    }
}

/// Temporal state of a compiled graph, waiting for the frame to retire.
pub struct ExportedTemporalRenderGraphState(pub(crate) TemporalRenderGraphState);

/// A [`RenderGraph`] with access to temporal resources.
pub struct TemporalRenderGraph {
    rg: RenderGraph,
    device: Arc<Device>,
    temporal_state: TemporalRenderGraphState,
}

impl std::ops::Deref for TemporalRenderGraph {
    type Target = RenderGraph;

    fn deref(&self) -> &Self::Target {
        &self.rg
    }
}

impl std::ops::DerefMut for TemporalRenderGraph {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.rg
    }
}

impl TemporalRenderGraph {
    pub fn new(state: TemporalRenderGraphState, device: Arc<Device>) -> Self {
        Self {
            rg: RenderGraph::new(),
            device,
            temporal_state: state,
        }
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// Whether a temporal resource exists under `key` (taken this frame or
    /// not). Callers use it to initialize a resource the first time it is
    /// created: [`GetOrCreateTemporal::get_or_create_temporal`] leaves new
    /// images undefined.
    pub fn contains_temporal(&self, key: impl Into<TemporalResourceKey>) -> bool {
        self.temporal_state.resources.contains_key(&key.into())
    }
}

/// Fetching (or creating) a temporal resource from a description.
pub trait GetOrCreateTemporal<Desc: ResourceDesc> {
    /// The resource stored under `key`, imported in the access it was left
    /// in; created from `desc` on first use. Each key may be taken once per
    /// frame. An existing resource is returned as is, even if `desc` changed.
    fn get_or_create_temporal(
        &mut self,
        key: impl Into<TemporalResourceKey>,
        desc: Desc,
    ) -> Result<Handle<<Desc as ResourceDesc>::Resource>, RenderGraphError>
    where
        Desc: TypeEquals<Other = <<Desc as ResourceDesc>::Resource as Resource>::Desc>;
}

impl GetOrCreateTemporal<ImageDesc> for TemporalRenderGraph {
    fn get_or_create_temporal(
        &mut self,
        key: impl Into<TemporalResourceKey>,
        desc: ImageDesc,
    ) -> Result<Handle<Image>, RenderGraphError> {
        let key = key.into();
        match self.temporal_state.resources.entry(key.clone()) {
            hash_map::Entry::Occupied(mut entry) => {
                let state = entry.get_mut();
                match state {
                    TemporalResourceState::Inert {
                        resource: TemporalResource::Image(image),
                        access_type,
                    } => {
                        let import_access = *access_type;
                        let image = image.clone();
                        let handle = self.rg.import(image.clone(), import_access);
                        *state = TemporalResourceState::Imported {
                            resource: TemporalResource::Image(image),
                            handle: ExportableGraphResource::Image(handle.clone_unchecked()),
                            import_access,
                        };
                        Ok(handle)
                    }
                    TemporalResourceState::Inert { resource, .. } => {
                        Err(RenderGraphError::TemporalResourceKindMismatch {
                            key: key.0,
                            requested: "image",
                            actual: resource.kind(),
                        })
                    }
                    TemporalResourceState::Imported { .. }
                    | TemporalResourceState::Exported { .. } => {
                        Err(RenderGraphError::TemporalResourceTaken(key.0))
                    }
                }
            }
            hash_map::Entry::Vacant(entry) => {
                // The contents start undefined; the first pass must write it.
                let resource = Arc::new(self.device.create_image(desc, &[])?);
                let handle = self.rg.import(resource.clone(), AccessType::Nothing);
                entry.insert(TemporalResourceState::Imported {
                    resource: TemporalResource::Image(resource),
                    handle: ExportableGraphResource::Image(handle.clone_unchecked()),
                    import_access: AccessType::Nothing,
                });
                Ok(handle)
            }
        }
    }
}

impl GetOrCreateTemporal<BufferDesc> for TemporalRenderGraph {
    fn get_or_create_temporal(
        &mut self,
        key: impl Into<TemporalResourceKey>,
        desc: BufferDesc,
    ) -> Result<Handle<Buffer>, RenderGraphError> {
        let key = key.into();
        match self.temporal_state.resources.entry(key.clone()) {
            hash_map::Entry::Occupied(mut entry) => {
                let state = entry.get_mut();
                match state {
                    TemporalResourceState::Inert {
                        resource: TemporalResource::Buffer(buffer),
                        access_type,
                    } => {
                        let import_access = *access_type;
                        let buffer = buffer.clone();
                        let handle = self.rg.import(buffer.clone(), import_access);
                        *state = TemporalResourceState::Imported {
                            resource: TemporalResource::Buffer(buffer),
                            handle: ExportableGraphResource::Buffer(handle.clone_unchecked()),
                            import_access,
                        };
                        Ok(handle)
                    }
                    TemporalResourceState::Inert { resource, .. } => {
                        Err(RenderGraphError::TemporalResourceKindMismatch {
                            key: key.0,
                            requested: "buffer",
                            actual: resource.kind(),
                        })
                    }
                    TemporalResourceState::Imported { .. }
                    | TemporalResourceState::Exported { .. } => {
                        Err(RenderGraphError::TemporalResourceTaken(key.0))
                    }
                }
            }
            hash_map::Entry::Vacant(entry) => {
                // Buffers start zeroed.
                let zeros = vec![0u8; desc.size];
                let resource = Arc::new(self.device.create_buffer(desc, &key.0, Some(&zeros))?);
                let handle = self.rg.import(resource.clone(), AccessType::Nothing);
                entry.insert(TemporalResourceState::Imported {
                    resource: TemporalResource::Buffer(resource),
                    handle: ExportableGraphResource::Buffer(handle.clone_unchecked()),
                    import_access: AccessType::Nothing,
                });
                Ok(handle)
            }
        }
    }
}

impl TemporalRenderGraph {
    /// Exports every temporal resource taken this frame (keeping its last
    /// access), and returns the plain graph plus the state to retire later.
    pub fn export_temporal(self) -> (RenderGraph, ExportedTemporalRenderGraphState) {
        let mut rg = self.rg;
        let mut state = self.temporal_state;

        for state in state.resources.values_mut() {
            if let TemporalResourceState::Imported {
                resource,
                handle,
                import_access,
            } = state
            {
                let exported = match handle {
                    ExportableGraphResource::Image(handle) => ExportedResourceHandle::Image(
                        rg.export(handle.clone_unchecked(), AccessType::Nothing),
                    ),
                    ExportableGraphResource::Buffer(handle) => ExportedResourceHandle::Buffer(
                        rg.export(handle.clone_unchecked(), AccessType::Nothing),
                    ),
                };
                *state = TemporalResourceState::Exported {
                    resource: resource.clone(),
                    handle: exported,
                    import_access: *import_access,
                };
            }
        }

        (rg, ExportedTemporalRenderGraphState(state))
    }
}

impl ExportedTemporalRenderGraphState {
    /// Records the access every exported resource was left in by the frame.
    pub fn retire_temporal(self, rg: &RetiredRenderGraph) -> TemporalRenderGraphState {
        let mut state = self.0;
        for state in state.resources.values_mut() {
            if let TemporalResourceState::Exported {
                resource, handle, ..
            } = state
            {
                let access_type = match handle {
                    ExportedResourceHandle::Image(handle) => rg.exported_resource(*handle).1,
                    ExportedResourceHandle::Buffer(handle) => rg.exported_resource(*handle).1,
                };
                *state = TemporalResourceState::Inert {
                    resource: resource.clone(),
                    access_type,
                };
            }
        }
        state
    }

    /// The state as if the frame never ran: every resource keeps the access
    /// it was imported with (resources created this frame are kept, with
    /// undefined contents).
    pub fn revert(self) -> TemporalRenderGraphState {
        let mut state = self.0;
        for state in state.resources.values_mut() {
            if let TemporalResourceState::Exported {
                resource,
                import_access,
                ..
            }
            | TemporalResourceState::Imported {
                resource,
                import_access,
                ..
            } = state
            {
                *state = TemporalResourceState::Inert {
                    resource: resource.clone(),
                    access_type: *import_access,
                };
            }
        }
        state
    }
}
