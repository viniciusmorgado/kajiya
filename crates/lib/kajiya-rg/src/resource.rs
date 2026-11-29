//! Typed handles to graph resources.
//!
//! A [`Handle`] names a resource while the graph is recorded. Declaring an
//! access in a pass turns it into a [`Ref`], typed by how the pass sees the
//! resource: [`GpuSrv`] (read), [`GpuUav`] (written by shaders or transfers)
//! or [`GpuRt`] (raster attachment). Only `Ref`s give access to the API
//! objects, and only while the pass runs.
//!
//! Derived from kajiya's `kajiya-rg` (Embark Studios, MIT OR Apache-2.0).

use crate::resource_registry::{AnyRenderResource, AnyRenderResourceRef};
use kajiya_backend::{Buffer, BufferDesc, Image, ImageDesc, RayTracingAcceleration};
use std::marker::PhantomData;

/// A kind of resource the graph manages.
pub trait Resource {
    type Desc: ResourceDesc;

    /// The resource behind a registry entry. Handles are typed, so a mismatch
    /// is a bug in the graph.
    fn borrow_resource(res: &AnyRenderResource) -> &Self;
}

impl Resource for Image {
    type Desc = ImageDesc;

    fn borrow_resource(res: &AnyRenderResource) -> &Self {
        match res.borrow() {
            AnyRenderResourceRef::Image(image) => image,
            _ => unreachable!("the resource is not an image"),
        }
    }
}

impl Resource for Buffer {
    type Desc = BufferDesc;

    fn borrow_resource(res: &AnyRenderResource) -> &Self {
        match res.borrow() {
            AnyRenderResourceRef::Buffer(buffer) => buffer,
            _ => unreachable!("the resource is not a buffer"),
        }
    }
}

/// Acceleration structures are only imported; they have no description.
#[derive(Clone, Copy, Debug)]
pub struct RayTracingAccelerationDesc;

impl Resource for RayTracingAcceleration {
    type Desc = RayTracingAccelerationDesc;

    fn borrow_resource(res: &AnyRenderResource) -> &Self {
        match res.borrow() {
            AnyRenderResourceRef::RayTracingAcceleration(accel) => accel,
            _ => unreachable!("the resource is not an acceleration structure"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum GraphResourceDesc {
    Image(ImageDesc),
    Buffer(BufferDesc),
    RayTracingAcceleration(RayTracingAccelerationDesc),
}

impl From<ImageDesc> for GraphResourceDesc {
    fn from(desc: ImageDesc) -> Self {
        Self::Image(desc)
    }
}

impl From<BufferDesc> for GraphResourceDesc {
    fn from(desc: BufferDesc) -> Self {
        Self::Buffer(desc)
    }
}

impl From<RayTracingAccelerationDesc> for GraphResourceDesc {
    fn from(desc: RayTracingAccelerationDesc) -> Self {
        Self::RayTracingAcceleration(desc)
    }
}

/// A description the graph can create a resource from.
pub trait ResourceDesc: Clone + std::fmt::Debug + Into<GraphResourceDesc> {
    type Resource: Resource;
}

impl ResourceDesc for ImageDesc {
    type Resource = Image;
}

impl ResourceDesc for BufferDesc {
    type Resource = Buffer;
}

impl ResourceDesc for RayTracingAccelerationDesc {
    type Resource = RayTracingAcceleration;
}

/// Index of a resource in its graph, plus a version bumped by every write
/// (so a `Ref` produced by a write is distinguishable from the `Handle`).
#[derive(Clone, Copy, Eq, PartialEq, Hash, Debug)]
pub struct GraphRawResourceHandle {
    pub(crate) id: u32,
    pub(crate) version: u32,
}

impl GraphRawResourceHandle {
    pub(crate) fn next_version(self) -> Self {
        Self {
            id: self.id,
            version: self.version + 1,
        }
    }
}

/// A resource of the graph being recorded. Not `Clone`: passes that write
/// a resource take `&mut Handle`, so the borrow checker orders writers.
pub struct Handle<ResType: Resource> {
    pub(crate) raw: GraphRawResourceHandle,
    pub(crate) desc: <ResType as Resource>::Desc,
    pub(crate) marker: PhantomData<ResType>,
}

impl<ResType: Resource> Handle<ResType> {
    pub fn desc(&self) -> &<ResType as Resource>::Desc {
        &self.desc
    }

    pub(crate) fn clone_unchecked(&self) -> Self {
        Self {
            raw: self.raw,
            desc: self.desc.clone(),
            marker: PhantomData,
        }
    }
}

impl<ResType: Resource> PartialEq for Handle<ResType> {
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}

impl<ResType: Resource> Eq for Handle<ResType> {}

/// A resource exported from a graph; valid with the
/// [`RetiredRenderGraph`](super::RetiredRenderGraph) or
/// [`FrameOutput`](super::FrameOutput) of the same frame.
pub struct ExportedHandle<ResType: Resource> {
    pub(crate) raw: GraphRawResourceHandle,
    pub(crate) marker: PhantomData<ResType>,
}

impl<ResType: Resource> Clone for ExportedHandle<ResType> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<ResType: Resource> Copy for ExportedHandle<ResType> {}

/// A resource access declared by a pass, usable inside its render closure.
pub struct Ref<ResType: Resource, ViewType: GpuViewType> {
    pub(crate) handle: GraphRawResourceHandle,
    pub(crate) desc: <ResType as Resource>::Desc,
    pub(crate) marker: PhantomData<(ResType, ViewType)>,
}

impl<ResType: Resource, ViewType: GpuViewType> Ref<ResType, ViewType> {
    pub fn desc(&self) -> &<ResType as Resource>::Desc {
        &self.desc
    }
}

impl<ResType: Resource, ViewType: GpuViewType> Clone for Ref<ResType, ViewType>
where
    <ResType as Resource>::Desc: Copy,
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<ResType: Resource, ViewType: GpuViewType> Copy for Ref<ResType, ViewType> where
    <ResType as Resource>::Desc: Copy
{
}

// Manual `Debug` impls: the resource types themselves are not `Debug`.

impl<ResType: Resource> std::fmt::Debug for Handle<ResType> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Handle")
            .field("raw", &self.raw)
            .field("desc", &self.desc)
            .finish()
    }
}

impl<ResType: Resource> std::fmt::Debug for ExportedHandle<ResType> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExportedHandle")
            .field("raw", &self.raw)
            .finish()
    }
}

impl<ResType: Resource, ViewType: GpuViewType> std::fmt::Debug for Ref<ResType, ViewType> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ref")
            .field("handle", &self.handle)
            .field("desc", &self.desc)
            .field("writable", &ViewType::IS_WRITABLE)
            .finish()
    }
}

/// Shader resource view: read only.
#[derive(Clone, Copy, Debug)]
pub struct GpuSrv;
/// Unordered access view: written by shaders or transfers.
#[derive(Clone, Copy, Debug)]
pub struct GpuUav;
/// Render target: a raster attachment.
#[derive(Clone, Copy, Debug)]
pub struct GpuRt;

pub trait GpuViewType {
    const IS_WRITABLE: bool;
}

impl GpuViewType for GpuSrv {
    const IS_WRITABLE: bool = false;
}

impl GpuViewType for GpuUav {
    const IS_WRITABLE: bool = true;
}

impl GpuViewType for GpuRt {
    const IS_WRITABLE: bool = true;
}
