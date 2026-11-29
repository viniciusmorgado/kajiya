//! Resource state tracking: which barriers the graph records, and which
//! usage flags transient resources need.
//!
//! This module is pure logic (no GPU), so the scheduling rules are unit
//! tested on their own:
//!
//! - every resource has one tracked [`AccessType`] (its last access);
//! - an access declared with [`PassResourceAccessSyncType::AlwaysSync`]
//!   always records a barrier, even when the access type does not change
//!   (write-after-write needs one);
//! - an access declared with
//!   [`PassResourceAccessSyncType::SkipSyncIfSameAccessType`] records a
//!   barrier only when the access type changes (read-after-read of the same
//!   kind needs none);
//! - the first barrier of a transient resource may discard its contents, and
//!   is never skipped: a recycled resource may still be in use by an earlier
//!   frame on the GPU, and the barrier orders the new frame after it.

use kajiya_backend::{AccessType, BufferUsage, ImageUsage};

/// When a declared access needs a barrier.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PassResourceAccessSyncType {
    /// Always record a barrier (writes).
    AlwaysSync,
    /// Record a barrier only if the resource was last accessed differently.
    SkipSyncIfSameAccessType,
}

/// An access declared by a pass.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PassResourceAccessType {
    pub(crate) access_type: AccessType,
    pub(crate) sync_type: PassResourceAccessSyncType,
}

impl PassResourceAccessType {
    pub fn new(access_type: AccessType, sync_type: PassResourceAccessSyncType) -> Self {
        Self {
            access_type,
            sync_type,
        }
    }

    pub fn access_type(&self) -> AccessType {
        self.access_type
    }

    pub fn sync_type(&self) -> PassResourceAccessSyncType {
        self.sync_type
    }
}

/// The tracked state of one resource.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ResourceState {
    /// The last access recorded (or the access at import time).
    pub access_type: AccessType,
    /// The contents are undefined and may be discarded by the next barrier
    /// (transient resources and swapchain images before their first use).
    pub discard: bool,
}

impl ResourceState {
    pub fn new(access_type: AccessType) -> Self {
        Self {
            access_type,
            discard: false,
        }
    }

    pub fn discarding(access_type: AccessType) -> Self {
        Self {
            access_type,
            discard: true,
        }
    }

    /// Moves to `access` and returns the barrier to record, if any.
    pub fn transition(&mut self, access: PassResourceAccessType) -> Option<Transition> {
        if !self.discard
            && self.access_type == access.access_type
            && access.sync_type == PassResourceAccessSyncType::SkipSyncIfSameAccessType
        {
            return None;
        }
        let transition = Transition {
            prev: self.access_type,
            next: access.access_type,
            discard: self.discard,
        };
        self.access_type = access.access_type;
        self.discard = false;
        Some(transition)
    }
}

/// A barrier between two accesses of one resource.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Transition {
    pub prev: AccessType,
    pub next: AccessType,
    /// The previous contents may be thrown away (old layout `Undefined`).
    pub discard: bool,
}

/// The first access of every resource used by `passes`, in order of first
/// use. The graph transitions these up front, then lets each pass skip the
/// barrier when nothing changed in between (kajiya's prologue).
///
/// `accesses` yields the `(resource id, declared access)` pairs of the
/// passes, in recording order. The caller transitions each returned access
/// with [`PassResourceAccessSyncType::SkipSyncIfSameAccessType`]; the declared
/// access it came from is downgraded to the same sync type, so the pass does
/// not record the barrier a second time.
pub fn first_accesses<'a>(
    accesses: impl IntoIterator<Item = (u32, &'a mut PassResourceAccessType)>,
) -> Vec<(u32, AccessType)> {
    let mut seen = std::collections::HashSet::new();
    let mut result = Vec::new();
    for (id, access) in accesses {
        if seen.insert(id) {
            result.push((id, access.access_type));
            access.sync_type = PassResourceAccessSyncType::SkipSyncIfSameAccessType;
        }
    }
    result
}

/// Image usage flags an access needs.
pub fn image_usage_for_access(access: AccessType) -> ImageUsage {
    use AccessType::*;
    match access {
        VertexShaderReadSampledImageOrUniformTexelBuffer
        | VertexShaderReadOther
        | FragmentShaderReadSampledImageOrUniformTexelBuffer
        | FragmentShaderReadOther
        | ComputeShaderReadSampledImageOrUniformTexelBuffer
        | ComputeShaderReadOther
        | RayTracingShaderReadSampledImageOrUniformTexelBuffer
        | RayTracingShaderReadOther
        | AnyShaderReadSampledImageOrUniformTexelBuffer
        | AnyShaderReadOther => ImageUsage::SAMPLED,
        VertexShaderWrite
        | FragmentShaderWrite
        | ComputeShaderWrite
        | RayTracingShaderWrite
        | AnyShaderWrite
        | General => ImageUsage::STORAGE,
        ColorAttachmentRead
        | ColorAttachmentWrite
        | ColorAttachmentReadWrite
        | FragmentShaderReadColorInputAttachment => ImageUsage::COLOR_ATTACHMENT,
        DepthStencilAttachmentRead
        | DepthStencilAttachmentWrite
        | DepthAttachmentWriteStencilReadOnly
        | StencilAttachmentWriteDepthReadOnly
        | FragmentShaderReadDepthStencilInputAttachment => ImageUsage::DEPTH_STENCIL_ATTACHMENT,
        TransferRead => ImageUsage::TRANSFER_SRC,
        TransferWrite => ImageUsage::TRANSFER_DST,
        Nothing
        | Present
        | HostRead
        | HostWrite
        | IndirectBuffer
        | IndexBuffer
        | VertexBuffer
        | VertexShaderReadUniformBuffer
        | FragmentShaderReadUniformBuffer
        | ComputeShaderReadUniformBuffer
        | AnyShaderReadUniformBuffer
        | AnyShaderReadUniformBufferOrVertexBuffer
        | RayTracingShaderReadAccelerationStructure
        | AccelerationStructureBuildWrite
        | AccelerationStructureBuildRead => ImageUsage::empty(),
    }
}

/// Buffer usage flags an access needs. Shader reads and writes of buffers
/// go through storage buffer bindings.
pub fn buffer_usage_for_access(access: AccessType) -> BufferUsage {
    use AccessType::*;
    match access {
        IndirectBuffer => BufferUsage::INDIRECT,
        IndexBuffer => BufferUsage::INDEX,
        VertexBuffer => BufferUsage::VERTEX,
        VertexShaderReadUniformBuffer
        | FragmentShaderReadUniformBuffer
        | ComputeShaderReadUniformBuffer
        | AnyShaderReadUniformBuffer => BufferUsage::UNIFORM,
        AnyShaderReadUniformBufferOrVertexBuffer => BufferUsage::UNIFORM | BufferUsage::VERTEX,
        VertexShaderReadSampledImageOrUniformTexelBuffer
        | VertexShaderReadOther
        | FragmentShaderReadSampledImageOrUniformTexelBuffer
        | FragmentShaderReadOther
        | ComputeShaderReadSampledImageOrUniformTexelBuffer
        | ComputeShaderReadOther
        | RayTracingShaderReadSampledImageOrUniformTexelBuffer
        | RayTracingShaderReadOther
        | AnyShaderReadSampledImageOrUniformTexelBuffer
        | AnyShaderReadOther
        | VertexShaderWrite
        | FragmentShaderWrite
        | ComputeShaderWrite
        | RayTracingShaderWrite
        | AnyShaderWrite
        | General => BufferUsage::STORAGE,
        TransferRead => BufferUsage::TRANSFER_SRC,
        TransferWrite => BufferUsage::TRANSFER_DST,
        AccelerationStructureBuildRead => BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
        AccelerationStructureBuildWrite => BufferUsage::ACCELERATION_STRUCTURE_STORAGE,
        Nothing
        | Present
        | HostRead
        | HostWrite
        | ColorAttachmentRead
        | ColorAttachmentWrite
        | ColorAttachmentReadWrite
        | FragmentShaderReadColorInputAttachment
        | FragmentShaderReadDepthStencilInputAttachment
        | DepthStencilAttachmentRead
        | DepthStencilAttachmentWrite
        | DepthAttachmentWriteStencilReadOnly
        | StencilAttachmentWriteDepthReadOnly
        | RayTracingShaderReadAccelerationStructure => BufferUsage::empty(),
    }
}

/// Index of the first pass that touches a swapchain image (`passes.len()`
/// when none does). Passes before it can run before any image is acquired.
pub fn first_presentation_pass<'a>(
    passes: impl IntoIterator<Item = &'a [u32]>,
    is_swapchain: impl Fn(u32) -> bool,
) -> usize {
    let mut count = 0;
    for (index, resources) in passes.into_iter().enumerate() {
        if resources.iter().any(|&id| is_swapchain(id)) {
            return index;
        }
        count = index + 1;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use AccessType::*;
    use PassResourceAccessSyncType::*;

    fn access(
        access_type: AccessType,
        sync_type: PassResourceAccessSyncType,
    ) -> PassResourceAccessType {
        PassResourceAccessType::new(access_type, sync_type)
    }

    #[test]
    fn read_after_read_of_the_same_kind_needs_no_barrier() {
        let mut state = ResourceState::new(AnyShaderReadSampledImageOrUniformTexelBuffer);
        let read = access(
            AnyShaderReadSampledImageOrUniformTexelBuffer,
            SkipSyncIfSameAccessType,
        );
        assert_eq!(state.transition(read), None);
    }

    #[test]
    fn read_after_a_different_read_needs_a_barrier() {
        let mut state = ResourceState::new(AnyShaderReadSampledImageOrUniformTexelBuffer);
        let t = state.transition(access(TransferRead, SkipSyncIfSameAccessType));
        assert_eq!(
            t,
            Some(Transition {
                prev: AnyShaderReadSampledImageOrUniformTexelBuffer,
                next: TransferRead,
                discard: false
            })
        );
        assert_eq!(state.access_type, TransferRead);
    }

    #[test]
    fn write_after_write_always_syncs() {
        let mut state = ResourceState::new(ComputeShaderWrite);
        let t = state.transition(access(ComputeShaderWrite, AlwaysSync));
        assert_eq!(
            t,
            Some(Transition {
                prev: ComputeShaderWrite,
                next: ComputeShaderWrite,
                discard: false
            })
        );
    }

    #[test]
    fn write_no_sync_skips_a_repeated_write() {
        let mut state = ResourceState::new(AnyShaderWrite);
        assert_eq!(
            state.transition(access(AnyShaderWrite, SkipSyncIfSameAccessType)),
            None
        );
    }

    #[test]
    fn the_first_barrier_of_a_transient_resource_discards_and_is_never_skipped() {
        // A recycled image whose last access matches the first new one.
        let mut state = ResourceState::discarding(AnyShaderWrite);
        let t = state.transition(access(AnyShaderWrite, SkipSyncIfSameAccessType));
        assert_eq!(
            t,
            Some(Transition {
                prev: AnyShaderWrite,
                next: AnyShaderWrite,
                discard: true
            })
        );
        // Afterwards the contents are defined.
        let t = state.transition(access(TransferRead, AlwaysSync)).unwrap();
        assert!(!t.discard);
    }

    #[test]
    fn a_chain_of_passes_records_the_expected_barriers() {
        // clear (transfer) -> blur (sampled) -> composite (sampled) -> readback
        let mut state = ResourceState::discarding(Nothing);
        let accesses = [
            access(TransferWrite, AlwaysSync),
            access(
                AnyShaderReadSampledImageOrUniformTexelBuffer,
                SkipSyncIfSameAccessType,
            ),
            access(
                AnyShaderReadSampledImageOrUniformTexelBuffer,
                SkipSyncIfSameAccessType,
            ),
            access(TransferRead, AlwaysSync),
        ];
        let barriers: Vec<_> = accesses
            .into_iter()
            .filter_map(|a| state.transition(a))
            .map(|t| (t.prev, t.next, t.discard))
            .collect();
        assert_eq!(
            barriers,
            [
                (Nothing, TransferWrite, true),
                (
                    TransferWrite,
                    AnyShaderReadSampledImageOrUniformTexelBuffer,
                    false
                ),
                (
                    AnyShaderReadSampledImageOrUniformTexelBuffer,
                    TransferRead,
                    false
                ),
            ]
        );
    }

    #[test]
    fn first_accesses_are_collected_once_in_order_and_downgraded() {
        let mut pass0 = [
            (3, access(TransferWrite, AlwaysSync)),
            (1, access(ComputeShaderReadOther, SkipSyncIfSameAccessType)),
        ];
        let mut pass1 = [
            (3, access(AnyShaderReadOther, SkipSyncIfSameAccessType)),
            (7, access(AnyShaderWrite, AlwaysSync)),
        ];
        let firsts = first_accesses(
            pass0
                .iter_mut()
                .chain(pass1.iter_mut())
                .map(|(id, access)| (*id, access)),
        );
        assert_eq!(
            firsts,
            [
                (3, TransferWrite),
                (1, ComputeShaderReadOther),
                (7, AnyShaderWrite)
            ]
        );
        // The first accesses no longer force a second barrier...
        assert_eq!(pass0[0].1.sync_type, SkipSyncIfSameAccessType);
        assert_eq!(pass1[1].1.sync_type, SkipSyncIfSameAccessType);
        // ...so after the prologue they are free.
        let mut state = ResourceState::discarding(Nothing);
        assert!(
            state
                .transition(access(firsts[0].1, SkipSyncIfSameAccessType))
                .is_some()
        );
        assert_eq!(state.transition(pass0[0].1), None);
        assert!(state.transition(pass1[0].1).is_some());
    }

    #[test]
    fn presentation_starts_at_the_first_pass_touching_a_swapchain_image() {
        let passes: [&[u32]; 4] = [&[0, 1], &[1], &[2, 9], &[9]];
        assert_eq!(first_presentation_pass(passes, |id| id == 9), 2);
        assert_eq!(first_presentation_pass(passes, |_| false), 4);
        let none: [&[u32]; 0] = [];
        assert_eq!(first_presentation_pass(none, |_| true), 0);
    }

    #[test]
    fn usage_follows_access() {
        assert_eq!(
            image_usage_for_access(AnyShaderReadSampledImageOrUniformTexelBuffer),
            ImageUsage::SAMPLED
        );
        assert_eq!(image_usage_for_access(AnyShaderWrite), ImageUsage::STORAGE);
        assert_eq!(
            image_usage_for_access(DepthAttachmentWriteStencilReadOnly),
            ImageUsage::DEPTH_STENCIL_ATTACHMENT
        );
        assert_eq!(
            image_usage_for_access(TransferWrite),
            ImageUsage::TRANSFER_DST
        );
        assert_eq!(
            buffer_usage_for_access(IndirectBuffer),
            BufferUsage::INDIRECT
        );
        assert_eq!(
            buffer_usage_for_access(AnyShaderReadSampledImageOrUniformTexelBuffer),
            BufferUsage::STORAGE
        );
    }
}
