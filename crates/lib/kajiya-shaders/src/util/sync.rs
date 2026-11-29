//! Barriers.

use spirv_std::arch::control_barrier;
use spirv_std::memory::{Scope, Semantics};

/// HLSL `GroupMemoryBarrierWithGroupSync()`.
#[inline]
pub fn group_memory_barrier_with_group_sync() {
    control_barrier::<
        { Scope::Workgroup as u32 },
        { Scope::Workgroup as u32 },
        { Semantics::WORKGROUP_MEMORY.bits() | Semantics::ACQUIRE_RELEASE.bits() },
    >();
}
