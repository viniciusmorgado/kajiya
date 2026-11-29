//! HLSL `Interlocked*` on storage buffer words.
//!
//! Device-wide atomics use the queue family scope: the shaders are built
//! with the Vulkan memory model, where device scope needs a capability the
//! build does not enable, and every pass runs on one queue.

use spirv_std::arch;
use spirv_std::memory::{Scope, Semantics};

const SCOPE: u32 = Scope::QueueFamily as u32;
const SEMANTICS: u32 = Semantics::NONE.bits();

/// `InterlockedAdd`; returns the previous value.
#[inline]
pub fn atomic_add(word: &mut u32, value: u32) -> u32 {
    // SAFETY: an atomic read-modify-write of a storage buffer word.
    unsafe { arch::atomic_i_add::<u32, SCOPE, SEMANTICS>(word, value) }
}

/// `InterlockedAdd` with a negated value; returns the previous value.
#[inline]
pub fn atomic_sub(word: &mut u32, value: u32) -> u32 {
    // SAFETY: as above.
    unsafe { arch::atomic_i_sub::<u32, SCOPE, SEMANTICS>(word, value) }
}

/// `InterlockedOr`; returns the previous value.
#[inline]
pub fn atomic_or(word: &mut u32, value: u32) -> u32 {
    // SAFETY: as above.
    unsafe { arch::atomic_or::<u32, SCOPE, SEMANTICS>(word, value) }
}

/// `InterlockedAnd`; returns the previous value.
#[inline]
pub fn atomic_and(word: &mut u32, value: u32) -> u32 {
    // SAFETY: as above.
    unsafe { arch::atomic_and::<u32, SCOPE, SEMANTICS>(word, value) }
}

/// `InterlockedMin` (unsigned); returns the previous value.
#[inline]
pub fn atomic_min(word: &mut u32, value: u32) -> u32 {
    // SAFETY: as above.
    unsafe { arch::atomic_u_min::<u32, SCOPE, SEMANTICS>(word, value) }
}

/// `InterlockedMax` (unsigned); returns the previous value.
#[inline]
pub fn atomic_max(word: &mut u32, value: u32) -> u32 {
    // SAFETY: as above.
    unsafe { arch::atomic_u_max::<u32, SCOPE, SEMANTICS>(word, value) }
}

/// `InterlockedExchange`; returns the previous value.
#[inline]
pub fn atomic_exchange(word: &mut u32, value: u32) -> u32 {
    // SAFETY: as above.
    unsafe { arch::atomic_exchange::<u32, SCOPE, SEMANTICS>(word, value) }
}

/// `InterlockedCompareExchange`; returns the previous value.
#[inline]
pub fn atomic_compare_exchange(word: &mut u32, comparator: u32, value: u32) -> u32 {
    // SAFETY: as above.
    unsafe {
        arch::atomic_compare_exchange::<u32, SCOPE, SEMANTICS, SEMANTICS>(word, value, comparator)
    }
}
