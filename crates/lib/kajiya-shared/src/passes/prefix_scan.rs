//! Constants of the prefix scan passes (`prefix_scan::*`).

/// Threads per group of the prefix scan shaders.
pub const THREAD_GROUP_SIZE: u32 = 512;
/// Elements one group scans (two per thread). A full scan handles
/// `SEGMENT_SIZE * SEGMENT_SIZE` elements.
pub const SEGMENT_SIZE: u32 = THREAD_GROUP_SIZE * 2;
