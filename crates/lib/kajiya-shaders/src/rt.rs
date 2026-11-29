//! Shaders shared by every ray tracing pipeline (the G-buffer hit group and
//! the miss shaders), and the sun shadow mask.
//!
//! Ported from kajiya's `rt/*.hlsl` (Embark Studios, MIT OR Apache-2.0).
//! Pipelines list the miss shaders as `[gbuffer_rmiss, shadow_rmiss]` and
//! the hit group `[gbuffer_rchit]`: `util::rt` traces G-buffer rays with
//! miss index 0 and shadow rays with miss index 1, as kajiya's `rt.hlsl`.

pub mod gbuffer;
pub mod reference_path_trace;
pub mod shadow;
pub mod trace_sun_shadow_mask;
