//! Half-resolution extraction of the G-buffer normals and depth. Each half
//! pixel takes one full-resolution sample, cycling through the four
//! sub-pixels of its 2x2 quad over frames
//! (`FrameConstants::halfres_subsample_offset`).

pub mod extract_half_res_depth;
pub mod extract_half_res_gbuffer_view_normal_rgba8;
pub mod extract_half_res_ssao;
