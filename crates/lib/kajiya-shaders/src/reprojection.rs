//! Reprojection: the map from the current frame's pixels to the previous
//! frame's, and the depth copy it needs next frame.

pub mod calculate_reprojection_map;
pub mod copy_depth_to_r;
