//! Procedural sky cube map and its diffuse convolution.

pub mod comp_cube;
pub mod convolve_cube;

use spirv_std::Image;

/// A cube map written face by face, as a 2D array storage image.
pub type CubeFacesOut = Image!(2D, type = f32, sampled = false, arrayed = true);
/// A sampled cube map.
pub type TexCube = Image!(cube, type = f32, sampled = true);
