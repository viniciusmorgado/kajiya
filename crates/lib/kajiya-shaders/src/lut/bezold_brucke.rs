//! The Bezold-Brücke hue shift table of the display transform: for each
//! hue (a 1D LUT coordinate around the white point), the xy chromaticity
//! offset the shift produces.
//!
//! Ported from kajiya's `lut/bezold_brucke.hlsl` (Embark Studios, MIT OR
//! Apache-2.0). The table is a `BEZOLD_BRUCKE_LUT_WIDTH` x 1 2D image rather
//! than a 1D one, so it can live in the 2D bindless array.

use crate::shared::color::bezold_brucke::{
    bb_lut_coord_to_xy_white_offset, bezold_brucke_shift_xyz_brute_force,
};
use crate::shared::color::xyz::{WHITE_D65_XY, cie_xyy_to_xyz, cie_xyz_to_xyy};
use crate::shared::passes::lut::BEZOLD_BRUCKE_LUT_WIDTH;
use crate::shared::prelude::*;
use spirv_std::{Image, spirv};

#[spirv(compute(threads(64)))]
pub fn bezold_brucke_cs(
    #[spirv(descriptor_set = 0, binding = 0)] output_tex: &Image!(2D, type = f32, sampled = false),
    #[spirv(global_invocation_id)] px: UVec3,
) {
    if px.x >= BEZOLD_BRUCKE_LUT_WIDTH {
        return;
    }
    let coord = (px.x as f32 + 0.5) / BEZOLD_BRUCKE_LUT_WIDTH as f32;
    let xy = bb_lut_coord_to_xy_white_offset(coord) + WHITE_D65_XY;
    let xyz = cie_xyy_to_xyz(xy.extend(1.0));

    let shifted_xyz = bezold_brucke_shift_xyz_brute_force(xyz, 1.0);
    let shifted_xy = (cie_xyz_to_xyy(shifted_xyz).xy() - WHITE_D65_XY).normalize() + WHITE_D65_XY;

    unsafe {
        output_tex.write(
            UVec2::new(px.x, 0),
            (shifted_xy - xy).extend(0.0).extend(0.0),
        )
    };
}
