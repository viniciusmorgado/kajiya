//! CIE 1931 2° standard observer and spectral locus helpers.
//!
//! Table from www.site.uottawa.ca/~edubois/mdsp/data/ciexyz31.txt;
//! `wavelength_to_xyy` after Paul Malin (shadertoy.com/view/MstcD7).

// Table copied verbatim from the reference data.
#![allow(clippy::excessive_precision)]

use crate::color::xyz::{WHITE_D65_XY, cie_xyz_to_xyy};
use crate::glam::{Vec2, Vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

pub const STANDARD_OBSERVER_1931_LENGTH: usize = 95;
pub const STANDARD_OBSERVER_1931_W_MIN: f32 = 360.0;
pub const STANDARD_OBSERVER_1931_W_MAX: f32 = 830.0;

/// XYZ color matching functions from 360 nm to 830 nm in 5 nm steps.
pub const STANDARD_OBSERVER_1931: [[f32; 3]; STANDARD_OBSERVER_1931_LENGTH] = [
    [0.0001299, 0.000003917, 0.0006061],  // 360 nm
    [0.0002321, 0.000006965, 0.001086],   // 365 nm
    [0.0004149, 0.00001239, 0.001946],    // 370 nm
    [0.0007416, 0.00002202, 0.003486],    // 375 nm
    [0.001368, 0.000039, 0.006450001],    // 380 nm
    [0.002236, 0.000064, 0.01054999],     // 385 nm
    [0.004243, 0.00012, 0.02005001],      // 390 nm
    [0.00765, 0.000217, 0.03621],         // 395 nm
    [0.01431, 0.000396, 0.06785001],      // 400 nm
    [0.02319, 0.00064, 0.1102],           // 405 nm
    [0.04351, 0.00121, 0.2074],           // 410 nm
    [0.07763, 0.00218, 0.3713],           // 415 nm
    [0.13438, 0.004, 0.6456],             // 420 nm
    [0.21477, 0.0073, 1.0390501],         // 425 nm
    [0.2839, 0.0116, 1.3856],             // 430 nm
    [0.3285, 0.01684, 1.62296],           // 435 nm
    [0.34828, 0.023, 1.74706],            // 440 nm
    [0.34806, 0.0298, 1.7826],            // 445 nm
    [0.3362, 0.038, 1.77211],             // 450 nm
    [0.3187, 0.048, 1.7441],              // 455 nm
    [0.2908, 0.06, 1.6692],               // 460 nm
    [0.2511, 0.0739, 1.5281],             // 465 nm
    [0.19536, 0.09098, 1.28764],          // 470 nm
    [0.1421, 0.1126, 1.0419],             // 475 nm
    [0.09564, 0.13902, 0.8129501],        // 480 nm
    [0.05795001, 0.1693, 0.6162],         // 485 nm
    [0.03201, 0.20802, 0.46518],          // 490 nm
    [0.0147, 0.2586, 0.3533],             // 495 nm
    [0.0049, 0.323, 0.272],               // 500 nm
    [0.0024, 0.4073, 0.2123],             // 505 nm
    [0.0093, 0.503, 0.1582],              // 510 nm
    [0.0291, 0.6082, 0.1117],             // 515 nm
    [0.06327, 0.71, 0.07824999],          // 520 nm
    [0.1096, 0.7932, 0.05725001],         // 525 nm
    [0.1655, 0.862, 0.04216],             // 530 nm
    [0.2257499, 0.9148501, 0.02984],      // 535 nm
    [0.2904, 0.954, 0.0203],              // 540 nm
    [0.3597, 0.9803, 0.0134],             // 545 nm
    [0.4334499, 0.9949501, 0.008749999],  // 550 nm
    [0.5120501, 1.0, 0.005749999],        // 555 nm
    [0.5945, 0.995, 0.0039],              // 560 nm
    [0.6784, 0.9786, 0.002749999],        // 565 nm
    [0.7621, 0.952, 0.0021],              // 570 nm
    [0.8425, 0.9154, 0.0018],             // 575 nm
    [0.9163, 0.87, 0.001650001],          // 580 nm
    [0.9786, 0.8163, 0.0014],             // 585 nm
    [1.0263, 0.757, 0.0011],              // 590 nm
    [1.0567, 0.6949, 0.001],              // 595 nm
    [1.0622, 0.631, 0.0008],              // 600 nm
    [1.0456, 0.5668, 0.0006],             // 605 nm
    [1.0026, 0.503, 0.00034],             // 610 nm
    [0.9384, 0.4412, 0.00024],            // 615 nm
    [0.8544499, 0.381, 0.00019],          // 620 nm
    [0.7514, 0.321, 0.0001],              // 625 nm
    [0.6424, 0.265, 0.00004999999],       // 630 nm
    [0.5419, 0.217, 0.00003],             // 635 nm
    [0.4479, 0.175, 0.00002],             // 640 nm
    [0.3608, 0.1382, 0.00001],            // 645 nm
    [0.2835, 0.107, 0.0],                 // 650 nm
    [0.2187, 0.0816, 0.0],                // 655 nm
    [0.1649, 0.061, 0.0],                 // 660 nm
    [0.1212, 0.04458, 0.0],               // 665 nm
    [0.0874, 0.032, 0.0],                 // 670 nm
    [0.0636, 0.0232, 0.0],                // 675 nm
    [0.04677, 0.017, 0.0],                // 680 nm
    [0.0329, 0.01192, 0.0],               // 685 nm
    [0.0227, 0.00821, 0.0],               // 690 nm
    [0.01584, 0.005723, 0.0],             // 695 nm
    [0.01135916, 0.004102, 0.0],          // 700 nm
    [0.008110916, 0.002929, 0.0],         // 705 nm
    [0.005790346, 0.002091, 0.0],         // 710 nm
    [0.004106457, 0.001484, 0.0],         // 715 nm
    [0.002899327, 0.001047, 0.0],         // 720 nm
    [0.00204919, 0.00074, 0.0],           // 725 nm
    [0.001439971, 0.00052, 0.0],          // 730 nm
    [0.0009999493, 0.0003611, 0.0],       // 735 nm
    [0.0006900786, 0.0002492, 0.0],       // 740 nm
    [0.0004760213, 0.0001719, 0.0],       // 745 nm
    [0.0003323011, 0.00012, 0.0],         // 750 nm
    [0.0002348261, 0.0000848, 0.0],       // 755 nm
    [0.0001661505, 0.00006, 0.0],         // 760 nm
    [0.000117413, 0.0000424, 0.0],        // 765 nm
    [0.00008307527, 0.00003, 0.0],        // 770 nm
    [0.00005870652, 0.0000212, 0.0],      // 775 nm
    [0.00004150994, 0.00001499, 0.0],     // 780 nm
    [0.00002935326, 0.0000106, 0.0],      // 785 nm
    [0.00002067383, 0.0000074657, 0.0],   // 790 nm
    [0.00001455977, 0.0000052578, 0.0],   // 795 nm
    [0.00001025398, 0.0000037029, 0.0],   // 800 nm
    [0.000007221456, 0.0000026078, 0.0],  // 805 nm
    [0.000005085868, 0.0000018366, 0.0],  // 810 nm
    [0.000003581652, 0.0000012934, 0.0],  // 815 nm
    [0.000002522525, 0.00000091093, 0.0], // 820 nm
    [0.000001776509, 0.00000064153, 0.0], // 825 nm
    [0.000001251141, 0.00000045181, 0.0], // 830 nm
];

fn observer_xy(i: usize) -> Vec2 {
    cie_xyz_to_xyy(Vec3::from_array(STANDARD_OBSERVER_1931[i])).truncate()
}

/// xyY of a monochromatic stimulus of the given wavelength (nm), with Y
/// from the color matching function.
pub fn wavelength_to_xyy(wavelength: f32) -> Vec3 {
    let pos = (wavelength - STANDARD_OBSERVER_1931_W_MIN)
        / (STANDARD_OBSERVER_1931_W_MAX - STANDARD_OBSERVER_1931_W_MIN);
    let index = pos * (STANDARD_OBSERVER_1931_LENGTH - 1) as f32;
    let floor_index = index.floor();
    let blend = (index - floor_index).clamp(0.0, 1.0);
    // Clamped on both ends; HLSL would read out of bounds below 360 nm.
    let max_index = STANDARD_OBSERVER_1931_LENGTH as i32 - 1;
    let index0 = (floor_index as i32).clamp(0, max_index) as usize;
    let index1 = (index0 as i32 + 1).min(max_index) as usize;
    let a = cie_xyz_to_xyy(Vec3::from_array(STANDARD_OBSERVER_1931[index0]));
    let b = cie_xyz_to_xyy(Vec3::from_array(STANDARD_OBSERVER_1931[index1]));
    a.lerp(b, blend)
}

/// Intersects the ray `p0 + t * dir` with segment `p2..p3`; returns the
/// lerp factor along the segment, or -1 on a miss.
pub fn intersect_line_segment_2d(p0: Vec2, dir: Vec2, p2: Vec2, p3: Vec2) -> f32 {
    let r = p3 - p2;
    let n = Vec2::new(dir.y, -dir.x);
    let t = (p0 - p2).dot(n) / r.dot(n);

    if t == t.clamp(0.0, 1.0) && dir.dot(p2 - p0) >= 0.0 {
        t
    } else {
        -1.0
    }
}

/// Dominant wavelength (nm) of a chromaticity relative to D65, or -1 for
/// non-spectral (purple) stimuli.
pub fn cie_xy_to_dominant_wavelength(xy: Vec2) -> f32 {
    let white = WHITE_D65_XY;
    let dir = xy - white;

    let mut i = 0;
    while i + 1 < STANDARD_OBSERVER_1931_LENGTH {
        let hit = intersect_line_segment_2d(white, dir, observer_xy(i), observer_xy(i + 1));
        if hit != -1.0 {
            return STANDARD_OBSERVER_1931_W_MIN
                + (STANDARD_OBSERVER_1931_W_MAX - STANDARD_OBSERVER_1931_W_MIN)
                    / (STANDARD_OBSERVER_1931_LENGTH - 1) as f32
                    * (i as f32 + hit);
        }
        i += 1;
    }

    -1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dominant_wavelength_inverts_spectral_locus() {
        for nm in [450.0f32, 500.0, 532.0, 580.0, 610.0] {
            let xy = wavelength_to_xyy(nm).truncate();
            // Halfway towards white keeps the dominant wavelength.
            let back = cie_xy_to_dominant_wavelength(WHITE_D65_XY.lerp(xy, 0.5));
            assert!((back - nm).abs() < 0.5, "{nm} -> {back}");
        }
        // Magenta is non-spectral.
        let magenta = cie_xyz_to_xyy(crate::color::srgb_to_xyz(Vec3::new(1.0, 0.0, 1.0)));
        assert_eq!(cie_xy_to_dominant_wavelength(magenta.truncate()), -1.0);
    }
}
