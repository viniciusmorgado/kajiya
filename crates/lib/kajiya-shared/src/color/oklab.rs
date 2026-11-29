//! Oklab (Björn Ottosson, MIT): bottosson.github.io/posts/oklab/.

// Coefficients copied verbatim from the reference implementation.
#![allow(clippy::excessive_precision)]

use crate::glam::Vec3;
use crate::math::cbrt;

pub fn srgb_to_oklab(c: Vec3) -> Vec3 {
    let l = 0.4122214708 * c.x + 0.5363325363 * c.y + 0.0514459929 * c.z;
    let m = 0.2119034982 * c.x + 0.6806995451 * c.y + 0.1073969566 * c.z;
    let s = 0.0883024619 * c.x + 0.2817188376 * c.y + 0.6299787005 * c.z;

    let l = cbrt(l);
    let m = cbrt(m);
    let s = cbrt(s);

    Vec3::new(
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    )
}

pub fn oklab_to_srgb(c: Vec3) -> Vec3 {
    let l = c.x + 0.3963377774 * c.y + 0.2158037573 * c.z;
    let m = c.x - 0.1055613458 * c.y - 0.0638541728 * c.z;
    let s = c.x - 0.0894841775 * c.y - 1.2914855480 * c.z;

    let l = l * l * l;
    let m = m * m * m;
    let s = s * s * s;

    Vec3::new(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oklab_round_trip() {
        for c in [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.2, 0.7, 0.4),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::splat(0.18),
        ] {
            let back = oklab_to_srgb(srgb_to_oklab(c));
            assert!((back - c).abs().max_element() < 1e-4, "{c:?} -> {back:?}");
        }
        // White has L = 1 and no chroma.
        let w = srgb_to_oklab(Vec3::ONE);
        assert!((w - Vec3::X).abs().max_element() < 1e-3, "{w:?}");
    }
}
