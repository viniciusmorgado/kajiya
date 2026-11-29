//! 2D Morton (Z-order) codes.
//!
//! Ported from kajiya's `morton.hlsl` (Embark Studios, MIT OR Apache-2.0);
//! see fgiesen.wordpress.com/2009/12/13/decoding-morton-codes/.

use crate::glam::UVec2;

/// Keeps the even bits of `x` and packs them into the low 16 bits.
pub fn compact_1_by_1(mut x: u32) -> u32 {
    x &= 0x5555_5555;
    x = (x ^ (x >> 1)) & 0x3333_3333;
    x = (x ^ (x >> 2)) & 0x0f0f_0f0f;
    x = (x ^ (x >> 4)) & 0x00ff_00ff;
    x = (x ^ (x >> 8)) & 0x0000_ffff;
    x
}

/// Spreads the low 16 bits of `x` over the even bits (inverse of
/// [`compact_1_by_1`]).
pub fn part_1_by_1(mut x: u32) -> u32 {
    x &= 0x0000_ffff;
    x = (x ^ (x << 8)) & 0x00ff_00ff;
    x = (x ^ (x << 4)) & 0x0f0f_0f0f;
    x = (x ^ (x << 2)) & 0x3333_3333;
    x = (x ^ (x << 1)) & 0x5555_5555;
    x
}

pub fn encode_morton_2d(v: UVec2) -> u32 {
    part_1_by_1(v.x) | (part_1_by_1(v.y) << 1)
}

pub fn decode_morton_2d(c: u32) -> UVec2 {
    UVec2::new(compact_1_by_1(c), compact_1_by_1(c >> 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morton_round_trip() {
        assert_eq!(decode_morton_2d(0b1110), UVec2::new(0b10, 0b11));
        for (x, y) in [
            (0, 0),
            (1, 0),
            (0, 1),
            (5, 9),
            (0xffff, 0x1234),
            (777, 65535),
        ] {
            let v = UVec2::new(x, y);
            assert_eq!(decode_morton_2d(encode_morton_2d(v)), v);
        }
        for c in [0u32, 1, 2, 3, 0xdead_beef, u32::MAX] {
            assert_eq!(encode_morton_2d(decode_morton_2d(c)), c);
        }
    }
}
