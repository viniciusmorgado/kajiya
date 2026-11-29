//! Lookup table generators: the GGX FG table and the Bezold-Brücke hue
//! shift table. Both run once, into images the renderer then exposes in
//! fixed bindless slots (`crate::shared::constants::bindless`).

pub mod bezold_brucke;
pub mod brdf_fg;
