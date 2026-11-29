//! Depth of field: a circle of confusion pass and a golden-angle gather.
//! kajiya ships it but leaves it disabled; so does the renderer by
//! default.

pub mod coc;
pub mod gather;
