//! Small image passes, and the shortest examples of a hand-written pass.
//!
//! Derived from kajiya's `kajiya-rg` (Embark Studios, MIT OR Apache-2.0).

use crate::graph::RenderGraph;
use crate::resource::Handle;
use kajiya_backend::{AccessType, Image};

/// Clears every mip and layer of a depth image to `0.0` (the far plane with
/// reverse Z).
pub fn clear_depth(rg: &mut RenderGraph, img: &mut Handle<Image>) {
    let mut pass = rg.add_pass("clear depth");
    let output_ref = pass.write(img, AccessType::TransferWrite);
    pass.render(move |api| {
        let image = api.resources.image(output_ref);
        api.cb.clear_depth_image(image, 0.0);
        Ok(())
    });
}

/// Clears every mip and layer of a color image.
pub fn clear_color(rg: &mut RenderGraph, img: &mut Handle<Image>, clear_color: [f32; 4]) {
    let mut pass = rg.add_pass("clear color");
    let output_ref = pass.write(img, AccessType::TransferWrite);
    pass.render(move |api| {
        let image = api.resources.image(output_ref);
        api.cb.clear_color_image(image, clear_color);
        Ok(())
    });
}
