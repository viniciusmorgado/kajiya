//! Compile-time layout checks of the GPU-visible structs.
//!
//! Rust-GPU shaders use these structs directly, so they cannot disagree with
//! the CPU; the assertions here make sure a layout change on the Rust side is
//! noticed at compile time.

use crate::frame_constants::{FrameConstants, IrcacheCascadeConstants};
use crate::lights::TriangleLight;
use crate::mesh::{InstanceDynamicConstants, MaterialDescriptor, MeshDescriptor};
use crate::render_overrides::RenderOverrides;
use crate::view_constants::ViewConstants;
use core::mem::{offset_of, size_of};

const _: () = {
    assert!(size_of::<ViewConstants>() == 11 * 64 + 16);
    assert!(size_of::<RenderOverrides>() == 16);
    assert!(size_of::<IrcacheCascadeConstants>() == 32);
    assert!(offset_of!(FrameConstants, sun_direction) == size_of::<ViewConstants>());
    assert!(offset_of!(FrameConstants, render_overrides) == size_of::<ViewConstants>() + 80);
    assert!(offset_of!(FrameConstants, ircache_cascades) == size_of::<ViewConstants>() + 112);
    assert!(size_of::<FrameConstants>().is_multiple_of(16));
    assert!(size_of::<MeshDescriptor>() == 7 * 4);
    assert!(size_of::<MaterialDescriptor>() == 38 * 4);
    assert!(size_of::<TriangleLight>() == 12 * 4);
    assert!(size_of::<InstanceDynamicConstants>() == 16);
};
