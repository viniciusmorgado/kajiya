//! Frame captures of headless runs, for comparing image quality between
//! runs (frames are deterministic, so the same index shows the same view).

use anyhow::Context as _;
use kajiya::backend::{BufferDesc, BufferUsage, Device, Image};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Reads back `image` (RGBA8, sRGB-encoded values) and writes it as a PNG.
/// The GPU must be done with the frame that wrote it.
pub fn write_png(device: &Arc<Device>, image: &Image, path: &Path) -> anyhow::Result<PathBuf> {
    let [width, height, _] = image.desc.extent;
    let size = (width * height * 4) as usize;
    let readback = device.create_buffer(
        BufferDesc::new_gpu_to_cpu(size, BufferUsage::TRANSFER_DST),
        "capture readback",
        None,
    )?;
    device.with_setup_cb(|cb| {
        cb.copy_image_to_buffer(image, &readback, 0);
        Ok(())
    })?;
    let mut texels = readback
        .mapped_slice()
        .context("readback buffers are host visible")?[..size]
        .to_vec();
    // The final blit leaves alpha undefined for the presented image.
    for texel in texels.as_chunks_mut::<4>().0 {
        texel[3] = 255;
    }

    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let file = std::fs::File::create(path).with_context(|| format!("creating {path:?}"))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&texels)?;
    writer.finish()?;
    Ok(path.to_owned())
}
