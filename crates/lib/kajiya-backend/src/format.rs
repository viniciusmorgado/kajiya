//! Texel formats used by the renderer.

/// Texel format. Only formats the renderer actually uses are listed; add new
/// ones together with their backend mapping.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Format {
    R8Unorm,
    R8Snorm,
    R16Sfloat,
    R32Uint,
    R32Sfloat,
    R8G8B8A8Unorm,
    R8G8B8A8Snorm,
    R8G8B8A8Srgb,
    B8G8R8A8Unorm,
    B8G8R8A8Srgb,
    A2R10G10B10UnormPack32,
    B10G11R11UfloatPack32,
    R16G16Sfloat,
    R32G32Uint,
    R32G32Sfloat,
    R16G16B16A16Sfloat,
    R16G16B16A16Snorm,
    R32G32B32Sfloat,
    R32G32B32A32Sfloat,
    R32G32B32A32Uint,
    D16Unorm,
    D32Sfloat,
    D24UnormS8Uint,
    D32SfloatS8Uint,
    Bc1RgbUnorm,
    Bc1RgbSrgb,
    Bc3Unorm,
    Bc3Srgb,
    Bc5Unorm,
    Bc5Snorm,
    Bc7Unorm,
    Bc7Srgb,
}

/// Which aspects of an image a format has.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum FormatAspect {
    Color,
    Depth,
    DepthStencil,
}

impl Format {
    pub fn aspect(self) -> FormatAspect {
        match self {
            Format::D16Unorm | Format::D32Sfloat => FormatAspect::Depth,
            Format::D24UnormS8Uint | Format::D32SfloatS8Uint => FormatAspect::DepthStencil,
            _ => FormatAspect::Color,
        }
    }

    pub fn is_depth(self) -> bool {
        self.aspect() != FormatAspect::Color
    }

    /// Block compressed formats use 4x4 texel blocks.
    pub fn is_block_compressed(self) -> bool {
        matches!(
            self,
            Format::Bc1RgbUnorm
                | Format::Bc1RgbSrgb
                | Format::Bc3Unorm
                | Format::Bc3Srgb
                | Format::Bc5Unorm
                | Format::Bc5Snorm
                | Format::Bc7Unorm
                | Format::Bc7Srgb
        )
    }

    /// Size in bytes of one texel, or of one 4x4 block for compressed formats.
    pub fn block_bytes(self) -> usize {
        match self {
            Format::R8Unorm | Format::R8Snorm => 1,
            Format::R16Sfloat | Format::D16Unorm => 2,
            Format::R32Uint
            | Format::R32Sfloat
            | Format::R8G8B8A8Unorm
            | Format::R8G8B8A8Snorm
            | Format::R8G8B8A8Srgb
            | Format::B8G8R8A8Unorm
            | Format::B8G8R8A8Srgb
            | Format::A2R10G10B10UnormPack32
            | Format::B10G11R11UfloatPack32
            | Format::R16G16Sfloat
            | Format::D32Sfloat
            | Format::D24UnormS8Uint => 4,
            Format::R32G32Uint
            | Format::R32G32Sfloat
            | Format::R16G16B16A16Sfloat
            | Format::R16G16B16A16Snorm
            | Format::D32SfloatS8Uint => 8,
            Format::R32G32B32Sfloat => 12,
            Format::R32G32B32A32Sfloat | Format::R32G32B32A32Uint => 16,
            Format::Bc1RgbUnorm | Format::Bc1RgbSrgb => 8,
            Format::Bc3Unorm
            | Format::Bc3Srgb
            | Format::Bc5Unorm
            | Format::Bc5Snorm
            | Format::Bc7Unorm
            | Format::Bc7Srgb => 16,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_formats_are_recognized() {
        assert!(Format::D32Sfloat.is_depth());
        assert!(!Format::R16G16B16A16Sfloat.is_depth());
        assert_eq!(Format::D24UnormS8Uint.aspect(), FormatAspect::DepthStencil);
    }

    #[test]
    fn block_sizes() {
        assert_eq!(Format::R16G16B16A16Sfloat.block_bytes(), 8);
        assert_eq!(Format::Bc7Srgb.block_bytes(), 16);
        assert!(Format::Bc1RgbUnorm.is_block_compressed());
    }
}
