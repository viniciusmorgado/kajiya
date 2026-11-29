//! Immutable samplers.
//!
//! Shaders declare samplers by name, `sampler_<filter><mipmap><address>`:
//! `sampler_llr` is linear, linear mips, repeat; `sampler_nnc` nearest,
//! nearest mips, clamp to edge. The backend creates one immutable sampler per
//! combination and binds it automatically.

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Filter {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum MipmapMode {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum AddressMode {
    Repeat,
    MirroredRepeat,
    ClampToEdge,
    ClampToBorder,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct SamplerDesc {
    pub texel_filter: Filter,
    pub mipmap_mode: MipmapMode,
    pub address_mode: AddressMode,
}

impl SamplerDesc {
    /// Parses a shader binding name such as `sampler_llr`.
    pub fn from_binding_name(name: &str) -> Option<Self> {
        let spec = name.strip_prefix("sampler_")?;
        let mut chars = spec.chars();
        let texel_filter = match chars.next()? {
            'n' => Filter::Nearest,
            'l' => Filter::Linear,
            _ => return None,
        };
        let mipmap_mode = match chars.next()? {
            'n' => MipmapMode::Nearest,
            'l' => MipmapMode::Linear,
            _ => return None,
        };
        let address_mode = match chars.as_str() {
            "r" => AddressMode::Repeat,
            "mr" => AddressMode::MirroredRepeat,
            "c" => AddressMode::ClampToEdge,
            "cb" => AddressMode::ClampToBorder,
            _ => return None,
        };
        Some(Self {
            texel_filter,
            mipmap_mode,
            address_mode,
        })
    }

    /// Every combination the backend pre-creates.
    pub fn all() -> impl Iterator<Item = Self> {
        [Filter::Nearest, Filter::Linear]
            .into_iter()
            .flat_map(|texel_filter| {
                [MipmapMode::Nearest, MipmapMode::Linear]
                    .into_iter()
                    .flat_map(move |mipmap_mode| {
                        [
                            AddressMode::Repeat,
                            AddressMode::MirroredRepeat,
                            AddressMode::ClampToEdge,
                            AddressMode::ClampToBorder,
                        ]
                        .into_iter()
                        .map(move |address_mode| Self {
                            texel_filter,
                            mipmap_mode,
                            address_mode,
                        })
                    })
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_binding_names() {
        assert_eq!(
            SamplerDesc::from_binding_name("sampler_llr"),
            Some(SamplerDesc {
                texel_filter: Filter::Linear,
                mipmap_mode: MipmapMode::Linear,
                address_mode: AddressMode::Repeat,
            })
        );
        assert_eq!(
            SamplerDesc::from_binding_name("sampler_nncb").map(|s| s.address_mode),
            Some(AddressMode::ClampToBorder)
        );
        assert_eq!(SamplerDesc::from_binding_name("sampler_x"), None);
        assert_eq!(SamplerDesc::all().count(), 16);
    }
}
