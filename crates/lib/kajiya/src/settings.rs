//! Every user-facing knob of the world renderer, with kajiya's defaults.
//!
//! The settings are plain data: change them between frames with
//! [`WorldRenderer::settings_mut`](super::WorldRenderer::settings_mut) (or
//! replace them with
//! [`WorldRenderer::set_settings`](super::WorldRenderer::set_settings)); the
//! next prepared frame picks them up. Knobs of the ray-traced families
//! (`sun.size_multiplier` for the shadow denoiser, `gi`, `reflections`, the
//! `debug` views and `render_mode`) only matter when ray tracing is enabled
//! (see [`passes::rt`](super::passes::rt)).

use glam::Vec3;

/// What the renderer draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RenderMode {
    /// The real-time pipeline.
    #[default]
    Standard,
    /// The accumulating reference path tracer (ray tracing only; without it
    /// the accumulation image is only post-processed). Restart the
    /// accumulation with `WorldRenderer::reset_reference_accumulation`.
    Reference,
}

/// Debug views of the lighting pass (kajiya's `SHADING_MODE_*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShadingMode {
    /// Full shading. Without ray tracing it behaves as [`ShadingMode::RtxOff`].
    #[default]
    Default,
    /// Albedo replaced by 50% gray.
    NoTextures,
    /// Diffuse indirect lighting only.
    DiffuseGi,
    /// Reflections only.
    Reflections,
    /// No ray-traced shadows, GI or reflections.
    RtxOff,
    /// Irradiance cache visualization (ray-traced path only; RTX-off
    /// without it).
    Ircache,
}

impl ShadingMode {
    /// The value the lighting shader expects
    /// (`crate::shared::passes::lighting::shading_mode`).
    pub fn shader_value(self) -> u32 {
        use crate::shared::passes::lighting::shading_mode;
        match self {
            Self::Default => shading_mode::DEFAULT,
            Self::NoTextures => shading_mode::NO_TEXTURES,
            Self::DiffuseGi => shading_mode::DIFFUSE_GI,
            Self::Reflections => shading_mode::REFLECTIONS,
            Self::RtxOff => shading_mode::RTX_OFF,
            Self::Ircache => shading_mode::IRCACHE,
        }
    }
}

/// Outlier rejection of the luminance histogram used by dynamic exposure:
/// the darkest `low` and brightest `high` fractions of pixels are ignored.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HistogramClipping {
    pub low: f32,
    pub high: f32,
}

/// Automatic exposure from the luminance histogram of previous frames.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DynamicExposure {
    pub enabled: bool,
    /// Adaptation speed, log2 (0 = kajiya's base speed).
    pub speed_log2: f32,
    pub histogram_clipping: HistogramClipping,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExposureSettings {
    /// Manual exposure compensation, in EV.
    pub ev_shift: f32,
    /// Contrast of the display transform.
    pub contrast: f32,
    pub dynamic_exposure: DynamicExposure,
}

impl Default for ExposureSettings {
    fn default() -> Self {
        Self {
            ev_shift: 0.0,
            contrast: 1.0,
            dynamic_exposure: DynamicExposure::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunSettings {
    /// Angular size relative to the sun as seen from Earth; 0 makes the
    /// shadows hard (and skips the shadow denoiser).
    pub size_multiplier: f32,
    pub color_multiplier: Vec3,
}

impl Default for SunSettings {
    fn default() -> Self {
        Self {
            size_multiplier: 1.0,
            color_multiplier: Vec3::ONE,
        }
    }
}

/// Diffuse global illumination.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GiSettings {
    /// ReSTIR spatial reuse passes of the ray-traced diffuse GI.
    pub rtdgi_spatial_reuse_passes: u32,
    /// Trace visibility rays for reused reservoirs.
    pub use_raytraced_reservoir_visibility: bool,
    /// Scroll the irradiance cache cascades with the camera.
    pub ircache_scroll: bool,
    /// Without ray-traced GI, light the scene with the convolved sky,
    /// occluded by the screen-space AO (an addition; the original renderer leaves
    /// the indirect lighting black).
    pub sky_ambient_fallback: bool,
}

impl Default for GiSettings {
    fn default() -> Self {
        Self {
            rtdgi_spatial_reuse_passes: 2,
            use_raytraced_reservoir_visibility: false,
            ircache_scroll: true,
            sky_ambient_fallback: true,
        }
    }
}

/// Ray-traced reflections.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectionSettings {
    /// Reuse the diffuse GI rays for rough reflections.
    pub reuse_rtdgi_rays: bool,
}

impl Default for ReflectionSettings {
    fn default() -> Self {
        Self {
            reuse_rtdgi_rays: true,
        }
    }
}

/// Debug overrides of the material inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialOverrides {
    /// Use the geometric normal everywhere.
    pub face_normals: bool,
    pub no_normal_maps: bool,
    /// Flip the Y and Z of normal map texels.
    pub flip_normal_map_yz: bool,
    pub no_metal: bool,
    /// Multiplies the roughness below 1; above 1 pushes it towards 1.
    pub roughness_scale: f32,
}

impl Default for MaterialOverrides {
    fn default() -> Self {
        Self {
            face_normals: false,
            no_normal_maps: false,
            flip_normal_map_yz: false,
            no_metal: false,
            roughness_scale: 1.0,
        }
    }
}

impl MaterialOverrides {
    /// The frame constants block.
    pub fn to_gpu(&self) -> crate::shared::render_overrides::RenderOverrides {
        use crate::shared::render_overrides::{RenderOverrides, render_override_flags};
        let mut overrides = RenderOverrides {
            material_roughness_scale: self.roughness_scale,
            ..Default::default()
        };
        overrides.set_flag(render_override_flags::FORCE_FACE_NORMALS, self.face_normals);
        overrides.set_flag(render_override_flags::NO_NORMAL_MAPS, self.no_normal_maps);
        overrides.set_flag(
            render_override_flags::FLIP_NORMAL_MAP_YZ,
            self.flip_normal_map_yz,
        );
        overrides.set_flag(render_override_flags::NO_METAL, self.no_metal);
        overrides
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DebugSettings {
    pub shading_mode: ShadingMode,
    /// Overlay the world radiance cache probes in the lighting pass
    /// (ray-traced path only; traces the cache, which the frame otherwise
    /// skips, as kajiya).
    pub show_wrc: bool,
    /// Draw the world radiance cache over the final image (kajiya's
    /// `RenderDebugMode::WorldRadianceCache`; ray-traced path only).
    pub wrc_see_through: bool,
}

/// Every user-facing knob of the world renderer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RendererSettings {
    pub render_mode: RenderMode,
    /// Output resolution over internal render resolution; see
    /// [`RendererSettings::render_extent`].
    pub temporal_upscale_ratio: f32,
    pub exposure: ExposureSettings,
    pub sun: SunSettings,
    /// Constant radiance added to the sky.
    pub sky_ambient: Vec3,
    pub gi: GiSettings,
    pub reflections: ReflectionSettings,
    pub overrides: MaterialOverrides,
    /// Camera and object motion blur after TAA.
    pub motion_blur: bool,
    pub debug: DebugSettings,
}

impl Default for RendererSettings {
    fn default() -> Self {
        Self {
            render_mode: RenderMode::Standard,
            temporal_upscale_ratio: 1.0,
            exposure: ExposureSettings::default(),
            sun: SunSettings::default(),
            sky_ambient: Vec3::ZERO,
            gi: GiSettings::default(),
            reflections: ReflectionSettings::default(),
            overrides: MaterialOverrides::default(),
            motion_blur: true,
            debug: DebugSettings::default(),
        }
    }
}

impl RendererSettings {
    /// The internal render resolution for an output (temporal upscale)
    /// resolution, following [`RendererSettings::temporal_upscale_ratio`].
    pub fn render_extent(&self, output_extent: [u32; 2]) -> [u32; 2] {
        let ratio = self.temporal_upscale_ratio.max(1.0);
        output_extent.map(|e| ((e as f32 / ratio).ceil() as u32).max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_kajiya() {
        let s = RendererSettings::default();
        assert_eq!(s.render_mode, RenderMode::Standard);
        assert_eq!(s.exposure.ev_shift, 0.0);
        assert_eq!(s.exposure.contrast, 1.0);
        assert!(!s.exposure.dynamic_exposure.enabled);
        assert_eq!(s.exposure.dynamic_exposure.speed_log2, 0.0);
        assert_eq!(
            s.exposure.dynamic_exposure.histogram_clipping,
            HistogramClipping::default()
        );
        assert_eq!(s.sun.size_multiplier, 1.0);
        assert_eq!(s.sun.color_multiplier, Vec3::ONE);
        assert_eq!(s.sky_ambient, Vec3::ZERO);
        assert_eq!(s.gi.rtdgi_spatial_reuse_passes, 2);
        assert!(!s.gi.use_raytraced_reservoir_visibility);
        assert!(s.gi.ircache_scroll);
        assert!(s.reflections.reuse_rtdgi_rays);
        assert_eq!(s.overrides, MaterialOverrides::default());
        assert_eq!(s.overrides.roughness_scale, 1.0);
        assert_eq!(s.debug.shading_mode, ShadingMode::Default);
        assert!(!s.debug.show_wrc && !s.debug.wrc_see_through);
        assert_eq!(s.temporal_upscale_ratio, 1.0);
    }

    #[test]
    fn overrides_map_to_flags() {
        use crate::shared::render_overrides::render_override_flags as f;
        let gpu = MaterialOverrides {
            no_metal: true,
            flip_normal_map_yz: true,
            roughness_scale: 0.5,
            ..Default::default()
        }
        .to_gpu();
        assert!(gpu.has_flag(f::NO_METAL) && gpu.has_flag(f::FLIP_NORMAL_MAP_YZ));
        assert!(!gpu.has_flag(f::NO_NORMAL_MAPS) && !gpu.has_flag(f::FORCE_FACE_NORMALS));
        assert_eq!(gpu.material_roughness_scale, 0.5);
        assert_eq!(MaterialOverrides::default().to_gpu(), Default::default());
    }

    #[test]
    fn render_extent_follows_the_upscale_ratio() {
        let mut s = RendererSettings::default();
        assert_eq!(s.render_extent([1920, 1080]), [1920, 1080]);
        s.temporal_upscale_ratio = 2.0;
        assert_eq!(s.render_extent([1919, 1080]), [960, 540]);
        assert_eq!(s.render_extent([1, 1]), [1, 1]);
    }

    #[test]
    fn shading_modes_match_the_shader() {
        assert_eq!(ShadingMode::Default.shader_value(), 0);
        assert_eq!(ShadingMode::RtxOff.shader_value(), 4);
        assert_eq!(ShadingMode::Ircache.shader_value(), 5);
    }
}
