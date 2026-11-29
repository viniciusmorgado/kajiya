//! The irradiance cache.
//!
//! Ported from kajiya's `renderers/ircache.rs` (Embark Studios, MIT OR
//! Apache-2.0): camera-centered cascades of irradiance probes, allocated
//! on demand by the lookups of the other ray-traced passes, aged,
//! compacted (with [`prefix_scan`](super::super::prefix_scan)), traced and summed up
//! into SH every frame. Its knobs are `RendererSettings::gi.ircache_scroll`
//! and the `ShadingMode::Ircache` view of the lighting pass.
//!
//! Frame flow (as kajiya):
//! 1. [`IrcacheRenderer::prepare`] (before the other ray-traced passes):
//!    first frame clears the pool, later frames scroll the cascades with
//!    the eye; then ages the entries and compacts the live ones.
//! 2. [`IrcacheRenderState::trace_irradiance`]: resets new entries, traces
//!    the accessibility of the reposition proposals, validates and traces
//!    the probes.
//! 3. [`IrcacheRenderState::sum_up_irradiance_for_sampling`]: turns the
//!    traced radiance into SH, after the shadow passes (so the GPU does not
//!    wait on the traces).
//!
//! Every pass that reads the cache binds the nine buffers of kajiya's
//! `DEFINE_IRCACHE_BINDINGS` with `.bind_mut(&mut ircache_state)`; the
//! shader side gathers them in `kajiya_shaders::ircache::IrcacheBuffers`.
//!
//! Shaders: `ircache::*` (see `crates/lib/kajiya-shaders/src/ircache`). Not
//! ported: kajiya's debug passes (`ircache_draw_debug`, `raster_origins_*`),
//! commented out in its frame too.
//!
//! Deviation: kajiya relies on new GPU buffers being zeroed; here every
//! temporal buffer of the cache is cleared explicitly the first frame.

use super::wrc::WrcRenderState;
use crate::passes::prefix_scan::inclusive_prefix_scan_u32_1m;
use crate::shared::constants::{
    IRCACHE_CASCADE_COUNT, IRCACHE_CASCADE_SIZE, IRCACHE_GRID_CELL_DIAMETER, MAX_IRCACHE_ENTRIES,
};
use crate::shared::frame_constants::IrcacheCascadeConstants;
use crate::shared::passes::ircache::{
    CLEAR_BUFFER_ROW_WORDS, IRCACHE_AUX_STRIDE, IRCACHE_IRRADIANCE_STRIDE,
    IRCACHE_SAMPLES_PER_FRAME, IRCACHE_VALIDATION_SAMPLES_PER_FRAME,
};
use glam::{IVec3, Vec3};
use kajiya_backend::pipeline::DescriptorSet;
use kajiya_backend::{
    Buffer, BufferDesc, BufferUsage, Image, RayTracingAcceleration, ShaderSource,
};
use kajiya_rg::{
    BindMutToSimpleRenderPass, GetOrCreateTemporal, Handle, RenderGraph, RenderGraphError,
    SimpleRenderPass, TemporalRenderGraph,
};

const MAX_ENTRIES: usize = MAX_IRCACHE_ENTRIES as usize;
const CASCADE_SIZE: usize = IRCACHE_CASCADE_SIZE as usize;
const MAX_GRID_CELLS: usize = CASCADE_SIZE * CASCADE_SIZE * CASCADE_SIZE * IRCACHE_CASCADE_COUNT;
/// Elements of the entry indirection buffer (the prefix scan works on 1M).
const INDIRECTION_BUF_ELEM_COUNT: usize = 1024 * 1024;
const _: () = assert!(INDIRECTION_BUF_ELEM_COUNT >= MAX_ENTRIES);

/// The miss shaders of pipelines tracing G-buffer rays (miss index 0) and
/// shadow rays (miss index 1), as kajiya binds them.
pub(crate) fn gbuffer_and_shadow_miss() -> [ShaderSource; 2] {
    [
        ShaderSource::new("rt::gbuffer::gbuffer_rmiss"),
        ShaderSource::new("rt::shadow::shadow_rmiss"),
    ]
}

/// The G-buffer hit group.
pub(crate) fn gbuffer_hit() -> [ShaderSource; 1] {
    [ShaderSource::new("rt::gbuffer::gbuffer_rchit")]
}

/// The cache's buffers for this frame.
pub struct IrcacheRenderState {
    ircache_meta_buf: Handle<Buffer>,

    ircache_grid_meta_buf: Handle<Buffer>,
    ircache_grid_meta_buf2: Handle<Buffer>,

    ircache_entry_cell_buf: Handle<Buffer>,
    ircache_spatial_buf: Handle<Buffer>,
    ircache_irradiance_buf: Handle<Buffer>,
    ircache_aux_buf: Handle<Buffer>,

    ircache_life_buf: Handle<Buffer>,
    ircache_pool_buf: Handle<Buffer>,
    ircache_entry_indirection_buf: Handle<Buffer>,

    ircache_reposition_proposal_buf: Handle<Buffer>,
    ircache_reposition_proposal_count_buf: Handle<Buffer>,

    pending_irradiance_sum: bool,
}

impl<'rg, RgPipelineHandle> BindMutToSimpleRenderPass<'rg, RgPipelineHandle>
    for IrcacheRenderState
{
    /// Binds the nine buffers of kajiya's `DEFINE_IRCACHE_BINDINGS`.
    fn bind_mut(
        &mut self,
        pass: SimpleRenderPass<'rg, RgPipelineHandle>,
    ) -> SimpleRenderPass<'rg, RgPipelineHandle> {
        assert!(
            !self.pending_irradiance_sum,
            "sum up the traced irradiance before sampling the cache"
        );

        pass.write_no_sync(&mut self.ircache_meta_buf)
            .write_no_sync(&mut self.ircache_pool_buf)
            .write_no_sync(&mut self.ircache_reposition_proposal_buf)
            .write_no_sync(&mut self.ircache_reposition_proposal_count_buf)
            .write_no_sync(&mut self.ircache_grid_meta_buf)
            .write_no_sync(&mut self.ircache_entry_cell_buf)
            .read(&self.ircache_spatial_buf)
            .read(&self.ircache_irradiance_buf)
            .write_no_sync(&mut self.ircache_life_buf)
    }
}

/// A temporal storage buffer; `created` is set when it did not exist yet.
fn temporal_storage_buffer(
    rg: &mut TemporalRenderGraph,
    name: &str,
    size: usize,
    created: &mut bool,
) -> Result<Handle<Buffer>, RenderGraphError> {
    if !rg.contains_temporal(name) {
        *created = true;
    }
    rg.get_or_create_temporal(name, BufferDesc::new_gpu_only(size, BufferUsage::STORAGE))
}

/// Zeroes a buffer of `u32`s.
fn clear_buffer(rg: &mut RenderGraph, buf: &mut Handle<Buffer>) {
    let words = (buf.desc().size / 4) as u32;
    SimpleRenderPass::new_compute(
        rg.add_pass("_ircache clear"),
        "ircache::clear_ircache_pool::clear_buffer_cs",
    )
    .write(buf)
    .dispatch([
        words.min(CLEAR_BUFFER_ROW_WORDS),
        words.div_ceil(CLEAR_BUFFER_ROW_WORDS),
        1,
    ]);
}

/// The CPU state of the cache: the cascade origins and whether the pool
/// is initialized.
pub struct IrcacheRenderer {
    initialized: bool,
    grid_center: Vec3,
    cur_scroll: [IVec3; IRCACHE_CASCADE_COUNT],
    prev_scroll: [IVec3; IRCACHE_CASCADE_COUNT],
    parity: usize,
    /// Scroll the cascades with the eye (`RendererSettings::gi.ircache_scroll`).
    pub enable_scroll: bool,
}

impl Default for IrcacheRenderer {
    fn default() -> Self {
        Self {
            initialized: false,
            grid_center: Vec3::ZERO,
            cur_scroll: [IVec3::ZERO; IRCACHE_CASCADE_COUNT],
            prev_scroll: [IVec3::ZERO; IRCACHE_CASCADE_COUNT],
            parity: 0,
            enable_scroll: true,
        }
    }
}

impl IrcacheRenderer {
    /// Moves the cascades with the eye (when scrolling is enabled); call
    /// once per frame, before [`IrcacheRenderer::constants`].
    pub fn update_eye_position(&mut self, eye_position: Vec3) {
        if !self.enable_scroll {
            return;
        }

        self.grid_center = eye_position;

        for cascade in 0..IRCACHE_CASCADE_COUNT {
            let cell_diameter = IRCACHE_GRID_CELL_DIAMETER * (1 << cascade) as f32;
            let cascade_center = (eye_position / cell_diameter).floor().as_ivec3();
            let cascade_origin = cascade_center - IVec3::splat(CASCADE_SIZE as i32 / 2);

            self.prev_scroll[cascade] = self.cur_scroll[cascade];
            self.cur_scroll[cascade] = cascade_origin;
        }
    }

    /// The cascade constants of the frame constants.
    pub fn constants(&self) -> [IrcacheCascadeConstants; IRCACHE_CASCADE_COUNT] {
        std::array::from_fn(|cascade| {
            let cur_scroll = self.cur_scroll[cascade];
            let scroll_amount = cur_scroll - self.prev_scroll[cascade];
            IrcacheCascadeConstants {
                origin: cur_scroll.extend(0),
                voxels_scrolled_this_frame: scroll_amount.extend(0),
            }
        })
    }

    pub fn grid_center(&self) -> Vec3 {
        self.grid_center
    }

    /// Imports the cache's buffers, scrolls (or initializes) the cascades,
    /// ages and compacts the entries.
    pub fn prepare(
        &mut self,
        rg: &mut TemporalRenderGraph,
    ) -> Result<IrcacheRenderState, RenderGraphError> {
        let mut created = false;
        let mut state = IrcacheRenderState {
            // 0: hash grid cell count, 1: entry count (see
            // `crate::shared::passes::ircache::meta`).
            ircache_meta_buf: temporal_storage_buffer(
                rg,
                "ircache.meta_buf",
                size_of::<[u32; 8]>(),
                &mut created,
            )?,
            ircache_grid_meta_buf: temporal_storage_buffer(
                rg,
                "ircache.grid_meta_buf",
                size_of::<[u32; 2]>() * MAX_GRID_CELLS,
                &mut created,
            )?,
            ircache_grid_meta_buf2: temporal_storage_buffer(
                rg,
                "ircache.grid_meta_buf2",
                size_of::<[u32; 2]>() * MAX_GRID_CELLS,
                &mut created,
            )?,
            ircache_entry_cell_buf: temporal_storage_buffer(
                rg,
                "ircache.entry_cell_buf",
                size_of::<u32>() * MAX_ENTRIES,
                &mut created,
            )?,
            ircache_spatial_buf: temporal_storage_buffer(
                rg,
                "ircache.spatial_buf",
                size_of::<[f32; 4]>() * MAX_ENTRIES,
                &mut created,
            )?,
            ircache_irradiance_buf: temporal_storage_buffer(
                rg,
                "ircache.irradiance_buf",
                IRCACHE_IRRADIANCE_STRIDE as usize * size_of::<[f32; 4]>() * MAX_ENTRIES,
                &mut created,
            )?,
            ircache_aux_buf: temporal_storage_buffer(
                rg,
                "ircache.aux_buf",
                IRCACHE_AUX_STRIDE as usize * size_of::<[f32; 4]>() * MAX_ENTRIES,
                &mut created,
            )?,
            ircache_life_buf: temporal_storage_buffer(
                rg,
                "ircache.life_buf",
                size_of::<u32>() * MAX_ENTRIES,
                &mut created,
            )?,
            ircache_pool_buf: temporal_storage_buffer(
                rg,
                "ircache.pool_buf",
                size_of::<u32>() * MAX_ENTRIES,
                &mut created,
            )?,
            ircache_entry_indirection_buf: temporal_storage_buffer(
                rg,
                "ircache.entry_indirection_buf",
                size_of::<u32>() * INDIRECTION_BUF_ELEM_COUNT,
                &mut created,
            )?,
            ircache_reposition_proposal_buf: temporal_storage_buffer(
                rg,
                "ircache.reposition_proposal_buf",
                size_of::<[f32; 4]>() * MAX_ENTRIES,
                &mut created,
            )?,
            ircache_reposition_proposal_count_buf: temporal_storage_buffer(
                rg,
                "ircache.reposition_proposal_count_buf",
                size_of::<u32>() * MAX_ENTRIES,
                &mut created,
            )?,
            pending_irradiance_sum: false,
        };

        if self.parity == 1 {
            std::mem::swap(
                &mut state.ircache_grid_meta_buf,
                &mut state.ircache_grid_meta_buf2,
            );
        }

        if created || !self.initialized {
            // Not in kajiya: start from zeroed buffers.
            for buf in [
                &mut state.ircache_meta_buf,
                &mut state.ircache_grid_meta_buf,
                &mut state.ircache_grid_meta_buf2,
                &mut state.ircache_entry_cell_buf,
                &mut state.ircache_spatial_buf,
                &mut state.ircache_irradiance_buf,
                &mut state.ircache_aux_buf,
                &mut state.ircache_entry_indirection_buf,
                &mut state.ircache_reposition_proposal_buf,
                &mut state.ircache_reposition_proposal_count_buf,
            ] {
                clear_buffer(rg, buf);
            }

            SimpleRenderPass::new_compute(
                rg.add_pass("clear ircache pool"),
                "ircache::clear_ircache_pool::clear_ircache_pool_cs",
            )
            .write(&mut state.ircache_pool_buf)
            .write(&mut state.ircache_life_buf)
            .dispatch([MAX_ENTRIES as u32, 1, 1]);

            self.initialized = true;
        } else {
            SimpleRenderPass::new_compute(
                rg.add_pass("scroll cascades"),
                "ircache::scroll_cascades::scroll_cascades_cs",
            )
            .read(&state.ircache_grid_meta_buf)
            .write(&mut state.ircache_grid_meta_buf2)
            .write(&mut state.ircache_entry_cell_buf)
            .write(&mut state.ircache_irradiance_buf)
            .write(&mut state.ircache_life_buf)
            .write(&mut state.ircache_pool_buf)
            .write(&mut state.ircache_meta_buf)
            .dispatch([
                CASCADE_SIZE as u32,
                CASCADE_SIZE as u32,
                (CASCADE_SIZE * IRCACHE_CASCADE_COUNT) as u32,
            ]);

            std::mem::swap(
                &mut state.ircache_grid_meta_buf,
                &mut state.ircache_grid_meta_buf2,
            );

            self.parity = (self.parity + 1) % 2;
        }

        let mut indirect_args_buf = rg.create(BufferDesc::new_gpu_only(
            (size_of::<u32>() * 4) * 2,
            BufferUsage::empty(),
        ));
        SimpleRenderPass::new_compute(
            rg.add_pass("_ircache dispatch args"),
            "ircache::prepare_age_dispatch_args::prepare_age_dispatch_args_cs",
        )
        .write(&mut state.ircache_meta_buf)
        .write(&mut indirect_args_buf)
        .dispatch([1, 1, 1]);

        // Not in kajiya (sized `MAX_ENTRIES` there, relying on robust buffer
        // access): the prefix scan reads and writes all 1M elements.
        let mut entry_occupancy_buf = rg.create(BufferDesc::new_gpu_only(
            size_of::<u32>() * INDIRECTION_BUF_ELEM_COUNT,
            BufferUsage::empty(),
        ));

        SimpleRenderPass::new_compute(
            rg.add_pass("age ircache entries"),
            "ircache::age_ircache_entries::age_ircache_entries_cs",
        )
        .write(&mut state.ircache_meta_buf)
        .write(&mut state.ircache_grid_meta_buf)
        .write(&mut state.ircache_entry_cell_buf)
        .write(&mut state.ircache_life_buf)
        .write(&mut state.ircache_pool_buf)
        .write(&mut state.ircache_spatial_buf)
        .write(&mut state.ircache_reposition_proposal_buf)
        .write(&mut state.ircache_reposition_proposal_count_buf)
        .write(&mut state.ircache_irradiance_buf)
        .write(&mut entry_occupancy_buf)
        .dispatch_indirect(&indirect_args_buf, 0);

        inclusive_prefix_scan_u32_1m(rg, &mut entry_occupancy_buf);

        SimpleRenderPass::new_compute(
            rg.add_pass("ircache compact"),
            "ircache::ircache_compact_entries::ircache_compact_entries_cs",
        )
        .write(&mut state.ircache_meta_buf)
        .write(&mut state.ircache_life_buf)
        .read(&entry_occupancy_buf)
        .write(&mut state.ircache_entry_indirection_buf)
        .dispatch_indirect(&indirect_args_buf, 0);

        Ok(state)
    }
}

/// The traced irradiance, waiting for [`IrcacheRenderState::sum_up_irradiance_for_sampling`].
#[must_use]
pub struct IrcacheIrradiancePendingSummation {
    indirect_args_buf: Handle<Buffer>,
}

impl IrcacheRenderState {
    /// Tiny placeholder buffers for frames without ray tracing: the
    /// lighting pass declares the cache's bindings, but only reads them in
    /// the irradiance cache view, which needs ray tracing. (kajiya prepares
    /// the real cache even without ray tracing.)
    pub fn dummy(rg: &mut RenderGraph) -> Self {
        let mut buf = || rg.create(BufferDesc::new_gpu_only(16 * 3, BufferUsage::STORAGE));
        Self {
            ircache_meta_buf: buf(),
            ircache_grid_meta_buf: buf(),
            ircache_grid_meta_buf2: buf(),
            ircache_entry_cell_buf: buf(),
            ircache_spatial_buf: buf(),
            ircache_irradiance_buf: buf(),
            ircache_aux_buf: buf(),
            ircache_life_buf: buf(),
            ircache_pool_buf: buf(),
            ircache_entry_indirection_buf: buf(),
            ircache_reposition_proposal_buf: buf(),
            ircache_reposition_proposal_count_buf: buf(),
            pending_irradiance_sum: false,
        }
    }

    /// Resets the new entries, then traces their accessibility, validates
    /// the old samples and traces new ones.
    pub fn trace_irradiance(
        &mut self,
        rg: &mut RenderGraph,
        sky_cube: &Handle<Image>,
        bindless_descriptor_set: DescriptorSet,
        tlas: &Handle<RayTracingAcceleration>,
        wrc: &WrcRenderState,
    ) -> IrcacheIrradiancePendingSummation {
        let mut indirect_args_buf = rg.create(BufferDesc::new_gpu_only(
            (size_of::<u32>() * 4) * 4,
            BufferUsage::DEVICE_ADDRESS | BufferUsage::INDIRECT,
        ));
        SimpleRenderPass::new_compute(
            rg.add_pass("_ircache dispatch args"),
            "ircache::prepare_trace_dispatch_args::prepare_trace_dispatch_args_cs",
        )
        // kajiya declares a read, but the shader stores the frozen
        // allocation count, which the next passes read.
        .write(&mut self.ircache_meta_buf)
        .write(&mut indirect_args_buf)
        .dispatch([1, 1, 1]);

        SimpleRenderPass::new_compute(
            rg.add_pass("ircache reset"),
            "ircache::reset_entry::reset_entry_cs",
        )
        .read(&self.ircache_life_buf)
        .read(&self.ircache_meta_buf)
        .read(&self.ircache_irradiance_buf)
        .write(&mut self.ircache_aux_buf)
        .read(&self.ircache_entry_indirection_buf)
        .dispatch_indirect(&indirect_args_buf, 16 * 2);

        SimpleRenderPass::new_rt(
            rg.add_pass("ircache trace access"),
            "ircache::trace_accessibility::trace_accessibility_rgen",
            [
                // Twice: shadow rays use miss index 1.
                ShaderSource::new("rt::shadow::shadow_rmiss"),
                ShaderSource::new("rt::shadow::shadow_rmiss"),
            ],
            std::iter::empty(),
        )
        .read(&self.ircache_spatial_buf)
        .read(&self.ircache_life_buf)
        .write_no_sync(&mut self.ircache_reposition_proposal_buf)
        // Only read, but `write_no_sync` lets it overlap with the next
        // pass, which does not modify anything this one reads.
        .write_no_sync(&mut self.ircache_meta_buf)
        .write_no_sync(&mut self.ircache_aux_buf)
        .read(&self.ircache_entry_indirection_buf)
        .trace_rays_indirect(tlas, &indirect_args_buf, 16);

        SimpleRenderPass::new_rt(
            rg.add_pass("ircache validate"),
            "ircache::ircache_validate::ircache_validate_rgen",
            gbuffer_and_shadow_miss(),
            gbuffer_hit(),
        )
        .read(&self.ircache_spatial_buf)
        .read(sky_cube)
        .write_no_sync(&mut self.ircache_grid_meta_buf)
        .read(&self.ircache_life_buf)
        .write_no_sync(&mut self.ircache_reposition_proposal_buf)
        .write_no_sync(&mut self.ircache_reposition_proposal_count_buf)
        .bind(wrc)
        .write_no_sync(&mut self.ircache_meta_buf)
        .write_no_sync(&mut self.ircache_aux_buf)
        .write_no_sync(&mut self.ircache_pool_buf)
        .read(&self.ircache_entry_indirection_buf)
        .write_no_sync(&mut self.ircache_entry_cell_buf)
        .raw_descriptor_set(1, bindless_descriptor_set)
        // kajiya traces a fixed count ("indirect seems rather broken on
        // AMD"); the shader exits early past the live entries.
        .trace_rays(
            tlas,
            [
                (MAX_ENTRIES as u32) * IRCACHE_VALIDATION_SAMPLES_PER_FRAME,
                1,
                1,
            ],
        );

        SimpleRenderPass::new_rt(
            rg.add_pass("ircache trace"),
            "ircache::trace_irradiance::trace_irradiance_rgen",
            gbuffer_and_shadow_miss(),
            gbuffer_hit(),
        )
        .read(&self.ircache_spatial_buf)
        .read(sky_cube)
        .write_no_sync(&mut self.ircache_grid_meta_buf)
        .read(&self.ircache_life_buf)
        .write_no_sync(&mut self.ircache_reposition_proposal_buf)
        .write_no_sync(&mut self.ircache_reposition_proposal_count_buf)
        .bind(wrc)
        .write_no_sync(&mut self.ircache_meta_buf)
        .write_no_sync(&mut self.ircache_aux_buf)
        .write_no_sync(&mut self.ircache_pool_buf)
        .read(&self.ircache_entry_indirection_buf)
        .write_no_sync(&mut self.ircache_entry_cell_buf)
        .raw_descriptor_set(1, bindless_descriptor_set)
        .trace_rays(
            tlas,
            [(MAX_ENTRIES as u32) * IRCACHE_SAMPLES_PER_FRAME, 1, 1],
        );

        self.pending_irradiance_sum = true;

        IrcacheIrradiancePendingSummation { indirect_args_buf }
    }

    /// Sums the traced radiance up into the SH the lookups read. Split
    /// from the tracing (as kajiya) so other work can hide the traces'
    /// latency.
    pub fn sum_up_irradiance_for_sampling(
        &mut self,
        rg: &mut RenderGraph,
        pending: IrcacheIrradiancePendingSummation,
    ) {
        assert!(self.pending_irradiance_sum);

        SimpleRenderPass::new_compute(
            rg.add_pass("ircache sum"),
            "ircache::sum_up_irradiance::sum_up_irradiance_cs",
        )
        .read(&self.ircache_life_buf)
        .write(&mut self.ircache_meta_buf)
        .write(&mut self.ircache_irradiance_buf)
        .write(&mut self.ircache_aux_buf)
        .read(&self.ircache_entry_indirection_buf)
        .dispatch_indirect(&pending.indirect_args_buf, 16 * 2);

        self.pending_irradiance_sum = false;
    }
}
