//! Pipelines keyed by their description, created on first use from the
//! device's shader library.
//!
//! Simplified from kajiya's `kajiya-backend` pipeline cache (Embark Studios,
//! MIT OR Apache-2.0): shaders are compiled offline, so there is no
//! asynchronous compilation and no hot reload; a pipeline is created the
//! first time a compiled graph needs it and kept until [`PipelineCache::clear`].

use kajiya_backend::{
    BackendError, ComputePipeline, ComputePipelineDesc, DescriptorBinding, DescriptorSetLayoutOpts,
    DescriptorSetOpts, Device, RasterPipeline, RasterPipelineDesc, RayTracingPipeline,
    RayTracingPipelineDesc, ShaderLibrary, ShaderSource,
};
use std::collections::HashMap;
use std::sync::Arc;

/// A descriptor set whose layout is fixed by the engine rather than
/// reflected from each shader (the frame constants set 2, the bindless set
/// 1). Pipelines that use the set get exactly this layout, so one
/// long-lived descriptor set can be bound to all of them.
#[derive(Clone, Debug)]
pub struct PredefinedDescriptorSet {
    pub bindings: Vec<DescriptorBinding>,
    /// The set is updated after being bound (bindless).
    pub update_after_bind: bool,
}

pub struct PipelineCache {
    device: Arc<Device>,
    compute: HashMap<ComputePipelineDesc, Arc<ComputePipeline>>,
    raster: HashMap<RasterPipelineDesc, Arc<RasterPipeline>>,
    ray_tracing: HashMap<RayTracingPipelineDesc, Arc<RayTracingPipeline>>,
}

impl PipelineCache {
    pub fn new(device: &Arc<Device>) -> Self {
        Self {
            device: device.clone(),
            compute: HashMap::new(),
            raster: HashMap::new(),
            ray_tracing: HashMap::new(),
        }
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    pub fn get_or_create_compute(
        &mut self,
        desc: &ComputePipelineDesc,
    ) -> Result<Arc<ComputePipeline>, BackendError> {
        if let Some(pipeline) = self.compute.get(desc) {
            return Ok(pipeline.clone());
        }
        let pipeline = Arc::new(self.device.create_compute_pipeline(desc)?);
        self.compute.insert(desc.clone(), pipeline.clone());
        Ok(pipeline)
    }

    pub fn get_or_create_raster(
        &mut self,
        desc: &RasterPipelineDesc,
    ) -> Result<Arc<RasterPipeline>, BackendError> {
        if let Some(pipeline) = self.raster.get(desc) {
            return Ok(pipeline.clone());
        }
        let pipeline = Arc::new(self.device.create_raster_pipeline(desc)?);
        self.raster.insert(desc.clone(), pipeline.clone());
        Ok(pipeline)
    }

    pub fn get_or_create_ray_tracing(
        &mut self,
        desc: &RayTracingPipelineDesc,
    ) -> Result<Arc<RayTracingPipeline>, BackendError> {
        if let Some(pipeline) = self.ray_tracing.get(desc) {
            return Ok(pipeline.clone());
        }
        let pipeline = Arc::new(self.device.create_ray_tracing_pipeline(desc)?);
        self.ray_tracing.insert(desc.clone(), pipeline.clone());
        Ok(pipeline)
    }

    /// Number of cached pipelines of every kind.
    pub fn len(&self) -> usize {
        self.compute.len() + self.raster.len() + self.ray_tracing.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drops every cached pipeline (destruction is deferred until the GPU
    /// is done with them).
    pub fn clear(&mut self) {
        self.compute.clear();
        self.raster.clear();
        self.ray_tracing.clear();
    }
}

/// Gives every set in `predefined` that one of `sources` declares its fixed
/// layout. Sets the shaders do not use are left alone, so pipelines do not
/// grow empty set layouts.
pub(crate) fn apply_predefined_sets<'a>(
    opts: &mut DescriptorSetOpts,
    sources: impl IntoIterator<Item = &'a ShaderSource>,
    library: &ShaderLibrary,
    predefined: &HashMap<u32, PredefinedDescriptorSet>,
) {
    let modules: Vec<_> = sources
        .into_iter()
        .filter_map(|s| library.get(&s.entry))
        .collect();
    for (&set_index, set) in predefined {
        let used = modules.iter().any(|m| m.set(set_index).is_some());
        if !used {
            continue;
        }
        let slot = opts
            .iter()
            .position(|o| matches!(o, Some((i, _)) if *i == set_index))
            .or_else(|| opts.iter().position(Option::is_none))
            .expect("no free descriptor set option slot");
        opts[slot] = Some((
            set_index,
            DescriptorSetLayoutOpts {
                replace: Some(set.bindings.clone()),
                update_after_bind: set.update_after_bind,
            },
        ));
    }
}
