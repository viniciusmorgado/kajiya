//! Errors of the world renderer.

use kajiya_backend::BackendError;
use kajiya_rg::RenderGraphError;

#[derive(Debug, thiserror::Error)]
pub enum RendererError {
    #[error(transparent)]
    RenderGraph(#[from] RenderGraphError),

    #[error(transparent)]
    Backend(#[from] BackendError),

    #[error("invalid mesh: {0}")]
    InvalidMesh(String),

    #[error("invalid image: {0}")]
    InvalidImage(String),

    #[error("{what} capacity exceeded: {needed} needed, {capacity} available")]
    CapacityExceeded {
        what: &'static str,
        needed: usize,
        capacity: usize,
    },

    #[error("the {0} handle is stale or does not belong to this renderer")]
    InvalidHandle(&'static str),
}
