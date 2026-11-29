use kajiya_backend::BackendError;

/// Errors of the render graph and the renderer.
#[derive(Debug, thiserror::Error)]
pub enum RenderGraphError {
    #[error(transparent)]
    Backend(#[from] BackendError),

    #[error("temporal resource {0:?} was already taken this frame")]
    TemporalResourceTaken(String),

    #[error("temporal resource {key:?} is a {actual}, but a {requested} was requested")]
    TemporalResourceKindMismatch {
        key: String,
        requested: &'static str,
        actual: &'static str,
    },

    #[error("the render graph presents to target {index}, but only {count} targets were given")]
    MissingPresentTarget { index: usize, count: usize },

    #[error("pass {pass:?} failed: {source}")]
    PassFailed {
        pass: String,
        #[source]
        source: Box<RenderGraphError>,
    },

    #[error("draw_frame was called without a prepared render graph")]
    NoPreparedGraph,

    #[error("prepare_frame was called again before the prepared graph was drawn")]
    FrameAlreadyPrepared,
}

impl RenderGraphError {
    /// The swapchain changed (resize, minimize) and must be recreated; the
    /// frame should be prepared again afterwards.
    pub fn is_swapchain_out_of_date(&self) -> bool {
        matches!(self, Self::Backend(BackendError::SwapchainOutOfDate))
    }
}
