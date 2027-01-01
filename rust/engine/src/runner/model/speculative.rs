//! Optional speculative-decoding capability for serving (W16 MTP integration).
//!
//! Kept separate from `CausalModel` so non-speculative models (SimpleMLP,
//! Qwen2) need no changes. `ModelRunner` uses it only when configured via
//! `RunnerBuilder::with_speculative`. Sessions are opaque handles; the concrete
//! model downcasts them at its own boundary, keeping dynamic typing confined
//! to the capability impl instead of spreading through the generic runner.

use std::any::Any;
use std::sync::Arc;

use cutile::tensor::Tensor;
use futures::future::BoxFuture;

use super::ModelError;
use crate::runner::kv_pool::{KVContext, KVPool};

/// Opaque per-request speculative session owned by the Runner between rounds.
pub struct SpeculativeSessionHandle(Box<dyn Any + Send>);

impl SpeculativeSessionHandle {
    pub fn new<T: Send + 'static>(session: T) -> Self {
        Self(Box::new(session))
    }

    pub fn downcast_mut<T: Send + 'static>(&mut self) -> Option<&mut T> {
        self.0.downcast_mut()
    }
}

/// One request in a stepwise speculative call. `budget` is the remaining output
/// budget; `hidden_slot` addresses the runner-owned MTP hidden buffer.
pub struct SpeculativeStepRequest<'a, P: KVPool> {
    pub kv: &'a mut KVContext<P>,
    pub session: &'a mut SpeculativeSessionHandle,
    pub history: &'a mut Vec<u32>,
    pub budget: usize,
    pub hidden_slot: usize,
}

/// Per-request result of one stepwise call. Emitted tokens are already appended
/// to `history`; the Runner records them without pushing again.
#[derive(Debug, Clone)]
pub struct SpeculativeStepOutput {
    pub emitted: Vec<u32>,
    pub finished_by_eos: bool,
    pub continues: bool,
}

/// Stepwise speculative decoding over a pooled KV context.
///
/// Contract between calls (per request):
/// - prefill step: idle context with an uncached suffix; afterwards
///   `history.len() == kv.ready_len() + 1` and the session is decode-ready.
/// - decode round: decode-ready context; one draft/verify/accept round.
/// - stopped requests (EOS/budget) keep a deferred MTP extend on the session;
///   a later prefill step on the same session flushes it (multi-turn).
pub trait SpeculativeModel<P: KVPool>: Send + Sync {
    /// Hidden dimension of the runner-owned `[rows, hidden_size]` MTP buffer.
    fn hidden_size(&self) -> usize;

    /// Allocate the runner-owned `[rows, hidden_size]` MTP hidden buffer.
    fn alloc_hidden_buffer(
        self: Arc<Self>,
        rows: usize,
    ) -> BoxFuture<'static, Result<Tensor<P::Element>, ModelError>>;

    /// Allocate a per-request session sized for `draft_steps + 1` verify width.
    fn new_session(
        self: Arc<Self>,
        max_seq_len: usize,
        draft_steps: usize,
    ) -> BoxFuture<'static, Result<SpeculativeSessionHandle, ModelError>>;

    /// Packed prefill + first token + MTP initialization for uncached requests.
    fn prefill_step<'a>(
        &'a self,
        requests: Vec<SpeculativeStepRequest<'a, P>>,
        hidden_buf: &'a Tensor<P::Element>,
        draft_steps: usize,
    ) -> BoxFuture<'a, Result<Vec<SpeculativeStepOutput>, ModelError>>;

    /// One draft -> verify -> accept round for decode-ready requests.
    fn decode_round<'a>(
        &'a self,
        requests: Vec<SpeculativeStepRequest<'a, P>>,
        hidden_buf: &'a Tensor<P::Element>,
        draft_steps: usize,
    ) -> BoxFuture<'a, Result<Vec<SpeculativeStepOutput>, ModelError>>;
}
