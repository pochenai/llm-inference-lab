//! Prefill/Decode disaggregation lifecycle: roles, fixed-pair coordination,
//! asynchronous export/transfer/import events, and D-side token emission.

mod decode;
mod prefill;
mod qwen3_5_adapter;
pub mod tcp;

#[cfg(test)]
mod tests;

use std::{future::Future, sync::Arc};

use crate::{
    error::EngineError,
    runner::{
        kv_pool::{KVContext, KVPool},
        model::CausalModel,
        transfer::{LocalRegions, ReceiveDescriptor, TransferId, TransferManifest},
    },
    scheduler::CacheNamespace,
    types::{RequestId, SamplingConfig},
};

pub use crate::scheduler::WorkerRole;
pub use decode::{DecodeRunner, DecodeRunnerConfig};
pub use prefill::{PrefillRunner, PrefillRunnerConfig};
pub use qwen3_5_adapter::Qwen3_5ShardTransferAdapter;
pub use tcp::{
    PdPeerInfo, TcpDecodeChannels, TcpDecodeServer, TcpPdForwarder, TcpPrefillChannels,
    TcpPrefillServer,
};

/// Control messages sent from a Prefill Runner to its paired Decode Runner.
#[derive(Debug)]
pub enum PdControlToDecode {
    HandoffOffer {
        request_id: RequestId,
        transfer: TransferId,
        namespace: CacheNamespace,
        manifest: TransferManifest,
        prompt_tokens: Vec<u32>,
        first_token: u32,
        sampling: SamplingConfig,
    },
    HandoffAbort {
        transfer: TransferId,
        reason: String,
    },
}

/// Control replies sent from a Decode Runner back to its paired Prefill Runner.
#[derive(Debug)]
pub enum PdControlToPrefill {
    HandoffAccepted {
        transfer: TransferId,
        descriptor: ReceiveDescriptor,
    },
    HandoffRejected {
        transfer: TransferId,
        error: EngineError,
    },
}

/// Observable lifecycle milestones for diagnostics and deterministic concurrency tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PdPhaseEvent {
    PrefillGpuDone {
        request_id: RequestId,
        transfer: TransferId,
        first_token: u32,
    },
    ExportSubmitted {
        request_id: RequestId,
        transfer: TransferId,
    },
    SourceDrained {
        request_id: RequestId,
        transfer: TransferId,
    },
    DecodeImportReady {
        request_id: RequestId,
        transfer: TransferId,
    },
}

/// Model/pool-specific state export and import adapter used by `PrefillRunner`
/// and `DecodeRunner`. Keeps serialization details out of `KVPool` and `TransferBackend`.
pub trait StateTransferAdapter<M: CausalModel<P>, P: KVPool>: Send + Sync + 'static {
    /// Export a committed `KVContext` into owned host buffers + a transfer manifest.
    /// Ownership of `context` moves into the returned `LocalRegions` lease so source
    /// pool slots stay reserved until `TransferEvent::SourceDrained`.
    fn export_state(
        &self,
        model: Arc<M>,
        context: KVContext<P>,
        transfer: TransferId,
        namespace: CacheNamespace,
    ) -> impl Future<Output = Result<(TransferManifest, LocalRegions, Vec<u32>), EngineError>> + Send;

    /// Validate manifest schema/layout and allocate destination host receive regions.
    fn allocate_receive_regions(
        &self,
        model: &M,
        manifest: &TransferManifest,
        prompt_len: usize,
    ) -> Result<LocalRegions, EngineError>;

    /// Restore received host buffers into a fresh destination-owned `KVContext` and
    /// establish GPU visibility before returning.
    fn install_received(
        &self,
        model: Arc<M>,
        pool: Arc<P>,
        manifest: TransferManifest,
        regions: LocalRegions,
        prompt_tokens: Vec<u32>,
        namespace: CacheNamespace,
    ) -> impl Future<Output = Result<KVContext<P>, EngineError>> + Send;
}

pub(super) fn validate_greedy_sampling(sampling: &SamplingConfig) -> Result<(), EngineError> {
    if sampling.do_sample == Some(true)
        || sampling.temperature.is_some()
        || sampling.top_k.is_some()
        || sampling.top_p.is_some()
    {
        return Err(EngineError::InvalidInput(
            "only pure greedy generation is supported".into(),
        ));
    }
    Ok(())
}

pub(super) fn is_eos_token(
    sampling: &SamplingConfig,
    token: u32,
    default_eos: impl FnOnce(u32) -> bool,
) -> bool {
    match &sampling.eos_token_id {
        Some(crate::runner::loader::EosTokenId::One(id)) => token == *id,
        Some(crate::runner::loader::EosTokenId::Many(ids)) => ids.contains(&token),
        None => default_eos(token),
    }
}
