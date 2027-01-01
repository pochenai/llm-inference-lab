//! Prefill-role Runner: stateless prompt prefill + asynchronous state export.
//!
//! Never holds domain admission or blocks its event loop across network waits:
//! while request A waits for D or `TransferBackend`, capacity-admitted request B
//! completes GPU prefill on the compute stream.

use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};

use cuda_async::scheduling_policies::SchedulingPolicy;
use futures::{
    future::BoxFuture,
    stream::{FuturesUnordered, StreamExt},
    FutureExt,
};
use tokenizers::Encoding;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::{
    validate_greedy_sampling, PdControlToDecode, PdControlToPrefill, PdPhaseEvent,
    StateTransferAdapter, WorkerRole,
};
use crate::{
    error::EngineError,
    runner::{
        kv_pool::{KVContext, KVPool, KVPoolError},
        model::{CausalModel, ModelInput},
        transfer::{
            LocalRegions, ReceiveDescriptor, TransferBackend, TransferId, TransferManifest,
            TransferRole, TransferRuntime, TransferRuntimeConfig,
        },
    },
    scheduler::CacheNamespace,
    types::{LLMResponse, RequestId, RunnerCommand, RunnerReply, SamplingConfig, SessionRequest},
};

#[derive(Clone, Debug)]
pub struct PrefillRunnerConfig {
    pub namespace: CacheNamespace,
    /// Maximum requests simultaneously in prefill/export/handoff/transfer on P,
    /// tracked separately from `transfer_config.max_active_transfers`.
    pub max_pending_exports: usize,
    pub transfer_config: TransferRuntimeConfig,
}

impl Default for PrefillRunnerConfig {
    fn default() -> Self {
        Self {
            namespace: CacheNamespace(0),
            max_pending_exports: 4,
            transfer_config: TransferRuntimeConfig::default(),
        }
    }
}

struct PrefillOutcome<P: KVPool> {
    request_id: RequestId,
    sampling: SamplingConfig,
    result: Result<(KVContext<P>, u32), EngineError>,
}

struct ExportOutcome {
    request_id: RequestId,
    transfer: TransferId,
    sampling: SamplingConfig,
    first_token: u32,
    result: Result<(TransferManifest, LocalRegions, Vec<u32>), EngineError>,
}

struct PendingOffer {
    request_id: RequestId,
    manifest: TransferManifest,
    regions: LocalRegions,
}

struct ReadySubmission {
    request_id: RequestId,
    manifest: TransferManifest,
    regions: LocalRegions,
    descriptor: ReceiveDescriptor,
}

pub struct PrefillRunner<M, P, A, B>
where
    P: KVPool + 'static,
    M: CausalModel<P> + 'static,
    A: StateTransferAdapter<M, P>,
    B: TransferBackend + 'static,
{
    model: Arc<M>,
    pool: Arc<P>,
    policy: Arc<dyn SchedulingPolicy>,
    adapter: Arc<A>,
    transfer_rt: TransferRuntime<B>,
    config: PrefillRunnerConfig,
    commands: mpsc::UnboundedReceiver<RunnerCommand>,
    replies: mpsc::UnboundedSender<RunnerReply>,
    control_tx: mpsc::UnboundedSender<PdControlToDecode>,
    control_rx: mpsc::UnboundedReceiver<PdControlToPrefill>,
    phase_tx: Option<mpsc::UnboundedSender<PdPhaseEvent>>,
}

impl<M, P, A, B> PrefillRunner<M, P, A, B>
where
    P: KVPool + 'static,
    M: CausalModel<P> + 'static,
    A: StateTransferAdapter<M, P>,
    B: TransferBackend + 'static,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: Arc<M>,
        pool: Arc<P>,
        policy: Arc<dyn SchedulingPolicy>,
        adapter: Arc<A>,
        backend: B,
        config: PrefillRunnerConfig,
        commands: mpsc::UnboundedReceiver<RunnerCommand>,
        replies: mpsc::UnboundedSender<RunnerReply>,
        control_tx: mpsc::UnboundedSender<PdControlToDecode>,
        control_rx: mpsc::UnboundedReceiver<PdControlToPrefill>,
    ) -> Result<Self, EngineError> {
        if config.max_pending_exports == 0 {
            return Err(EngineError::InvalidInput(
                "max_pending_exports must be positive".into(),
            ));
        }
        let transfer_rt = TransferRuntime::new(backend, config.transfer_config)
            .map_err(|e| EngineError::InvalidInput(e.to_string()))?;
        Ok(Self {
            model,
            pool,
            policy,
            adapter,
            transfer_rt,
            config,
            commands,
            replies,
            control_tx,
            control_rx,
            phase_tx: None,
        })
    }

    pub fn with_phase_observer(mut self, tx: mpsc::UnboundedSender<PdPhaseEvent>) -> Self {
        self.phase_tx = Some(tx);
        self
    }

    pub fn role(&self) -> WorkerRole {
        WorkerRole::Prefill
    }

    fn emit_phase(&self, event: PdPhaseEvent) {
        if let Some(tx) = &self.phase_tx {
            let _ = tx.send(event);
        }
    }

    fn fail_client(&self, request_id: RequestId, error: EngineError) {
        let _ = self.replies.send(RunnerReply::Finished {
            request_id,
            generated_tokens: 0,
            result: Err(error),
        });
    }

    fn handle_command(
        &self,
        command: RunnerCommand,
        waiting: &mut VecDeque<SessionRequest<Encoding>>,
    ) {
        match command {
            RunnerCommand::Execute(batch) => {
                for request in batch {
                    let request_id = request.assigned_request_id();
                    if request.session_id.is_some() {
                        self.fail_client(
                            request_id,
                            EngineError::InvalidInput(
                                "Prefill role accepts stateless requests only".into(),
                            ),
                        );
                        continue;
                    }
                    let sampling = request.sampling.clone().unwrap_or_default();
                    if let Err(err) = validate_greedy_sampling(&sampling) {
                        self.fail_client(request_id, err);
                        continue;
                    }
                    match self.model.tokenizer().encode(request.input.as_str(), true) {
                        Ok(encoding) => {
                            if encoding.is_empty() {
                                self.fail_client(
                                    request_id,
                                    EngineError::InvalidInput("prompt must not be empty".into()),
                                );
                                continue;
                            }
                            if let Err(err) = self.model.validate_input(encoding.get_ids()) {
                                self.fail_client(request_id, err.into());
                                continue;
                            }
                            if encoding.len() > self.pool.max_seq_len() {
                                self.fail_client(
                                    request_id,
                                    EngineError::InvalidInput(
                                        "prompt exceeds KV context capacity".into(),
                                    ),
                                );
                                continue;
                            }
                            // Zero-output requests skip PD handoff entirely.
                            if sampling.max_new_tokens == Some(0) {
                                let _ = self.replies.send(RunnerReply::Delta(LLMResponse {
                                    request_id,
                                    output: String::new(),
                                }));
                                let _ = self.replies.send(RunnerReply::Finished {
                                    request_id,
                                    generated_tokens: 0,
                                    result: Ok(()),
                                });
                                continue;
                            }
                            let mut encoded =
                                SessionRequest::new(None, encoding).with_request_id(request_id);
                            encoded.sampling = Some(sampling);
                            waiting.push_back(encoded);
                        }
                        Err(err) => {
                            self.fail_client(request_id, EngineError::InvalidInput(err.to_string()))
                        }
                    }
                }
            }
            RunnerCommand::CancelRequest { request_id } => {
                if let Some(pos) = waiting
                    .iter()
                    .position(|req| req.assigned_request_id() == request_id)
                {
                    let _ = waiting.remove(pos);
                    self.fail_client(request_id, EngineError::Cancelled);
                }
            }
            RunnerCommand::OpenSession { reply, .. }
            | RunnerCommand::CloseSession { reply, .. } => {
                let _ = reply.send(Err(EngineError::InvalidInput(
                    "Prefill role does not own persistent sessions".into(),
                )));
            }
        }
    }

    pub async fn run(mut self, cancel: CancellationToken) {
        let mut waiting = VecDeque::<SessionRequest<Encoding>>::new();
        let mut prefill_job: Option<BoxFuture<'static, PrefillOutcome<P>>> = None;
        let mut export_jobs = FuturesUnordered::<BoxFuture<'static, ExportOutcome>>::new();
        let mut awaiting_accept = HashMap::<TransferId, PendingOffer>::new();
        let mut ready_to_submit = VecDeque::<ReadySubmission>::new();
        let mut in_flight = HashMap::<TransferId, RequestId>::new();
        let mut abort_notify_client = std::collections::HashSet::<TransferId>::new();
        let mut next_transfer_id = 1u64;
        let mut commands_open = true;
        let mut control_open = true;

        loop {
            if !control_open {
                while let Some(req) = waiting.pop_front() {
                    self.fail_client(req.assigned_request_id(), EngineError::ChannelClosed);
                }
            }

            // 1. Pump ready-to-submit transfers whenever active transfer capacity allows.
            while self.transfer_rt.metrics().active_sources
                < self.config.transfer_config.max_active_transfers
            {
                let Some(next) = ready_to_submit.pop_front() else {
                    break;
                };
                let transfer = next.manifest.transfer;
                let request_id = next.request_id;
                match self
                    .transfer_rt
                    .submit_export(next.manifest, next.regions, &next.descriptor)
                {
                    Ok(()) => {
                        in_flight.insert(transfer, request_id);
                        self.emit_phase(PdPhaseEvent::ExportSubmitted {
                            request_id,
                            transfer,
                        });
                    }
                    Err(err) => {
                        if self
                            .control_tx
                            .send(PdControlToDecode::HandoffAbort {
                                transfer,
                                reason: err.to_string(),
                            })
                            .is_err()
                        {
                            self.fail_client(request_id, EngineError::Internal(err.to_string()));
                        }
                    }
                }
            }

            // 2. Admit next waiting request for GPU prefill if compute & pending export budget allow.
            let pending_exports = usize::from(prefill_job.is_some())
                + export_jobs.len()
                + awaiting_accept.len()
                + ready_to_submit.len()
                + in_flight.len();
            if prefill_job.is_none() && pending_exports < self.config.max_pending_exports {
                let mut tried = 0;
                let count = waiting.len();
                while tried < count {
                    tried += 1;
                    let req = waiting.pop_front().unwrap();
                    let prompt_len = req.input.len();
                    if !self.pool.can_append(prompt_len, 1) {
                        if pending_exports == 0 {
                            self.fail_client(
                                req.assigned_request_id(),
                                KVPoolError::CapacityExhausted(
                                    "insufficient prefill KV capacity".into(),
                                )
                                .into(),
                            );
                        } else {
                            waiting.push_back(req);
                        }
                        continue;
                    }
                    let kv = match KVContext::new(self.pool.clone()) {
                        Ok(kv) => kv,
                        Err(err) => {
                            self.fail_client(req.assigned_request_id(), err.into());
                            continue;
                        }
                    };
                    let request_id = req.assigned_request_id();
                    let sampling = req.sampling.unwrap_or_default();
                    let prompt_ids = req.input.get_ids().to_vec();
                    let model = self.model.clone();
                    let policy = self.policy.clone();
                    prefill_job = Some(
                        async move {
                            let mut kv = kv;
                            let out = model
                                .next_tokens(
                                    &mut [ModelInput {
                                        token_ids: prompt_ids.as_slice().into(),
                                        kv: &mut kv,
                                    }],
                                    policy,
                                )
                                .await
                                .remove(0);
                            let result = out.map(|tok| (kv, tok)).map_err(EngineError::from);
                            PrefillOutcome {
                                request_id,
                                sampling,
                                result,
                            }
                        }
                        .boxed(),
                    );
                    break;
                }
            }

            let idle = prefill_job.is_none()
                && export_jobs.is_empty()
                && awaiting_accept.is_empty()
                && ready_to_submit.is_empty()
                && in_flight.is_empty()
                && waiting.is_empty();
            if idle && !commands_open {
                break;
            }

            tokio::select! {
                _ = cancel.cancelled() => {
                    for (transfer, _) in in_flight.drain() {
                        self.transfer_rt.abort(transfer, TransferRole::Source);
                        let _ = self.control_tx.send(PdControlToDecode::HandoffAbort {
                            transfer,
                            reason: "prefill runner cancelled".into(),
                        });
                    }
                    break;
                }
                cmd = self.commands.recv(), if commands_open => {
                    match cmd {
                        Some(cmd) => self.handle_command(cmd, &mut waiting),
                        None => commands_open = false,
                    }
                }
                outcome = async { prefill_job.as_mut().unwrap().await }, if prefill_job.is_some() => {
                    prefill_job = None;
                    match outcome.result {
                        Ok((kv, first_token)) => {
                            let transfer = TransferId(next_transfer_id);
                            next_transfer_id += 1;
                            self.emit_phase(PdPhaseEvent::PrefillGpuDone {
                                request_id: outcome.request_id,
                                transfer,
                                first_token,
                            });
                            let adapter = self.adapter.clone();
                            let model = self.model.clone();
                            let namespace = self.config.namespace;
                            let request_id = outcome.request_id;
                            let sampling = outcome.sampling;
                            export_jobs.push(
                                async move {
                                    let result = adapter
                                        .export_state(model, kv, transfer, namespace)
                                        .await;
                                    ExportOutcome {
                                        request_id,
                                        transfer,
                                        sampling,
                                        first_token,
                                        result,
                                    }
                                }
                                .boxed(),
                            );
                        }
                        Err(err) => self.fail_client(outcome.request_id, err),
                    }
                }
                Some(exported) = export_jobs.next(), if !export_jobs.is_empty() => {
                    match exported.result {
                        Ok((manifest, regions, prompt_tokens)) => {
                            let offer = PdControlToDecode::HandoffOffer {
                                request_id: exported.request_id,
                                transfer: exported.transfer,
                                namespace: self.config.namespace,
                                manifest: manifest.clone(),
                                prompt_tokens,
                                first_token: exported.first_token,
                                sampling: exported.sampling,
                            };
                            if self.control_tx.send(offer).is_err() {
                                self.fail_client(exported.request_id, EngineError::ChannelClosed);
                            } else {
                                awaiting_accept.insert(
                                    exported.transfer,
                                    PendingOffer {
                                        request_id: exported.request_id,
                                        manifest,
                                        regions,
                                    },
                                );
                            }
                        }
                        Err(err) => self.fail_client(exported.request_id, err),
                    }
                }
                ctrl = self.control_rx.recv(), if control_open => {
                    match ctrl {
                        Some(PdControlToPrefill::HandoffAccepted { transfer, descriptor }) => {
                            if let Some(pending) = awaiting_accept.remove(&transfer) {
                                ready_to_submit.push_back(ReadySubmission {
                                    request_id: pending.request_id,
                                    manifest: pending.manifest,
                                    regions: pending.regions,
                                    descriptor,
                                });
                            }
                        }
                        Some(PdControlToPrefill::HandoffRejected { transfer, error }) => {
                            if let Some(pending) = awaiting_accept.remove(&transfer) {
                                drop(pending.regions);
                                self.fail_client(pending.request_id, error);
                            }
                        }
                        None => {
                            control_open = false;
                            while let Some(req) = waiting.pop_front() {
                                self.fail_client(
                                    req.assigned_request_id(),
                                    EngineError::ChannelClosed,
                                );
                            }
                            for (_, pending) in awaiting_accept.drain() {
                                drop(pending.regions);
                                self.fail_client(pending.request_id, EngineError::ChannelClosed);
                            }
                            for ready in ready_to_submit.drain(..) {
                                drop(ready.regions);
                                self.fail_client(ready.request_id, EngineError::ChannelClosed);
                            }
                            for &transfer in in_flight.keys() {
                                self.transfer_rt.abort(transfer, TransferRole::Source);
                                abort_notify_client.insert(transfer);
                            }
                        }
                    }
                }
                Some(event) = self.transfer_rt.events_mut().recv() => {
                    self.transfer_rt.on_backend_event(event);
                    let completed: Vec<(TransferId, RequestId, Result<(), EngineError>)> = in_flight
                        .iter()
                        .filter_map(|(&transfer, &request_id)| {
                            self.transfer_rt
                                .take_terminal(transfer, TransferRole::Source)
                                .map(|res| {
                                    (
                                        transfer,
                                        request_id,
                                        res.map_err(|e| EngineError::Internal(e.to_string())),
                                    )
                                })
                        })
                        .collect();
                    for (transfer, request_id, res) in completed {
                        in_flight.remove(&transfer);
                        let peer_disconnected = abort_notify_client.remove(&transfer);
                        match res {
                            Ok(()) => {
                                self.emit_phase(PdPhaseEvent::SourceDrained {
                                    request_id,
                                    transfer,
                                });
                            }
                            Err(err) => {
                                if peer_disconnected
                                    || self
                                        .control_tx
                                        .send(PdControlToDecode::HandoffAbort {
                                            transfer,
                                            reason: err.to_string(),
                                        })
                                        .is_err()
                                {
                                    self.fail_client(request_id, err);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
