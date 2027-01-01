//! Decode-role Runner: destination reservation, state import with GPU visibility,
//! exact once-only emission of P's first prediction, and streaming decode.

use std::{collections::HashMap, sync::Arc};

use cuda_async::scheduling_policies::SchedulingPolicy;
use futures::{
    future::BoxFuture,
    stream::{FuturesUnordered, StreamExt},
    FutureExt,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::{
    is_eos_token, validate_greedy_sampling, PdControlToDecode, PdControlToPrefill, PdPhaseEvent,
    StateTransferAdapter, WorkerRole,
};
use crate::{
    error::EngineError,
    runner::{
        kv_pool::{KVContext, KVPool, KVPoolError},
        model::{CausalModel, ModelError, ModelInput},
        transfer::{
            TransferBackend, TransferId, TransferPhase, TransferRole, TransferRuntime,
            TransferRuntimeConfig,
        },
    },
    scheduler::CacheNamespace,
    types::{LLMResponse, RequestId, RunnerCommand, RunnerReply, SamplingConfig},
};

type Decoder<'a> = tokenizers::DecodeStream<
    'a,
    tokenizers::ModelWrapper,
    tokenizers::NormalizerWrapper,
    tokenizers::PreTokenizerWrapper,
    tokenizers::PostProcessorWrapper,
    tokenizers::DecoderWrapper,
>;

#[derive(Clone, Debug)]
pub struct DecodeRunnerConfig {
    pub namespace: CacheNamespace,
    pub max_pending_imports: usize,
    pub transfer_config: TransferRuntimeConfig,
}

impl Default for DecodeRunnerConfig {
    fn default() -> Self {
        Self {
            namespace: CacheNamespace(0),
            max_pending_imports: 4,
            transfer_config: TransferRuntimeConfig::default(),
        }
    }
}

struct PendingImport {
    request_id: RequestId,
    prompt_tokens: Vec<u32>,
    first_token: u32,
    sampling: SamplingConfig,
    reserved_tokens: usize,
    abort_reason: Option<String>,
}

struct InstallOutcome<P: KVPool> {
    request_id: RequestId,
    transfer: TransferId,
    prompt_tokens: Vec<u32>,
    first_token: u32,
    sampling: SamplingConfig,
    result: Result<KVContext<P>, EngineError>,
}

struct ActiveDecode<'a, P: KVPool> {
    request_id: RequestId,
    kv: KVContext<P>,
    tokens: Vec<u32>,
    sampling: SamplingConfig,
    remaining: usize,
    generated_tokens: usize,
    emitted: bool,
    decoder: Decoder<'a>,
    error: Option<EngineError>,
}

impl<P: KVPool> ActiveDecode<'_, P> {
    fn accept_token(
        &mut self,
        output: Result<u32, ModelError>,
        replies: &mpsc::UnboundedSender<RunnerReply>,
        default_eos: impl FnOnce(u32) -> bool,
    ) {
        let token = match output {
            Ok(tok) => tok,
            Err(err) => {
                self.error = Some(err.into());
                self.remaining = 0;
                return;
            }
        };
        self.tokens.push(token);
        self.remaining -= 1;
        self.generated_tokens += 1;
        match self.decoder.step(token) {
            Ok(Some(text)) => {
                self.emitted = true;
                let _ = replies.send(RunnerReply::Delta(LLMResponse {
                    request_id: self.request_id,
                    output: text,
                }));
            }
            Ok(None) => {}
            Err(err) => {
                self.error = Some(EngineError::Internal(err.to_string()));
                self.remaining = 0;
            }
        }
        if is_eos_token(&self.sampling, token, default_eos) {
            self.remaining = 0;
        }
    }

    fn unreserved_kv_tokens(&self) -> usize {
        (self.tokens.len() + self.remaining.saturating_sub(1))
            .saturating_sub(self.kv.allocated_len())
    }

    fn finish(self, replies: &mpsc::UnboundedSender<RunnerReply>) {
        drop(self.decoder);
        drop(self.kv);
        let result = match self.error {
            Some(err) => Err(err),
            None => {
                if !self.emitted {
                    let _ = replies.send(RunnerReply::Delta(LLMResponse {
                        request_id: self.request_id,
                        output: String::new(),
                    }));
                }
                Ok(())
            }
        };
        let _ = replies.send(RunnerReply::Finished {
            request_id: self.request_id,
            generated_tokens: self.generated_tokens,
            result,
        });
    }
}

pub struct DecodeRunner<M, P, A, B>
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
    config: DecodeRunnerConfig,
    direct_commands: Option<mpsc::UnboundedReceiver<RunnerCommand>>,
    control_rx: mpsc::UnboundedReceiver<PdControlToDecode>,
    control_tx: mpsc::UnboundedSender<PdControlToPrefill>,
    replies: mpsc::UnboundedSender<RunnerReply>,
    phase_tx: Option<mpsc::UnboundedSender<PdPhaseEvent>>,
}

impl<M, P, A, B> DecodeRunner<M, P, A, B>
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
        config: DecodeRunnerConfig,
        control_rx: mpsc::UnboundedReceiver<PdControlToDecode>,
        control_tx: mpsc::UnboundedSender<PdControlToPrefill>,
        replies: mpsc::UnboundedSender<RunnerReply>,
    ) -> Result<Self, EngineError> {
        if config.max_pending_imports == 0 {
            return Err(EngineError::InvalidInput(
                "max_pending_imports must be positive".into(),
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
            direct_commands: None,
            control_rx,
            control_tx,
            replies,
            phase_tx: None,
        })
    }

    /// Optional direct command channel that cleanly rejects non-PD commands on Decode role.
    pub fn with_direct_commands(mut self, rx: mpsc::UnboundedReceiver<RunnerCommand>) -> Self {
        self.direct_commands = Some(rx);
        self
    }

    pub fn with_phase_observer(mut self, tx: mpsc::UnboundedSender<PdPhaseEvent>) -> Self {
        self.phase_tx = Some(tx);
        self
    }

    pub fn role(&self) -> WorkerRole {
        WorkerRole::Decode
    }

    fn emit_phase(&self, event: PdPhaseEvent) {
        if let Some(tx) = &self.phase_tx {
            let _ = tx.send(event);
        }
    }

    fn reject_direct_command(replies: &mpsc::UnboundedSender<RunnerReply>, cmd: RunnerCommand) {
        match cmd {
            RunnerCommand::Execute(batch) => {
                for req in batch {
                    let _ = replies.send(RunnerReply::Finished {
                        request_id: req.assigned_request_id(),
                        generated_tokens: 0,
                        result: Err(EngineError::InvalidInput(
                            "Decode role only serves imported PD requests".into(),
                        )),
                    });
                }
            }
            RunnerCommand::CancelRequest { .. } => {}
            RunnerCommand::OpenSession { reply, .. }
            | RunnerCommand::CloseSession { reply, .. } => {
                let _ = reply.send(Err(EngineError::InvalidInput(
                    "Decode role does not accept persistent session commands".into(),
                )));
            }
        }
    }

    fn reserved_capacity(
        active: &[ActiveDecode<'_, P>],
        pending: &HashMap<TransferId, PendingImport>,
        installing: &HashMap<TransferId, usize>,
    ) -> (usize, usize) {
        let active_tokens: usize = active.iter().map(ActiveDecode::unreserved_kv_tokens).sum();
        let pending_tokens: usize = pending.values().map(|p| p.reserved_tokens).sum();
        let installing_tokens: usize = installing.values().copied().sum();
        let reserved_contexts = pending.len() + installing.len();
        (
            active_tokens
                .saturating_add(pending_tokens)
                .saturating_add(installing_tokens),
            reserved_contexts,
        )
    }

    fn handle_offer(
        &mut self,
        offer: PdControlToDecode,
        active: &[ActiveDecode<'_, P>],
        pending: &mut HashMap<TransferId, PendingImport>,
        installing: &HashMap<TransferId, usize>,
    ) {
        match offer {
            PdControlToDecode::HandoffOffer {
                request_id,
                transfer,
                namespace,
                manifest,
                prompt_tokens,
                first_token,
                sampling,
            } => {
                // Ignore duplicate offers for an already-tracked transfer so we never
                // overwrite active reservations or leak an in-flight import.
                if pending.contains_key(&transfer) || installing.contains_key(&transfer) {
                    return;
                }
                let res = (|| -> Result<_, EngineError> {
                    if namespace != self.config.namespace {
                        return Err(EngineError::InvalidInput(
                            "decode namespace differs from handoff offer".into(),
                        ));
                    }
                    validate_greedy_sampling(&sampling)?;
                    let max_new = sampling.max_new_tokens.unwrap_or(1);
                    if max_new == 0 || prompt_tokens.is_empty() {
                        return Err(EngineError::InvalidInput(
                            "handoff offer requires nonempty prompt and positive budget".into(),
                        ));
                    }
                    self.model.validate_input(&prompt_tokens)?;
                    let total_needed = prompt_tokens
                        .len()
                        .checked_add(max_new.saturating_sub(1))
                        .filter(|&end| end <= self.pool.max_seq_len())
                        .ok_or_else(|| {
                            EngineError::InvalidInput(
                                "imported generation exceeds decode KV capacity".into(),
                            )
                        })?;
                    if pending.len() + installing.len() >= self.config.max_pending_imports {
                        return Err(KVPoolError::CapacityExhausted(
                            "decode max_pending_imports reached".into(),
                        )
                        .into());
                    }
                    let (reserved_tokens, reserved_contexts) =
                        Self::reserved_capacity(active, pending, installing);
                    if !self.pool.can_append(
                        reserved_tokens.saturating_add(total_needed),
                        reserved_contexts + 1,
                    ) {
                        return Err(KVPoolError::CapacityExhausted(
                            "insufficient decode KV capacity for import".into(),
                        )
                        .into());
                    }
                    let regions = self.adapter.allocate_receive_regions(
                        &self.model,
                        &manifest,
                        prompt_tokens.len(),
                    )?;
                    let descriptor = self
                        .transfer_rt
                        .prepare_import(manifest, regions)
                        .map_err(|e| EngineError::Internal(e.to_string()))?;
                    pending.insert(
                        transfer,
                        PendingImport {
                            request_id,
                            prompt_tokens,
                            first_token,
                            sampling,
                            reserved_tokens: total_needed,
                            abort_reason: None,
                        },
                    );
                    Ok(descriptor)
                })();
                match res {
                    Ok(descriptor) => {
                        let _ = self.control_tx.send(PdControlToPrefill::HandoffAccepted {
                            transfer,
                            descriptor,
                        });
                    }
                    Err(error) => {
                        let _ = self
                            .control_tx
                            .send(PdControlToPrefill::HandoffRejected { transfer, error });
                    }
                }
            }
            PdControlToDecode::HandoffAbort { transfer, reason } => {
                let Some(entry) = pending.get_mut(&transfer) else {
                    // Duplicate or stale abort for a transfer that is unknown, already
                    // rejected, or already installed/completed.
                    return;
                };
                entry.abort_reason = Some(reason);
                self.transfer_rt.abort(transfer, TransferRole::Destination);
                if let Some(res) = self
                    .transfer_rt
                    .take_terminal(transfer, TransferRole::Destination)
                {
                    if let Some(entry) = pending.remove(&transfer) {
                        let err = entry
                            .abort_reason
                            .map(EngineError::Internal)
                            .unwrap_or_else(|| {
                                res.err()
                                    .map(|e| EngineError::Internal(e.to_string()))
                                    .unwrap_or_else(|| {
                                        EngineError::Internal("handoff aborted".into())
                                    })
                            });
                        let _ = self.replies.send(RunnerReply::Finished {
                            request_id: entry.request_id,
                            generated_tokens: 0,
                            result: Err(err),
                        });
                    }
                }
            }
        }
    }

    pub async fn run(mut self, cancel: CancellationToken) {
        let tokenizer_owner = self.model.clone();
        let tokenizer = tokenizer_owner.tokenizer();
        let mut pending = HashMap::<TransferId, PendingImport>::new();
        let mut installing = HashMap::<TransferId, usize>::new();
        let mut install_jobs = FuturesUnordered::<BoxFuture<'static, InstallOutcome<P>>>::new();
        let mut active: Vec<ActiveDecode<'_, P>> = Vec::new();
        let mut control_open = true;

        loop {
            // Reap finished decode turns first.
            for idx in (0..active.len()).rev() {
                if active[idx].remaining == 0 {
                    active.swap_remove(idx).finish(&self.replies);
                }
            }

            // Drain any immediately available control/transfer/install events before running a decode step.
            while let Ok(msg) = self.control_rx.try_recv() {
                self.handle_offer(msg, &active, &mut pending, &installing);
            }
            if let Some(direct) = &mut self.direct_commands {
                while let Ok(cmd) = direct.try_recv() {
                    Self::reject_direct_command(&self.replies, cmd);
                }
            }
            if self.transfer_rt.poll_events() > 0 {
                self.process_transfer_state(&mut pending, &mut installing, &mut install_jobs);
            }
            while !install_jobs.is_empty() {
                let Some(Some(installed)) = install_jobs.next().now_or_never() else {
                    break;
                };
                self.finish_install(installed, &mut installing, &mut active, tokenizer);
            }

            if !active.is_empty() {
                // Run one decode step across active imported requests.
                let mut inputs: Vec<ModelInput<'_, P>> = active
                    .iter_mut()
                    .map(|req| ModelInput {
                        token_ids: req.tokens.as_slice().into(),
                        kv: &mut req.kv,
                    })
                    .collect();
                let outputs = self
                    .model
                    .next_tokens(&mut inputs, self.policy.clone())
                    .await;
                drop(inputs);
                for (req, out) in active.iter_mut().zip(outputs) {
                    req.accept_token(out, &self.replies, |tok| self.model.is_eos(tok));
                }
                tokio::task::yield_now().await;
                continue;
            }

            if !control_open && pending.is_empty() && install_jobs.is_empty() && active.is_empty() {
                break;
            }

            tokio::select! {
                _ = cancel.cancelled() => {
                    for (&transfer, _) in &pending {
                        self.transfer_rt.abort(transfer, TransferRole::Destination);
                    }
                    break;
                }
                cmd = async { self.direct_commands.as_mut().unwrap().recv().await },
                    if self.direct_commands.is_some() => {
                    match cmd {
                        Some(cmd) => Self::reject_direct_command(&self.replies, cmd),
                        None => self.direct_commands = None,
                    }
                }
                msg = self.control_rx.recv(), if control_open => {
                    match msg {
                        Some(msg) => self.handle_offer(msg, &active, &mut pending, &installing),
                        None => control_open = false,
                    }
                }
                Some(event) = self.transfer_rt.events_mut().recv() => {
                    self.transfer_rt.on_backend_event(event);
                    self.process_transfer_state(&mut pending, &mut installing, &mut install_jobs);
                }
                Some(installed) = install_jobs.next(), if !install_jobs.is_empty() => {
                    self.finish_install(installed, &mut installing, &mut active, tokenizer);
                }
            }
        }
    }

    fn finish_install<'a>(
        &self,
        installed: InstallOutcome<P>,
        installing: &mut HashMap<TransferId, usize>,
        active: &mut Vec<ActiveDecode<'a, P>>,
        tokenizer: &'a tokenizers::Tokenizer,
    ) {
        installing.remove(&installed.transfer);
        match installed.result {
            Ok(kv) => {
                self.emit_phase(PdPhaseEvent::DecodeImportReady {
                    request_id: installed.request_id,
                    transfer: installed.transfer,
                });
                let remaining = installed.sampling.max_new_tokens.unwrap_or(1);
                let mut turn = ActiveDecode {
                    request_id: installed.request_id,
                    kv,
                    tokens: installed.prompt_tokens,
                    sampling: installed.sampling,
                    remaining,
                    generated_tokens: 0,
                    emitted: false,
                    decoder: tokenizer.decode_stream(true),
                    error: None,
                };
                // Emit P's first prediction exactly once before any D forward.
                // If max_new_tokens == 1 or first_token is EOS, finish with 0 D forwards.
                turn.accept_token(Ok(installed.first_token), &self.replies, |tok| {
                    self.model.is_eos(tok)
                });
                if turn.remaining == 0 {
                    turn.finish(&self.replies);
                } else {
                    active.push(turn);
                }
            }
            Err(err) => {
                let _ = self.replies.send(RunnerReply::Finished {
                    request_id: installed.request_id,
                    generated_tokens: 0,
                    result: Err(err),
                });
            }
        }
    }

    fn process_transfer_state(
        &mut self,
        pending: &mut HashMap<TransferId, PendingImport>,
        installing: &mut HashMap<TransferId, usize>,
        install_jobs: &mut FuturesUnordered<BoxFuture<'static, InstallOutcome<P>>>,
    ) {
        let ready_ids: Vec<TransferId> = pending
            .keys()
            .copied()
            .filter(|&id| {
                self.transfer_rt.phase(id, TransferRole::Destination) == Some(TransferPhase::Ready)
            })
            .collect();
        for transfer in ready_ids {
            let Some(entry) = pending.remove(&transfer) else {
                continue;
            };
            match self.transfer_rt.take_ready(transfer) {
                Ok(ready) => {
                    let manifest = ready.manifest().clone();
                    let regions = ready.into_regions();
                    installing.insert(transfer, entry.reserved_tokens);
                    let adapter = self.adapter.clone();
                    let model = self.model.clone();
                    let pool = self.pool.clone();
                    let namespace = self.config.namespace;
                    install_jobs.push(
                        async move {
                            let result = adapter
                                .install_received(
                                    model,
                                    pool,
                                    manifest,
                                    regions,
                                    entry.prompt_tokens.clone(),
                                    namespace,
                                )
                                .await;
                            InstallOutcome {
                                request_id: entry.request_id,
                                transfer,
                                prompt_tokens: entry.prompt_tokens,
                                first_token: entry.first_token,
                                sampling: entry.sampling,
                                result,
                            }
                        }
                        .boxed(),
                    );
                }
                Err(err) => {
                    let _ = self.replies.send(RunnerReply::Finished {
                        request_id: entry.request_id,
                        generated_tokens: 0,
                        result: Err(EngineError::Internal(err.to_string())),
                    });
                }
            }
        }

        let released_ids: Vec<TransferId> = pending
            .keys()
            .copied()
            .filter(|&id| {
                self.transfer_rt.phase(id, TransferRole::Destination)
                    == Some(TransferPhase::Released)
            })
            .collect();
        for transfer in released_ids {
            let term = self
                .transfer_rt
                .take_terminal(transfer, TransferRole::Destination);
            if let Some(entry) = pending.remove(&transfer) {
                let err = entry
                    .abort_reason
                    .map(EngineError::Internal)
                    .unwrap_or_else(|| match term {
                        Some(Err(e)) => EngineError::Internal(e.to_string()),
                        _ => EngineError::Internal("decode import failed".into()),
                    });
                let _ = self.replies.send(RunnerReply::Finished {
                    request_id: entry.request_id,
                    generated_tokens: 0,
                    result: Err(err),
                });
            }
        }
    }
}
