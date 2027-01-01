use std::{
    collections::HashMap,
    convert::Infallible,
    ops::Range,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use cuda_async::{
    device_operation::{DeviceOp, ExecutionContext},
    scheduling_policies::{SchedulingPolicy, SingleStream},
};
use cutile::{cuda_core::Context, tensor::TensorView};
use futures::{FutureExt, Stream, StreamExt};
use tokenizers::{models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace, Tokenizer};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use super::*;
use crate::{
    error::EngineError,
    radix_tree::SplitPrefix,
    runner::{
        kv_pool::{KVContext, KVPool, KVPoolError, KVPoolMetrics, PrefixLease},
        model::{CausalModel, ModelError, ModelInput, NextToken},
        transfer::{
            ControlledTransferBackend, ControlledTransferHub, HostStagingPool, LocalRegions,
            TransferBlock, TransferId, TransferManifest, TransferRole, TransferRuntimeConfig,
        },
    },
    scheduler::{
        CacheNamespace, DestinationId, LocalDestination, LocalForwarder, RandomPrefixPolicy,
        RequestStats, RoutingConfig, Scheduler, SchedulerObserver,
    },
    types::{LLMResponse, RunnerCommand, RunnerReply, SamplingConfig, SessionRequest},
};

const NS: CacheNamespace = CacheNamespace(7);
const EOS_ID: u32 = 9;

// ---------------------------------------------------------------------------
// Deterministic CPU mock pool + model + adapter for Runner PD lifecycle tests
// ---------------------------------------------------------------------------

struct MockPoolInner {
    max_rows: usize,
    max_slots: usize,
    max_seq_len: usize,
    used_rows: usize,
    used_slots: usize,
}

struct MockPool {
    inner: Arc<Mutex<MockPoolInner>>,
}

impl MockPool {
    fn new(max_rows: usize, max_slots: usize, max_seq_len: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(Mutex::new(MockPoolInner {
                max_rows,
                max_slots,
                max_seq_len,
                used_rows: 0,
                used_slots: 0,
            })),
        })
    }

    fn usage(&self) -> (usize, usize) {
        let g = self.inner.lock().unwrap();
        (g.used_rows, g.used_slots)
    }
}

struct MockState {
    pool: Arc<Mutex<MockPoolInner>>,
    tokens: Vec<u32>,
}

impl Drop for MockState {
    fn drop(&mut self) {
        let mut g = self.pool.lock().unwrap();
        g.used_rows -= 1;
        g.used_slots -= self.tokens.len();
    }
}

enum MockPrefix {}
impl SplitPrefix for MockPrefix {
    fn split_prefix(&mut self, _len: usize) -> Self {
        match *self {}
    }
}

impl KVPool for MockPool {
    type Element = f32;
    type ContextState = MockState;
    type PrefixState = MockPrefix;
    type ReadView<'a> = Infallible;
    type WriteView<'a> = Infallible;

    fn supports_prefix_cache(&self) -> bool {
        false
    }
    fn max_seq_len(&self) -> usize {
        self.inner.lock().unwrap().max_seq_len
    }
    fn alloc_state(&self) -> Result<Self::ContextState, KVPoolError> {
        let mut g = self.inner.lock().unwrap();
        if g.used_rows >= g.max_rows {
            return Err(KVPoolError::CapacityExhausted("no free mock rows".into()));
        }
        g.used_rows += 1;
        Ok(MockState {
            pool: self.inner.clone(),
            tokens: Vec::new(),
        })
    }
    fn can_append(&self, tokens: usize, new_contexts: usize) -> bool {
        let g = self.inner.lock().unwrap();
        g.used_rows + new_contexts <= g.max_rows && g.used_slots + tokens <= g.max_slots
    }
    fn prepare_append(
        &self,
        state: &mut Self::ContextState,
        positions: Range<usize>,
        _exec: &ExecutionContext,
    ) -> Result<(), KVPoolError> {
        let mut g = self.inner.lock().unwrap();
        if positions.end > g.max_seq_len || g.used_slots + positions.len() > g.max_slots {
            return Err(KVPoolError::CapacityExhausted("no free mock slots".into()));
        }
        g.used_slots += positions.len();
        state.tokens.resize(positions.end, 0);
        Ok(())
    }
    fn commit_append(
        &self,
        _state: &mut Self::ContextState,
        _positions: Range<usize>,
    ) -> Result<(), KVPoolError> {
        Ok(())
    }
    fn release_state(&self, state: Self::ContextState) {
        drop(state);
    }
    fn metrics(&self) -> KVPoolMetrics {
        KVPoolMetrics::default()
    }
    fn take_prefix(
        &self,
        _state: &mut Self::ContextState,
        _positions: Range<usize>,
    ) -> Result<Self::PrefixState, KVPoolError> {
        Err(KVPoolError::InvalidInput("unsupported".into()))
    }
    fn bind_prefix(
        &self,
        _state: &mut Self::ContextState,
        _segments: &[&Self::PrefixState],
        _lease: &PrefixLease,
    ) -> Result<Option<PrefixLease>, KVPoolError> {
        Err(KVPoolError::InvalidInput("unsupported".into()))
    }
    fn read_view<'a>(
        &'a self,
        _state: &'a Self::ContextState,
        _layer: usize,
        _range: Range<usize>,
    ) -> Result<Self::ReadView<'a>, KVPoolError> {
        Err(KVPoolError::InvalidInput("unsupported".into()))
    }
    fn write_view<'a>(
        &'a self,
        _state: &'a mut Self::ContextState,
        _layer: usize,
        _range: Range<usize>,
        _exec: &'a ExecutionContext,
    ) -> Result<Self::WriteView<'a>, KVPoolError> {
        Err(KVPoolError::InvalidInput("unsupported".into()))
    }
    fn store(
        &self,
        dst: Self::WriteView<'_>,
        _k: TensorView<'_, f32>,
        _v: TensorView<'_, f32>,
    ) -> Result<(), KVPoolError> {
        match dst {}
    }
}

fn mock_tokenizer() -> Tokenizer {
    let vocab: HashMap<String, u32> = [
        ("a", 1),
        ("b", 2),
        ("c", 3),
        ("d", 4),
        ("e", 5),
        ("f", 6),
        ("g", 7),
        ("h", 8),
        ("<eos>", EOS_ID),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect();
    let model = WordLevel::builder()
        .vocab(vocab.into_iter().collect())
        .unk_token("<eos>".into())
        .build()
        .unwrap();
    let mut tok = Tokenizer::new(model);
    tok.with_pre_tokenizer(Some(Whitespace {}));
    tok
}

struct MockModel {
    tokenizer: Tokenizer,
    forwards: Arc<AtomicUsize>,
    eos_on_token_id: Option<u32>,
}

impl MockModel {
    fn new(eos_on_token_id: Option<u32>) -> (Arc<Self>, Arc<AtomicUsize>) {
        let forwards = Arc::new(AtomicUsize::new(0));
        (
            Arc::new(Self {
                tokenizer: mock_tokenizer(),
                forwards: forwards.clone(),
                eos_on_token_id,
            }),
            forwards,
        )
    }
}

impl CausalModel<MockPool> for MockModel {
    fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    fn is_eos(&self, token: u32) -> bool {
        token == EOS_ID
    }
    fn validate_input(&self, tokens: &[u32]) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidInput("empty".into()));
        }
        Ok(())
    }
    async fn forward(
        &self,
        batch: &mut [ModelInput<'_, MockPool>],
        policy: Arc<dyn SchedulingPolicy>,
    ) -> Vec<Result<NextToken, ModelError>> {
        self.forwards.fetch_add(1, Ordering::AcqRel);
        let mut out = Vec::with_capacity(batch.len());
        for input in batch {
            let tokens = input.token_ids.host().unwrap().to_vec();
            let count = tokens.len() - input.kv.ready_len();
            // Advance mock pool state.
            cuda_async::device_operation::with_context(|exec| {
                cuda_async::device_operation::value(input.kv.prepare_append(count, exec))
            })
            .schedule(&policy)
            .unwrap()
            .await
            .unwrap()
            .unwrap();
            input.kv.state_mut().tokens = tokens.clone();
            input.kv.commit_append().unwrap();
            let last = *tokens.last().unwrap();
            let next = if self.eos_on_token_id == Some(last) {
                EOS_ID
            } else {
                (last % 8) + 1
            };
            out.push(Ok(NextToken::Host(next)));
        }
        out
    }
}

struct MockLease {
    _ctx: Mutex<KVContext<MockPool>>,
}

struct MockAdapter {
    staging: Arc<HostStagingPool>,
}

fn mock_endpoint(hub: &ControlledTransferHub) -> (ControlledTransferBackend, Arc<MockAdapter>) {
    let backend = hub.endpoint();
    let staging = HostStagingPool::new_registered(&backend, 16, 4096).unwrap();
    (backend, Arc::new(MockAdapter { staging }))
}

impl StateTransferAdapter<MockModel, MockPool> for MockAdapter {
    async fn export_state(
        &self,
        _model: Arc<MockModel>,
        context: KVContext<MockPool>,
        transfer: TransferId,
        namespace: CacheNamespace,
    ) -> Result<(TransferManifest, LocalRegions, Vec<u32>), EngineError> {
        let history = context.state().tokens.clone();
        let bytes: Vec<u8> = history.iter().flat_map(|t| t.to_le_bytes()).collect();
        let lease: Arc<dyn Send + Sync> = Arc::new(MockLease {
            _ctx: Mutex::new(context),
        });
        let region = self
            .staging
            .allocate_from_slice(&bytes, Some(lease))
            .map_err(|e| EngineError::Internal(e.to_string()))?;
        let regions =
            LocalRegions::new(vec![region]).map_err(|e| EngineError::Internal(e.to_string()))?;
        let manifest = TransferManifest {
            transfer,
            namespace,
            schema_version: 1,
            layout_tag: format!("mock:tokens={}", history.len()),
            blocks: vec![TransferBlock {
                source_region: 0,
                source_offset: 0,
                destination_region: 0,
                destination_offset: 0,
                byte_len: bytes.len(),
            }],
        };
        Ok((manifest, regions, history))
    }

    fn allocate_receive_regions(
        &self,
        _model: &MockModel,
        manifest: &TransferManifest,
        prompt_len: usize,
    ) -> Result<LocalRegions, EngineError> {
        let expected_tag = format!("mock:tokens={prompt_len}");
        if manifest.layout_tag != expected_tag {
            return Err(EngineError::InvalidInput("mock layout mismatch".into()));
        }
        let region = self
            .staging
            .allocate_zeroed(prompt_len * 4, None)
            .map_err(|e| EngineError::Internal(e.to_string()))?;
        LocalRegions::new(vec![region]).map_err(|e| EngineError::Internal(e.to_string()))
    }

    async fn install_received(
        &self,
        _model: Arc<MockModel>,
        pool: Arc<MockPool>,
        _manifest: TransferManifest,
        regions: LocalRegions,
        prompt_tokens: Vec<u32>,
        _namespace: CacheNamespace,
    ) -> Result<KVContext<MockPool>, EngineError> {
        let raw = regions.regions()[0].host_slice().unwrap();
        let decoded: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if decoded != prompt_tokens {
            return Err(EngineError::Internal(
                "transferred mock state corrupted".into(),
            ));
        }
        let mut state = pool.alloc_state()?;
        {
            let mut g = pool.inner.lock().unwrap();
            if g.used_slots + decoded.len() > g.max_slots {
                drop(state);
                return Err(KVPoolError::CapacityExhausted("mock install OOM".into()).into());
            }
            g.used_slots += decoded.len();
            state.tokens = decoded.clone();
        }
        Ok(KVContext::from_imported(pool, state, decoded.len())?)
    }
}

fn gpu_policy() -> Arc<dyn SchedulingPolicy> {
    let ctx = Context::new(0).expect("CUDA context");
    Arc::new(SingleStream::new(&ctx).expect("SingleStream"))
}

#[derive(Default)]
struct PdTestObserver {
    last_received: Mutex<Option<RequestId>>,
    generated: Mutex<HashMap<RequestId, usize>>,
}

impl PdTestObserver {
    fn last_request_id(&self) -> RequestId {
        self.last_received
            .lock()
            .unwrap()
            .expect("request_received should be recorded synchronously")
    }

    fn generated_tokens(&self, request_id: RequestId) -> usize {
        *self
            .generated
            .lock()
            .unwrap()
            .get(&request_id)
            .expect("generated_tokens should be recorded on finish")
    }
}

impl SchedulerObserver for PdTestObserver {
    fn request_received(&self, request_id: RequestId) {
        *self.last_received.lock().unwrap() = Some(request_id);
    }

    fn request_finished(
        &self,
        request_id: RequestId,
        stats: &RequestStats,
        _result: &Result<(), EngineError>,
    ) {
        if let Some(tokens) = stats.generated_tokens {
            self.generated.lock().unwrap().insert(request_id, tokens);
        }
    }
}

fn build_pd_scheduler(
    cancel: CancellationToken,
    prefill_cmd_tx: mpsc::UnboundedSender<RunnerCommand>,
    reply_rx: mpsc::UnboundedReceiver<RunnerReply>,
) -> (Scheduler, Arc<PdTestObserver>) {
    let observer = Arc::new(PdTestObserver::default());
    let forwarding = LocalForwarder::connect([LocalDestination::new(
        DestinationId(1),
        NS,
        prefill_cmd_tx,
        reply_rx,
    )
    .with_role(WorkerRole::Prefill)])
    .unwrap();
    let scheduler = Scheduler::with_routing(
        cancel,
        forwarding,
        RoutingConfig {
            namespace: NS,
            ..Default::default()
        },
        RandomPrefixPolicy,
        vec![observer.clone()],
    )
    .unwrap();
    (scheduler, observer)
}

async fn collect_scheduler_stream(
    stream: impl Stream<Item = Result<LLMResponse, EngineError>> + Unpin,
    timeout: Duration,
) -> Result<String, EngineError> {
    let mut stream = stream;
    let mut out = String::new();
    while let Some(item) = tokio::time::timeout(timeout, stream.next())
        .await
        .expect("timed out waiting for scheduler stream")
    {
        out.push_str(&item?.output);
    }
    Ok(out)
}

async fn wait_phase(
    rx: &mut mpsc::UnboundedReceiver<PdPhaseEvent>,
    pred: impl Fn(&PdPhaseEvent) -> bool,
) -> PdPhaseEvent {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    let mut seen = Vec::new();
    loop {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .unwrap_or_else(|e| panic!("timed out waiting for PD phase event ({e}); seen={seen:?}"))
            .expect("phase channel closed");
        if pred(&ev) {
            return ev;
        }
        seen.push(ev);
    }
}

#[tokio::test]
async fn pd_overlaps_held_transfer_a_with_prefill_b_and_recovers_all_resources() {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let hub = ControlledTransferHub::new();
    let (p_model, p_fwds) = MockModel::new(None);
    let (d_model, d_fwds) = MockModel::new(None);
    let p_pool = MockPool::new(2, 16, 16);
    let d_pool = MockPool::new(2, 16, 16);

    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (reply_tx, reply_rx) = mpsc::unbounded_channel();
    let (p2d_tx, p2d_rx) = mpsc::unbounded_channel();
    let (d2p_tx, d2p_rx) = mpsc::unbounded_channel();
    let (phase_tx, mut phase_rx) = mpsc::unbounded_channel();

    let (p_backend, p_adapter) = mock_endpoint(&hub);
    let (d_backend, d_adapter) = mock_endpoint(&hub);

    let prefill = PrefillRunner::new(
        p_model,
        p_pool.clone(),
        gpu_policy(),
        p_adapter,
        p_backend,
        PrefillRunnerConfig {
            namespace: NS,
            max_pending_exports: 2,
            transfer_config: TransferRuntimeConfig {
                max_active_transfers: 1,
                max_registered_bytes: 1024 * 1024,
            },
        },
        cmd_rx,
        reply_tx.clone(),
        p2d_tx,
        d2p_rx,
    )
    .unwrap()
    .with_phase_observer(phase_tx.clone());

    let decode = DecodeRunner::new(
        d_model,
        d_pool.clone(),
        gpu_policy(),
        d_adapter,
        d_backend,
        DecodeRunnerConfig {
            namespace: NS,
            max_pending_imports: 2,
            transfer_config: TransferRuntimeConfig {
                max_active_transfers: 2,
                max_registered_bytes: 1024 * 1024,
            },
        },
        p2d_rx,
        d2p_tx,
        reply_tx,
    )
    .unwrap()
    .with_phase_observer(phase_tx);

    let cancel = CancellationToken::new();
    let p_handle = tokio::spawn(prefill.run(cancel.clone()));
    let d_handle = tokio::spawn(decode.run(cancel.clone()));
    let (scheduler, observer) = build_pd_scheduler(cancel.clone(), cmd_tx, reply_rx);

    // Submit request A (prompt "a b", max_new_tokens = 3 -> tokens: c, d, e).
    let mut req_a = SessionRequest::new(None, "a b".to_owned());
    req_a.sampling = Some(SamplingConfig {
        max_new_tokens: Some(3),
        ..Default::default()
    });
    let mut stream_a = Box::pin(scheduler.execute_stream(req_a).unwrap());
    let id_a = observer.last_request_id();

    // Wait until A's transfer is submitted and HELD inside ControlledTransferBackend.
    let ev = wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::ExportSubmitted { request_id, .. } if *request_id == id_a),
    )
    .await;
    let PdPhaseEvent::ExportSubmitted {
        transfer: transfer_a,
        ..
    } = ev
    else {
        unreachable!()
    };
    assert!(hub.is_pending(transfer_a));
    // While A is held: A retains its source row/slots, and D has NOT started decoding A!
    assert_eq!(p_pool.usage(), (1, 2));
    assert_eq!(d_fwds.load(Ordering::Acquire), 0);
    assert!(stream_a.next().now_or_never().is_none());

    // Now submit request B while A's transfer is STILL HELD!
    let mut req_b = SessionRequest::new(None, "d".to_owned());
    req_b.sampling = Some(SamplingConfig {
        max_new_tokens: Some(2),
        ..Default::default()
    });
    let stream_b = Box::pin(scheduler.execute_stream(req_b).unwrap());
    let id_b = observer.last_request_id();

    // REQUIRED V1 PROPERTY: B's prefill MUST finish BEFORE A is released!
    wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::PrefillGpuDone { request_id, .. } if *request_id == id_b),
    )
    .await;
    assert_eq!(p_fwds.load(Ordering::Acquire), 2);
    assert_eq!(p_pool.usage(), (2, 3));
    assert!(
        hub.is_pending(transfer_a),
        "A must still be held when B finishes prefill"
    );
    assert!(stream_a.next().now_or_never().is_none());

    // Complete destination for A first (without draining source yet): D decodes A!
    hub.complete_destination(transfer_a).unwrap();
    let out_a = collect_scheduler_stream(stream_a, Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(observer.generated_tokens(id_a), 3);
    assert_eq!(
        out_a.split_whitespace().collect::<Vec<_>>(),
        ["c", "d", "e"]
    );
    assert_eq!(d_fwds.load(Ordering::Acquire), 2); // 1st token from P, 2nd & 3rd from D!
                                                   // Source A still retained until explicit SourceDrained!
    assert_eq!(p_pool.usage(), (2, 3));

    // Drain source A -> frees A's source slots AND unblocks B's transfer submission!
    hub.drain_source(transfer_a).unwrap();
    let ev_b = wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::ExportSubmitted { request_id, .. } if *request_id == id_b),
    )
    .await;
    let PdPhaseEvent::ExportSubmitted {
        transfer: transfer_b,
        ..
    } = ev_b
    else {
        unreachable!()
    };
    assert_eq!(p_pool.usage(), (1, 1));

    // Release B completely and verify exact output & 0 leaked resources on both pools.
    hub.complete_all(transfer_b).unwrap();
    let out_b = collect_scheduler_stream(stream_b, Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(observer.generated_tokens(id_b), 2);
    assert_eq!(out_b.split_whitespace().collect::<Vec<_>>(), ["e", "f"]);
    wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::SourceDrained { request_id, .. } if *request_id == id_b),
    )
    .await;
    assert_eq!(p_pool.usage(), (0, 0));
    assert_eq!(d_pool.usage(), (0, 0));

    cancel.cancel();
    scheduler.wait_stopped().await;
    let _ = p_handle.await;
    let _ = d_handle.await;
}

#[tokio::test]
async fn pd_first_token_boundary_zero_one_and_eos_avoid_extra_forwards() {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let hub = ControlledTransferHub::new();
    // Predict EOS immediately after token "g" (id 7).
    let (p_model, p_fwds) = MockModel::new(Some(7));
    let (d_model, d_fwds) = MockModel::new(Some(7));
    let p_pool = MockPool::new(4, 32, 16);
    let d_pool = MockPool::new(4, 32, 16);

    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (reply_tx, reply_rx) = mpsc::unbounded_channel();
    let (p2d_tx, p2d_rx) = mpsc::unbounded_channel();
    let (d2p_tx, d2p_rx) = mpsc::unbounded_channel();
    let (phase_tx, mut phase_rx) = mpsc::unbounded_channel();

    let (p_backend, p_adapter) = mock_endpoint(&hub);
    let (d_backend, d_adapter) = mock_endpoint(&hub);

    let prefill = PrefillRunner::new(
        p_model,
        p_pool.clone(),
        gpu_policy(),
        p_adapter,
        p_backend,
        PrefillRunnerConfig {
            namespace: NS,
            ..Default::default()
        },
        cmd_rx,
        reply_tx.clone(),
        p2d_tx,
        d2p_rx,
    )
    .unwrap()
    .with_phase_observer(phase_tx.clone());

    let decode = DecodeRunner::new(
        d_model,
        d_pool.clone(),
        gpu_policy(),
        d_adapter,
        d_backend,
        DecodeRunnerConfig {
            namespace: NS,
            ..Default::default()
        },
        p2d_rx,
        d2p_tx,
        reply_tx,
    )
    .unwrap()
    .with_phase_observer(phase_tx);

    let cancel = CancellationToken::new();
    let p_handle = tokio::spawn(prefill.run(cancel.clone()));
    let d_handle = tokio::spawn(decode.run(cancel.clone()));
    let (scheduler, observer) = build_pd_scheduler(cancel.clone(), cmd_tx, reply_rx);

    // 1. max_new_tokens = 0 skips PD handoff completely (0 P forwards, 0 D forwards).
    let mut r0 = SessionRequest::new(None, "a b".to_owned());
    r0.sampling = Some(SamplingConfig {
        max_new_tokens: Some(0),
        ..Default::default()
    });
    let res0 = scheduler.execute(r0).await.unwrap();
    assert_eq!(observer.generated_tokens(res0.request_id), 0);
    assert_eq!(res0.output, "");
    assert_eq!(p_fwds.load(Ordering::Acquire), 0);
    assert_eq!(d_fwds.load(Ordering::Acquire), 0);

    // 2. max_new_tokens = 1: P runs 1 forward, D emits first token once with 0 D forwards!
    let mut r1 = SessionRequest::new(None, "a".to_owned());
    r1.sampling = Some(SamplingConfig {
        max_new_tokens: Some(1),
        ..Default::default()
    });
    let stream1 = Box::pin(scheduler.execute_stream(r1).unwrap());
    let id1 = observer.last_request_id();
    let client_task = tokio::spawn(async move {
        collect_scheduler_stream(stream1, Duration::from_secs(5))
            .await
            .unwrap()
    });
    let ev = wait_phase(&mut phase_rx, |e| {
        matches!(e, PdPhaseEvent::ExportSubmitted { .. })
    })
    .await;
    let PdPhaseEvent::ExportSubmitted { transfer, .. } = ev else {
        unreachable!()
    };
    hub.complete_all(transfer).unwrap();
    let out1 = client_task.await.unwrap();
    assert_eq!(observer.generated_tokens(id1), 1);
    assert_eq!(out1.trim(), "b");
    assert_eq!(p_fwds.load(Ordering::Acquire), 1);
    assert_eq!(d_fwds.load(Ordering::Acquire), 0);

    // 3. First prediction is EOS ("g" -> EOS_ID) with budget 5: D emits once and stops with 0 D forwards!
    let mut r2 = SessionRequest::new(None, "g".to_owned());
    r2.sampling = Some(SamplingConfig {
        max_new_tokens: Some(5),
        ..Default::default()
    });
    let stream2 = Box::pin(scheduler.execute_stream(r2).unwrap());
    let id2 = observer.last_request_id();
    let eos_task = tokio::spawn(async move {
        collect_scheduler_stream(stream2, Duration::from_secs(5))
            .await
            .unwrap()
    });
    let ev = wait_phase(&mut phase_rx, |e| {
        matches!(e, PdPhaseEvent::ExportSubmitted { .. })
    })
    .await;
    let PdPhaseEvent::ExportSubmitted { transfer, .. } = ev else {
        unreachable!()
    };
    hub.complete_all(transfer).unwrap();
    let _ = eos_task.await.unwrap();
    assert_eq!(observer.generated_tokens(id2), 1);
    assert_eq!(p_fwds.load(Ordering::Acquire), 2);
    assert_eq!(d_fwds.load(Ordering::Acquire), 0);

    wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::SourceDrained { transfer: t, .. } if *t == transfer),
    )
    .await;
    assert_eq!(p_pool.usage(), (0, 0));
    assert_eq!(d_pool.usage(), (0, 0));

    cancel.cancel();
    scheduler.wait_stopped().await;
    let _ = p_handle.await;
    let _ = d_handle.await;
}

#[tokio::test]
async fn pd_rejects_persistent_sessions_and_handles_d_capacity_rejection_cleanly() {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let hub = ControlledTransferHub::new();
    let (p_model, _) = MockModel::new(None);
    let (d_model, _) = MockModel::new(None);
    let p_pool = MockPool::new(2, 16, 16);
    // D pool has only 2 slots -> cannot admit a 4-token generation!
    let d_pool = MockPool::new(2, 2, 16);

    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (direct_d_tx, direct_d_rx) = mpsc::unbounded_channel();
    let (reply_tx, reply_rx) = mpsc::unbounded_channel();
    let (p2d_tx, p2d_rx) = mpsc::unbounded_channel();
    let (d2p_tx, d2p_rx) = mpsc::unbounded_channel();

    let (p_backend, p_adapter) = mock_endpoint(&hub);
    let (d_backend, d_adapter) = mock_endpoint(&hub);

    let prefill = PrefillRunner::new(
        p_model,
        p_pool.clone(),
        gpu_policy(),
        p_adapter,
        p_backend,
        PrefillRunnerConfig {
            namespace: NS,
            ..Default::default()
        },
        cmd_rx,
        reply_tx.clone(),
        p2d_tx,
        d2p_rx,
    )
    .unwrap();
    let decode = DecodeRunner::new(
        d_model,
        d_pool.clone(),
        gpu_policy(),
        d_adapter,
        d_backend,
        DecodeRunnerConfig {
            namespace: NS,
            ..Default::default()
        },
        p2d_rx,
        d2p_tx,
        reply_tx,
    )
    .unwrap()
    .with_direct_commands(direct_d_rx);

    let cancel = CancellationToken::new();
    let p_handle = tokio::spawn(prefill.run(cancel.clone()));
    let d_handle = tokio::spawn(decode.run(cancel.clone()));
    let (scheduler, _) = build_pd_scheduler(cancel.clone(), cmd_tx.clone(), reply_rx);

    // Persistent session commands rejected directly on P and D roles, AND by PD-only Scheduler.
    let (tx, rx) = oneshot::channel();
    cmd_tx
        .send(RunnerCommand::OpenSession { id: 1, reply: tx })
        .unwrap();
    assert!(rx.await.unwrap().is_err());

    let (tx, rx) = oneshot::channel();
    direct_d_tx
        .send(RunnerCommand::OpenSession { id: 1, reply: tx })
        .unwrap();
    assert!(rx.await.unwrap().is_err());

    assert!(matches!(
        scheduler.open_session().await,
        Err(EngineError::InvalidInput(_))
    ));
    assert!(scheduler
        .execute(SessionRequest::new(Some(1), "a".to_owned()))
        .await
        .is_err());

    // Request exceeds D's KV slot capacity -> D rejects HandoffOffer -> P frees source slots & fails client once.
    let mut big = SessionRequest::new(None, "a b".to_owned());
    big.sampling = Some(SamplingConfig {
        max_new_tokens: Some(4),
        ..Default::default()
    });
    let err = scheduler.execute(big).await.unwrap_err();
    assert!(matches!(
        err,
        EngineError::KVPool(KVPoolError::CapacityExhausted(_))
    ));
    assert_eq!(p_pool.usage(), (0, 0));
    assert_eq!(d_pool.usage(), (0, 0));

    drop((cmd_tx, direct_d_tx));
    cancel.cancel();
    scheduler.wait_stopped().await;
    let _ = p_handle.await;
    let _ = d_handle.await;

    // Mixed Scheduler (1 PD Prefill pair + 1 Unified owner) routes stateless requests to PD
    // and persistent sessions strictly to Unified.
    let hub = ControlledTransferHub::new();
    let (pm, p_fwds) = MockModel::new(None);
    let (dm, d_fwds) = MockModel::new(None);
    let pp = MockPool::new(2, 16, 16);
    let dp = MockPool::new(2, 16, 16);
    let (pd_cmd_tx, pd_cmd_rx) = mpsc::unbounded_channel();
    let (pd_reply_tx, pd_reply_rx) = mpsc::unbounded_channel();
    let (p2d_tx, p2d_rx) = mpsc::unbounded_channel();
    let (d2p_tx, d2p_rx) = mpsc::unbounded_channel();
    let (phase_tx, mut phase_rx) = mpsc::unbounded_channel();
    let (uni_cmd_tx, mut uni_cmd_rx) = mpsc::unbounded_channel();
    let (uni_reply_tx, uni_reply_rx) = mpsc::unbounded_channel();

    let (p_backend, p_adapter) = mock_endpoint(&hub);
    let (d_backend, d_adapter) = mock_endpoint(&hub);

    let prefill = PrefillRunner::new(
        pm,
        pp.clone(),
        gpu_policy(),
        p_adapter,
        p_backend,
        PrefillRunnerConfig {
            namespace: NS,
            ..Default::default()
        },
        pd_cmd_rx,
        pd_reply_tx.clone(),
        p2d_tx,
        d2p_rx,
    )
    .unwrap()
    .with_phase_observer(phase_tx.clone());
    let decode = DecodeRunner::new(
        dm,
        dp.clone(),
        gpu_policy(),
        d_adapter,
        d_backend,
        DecodeRunnerConfig {
            namespace: NS,
            ..Default::default()
        },
        p2d_rx,
        d2p_tx,
        pd_reply_tx,
    )
    .unwrap()
    .with_phase_observer(phase_tx);

    let cancel = CancellationToken::new();
    let p_handle = tokio::spawn(prefill.run(cancel.clone()));
    let d_handle = tokio::spawn(decode.run(cancel.clone()));
    let uni_handle = tokio::spawn(async move {
        while let Some(cmd) = uni_cmd_rx.recv().await {
            match cmd {
                RunnerCommand::OpenSession { reply, .. } => {
                    let _ = reply.send(Ok(()));
                }
                RunnerCommand::CloseSession { reply, .. } => {
                    let _ = reply.send(Ok(()));
                }
                RunnerCommand::CancelRequest { .. } => {}
                RunnerCommand::Execute(batch) => {
                    for req in batch {
                        let id = req.assigned_request_id();
                        let _ = uni_reply_tx.send(RunnerReply::Delta(LLMResponse {
                            request_id: id,
                            output: "unified-session".into(),
                        }));
                        let _ = uni_reply_tx.send(RunnerReply::Finished {
                            request_id: id,
                            generated_tokens: 1,
                            result: Ok(()),
                        });
                    }
                }
            }
        }
    });

    let forwarding = LocalForwarder::connect([
        LocalDestination::new(DestinationId(1), NS, pd_cmd_tx, pd_reply_rx)
            .with_role(WorkerRole::Prefill),
        LocalDestination::new(DestinationId(2), NS, uni_cmd_tx, uni_reply_rx)
            .with_role(WorkerRole::Unified),
    ])
    .unwrap();
    let mixed = Scheduler::with_routing(
        cancel.clone(),
        forwarding,
        RoutingConfig {
            namespace: NS,
            ..Default::default()
        },
        RandomPrefixPolicy,
        vec![],
    )
    .unwrap();

    // Persistent session goes to Unified.
    let sid = mixed.open_session().await.unwrap();
    let session_res = mixed
        .execute(SessionRequest::new(Some(sid), "hello".into()))
        .await
        .unwrap();
    assert_eq!(session_res.output, "unified-session");
    mixed.close_session(sid).await.unwrap();
    assert_eq!(p_fwds.load(Ordering::Acquire), 0);

    // Stateless request goes to PD pair.
    let mut stateless_req = SessionRequest::new(None, "a".into());
    stateless_req.sampling = Some(SamplingConfig {
        max_new_tokens: Some(2),
        ..Default::default()
    });
    let stream = Box::pin(mixed.execute_stream(stateless_req).unwrap());
    let ev = wait_phase(&mut phase_rx, |e| {
        matches!(e, PdPhaseEvent::ExportSubmitted { .. })
    })
    .await;
    let PdPhaseEvent::ExportSubmitted { transfer, .. } = ev else {
        unreachable!()
    };
    hub.complete_all(transfer).unwrap();
    let out = collect_scheduler_stream(stream, Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(out, "b c");
    assert_eq!(p_fwds.load(Ordering::Acquire), 1);
    assert_eq!(d_fwds.load(Ordering::Acquire), 1);

    cancel.cancel();
    mixed.wait_stopped().await;
    let _ = p_handle.await;
    let _ = d_handle.await;
    let _ = uni_handle.await;
}

#[tokio::test]
async fn pd_quarantines_failed_transfer_until_drained_and_recovers_cleanly() {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let hub = ControlledTransferHub::new();
    let (p_model, _) = MockModel::new(None);
    let (d_model, d_fwds) = MockModel::new(None);
    let p_pool = MockPool::new(2, 16, 16);
    let d_pool = MockPool::new(2, 16, 16);

    let (p_endpoint, p_adapter) = mock_endpoint(&hub);
    let (d_endpoint, d_adapter) = mock_endpoint(&hub);
    let d_ep_id = d_endpoint.endpoint_id();

    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (reply_tx, reply_rx) = mpsc::unbounded_channel();
    let (p2d_tx, p2d_rx) = mpsc::unbounded_channel();
    let (d2p_tx, d2p_rx) = mpsc::unbounded_channel();
    let (phase_tx, mut phase_rx) = mpsc::unbounded_channel();

    let prefill = PrefillRunner::new(
        p_model,
        p_pool.clone(),
        gpu_policy(),
        p_adapter,
        p_endpoint,
        PrefillRunnerConfig {
            namespace: NS,
            max_pending_exports: 2,
            transfer_config: TransferRuntimeConfig {
                max_active_transfers: 2,
                max_registered_bytes: 1024 * 1024,
            },
        },
        cmd_rx,
        reply_tx.clone(),
        p2d_tx,
        d2p_rx,
    )
    .unwrap()
    .with_phase_observer(phase_tx.clone());

    let decode = DecodeRunner::new(
        d_model,
        d_pool.clone(),
        gpu_policy(),
        d_adapter,
        d_endpoint,
        DecodeRunnerConfig {
            namespace: NS,
            max_pending_imports: 2,
            transfer_config: TransferRuntimeConfig {
                max_active_transfers: 2,
                max_registered_bytes: 1024 * 1024,
            },
        },
        p2d_rx,
        d2p_tx,
        reply_tx,
    )
    .unwrap()
    .with_phase_observer(phase_tx);

    let cancel = CancellationToken::new();
    let p_handle = tokio::spawn(prefill.run(cancel.clone()));
    let d_handle = tokio::spawn(decode.run(cancel.clone()));
    let (scheduler, observer) = build_pd_scheduler(cancel.clone(), cmd_tx, reply_rx);

    // Submit A and wait until transfer is active.
    let mut req_a = SessionRequest::new(None, "a b".to_owned());
    req_a.sampling = Some(SamplingConfig {
        max_new_tokens: Some(3),
        ..Default::default()
    });
    let mut stream_a = Box::pin(scheduler.execute_stream(req_a).unwrap());
    let id_a = observer.last_request_id();
    let ev = wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::ExportSubmitted { request_id, .. } if *request_id == id_a),
    )
    .await;
    let PdPhaseEvent::ExportSubmitted {
        transfer: transfer_a,
        ..
    } = ev
    else {
        unreachable!()
    };
    assert_eq!(p_pool.usage(), (1, 2));

    // Inject non-drained transport failure on source: P MUST quarantine source slots until drained!
    hub.fail(transfer_a, TransferRole::Source, "link reset", false)
        .unwrap();
    tokio::task::yield_now().await;
    tokio::task::yield_now().await;
    assert_eq!(
        p_pool.usage(),
        (1, 2),
        "source slots must stay quarantined until SourceDrained"
    );
    assert!(
        stream_a.next().now_or_never().is_none(),
        "client must not fail before destination aborts and drains"
    );

    // Drain source: P frees its slots and sends HandoffAbort to D.
    hub.drain_source(transfer_a).unwrap();
    // Wait until P releases source state.
    for _ in 0..50 {
        if p_pool.usage() == (0, 0) {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(
        p_pool.usage(),
        (0, 0),
        "P must release source slots once SourceDrained arrives"
    );

    // Drain destination so D completes abort and fails the client exactly once.
    hub.drain_destination(d_ep_id, transfer_a);
    let first = tokio::time::timeout(Duration::from_secs(5), stream_a.next())
        .await
        .expect("timed out waiting for client error")
        .expect("stream closed before error");
    assert!(first.is_err(), "expected transport failure error");
    assert!(
        tokio::time::timeout(Duration::from_secs(1), stream_a.next())
            .await
            .expect("timed out waiting for stream close")
            .is_none(),
        "client must receive exactly one terminal failure"
    );
    assert_eq!(d_fwds.load(Ordering::Acquire), 0);
    assert_eq!(p_pool.usage(), (0, 0));
    assert_eq!(d_pool.usage(), (0, 0));

    // Subsequent healthy request succeeds after recovery!
    let mut req_b = SessionRequest::new(None, "c".to_owned());
    req_b.sampling = Some(SamplingConfig {
        max_new_tokens: Some(2),
        ..Default::default()
    });
    let stream_b = Box::pin(scheduler.execute_stream(req_b).unwrap());
    let id_b = observer.last_request_id();
    let ev_b = wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::ExportSubmitted { request_id, .. } if *request_id == id_b),
    )
    .await;
    let PdPhaseEvent::ExportSubmitted {
        transfer: transfer_b,
        ..
    } = ev_b
    else {
        unreachable!()
    };
    hub.complete_all(transfer_b).unwrap();
    let out_b = collect_scheduler_stream(stream_b, Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(out_b, "d e");
    assert_eq!(p_pool.usage(), (0, 0));
    assert_eq!(d_pool.usage(), (0, 0));

    cancel.cancel();
    scheduler.wait_stopped().await;
    let _ = p_handle.await;
    let _ = d_handle.await;
}

// ---------------------------------------------------------------------------
// Real Qwen3.5 tiny-fixture GPU PD tests (Controlled + Mooncake TCP)
// ---------------------------------------------------------------------------

async fn run_unified_reference<
    T: crate::runner::loader::WeightElement + cutile::core::ElementType,
>(
    model: Arc<crate::runner::model::Qwen3_5ParallelEngine<T>>,
    pool: Arc<crate::runner::model::Qwen3_5ParallelStatePool<T>>,
    prompts: &[(&str, usize)],
) -> Vec<(String, usize)> {
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (reply_tx, mut reply_rx) = mpsc::unbounded_channel();
    let cancel = CancellationToken::new();
    let runner = crate::runner::model_runner::RunnerBuilder::default()
        .with_overlap(false)
        .with_model_factory(move || async move {
            Ok(Arc::try_unwrap(model).unwrap_or_else(|_| panic!("unique")))
        })
        .with_pool_factory(move |_| async move { Ok(pool) })
        .build(cmd_rx, reply_tx)
        .await
        .unwrap();
    let handle = tokio::spawn(runner.run(cancel.clone()));
    let mut results = Vec::new();
    for (idx, &(prompt, max_new)) in prompts.iter().enumerate() {
        let req_id = (idx + 1) as u64;
        let mut req = SessionRequest::new(None, prompt.to_owned()).with_request_id(req_id);
        req.sampling = Some(SamplingConfig {
            max_new_tokens: Some(max_new),
            ..Default::default()
        });
        cmd_tx.send(RunnerCommand::Execute(vec![req])).unwrap();
        let mut out = String::new();
        let gen = loop {
            match reply_rx.recv().await.unwrap() {
                RunnerReply::Delta(r) if r.request_id == req_id => out.push_str(&r.output),
                RunnerReply::Finished {
                    request_id,
                    generated_tokens,
                    result,
                } if request_id == req_id => {
                    result.unwrap();
                    break generated_tokens;
                }
                _ => {}
            }
        };
        results.push((out, gen));
    }
    drop(cmd_tx);
    cancel.cancel();
    let _ = handle.await;
    results
}

#[tokio::test]
#[ignore = "requires QWEN35_TEST_MODEL pointing to tiny fixture"]
async fn qwen3_5_pd_controlled_overlaps_transfer_a_with_real_gpu_prefill_b_and_matches_unified() {
    use crate::runner::model::{
        Qwen3_5ParallelConfig, Qwen3_5ParallelEngine, Qwen3_5ParallelStatePool,
    };
    use cutile::core::bf16;
    use std::path::PathBuf;

    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL").expect("QWEN35_TEST_MODEL"));
    let layout_1 = Qwen3_5ParallelConfig {
        tp_size: 1,
        attention_tp_size: 1,
        ep_size: 1,
    };
    let layout_2 = Qwen3_5ParallelConfig {
        tp_size: 2,
        attention_tp_size: 2,
        ep_size: 2,
    };

    // Build Unified reference on layout (1,1,1) in BF16.
    let prompts = [("hello world", 4usize), ("rust inference", 3usize)];
    let ref_model = Arc::new(
        Qwen3_5ParallelEngine::<bf16>::simulated(&path, 0, layout_1)
            .await
            .unwrap(),
    );
    let mut ref_cfg = ref_model.kv_pool_config(32).unwrap();
    ref_cfg.max_rows = 4;
    ref_cfg.num_slots = 64;
    let ref_pool = Qwen3_5ParallelStatePool::new(&ref_model, ref_cfg)
        .await
        .unwrap();
    let expected = run_unified_reference(ref_model, ref_pool, &prompts).await;

    // 1. Same-layout (1,1,1) -> (1,1,1) with ControlledTransferBackend:
    //    Hold A's transfer while B finishes REAL GPU prefill on P, then match Unified!
    let p_model = Arc::new(
        Qwen3_5ParallelEngine::<bf16>::simulated(&path, 0, layout_1)
            .await
            .unwrap(),
    );
    let d_model = Arc::new(
        Qwen3_5ParallelEngine::<bf16>::simulated(&path, 0, layout_1)
            .await
            .unwrap(),
    );
    let mut cfg = p_model.kv_pool_config(32).unwrap();
    cfg.max_rows = 4;
    cfg.num_slots = 64;
    let p_pool = Qwen3_5ParallelStatePool::new(&p_model, cfg).await.unwrap();
    let d_pool = Qwen3_5ParallelStatePool::new(&d_model, cfg).await.unwrap();
    let p_initial = p_pool.metrics();
    let d_initial = d_pool.metrics();

    let hub = ControlledTransferHub::new();
    let p_backend = hub.endpoint();
    let d_backend = hub.endpoint();
    let slot_bytes = p_model.max_rank_transfer_bytes(32).unwrap();
    let p_staging = HostStagingPool::new_registered(&p_backend, 4, slot_bytes).unwrap();
    let d_staging = HostStagingPool::new_registered(&d_backend, 4, slot_bytes).unwrap();
    let p_adapter = Arc::new(Qwen3_5ShardTransferAdapter::<bf16>::new(
        layout_1,
        layout_1,
        p_staging.clone(),
    ));
    let d_adapter = Arc::new(Qwen3_5ShardTransferAdapter::<bf16>::for_decode(
        layout_1,
        d_staging.clone(),
    ));
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (reply_tx, reply_rx) = mpsc::unbounded_channel();
    let (p2d_tx, p2d_rx) = mpsc::unbounded_channel();
    let (d2p_tx, d2p_rx) = mpsc::unbounded_channel();
    let (phase_tx, mut phase_rx) = mpsc::unbounded_channel();

    let prefill = PrefillRunner::new(
        p_model,
        p_pool.clone(),
        gpu_policy(),
        p_adapter,
        p_backend,
        PrefillRunnerConfig {
            namespace: NS,
            max_pending_exports: 2,
            transfer_config: TransferRuntimeConfig {
                max_active_transfers: 1,
                max_registered_bytes: 64 * 1024 * 1024,
            },
        },
        cmd_rx,
        reply_tx.clone(),
        p2d_tx,
        d2p_rx,
    )
    .unwrap()
    .with_phase_observer(phase_tx.clone());
    let decode = DecodeRunner::new(
        d_model,
        d_pool.clone(),
        gpu_policy(),
        d_adapter,
        d_backend,
        DecodeRunnerConfig {
            namespace: NS,
            max_pending_imports: 2,
            transfer_config: TransferRuntimeConfig {
                max_active_transfers: 2,
                max_registered_bytes: 64 * 1024 * 1024,
            },
        },
        p2d_rx,
        d2p_tx,
        reply_tx,
    )
    .unwrap()
    .with_phase_observer(phase_tx);

    let cancel = CancellationToken::new();
    let p_handle = tokio::spawn(prefill.run(cancel.clone()));
    let d_handle = tokio::spawn(decode.run(cancel.clone()));
    let (scheduler, observer) = build_pd_scheduler(cancel.clone(), cmd_tx, reply_rx);

    let mut req_a = SessionRequest::new(None, prompts[0].0.to_owned());
    req_a.sampling = Some(SamplingConfig {
        max_new_tokens: Some(prompts[0].1),
        ..Default::default()
    });
    let stream_a = Box::pin(scheduler.execute_stream(req_a).unwrap());
    let id_a = observer.last_request_id();

    let ev_a = wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::ExportSubmitted { request_id, .. } if *request_id == id_a),
    )
    .await;
    let PdPhaseEvent::ExportSubmitted {
        transfer: transfer_a,
        ..
    } = ev_a
    else {
        unreachable!()
    };
    assert!(hub.is_pending(transfer_a));
    assert_ne!(
        p_pool.metrics(),
        p_initial,
        "A must hold P slots while held"
    );

    // Submit B while A's transfer is held -> B must finish REAL GPU prefill first!
    let mut req_b = SessionRequest::new(None, prompts[1].0.to_owned());
    req_b.sampling = Some(SamplingConfig {
        max_new_tokens: Some(prompts[1].1),
        ..Default::default()
    });
    let stream_b = Box::pin(scheduler.execute_stream(req_b).unwrap());
    let id_b = observer.last_request_id();
    wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::PrefillGpuDone { request_id, .. } if *request_id == id_b),
    )
    .await;
    assert!(
        hub.is_pending(transfer_a),
        "A must remain held while B completed GPU prefill"
    );

    // Release A, then B; verify exact Unified-matching outputs and 0 leaked pool metrics!
    hub.complete_all(transfer_a).unwrap();
    let ev_b = wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::ExportSubmitted { request_id, .. } if *request_id == id_b),
    )
    .await;
    let PdPhaseEvent::ExportSubmitted {
        transfer: transfer_b,
        ..
    } = ev_b
    else {
        unreachable!()
    };
    hub.complete_all(transfer_b).unwrap();

    let got_a = (
        collect_scheduler_stream(stream_a, Duration::from_secs(60))
            .await
            .unwrap(),
        observer.generated_tokens(id_a),
    );
    let got_b = (
        collect_scheduler_stream(stream_b, Duration::from_secs(60))
            .await
            .unwrap(),
        observer.generated_tokens(id_b),
    );
    assert_eq!(got_a, expected[0], "PD output A must match Unified");
    assert_eq!(got_b, expected[1], "PD output B must match Unified");
    wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::SourceDrained { request_id, .. } if *request_id == id_b),
    )
    .await;
    assert_eq!(p_pool.metrics(), p_initial);
    assert_eq!(d_pool.metrics(), d_initial);
    assert_eq!(p_staging.used_slots(), 0);
    assert_eq!(d_staging.used_slots(), 0);

    cancel.cancel();
    scheduler.wait_stopped().await;
    let _ = p_handle.await;
    let _ = d_handle.await;

    // 2. Cross-layout FP32 oracle: P (1,1,1) -> D (2,2,2) and P (2,2,2) -> D (1,1,1).
    let fp32_ref_model = Arc::new(
        Qwen3_5ParallelEngine::<f32>::simulated(&path, 0, layout_1)
            .await
            .unwrap(),
    );
    let mut fp32_cfg = fp32_ref_model.kv_pool_config(32).unwrap();
    fp32_cfg.max_rows = 4;
    fp32_cfg.num_slots = 64;
    let fp32_ref_pool = Qwen3_5ParallelStatePool::new(&fp32_ref_model, fp32_cfg)
        .await
        .unwrap();
    let fp32_expected = run_unified_reference(fp32_ref_model, fp32_ref_pool, &[prompts[0]]).await;

    for (src_l, dst_l) in [(layout_1, layout_2), (layout_2, layout_1)] {
        let pm = Arc::new(
            Qwen3_5ParallelEngine::<f32>::simulated(&path, 0, src_l)
                .await
                .unwrap(),
        );
        let dm = Arc::new(
            Qwen3_5ParallelEngine::<f32>::simulated(&path, 0, dst_l)
                .await
                .unwrap(),
        );
        let mut pc = pm.kv_pool_config(32).unwrap();
        pc.max_rows = 4;
        pc.num_slots = 64;
        let mut dc = dm.kv_pool_config(32).unwrap();
        dc.max_rows = 4;
        dc.num_slots = 64;
        let pp = Qwen3_5ParallelStatePool::new(&pm, pc).await.unwrap();
        let dp = Qwen3_5ParallelStatePool::new(&dm, dc).await.unwrap();
        let pp_init = pp.metrics();
        let dp_init = dp.metrics();
        let hub = ControlledTransferHub::new();
        let p_backend = hub.endpoint();
        let d_backend = hub.endpoint();
        let p_staging = HostStagingPool::new_registered(
            &p_backend,
            4 * src_l.tp_size,
            pm.max_rank_transfer_bytes(32).unwrap(),
        )
        .unwrap();
        let d_staging = HostStagingPool::new_registered(
            &d_backend,
            4 * dst_l.tp_size,
            dm.max_rank_transfer_bytes(32).unwrap(),
        )
        .unwrap();
        let p_adapter = Arc::new(Qwen3_5ShardTransferAdapter::<f32>::new(
            src_l,
            dst_l,
            p_staging.clone(),
        ));
        let d_adapter = Arc::new(Qwen3_5ShardTransferAdapter::<f32>::for_decode(
            dst_l,
            d_staging.clone(),
        ));
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let (reply_tx, reply_rx) = mpsc::unbounded_channel();
        let (p2d_tx, p2d_rx) = mpsc::unbounded_channel();
        let (d2p_tx, d2p_rx) = mpsc::unbounded_channel();
        let (phase_tx, mut phase_rx) = mpsc::unbounded_channel();
        let prefill = PrefillRunner::new(
            pm,
            pp.clone(),
            gpu_policy(),
            p_adapter,
            p_backend,
            PrefillRunnerConfig {
                namespace: NS,
                ..Default::default()
            },
            cmd_rx,
            reply_tx.clone(),
            p2d_tx,
            d2p_rx,
        )
        .unwrap()
        .with_phase_observer(phase_tx.clone());
        let decode = DecodeRunner::new(
            dm,
            dp.clone(),
            gpu_policy(),
            d_adapter,
            d_backend,
            DecodeRunnerConfig {
                namespace: NS,
                ..Default::default()
            },
            p2d_rx,
            d2p_tx,
            reply_tx,
        )
        .unwrap()
        .with_phase_observer(phase_tx);
        let cancel = CancellationToken::new();
        let ph = tokio::spawn(prefill.run(cancel.clone()));
        let dh = tokio::spawn(decode.run(cancel.clone()));
        let (scheduler, observer) = build_pd_scheduler(cancel.clone(), cmd_tx, reply_rx);

        let mut req = SessionRequest::new(None, prompts[0].0.to_owned());
        req.sampling = Some(SamplingConfig {
            max_new_tokens: Some(prompts[0].1),
            ..Default::default()
        });
        let stream = Box::pin(scheduler.execute_stream(req).unwrap());
        let req_id = observer.last_request_id();
        let ev = wait_phase(&mut phase_rx, |e| {
            matches!(e, PdPhaseEvent::ExportSubmitted { request_id, .. } if *request_id == req_id)
        })
        .await;
        let PdPhaseEvent::ExportSubmitted { transfer, .. } = ev else {
            unreachable!()
        };
        hub.complete_all(transfer).unwrap();
        let got = (
            collect_scheduler_stream(stream, Duration::from_secs(60))
                .await
                .unwrap(),
            observer.generated_tokens(req_id),
        );
        assert_eq!(
            got, fp32_expected[0],
            "FP32 cross-layout PD {:?}->{:?}",
            src_l, dst_l
        );
        wait_phase(&mut phase_rx, |e| {
            matches!(e, PdPhaseEvent::SourceDrained { request_id, .. } if *request_id == req_id)
        })
        .await;
        assert_eq!(pp.metrics(), pp_init);
        assert_eq!(dp.metrics(), dp_init);
        assert_eq!(p_staging.used_slots(), 0);
        assert_eq!(d_staging.used_slots(), 0);
        cancel.cancel();
        scheduler.wait_stopped().await;
        let _ = ph.await;
        let _ = dh.await;
    }
}

#[cfg(feature = "mooncake")]
#[tokio::test]
#[ignore = "requires QWEN35_TEST_MODEL pointing to tiny fixture and built Mooncake libtransfer_engine.so"]
async fn qwen3_5_pd_mooncake_tcp_matches_unified() {
    use crate::runner::{
        model::{Qwen3_5ParallelConfig, Qwen3_5ParallelEngine, Qwen3_5ParallelStatePool},
        transfer::{MooncakeConfig, MooncakeTransferBackend},
    };
    use cutile::core::bf16;
    use std::path::PathBuf;

    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL").expect("QWEN35_TEST_MODEL"));
    let layout = Qwen3_5ParallelConfig {
        tp_size: 2,
        attention_tp_size: 2,
        ep_size: 2,
    };
    let prompts = [("hello world", 4usize), ("rust inference", 1usize)];

    let ref_model = Arc::new(
        Qwen3_5ParallelEngine::<bf16>::simulated(&path, 0, layout)
            .await
            .unwrap(),
    );
    let mut cfg = ref_model.kv_pool_config(32).unwrap();
    cfg.max_rows = 4;
    cfg.num_slots = 64;
    let ref_pool = Qwen3_5ParallelStatePool::new(&ref_model, cfg)
        .await
        .unwrap();
    let expected = run_unified_reference(ref_model, ref_pool, &prompts).await;

    let p_model = Arc::new(
        Qwen3_5ParallelEngine::<bf16>::simulated(&path, 0, layout)
            .await
            .unwrap(),
    );
    let d_model = Arc::new(
        Qwen3_5ParallelEngine::<bf16>::simulated(&path, 0, layout)
            .await
            .unwrap(),
    );
    let p_pool = Qwen3_5ParallelStatePool::new(&p_model, cfg).await.unwrap();
    let d_pool = Qwen3_5ParallelStatePool::new(&d_model, cfg).await.unwrap();
    let p_init = p_pool.metrics();
    let d_init = d_pool.metrics();

    let p_backend = MooncakeTransferBackend::new(MooncakeConfig::default()).unwrap();
    let d_backend = MooncakeTransferBackend::new(MooncakeConfig::default()).unwrap();
    let slot_bytes = p_model.max_rank_transfer_bytes(32).unwrap();
    let p_staging = crate::runner::transfer::HostStagingPool::new_registered(
        &p_backend,
        4 * layout.tp_size,
        slot_bytes,
    )
    .unwrap();
    let d_staging = crate::runner::transfer::HostStagingPool::new_registered(
        &d_backend,
        4 * layout.tp_size,
        slot_bytes,
    )
    .unwrap();
    let p_adapter = Arc::new(Qwen3_5ShardTransferAdapter::<bf16>::new(
        layout,
        layout,
        p_staging.clone(),
    ));
    let d_adapter = Arc::new(Qwen3_5ShardTransferAdapter::<bf16>::for_decode(
        layout,
        d_staging.clone(),
    ));

    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (reply_tx, reply_rx) = mpsc::unbounded_channel();
    let (p2d_tx, p2d_rx) = mpsc::unbounded_channel();
    let (d2p_tx, d2p_rx) = mpsc::unbounded_channel();
    let (phase_tx, mut phase_rx) = mpsc::unbounded_channel();

    let prefill = PrefillRunner::new(
        p_model,
        p_pool.clone(),
        gpu_policy(),
        p_adapter,
        p_backend,
        PrefillRunnerConfig {
            namespace: NS,
            ..Default::default()
        },
        cmd_rx,
        reply_tx.clone(),
        p2d_tx,
        d2p_rx,
    )
    .unwrap()
    .with_phase_observer(phase_tx.clone());
    let decode = DecodeRunner::new(
        d_model,
        d_pool.clone(),
        gpu_policy(),
        d_adapter,
        d_backend,
        DecodeRunnerConfig {
            namespace: NS,
            ..Default::default()
        },
        p2d_rx,
        d2p_tx,
        reply_tx,
    )
    .unwrap()
    .with_phase_observer(phase_tx);

    let cancel = CancellationToken::new();
    let p_handle = tokio::spawn(prefill.run(cancel.clone()));
    let d_handle = tokio::spawn(decode.run(cancel.clone()));
    let (scheduler, observer) = build_pd_scheduler(cancel.clone(), cmd_tx, reply_rx);

    for (idx, &(prompt, max_new)) in prompts.iter().enumerate() {
        let mut req = SessionRequest::new(None, prompt.to_owned());
        req.sampling = Some(SamplingConfig {
            max_new_tokens: Some(max_new),
            ..Default::default()
        });
        let res = scheduler.execute(req).await.unwrap();
        assert_eq!(
            (res.output, observer.generated_tokens(res.request_id)),
            expected[idx],
            "Mooncake TCP PD output mismatch for prompt {idx}"
        );
        wait_phase(&mut phase_rx, |e| {
            matches!(e, PdPhaseEvent::SourceDrained { request_id, .. } if *request_id == res.request_id)
        })
        .await;
    }

    assert_eq!(p_pool.metrics(), p_init);
    assert_eq!(d_pool.metrics(), d_init);
    assert_eq!(p_staging.used_slots(), 0);
    assert_eq!(d_staging.used_slots(), 0);

    cancel.cancel();
    scheduler.wait_stopped().await;
    let _ = p_handle.await;
    let _ = d_handle.await;
}

#[tokio::test]
async fn pd_ignores_duplicate_and_stale_control_and_transfer_events() {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let hub = ControlledTransferHub::new();
    let (p_model, _) = MockModel::new(None);
    let (d_model, _) = MockModel::new(None);
    let p_pool = MockPool::new(2, 16, 16);
    let d_pool = MockPool::new(2, 16, 16);

    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (reply_tx, reply_rx) = mpsc::unbounded_channel();
    let (p2d_tx, p2d_rx) = mpsc::unbounded_channel();
    let (d2p_tx, d2p_rx) = mpsc::unbounded_channel();
    let (phase_tx, mut phase_rx) = mpsc::unbounded_channel();

    let p2d_inject = p2d_tx.clone();
    let d2p_inject = d2p_tx.clone();
    let (p_backend, p_adapter) = mock_endpoint(&hub);
    let (d_backend, d_adapter) = mock_endpoint(&hub);

    let prefill = PrefillRunner::new(
        p_model,
        p_pool.clone(),
        gpu_policy(),
        p_adapter,
        p_backend,
        PrefillRunnerConfig {
            namespace: NS,
            ..Default::default()
        },
        cmd_rx,
        reply_tx.clone(),
        p2d_tx,
        d2p_rx,
    )
    .unwrap()
    .with_phase_observer(phase_tx.clone());
    let decode = DecodeRunner::new(
        d_model,
        d_pool.clone(),
        gpu_policy(),
        d_adapter,
        d_backend,
        DecodeRunnerConfig {
            namespace: NS,
            ..Default::default()
        },
        p2d_rx,
        d2p_tx,
        reply_tx,
    )
    .unwrap()
    .with_phase_observer(phase_tx);

    let cancel = CancellationToken::new();
    let p_handle = tokio::spawn(prefill.run(cancel.clone()));
    let d_handle = tokio::spawn(decode.run(cancel.clone()));
    let (scheduler, observer) = build_pd_scheduler(cancel.clone(), cmd_tx, reply_rx);

    // Inject stale control messages for unknown transfer IDs before any real request.
    p2d_inject
        .send(PdControlToDecode::HandoffAbort {
            transfer: TransferId(999),
            reason: "stale abort".into(),
        })
        .unwrap();
    d2p_inject
        .send(PdControlToPrefill::HandoffRejected {
            transfer: TransferId(999),
            error: EngineError::Internal("stale reject".into()),
        })
        .unwrap();

    let mut req = SessionRequest::new(None, "a b".to_owned());
    req.sampling = Some(SamplingConfig {
        max_new_tokens: Some(3),
        ..Default::default()
    });
    let stream = Box::pin(scheduler.execute_stream(req).unwrap());
    let req_id = observer.last_request_id();
    let ev = wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::ExportSubmitted { request_id, .. } if *request_id == req_id),
    )
    .await;
    let PdPhaseEvent::ExportSubmitted { transfer, .. } = ev else {
        unreachable!()
    };

    // Inject duplicate HandoffOffer for the already-pending transfer ID, plus duplicate
    // HandoffRejected after P already submitted the transfer.
    p2d_inject
        .send(PdControlToDecode::HandoffOffer {
            request_id: req_id,
            transfer,
            namespace: NS,
            manifest: TransferManifest {
                transfer,
                namespace: NS,
                schema_version: 1,
                layout_tag: "mock-v1".into(),
                blocks: vec![],
            },
            prompt_tokens: vec![1, 2],
            first_token: 3,
            sampling: SamplingConfig {
                max_new_tokens: Some(3),
                ..Default::default()
            },
        })
        .unwrap();
    d2p_inject
        .send(PdControlToPrefill::HandoffRejected {
            transfer,
            error: EngineError::Internal("duplicate late reject".into()),
        })
        .unwrap();
    tokio::task::yield_now().await;

    // Complete the real transfer; duplicate/stale events must not disturb completion.
    hub.complete_all(transfer).unwrap();
    let out = collect_scheduler_stream(stream, Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(out, "c d e");
    assert_eq!(observer.generated_tokens(req_id), 3);

    // Late abort after completion is ignored cleanly.
    p2d_inject
        .send(PdControlToDecode::HandoffAbort {
            transfer,
            reason: "late abort after finish".into(),
        })
        .unwrap();
    wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::SourceDrained { request_id, .. } if *request_id == req_id),
    )
    .await;
    assert_eq!(p_pool.usage(), (0, 0));
    assert_eq!(d_pool.usage(), (0, 0));

    drop((p2d_inject, d2p_inject));
    cancel.cancel();
    scheduler.wait_stopped().await;
    let _ = p_handle.await;
    let _ = d_handle.await;
}

#[tokio::test]
async fn pd_partial_failure_isolates_failed_request_while_peer_succeeds() {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let hub = ControlledTransferHub::new();
    let (p_model, _) = MockModel::new(None);
    let (d_model, _) = MockModel::new(None);
    let p_pool = MockPool::new(4, 32, 16);
    let d_pool = MockPool::new(4, 32, 16);

    let (p_endpoint, p_adapter) = mock_endpoint(&hub);
    let (d_endpoint, d_adapter) = mock_endpoint(&hub);
    let d_ep_id = d_endpoint.endpoint_id();

    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (reply_tx, reply_rx) = mpsc::unbounded_channel();
    let (p2d_tx, p2d_rx) = mpsc::unbounded_channel();
    let (d2p_tx, d2p_rx) = mpsc::unbounded_channel();
    let (phase_tx, mut phase_rx) = mpsc::unbounded_channel();

    let prefill = PrefillRunner::new(
        p_model,
        p_pool.clone(),
        gpu_policy(),
        p_adapter,
        p_endpoint,
        PrefillRunnerConfig {
            namespace: NS,
            max_pending_exports: 4,
            transfer_config: TransferRuntimeConfig {
                max_active_transfers: 2,
                max_registered_bytes: 1024 * 1024,
            },
        },
        cmd_rx,
        reply_tx.clone(),
        p2d_tx,
        d2p_rx,
    )
    .unwrap()
    .with_phase_observer(phase_tx.clone());
    let decode = DecodeRunner::new(
        d_model,
        d_pool.clone(),
        gpu_policy(),
        d_adapter,
        d_endpoint,
        DecodeRunnerConfig {
            namespace: NS,
            max_pending_imports: 4,
            transfer_config: TransferRuntimeConfig {
                max_active_transfers: 2,
                max_registered_bytes: 1024 * 1024,
            },
        },
        p2d_rx,
        d2p_tx,
        reply_tx,
    )
    .unwrap()
    .with_phase_observer(phase_tx);

    let cancel = CancellationToken::new();
    let p_handle = tokio::spawn(prefill.run(cancel.clone()));
    let d_handle = tokio::spawn(decode.run(cancel.clone()));
    let (scheduler, observer) = build_pd_scheduler(cancel.clone(), cmd_tx, reply_rx);

    let mut req_a = SessionRequest::new(None, "a b".to_owned());
    req_a.sampling = Some(SamplingConfig {
        max_new_tokens: Some(3),
        ..Default::default()
    });
    let stream_a = Box::pin(scheduler.execute_stream(req_a).unwrap());
    let id_a = observer.last_request_id();

    let mut req_b = SessionRequest::new(None, "d".to_owned());
    req_b.sampling = Some(SamplingConfig {
        max_new_tokens: Some(2),
        ..Default::default()
    });
    let stream_b = Box::pin(scheduler.execute_stream(req_b).unwrap());
    let id_b = observer.last_request_id();

    let mut transfer_a = None;
    let mut transfer_b = None;
    while transfer_a.is_none() || transfer_b.is_none() {
        let ev = wait_phase(&mut phase_rx, |e| {
            matches!(e, PdPhaseEvent::ExportSubmitted { .. })
        })
        .await;
        if let PdPhaseEvent::ExportSubmitted {
            request_id,
            transfer,
        } = ev
        {
            if request_id == id_a {
                transfer_a = Some(transfer);
            } else if request_id == id_b {
                transfer_b = Some(transfer);
            }
        }
    }
    let transfer_a = transfer_a.unwrap();
    let transfer_b = transfer_b.unwrap();

    // Fail A while B succeeds concurrently.
    hub.fail(
        transfer_a,
        TransferRole::Source,
        "partial link error",
        false,
    )
    .unwrap();
    hub.drain_source(transfer_a).unwrap();
    hub.drain_destination(d_ep_id, transfer_a);
    hub.complete_all(transfer_b).unwrap();

    assert!(
        collect_scheduler_stream(stream_a, Duration::from_secs(5))
            .await
            .is_err(),
        "failed request A must error"
    );
    let out_b = collect_scheduler_stream(stream_b, Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(out_b, "e f");
    assert_eq!(observer.generated_tokens(id_b), 2);
    wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::SourceDrained { request_id, .. } if *request_id == id_b),
    )
    .await;
    assert_eq!(p_pool.usage(), (0, 0));
    assert_eq!(d_pool.usage(), (0, 0));

    cancel.cancel();
    scheduler.wait_stopped().await;
    let _ = p_handle.await;
    let _ = d_handle.await;
}

#[tokio::test]
async fn pd_cancellation_and_tcp_peer_disconnect_release_all_resources() {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;

    // Full TCP control + Scheduler forwarder + peer handshake validation + peer disconnect recovery.
    let hub = ControlledTransferHub::new();
    let (p_model, _) = MockModel::new(None);
    let (d_model, _) = MockModel::new(None);
    let p_pool = MockPool::new(4, 32, 16);
    let d_pool = MockPool::new(4, 32, 16);

    let d_cancel = CancellationToken::new();
    let p_cancel = CancellationToken::new();
    let r_cancel = CancellationToken::new();

    let d_info = PdPeerInfo {
        tp_size: 2,
        attention_tp_size: 2,
        ep_size: 2,
        dtype: "bf16".into(),
        namespace: NS,
    };
    let d_tcp = TcpDecodeServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        d_info.clone(),
        d_cancel.clone(),
    )
    .await
    .unwrap();

    // Mismatched dtype handshake must be rejected immediately.
    let bad_info = PdPeerInfo {
        dtype: "f32".into(),
        ..d_info.clone()
    };
    assert!(TcpPrefillServer::bind_and_connect(
        "127.0.0.1:0".parse().unwrap(),
        d_tcp.local_addr,
        bad_info,
        p_cancel.clone(),
    )
    .await
    .is_err());

    let p_info = PdPeerInfo {
        tp_size: 1,
        attention_tp_size: 1,
        ep_size: 1,
        dtype: "bf16".into(),
        namespace: NS,
    };
    let p_tcp = TcpPrefillServer::bind_and_connect(
        "127.0.0.1:0".parse().unwrap(),
        d_tcp.local_addr,
        p_info,
        p_cancel.clone(),
    )
    .await
    .unwrap();
    assert_eq!(p_tcp.decode_peer, d_info);

    let (p_backend, p_adapter) = mock_endpoint(&hub);
    let (d_backend, d_adapter) = mock_endpoint(&hub);
    let (phase_tx, mut phase_rx) = mpsc::unbounded_channel();
    let prefill = PrefillRunner::new(
        p_model,
        p_pool.clone(),
        gpu_policy(),
        p_adapter,
        p_backend,
        PrefillRunnerConfig {
            namespace: NS,
            ..Default::default()
        },
        p_tcp.command_rx,
        p_tcp.reply_tx,
        p_tcp.control_tx,
        p_tcp.control_rx,
    )
    .unwrap()
    .with_phase_observer(phase_tx.clone());
    let decode = DecodeRunner::new(
        d_model,
        d_pool.clone(),
        gpu_policy(),
        d_adapter,
        d_backend,
        DecodeRunnerConfig {
            namespace: NS,
            ..Default::default()
        },
        d_tcp.control_rx,
        d_tcp.control_tx,
        d_tcp.reply_tx,
    )
    .unwrap()
    .with_phase_observer(phase_tx);

    let p_handle = tokio::spawn(prefill.run(p_cancel.clone()));
    let d_handle = tokio::spawn(decode.run(d_cancel.clone()));

    let observer = Arc::new(PdTestObserver::default());
    let forwarding = TcpPdForwarder::connect_pair(
        DestinationId(1),
        NS,
        p_tcp.local_addr,
        d_tcp.local_addr,
        r_cancel.clone(),
    )
    .await
    .unwrap();
    let scheduler = Scheduler::with_routing(
        r_cancel.clone(),
        forwarding,
        RoutingConfig {
            namespace: NS,
            ..Default::default()
        },
        RandomPrefixPolicy,
        vec![observer.clone()],
    )
    .unwrap();

    // Healthy request over real TCP control + Scheduler.
    let mut req1 = SessionRequest::new(None, "a b".to_owned());
    req1.sampling = Some(SamplingConfig {
        max_new_tokens: Some(3),
        ..Default::default()
    });
    let stream1 = Box::pin(scheduler.execute_stream(req1).unwrap());
    let id1 = observer.last_request_id();
    let ev1 = wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::ExportSubmitted { request_id, .. } if *request_id == id1),
    )
    .await;
    let PdPhaseEvent::ExportSubmitted { transfer: t1, .. } = ev1 else {
        unreachable!()
    };
    hub.complete_all(t1).unwrap();
    let out1 = collect_scheduler_stream(stream1, Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(out1, "c d e");
    assert_eq!(observer.generated_tokens(id1), 3);
    wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::SourceDrained { request_id, .. } if *request_id == id1),
    )
    .await;
    assert_eq!(p_pool.usage(), (0, 0));
    assert_eq!(d_pool.usage(), (0, 0));

    // Mid-transfer Decode disconnect: submit req2, hold transfer, kill Decode side ->
    // Router must fail req2 cleanly and Prefill must release slots once drained!
    let mut req2 = SessionRequest::new(None, "c".to_owned());
    req2.sampling = Some(SamplingConfig {
        max_new_tokens: Some(3),
        ..Default::default()
    });
    let stream2 = Box::pin(scheduler.execute_stream(req2).unwrap());
    let id2 = observer.last_request_id();
    let ev2 = wait_phase(
        &mut phase_rx,
        |e| matches!(e, PdPhaseEvent::ExportSubmitted { request_id, .. } if *request_id == id2),
    )
    .await;
    let PdPhaseEvent::ExportSubmitted { transfer: t2, .. } = ev2 else {
        unreachable!()
    };
    d_cancel.cancel();
    let _ = d_handle.await;
    d_tcp.task.abort();

    // Router immediately observes Decode disconnect and fails req2.
    assert!(
        collect_scheduler_stream(stream2, Duration::from_secs(5))
            .await
            .is_err(),
        "mid-transfer Decode disconnect must fail in-flight request"
    );
    // Drain aborted source transfer on P and cancel P cleanly; both pools must reach (0, 0).
    let _ = hub.drain_source(t2);
    p_cancel.cancel();
    let _ = p_handle.await;
    p_tcp.task.abort();
    r_cancel.cancel();
    scheduler.wait_stopped().await;
    assert_eq!(p_pool.usage(), (0, 0));
    assert_eq!(d_pool.usage(), (0, 0));
}

#[cfg(feature = "mooncake")]
#[tokio::test]
#[ignore = "requires QWEN35_TEST_MODEL pointing to tiny fixture and built Mooncake libtransfer_engine.so"]
async fn qwen3_5_pd_mooncake_tcp_cross_layout_matrix_matches_unified() {
    use crate::runner::{
        model::{Qwen3_5ParallelConfig, Qwen3_5ParallelEngine, Qwen3_5ParallelStatePool},
        transfer::{MooncakeConfig, MooncakeTransferBackend},
    };
    use std::path::PathBuf;

    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL").expect("QWEN35_TEST_MODEL"));
    let layout_1 = Qwen3_5ParallelConfig {
        tp_size: 1,
        attention_tp_size: 1,
        ep_size: 1,
    };
    let layout_2 = Qwen3_5ParallelConfig {
        tp_size: 2,
        attention_tp_size: 2,
        ep_size: 2,
    };
    let prompts = [("hello world", 4usize), ("rust inference", 3usize)];

    // FP32 Unified baseline for exact cross-layout comparison.
    let ref_model = Arc::new(
        Qwen3_5ParallelEngine::<f32>::simulated(&path, 0, layout_1)
            .await
            .unwrap(),
    );
    let mut ref_cfg = ref_model.kv_pool_config(32).unwrap();
    ref_cfg.max_rows = 4;
    ref_cfg.num_slots = 64;
    let ref_pool = Qwen3_5ParallelStatePool::new(&ref_model, ref_cfg)
        .await
        .unwrap();
    let expected = run_unified_reference(ref_model, ref_pool, &prompts).await;

    for (src_l, dst_l) in [(layout_1, layout_2), (layout_2, layout_1)] {
        let pm = Arc::new(
            Qwen3_5ParallelEngine::<f32>::simulated(&path, 0, src_l)
                .await
                .unwrap(),
        );
        let dm = Arc::new(
            Qwen3_5ParallelEngine::<f32>::simulated(&path, 0, dst_l)
                .await
                .unwrap(),
        );
        let mut pc = pm.kv_pool_config(32).unwrap();
        pc.max_rows = 4;
        pc.num_slots = 64;
        let mut dc = dm.kv_pool_config(32).unwrap();
        dc.max_rows = 4;
        dc.num_slots = 64;
        let pp = Qwen3_5ParallelStatePool::new(&pm, pc).await.unwrap();
        let dp = Qwen3_5ParallelStatePool::new(&dm, dc).await.unwrap();
        let pp_init = pp.metrics();
        let dp_init = dp.metrics();

        let cancel = CancellationToken::new();
        let d_info = PdPeerInfo {
            tp_size: dst_l.tp_size,
            attention_tp_size: dst_l.attention_tp_size,
            ep_size: dst_l.ep_size,
            dtype: "f32".into(),
            namespace: NS,
        };
        let d_tcp = TcpDecodeServer::bind("127.0.0.1:0".parse().unwrap(), d_info, cancel.clone())
            .await
            .unwrap();
        let p_info = PdPeerInfo {
            tp_size: src_l.tp_size,
            attention_tp_size: src_l.attention_tp_size,
            ep_size: src_l.ep_size,
            dtype: "f32".into(),
            namespace: NS,
        };
        let p_tcp = TcpPrefillServer::bind_and_connect(
            "127.0.0.1:0".parse().unwrap(),
            d_tcp.local_addr,
            p_info,
            cancel.clone(),
        )
        .await
        .unwrap();
        let discovered_dst = Qwen3_5ParallelConfig {
            tp_size: p_tcp.decode_peer.tp_size,
            attention_tp_size: p_tcp.decode_peer.attention_tp_size,
            ep_size: p_tcp.decode_peer.ep_size,
        };
        assert_eq!(
            (
                discovered_dst.tp_size,
                discovered_dst.attention_tp_size,
                discovered_dst.ep_size
            ),
            (dst_l.tp_size, dst_l.attention_tp_size, dst_l.ep_size)
        );

        let p_backend = MooncakeTransferBackend::new(MooncakeConfig::default()).unwrap();
        let d_backend = MooncakeTransferBackend::new(MooncakeConfig::default()).unwrap();
        let p_staging = HostStagingPool::new_registered(
            &p_backend,
            4 * src_l.tp_size,
            pm.max_rank_transfer_bytes(32).unwrap(),
        )
        .unwrap();
        let d_staging = HostStagingPool::new_registered(
            &d_backend,
            4 * dst_l.tp_size,
            dm.max_rank_transfer_bytes(32).unwrap(),
        )
        .unwrap();
        let p_adapter = Arc::new(Qwen3_5ShardTransferAdapter::<f32>::new(
            src_l,
            discovered_dst,
            p_staging.clone(),
        ));
        let d_adapter = Arc::new(Qwen3_5ShardTransferAdapter::<f32>::for_decode(
            dst_l,
            d_staging.clone(),
        ));
        let (phase_tx, mut phase_rx) = mpsc::unbounded_channel();

        let prefill = PrefillRunner::new(
            pm,
            pp.clone(),
            gpu_policy(),
            p_adapter,
            p_backend,
            PrefillRunnerConfig {
                namespace: NS,
                ..Default::default()
            },
            p_tcp.command_rx,
            p_tcp.reply_tx,
            p_tcp.control_tx,
            p_tcp.control_rx,
        )
        .unwrap()
        .with_phase_observer(phase_tx.clone());
        let decode = DecodeRunner::new(
            dm,
            dp.clone(),
            gpu_policy(),
            d_adapter,
            d_backend,
            DecodeRunnerConfig {
                namespace: NS,
                ..Default::default()
            },
            d_tcp.control_rx,
            d_tcp.control_tx,
            d_tcp.reply_tx,
        )
        .unwrap()
        .with_phase_observer(phase_tx);

        let ph = tokio::spawn(prefill.run(cancel.clone()));
        let dh = tokio::spawn(decode.run(cancel.clone()));
        let observer = Arc::new(PdTestObserver::default());
        let forwarding = TcpPdForwarder::connect_pair(
            DestinationId(1),
            NS,
            p_tcp.local_addr,
            d_tcp.local_addr,
            cancel.clone(),
        )
        .await
        .unwrap();
        let scheduler = Scheduler::with_routing(
            cancel.clone(),
            forwarding,
            RoutingConfig {
                namespace: NS,
                ..Default::default()
            },
            RandomPrefixPolicy,
            vec![observer.clone()],
        )
        .unwrap();

        for (idx, &(prompt, max_new)) in prompts.iter().enumerate() {
            let mut req = SessionRequest::new(None, prompt.to_owned());
            req.sampling = Some(SamplingConfig {
                max_new_tokens: Some(max_new),
                ..Default::default()
            });
            let res = scheduler.execute(req).await.unwrap();
            assert_eq!(
                (res.output, observer.generated_tokens(res.request_id)),
                expected[idx],
                "Mooncake TCP cross-layout {:?}->{:?} mismatch on prompt {idx}",
                src_l,
                dst_l
            );
            wait_phase(&mut phase_rx, |e| {
                matches!(e, PdPhaseEvent::SourceDrained { request_id, .. } if *request_id == res.request_id)
            })
            .await;
        }
        assert_eq!(pp.metrics(), pp_init);
        assert_eq!(dp.metrics(), dp_init);
        assert_eq!(p_staging.used_slots(), 0);
        assert_eq!(d_staging.used_slots(), 0);

        cancel.cancel();
        scheduler.wait_stopped().await;
        let _ = ph.await;
        let _ = dh.await;
        p_tcp.task.abort();
        d_tcp.task.abort();
    }
}
