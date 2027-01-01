//! Shared construction of the Qwen3.5 engine stack for the server binary and
//! the live comparison test. Mirrors the W15 bench wiring: one ModelRunner +
//! state pool behind a Scheduler with bounded admission, bounded stream
//! buffering and cancel-on-drop enabled.
//!
//! Two execution paths:
//! - single GPU (`tp_size == 1`, no `--simulate`): Qwen3_5Engine +
//!   Qwen3_5StatePool, optional CUDA Graphs and MTP speculative serving;
//! - parallel (`tp_size > 1` or `--simulate`): Qwen3_5ParallelEngine +
//!   Qwen3_5ParallelStatePool, one process driving all ranks (physical NCCL
//!   with `--features nccl`, or single-GPU logical-rank simulation). No CUDA
//!   Graphs / MTP on this path (engine limitation, validated at CLI parse).

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result};
use cuda_async::scheduling_policies::{SchedulingPolicy, SingleStream};
use cutile::{core::bf16, cuda_core::Context, tensor::Tensor};
use engine::runner::kv_pool::{KVPool, KVPoolMetrics};
use engine::runner::model::speculative::{
    SpeculativeModel, SpeculativeSessionHandle, SpeculativeStepOutput, SpeculativeStepRequest,
};
use engine::runner::model::{
    CausalModel, Qwen3_5Engine, Qwen3_5ParallelConfig, Qwen3_5ParallelEngine,
    Qwen3_5ParallelStatePool, Qwen3_5StatePool,
};
use engine::runner::model_runner::RunnerBuilder;
use engine::scheduler::{
    CacheNamespace, DestinationId, LeastLoadedPolicy, LocalDestination, LocalForwarder,
    RoutingConfig, Scheduler,
};
use futures::future::BoxFuture;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::backend::{stats_observer, EngineBackend};

pub struct EngineOptions {
    pub model_dir: PathBuf,
    pub model_name: String,
    pub max_seq_len: usize,
    pub max_rows: usize,
    pub max_in_flight: usize,
    pub chunk_budget: usize,
    pub max_stream_buffer: usize,
    pub cuda_graph: bool,
    /// MTP draft steps K per speculative round (0 = plain greedy serving).
    pub mtp_draft_steps: usize,
    /// Total stage TP rank count (1 = single-GPU path).
    pub tp_size: usize,
    /// Attention TP width (0 = default to `tp_size`).
    pub attention_tp_size: usize,
    /// Expert parallel width.
    pub ep_size: usize,
    /// CUDA device ordinals, one per physical rank.
    pub devices: Vec<usize>,
    /// Single-GPU logical-rank simulation (host reduction, not NCCL).
    pub simulate: bool,
}

impl EngineOptions {
    pub fn is_parallel(&self) -> bool {
        self.tp_size > 1 || self.simulate
    }
}

pub struct EngineHandle {
    pub backend: Arc<EngineBackend>,
    pub scheduler: Scheduler,
    pub cancel: CancellationToken,
    pub runner_task: tokio::task::JoinHandle<()>,
    pub initial_pool: KVPoolMetrics,
    pool_metrics: Arc<dyn Fn() -> KVPoolMetrics + Send + Sync>,
}

impl EngineHandle {
    /// Aggregate KV pool metrics (summed over ranks in the parallel path).
    pub fn pool_metrics(&self) -> KVPoolMetrics {
        (self.pool_metrics)()
    }

    /// Cancel, drain and verify that admission and KV accounting return to the
    /// post-load baseline.
    pub async fn shutdown(self) -> Result<()> {
        let Self {
            cancel,
            scheduler,
            runner_task,
            initial_pool,
            pool_metrics,
            ..
        } = self;
        cancel.cancel();
        scheduler.wait_stopped().await;
        runner_task.await?;
        let after = pool_metrics();
        anyhow::ensure!(
            scheduler.in_flight_requests() == 0 && after == initial_pool,
            "resource leak after shutdown: in_flight={} kv_assigned={}",
            scheduler.in_flight_requests(),
            after.layers.assigned_bytes
        );
        Ok(())
    }
}

/// Thin `Arc` wrapper: `CausalModel` is implemented on the engine, not `Arc`.
struct SharedQwen35(Arc<Qwen3_5Engine<bf16>>);

impl CausalModel<Qwen3_5StatePool<bf16>> for SharedQwen35 {
    fn tokenizer(&self) -> &tokenizers::Tokenizer {
        self.0.tokenizer()
    }
    fn validate_input(&self, ids: &[u32]) -> Result<(), engine::ModelError> {
        self.0.validate_input(ids)
    }
    fn is_eos(&self, token: u32) -> bool {
        self.0.is_eos(token)
    }
    async fn forward(
        &self,
        batch: &mut [engine::ModelInput<'_, Qwen3_5StatePool<bf16>>],
        policy: Arc<dyn SchedulingPolicy>,
    ) -> Vec<Result<engine::NextToken, engine::ModelError>> {
        self.0.forward(batch, policy).await
    }
}

impl SpeculativeModel<Qwen3_5StatePool<bf16>> for SharedQwen35 {
    fn hidden_size(&self) -> usize {
        self.0.speculative_hidden_size()
    }
    fn alloc_hidden_buffer(
        self: Arc<Self>,
        rows: usize,
    ) -> BoxFuture<'static, Result<Tensor<bf16>, engine::ModelError>> {
        self.0.clone().alloc_hidden_buffer(rows)
    }
    fn new_session(
        self: Arc<Self>,
        max_seq_len: usize,
        draft_steps: usize,
    ) -> BoxFuture<'static, Result<SpeculativeSessionHandle, engine::ModelError>> {
        self.0.clone().new_session(max_seq_len, draft_steps)
    }
    fn prefill_step<'a>(
        &'a self,
        requests: Vec<SpeculativeStepRequest<'a, Qwen3_5StatePool<bf16>>>,
        hidden_buf: &'a Tensor<bf16>,
        draft_steps: usize,
    ) -> BoxFuture<'a, Result<Vec<SpeculativeStepOutput>, engine::ModelError>> {
        self.0.prefill_step(requests, hidden_buf, draft_steps)
    }
    fn decode_round<'a>(
        &'a self,
        requests: Vec<SpeculativeStepRequest<'a, Qwen3_5StatePool<bf16>>>,
        hidden_buf: &'a Tensor<bf16>,
        draft_steps: usize,
    ) -> BoxFuture<'a, Result<Vec<SpeculativeStepOutput>, engine::ModelError>> {
        self.0.decode_round(requests, hidden_buf, draft_steps)
    }
}

fn build_scheduler(
    options: &EngineOptions,
    cancel: &CancellationToken,
    cmd_tx: mpsc::UnboundedSender<engine::types::RunnerCommand>,
    rep_rx: mpsc::UnboundedReceiver<engine::types::RunnerReply>,
    stats: Arc<Mutex<HashMap<engine::types::RequestId, engine::scheduler::RequestStats>>>,
) -> Result<Scheduler> {
    let forwarding = LocalForwarder::connect([LocalDestination::new(
        DestinationId(0),
        CacheNamespace(0),
        cmd_tx,
        rep_rx,
    )])?;
    Ok(Scheduler::with_routing(
        cancel.child_token(),
        forwarding,
        RoutingConfig {
            max_in_flight_requests: Some(NonZeroUsize::new(options.max_in_flight).unwrap()),
            max_stream_buffer: Some(NonZeroUsize::new(options.max_stream_buffer).unwrap()),
            cancel_on_drop: true,
            ..Default::default()
        },
        LeastLoadedPolicy,
        vec![Arc::new(stats_observer(stats))],
    )?)
}

pub async fn build_qwen35(options: EngineOptions) -> Result<EngineHandle> {
    if options.is_parallel() {
        return build_parallel(options).await;
    }
    let device = Context::new(options.devices.first().copied().unwrap_or(0))
        .context("CUDA device")?;
    let policy: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&device)?);
    tracing::info!(
        model_dir = %options.model_dir.display(),
        mtp_draft_steps = options.mtp_draft_steps,
        "loading model"
    );
    let model = {
        let model = if options.mtp_draft_steps > 0 {
            Qwen3_5Engine::<bf16>::load_with_mtp(&options.model_dir, &policy).await?
        } else {
            Qwen3_5Engine::<bf16>::load(&options.model_dir, &policy).await?
        };
        Arc::new(if options.cuda_graph {
            model.with_cuda_graphs()
        } else {
            model
        })
    };
    let tokenizer = model.tokenizer().clone();
    let mut pool_config = model.kv_pool_config(options.max_seq_len)?;
    pool_config.max_rows = options.max_rows;
    pool_config.num_slots = options.max_rows * options.max_seq_len;
    let pool = Qwen3_5StatePool::new(&model, pool_config, &policy).await?;
    let initial_pool = pool.metrics();
    tracing::info!(
        weight_bytes = model.weight_bytes(),
        kv_bytes = initial_pool.layers.allocated_bytes,
        "model resident"
    );

    let cancel = CancellationToken::new();
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (rep_tx, rep_rx) = mpsc::unbounded_channel();
    let runner = RunnerBuilder::default()
        .with_max_batch_tokens(NonZeroUsize::new(options.chunk_budget).unwrap())
        .with_model_factory({
            let model = model.clone();
            move || async move { Ok(SharedQwen35(model)) }
        })
        .with_pool_factory({
            let pool = pool.clone();
            move |_| async move { Ok(pool) }
        })
        .with_policy_factory({
            let policy = policy.clone();
            move || Ok(policy)
        })
        .build(cmd_rx, rep_tx)
        .await?;
    let mut runner = runner;
    if options.mtp_draft_steps > 0 {
        runner.enable_speculative(options.mtp_draft_steps, Arc::new(SharedQwen35(model.clone())))?;
        tracing::info!(
            draft_steps = options.mtp_draft_steps,
            "MTP speculative serving enabled"
        );
    }
    let stats = Arc::new(Mutex::new(HashMap::new()));
    let scheduler = build_scheduler(&options, &cancel, cmd_tx, rep_rx, stats.clone())?;
    let runner_task = tokio::spawn(runner.run(cancel.child_token()));

    let backend = Arc::new(EngineBackend::new(
        scheduler.clone(),
        options.model_name.clone(),
        tokenizer,
        stats,
    ));
    Ok(EngineHandle {
        backend,
        scheduler,
        cancel,
        runner_task,
        initial_pool,
        pool_metrics: Arc::new(move || pool.metrics()),
    })
}

/// One process drives all TP/EP ranks: physical NCCL (one rank per device,
/// `--features nccl`) or single-GPU simulation with host reduction.
async fn build_parallel(options: EngineOptions) -> Result<EngineHandle> {
    let layout = Qwen3_5ParallelConfig {
        tp_size: options.tp_size,
        attention_tp_size: if options.attention_tp_size == 0 {
            options.tp_size
        } else {
            options.attention_tp_size
        },
        ep_size: options.ep_size,
    };
    tracing::info!(
        model_dir = %options.model_dir.display(),
        tp_size = layout.tp_size,
        attention_tp_size = layout.attention_tp_size,
        ep_size = layout.ep_size,
        simulate = options.simulate,
        "loading parallel model"
    );
    let model = if options.simulate {
        Qwen3_5ParallelEngine::<bf16>::simulated(
            &options.model_dir,
            options.devices.first().copied().unwrap_or(0),
            layout,
        )
        .await?
    } else if cfg!(feature = "nccl") {
        #[cfg(feature = "nccl")]
        {
            Qwen3_5ParallelEngine::<bf16>::nccl(&options.model_dir, &options.devices, layout)
                .await?
        }
        #[cfg(not(feature = "nccl"))]
        {
            unreachable!("cfg!(feature = \"nccl\") guarded this branch")
        }
    } else {
        anyhow::bail!(
            "physical multi-GPU serving requires building with --features nccl, or use --simulate"
        );
    };
    let tokenizer = model.tokenizer().clone();
    let mut pool_config = model.kv_pool_config(options.max_seq_len)?;
    pool_config.max_rows = options.max_rows;
    pool_config.num_slots = options.max_rows * options.max_seq_len;
    let pool = Qwen3_5ParallelStatePool::new(&model, pool_config).await?;
    let initial_pool = pool.metrics();
    tracing::info!(
        kv_bytes_all_ranks = initial_pool.layers.allocated_bytes,
        "parallel model resident"
    );

    let policy: Arc<dyn SchedulingPolicy> =
        cuda_async::device_context::global_policy(options.devices.first().copied().unwrap_or(0))?;
    let cancel = CancellationToken::new();
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (rep_tx, rep_rx) = mpsc::unbounded_channel();
    let runner = RunnerBuilder::default()
        .with_max_batch_tokens(NonZeroUsize::new(options.chunk_budget).unwrap())
        // The parallel engine completes forwards synchronously per rank.
        .with_overlap(false)
        .with_model_factory(move || async move { Ok(model) })
        .with_pool_factory({
            let pool = pool.clone();
            move |_| async move { Ok(pool) }
        })
        .with_policy_factory(move || Ok(policy))
        .build(cmd_rx, rep_tx)
        .await?;
    let stats = Arc::new(Mutex::new(HashMap::new()));
    let scheduler = build_scheduler(&options, &cancel, cmd_tx, rep_rx, stats.clone())?;
    let runner_task = tokio::spawn(runner.run(cancel.child_token()));

    let backend = Arc::new(EngineBackend::new(
        scheduler.clone(),
        options.model_name.clone(),
        tokenizer,
        stats,
    ));
    Ok(EngineHandle {
        backend,
        scheduler,
        cancel,
        runner_task,
        initial_pool,
        pool_metrics: Arc::new(move || pool.metrics()),
    })
}
