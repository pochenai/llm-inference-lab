//! Shared construction of the Qwen3.5 engine stack for the server binary and
//! the live comparison test. Mirrors the W15 bench wiring: one ModelRunner +
//! Qwen3_5StatePool behind a Scheduler with bounded admission, bounded stream
//! buffering and cancel-on-drop enabled.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result};
use cuda_async::scheduling_policies::{SchedulingPolicy, SingleStream};
use cutile::{core::bf16, cuda_core::Context};
use engine::runner::kv_pool::{KVPool, KVPoolMetrics};
use engine::runner::model::{CausalModel, Qwen3_5Engine, Qwen3_5StatePool};
use engine::runner::model_runner::RunnerBuilder;
use engine::scheduler::{
    CacheNamespace, DestinationId, LeastLoadedPolicy, LocalDestination, LocalForwarder,
    RoutingConfig, Scheduler,
};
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
}

pub struct EngineHandle {
    pub backend: Arc<EngineBackend>,
    pub scheduler: Scheduler,
    pub cancel: CancellationToken,
    pub runner_task: tokio::task::JoinHandle<()>,
    pub pool: Arc<Qwen3_5StatePool<bf16>>,
    pub initial_pool: KVPoolMetrics,
}

impl EngineHandle {
    /// Cancel, drain and verify that admission and KV accounting return to the
    /// post-load baseline.
    pub async fn shutdown(self) -> Result<()> {
        self.cancel.cancel();
        self.scheduler.wait_stopped().await;
        self.runner_task.await?;
        let after = self.pool.metrics();
        anyhow::ensure!(
            self.scheduler.in_flight_requests() == 0 && after == self.initial_pool,
            "resource leak after shutdown: in_flight={} kv_assigned={}",
            self.scheduler.in_flight_requests(),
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

pub async fn build_qwen35(options: EngineOptions) -> Result<EngineHandle> {
    let device = Context::new(0).context("CUDA device 0")?;
    let policy: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&device)?);
    tracing::info!(model_dir = %options.model_dir.display(), "loading model");
    let model = {
        let model = Qwen3_5Engine::<bf16>::load(&options.model_dir, &policy).await?;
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
    let forwarding = LocalForwarder::connect([LocalDestination::new(
        DestinationId(0),
        CacheNamespace(0),
        cmd_tx,
        rep_rx,
    )])?;
    let stats = Arc::new(Mutex::new(HashMap::new()));
    let scheduler = Scheduler::with_routing(
        cancel.child_token(),
        forwarding,
        RoutingConfig {
            max_in_flight_requests: Some(NonZeroUsize::new(options.max_in_flight).unwrap()),
            max_stream_buffer: Some(NonZeroUsize::new(options.max_stream_buffer).unwrap()),
            cancel_on_drop: true,
            ..Default::default()
        },
        LeastLoadedPolicy,
        vec![Arc::new(stats_observer(stats.clone()))],
    )?;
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
        pool,
        initial_pool,
    })
}
