//! W16 live adapter check: matched text-only request through the direct
//! Runner path vs HTTP/SSE, plus cancellation cleanup on both paths.
//! Requires a GPU and the Qwen3.5 checkpoint; run explicitly:
//!
//! ```bash
//! CUDA_ASYNC_SPIN_BUDGET_US=25000 cargo test --release --offline \
//!   --manifest-path rust/Cargo.toml -p server --test live_compare \
//!   -- --ignored --nocapture
//! ```

#[allow(dead_code)]
mod common;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{user_message, SseReader};
use cuda_async::scheduling_policies::{SchedulingPolicy, SingleStream};
use cutile::{core::bf16, cuda_core::Context};
use engine::runner::kv_pool::KVPool;
use engine::runner::model::speculative::{
    SpeculativeModel, SpeculativeSessionHandle, SpeculativeStepOutput, SpeculativeStepRequest,
};
use engine::runner::model::{
    CausalModel, ModelError, ModelInput, NextToken, Qwen3_5Engine, Qwen3_5StatePool,
};
use engine::runner::model_runner::RunnerBuilder;
use engine::scheduler::Scheduler;
use engine::types::{SamplingConfig, SessionRequest};
use futures::StreamExt;
use serde_json::json;
use server::backend::GenerationBackend;
use server::http::{router, ServerConfig};
use server::protocol::validate_request;
use server::setup::{build_qwen35, EngineOptions};
use server::template::{render_prompt, to_chat_messages};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const MODEL_NAME: &str = "qwen3.5-35b-a3b";
const PROMPT: &str = "Write a concise Rust function fn clamp_u64(v: u64, lo: u64, hi: u64) -> u64 with one doc comment.";

fn model_dir() -> PathBuf {
    std::env::var("W16_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/root/autodl-tmp/now/models/Qwen3.5-35B-A3B"))
}

async fn wait_idle(
    handle: &server::setup::EngineHandle,
    initial: engine::runner::kv_pool::KVPoolMetrics,
    timeout: Duration,
) -> Duration {
    let start = Instant::now();
    loop {
        if handle.backend.in_flight() == 0 && handle.pool_metrics() == initial {
            return start.elapsed();
        }
        assert!(start.elapsed() < timeout, "cleanup timed out");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires GPU + Qwen3.5 checkpoint"]
async fn live_direct_vs_http() {
    tracing_subscriber::fmt()
        .with_env_filter("info")
        .try_init()
        .ok();
    let handle = build_qwen35(EngineOptions {
        model_dir: model_dir(),
        model_name: MODEL_NAME.into(),
        max_seq_len: 4096,
        max_rows: 2,
        max_in_flight: 2,
        chunk_budget: 512,
        max_stream_buffer: 64,
        cuda_graph: true,
        mtp_draft_steps: 0,
        tp_size: 1,
        attention_tp_size: 0,
        ep_size: 1,
        devices: vec![0],
        simulate: false,
    })
    .await
    .unwrap();

    let config = ServerConfig {
        max_output_tokens: 32,
        max_seq_len: 4096,
        ..Default::default()
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = CancellationToken::new();
    let signal = shutdown.clone();
    let app = router(handle.backend.clone(), config);
    let server_task = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move { signal.cancelled().await })
            .await
            .unwrap();
    });
    let url = format!("http://{addr}/v1/responses");
    let client = reqwest::Client::new();

    let request = json!({
        "model": MODEL_NAME,
        "stream": true,
        "max_output_tokens": 64,
        "input": [user_message(PROMPT)],
    });
    let validated = validate_request(&request, MODEL_NAME).unwrap();
    let messages = to_chat_messages(&validated).unwrap();
    let rendered = render_prompt(&messages, &validated.tools, validated.tool_choice).unwrap();

    // Warmup both paths (cuTile JIT on first-seen shapes).
    let warm = handle.backend.generate(rendered.clone(), 8).unwrap();
    let mut warm_stream = warm.deltas;
    while warm_stream.next().await.is_some() {}
    let response = client.post(&url).json(&request).send().await.unwrap();
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();

    // Direct Runner path.
    let start = Instant::now();
    let generation = handle.backend.generate(rendered.clone(), 64).unwrap();
    let mut stream = generation.deltas;
    let mut direct_ttft = None;
    let mut direct_text = String::new();
    while let Some(item) = stream.next().await {
        let delta = item.unwrap();
        if direct_ttft.is_none() {
            direct_ttft = Some(start.elapsed());
        }
        direct_text.push_str(&delta);
    }
    let direct_total = start.elapsed();

    // HTTP/SSE path with the matched request.
    let start = Instant::now();
    let response = client.post(&url).json(&request).send().await.unwrap();
    assert_eq!(response.status(), 200);
    let mut byte_stream = response.bytes_stream();
    let mut reader = SseReader::default();
    let mut http_ttft = None;
    let mut http_total = None;
    let mut http_text = String::new();
    let mut completed = None;
    while let Some(chunk) = byte_stream.next().await {
        reader.feed(&chunk.unwrap());
        for (name, value) in reader.events.drain(..) {
            match name.as_str() {
                "response.output_text.delta" if http_ttft.is_none() => {
                    http_ttft = Some(start.elapsed());
                }
                "response.completed" | "response.incomplete" => {
                    http_total = Some(start.elapsed());
                    completed = Some(value["response"].clone());
                }
                _ => {}
            }
            if name == "response.output_text.delta" {
                http_text.push_str(value["delta"].as_str().unwrap());
            }
        }
    }
    let completed = completed.expect("terminal response event");
    let status = completed["status"].as_str().unwrap();
    assert!(
        status == "completed" || status == "incomplete",
        "unexpected terminal status {status}"
    );
    assert_eq!(direct_text, http_text, "greedy text must match token-for-token");

    // Cancellation cleanup: direct path.
    let generation = handle.backend.generate(rendered.clone(), 256).unwrap();
    let request_id = generation.request_id;
    let mut stream = generation.deltas;
    let first = stream.next().await.unwrap().unwrap();
    assert!(!first.is_empty());
    let cancel_start = Instant::now();
    handle.backend.cancel(request_id);
    drop(stream);
    let direct_cleanup =
        wait_idle(&handle, handle.initial_pool, Duration::from_secs(30)).await;
    let _ = cancel_start;

    // Cancellation cleanup: HTTP disconnect.
    let long_request = json!({
        "model": MODEL_NAME,
        "stream": true,
        "max_output_tokens": 256,
        "input": [user_message(PROMPT)],
    });
    let response = client.post(&url).json(&long_request).send().await.unwrap();
    assert_eq!(response.status(), 200);
    let mut byte_stream = response.bytes_stream();
    let mut reader = SseReader::default();
    let mut saw_delta = false;
    while let Some(chunk) = byte_stream.next().await {
        reader.feed(&chunk.unwrap());
        if reader
            .events
            .iter()
            .any(|(name, _)| name == "response.output_text.delta")
        {
            saw_delta = true;
            break;
        }
    }
    assert!(saw_delta);
    let disconnect_start = Instant::now();
    drop(byte_stream);
    let http_cleanup =
        wait_idle(&handle, handle.initial_pool, Duration::from_secs(30)).await;
    let _ = disconnect_start;

    let record = json!({
        "prompt": PROMPT,
        "max_output_tokens": 64,
        "terminal_status": status,
        "direct_ttft_ms": direct_ttft.unwrap().as_secs_f64() * 1000.0,
        "direct_total_ms": direct_total.as_secs_f64() * 1000.0,
        "http_ttft_ms": http_ttft.unwrap().as_secs_f64() * 1000.0,
        "http_total_ms": http_total.unwrap().as_secs_f64() * 1000.0,
        "text_exact_match": true,
        "http_usage": completed["usage"],
        "direct_cancel_cleanup_ms": direct_cleanup.as_secs_f64() * 1000.0,
        "http_disconnect_cleanup_ms": http_cleanup.as_secs_f64() * 1000.0,
        "kv_assigned_after_bytes": handle.pool_metrics().layers.assigned_bytes,
        "in_flight_after": handle.backend.in_flight(),
    });
    let artifacts = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts");
    std::fs::create_dir_all(&artifacts).unwrap();
    let path = artifacts.join("w16-compare-20270101.jsonl");
    use std::io::Write;
    writeln!(
        std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap(),
        "{record}"
    )
    .unwrap();
    println!("{}", serde_json::to_string_pretty(&record).unwrap());

    shutdown.cancel();
    server_task.await.unwrap();
    handle.shutdown().await.unwrap();
}

/// Arc wrapper implementing both serving traits for the shared engine.
struct MtpModel(Arc<Qwen3_5Engine<bf16>>);

impl CausalModel<Qwen3_5StatePool<bf16>> for MtpModel {
    fn tokenizer(&self) -> &tokenizers::Tokenizer {
        self.0.tokenizer()
    }
    fn validate_input(&self, ids: &[u32]) -> Result<(), ModelError> {
        self.0.validate_input(ids)
    }
    fn is_eos(&self, token: u32) -> bool {
        self.0.is_eos(token)
    }
    async fn forward(
        &self,
        batch: &mut [ModelInput<'_, Qwen3_5StatePool<bf16>>],
        policy: Arc<dyn SchedulingPolicy>,
    ) -> Vec<Result<NextToken, ModelError>> {
        self.0.forward(batch, policy).await
    }
}

impl SpeculativeModel<Qwen3_5StatePool<bf16>> for MtpModel {
    fn hidden_size(&self) -> usize {
        self.0.speculative_hidden_size()
    }
    fn alloc_hidden_buffer(
        self: Arc<Self>,
        rows: usize,
    ) -> futures::future::BoxFuture<'static, Result<cutile::tensor::Tensor<bf16>, ModelError>> {
        self.0.clone().alloc_hidden_buffer(rows)
    }
    fn new_session(
        self: Arc<Self>,
        max_seq_len: usize,
        draft_steps: usize,
    ) -> futures::future::BoxFuture<'static, Result<SpeculativeSessionHandle, ModelError>> {
        self.0.clone().new_session(max_seq_len, draft_steps)
    }
    fn prefill_step<'a>(
        &'a self,
        requests: Vec<SpeculativeStepRequest<'a, Qwen3_5StatePool<bf16>>>,
        hidden_buf: &'a cutile::tensor::Tensor<bf16>,
        draft_steps: usize,
    ) -> futures::future::BoxFuture<'a, Result<Vec<SpeculativeStepOutput>, ModelError>> {
        self.0.prefill_step(requests, hidden_buf, draft_steps)
    }
    fn decode_round<'a>(
        &'a self,
        requests: Vec<SpeculativeStepRequest<'a, Qwen3_5StatePool<bf16>>>,
        hidden_buf: &'a cutile::tensor::Tensor<bf16>,
        draft_steps: usize,
    ) -> futures::future::BoxFuture<'a, Result<Vec<SpeculativeStepOutput>, ModelError>> {
        self.0.decode_round(requests, hidden_buf, draft_steps)
    }
}

async fn measure_stream(
    scheduler: &Scheduler,
    prompt: &str,
    max_new_tokens: usize,
) -> (String, Duration, Duration) {
    let mut req = SessionRequest::new(None, prompt.to_string());
    req.sampling = Some(SamplingConfig {
        max_new_tokens: Some(max_new_tokens),
        ..Default::default()
    });
    let start = Instant::now();
    let (_id, stream) = scheduler.execute_stream_cancellable(req).unwrap();
    futures::pin_mut!(stream);
    let mut ttft = None;
    let mut text = String::new();
    while let Some(item) = stream.next().await {
        let delta = item.unwrap();
        if !delta.output.is_empty() {
            if ttft.is_none() {
                ttft = Some(start.elapsed());
            }
            text.push_str(&delta.output);
        }
    }
    (text, ttft.unwrap_or_default(), start.elapsed())
}

/// Matched plain-vs-MTP comparison on ONE engine/pool (two runners, sequential
/// requests): greedy text must be token-exact; report the decode speedup and
/// speculative cancellation cleanup. Run explicitly:
///
/// ```bash
/// CUDA_ASYNC_SPIN_BUDGET_US=25000 cargo test --release --offline \
///   --manifest-path rust/Cargo.toml -p server --test live_compare \
///   live_mtp -- --ignored --nocapture
/// ```
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires GPU + Qwen3.5 checkpoint with MTP weights"]
async fn live_mtp_speculative_speedup() {
    tracing_subscriber::fmt()
        .with_env_filter("info")
        .try_init()
        .ok();
    let device = Context::new(0).unwrap();
    let policy: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&device).unwrap());
    let engine = Arc::new(
        Qwen3_5Engine::<bf16>::load_with_mtp(&model_dir(), &policy)
            .await
            .unwrap()
            .with_cuda_graphs(),
    );
    let mut pool_cfg = engine.kv_pool_config(4096).unwrap();
    pool_cfg.max_rows = 2;
    pool_cfg.num_slots = 4096 * 2;
    let pool = Qwen3_5StatePool::new(&engine, pool_cfg, &policy).await.unwrap();
    let initial = pool.metrics();
    let cancel = CancellationToken::new();

    // Plain runner.
    let (cmd_tx_a, cmd_rx_a) = mpsc::unbounded_channel();
    let (rep_tx_a, rep_rx_a) = mpsc::unbounded_channel();
    let runner_a = RunnerBuilder::default()
        .with_max_batch_tokens(std::num::NonZeroUsize::new(512).unwrap())
        .with_model_factory({
            let engine = engine.clone();
            move || async move { Ok(MtpModel(engine)) }
        })
        .with_pool_factory({
            let pool = pool.clone();
            move |_| async move { Ok(pool) }
        })
        .with_policy_factory({
            let policy = policy.clone();
            move || Ok(policy)
        })
        .build(cmd_rx_a, rep_tx_a)
        .await
        .unwrap();
    let sched_a = Scheduler::new(cancel.child_token(), cmd_tx_a, rep_rx_a);
    let task_a = tokio::spawn(runner_a.run(cancel.child_token()));

    // Speculative runner (K=3) on the same engine/pool.
    let (cmd_tx_b, cmd_rx_b) = mpsc::unbounded_channel();
    let (rep_tx_b, rep_rx_b) = mpsc::unbounded_channel();
    let mut runner_b = RunnerBuilder::default()
        .with_max_batch_tokens(std::num::NonZeroUsize::new(512).unwrap())
        .with_model_factory({
            let engine = engine.clone();
            move || async move { Ok(MtpModel(engine)) }
        })
        .with_pool_factory({
            let pool = pool.clone();
            move |_| async move { Ok(pool) }
        })
        .with_policy_factory({
            let policy = policy.clone();
            move || Ok(policy)
        })
        .build(cmd_rx_b, rep_tx_b)
        .await
        .unwrap();
    runner_b
        .enable_speculative(3, Arc::new(MtpModel(engine.clone())))
        .unwrap();
    let sched_b = Scheduler::new(cancel.child_token(), cmd_tx_b, rep_rx_b);
    let task_b = tokio::spawn(runner_b.run(cancel.child_token()));

    let request = json!({
        "model": MODEL_NAME,
        "stream": true,
        "input": [user_message(PROMPT)],
    });
    let validated = validate_request(&request, MODEL_NAME).unwrap();
    let messages = to_chat_messages(&validated).unwrap();
    let prompt = render_prompt(&messages, &validated.tools, validated.tool_choice).unwrap();

    // Warmup both paths (JIT/graph capture on first-seen shapes). The spec
    // runner needs a long warmup so verify-width shapes across seq buckets
    // are compiled before the measured run (W15 dynamic-shape JIT finding).
    let (_text, _ttft, _total) = measure_stream(&sched_a, &prompt, 8).await;
    let (_text, _ttft, _total) = measure_stream(&sched_b, &prompt, 256).await;
    let (text_a, ttft_a, total_a) = measure_stream(&sched_a, &prompt, 64).await;
    let (text_b, ttft_b, total_b) = measure_stream(&sched_b, &prompt, 64).await;
    assert_eq!(text_a, text_b, "MTP serving must stay greedy token-exact");
    assert!(!text_b.is_empty());

    // Speculative cancellation cleanup.
    let mut req = SessionRequest::new(None, prompt.clone());
    req.sampling = Some(SamplingConfig {
        max_new_tokens: Some(256),
        ..Default::default()
    });
    let (id, stream) = sched_b.execute_stream_cancellable(req).unwrap();
    futures::pin_mut!(stream);
    let first = stream.next().await.unwrap().unwrap();
    assert!(!first.output.is_empty());
    assert!(sched_b.cancel_request(id));
    drop(stream);
    let cleanup_start = Instant::now();
    let deadline = Instant::now() + Duration::from_secs(30);
    while sched_b.in_flight_requests() != 0 || pool.metrics() != initial {
        assert!(Instant::now() < deadline, "speculative cancel cleanup leaked");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let cleanup = cleanup_start.elapsed();

    let record = json!({
        "prompt": PROMPT,
        "max_output_tokens": 64,
        "draft_steps": 3,
        "plain_ttft_ms": ttft_a.as_secs_f64() * 1000.0,
        "plain_total_ms": total_a.as_secs_f64() * 1000.0,
        "mtp_ttft_ms": ttft_b.as_secs_f64() * 1000.0,
        "mtp_total_ms": total_b.as_secs_f64() * 1000.0,
        "speedup_total": total_a.as_secs_f64() / total_b.as_secs_f64(),
        "text_exact_match": true,
        "mtp_cancel_cleanup_ms": cleanup.as_secs_f64() * 1000.0,
        "kv_assigned_after_bytes": pool.metrics().layers.assigned_bytes,
    });
    let artifacts = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts");
    std::fs::create_dir_all(&artifacts).unwrap();
    let path = artifacts.join("w16-mtp-20270101.jsonl");
    use std::io::Write;
    writeln!(
        std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap(),
        "{record}"
    )
    .unwrap();
    println!("{}", serde_json::to_string_pretty(&record).unwrap());

    cancel.cancel();
    sched_a.wait_stopped().await;
    sched_b.wait_stopped().await;
    task_a.await.unwrap();
    task_b.await.unwrap();
    assert_eq!(pool.metrics(), initial);
}
