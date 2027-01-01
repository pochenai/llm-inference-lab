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
use std::time::{Duration, Instant};

use common::{user_message, SseReader};
use engine::runner::kv_pool::KVPool;
use futures::StreamExt;
use serde_json::json;
use server::backend::GenerationBackend;
use server::http::{router, ServerConfig};
use server::protocol::validate_request;
use server::setup::{build_qwen35, EngineOptions};
use server::template::{render_prompt, to_chat_messages};
use tokio_util::sync::CancellationToken;

const MODEL_NAME: &str = "qwen3.5-35b-a3b";
const PROMPT: &str = "Write a concise Rust function fn clamp_u64(v: u64, lo: u64, hi: u64) -> u64 with one doc comment.";

fn model_dir() -> PathBuf {
    std::env::var("W16_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/root/autodl-tmp/now/models/Qwen3.5-35B-A3B"))
}

async fn wait_idle(
    backend: &dyn GenerationBackend,
    pool: &engine::runner::model::Qwen3_5StatePool<cutile::core::bf16>,
    initial: engine::runner::kv_pool::KVPoolMetrics,
    timeout: Duration,
) -> Duration {
    let start = Instant::now();
    loop {
        if backend.in_flight() == 0 && pool.metrics() == initial {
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
    let direct_cleanup = wait_idle(
        handle.backend.as_ref(),
        &handle.pool,
        handle.initial_pool,
        Duration::from_secs(30),
    )
    .await;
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
    let http_cleanup = wait_idle(
        handle.backend.as_ref(),
        &handle.pool,
        handle.initial_pool,
        Duration::from_secs(30),
    )
    .await;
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
        "kv_assigned_after_bytes": handle.pool.metrics().layers.assigned_bytes,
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
