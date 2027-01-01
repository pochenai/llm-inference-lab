//! W16 multi-GPU serving path: one process drives all TP/EP ranks through the
//! same HTTP/SSE adapter. Validated here with single-GPU logical-rank
//! simulation (`simulate = true`, host reduction); physical NCCL serving uses
//! the identical wiring with `--features nccl --devices 0,1` on a multi-GPU
//! host (see rust/docs/w16.md). TP changes FP reduction order, so tests assert
//! protocol behavior and cleanup, not bitwise text parity with single GPU.

use std::time::Duration;

use serde_json::{json, Value};
use server::backend::GenerationBackend;
use server::http::{router, ServerConfig};
use server::setup::{build_qwen35, EngineOptions};
use tokio_util::sync::CancellationToken;

fn tiny_fixture() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../engine/artifacts/qwen3_5/tiny")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires GPU"]
async fn parallel_simulated_serving_streams_and_releases() {
    let fixture = tiny_fixture();
    if !fixture.join("model.safetensors").exists() {
        eprintln!("skipping parallel serving test (tiny fixture not generated)");
        return;
    }
    let handle = build_qwen35(EngineOptions {
        model_dir: fixture,
        model_name: "tiny-parallel".into(),
        max_seq_len: 64,
        max_rows: 2,
        max_in_flight: 2,
        chunk_budget: 32,
        max_stream_buffer: 16,
        cuda_graph: false,
        mtp_draft_steps: 0,
        tp_size: 2,
        attention_tp_size: 2,
        ep_size: 2,
        devices: vec![0],
        simulate: true,
    })
    .await
    .unwrap();
    let initial = handle.initial_pool;

    let config = ServerConfig {
        max_output_tokens: 8,
        max_seq_len: 64,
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
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .unwrap();

    // Two concurrent requests through the parallel ranks.
    let mut tasks = Vec::new();
    for prompt in ["Hello parallel world.", "Count to three."] {
        let body = json!({
            "model": "tiny-parallel",
            "stream": true,
            "max_output_tokens": 8,
            "input": [{"type": "message", "role": "user",
                       "content": [{"type": "input_text", "text": prompt}]}],
        });
        let client = client.clone();
        let url = url.clone();
        tasks.push(tokio::spawn(async move {
            let response = client.post(&url).json(&body).send().await.unwrap();
            assert_eq!(response.status(), 200);
            let bytes = response.bytes().await.unwrap();
            let text = String::from_utf8_lossy(&bytes);
            assert!(!text.contains("response.failed"), "failed: {text}");
            // Random-weight tiny model may hit the budget before EOS; both
            // completed and incomplete are honest terminal outcomes.
            let mut terminal: Option<Value> = None;
            for frame in text.split("\n\n") {
                for line in frame.lines() {
                    if let Some(data) = line.strip_prefix("data:") {
                        if let Ok(value) = serde_json::from_str::<Value>(data.trim()) {
                            if value["type"] == "response.completed"
                                || value["type"] == "response.incomplete"
                            {
                                terminal = Some(value["response"].clone());
                            }
                        }
                    }
                }
            }
            let terminal = terminal.expect("terminal event");
            let status = terminal["status"].as_str().unwrap();
            assert!(status == "completed" || status == "incomplete");
            assert!(terminal["usage"]["output_tokens"].as_u64().unwrap() > 0);
        }));
    }
    for task in tasks {
        task.await.unwrap();
    }
    assert_eq!(handle.backend.in_flight(), 0);
    assert_eq!(handle.pool_metrics(), initial);

    shutdown.cancel();
    server_task.await.unwrap();
    handle.shutdown().await.unwrap();
}
