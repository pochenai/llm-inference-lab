//! End-to-end HTTP/SSE tests against the real axum transport with an
//! in-memory backend: event ordering, framing under split/combined reads,
//! validation errors, limits, slow consumers and disconnect cancellation.

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{base_request, parse_sse, user_message, FakeBackend, SseReader};
use engine::error::EngineError;
use futures::StreamExt;
use serde_json::{json, Value};
use server::http::{router, ServerConfig};
use tokio_util::sync::CancellationToken;

struct TestServer {
    base_url: String,
    shutdown: CancellationToken,
    handle: tokio::task::JoinHandle<()>,
}

impl TestServer {
    async fn start(backend: Arc<FakeBackend>, config: ServerConfig) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = CancellationToken::new();
        let signal = shutdown.clone();
        let app = router(backend, config);
        let handle = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async move { signal.cancelled().await })
                .await
                .unwrap();
        });
        Self {
            base_url: format!("http://{addr}"),
            shutdown,
            handle,
        }
    }

    async fn stop(self) {
        self.shutdown.cancel();
        self.handle.await.unwrap();
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap()
}

async fn post_json(url: &str, body: &Value) -> reqwest::Response {
    client()
        .post(url)
        .header("accept", "text/event-stream")
        .json(body)
        .send()
        .await
        .unwrap()
}

async fn collect_sse(response: reqwest::Response) -> Vec<(String, Value)> {
    assert_eq!(response.status(), 200);
    assert!(response
        .headers()
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .starts_with("text/event-stream"));
    let bytes = response.bytes().await.unwrap();
    parse_sse(&bytes)
}

fn event_names(events: &[(String, Value)]) -> Vec<&str> {
    events.iter().map(|(name, _)| name.as_str()).collect()
}

#[tokio::test]
async fn text_only_request_streams_ordered_events() {
    let backend = FakeBackend::text("Hello!");
    let server = TestServer::start(backend.clone(), ServerConfig::default()).await;
    let body = base_request(json!([user_message("hi")]));
    let events = collect_sse(post_json(&format!("{}/v1/responses", server.base_url), &body).await)
        .await;
    assert_eq!(
        event_names(&events),
        vec![
            "response.created",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    let completed = &events.last().unwrap().1;
    assert_eq!(completed["response"]["status"], "completed");
    assert_eq!(completed["response"]["output"][0]["content"][0]["text"], "Hello!");
    assert_eq!(completed["response"]["usage"]["output_tokens"], 3);
    assert!(completed["response"]["usage"]["input_tokens"].as_u64().unwrap() > 0);
    // The rendered prompt reached the backend as ChatML with generation prefix.
    let prompts = backend.prompts.lock().unwrap();
    assert!(prompts[0].contains("hi"));
    assert!(prompts[0].ends_with(&server::tags::generation_prefix()));
    assert_eq!(backend.in_flight.load(std::sync::atomic::Ordering::SeqCst), 0);
    server.stop().await;
}

#[tokio::test]
async fn tool_call_generation_and_continuation() {
    // Model emits text plus one XML tool call, split across deltas.
    let call = format!(
        "Sure.\n{}\n{}\n{}\necho hi\n{}\n{}\n{}",
        server::tags::tool_call_open(),
        server::tags::function_open("exec_command"),
        server::tags::parameter_open("cmd"),
        server::tags::close(server::tags::PARAMETER),
        server::tags::close(server::tags::FUNCTION),
        server::tags::tool_call_close(),
    );
    let deltas: Vec<Result<String, EngineError>> = call
        .as_bytes()
        .chunks(3)
        .map(|chunk| Ok(String::from_utf8_lossy(chunk).into_owned()))
        .collect();
    let backend = FakeBackend::new(deltas, Duration::ZERO);
    let server = TestServer::start(backend.clone(), ServerConfig::default()).await;
    let body = base_request(json!([user_message("run echo")]));
    let events = collect_sse(post_json(&format!("{}/v1/responses", server.base_url), &body).await)
        .await;
    let names = event_names(&events);
    assert!(names.contains(&"response.function_call_arguments.delta"));
    assert!(names.contains(&"response.function_call_arguments.done"));
    let completed = &events.last().unwrap().1["response"];
    assert_eq!(completed["status"], "completed");
    let output = completed["output"].as_array().unwrap();
    assert_eq!(output.len(), 2);
    assert_eq!(output[0]["type"], "message");
    assert_eq!(output[0]["content"][0]["text"], "Sure.\n");
    assert_eq!(output[1]["type"], "function_call");
    assert_eq!(output[1]["name"], "exec_command");
    let call_id = output[1]["call_id"].as_str().unwrap().to_string();
    assert_eq!(
        serde_json::from_str::<Value>(output[1]["arguments"].as_str().unwrap()).unwrap(),
        json!({"cmd": "echo hi"})
    );

    // Continuation: resend full history with the call and its output. The
    // scripted backend repeats its generation; only the rendered prompt matters.
    let continuation = base_request(json!([
        user_message("run echo"),
        {"type": "function_call", "name": "exec_command",
         "arguments": "{\"cmd\":\"echo hi\"}", "call_id": call_id},
        {"type": "function_call_output", "call_id": call_id, "output": "hi\n"},
    ]));
    let response = post_json(&format!("{}/v1/responses", server.base_url), &continuation).await;
    assert_eq!(response.status(), 200);
    let _ = collect_sse(response).await;
    let prompts = backend.prompts.lock().unwrap();
    assert!(prompts[1].contains(&server::tags::tool_response_open()));
    assert!(prompts[1].contains("hi\n"));
    assert!(prompts[1].contains(&server::tags::function_open("exec_command")));
    server.stop().await;
}

#[tokio::test]
async fn sse_framing_survives_split_and_combined_reads() {
    let backend = FakeBackend::text("abcdef");
    let server = TestServer::start(backend, ServerConfig::default()).await;
    let body = base_request(json!([user_message("hi")]));
    let response = post_json(&format!("{}/v1/responses", server.base_url), &body).await;
    let bytes = response.bytes().await.unwrap();
    let whole = parse_sse(&bytes);
    // Every possible single split point, plus 1-byte and 7-byte chunking.
    for split in 0..=bytes.len() {
        let mut reader = SseReader::default();
        reader.feed(&bytes[..split]);
        reader.feed(&bytes[split..]);
        assert_eq!(reader.events, whole, "split at {split}");
    }
    for chunk_size in [1usize, 7, 64] {
        let mut reader = SseReader::default();
        for chunk in bytes.chunks(chunk_size) {
            reader.feed(chunk);
        }
        assert_eq!(reader.events, whole, "chunk size {chunk_size}");
    }
    server.stop().await;
}

#[tokio::test]
async fn validation_errors_are_json_with_status() {
    let backend = FakeBackend::text("x");
    let server = TestServer::start(backend, ServerConfig::default()).await;
    let url = format!("{}/v1/responses", server.base_url);

    // Malformed JSON.
    let response = client()
        .post(&url)
        .header("content-type", "application/json")
        .body("{not json")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    assert!(response.json::<Value>().await.unwrap()["error"]["message"]
        .as_str()
        .unwrap()
        .contains("malformed JSON"));

    // Unsupported option.
    let mut body = base_request(json!([user_message("hi")]));
    body["temperature"] = json!(0.5);
    let response = post_json(&url, &body).await;
    assert_eq!(response.status(), 400);
    let error = response.json::<Value>().await.unwrap();
    assert!(error["error"]["message"].as_str().unwrap().contains("temperature"));

    // Wrong model.
    let mut body = base_request(json!([user_message("hi")]));
    body["model"] = json!("other");
    assert_eq!(post_json(&url, &body).await.status(), 404);

    // Unsupported route and method.
    let response = client()
        .get(format!("{}/v1/chat/completions", server.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 404);
    let response = client().get(&url).send().await.unwrap();
    assert_eq!(response.status(), 405);

    // Body limit.
    let config = ServerConfig {
        max_body_bytes: 64,
        ..Default::default()
    };
    let backend = FakeBackend::text("x");
    let small = TestServer::start(backend, config).await;
    let response = post_json(
        &format!("{}/v1/responses", small.base_url),
        &base_request(json!([user_message(&"long ".repeat(100))])),
    )
    .await;
    assert_eq!(response.status(), 413);
    small.stop().await;
    server.stop().await;
}

#[tokio::test]
async fn prompt_capacity_is_enforced() {
    let backend = FakeBackend::text("x");
    let config = ServerConfig {
        max_seq_len: 10,
        max_output_tokens: 8,
        ..Default::default()
    };
    let server = TestServer::start(backend, config).await;
    let body = base_request(json!([user_message("one two three four five six seven eight nine ten")]));
    let response = post_json(&format!("{}/v1/responses", server.base_url), &body).await;
    assert_eq!(response.status(), 400);
    let error = response.json::<Value>().await.unwrap();
    assert!(error["error"]["message"].as_str().unwrap().contains("context capacity"));
    server.stop().await;
}

#[tokio::test]
async fn admission_overload_maps_to_429() {
    let backend = FakeBackend::text("x");
    backend
        .overloaded
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let server = TestServer::start(backend, ServerConfig::default()).await;
    let body = base_request(json!([user_message("hi")]));
    let response = post_json(&format!("{}/v1/responses", server.base_url), &body).await;
    assert_eq!(response.status(), 429);
    server.stop().await;
}

#[tokio::test]
async fn engine_failure_is_reported_as_failed_not_completed() {
    let backend = FakeBackend::new(
        vec![Ok("partial".into()), Err(EngineError::Internal("boom".into()))],
        Duration::ZERO,
    );
    let server = TestServer::start(backend, ServerConfig::default()).await;
    let body = base_request(json!([user_message("hi")]));
    let events = collect_sse(post_json(&format!("{}/v1/responses", server.base_url), &body).await)
        .await;
    let names = event_names(&events);
    assert_eq!(names.last(), Some(&"response.failed"));
    assert!(!names.contains(&"response.completed"));
    let failed = &events.last().unwrap().1["response"];
    assert_eq!(failed["status"], "failed");
    assert!(failed["error"]["message"].as_str().unwrap().contains("boom"));
    server.stop().await;
}

#[tokio::test]
async fn budget_reached_reports_incomplete() {
    let backend = FakeBackend::text("abc");
    backend
        .generated_tokens
        .store(8, std::sync::atomic::Ordering::SeqCst);
    let config = ServerConfig {
        max_output_tokens: 8,
        ..Default::default()
    };
    let server = TestServer::start(backend, config).await;
    let body = base_request(json!([user_message("hi")]));
    let events = collect_sse(post_json(&format!("{}/v1/responses", server.base_url), &body).await)
        .await;
    let names = event_names(&events);
    assert_eq!(names.last(), Some(&"response.incomplete"));
    let response = &events.last().unwrap().1["response"];
    assert_eq!(response["status"], "incomplete");
    assert_eq!(response["incomplete_details"]["reason"], "max_output_tokens");
    server.stop().await;
}

#[tokio::test]
async fn disconnect_cancels_engine_request_and_releases() {
    let backend = FakeBackend::new(
        (0..200).map(|i| Ok(format!("tok{i} "))).collect(),
        Duration::from_millis(5),
    );
    let server = TestServer::start(backend.clone(), ServerConfig::default()).await;
    let body = base_request(json!([user_message("hi")]));
    let response = post_json(&format!("{}/v1/responses", server.base_url), &body).await;
    assert_eq!(response.status(), 200);
    let mut stream = response.bytes_stream();
    // Read one chunk, then drop the response (client disconnect).
    let first = stream.next().await.unwrap().unwrap();
    assert!(!first.is_empty());
    drop(stream);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let cancelled = !backend.cancels.lock().unwrap().is_empty();
        let idle = backend.in_flight.load(std::sync::atomic::Ordering::SeqCst) == 0;
        if cancelled && idle {
            break;
        }
        assert!(tokio::time::Instant::now() < deadline, "disconnect cleanup timed out");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    server.stop().await;
}

#[tokio::test]
async fn slow_consumer_does_not_block_healthy_peer() {
    // Large deltas so the unread client's TCP buffers fill and the pump
    // actually blocks on the bounded adapter channel (small outputs would be
    // absorbed by socket buffers and finish normally).
    let chunk = "x".repeat(4096);
    let backend = FakeBackend::new(
        (0..4000).map(|_| Ok(chunk.clone())).collect(),
        Duration::ZERO,
    );
    let config = ServerConfig {
        stream_buffer: 2,
        ..Default::default()
    };
    let server = TestServer::start(backend.clone(), config).await;
    let url = format!("{}/v1/responses", server.base_url);
    let body = base_request(json!([user_message("hi")]));

    // Slow consumer: hold the response without reading the body.
    let slow = post_json(&url, &body).await;
    assert_eq!(slow.status(), 200);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        backend.in_flight.load(std::sync::atomic::Ordering::SeqCst) >= 1,
        "slow request should still be in flight while its consumer stalls"
    );

    // Healthy peer must complete while the slow one is stalled.
    let healthy_events = collect_sse(post_json(&url, &body).await).await;
    assert_eq!(event_names(&healthy_events).last(), Some(&"response.completed"));

    // Dropping the slow consumer cancels its engine request.
    drop(slow);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        if !backend.cancels.lock().unwrap().is_empty()
            && backend.in_flight.load(std::sync::atomic::Ordering::SeqCst) == 0
        {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "slow consumer cleanup timed out: cancels={:?} in_flight={}",
            backend.cancels.lock().unwrap(),
            backend.in_flight.load(std::sync::atomic::Ordering::SeqCst)
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    server.stop().await;
}
