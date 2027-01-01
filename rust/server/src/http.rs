//! Localhost HTTP transport: axum routing, SSE framing and the pump task that
//! maps engine deltas to protocol events. Disconnects cancel the engine
//! request and drain in-flight work before resources are released.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::Router;
use futures::stream::{self, BoxStream};
use futures::StreamExt;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::backend::{engine_error_to_api, GenerationBackend};
use crate::events::{ApiEvent, ResponseEmitter, Usage};
use crate::protocol::{validate_request, ApiError};
use crate::template::{render_prompt, to_chat_messages};
use crate::toolparse::ToolCallParser;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Default output budget when the request omits `max_output_tokens`.
    pub max_output_tokens: usize,
    /// Hard cap on output tokens per request.
    pub max_output_tokens_cap: usize,
    /// Engine KV context length; prompt + output must fit.
    pub max_seq_len: usize,
    /// Request body limit in bytes.
    pub max_body_bytes: usize,
    /// Bounded adapter-side event buffer per request.
    pub stream_buffer: usize,
    /// Extra KV positions reserved per request for speculative verify (K).
    pub spec_headroom: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            max_output_tokens: 2048,
            max_output_tokens_cap: 8192,
            max_seq_len: 16384,
            max_body_bytes: 4 * 1024 * 1024,
            stream_buffer: 256,
            spec_headroom: 0,
        }
    }
}

#[derive(Clone)]
struct AppState {
    backend: Arc<dyn GenerationBackend>,
    config: Arc<ServerConfig>,
}

static RESPONSE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn new_response_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = RESPONSE_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("resp_{nanos:x}_{seq:x}")
}

fn error_response(error: ApiError) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, [(header::CONTENT_TYPE, "application/json")], error.to_json().to_string()).into_response()
}

pub fn router(backend: Arc<dyn GenerationBackend>, config: ServerConfig) -> Router {
    let state = AppState {
        backend,
        config: Arc::new(config),
    };
    Router::new()
        .route("/v1/responses", post(responses))
        .fallback(|| async {
            error_response(ApiError {
                status: 404,
                code: "not_found".into(),
                message: "only POST /v1/responses is served".into(),
                kind: "invalid_request_error".into(),
            })
        })
        .method_not_allowed_fallback(|| async {
            error_response(ApiError {
                status: 405,
                code: "method_not_allowed".into(),
                message: "use POST for /v1/responses".into(),
                kind: "invalid_request_error".into(),
            })
        })
        .with_state(state)
}

async fn responses(State(state): State<AppState>, request: axum::extract::Request) -> Response {
    let body = request.into_body();
    let bytes = match axum::body::to_bytes(body, state.config.max_body_bytes).await {
        Ok(bytes) => bytes,
        Err(_) => {
            return error_response(ApiError {
                status: 413,
                code: "body_too_large".into(),
                message: format!(
                    "request body exceeds the {} byte limit",
                    state.config.max_body_bytes
                ),
                kind: "invalid_request_error".into(),
            })
        }
    };
    let value: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(error) => {
            return error_response(ApiError::invalid(format!("malformed JSON body: {error}")))
        }
    };
    let validated = match validate_request(&value, state.backend.model_name()) {
        Ok(validated) => validated,
        Err(error) => return error_response(error),
    };
    let messages = match to_chat_messages(&validated) {
        Ok(messages) => messages,
        Err(error) => return error_response(error),
    };
    let prompt = match render_prompt(&messages, &validated.tools, validated.tool_choice) {
        Ok(prompt) => prompt,
        Err(error) => return error_response(error),
    };

    let max_new_tokens = validated
        .max_output_tokens
        .unwrap_or(state.config.max_output_tokens)
        .min(state.config.max_output_tokens_cap);
    let prompt_tokens = match state.backend.prompt_tokens(&prompt) {
        Ok(count) => count,
        Err(error) => return error_response(error),
    };
    if prompt_tokens + max_new_tokens + state.config.spec_headroom > state.config.max_seq_len {
        return error_response(ApiError::invalid(format!(
            "prompt ({prompt_tokens} tokens) + max_output_tokens ({max_new_tokens}) + speculative headroom ({headroom}) exceeds the {max_seq_len}-token context capacity",
            headroom = state.config.spec_headroom,
            max_seq_len = state.config.max_seq_len
        )));
    }

    let generation = match state.backend.generate(prompt, max_new_tokens) {
        Ok(generation) => generation,
        Err(error) => return error_response(error),
    };

    let response_id = new_response_id();
    let created_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let emitter = ResponseEmitter::new(
        response_id,
        state.backend.model_name().to_string(),
        created_at,
    );

    tracing::info!(
        request_id = generation.request_id,
        prompt_tokens,
        max_new_tokens,
        tools = validated.tools.len(),
        "request admitted"
    );
    let disconnect = CancellationToken::new();
    let (tx, rx) = mpsc::channel::<ApiEvent>(state.config.stream_buffer);
    tokio::spawn(pump(
        state.backend.clone(),
        generation,
        emitter,
        tx,
        disconnect.clone(),
        max_new_tokens,
        prompt_tokens,
    ));

    let guard = DisconnectGuard(disconnect);
    let events = stream::unfold((rx, guard), |(mut rx, guard)| async move {
        let event = rx.recv().await?;
        Some((event, (rx, guard)))
    })
    .map(|event| {
        Ok::<Event, std::convert::Infallible>(
            Event::default()
                .event(event.event_name())
                .json_data(&event)
                .expect("ApiEvent always serializes"),
        )
    });
    // A short heartbeat also detects disconnects while the pump is blocked on
    // a full event buffer (hyper notices closed connections on write).
    Sse::new(events)
        .keep_alive(KeepAlive::default().interval(std::time::Duration::from_secs(1)))
        .into_response()
}

/// Cancels the pump when axum drops the response body (client disconnect).
struct DisconnectGuard(CancellationToken);

impl Drop for DisconnectGuard {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

async fn send_or_cancel(
    backend: &Arc<dyn GenerationBackend>,
    request_id: engine::types::RequestId,
    tx: &mpsc::Sender<ApiEvent>,
    events: Vec<ApiEvent>,
    stream: &mut BoxStream<'static, Result<String, engine::error::EngineError>>,
    disconnect: &CancellationToken,
) -> bool {
    for event in events {
        let sent = tokio::select! {
            result = tx.send(event) => result.is_ok(),
            _ = disconnect.cancelled() => false,
        };
        if !sent {
            info!(request_id, "consumer gone; cancelling engine request");
            backend.cancel(request_id);
            drain(stream).await;
            return false;
        }
    }
    true
}

async fn drain(stream: &mut BoxStream<'static, Result<String, engine::error::EngineError>>) {
    while let Some(item) = stream.next().await {
        if item.is_err() {
            break;
        }
    }
}

async fn pump(
    backend: Arc<dyn GenerationBackend>,
    generation: crate::backend::Generation,
    mut emitter: ResponseEmitter,
    tx: mpsc::Sender<ApiEvent>,
    disconnect: CancellationToken,
    max_new_tokens: usize,
    prompt_tokens: usize,
) {
    let request_id = generation.request_id;
    let mut stream = generation.deltas;
    let mut parser = ToolCallParser::new();
    if !send_or_cancel(
        &backend,
        request_id,
        &tx,
        vec![emitter.created()],
        &mut stream,
        &disconnect,
    )
    .await
    {
        return;
    }

    let mut terminal_error = None;
    loop {
        tokio::select! {
            _ = disconnect.cancelled() => {
                info!(request_id, "client disconnected; cancelling engine request");
                backend.cancel(request_id);
                drain(&mut stream).await;
                return;
            }
            item = stream.next() => match item {
                None => break,
                Some(Ok(text)) => {
                    let mut events = Vec::new();
                    for segment in parser.feed(&text) {
                        events.extend(emitter.on_segment(segment));
                    }
                    if !send_or_cancel(&backend, request_id, &tx, events, &mut stream, &disconnect)
                        .await
                    {
                        return;
                    }
                }
                Some(Err(error)) => {
                    terminal_error = Some(error);
                    break;
                }
            }
        }
    }

    let mut events = Vec::new();
    for segment in parser.finish() {
        events.extend(emitter.on_segment(segment));
    }
    match terminal_error {
        Some(error) => {
            let api = engine_error_to_api(&error);
            warn!(request_id, code = %api.code, "generation failed: {}", api.message);
            events.extend(emitter.finish_failed(&api.code, &api.message));
        }
        None => {
            let stats = backend.take_stats(request_id);
            let output_tokens = stats.and_then(|stats| stats.generated_tokens).unwrap_or(0);
            let elapsed_ms = stats.map(|stats| stats.elapsed.as_secs_f64() * 1000.0);
            let ttft_ms = stats.and_then(|stats| {
                stats.time_to_first_text.map(|d| d.as_secs_f64() * 1000.0)
            });
            // Request-level output TPS (includes queue + prefill); decode TPS
            // approximates steady-state generation by excluding TTFT.
            let tps = stats
                .and_then(|stats| stats.tokens_per_second())
                .map(|v| v.round() as u64);
            let decode_tps = stats.and_then(|stats| {
                let tokens = stats.generated_tokens?;
                let decode = stats.elapsed.checked_sub(stats.time_to_first_text?)?;
                (tokens > 1 && !decode.is_zero())
                    .then(|| ((tokens - 1) as f64 / decode.as_secs_f64()).round() as u64)
            });
            tracing::info!(
                request_id,
                output_tokens,
                elapsed_ms,
                ttft_ms,
                tps,
                decode_tps,
                "request finished"
            );
            let usage = Usage {
                input_tokens: prompt_tokens,
                output_tokens,
                total_tokens: prompt_tokens + output_tokens,
            };
            // The engine does not surface EOS separately; reaching the budget
            // exactly is treated as truncation (documented heuristic).
            if output_tokens >= max_new_tokens {
                events.extend(emitter.finish_incomplete(usage));
            } else {
                events.extend(emitter.finish_completed(usage));
            }
        }
    }
    let _ = send_or_cancel(&backend, request_id, &tx, events, &mut stream, &disconnect).await;
}

/// Bind strictly to loopback; public hosting is outside W16 scope.
pub async fn serve(
    backend: Arc<dyn GenerationBackend>,
    config: ServerConfig,
    port: u16,
    shutdown: CancellationToken,
) -> anyhow::Result<()> {
    let app = router(backend, config);
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    tracing::info!("listening on http://{}", listener.local_addr()?);
    axum::serve(listener, app)
        .with_graceful_shutdown(async move { shutdown.cancelled().await })
        .await?;
    Ok(())
}
