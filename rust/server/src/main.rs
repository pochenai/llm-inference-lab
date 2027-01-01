//! W16 local Responses API server over Qwen3.5-35B-A3B (BF16, greedy).
//!
//! Binds 127.0.0.1 only; no authentication (local experiment scope).

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::EnvFilter;

use engine::runner::kv_pool::KVPool;
use server::backend::GenerationBackend;
use server::http::{serve, ServerConfig};
use server::setup::{build_qwen35, EngineOptions};

#[derive(Parser)]
#[command(name = "w16-server", about = "Local HTTP/SSE Responses API over the engine Runner")]
struct Cli {
    /// Model directory (Qwen3.5 BF16 checkpoint with tokenizer.json).
    #[arg(long)]
    model_dir: PathBuf,
    /// Model name advertised to clients (must match the Codex provider model).
    #[arg(long, default_value = "qwen3.5-35b-a3b")]
    model_name: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// KV context length per request.
    #[arg(long, default_value_t = 16384)]
    max_seq_len: usize,
    /// Concurrent KV rows (request capacity).
    #[arg(long, default_value_t = 4)]
    max_rows: usize,
    /// Admission cap; excess requests get HTTP 429.
    #[arg(long, default_value_t = 4)]
    max_in_flight: usize,
    /// Per-forward prefill chunk budget.
    #[arg(long, default_value_t = 512)]
    chunk_budget: usize,
    /// Default output budget when the request omits max_output_tokens.
    #[arg(long, default_value_t = 2048)]
    max_output_tokens: usize,
    /// Hard cap on output tokens per request.
    #[arg(long, default_value_t = 8192)]
    max_output_tokens_cap: usize,
    /// Request body limit in bytes.
    #[arg(long, default_value_t = 4 * 1024 * 1024)]
    max_body_bytes: usize,
    /// Engine per-request stream buffer (backpressure boundary).
    #[arg(long, default_value_t = 64)]
    max_stream_buffer: usize,
    /// Adapter event buffer per request.
    #[arg(long, default_value_t = 256)]
    stream_buffer: usize,
    #[arg(long, default_value_t = false)]
    cuda_graph: bool,
}

#[tokio::main(flavor = "multi_thread", worker_threads = 4)]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .init();
    let cli = Cli::parse();

    let handle = build_qwen35(EngineOptions {
        model_dir: cli.model_dir,
        model_name: cli.model_name,
        max_seq_len: cli.max_seq_len,
        max_rows: cli.max_rows,
        max_in_flight: cli.max_in_flight,
        chunk_budget: cli.chunk_budget,
        max_stream_buffer: cli.max_stream_buffer,
        cuda_graph: cli.cuda_graph,
    })
    .await?;

    let config = ServerConfig {
        max_output_tokens: cli.max_output_tokens,
        max_output_tokens_cap: cli.max_output_tokens_cap,
        max_seq_len: cli.max_seq_len,
        max_body_bytes: cli.max_body_bytes,
        stream_buffer: cli.stream_buffer,
    };

    let shutdown = CancellationToken::new();
    let signal_shutdown = shutdown.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            tracing::info!("ctrl-c received; shutting down");
            signal_shutdown.cancel();
        }
    });

    serve(handle.backend.clone(), config, cli.port, shutdown.clone()).await?;

    let in_flight = handle.backend.in_flight();
    let kv_after = handle.pool.metrics().layers.assigned_bytes;
    handle.shutdown().await?;
    tracing::info!(
        in_flight_after = in_flight,
        kv_assigned_after = kv_after,
        "shutdown complete"
    );
    Ok(())
}
