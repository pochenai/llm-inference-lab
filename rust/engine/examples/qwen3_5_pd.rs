//! Multi-process Qwen3.5 Prefill/Decode disaggregation example.
//!
//! Runs independent Prefill and Decode OS processes communicating over a
//! lightweight TCP control plane (`runner::pd::tcp`) and Mooncake Transfer Engine
//! TCP data plane (`--features mooncake`), with requests routed through the
//! existing `Scheduler`.
//!
//! Subcommands:
//! - `decode`:  standalone Decode process (`DecodeRunner` + `TcpDecodeServer`).
//! - `prefill`: standalone Prefill process (`PrefillRunner` + `TcpPrefillServer`).
//! - `route`:   Router/client process (`Scheduler` + `TcpPdForwarder`).
//! - `demo`:    single-command self-check that spawns separate `decode` and
//!              `prefill` child processes, routes prompts through `Scheduler`,
//!              and compares outputs against a local Unified baseline.

use std::{
    net::SocketAddr,
    num::NonZeroUsize,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{bail, Result};
use clap::{Parser, Subcommand, ValueEnum};
use engine::{
    runner::pd::TcpPdForwarder,
    scheduler::{
        CacheNamespace, DestinationId, RandomPrefixPolicy, RequestStats, RoutingConfig, Scheduler,
        SchedulerObserver,
    },
    types::{RequestId, SamplingConfig, SessionRequest},
};
use futures::StreamExt;
use tokio_util::sync::CancellationToken;

#[cfg(feature = "mooncake")]
use anyhow::Context;
#[cfg(feature = "mooncake")]
use cutile::core::{bf16, ElementType};
#[cfg(feature = "mooncake")]
use engine::runner::{
    kv_pool::KVPool,
    loader::WeightElement,
    model::{Qwen3_5ParallelConfig, Qwen3_5ParallelEngine, Qwen3_5ParallelStatePool},
    model_runner::RunnerBuilder,
    pd::{
        DecodeRunner, DecodeRunnerConfig, PdPeerInfo, PrefillRunner, PrefillRunnerConfig,
        Qwen3_5ShardTransferAdapter, TcpDecodeServer, TcpPrefillServer,
    },
    transfer::{HostStagingPool, MooncakeConfig, MooncakeTransferBackend, TransferRuntimeConfig},
};
#[cfg(feature = "mooncake")]
use std::process::Stdio;
#[cfg(feature = "mooncake")]
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    process::Command,
    sync::mpsc,
};

#[derive(Default)]
struct RouteStats {
    received: usize,
    succeeded: usize,
    generated_tokens: usize,
}

#[derive(Default)]
struct RouteStatsObserver {
    stats: Mutex<RouteStats>,
}

impl SchedulerObserver for RouteStatsObserver {
    fn request_received(&self, _request_id: RequestId) {
        self.stats.lock().unwrap().received += 1;
    }

    fn request_finished(
        &self,
        _request_id: RequestId,
        stats: &RequestStats,
        result: &Result<(), engine::error::EngineError>,
    ) {
        let mut g = self.stats.lock().unwrap();
        if result.is_ok() {
            g.succeeded += 1;
            if let Some(tokens) = stats.generated_tokens {
                g.generated_tokens += tokens;
            }
        }
    }
}

const DEFAULT_NAMESPACE: CacheNamespace = CacheNamespace(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum DtypeArg {
    Bf16,
    F32,
}

#[cfg(feature = "mooncake")]
impl DtypeArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }
}

#[derive(Parser)]
#[command(about = "Qwen3.5 multi-process Prefill/Decode disaggregation example")]
struct Cli {
    #[command(subcommand)]
    command: SubCmd,
}

#[derive(Subcommand)]
enum SubCmd {
    /// Start a standalone Decode worker process.
    Decode {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, default_value = "127.0.0.1:30001")]
        control_addr: SocketAddr,
        #[arg(long, alias = "tp-size", default_value_t = 2)]
        tp: usize,
        #[arg(long, alias = "attention-tp-size")]
        attention_tp: Option<usize>,
        #[arg(long, alias = "ep-size", default_value_t = 2)]
        ep: usize,
        #[arg(long, value_enum, default_value_t = DtypeArg::Bf16)]
        dtype: DtypeArg,
        /// Execute logical ranks on one physical GPU using simulated host collectives.
        #[arg(long)]
        simulate: bool,
        #[arg(long, value_delimiter = ',', default_value = "0")]
        devices: Vec<usize>,
        #[arg(long, default_value_t = 64)]
        max_seq_len: usize,
        #[arg(long, default_value_t = 4)]
        max_rows: usize,
        #[arg(long, default_value_t = 128)]
        num_slots: usize,
    },
    /// Start a standalone Prefill worker process paired with a Decode worker.
    Prefill {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, default_value = "127.0.0.1:30000")]
        control_addr: SocketAddr,
        #[arg(long, default_value = "127.0.0.1:30001")]
        decode_addr: SocketAddr,
        #[arg(long, alias = "tp-size", default_value_t = 2)]
        tp: usize,
        #[arg(long, alias = "attention-tp-size")]
        attention_tp: Option<usize>,
        #[arg(long, alias = "ep-size", default_value_t = 2)]
        ep: usize,
        #[arg(long, value_enum, default_value_t = DtypeArg::Bf16)]
        dtype: DtypeArg,
        /// Execute logical ranks on one physical GPU using simulated host collectives.
        #[arg(long)]
        simulate: bool,
        #[arg(long, value_delimiter = ',', default_value = "0")]
        devices: Vec<usize>,
        #[arg(long, default_value_t = 64)]
        max_seq_len: usize,
        #[arg(long, default_value_t = 4)]
        max_rows: usize,
        #[arg(long, default_value_t = 128)]
        num_slots: usize,
    },
    /// Route prompts through Scheduler to an already-running Prefill/Decode pair.
    Route {
        #[arg(long, default_value = "127.0.0.1:30000")]
        prefill_addr: SocketAddr,
        #[arg(long, default_value = "127.0.0.1:30001")]
        decode_addr: SocketAddr,
        #[arg(long = "prompt", default_values_t = vec!["hello world".to_owned()])]
        prompts: Vec<String>,
        #[arg(long, default_value = "16")]
        max_new_tokens: NonZeroUsize,
        /// Submit all prompts concurrently through Scheduler.
        #[arg(long)]
        concurrent: bool,
        /// Wrap prompts in Qwen3.5 chat template tags.
        #[arg(long)]
        chat_template: bool,
    },
    /// Single-command self-check: spawns separate Decode and Prefill child processes,
    /// routes prompts via Scheduler + Mooncake TCP, and compares against Unified.
    Demo {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long = "prompt", default_values_t = vec!["hello world".to_owned(), "rust inference".to_owned()])]
        prompts: Vec<String>,
        #[arg(long, default_value = "8")]
        max_new_tokens: NonZeroUsize,
        #[arg(long, default_value_t = 2)]
        p_tp: usize,
        #[arg(long)]
        p_attention_tp: Option<usize>,
        #[arg(long, default_value_t = 2)]
        p_ep: usize,
        #[arg(long, default_value_t = 2)]
        d_tp: usize,
        #[arg(long)]
        d_attention_tp: Option<usize>,
        #[arg(long, default_value_t = 2)]
        d_ep: usize,
        #[arg(long, value_enum, default_value_t = DtypeArg::Bf16)]
        dtype: DtypeArg,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        simulate: bool,
        #[arg(long, value_delimiter = ',', default_value = "0")]
        devices: Vec<usize>,
        #[arg(long)]
        concurrent: bool,
        #[arg(long)]
        chat_template: bool,
        #[arg(long)]
        skip_unified: bool,
    },
}

fn format_prompt(raw: &str, chat_template: bool) -> String {
    if chat_template {
        format!("<|im_start|>user\n{raw}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    } else {
        raw.to_owned()
    }
}

#[cfg(feature = "mooncake")]
async fn load_parallel_model<T: WeightElement + ElementType>(
    model_dir: &PathBuf,
    layout: Qwen3_5ParallelConfig,
    simulate: bool,
    devices: &[usize],
) -> Result<Arc<Qwen3_5ParallelEngine<T>>> {
    if simulate || (layout.tp_size == 1 && devices.len() == 1) {
        let dev = *devices.first().context("provide at least one device")?;
        return Ok(Arc::new(
            Qwen3_5ParallelEngine::<T>::simulated(model_dir, dev, layout).await?,
        ));
    }
    #[cfg(feature = "nccl")]
    {
        Ok(Arc::new(
            Qwen3_5ParallelEngine::<T>::nccl(model_dir, devices, layout).await?,
        ))
    }
    #[cfg(not(feature = "nccl"))]
    {
        bail!("physical multi-GPU ranks require --features nccl, or pass --simulate");
    }
}

#[cfg(feature = "mooncake")]
async fn wait_shutdown_signal() -> Result<()> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut term = signal(SignalKind::terminate())?;
        tokio::select! {
            res = tokio::signal::ctrl_c() => res?,
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        tokio::signal::ctrl_c().await?;
    }
    Ok(())
}

#[cfg(feature = "mooncake")]
async fn run_decode_typed<T: WeightElement + ElementType>(
    model_dir: PathBuf,
    control_addr: SocketAddr,
    layout: Qwen3_5ParallelConfig,
    dtype: DtypeArg,
    simulate: bool,
    devices: Vec<usize>,
    max_seq_len: usize,
    max_rows: usize,
    num_slots: usize,
) -> Result<()> {
    let started = Instant::now();
    let model = load_parallel_model::<T>(&model_dir, layout, simulate, &devices).await?;
    let mut cfg = model.kv_pool_config(max_seq_len)?;
    cfg.max_rows = max_rows;
    cfg.num_slots = num_slots;
    let pool = Qwen3_5ParallelStatePool::new(&model, cfg).await?;
    let initial_metrics = pool.metrics();
    let policy = cuda_async::device_context::global_policy(devices[0])?;

    let backend = MooncakeTransferBackend::new(MooncakeConfig::default())?;
    let slot_bytes = model.max_rank_transfer_bytes(max_seq_len)?;
    let staging_slots = max_rows * layout.tp_size;
    let staging_pool = HostStagingPool::new_registered(&backend, staging_slots, slot_bytes)?;
    let adapter = Arc::new(Qwen3_5ShardTransferAdapter::<T>::for_decode(
        layout,
        staging_pool.clone(),
    ));
    let cancel = CancellationToken::new();
    let local_info = PdPeerInfo {
        tp_size: layout.tp_size,
        attention_tp_size: layout.attention_tp_size,
        ep_size: layout.ep_size,
        dtype: dtype.as_str().to_owned(),
        namespace: DEFAULT_NAMESPACE,
    };
    let channels = TcpDecodeServer::bind(control_addr, local_info, cancel.clone()).await?;
    let decode = DecodeRunner::new(
        model,
        pool.clone(),
        policy,
        adapter,
        backend,
        DecodeRunnerConfig {
            namespace: DEFAULT_NAMESPACE,
            max_pending_imports: max_rows,
            transfer_config: TransferRuntimeConfig {
                max_active_transfers: max_rows,
                max_registered_bytes: 512 * 1024 * 1024,
            },
        },
        channels.control_rx,
        channels.control_tx,
        channels.reply_tx,
    )?;

    eprintln!(
        "[decode pid={}] loaded {:?} ({}) in {:.2}s; staging={}x{}B pre-registered; listening on {}",
        std::process::id(),
        layout,
        dtype.as_str(),
        started.elapsed().as_secs_f64(),
        staging_pool.num_slots(),
        staging_pool.slot_bytes(),
        channels.local_addr
    );
    println!("READY decode {}", channels.local_addr);

    let run_handle = tokio::spawn(decode.run(cancel.clone()));
    wait_shutdown_signal().await?;
    cancel.cancel();
    let _ = run_handle.await;
    channels.task.abort();
    eprintln!(
        "[decode pid={}] stopped; pool released={} staging_free={}/{}",
        std::process::id(),
        pool.metrics() == initial_metrics,
        staging_pool.free_slots(),
        staging_pool.num_slots()
    );
    Ok(())
}

#[cfg(feature = "mooncake")]
async fn run_prefill_typed<T: WeightElement + ElementType>(
    model_dir: PathBuf,
    control_addr: SocketAddr,
    decode_addr: SocketAddr,
    layout: Qwen3_5ParallelConfig,
    dtype: DtypeArg,
    simulate: bool,
    devices: Vec<usize>,
    max_seq_len: usize,
    max_rows: usize,
    num_slots: usize,
) -> Result<()> {
    let started = Instant::now();
    let model = load_parallel_model::<T>(&model_dir, layout, simulate, &devices).await?;
    let mut cfg = model.kv_pool_config(max_seq_len)?;
    cfg.max_rows = max_rows;
    cfg.num_slots = num_slots;
    let pool = Qwen3_5ParallelStatePool::new(&model, cfg).await?;
    let initial_metrics = pool.metrics();
    let policy = cuda_async::device_context::global_policy(devices[0])?;

    let cancel = CancellationToken::new();
    let local_info = PdPeerInfo {
        tp_size: layout.tp_size,
        attention_tp_size: layout.attention_tp_size,
        ep_size: layout.ep_size,
        dtype: dtype.as_str().to_owned(),
        namespace: DEFAULT_NAMESPACE,
    };
    let channels =
        TcpPrefillServer::bind_and_connect(control_addr, decode_addr, local_info, cancel.clone())
            .await?;
    let dst_layout = Qwen3_5ParallelConfig {
        tp_size: channels.decode_peer.tp_size,
        attention_tp_size: channels.decode_peer.attention_tp_size,
        ep_size: channels.decode_peer.ep_size,
    };
    let backend = MooncakeTransferBackend::new(MooncakeConfig::default())?;
    let slot_bytes = model.max_rank_transfer_bytes(max_seq_len)?;
    let staging_slots = max_rows * layout.tp_size;
    let staging_pool = HostStagingPool::new_registered(&backend, staging_slots, slot_bytes)?;
    let adapter = Arc::new(Qwen3_5ShardTransferAdapter::<T>::new(
        layout,
        dst_layout,
        staging_pool.clone(),
    ));
    let prefill = PrefillRunner::new(
        model,
        pool.clone(),
        policy,
        adapter,
        backend,
        PrefillRunnerConfig {
            namespace: DEFAULT_NAMESPACE,
            max_pending_exports: max_rows,
            transfer_config: TransferRuntimeConfig {
                max_active_transfers: max_rows.min(2).max(1),
                max_registered_bytes: 512 * 1024 * 1024,
            },
        },
        channels.command_rx,
        channels.reply_tx,
        channels.control_tx,
        channels.control_rx,
    )?;

    eprintln!(
        "[prefill pid={}] loaded {:?} -> decode {:?} ({}) in {:.2}s; staging={}x{}B pre-registered; listening on {}",
        std::process::id(),
        layout,
        dst_layout,
        dtype.as_str(),
        started.elapsed().as_secs_f64(),
        staging_pool.num_slots(),
        staging_pool.slot_bytes(),
        channels.local_addr
    );
    println!("READY prefill {}", channels.local_addr);

    let run_handle = tokio::spawn(prefill.run(cancel.clone()));
    wait_shutdown_signal().await?;
    cancel.cancel();
    let _ = run_handle.await;
    channels.task.abort();
    eprintln!(
        "[prefill pid={}] stopped; pool released={} staging_free={}/{}",
        std::process::id(),
        pool.metrics() == initial_metrics,
        staging_pool.free_slots(),
        staging_pool.num_slots()
    );
    Ok(())
}

async fn run_route(
    prefill_addr: SocketAddr,
    decode_addr: SocketAddr,
    prompts: &[String],
    max_new_tokens: usize,
    concurrent: bool,
    chat_template: bool,
) -> Result<Vec<String>> {
    let cancel = CancellationToken::new();
    let observer = Arc::new(RouteStatsObserver::default());
    let forwarding = TcpPdForwarder::connect_pair(
        DestinationId(1),
        DEFAULT_NAMESPACE,
        prefill_addr,
        decode_addr,
        cancel.clone(),
    )
    .await?;
    let scheduler = Scheduler::with_routing(
        cancel.clone(),
        forwarding,
        RoutingConfig {
            namespace: DEFAULT_NAMESPACE,
            ..Default::default()
        },
        RandomPrefixPolicy,
        vec![observer.clone()],
    )?;

    let started = Instant::now();
    let mut outputs = Vec::with_capacity(prompts.len());
    if concurrent {
        let mut handles = Vec::with_capacity(prompts.len());
        for (idx, raw) in prompts.iter().enumerate() {
            let sched = scheduler.clone();
            let text = format_prompt(raw, chat_template);
            handles.push(tokio::spawn(async move {
                let t0 = Instant::now();
                let mut req = SessionRequest::new(None, text);
                req.sampling = Some(SamplingConfig {
                    max_new_tokens: Some(max_new_tokens),
                    ..Default::default()
                });
                let mut stream = Box::pin(sched.execute_stream(req)?);
                let mut ttft: Option<Duration> = None;
                let mut out = String::new();
                while let Some(chunk) = stream.next().await {
                    let chunk = chunk?;
                    if ttft.is_none() && !chunk.output.is_empty() {
                        ttft = Some(t0.elapsed());
                    }
                    out.push_str(&chunk.output);
                }
                Ok::<_, anyhow::Error>((idx, out, ttft, t0.elapsed()))
            }));
        }
        let mut collected = Vec::with_capacity(handles.len());
        for h in handles {
            collected.push(h.await??);
        }
        collected.sort_by_key(|(idx, _, _, _)| *idx);
        for (idx, out, ttft, elapsed) in collected {
            println!("[prompt {idx}] {out}");
            eprintln!(
                "[route prompt {idx}] ttft={:.1}ms total={:.1}ms",
                ttft.unwrap_or_default().as_secs_f64() * 1000.0,
                elapsed.as_secs_f64() * 1000.0
            );
            outputs.push(out);
        }
    } else {
        for (idx, raw) in prompts.iter().enumerate() {
            let t0 = Instant::now();
            let mut req = SessionRequest::new(None, format_prompt(raw, chat_template));
            req.sampling = Some(SamplingConfig {
                max_new_tokens: Some(max_new_tokens),
                ..Default::default()
            });
            let mut stream = Box::pin(scheduler.execute_stream(req)?);
            let mut ttft: Option<Duration> = None;
            let mut out = String::new();
            while let Some(chunk) = stream.next().await {
                let chunk = chunk?;
                if ttft.is_none() && !chunk.output.is_empty() {
                    ttft = Some(t0.elapsed());
                }
                out.push_str(&chunk.output);
            }
            println!("[prompt {idx}] {out}");
            eprintln!(
                "[route prompt {idx}] ttft={:.1}ms total={:.1}ms",
                ttft.unwrap_or_default().as_secs_f64() * 1000.0,
                t0.elapsed().as_secs_f64() * 1000.0
            );
            outputs.push(out);
        }
    }

    let snap = observer.stats.lock().unwrap();
    eprintln!(
        "[route summary] requests={} succeeded={} generated_tokens={} elapsed={:.3}s",
        snap.received,
        snap.succeeded,
        snap.generated_tokens,
        started.elapsed().as_secs_f64()
    );
    drop(snap);
    cancel.cancel();
    scheduler.wait_stopped().await;
    Ok(outputs)
}

#[cfg(feature = "mooncake")]
async fn run_unified_reference_typed<T: WeightElement + ElementType>(
    model_dir: &PathBuf,
    layout: Qwen3_5ParallelConfig,
    simulate: bool,
    devices: &[usize],
    prompts: &[String],
    max_new_tokens: usize,
    chat_template: bool,
) -> Result<Vec<String>> {
    let model = load_parallel_model::<T>(model_dir, layout, simulate, devices).await?;
    let mut cfg = model.kv_pool_config(64)?;
    cfg.max_rows = 4;
    cfg.num_slots = 128;
    let pool = Qwen3_5ParallelStatePool::new(&model, cfg).await?;
    let policy = cuda_async::device_context::global_policy(devices[0])?;

    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (reply_tx, reply_rx) = mpsc::unbounded_channel();
    let cancel = CancellationToken::new();
    let scheduler = Scheduler::new(cancel.child_token(), cmd_tx, reply_rx);
    let owned_model = Arc::try_unwrap(model)
        .map_err(|_| anyhow::anyhow!("failed to unwrap unified reference model"))?;
    let runner = RunnerBuilder::default()
        .with_overlap(false)
        .with_model_factory(move || async move { Ok(owned_model) })
        .with_pool_factory(move |_| async move { Ok(pool) })
        .with_policy_factory(move || Ok(policy))
        .build(cmd_rx, reply_tx)
        .await?;
    let handle = tokio::spawn(runner.run(cancel.child_token()));
    let mut out = Vec::with_capacity(prompts.len());
    for raw in prompts {
        let mut req = SessionRequest::new(None, format_prompt(raw, chat_template));
        req.sampling = Some(SamplingConfig {
            max_new_tokens: Some(max_new_tokens),
            ..Default::default()
        });
        let resp = scheduler.execute(req).await?;
        out.push(resp.output);
    }
    cancel.cancel();
    scheduler.wait_stopped().await;
    handle.await?;
    Ok(out)
}

#[cfg(feature = "mooncake")]
async fn read_ready_addr(
    stdout: tokio::process::ChildStdout,
    expected_role: &str,
) -> Result<SocketAddr> {
    let mut reader = BufReader::new(stdout).lines();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(120);
    while let Some(line) = tokio::time::timeout_at(deadline, reader.next_line())
        .await
        .with_context(|| format!("timed out waiting for {expected_role} READY line"))??
    {
        if let Some(rest) = line.strip_prefix(&format!("READY {expected_role} ")) {
            return rest
                .trim()
                .parse::<SocketAddr>()
                .with_context(|| format!("invalid READY addr '{rest}'"));
        }
    }
    bail!("{expected_role} child exited before printing READY")
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        SubCmd::Decode {
            model_dir,
            control_addr,
            tp,
            attention_tp,
            ep,
            dtype,
            simulate,
            devices,
            max_seq_len,
            max_rows,
            num_slots,
        } => {
            #[cfg(not(feature = "mooncake"))]
            {
                let _ = (
                    model_dir,
                    control_addr,
                    tp,
                    attention_tp,
                    ep,
                    dtype,
                    simulate,
                    devices,
                    max_seq_len,
                    max_rows,
                    num_slots,
                );
                bail!("rebuild with --features mooncake to run Decode over Mooncake TCP");
            }
            #[cfg(feature = "mooncake")]
            {
                let layout = Qwen3_5ParallelConfig {
                    tp_size: tp,
                    attention_tp_size: attention_tp.unwrap_or(tp),
                    ep_size: ep,
                };
                match dtype {
                    DtypeArg::Bf16 => {
                        run_decode_typed::<bf16>(
                            model_dir,
                            control_addr,
                            layout,
                            dtype,
                            simulate,
                            devices,
                            max_seq_len,
                            max_rows,
                            num_slots,
                        )
                        .await
                    }
                    DtypeArg::F32 => {
                        run_decode_typed::<f32>(
                            model_dir,
                            control_addr,
                            layout,
                            dtype,
                            simulate,
                            devices,
                            max_seq_len,
                            max_rows,
                            num_slots,
                        )
                        .await
                    }
                }
            }
        }
        SubCmd::Prefill {
            model_dir,
            control_addr,
            decode_addr,
            tp,
            attention_tp,
            ep,
            dtype,
            simulate,
            devices,
            max_seq_len,
            max_rows,
            num_slots,
        } => {
            #[cfg(not(feature = "mooncake"))]
            {
                let _ = (
                    model_dir,
                    control_addr,
                    decode_addr,
                    tp,
                    attention_tp,
                    ep,
                    dtype,
                    simulate,
                    devices,
                    max_seq_len,
                    max_rows,
                    num_slots,
                );
                bail!("rebuild with --features mooncake to run Prefill over Mooncake TCP");
            }
            #[cfg(feature = "mooncake")]
            {
                let layout = Qwen3_5ParallelConfig {
                    tp_size: tp,
                    attention_tp_size: attention_tp.unwrap_or(tp),
                    ep_size: ep,
                };
                match dtype {
                    DtypeArg::Bf16 => {
                        run_prefill_typed::<bf16>(
                            model_dir,
                            control_addr,
                            decode_addr,
                            layout,
                            dtype,
                            simulate,
                            devices,
                            max_seq_len,
                            max_rows,
                            num_slots,
                        )
                        .await
                    }
                    DtypeArg::F32 => {
                        run_prefill_typed::<f32>(
                            model_dir,
                            control_addr,
                            decode_addr,
                            layout,
                            dtype,
                            simulate,
                            devices,
                            max_seq_len,
                            max_rows,
                            num_slots,
                        )
                        .await
                    }
                }
            }
        }
        SubCmd::Route {
            prefill_addr,
            decode_addr,
            prompts,
            max_new_tokens,
            concurrent,
            chat_template,
        } => {
            let _ = run_route(
                prefill_addr,
                decode_addr,
                &prompts,
                max_new_tokens.get(),
                concurrent,
                chat_template,
            )
            .await?;
            Ok(())
        }
        SubCmd::Demo {
            model_dir,
            prompts,
            max_new_tokens,
            p_tp,
            p_attention_tp,
            p_ep,
            d_tp,
            d_attention_tp,
            d_ep,
            dtype,
            simulate,
            devices,
            concurrent,
            chat_template,
            skip_unified,
        } => {
            #[cfg(not(feature = "mooncake"))]
            {
                let _ = (
                    model_dir,
                    prompts,
                    max_new_tokens,
                    p_tp,
                    p_attention_tp,
                    p_ep,
                    d_tp,
                    d_attention_tp,
                    d_ep,
                    dtype,
                    simulate,
                    devices,
                    concurrent,
                    chat_template,
                    skip_unified,
                );
                bail!("rebuild with --features mooncake to run the two-process PD demo");
            }
            #[cfg(feature = "mooncake")]
            {
                let exe = std::env::current_exe().context("locate qwen3_5_pd binary")?;
                let dev_arg = devices
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(",");

                let mut d_cmd = Command::new(&exe);
                d_cmd
                    .arg("decode")
                    .arg("--model-dir")
                    .arg(&model_dir)
                    .arg("--control-addr")
                    .arg("127.0.0.1:0")
                    .arg("--tp")
                    .arg(d_tp.to_string())
                    .arg("--attention-tp")
                    .arg(d_attention_tp.unwrap_or(d_tp).to_string())
                    .arg("--ep")
                    .arg(d_ep.to_string())
                    .arg("--dtype")
                    .arg(dtype.as_str())
                    .arg("--devices")
                    .arg(&dev_arg)
                    .stdout(Stdio::piped())
                    .stderr(Stdio::inherit());
                if simulate {
                    d_cmd.arg("--simulate");
                }
                let mut decode_child = d_cmd.spawn().context("spawn decode child")?;
                let decode_addr =
                    read_ready_addr(decode_child.stdout.take().unwrap(), "decode").await?;

                let mut p_cmd = Command::new(&exe);
                p_cmd
                    .arg("prefill")
                    .arg("--model-dir")
                    .arg(&model_dir)
                    .arg("--control-addr")
                    .arg("127.0.0.1:0")
                    .arg("--decode-addr")
                    .arg(decode_addr.to_string())
                    .arg("--tp")
                    .arg(p_tp.to_string())
                    .arg("--attention-tp")
                    .arg(p_attention_tp.unwrap_or(p_tp).to_string())
                    .arg("--ep")
                    .arg(p_ep.to_string())
                    .arg("--dtype")
                    .arg(dtype.as_str())
                    .arg("--devices")
                    .arg(&dev_arg)
                    .stdout(Stdio::piped())
                    .stderr(Stdio::inherit());
                if simulate {
                    p_cmd.arg("--simulate");
                }
                let mut prefill_child = p_cmd.spawn().context("spawn prefill child")?;
                let prefill_addr =
                    read_ready_addr(prefill_child.stdout.take().unwrap(), "prefill").await?;

                let pd_res = run_route(
                    prefill_addr,
                    decode_addr,
                    &prompts,
                    max_new_tokens.get(),
                    concurrent,
                    chat_template,
                )
                .await;

                // Terminate child processes cleanly.
                let _ = prefill_child.kill().await;
                let _ = decode_child.kill().await;
                let _ = prefill_child.wait().await;
                let _ = decode_child.wait().await;

                let pd_outputs = pd_res?;
                if !skip_unified {
                    let ref_layout = Qwen3_5ParallelConfig {
                        tp_size: d_tp,
                        attention_tp_size: d_attention_tp.unwrap_or(d_tp),
                        ep_size: d_ep,
                    };
                    let unified = match dtype {
                        DtypeArg::Bf16 => {
                            run_unified_reference_typed::<bf16>(
                                &model_dir,
                                ref_layout,
                                simulate,
                                &devices,
                                &prompts,
                                max_new_tokens.get(),
                                chat_template,
                            )
                            .await?
                        }
                        DtypeArg::F32 => {
                            run_unified_reference_typed::<f32>(
                                &model_dir,
                                ref_layout,
                                simulate,
                                &devices,
                                &prompts,
                                max_new_tokens.get(),
                                chat_template,
                            )
                            .await?
                        }
                    };
                    anyhow::ensure!(
                        pd_outputs == unified,
                        "two-process PD outputs {:?} differed from Unified {:?}",
                        pd_outputs,
                        unified
                    );
                    eprintln!(
                        "[demo] verified two-process PD == Unified across {} prompt(s)",
                        prompts.len()
                    );
                }
                Ok(())
            }
        }
    }
}
