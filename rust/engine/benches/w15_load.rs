//! W15 End-to-End Load Validation & Integrated Acceptance Harness.
//!
//! Drives the real `Scheduler -> Routing -> ModelRunner / PrefillRunner+DecodeRunner`
//! interfaces under seeded Poisson arrival streams (not fixed cohorts), measuring:
//! - Mixed long/short prompts, varied output lengths, fresh & multi-turn sessions,
//!   shared & unique prefixes, chunk-budget sweeps, and cache-pressure eviction;
//! - Routing policy comparison (`LeastLoadedPolicy`, `RandomPrefixPolicy`,
//!   `CacheLoadAwarePolicy`) and mid-flight destination failure isolation;
//! - Resource boundaries: admission rejection (`Overloaded`), per-request
//!   cancellation (`Cancelled`), and bounded-stream backpressure (`Overloaded`);
//! - Equal-resource Colocated vs 1P+1D disaggregated control with separate
//!   compute, state-transfer, and CPU-submission breakdowns;
//! - Single-request end-to-end trace on `Qwen3.5-35B-A3B` BF16 (+ MTP K=3 parity).

use std::{
    collections::HashMap,
    num::NonZeroUsize,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use anyhow::{ensure, Result};
use clap::{Parser, Subcommand};
use cuda_async::scheduling_policies::{SchedulingPolicy, SingleStream};
use cutile::{core::bf16, cuda_core::Context};
use engine::{
    error::EngineError,
    runner::{
        kv_pool::{KVContext, KVPool, NaiveKVPool},
        model::{
            CausalModel, Qwen2Engine, Qwen3_5Engine, Qwen3_5StatePool, SpeculativeConfig,
        },
        model_runner::RunnerBuilder,
        PrefixCacheConfig,
    },
    scheduler::{
        CacheLoadAwarePolicy, CacheNamespace, DestinationId, LeastLoadedPolicy, LocalDestination,
        LocalForwarder, RandomPrefixPolicy, RequestStats, RoutingConfig, RoutingPolicy, Scheduler,
        SchedulerObserver,
    },
    types::{RequestId, SamplingConfig, SessionRequest},
};
use futures::{StreamExt, TryStreamExt};
use metrics_util::debugging::{DebugValue, DebuggingRecorder, Snapshotter};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::Serialize;
use serde_json::json;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Parser)]
#[command(name = "w15_load")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
    #[arg(long = "bench", global = true, hide = true)]
    _bench: bool,
}

#[derive(Subcommand)]
enum Command {
    /// Sustained mixed-arrival load + chunk-budget + boundary/chaos test on Qwen3.5-35B-A3B BF16.
    Qwen35Load {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, default_value = "2.0,4.0,8.0")]
        arrival_rates: String,
        #[arg(long, default_value = "128,512")]
        chunk_budgets: String,
        #[arg(long, default_value_t = 32)]
        requests: usize,
        #[arg(long)]
        cuda_graph: bool,
        #[arg(long, default_value_t = 20270101)]
        seed: u64,
        #[arg(long)]
        with_boundaries: bool,
    },
    /// 2-replica routing policy, chunk budget, cache-pressure eviction, and destination-failure test on Qwen2.5-0.5B.
    Qwen2RoutingCache {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, default_value_t = 16.0)]
        arrival_rate: f64,
        #[arg(long, default_value_t = 80)]
        requests: usize,
        #[arg(long)]
        cuda_graph: bool,
        #[arg(long, default_value_t = 20270101)]
        seed: u64,
    },
    /// Equal-resource 2x Unified colocated vs 1P+1D Mooncake TCP disaggregated control on Qwen3.5 tiny fixture.
    Qwen35PdControl {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, default_value_t = 25.0)]
        arrival_rate: f64,
        #[arg(long, default_value_t = 60)]
        requests: usize,
        #[arg(long, default_value_t = 20270101)]
        seed: u64,
    },
    /// Trace one representative request end-to-end on Qwen3.5-35B-A3B BF16 (+ K=3 MTP parity).
    Qwen35Trace {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, default_value_t = 32)]
        output_tokens: usize,
        #[arg(long)]
        cuda_graph: bool,
    },
}

// ---------------------------------------------------------------------------
// Shared latency/metrics helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
struct Percentiles {
    count: usize,
    mean_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
}

fn summarize_ms(samples: &[f64]) -> Option<Percentiles> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| -> f64 {
        let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };
    let mean_ms = sorted.iter().sum::<f64>() / sorted.len() as f64;
    Some(Percentiles {
        count: sorted.len(),
        mean_ms,
        p50_ms: pct(50.0),
        p95_ms: pct(95.0),
        p99_ms: pct(99.0),
        max_ms: *sorted.last().unwrap(),
    })
}

#[derive(Default, Serialize)]
struct MetricSnapshot {
    queue_wait_ms: Option<Percentiles>,
    submit_ms: Option<Percentiles>,
    cache_hits: u64,
    reused_tokens: u64,
    published_tokens: u64,
    evicted_tokens: u64,
    qwen2_input_tokens: u64,
    qwen2_steps: u64,
}

fn drain_metrics(snapshotter: &Snapshotter) -> MetricSnapshot {
    let mut out = MetricSnapshot::default();
    let mut queue_ms = Vec::new();
    let mut submit_ms = Vec::new();
    for (key, _, _, val) in snapshotter.snapshot().into_vec() {
        match (key.key().name(), val) {
            ("engine_runner_queue_seconds", DebugValue::Histogram(vals)) => {
                queue_ms.extend(vals.into_iter().map(|v| v.into_inner() * 1000.0));
            }
            ("engine_runner_submit_seconds", DebugValue::Histogram(vals)) => {
                submit_ms.extend(vals.into_iter().map(|v| v.into_inner() * 1000.0));
            }
            ("engine_prefix_cache_hits_total", DebugValue::Counter(v)) => out.cache_hits += v,
            ("engine_prefix_cache_reused_tokens_total", DebugValue::Counter(v)) => {
                out.reused_tokens += v
            }
            ("engine_prefix_cache_published_tokens_total", DebugValue::Counter(v)) => {
                out.published_tokens += v
            }
            ("engine_prefix_cache_evicted_tokens_total", DebugValue::Counter(v)) => {
                out.evicted_tokens += v
            }
            ("qwen2_input_tokens_total", DebugValue::Counter(v)) => out.qwen2_input_tokens += v,
            ("qwen2_steps_total", DebugValue::Counter(v)) => out.qwen2_steps += v,
            _ => {}
        }
    }
    out.queue_wait_ms = summarize_ms(&queue_ms);
    out.submit_ms = summarize_ms(&submit_ms);
    out
}

#[derive(Default)]
struct ObserverRecord {
    generated_tokens: Option<usize>,
}

#[derive(Default)]
struct LoadObserver {
    records: Mutex<HashMap<RequestId, ObserverRecord>>,
}

impl SchedulerObserver for LoadObserver {
    fn request_finished(
        &self,
        request_id: RequestId,
        stats: &RequestStats,
        _result: &Result<(), EngineError>,
    ) {
        self.records.lock().unwrap().insert(
            request_id,
            ObserverRecord {
                generated_tokens: stats.generated_tokens,
            },
        );
    }
}

#[derive(Clone, Debug)]
struct RequestOutcome {
    kind: &'static str, // "ok" | "overloaded" | "cancelled" | "failed"
    ttft_ms: Option<f64>,
    itl_ms: Vec<f64>,
    e2e_ms: f64,
    generated_tokens: usize,
    slo_pass: bool,
}

#[derive(Clone, Copy)]
struct SloSpec {
    max_ttft_ms: f64,
    max_itl_p95_ms: f64,
}

fn next_poisson_delay(rng: &mut StdRng, rate_rps: f64) -> Duration {
    if rate_rps <= 0.0 {
        return Duration::ZERO;
    }
    let u: f64 = rng.random::<f64>().clamp(1e-9, 1.0 - 1e-9);
    let secs = -u.ln() / rate_rps;
    Duration::from_secs_f64(secs)
}

#[derive(Clone)]
struct WorkloadItem {
    is_session_two_turn: bool,
    prompt_turn1: String,
    prompt_turn2: String,
    max_new_tokens_turn1: usize,
    max_new_tokens_turn2: usize,
}

fn build_mixed_workload(n: usize, seed: u64, long_repeat: usize) -> Vec<WorkloadItem> {
    let mut rng = StdRng::seed_from_u64(seed);
    let shared_prefixes = [
        format!(
            "System: You are a systems engineer analyzing GPU inference runtimes. Context: {}",
            "kv_cache paged_attention prefill_decode_disaggregation cuda_graph ".repeat(long_repeat)
        ),
        format!(
            "System: You are a Rust compiler expert reviewing async memory lifetimes. Context: {}",
            "ownership borrow_checker pinned_futures zero_copy_staging stream_order ".repeat(long_repeat)
        ),
        format!(
            "System: You are a distributed databases architect tuning tail latency. Context: {}",
            "admission_control backpressure prefix_routing load_skew slo_goodput ".repeat(long_repeat)
        ),
    ];
    let short_questions = [
        "Summarize the key bottleneck in one sentence.",
        "List three invariants to check after cleanup.",
        "Explain why tail latency rises near saturation.",
        "Give a concise checklist for memory bounds.",
    ];
    let mut items = Vec::with_capacity(n);
    for i in 0..n {
        let roll: u32 = rng.random_range(0..100);
        let max_new = match rng.random_range(0..3) {
            0 => 16,
            1 => 32,
            _ => 48,
        };
        if roll < 45 {
            // Shared long prefix + unique suffix.
            let pfx = &shared_prefixes[i % shared_prefixes.len()];
            let q = short_questions[i % short_questions.len()];
            items.push(WorkloadItem {
                is_session_two_turn: false,
                prompt_turn1: format!(
                    "<|im_start|>user\n{pfx}\nRequest #{i}: {q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ),
                prompt_turn2: String::new(),
                max_new_tokens_turn1: max_new,
                max_new_tokens_turn2: 0,
            });
        } else if roll < 70 {
            // Unique long prompt (cache-busting).
            let unique_body = (0..long_repeat)
                .map(|k| format!("tok_{i}_{k} "))
                .collect::<String>();
            items.push(WorkloadItem {
                is_session_two_turn: false,
                prompt_turn1: format!(
                    "<|im_start|>user\nUnique document {i}: {unique_body}\nSummarize.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ),
                prompt_turn2: String::new(),
                max_new_tokens_turn1: max_new,
                max_new_tokens_turn2: 0,
            });
        } else if roll < 88 {
            // Short fresh prompt.
            let q = short_questions[i % short_questions.len()];
            items.push(WorkloadItem {
                is_session_two_turn: false,
                prompt_turn1: format!(
                    "<|im_start|>user\nShort query #{i}: {q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ),
                prompt_turn2: String::new(),
                max_new_tokens_turn1: max_new,
                max_new_tokens_turn2: 0,
            });
        } else {
            // Multi-turn persistent session (2 turns).
            let q = short_questions[i % short_questions.len()];
            items.push(WorkloadItem {
                is_session_two_turn: true,
                prompt_turn1: format!(
                    "<|im_start|>user\nSession #{i} turn 1: {q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ),
                prompt_turn2: format!(
                    "<|im_end|>\n<|im_start|>user\nFollow-up #{i}: give one concrete example.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ),
                max_new_tokens_turn1: 16,
                max_new_tokens_turn2: 16,
            });
        }
    }
    items
}

async fn execute_one_stream(
    scheduler: &Scheduler,
    observer: &LoadObserver,
    session_id: Option<u64>,
    prompt: String,
    max_new_tokens: usize,
    slo: SloSpec,
) -> RequestOutcome {
    let mut req = SessionRequest::new(session_id, prompt);
    req.sampling = Some(SamplingConfig {
        max_new_tokens: Some(max_new_tokens),
        ..Default::default()
    });
    let started = Instant::now();
    let (req_id, stream) = match scheduler.execute_stream_cancellable(req) {
        Ok(pair) => pair,
        Err(EngineError::Overloaded(_)) => {
            return RequestOutcome {
                kind: "overloaded",
                ttft_ms: None,
                itl_ms: Vec::new(),
                e2e_ms: started.elapsed().as_secs_f64() * 1000.0,
                generated_tokens: 0,
                slo_pass: false,
            };
        }
        Err(EngineError::Cancelled) => {
            return RequestOutcome {
                kind: "cancelled",
                ttft_ms: None,
                itl_ms: Vec::new(),
                e2e_ms: started.elapsed().as_secs_f64() * 1000.0,
                generated_tokens: 0,
                slo_pass: false,
            };
        }
        Err(_) => {
            return RequestOutcome {
                kind: "failed",
                ttft_ms: None,
                itl_ms: Vec::new(),
                e2e_ms: started.elapsed().as_secs_f64() * 1000.0,
                generated_tokens: 0,
                slo_pass: false,
            };
        }
    };
    futures::pin_mut!(stream);
    let mut ttft_ms = None;
    let mut last_delta: Option<Instant> = None;
    let mut itl_ms = Vec::new();
    let mut terminal_err: Option<EngineError> = None;
    while let Some(item) = stream.next().await {
        match item {
            Ok(delta) => {
                if !delta.output.is_empty() {
                    let now = Instant::now();
                    if ttft_ms.is_none() {
                        ttft_ms = Some(now.duration_since(started).as_secs_f64() * 1000.0);
                    } else if let Some(prev) = last_delta {
                        itl_ms.push(now.duration_since(prev).as_secs_f64() * 1000.0);
                    }
                    last_delta = Some(now);
                }
            }
            Err(err) => {
                terminal_err = Some(err);
                break;
            }
        }
    }
    let e2e_ms = started.elapsed().as_secs_f64() * 1000.0;
    let generated_tokens = observer
        .records
        .lock()
        .unwrap()
        .get(&req_id)
        .and_then(|r| r.generated_tokens)
        .unwrap_or(0);
    let kind = match terminal_err {
        None => "ok",
        Some(EngineError::Overloaded(_)) => "overloaded",
        Some(EngineError::Cancelled) => "cancelled",
        Some(_) => "failed",
    };
    let req_itl_p95 = summarize_ms(&itl_ms).map(|p| p.p95_ms).unwrap_or(0.0);
    let slo_pass = kind == "ok"
        && ttft_ms.is_some_and(|t| t <= slo.max_ttft_ms)
        && req_itl_p95 <= slo.max_itl_p95_ms;
    RequestOutcome {
        kind,
        ttft_ms,
        itl_ms,
        e2e_ms,
        generated_tokens,
        slo_pass,
    }
}

async fn run_poisson_workload(
    scheduler: Scheduler,
    observer: Arc<LoadObserver>,
    items: &[WorkloadItem],
    arrival_rate_rps: f64,
    seed: u64,
    allow_sessions: bool,
    slo: SloSpec,
) -> (Vec<RequestOutcome>, f64) {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x51a7_beef);
    let started = Instant::now();
    let mut handles = Vec::with_capacity(items.len());
    for item in items.iter().cloned() {
        let delay = next_poisson_delay(&mut rng, arrival_rate_rps);
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        let sched = scheduler.clone();
        let obs = observer.clone();
        handles.push(tokio::spawn(async move {
            if item.is_session_two_turn && allow_sessions {
                let mut outcomes = Vec::with_capacity(2);
                match sched.open_session().await {
                    Ok(sid) => {
                        let o1 = execute_one_stream(
                            &sched,
                            &obs,
                            Some(sid),
                            item.prompt_turn1,
                            item.max_new_tokens_turn1,
                            slo,
                        )
                        .await;
                        let o1_ok = o1.kind == "ok";
                        outcomes.push(o1);
                        if o1_ok {
                            let o2 = execute_one_stream(
                                &sched,
                                &obs,
                                Some(sid),
                                item.prompt_turn2,
                                item.max_new_tokens_turn2,
                                slo,
                            )
                            .await;
                            outcomes.push(o2);
                        }
                        let _ = sched.close_session(sid).await;
                    }
                    Err(_) => {
                        outcomes.push(RequestOutcome {
                            kind: "failed",
                            ttft_ms: None,
                            itl_ms: Vec::new(),
                            e2e_ms: 0.0,
                            generated_tokens: 0,
                            slo_pass: false,
                        });
                    }
                }
                outcomes
            } else {
                vec![
                    execute_one_stream(
                        &sched,
                        &obs,
                        None,
                        item.prompt_turn1,
                        item.max_new_tokens_turn1,
                        slo,
                    )
                    .await,
                ]
            }
        }));
    }
    let mut all = Vec::new();
    for h in handles {
        if let Ok(mut v) = h.await {
            all.append(&mut v);
        }
    }
    let wall_seconds = started.elapsed().as_secs_f64();
    (all, wall_seconds)
}

fn summarize_outcomes(
    outcomes: &[RequestOutcome],
    wall_seconds: f64,
    slo: SloSpec,
    metrics: &MetricSnapshot,
) -> serde_json::Value {
    let offered = outcomes.len();
    let completed = outcomes.iter().filter(|o| o.kind == "ok").count();
    let overloaded = outcomes.iter().filter(|o| o.kind == "overloaded").count();
    let cancelled = outcomes.iter().filter(|o| o.kind == "cancelled").count();
    let failed = outcomes.iter().filter(|o| o.kind == "failed").count();
    let slo_passed = outcomes.iter().filter(|o| o.slo_pass).count();
    let total_tokens: usize = outcomes.iter().map(|o| o.generated_tokens).sum();
    let ttfts: Vec<f64> = outcomes
        .iter()
        .filter(|o| o.kind == "ok")
        .filter_map(|o| o.ttft_ms)
        .collect();
    let itls: Vec<f64> = outcomes
        .iter()
        .filter(|o| o.kind == "ok")
        .flat_map(|o| o.itl_ms.iter().copied())
        .collect();
    let e2es: Vec<f64> = outcomes
        .iter()
        .filter(|o| o.kind == "ok")
        .map(|o| o.e2e_ms)
        .collect();
    json!({
        "offered": offered,
        "completed": completed,
        "rejected_overloaded": overloaded,
        "cancelled": cancelled,
        "failed": failed,
        "total_output_tokens": total_tokens,
        "wall_seconds": wall_seconds,
        "completed_rps": completed as f64 / wall_seconds,
        "output_tokens_per_second": total_tokens as f64 / wall_seconds,
        "slo": {
            "max_ttft_ms": slo.max_ttft_ms,
            "max_itl_p95_ms": slo.max_itl_p95_ms,
            "passed": slo_passed,
            "pass_rate": if offered > 0 { slo_passed as f64 / offered as f64 } else { 0.0 },
            "goodput_rps": slo_passed as f64 / wall_seconds,
        },
        "queue_wait_ms": metrics.queue_wait_ms,
        "submit_ms": metrics.submit_ms,
        "ttft_ms": summarize_ms(&ttfts),
        "itl_ms": summarize_ms(&itls),
        "e2e_ms": summarize_ms(&e2es),
        "cache": {
            "hits": metrics.cache_hits,
            "reused_tokens": metrics.reused_tokens,
            "published_tokens": metrics.published_tokens,
            "evicted_tokens": metrics.evicted_tokens,
        }
    })
}

/// Wrapper routing policy that counts how many dispatches each destination received.
struct CountingPolicy<P> {
    inner: P,
    counts: Arc<Mutex<HashMap<DestinationId, usize>>>,
}

impl<P: RoutingPolicy> RoutingPolicy for CountingPolicy<P> {
    fn select(
        &self,
        candidates: &[engine::scheduler::DestinationCandidate],
    ) -> Option<engine::scheduler::DestinationCandidate> {
        let picked = self.inner.select(candidates)?;
        *self
            .counts
            .lock()
            .unwrap()
            .entry(picked.destination)
            .or_insert(0) += 1;
        Some(picked)
    }
}

// ---------------------------------------------------------------------------
// Subcommand 1: Qwen3.5-35B-A3B BF16 sustained mixed-arrival load + boundaries
// ---------------------------------------------------------------------------

async fn run_qwen35_load(
    model_dir: PathBuf,
    arrival_rates_csv: String,
    chunk_budgets_csv: String,
    requests: usize,
    cuda_graph: bool,
    seed: u64,
    with_boundaries: bool,
    snapshotter: &Snapshotter,
) -> Result<()> {
    let rates: Vec<f64> = arrival_rates_csv
        .split(',')
        .map(|s| s.trim().parse::<f64>())
        .collect::<std::result::Result<_, _>>()?;
    let budgets: Vec<usize> = chunk_budgets_csv
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<std::result::Result<_, _>>()?;

    let device = Context::new(0)?;
    let policy: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&device)?);
    let model = {
        let m = Qwen3_5Engine::<bf16>::load(&model_dir, &policy).await?;
        Arc::new(if cuda_graph { m.with_cuda_graphs() } else { m })
    };
    let max_seq_len = 1024usize;
    let mut pool_cfg = model.kv_pool_config(max_seq_len)?;
    pool_cfg.max_rows = 16;
    pool_cfg.num_slots = 16 * max_seq_len;
    let pool = Qwen3_5StatePool::new(&model, pool_cfg, &policy).await?;
    let initial_pool = pool.metrics();

    println!(
        "{}",
        json!({
            "event": "loaded",
            "suite": "qwen35_load",
            "model_dir": model_dir,
            "weight_bytes": model.weight_bytes(),
            "cuda_graph": cuda_graph,
            "pool_allocated_bytes": initial_pool.layers.allocated_bytes,
            "pool_max_rows": pool_cfg.max_rows,
            "pool_num_slots": pool_cfg.num_slots,
            "requests": requests,
            "seed": seed,
        })
    );

    let items = build_mixed_workload(requests, seed, 24);
    let slo = SloSpec {
        max_ttft_ms: 1500.0,
        max_itl_p95_ms: 80.0,
    };

    // Warm up JIT kernels & CUDA graph cache with 1 short request before timed runs.
    {
        let cancel = CancellationToken::new();
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let (rep_tx, rep_rx) = mpsc::unbounded_channel();
        let m = model.clone();
        let p = pool.clone();
        let pol = policy.clone();
        let runner = RunnerBuilder::default()
            .with_max_batch_tokens(NonZeroUsize::new(512).unwrap())
            .with_model_factory(move || async move { Ok(SharedQwen35(m)) })
            .with_pool_factory(move |_| async move { Ok(p) })
            .with_policy_factory(move || Ok(pol))
            .build(cmd_rx, rep_tx)
            .await?;
        let sched = Scheduler::new(cancel.child_token(), cmd_tx, rep_rx);
        let task = tokio::spawn(runner.run(cancel.child_token()));
        let mut req = SessionRequest::new(None, items[0].prompt_turn1.clone());
        req.sampling = Some(SamplingConfig {
            max_new_tokens: Some(4),
            ..Default::default()
        });
        let _ = sched.execute(req).await?;
        cancel.cancel();
        sched.wait_stopped().await;
        task.await?;
        ensure!(pool.metrics() == initial_pool, "warmup leaked pool");
        drain_metrics(snapshotter);
    }

    for &chunk_budget in &budgets {
        for &rate in &rates {
            // For chunk budget sweep, run all rates on default 512 and compare 128 at mid rate
            // if multiple budgets and multiple rates are given, run the full grid!
            let cancel = CancellationToken::new();
            let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
            let (rep_tx, rep_rx) = mpsc::unbounded_channel();
            let observer = Arc::new(LoadObserver::default());
            let m = model.clone();
            let p = pool.clone();
            let pol = policy.clone();
            let runner = RunnerBuilder::default()
                .with_max_batch_tokens(NonZeroUsize::new(chunk_budget).unwrap())
                .with_model_factory(move || async move { Ok(SharedQwen35(m)) })
                .with_pool_factory(move |_| async move { Ok(p) })
                .with_policy_factory(move || Ok(pol))
                .build(cmd_rx, rep_tx)
                .await?;
            let forwarding = LocalForwarder::connect([LocalDestination::new(
                DestinationId(0),
                CacheNamespace(0),
                cmd_tx,
                rep_rx,
            )])?;
            let sched = Scheduler::with_routing(
                cancel.child_token(),
                forwarding,
                RoutingConfig {
                    max_in_flight_requests: Some(NonZeroUsize::new(16).unwrap()),
                    ..Default::default()
                },
                RandomPrefixPolicy,
                vec![observer.clone()],
            )?;
            let task = tokio::spawn(runner.run(cancel.child_token()));

            // Sample peak pool usage asynchronously while load runs.
            let peak_bytes = Arc::new(AtomicUsize::new(0));
            let peak_clone = peak_bytes.clone();
            let pool_watch = pool.clone();
            let watch_cancel = CancellationToken::new();
            let watch_tok = watch_cancel.clone();
            let watcher = tokio::spawn(async move {
                loop {
                    let cur = pool_watch.metrics().layers.assigned_bytes;
                    peak_clone.fetch_max(cur, Ordering::Relaxed);
                    tokio::select! {
                        _ = watch_tok.cancelled() => break,
                        _ = tokio::time::sleep(Duration::from_millis(20)) => {}
                    }
                }
            });

            drain_metrics(snapshotter);
            let (outcomes, wall_s) = run_poisson_workload(
                sched.clone(),
                observer.clone(),
                &items,
                rate,
                seed,
                true,
                slo,
            )
            .await;
            watch_cancel.cancel();
            let _ = watcher.await;
            let metrics = drain_metrics(snapshotter);
            let in_flight_after = sched.in_flight_requests();

            cancel.cancel();
            sched.wait_stopped().await;
            task.await?;
            let pool_after = pool.metrics();
            ensure!(in_flight_after == 0, "in_flight leaked: {in_flight_after}");
            ensure!(pool_after == initial_pool, "KV pool leaked after 35B load");

            println!(
                "{}",
                json!({
                    "event": "qwen35_load_result",
                    "arrival_rate_rps": rate,
                    "chunk_budget": chunk_budget,
                    "cuda_graph": cuda_graph,
                    "peak_kv_assigned_bytes": peak_bytes.load(Ordering::Relaxed),
                    "after_kv_assigned_bytes": pool_after.layers.assigned_bytes,
                    "in_flight_after": in_flight_after,
                    "summary": summarize_outcomes(&outcomes, wall_s, slo, &metrics),
                })
            );
        }
    }

    if with_boundaries {
        // Live 35B resource-boundary test: admission cap + explicit cancellation + stream backpressure.
        let cancel = CancellationToken::new();
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let (rep_tx, rep_rx) = mpsc::unbounded_channel();
        let observer = Arc::new(LoadObserver::default());
        let m = model.clone();
        let p = pool.clone();
        let pol = policy.clone();
        let runner = RunnerBuilder::default()
            .with_max_batch_tokens(NonZeroUsize::new(512).unwrap())
            .with_model_factory(move || async move { Ok(SharedQwen35(m)) })
            .with_pool_factory(move |_| async move { Ok(p) })
            .with_policy_factory(move || Ok(pol))
            .build(cmd_rx, rep_tx)
            .await?;
        let forwarding = LocalForwarder::connect([LocalDestination::new(
            DestinationId(0),
            CacheNamespace(0),
            cmd_tx,
            rep_rx,
        )])?;
        let sched = Scheduler::with_routing(
            cancel.child_token(),
            forwarding,
            RoutingConfig {
                max_in_flight_requests: Some(NonZeroUsize::new(4).unwrap()),
                max_stream_buffer: Some(NonZeroUsize::new(2).unwrap()),
                cancel_on_drop: true,
                ..Default::default()
            },
            RandomPrefixPolicy,
            vec![observer.clone()],
        )?;
        let task = tokio::spawn(runner.run(cancel.child_token()));

        let make_req = |i: usize, max_new: usize| {
            let mut r = SessionRequest::new(None, items[i % items.len()].prompt_turn1.clone());
            r.sampling = Some(SamplingConfig {
                max_new_tokens: Some(max_new),
                ..Default::default()
            });
            r
        };

        // 1. Admit 4 requests (fills cap = 4):
        //    - req0: healthy peer (16 tokens)
        //    - req1: explicitly cancelled after first delta (48 tokens)
        //    - req2: stalled consumer triggering stream backpressure (48 tokens, buf=2)
        //    - req3: healthy peer (16 tokens)
        let (_id0, s0) = sched.execute_stream_cancellable(make_req(0, 16))?;
        let (id1, s1) = sched.execute_stream_cancellable(make_req(1, 48))?;
        let (_id2, s2) = sched.execute_stream_cancellable(make_req(2, 48))?;
        let (_id3, s3) = sched.execute_stream_cancellable(make_req(3, 16))?;

        // 2. Offer 4 more requests immediately -> must all be rejected with Overloaded!
        let mut rejected_overloaded = 0usize;
        for i in 4..8 {
            if matches!(
                sched.execute_stream(make_req(i, 16)),
                Err(EngineError::Overloaded(_))
            ) {
                rejected_overloaded += 1;
            }
        }

        // 3. Drive healthy peers & cancel id1 after its first delta; hold s2 unread until
        //    healthy peers finish (guaranteed > 2 tokens -> triggers backpressure!).
        let h0 = tokio::spawn(async move {
            futures::pin_mut!(s0);
            let mut deltas = 0usize;
            while let Some(d) = s0.try_next().await? {
                if !d.output.is_empty() {
                    deltas += 1;
                }
            }
            Ok::<usize, EngineError>(deltas)
        });
        let h3 = tokio::spawn(async move {
            futures::pin_mut!(s3);
            let mut deltas = 0usize;
            while let Some(d) = s3.try_next().await? {
                if !d.output.is_empty() {
                    deltas += 1;
                }
            }
            Ok::<usize, EngineError>(deltas)
        });
        let sched_c = sched.clone();
        let h1 = tokio::spawn(async move {
            futures::pin_mut!(s1);
            let _ = s1.try_next().await;
            sched_c.cancel_request(id1);
            let mut err = None;
            while let Some(item) = s1.next().await {
                if let Err(e) = item {
                    err = Some(e);
                    break;
                }
            }
            err
        });

        let ok0 = h0.await??;
        let ok3 = h3.await??;
        let err1 = h1.await?;

        // Now drain the stalled s2 -> should hit Overloaded after buffered deltas.
        futures::pin_mut!(s2);
        let mut s2_err = None;
        let mut s2_buffered = 0usize;
        while let Some(item) = s2.next().await {
            match item {
                Ok(_) => s2_buffered += 1,
                Err(e) => {
                    s2_err = Some(e);
                    break;
                }
            }
        }
        // Wait briefly for runner to drain cancelled request's KV slots.
        for _ in 0..50 {
            if sched.in_flight_requests() == 0 && pool.metrics() == initial_pool {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let in_flight_after = sched.in_flight_requests();
        let pool_after = pool.metrics();

        cancel.cancel();
        sched.wait_stopped().await;
        task.await?;

        ensure!(rejected_overloaded == 4, "expected 4 admission rejections");
        ensure!(matches!(err1, Some(EngineError::Cancelled)), "expected Cancelled on id1, got {err1:?}");
        ensure!(
            matches!(s2_err, Some(EngineError::Overloaded(_))),
            "expected Overloaded backpressure on s2, got {s2_err:?}"
        );
        ensure!(ok0 > 0 && ok3 > 0, "healthy peers must succeed");
        ensure!(in_flight_after == 0, "in_flight leaked after boundaries");
        ensure!(pool_after == initial_pool, "KV pool leaked after boundaries");

        println!(
            "{}",
            json!({
                "event": "qwen35_boundaries_result",
                "max_in_flight": 4,
                "max_stream_buffer": 2,
                "rejected_overloaded": rejected_overloaded,
                "explicit_cancel_error": format!("{err1:?}"),
                "backpressure_error": format!("{s2_err:?}"),
                "backpressure_buffered_deltas": s2_buffered,
                "healthy_peer_0_deltas": ok0,
                "healthy_peer_3_deltas": ok3,
                "in_flight_after": in_flight_after,
                "after_kv_assigned_bytes": pool_after.layers.assigned_bytes,
            })
        );
    }

    Ok(())
}

/// Thin `Arc` wrapper so one loaded `Qwen3_5Engine` can be reused across runs.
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

/// Thin `Arc` wrapper for `Qwen2Engine` with real EOS stopping preserved.
struct SharedQwen2(Arc<Qwen2Engine<bf16>>);

impl CausalModel<NaiveKVPool<bf16>> for SharedQwen2 {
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
        batch: &mut [engine::ModelInput<'_, NaiveKVPool<bf16>>],
        policy: Arc<dyn SchedulingPolicy>,
    ) -> Vec<Result<engine::NextToken, engine::ModelError>> {
        self.0.forward(batch, policy).await
    }
    async fn enqueue_forward_and_return_completion(
        self: Arc<Self>,
        batch: &mut [engine::ModelInput<'_, NaiveKVPool<bf16>>],
        policy: Arc<dyn SchedulingPolicy>,
    ) -> engine::SubmittedGpuWorkWithCompletion {
        self.0
            .clone()
            .enqueue_forward_and_return_completion(batch, policy)
            .await
    }
}

// ---------------------------------------------------------------------------
// Subcommand 2: Qwen2.5-0.5B 2-replica routing, chunk budget, cache pressure & failure
// ---------------------------------------------------------------------------

async fn run_qwen2_routing_cache(
    model_dir: PathBuf,
    arrival_rate: f64,
    requests: usize,
    cuda_graph: bool,
    seed: u64,
    snapshotter: &Snapshotter,
) -> Result<()> {
    let device = Context::new(0)?;
    let policy0: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&device)?);
    let policy1: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&device)?);
    let model = {
        let m = Qwen2Engine::<bf16>::load(&model_dir, &policy0).await?;
        Arc::new(if cuda_graph { m.with_cuda_graphs() } else { m })
    };
    let max_seq_len = 1024usize;
    let mut cfg = model.kv_pool_config(max_seq_len)?;
    cfg.max_rows = 16;
    cfg.num_slots = 16 * max_seq_len;
    let pool0 = NaiveKVPool::<bf16>::new(cfg, &policy0).await?;
    let pool1 = NaiveKVPool::<bf16>::new(cfg, &policy1).await?;
    let init0 = pool0.metrics();
    let init1 = pool1.metrics();

    let items = build_mixed_workload(requests, seed, 48);
    let slo = SloSpec {
        max_ttft_ms: 400.0,
        max_itl_p95_ms: 35.0,
    };

    println!(
        "{}",
        json!({
            "event": "loaded",
            "suite": "qwen2_routing_cache",
            "model_dir": model_dir,
            "cuda_graph": cuda_graph,
            "replicas": 2,
            "requests": requests,
            "arrival_rate_rps": arrival_rate,
            "per_replica_pool_allocated_bytes": init0.layers.allocated_bytes,
        })
    );

    // Warm up JIT/Graph across mixed prompt shapes and batch sizes before timed policy runs.
    {
        let cancel = CancellationToken::new();
        let (tx, rx) = mpsc::unbounded_channel();
        let (rtx, rrx) = mpsc::unbounded_channel();
        let m = model.clone();
        let p = pool0.clone();
        let pol = policy0.clone();
        let runner = RunnerBuilder::default()
            .with_model_factory(move || async move { Ok(SharedQwen2(m)) })
            .with_pool_factory(move |_| async move { Ok(p) })
            .with_policy_factory(move || Ok(pol))
            .build(rx, rtx)
            .await?;
        let sched = Scheduler::new(cancel.child_token(), tx, rrx);
        let h = tokio::spawn(runner.run(cancel.child_token()));
        let mut warm_handles = Vec::new();
        for item in items.iter().take(12) {
            let s = sched.clone();
            let prompt = item.prompt_turn1.clone();
            warm_handles.push(tokio::spawn(async move {
                let mut req = SessionRequest::new(None, prompt);
                req.sampling = Some(SamplingConfig {
                    max_new_tokens: Some(8),
                    ..Default::default()
                });
                let _ = s.execute(req).await;
            }));
        }
        for wh in warm_handles {
            let _ = wh.await;
        }
        cancel.cancel();
        sched.wait_stopped().await;
        h.await?;
        ensure!(pool0.metrics() == init0, "qwen2 warmup leaked");
        drain_metrics(snapshotter);
    }

    // Scenarios: (name, policy_name, chunk_budget, cache_tokens_per_replica)
    let scenarios = [
        ("least_loaded_chunk512_cache8192", "least_loaded", 512usize, 8192usize),
        ("random_prefix_chunk512_cache8192", "random_prefix", 512, 8192),
        ("cache_load_aware_chunk512_cache8192", "cache_load_aware", 512, 8192),
        ("cache_load_aware_chunk128_cache8192", "cache_load_aware", 128, 8192),
        ("cache_pressure_tight_cache1024", "cache_load_aware", 512, 1024),
    ];

    for (name, policy_name, chunk_budget, cache_tokens) in scenarios {
        let cancel = CancellationToken::new();
        let (tx0, rx0) = mpsc::unbounded_channel();
        let (rtx0, rrx0) = mpsc::unbounded_channel();
        let (tx1, rx1) = mpsc::unbounded_channel();
        let (rtx1, rrx1) = mpsc::unbounded_channel();

        let build_replica = |m: Arc<Qwen2Engine<bf16>>,
                             p: Arc<NaiveKVPool<bf16>>,
                             pol: Arc<dyn SchedulingPolicy>,
                             rx,
                             rtx| async move {
            RunnerBuilder::default()
                .with_max_batch_tokens(NonZeroUsize::new(chunk_budget).unwrap())
                .with_prefix_cache(PrefixCacheConfig {
                    max_prefix_tokens: NonZeroUsize::new(max_seq_len).unwrap(),
                    max_cached_tokens: NonZeroUsize::new(cache_tokens).unwrap(),
                })
                .with_model_factory(move || async move { Ok(SharedQwen2(m)) })
                .with_pool_factory(move |_| async move { Ok(p) })
                .with_policy_factory(move || Ok(pol))
                .build(rx, rtx)
                .await
        };

        let runner0 = build_replica(model.clone(), pool0.clone(), policy0.clone(), rx0, rtx0).await?;
        let runner1 = build_replica(model.clone(), pool1.clone(), policy1.clone(), rx1, rtx1).await?;

        let observer = Arc::new(LoadObserver::default());
        let counts = Arc::new(Mutex::new(HashMap::<DestinationId, usize>::new()));
        let forwarding = LocalForwarder::connect([
            LocalDestination::new(DestinationId(0), CacheNamespace(0), tx0, rrx0),
            LocalDestination::new(DestinationId(1), CacheNamespace(0), tx1, rrx1),
        ])?;
        let rcfg = RoutingConfig {
            max_in_flight_requests: Some(NonZeroUsize::new(32).unwrap()),
            ..Default::default()
        };
        let sched = match policy_name {
            "least_loaded" => Scheduler::with_routing(
                cancel.child_token(),
                forwarding,
                rcfg,
                CountingPolicy {
                    inner: LeastLoadedPolicy,
                    counts: counts.clone(),
                },
                vec![observer.clone()],
            )?,
            "random_prefix" => Scheduler::with_routing(
                cancel.child_token(),
                forwarding,
                rcfg,
                CountingPolicy {
                    inner: RandomPrefixPolicy,
                    counts: counts.clone(),
                },
                vec![observer.clone()],
            )?,
            _ => Scheduler::with_routing(
                cancel.child_token(),
                forwarding,
                rcfg,
                CountingPolicy {
                    inner: CacheLoadAwarePolicy::new(2),
                    counts: counts.clone(),
                },
                vec![observer.clone()],
            )?,
        };

        let h0 = tokio::spawn(runner0.run(cancel.child_token()));
        let h1 = tokio::spawn(runner1.run(cancel.child_token()));

        let peak0 = Arc::new(AtomicUsize::new(0));
        let peak1 = Arc::new(AtomicUsize::new(0));
        let (p0w, p1w, pk0, pk1) = (pool0.clone(), pool1.clone(), peak0.clone(), peak1.clone());
        let wcancel = CancellationToken::new();
        let wtok = wcancel.clone();
        let watcher = tokio::spawn(async move {
            loop {
                pk0.fetch_max(p0w.metrics().layers.assigned_bytes, Ordering::Relaxed);
                pk1.fetch_max(p1w.metrics().layers.assigned_bytes, Ordering::Relaxed);
                tokio::select! {
                    _ = wtok.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_millis(10)) => {}
                }
            }
        });

        drain_metrics(snapshotter);
        let (outcomes, wall_s) = run_poisson_workload(
            sched.clone(),
            observer.clone(),
            &items,
            arrival_rate,
            seed,
            true,
            slo,
        )
        .await;
        wcancel.cancel();
        let _ = watcher.await;
        let metrics = drain_metrics(snapshotter);
        let in_flight_after = sched.in_flight_requests();

        cancel.cancel();
        sched.wait_stopped().await;
        h0.await?;
        h1.await?;
        ensure!(in_flight_after == 0, "in_flight leaked in {name}");
        ensure!(pool0.metrics() == init0, "pool0 leaked in {name}");
        ensure!(pool1.metrics() == init1, "pool1 leaked in {name}");

        let per_replica = counts.lock().unwrap();
        println!(
            "{}",
            json!({
                "event": "qwen2_routing_result",
                "scenario": name,
                "policy": policy_name,
                "chunk_budget": chunk_budget,
                "cache_tokens_per_replica": cache_tokens,
                "arrival_rate_rps": arrival_rate,
                "replica_0_dispatches": per_replica.get(&DestinationId(0)).copied().unwrap_or(0),
                "replica_1_dispatches": per_replica.get(&DestinationId(1)).copied().unwrap_or(0),
                "replica_0_peak_kv_bytes": peak0.load(Ordering::Relaxed),
                "replica_1_peak_kv_bytes": peak1.load(Ordering::Relaxed),
                "in_flight_after": in_flight_after,
                "summary": summarize_outcomes(&outcomes, wall_s, slo, &metrics),
            })
        );
    }

    // Destination failure mid-flight test: kill replica 1 mid-burst while replica 0 survives.
    {
        let cancel_sched = CancellationToken::new();
        let cancel0 = cancel_sched.child_token();
        let cancel1 = CancellationToken::new();
        let (tx0, rx0) = mpsc::unbounded_channel();
        let (rtx0, rrx0) = mpsc::unbounded_channel();
        let (tx1, rx1) = mpsc::unbounded_channel();
        let (rtx1, rrx1) = mpsc::unbounded_channel();

        let (m0, m1, p0, p1, pol0, pol1) = (
            model.clone(),
            model.clone(),
            pool0.clone(),
            pool1.clone(),
            policy0.clone(),
            policy1.clone(),
        );
        let r0 = RunnerBuilder::default()
            .with_model_factory(move || async move { Ok(SharedQwen2(m0)) })
            .with_pool_factory(move |_| async move { Ok(p0) })
            .with_policy_factory(move || Ok(pol0))
            .build(rx0, rtx0)
            .await?;
        let r1 = RunnerBuilder::default()
            .with_model_factory(move || async move { Ok(SharedQwen2(m1)) })
            .with_pool_factory(move |_| async move { Ok(p1) })
            .with_policy_factory(move || Ok(pol1))
            .build(rx1, rtx1)
            .await?;

        let observer = Arc::new(LoadObserver::default());
        let counts = Arc::new(Mutex::new(HashMap::<DestinationId, usize>::new()));
        let forwarding = LocalForwarder::connect([
            LocalDestination::new(DestinationId(0), CacheNamespace(0), tx0, rrx0),
            LocalDestination::new(DestinationId(1), CacheNamespace(0), tx1, rrx1),
        ])?;
        let sched = Scheduler::with_routing(
            cancel_sched.child_token(),
            forwarding,
            RoutingConfig::default(),
            CountingPolicy {
                inner: LeastLoadedPolicy,
                counts: counts.clone(),
            },
            vec![observer.clone()],
        )?;
        let h0 = tokio::spawn(r0.run(cancel0));
        let h1 = tokio::spawn(r1.run(cancel1.clone()));

        // Admit 16 concurrent requests across both replicas, then kill replica 1 mid-flight.
        let mut handles = Vec::new();
        for i in 0..16 {
            let s = sched.clone();
            let o = observer.clone();
            let prompt = items[i % items.len()].prompt_turn1.clone();
            handles.push(tokio::spawn(async move {
                execute_one_stream(&s, &o, None, prompt, 32, slo).await
            }));
        }
        tokio::time::sleep(Duration::from_millis(60)).await;
        cancel1.cancel();
        h1.await?;

        let mut mid_ok = 0usize;
        let mut mid_failed = 0usize;
        for h in handles {
            let out = h.await?;
            if out.kind == "ok" {
                mid_ok += 1;
            } else {
                mid_failed += 1;
            }
        }
        // Post-failure traffic must route 100% to surviving replica 0 and succeed.
        let mut post_ok = 0usize;
        for i in 0..8 {
            let out = execute_one_stream(
                &sched,
                &observer,
                None,
                items[i % items.len()].prompt_turn1.clone(),
                16,
                slo,
            )
            .await;
            if out.kind == "ok" {
                post_ok += 1;
            }
        }
        let in_flight_after = sched.in_flight_requests();
        cancel_sched.cancel();
        sched.wait_stopped().await;
        h0.await?;

        ensure!(post_ok == 8, "all post-failure requests must succeed on survivor");
        ensure!(in_flight_after == 0, "in_flight leaked after destination failure");
        ensure!(pool0.metrics() == init0, "pool0 leaked after failure test");
        ensure!(pool1.metrics() == init1, "pool1 leaked after failure test");

        println!(
            "{}",
            json!({
                "event": "qwen2_destination_failure_result",
                "mid_flight_succeeded": mid_ok,
                "mid_flight_failed_isolated": mid_failed,
                "post_failure_succeeded": post_ok,
                "in_flight_after": in_flight_after,
                "pool0_after_bytes": pool0.metrics().layers.assigned_bytes,
                "pool1_after_bytes": pool1.metrics().layers.assigned_bytes,
            })
        );
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 3: Equal-resource 2x Unified vs 1P+1D Mooncake TCP control
// ---------------------------------------------------------------------------

#[cfg(feature = "mooncake")]
async fn run_qwen35_pd_control(
    model_dir: PathBuf,
    arrival_rate: f64,
    requests: usize,
    seed: u64,
    snapshotter: &Snapshotter,
) -> Result<()> {
    use engine::runner::{
        model::{Qwen3_5ParallelConfig, Qwen3_5ParallelEngine, Qwen3_5ParallelStatePool},
        pd::{
            DecodeRunner, DecodeRunnerConfig, PdPhaseEvent, PrefillRunner, PrefillRunnerConfig,
            Qwen3_5ShardTransferAdapter,
        },
        transfer::{HostStagingPool, MooncakeConfig, MooncakeTransferBackend},
    };
    use engine::scheduler::WorkerRole;

    struct SharedParallel(Arc<Qwen3_5ParallelEngine<bf16>>);
    impl CausalModel<Qwen3_5ParallelStatePool<bf16>> for SharedParallel {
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
            batch: &mut [engine::ModelInput<'_, Qwen3_5ParallelStatePool<bf16>>],
            policy: Arc<dyn SchedulingPolicy>,
        ) -> Vec<Result<engine::NextToken, engine::ModelError>> {
            self.0.forward(batch, policy).await
        }
    }

    let layout = Qwen3_5ParallelConfig {
        tp_size: 1,
        attention_tp_size: 1,
        ep_size: 1,
    };
    let device = Context::new(0)?;
    let policy0: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&device)?);
    let policy1: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&device)?);
    let model0 = Arc::new(Qwen3_5ParallelEngine::<bf16>::simulated(&model_dir, 0, layout).await?);
    let model1 = Arc::new(Qwen3_5ParallelEngine::<bf16>::simulated(&model_dir, 0, layout).await?);

    let max_seq_len = 256usize;
    let mut cfg = model0.kv_pool_config(max_seq_len)?;
    cfg.max_rows = 16;
    cfg.num_slots = 16 * max_seq_len;
    let pool0 = Qwen3_5ParallelStatePool::new(&model0, cfg).await?;
    let pool1 = Qwen3_5ParallelStatePool::new(&model1, cfg).await?;
    let init0 = pool0.metrics();
    let init1 = pool1.metrics();

    // Mixed stateless prompts fitting within max_seq_len = 256.
    let mut rng = StdRng::seed_from_u64(seed);
    let items: Vec<WorkloadItem> = (0..requests)
        .map(|i| {
            let long = i % 2 == 0;
            let body = if long {
                "rust inference kv cache prefill decode ".repeat(14)
            } else {
                "short prompt ".repeat(2)
            };
            let max_new = if rng.random_bool(0.5) { 16 } else { 32 };
            WorkloadItem {
                is_session_two_turn: false,
                prompt_turn1: format!("Request #{i}: {body}"),
                prompt_turn2: String::new(),
                max_new_tokens_turn1: max_new,
                max_new_tokens_turn2: 0,
            }
        })
        .collect();
    let slo = SloSpec {
        max_ttft_ms: 500.0,
        max_itl_p95_ms: 40.0,
    };

    // Warm up JIT once.
    {
        let cancel = CancellationToken::new();
        let (tx, rx) = mpsc::unbounded_channel();
        let (rtx, rrx) = mpsc::unbounded_channel();
        let (m, p, pol) = (model0.clone(), pool0.clone(), policy0.clone());
        let r = RunnerBuilder::default()
            .with_model_factory(move || async move { Ok(SharedParallel(m)) })
            .with_pool_factory(move |_| async move { Ok(p) })
            .with_policy_factory(move || Ok(pol))
            .build(rx, rtx)
            .await?;
        let s = Scheduler::new(cancel.child_token(), tx, rrx);
        let h = tokio::spawn(r.run(cancel.child_token()));
        let mut req = SessionRequest::new(None, items[0].prompt_turn1.clone());
        req.sampling = Some(SamplingConfig {
            max_new_tokens: Some(4),
            ..Default::default()
        });
        let _ = s.execute(req).await?;
        cancel.cancel();
        s.wait_stopped().await;
        h.await?;
        ensure!(pool0.metrics() == init0, "pd control warmup leaked");
        drain_metrics(snapshotter);
    }

    // --- Control A: 2x Unified colocated (equal total slots = 2 * cfg.num_slots) ---
    {
        let cancel = CancellationToken::new();
        let (tx0, rx0) = mpsc::unbounded_channel();
        let (rtx0, rrx0) = mpsc::unbounded_channel();
        let (tx1, rx1) = mpsc::unbounded_channel();
        let (rtx1, rrx1) = mpsc::unbounded_channel();
        let (m0, m1, p0, p1, pol0, pol1) = (
            model0.clone(),
            model1.clone(),
            pool0.clone(),
            pool1.clone(),
            policy0.clone(),
            policy1.clone(),
        );
        let r0 = RunnerBuilder::default()
            .with_model_factory(move || async move { Ok(SharedParallel(m0)) })
            .with_pool_factory(move |_| async move { Ok(p0) })
            .with_policy_factory(move || Ok(pol0))
            .build(rx0, rtx0)
            .await?;
        let r1 = RunnerBuilder::default()
            .with_model_factory(move || async move { Ok(SharedParallel(m1)) })
            .with_pool_factory(move |_| async move { Ok(p1) })
            .with_policy_factory(move || Ok(pol1))
            .build(rx1, rtx1)
            .await?;
        let observer = Arc::new(LoadObserver::default());
        let forwarding = LocalForwarder::connect([
            LocalDestination::new(DestinationId(0), CacheNamespace(0), tx0, rrx0),
            LocalDestination::new(DestinationId(1), CacheNamespace(0), tx1, rrx1),
        ])?;
        let sched = Scheduler::with_routing(
            cancel.child_token(),
            forwarding,
            RoutingConfig::default(),
            LeastLoadedPolicy,
            vec![observer.clone()],
        )?;
        let h0 = tokio::spawn(r0.run(cancel.child_token()));
        let h1 = tokio::spawn(r1.run(cancel.child_token()));

        drain_metrics(snapshotter);
        let (outcomes, wall_s) = run_poisson_workload(
            sched.clone(),
            observer.clone(),
            &items,
            arrival_rate,
            seed,
            false,
            slo,
        )
        .await;
        let metrics = drain_metrics(snapshotter);
        cancel.cancel();
        sched.wait_stopped().await;
        h0.await?;
        h1.await?;
        ensure!(pool0.metrics() == init0 && pool1.metrics() == init1, "colocated leaked");

        println!(
            "{}",
            json!({
                "event": "pd_control_result",
                "mode": "colocated_2x_unified",
                "arrival_rate_rps": arrival_rate,
                "total_pool_allocated_bytes": init0.layers.allocated_bytes + init1.layers.allocated_bytes,
                "summary": summarize_outcomes(&outcomes, wall_s, slo, &metrics),
            })
        );
    }

    // --- Control B: 1P + 1D Mooncake TCP disaggregated (equal total slots = 2 * cfg.num_slots) ---
    {
        let p_backend = MooncakeTransferBackend::new(MooncakeConfig::default())?;
        let d_backend = MooncakeTransferBackend::new(MooncakeConfig::default())?;
        let slot_bytes = model0.max_rank_transfer_bytes(max_seq_len)?;
        let p_staging = HostStagingPool::new_registered(&p_backend, 16, slot_bytes)?;
        let d_staging = HostStagingPool::new_registered(&d_backend, 16, slot_bytes)?;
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
        let (phase_tx, mut phase_rx) = mpsc::unbounded_channel::<PdPhaseEvent>();

        let prefill = PrefillRunner::new(
            model0.clone(),
            pool0.clone(),
            policy0.clone(),
            p_adapter,
            p_backend,
            PrefillRunnerConfig {
                namespace: CacheNamespace(0),
                max_pending_exports: 8,
                ..Default::default()
            },
            cmd_rx,
            reply_tx.clone(),
            p2d_tx,
            d2p_rx,
        )?
        .with_phase_observer(phase_tx.clone());
        let decode = DecodeRunner::new(
            model1.clone(),
            pool1.clone(),
            policy1.clone(),
            d_adapter,
            d_backend,
            DecodeRunnerConfig {
                namespace: CacheNamespace(0),
                max_pending_imports: 8,
                ..Default::default()
            },
            p2d_rx,
            d2p_tx,
            reply_tx,
        )?
        .with_phase_observer(phase_tx);

        // Track phase timestamps to separate prefill compute vs D2H/export vs Mooncake transfer!
        let phase_times = Arc::new(Mutex::new(HashMap::<RequestId, [Option<Instant>; 4]>::new()));
        let pt_clone = phase_times.clone();
        let phase_task = tokio::spawn(async move {
            while let Some(ev) = phase_rx.recv().await {
                let now = Instant::now();
                let mut map = pt_clone.lock().unwrap();
                match ev {
                    PdPhaseEvent::PrefillGpuDone { request_id, .. } => {
                        map.entry(request_id).or_default()[0] = Some(now);
                    }
                    PdPhaseEvent::ExportSubmitted { request_id, .. } => {
                        map.entry(request_id).or_default()[1] = Some(now);
                    }
                    PdPhaseEvent::DecodeImportReady { request_id, .. } => {
                        map.entry(request_id).or_default()[2] = Some(now);
                    }
                    PdPhaseEvent::SourceDrained { request_id, .. } => {
                        map.entry(request_id).or_default()[3] = Some(now);
                    }
                }
            }
        });

        let cancel = CancellationToken::new();
        let observer = Arc::new(LoadObserver::default());
        let forwarding = LocalForwarder::connect([LocalDestination::new(
            DestinationId(0),
            CacheNamespace(0),
            cmd_tx,
            reply_rx,
        )
        .with_role(WorkerRole::Prefill)])?;
        let sched = Scheduler::with_routing(
            cancel.child_token(),
            forwarding,
            RoutingConfig::default(),
            RandomPrefixPolicy,
            vec![observer.clone()],
        )?;
        let ph = tokio::spawn(prefill.run(cancel.child_token()));
        let dh = tokio::spawn(decode.run(cancel.child_token()));

        drain_metrics(snapshotter);
        let (outcomes, wall_s) = run_poisson_workload(
            sched.clone(),
            observer.clone(),
            &items,
            arrival_rate,
            seed,
            false,
            slo,
        )
        .await;
        // Wait briefly for trailing SourceDrained cleanup.
        for _ in 0..50 {
            if pool0.metrics() == init0
                && pool1.metrics() == init1
                && p_staging.used_slots() == 0
                && d_staging.used_slots() == 0
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let metrics = drain_metrics(snapshotter);
        cancel.cancel();
        sched.wait_stopped().await;
        ph.await?;
        dh.await?;
        phase_task.abort();

        ensure!(pool0.metrics() == init0 && pool1.metrics() == init1, "pd pools leaked");
        ensure!(p_staging.used_slots() == 0 && d_staging.used_slots() == 0, "pd staging leaked");

        let mut export_ms = Vec::new();
        let mut transfer_import_ms = Vec::new();
        let mut total_handoff_ms = Vec::new();
        for times in phase_times.lock().unwrap().values() {
            if let (Some(t0), Some(t1)) = (times[0], times[1]) {
                export_ms.push(t1.saturating_duration_since(t0).as_secs_f64() * 1000.0);
            }
            if let (Some(t1), Some(t2)) = (times[1], times[2]) {
                transfer_import_ms.push(t2.saturating_duration_since(t1).as_secs_f64() * 1000.0);
            }
            if let (Some(t0), Some(t2)) = (times[0], times[2]) {
                total_handoff_ms.push(t2.saturating_duration_since(t0).as_secs_f64() * 1000.0);
            }
        }

        println!(
            "{}",
            json!({
                "event": "pd_control_result",
                "mode": "disaggregated_1p1d_mooncake_tcp",
                "arrival_rate_rps": arrival_rate,
                "total_pool_allocated_bytes": init0.layers.allocated_bytes + init1.layers.allocated_bytes,
                "staging_slot_bytes": slot_bytes,
                "handoff_breakdown": {
                    "d2h_export_ms": summarize_ms(&export_ms),
                    "mooncake_tcp_plus_h2d_ms": summarize_ms(&transfer_import_ms),
                    "total_state_handoff_ms": summarize_ms(&total_handoff_ms),
                },
                "summary": summarize_outcomes(&outcomes, wall_s, slo, &metrics),
            })
        );
    }

    Ok(())
}

#[cfg(not(feature = "mooncake"))]
async fn run_qwen35_pd_control(
    _model_dir: PathBuf,
    _arrival_rate: f64,
    _requests: usize,
    _seed: u64,
    _snapshotter: &Snapshotter,
) -> Result<()> {
    anyhow::bail!("qwen35-pd-control requires --features mooncake")
}

// ---------------------------------------------------------------------------
// Subcommand 4: Single-request end-to-end trace on Qwen3.5-35B-A3B BF16
// ---------------------------------------------------------------------------

async fn run_qwen35_trace(
    model_dir: PathBuf,
    output_tokens: usize,
    cuda_graph: bool,
    snapshotter: &Snapshotter,
) -> Result<()> {
    let device = Context::new(0)?;
    let policy: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&device)?);
    let model = {
        let m = Qwen3_5Engine::<bf16>::load_with_mtp(&model_dir, &policy).await?;
        Arc::new(if cuda_graph { m.with_cuda_graphs() } else { m })
    };
    let max_seq_len = 512usize;
    let mut cfg = model.kv_pool_config(max_seq_len)?;
    cfg.max_rows = 4;
    cfg.num_slots = 4 * max_seq_len;
    let pool = Qwen3_5StatePool::new(&model, cfg, &policy).await?;
    let init = pool.metrics();

    let prompt = "<|im_start|>user\nWrite a concise Rust function `fn clamp_u64(v: u64, lo: u64, hi: u64) -> u64` with one doc comment.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".to_string();
    let prompt_ids = model
        .tokenizer()
        .encode(prompt.as_str(), true)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();

    // 1. Run through full Scheduler -> Routing -> ModelRunner -> Qwen3_5Engine path (warmed).
    let cancel = CancellationToken::new();
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (rep_tx, rep_rx) = mpsc::unbounded_channel();
    let observer = Arc::new(LoadObserver::default());
    let (m, p, pol) = (model.clone(), pool.clone(), policy.clone());
    let runner = RunnerBuilder::default()
        .with_max_batch_tokens(NonZeroUsize::new(512).unwrap())
        .with_model_factory(move || async move { Ok(SharedQwen35(m)) })
        .with_pool_factory(move |_| async move { Ok(p) })
        .with_policy_factory(move || Ok(pol))
        .build(cmd_rx, rep_tx)
        .await?;
    let sched = Scheduler::new_with_observers(
        cancel.child_token(),
        cmd_tx,
        rep_rx,
        vec![observer.clone()],
    );
    let task = tokio::spawn(runner.run(cancel.child_token()));

    // Warmup run so JIT / graph capture is excluded from steady-state trace.
    {
        let mut w = SessionRequest::new(None, prompt.clone());
        w.sampling = Some(SamplingConfig {
            max_new_tokens: Some(4),
            ..Default::default()
        });
        let _ = sched.execute(w).await?;
        drain_metrics(snapshotter);
    }

    let kv_before = pool.metrics().layers.assigned_bytes;
    let mut req = SessionRequest::new(None, prompt.clone());
    req.sampling = Some(SamplingConfig {
        max_new_tokens: Some(output_tokens),
        ..Default::default()
    });
    let t_admit = Instant::now();
    let (req_id, stream) = sched.execute_stream_cancellable(req)?;
    futures::pin_mut!(stream);
    let mut delta_times_ms = Vec::new();
    let mut k0_text = String::new();
    let mut kv_peak = 0usize;
    while let Some(delta) = stream.try_next().await? {
        kv_peak = kv_peak.max(pool.metrics().layers.assigned_bytes);
        if !delta.output.is_empty() {
            delta_times_ms.push(t_admit.elapsed().as_secs_f64() * 1000.0);
            k0_text.push_str(&delta.output);
        }
    }
    let e2e_ms = t_admit.elapsed().as_secs_f64() * 1000.0;
    let metrics = drain_metrics(snapshotter);
    let rec = observer.records.lock().unwrap().remove(&req_id).unwrap();
    let kv_after = pool.metrics().layers.assigned_bytes;

    cancel.cancel();
    sched.wait_stopped().await;
    task.await?;
    ensure!(pool.metrics() == init, "trace leaked KV pool");

    // 2. Run identical prompt through built-in MTP K=3 speculative decoding and verify greedy parity.
    let spec_cfg = SpeculativeConfig { num_draft_steps: 3 };
    let mut kv = KVContext::new(pool.clone())?;
    let mut session = model.new_speculative_session(max_seq_len, spec_cfg).await?;
    let mut history = prompt_ids.clone();
    // Warmup 1 step then measure cleanly on fresh KV + fresh SpeculativeSession.
    let _ = model
        .generate_speculative_pooled(&mut kv, &mut session, &mut history, 4, spec_cfg, None)
        .await?;
    kv.release();
    drop(session);

    let mut kv = KVContext::new(pool.clone())?;
    let mut session = model.new_speculative_session(max_seq_len, spec_cfg).await?;
    let mut history = prompt_ids.clone();
    let t_spec = Instant::now();
    let spec_out = model
        .generate_speculative_pooled(
            &mut kv,
            &mut session,
            &mut history,
            output_tokens,
            spec_cfg,
            None,
        )
        .await?;
    let spec_e2e_ms = t_spec.elapsed().as_secs_f64() * 1000.0;
    let spec_kv_peak = pool.metrics().layers.assigned_bytes;
    kv.release();
    drop(session);
    ensure!(pool.metrics() == init, "speculative trace leaked KV pool");

    let spec_text = model
        .tokenizer()
        .decode(&spec_out.tokens, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    println!(
        "{}",
        json!({
            "event": "qwen35_trace_result",
            "request_id": req_id,
            "prompt_tokens": prompt_ids.len(),
            "output_tokens_requested": output_tokens,
            "cuda_graph": cuda_graph,
            "scheduler_k0": {
                "generated_tokens": rec.generated_tokens,
                "queue_wait_ms": metrics.queue_wait_ms,
                "submit_ms": metrics.submit_ms,
                "ttft_ms": delta_times_ms.first().copied(),
                "first_5_delta_ms": &delta_times_ms[..delta_times_ms.len().min(5)],
                "last_delta_ms": delta_times_ms.last().copied(),
                "e2e_ms": e2e_ms,
                "kv_before_bytes": kv_before,
                "kv_peak_bytes": kv_peak,
                "kv_after_bytes": kv_after,
                "text": k0_text,
            },
            "speculative_k3": {
                "generated_tokens": spec_out.tokens.len(),
                "e2e_ms": spec_e2e_ms,
                "prefill_ms": spec_out.stats.prefill_seconds * 1000.0,
                "decode_wall_ms": spec_out.stats.decode_wall_seconds * 1000.0,
                "verify_rounds": spec_out.stats.verify_rounds,
                "proposed_draft_tokens": spec_out.stats.proposed_draft_tokens,
                "accepted_draft_tokens": spec_out.stats.accepted_draft_tokens,
                "acceptance_rate": spec_out.stats.acceptance_rate(),
                "mean_tokens_per_verify": spec_out.stats.mean_tokens_per_verify(),
                "kv_peak_bytes": spec_kv_peak,
                "kv_after_bytes": pool.metrics().layers.assigned_bytes,
                "exact_text_match_with_k0": k0_text == spec_text,
                "text": spec_text,
            }
        })
    );
    Ok(())
}

#[tokio::main(flavor = "multi_thread", worker_threads = 4)]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    metrics::set_global_recorder(recorder)?;
    match cli.cmd {
        Command::Qwen35Load {
            model_dir,
            arrival_rates,
            chunk_budgets,
            requests,
            cuda_graph,
            seed,
            with_boundaries,
        } => {
            run_qwen35_load(
                model_dir,
                arrival_rates,
                chunk_budgets,
                requests,
                cuda_graph,
                seed,
                with_boundaries,
                &snapshotter,
            )
            .await
        }
        Command::Qwen2RoutingCache {
            model_dir,
            arrival_rate,
            requests,
            cuda_graph,
            seed,
        } => {
            run_qwen2_routing_cache(model_dir, arrival_rate, requests, cuda_graph, seed, &snapshotter)
                .await
        }
        Command::Qwen35PdControl {
            model_dir,
            arrival_rate,
            requests,
            seed,
        } => {
            run_qwen35_pd_control(model_dir, arrival_rate, requests, seed, &snapshotter).await
        }
        Command::Qwen35Trace {
            model_dir,
            output_tokens,
            cuda_graph,
        } => run_qwen35_trace(model_dir, output_tokens, cuda_graph, &snapshotter).await,
    }
}
