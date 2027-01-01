//! BF16/FP8 pooled Qwen3.5 latency & W14 MTP speculative decoding benchmark.

use std::{path::PathBuf, sync::Arc, time::Instant};

use anyhow::{ensure, Result};
use clap::{Parser, ValueEnum};
use cutile::core::bf16;
use engine::runner::{
    kv_pool::{KVContext, KVPool},
    model::{
        CausalModel, ModelInput, Qwen3_5Engine, Qwen3_5StatePool, SpeculativeConfig,
        SpeculativeRequest,
    },
};
use serde_json::json;

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum PromptKind {
    /// Original synthetic repeated token 9707 (len = `--tokens`).
    Synthetic,
    /// High-acceptance Rust code generation prompt.
    Code,
    /// Natural prose explanation prompt.
    Prose,
    /// High-entropy / low-acceptance pseudo-random token prompt.
    LowAccept,
}

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value_t = 32)]
    tokens: usize,
    #[arg(long, default_value_t = 8)]
    output_tokens: usize,
    #[arg(long, default_value_t = 2)]
    warmup: usize,
    #[arg(long, default_value_t = 3)]
    iterations: usize,
    #[arg(long)]
    cuda_graph: bool,
    /// Enable built-in MTP greedy speculative decoding with K draft steps per round
    /// (defaults to 3 when passed without a value, aligned with SGLang Qwen3.5 NEXTN).
    #[arg(long, num_args = 0..=1, default_missing_value = "3")]
    speculative_steps: Option<usize>,
    /// Prompt workload preset (default `synthetic` preserves W10/W13 baseline).
    #[arg(long, value_enum, default_value_t = PromptKind::Synthetic)]
    prompt_kind: PromptKind,
    /// Number of concurrent sessions executing against the shared pool.
    #[arg(long, default_value_t = 1)]
    concurrency: usize,
    /// Capture only measured forwards with Nsight Systems.
    #[arg(long)]
    profile: bool,
    /// Run the full W14 matrix (K=0 eager/graph + K=1..4 across code/prose/low-accept + B=1/2/4)
    /// reusing one loaded checkpoint.
    #[arg(long)]
    w14_matrix: bool,
    /// Run a single-prompt K=0..4 + graph sweep reusing one loaded checkpoint.
    #[arg(long)]
    w14_single_sweep: bool,
}

fn build_prompt_ids(
    kind: PromptKind,
    tokens: usize,
    model: &Qwen3_5Engine<bf16>,
) -> Result<Vec<u32>> {
    let encode_chat = |user: &str| -> Result<Vec<u32>> {
        let text = format!(
            "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        Ok(model
            .tokenizer()
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()
            .to_vec())
    };
    match kind {
        PromptKind::Synthetic => Ok(vec![9707u32; tokens]),
        PromptKind::Code => encode_chat(
            "Write a Rust module with struct Vec2 { x: f64, y: f64 } implementing new, add, dot, and length methods with concise doc comments.",
        ),
        PromptKind::Prose => encode_chat(
            "Explain how speculative decoding accelerates large language model inference while preserving exact output quality in one detailed paragraph.",
        ),
        PromptKind::LowAccept => encode_chat(
            "Output 20 unrelated obscure single words from different languages (Japanese romaji, Finnish, Swahili, Welsh, Basque) separated by commas, no explanation.",
        ),
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let args = Args::parse();
    if args.w14_matrix || args.w14_single_sweep {
        return run_w14_matrix(&args).await;
    }
    ensure!(
        args.tokens > 0 && args.output_tokens > 1 && args.iterations > 0 && args.concurrency > 0,
        "tokens, iterations, and concurrency must be positive and output-tokens must exceed one"
    );
    if let Some(k) = args.speculative_steps {
        ensure!(k > 0, "--speculative-steps must be at least 1");
    }
    let samples = args
        .warmup
        .checked_add(args.iterations)
        .ok_or_else(|| anyhow::anyhow!("sample count overflow"))?;
    // SAFETY: use the installed CUDA driver's profiler API, as in the Qwen2 bench.
    let driver = unsafe { libloading::Library::new("libcuda.so.1")? };
    let profiler_start =
        unsafe { driver.get::<unsafe extern "C" fn() -> i32>(b"cuProfilerStart\0")? };
    let profiler_stop =
        unsafe { driver.get::<unsafe extern "C" fn() -> i32>(b"cuProfilerStop\0")? };
    let policy = cuda_async::device_context::global_policy(0)?;
    let model = Arc::new({
        let m = if args.speculative_steps.is_some() {
            Qwen3_5Engine::<bf16>::load_with_mtp(&args.model_dir, &policy).await?
        } else {
            Qwen3_5Engine::<bf16>::load(&args.model_dir, &policy).await?
        };
        if args.cuda_graph {
            m.with_cuda_graphs()
        } else {
            m
        }
    });
    let prompt_ids = build_prompt_ids(args.prompt_kind, args.tokens, &model)?;
    let capacity = prompt_ids
        .len()
        .checked_add(args.output_tokens)
        .and_then(|n| n.checked_add(args.speculative_steps.unwrap_or(0)))
        .ok_or_else(|| anyhow::anyhow!("token capacity overflow"))?;
    let mut pool_cfg = model.kv_pool_config(capacity)?;
    pool_cfg.max_rows = args.concurrency;
    pool_cfg.num_slots = capacity * args.concurrency;
    let pool = Qwen3_5StatePool::new(&model, pool_cfg, &policy).await?;
    let initial = pool.metrics();
    println!(
        "{}",
        json!({
            "event": "loaded",
            "dtype": "bf16",
            "weight_dtype": if model.config().is_fp8() { "fp8" } else { "bf16" },
            "quantized": model.config().is_fp8(),
            "batch_size": args.concurrency,
            "prompt_kind": format!("{:?}", args.prompt_kind),
            "input_tokens": prompt_ids.len(),
            "output_tokens": args.output_tokens,
            "weight_bytes": model.weight_bytes(),
            "mtp_weight_bytes": model.mtp_weight_bytes(),
            "speculative_steps": args.speculative_steps.unwrap_or(0),
            "gpu_feedback": false,
            "logits_validation": true,
            "cuda_graph": args.cuda_graph,
            "cpu_affinity": std::fs::read_to_string("/proc/self/status")?.lines().find(|line| line.starts_with("Cpus_allowed_list:")).unwrap_or("")
        })
    );

    let mut expected = None;
    for iteration in 0..samples {
        if args.profile && iteration == args.warmup {
            policy.next_stream()?.context().bind_to_thread()?;
            // SAFETY: warmup forwards and readbacks have completed.
            ensure!(unsafe { profiler_start() } == 0, "cuProfilerStart failed");
        }
        let captures_before = model.cuda_graph_metrics().captures;
        let allocations_before = model.workspace_metrics().allocated_buffers;

        if let Some(k) = args.speculative_steps {
            let cfg = SpeculativeConfig { num_draft_steps: k };
            let mut kvs = Vec::with_capacity(args.concurrency);
            let mut sessions = Vec::with_capacity(args.concurrency);
            for _ in 0..args.concurrency {
                kvs.push(KVContext::new(pool.clone())?);
                sessions.push(model.new_speculative_session(capacity, cfg).await?);
            }
            let cohort_started = Instant::now();
            let mut histories = vec![prompt_ids.clone(); args.concurrency];
            let outputs = if args.concurrency == 1 {
                let out = model
                    .generate_speculative_pooled(
                        &mut kvs[0],
                        &mut sessions[0],
                        &mut histories[0],
                        args.output_tokens,
                        cfg,
                        None,
                    )
                    .await?;
                vec![out]
            } else {
                let mut reqs: Vec<SpeculativeRequest<'_, bf16>> = kvs
                    .iter_mut()
                    .zip(sessions.iter_mut())
                    .zip(histories.iter_mut())
                    .map(|((kv, session), history)| SpeculativeRequest {
                        kv,
                        session,
                        history,
                        max_new_tokens: args.output_tokens,
                    })
                    .collect();
                model
                    .generate_speculative_batch_pooled(&mut reqs, cfg, None)
                    .await?
            };
            let cohort_seconds = cohort_started.elapsed().as_secs_f64();
            let peak_pool_bytes = pool.metrics().layers.assigned_bytes;
            for kv in kvs {
                kv.release();
            }
            drop(sessions);
            ensure!(
                pool.metrics() == initial,
                "session resources were not released"
            );
            let first = &outputs[0];
            for o in &outputs[1..] {
                ensure!(o.tokens == first.tokens, "concurrent outputs diverged");
            }
            if let Some(exp) = &expected {
                ensure!(&first.tokens == exp, "fresh-state speculative generation differs");
            } else {
                expected = Some(first.tokens.clone());
            }
            let total_tokens: usize = outputs.iter().map(|o| o.tokens.len()).sum();
            let s = first.stats;
            let workspace = model.workspace_metrics();
            let mtp_workspace = model.mtp_workspace_metrics();
            println!(
                "{}",
                json!({
                    "event": "sample",
                    "iteration": iteration,
                    "warmup": iteration < args.warmup,
                    "batch_size": args.concurrency,
                    "speculative_steps": k,
                    "generated_tokens": first.tokens.len(),
                    "total_cohort_tokens": total_tokens,
                    "cohort_seconds": cohort_seconds,
                    "cohort_tokens_per_second": total_tokens as f64 / cohort_seconds,
                    "prefill_seconds": s.prefill_seconds,
                    "decode_wall_seconds": s.decode_wall_seconds,
                    "decode_ms_per_token": s.decode_ms_per_token(),
                    "decode_tokens_per_second": s.decode_tokens_per_second(),
                    "verify_rounds": s.verify_rounds,
                    "proposed_draft_tokens": s.proposed_draft_tokens,
                    "accepted_draft_tokens": s.accepted_draft_tokens,
                    "acceptance_rate": s.acceptance_rate(),
                    "mean_tokens_per_verify": s.mean_tokens_per_verify(),
                    "accept_all_rounds": s.accept_all_rounds,
                    "accept_none_rounds": s.accept_none_rounds,
                    "partial_accept_rounds": s.partial_accept_rounds,
                    "draft_extend_seconds": s.draft_extend_seconds,
                    "draft_decode_seconds": s.draft_decode_seconds,
                    "verify_seconds": s.verify_seconds,
                    "rollback_seconds": s.rollback_seconds,
                    "gdn_snapshot_bytes": s.gdn_snapshot_bytes * args.concurrency,
                    "mtp_kv_bytes": s.mtp_kv_bytes * args.concurrency,
                    "peak_pool_assigned_bytes": peak_pool_bytes,
                    "finished_by_eos": first.finished_by_eos,
                    "kv_released": true,
                    "workspace": workspace,
                    "mtp_workspace": mtp_workspace,
                    "cuda_graph": model.cuda_graph_metrics(),
                    "generated_ids": first.tokens,
                })
            );
        } else {
            let mut kvs = Vec::with_capacity(args.concurrency);
            for _ in 0..args.concurrency {
                kvs.push(KVContext::new(pool.clone())?);
            }
            let cohort_started = Instant::now();
            let mut first_generated = Vec::new();
            let mut first_times = Vec::new();
            let mut total_tokens = 0usize;
            if args.concurrency == 1 {
                let mut history = prompt_ids.clone();
                for _ in 0..args.output_tokens {
                    let started = Instant::now();
                    let mut output = model
                        .forward(
                            &mut [ModelInput {
                                token_ids: history.as_slice().into(),
                                kv: &mut kvs[0],
                            }],
                            policy.clone(),
                        )
                        .await;
                    ensure!(output.len() == 1, "expected one prediction");
                    let token = output.pop().unwrap()?.read().await?;
                    first_times.push(started.elapsed().as_secs_f64());
                    first_generated.push(token);
                    history.push(token);
                    if model.is_eos(token) && args.prompt_kind != PromptKind::Synthetic {
                        break;
                    }
                }
                total_tokens = first_generated.len();
            } else {
                let mut histories = vec![prompt_ids.clone(); args.concurrency];
                let mut done = vec![false; args.concurrency];
                let mut gens = vec![Vec::with_capacity(args.output_tokens); args.concurrency];
                for _ in 0..args.output_tokens {
                    let started = Instant::now();
                    let active: Vec<usize> = (0..args.concurrency).filter(|&i| !done[i]).collect();
                    if active.is_empty() {
                        break;
                    }
                    let mut inputs: Vec<ModelInput<'_, Qwen3_5StatePool<bf16>>> = kvs
                        .iter_mut()
                        .enumerate()
                        .filter(|(i, _)| !done[*i])
                        .map(|(i, kv)| ModelInput {
                            token_ids: histories[i].as_slice().into(),
                            kv,
                        })
                        .collect();
                    let outputs = model.forward(&mut inputs, policy.clone()).await;
                    for (idx, res) in active.into_iter().zip(outputs) {
                        let token = res?.read().await?;
                        gens[idx].push(token);
                        histories[idx].push(token);
                        total_tokens += 1;
                        if model.is_eos(token) && args.prompt_kind != PromptKind::Synthetic {
                            done[idx] = true;
                        }
                    }
                    first_times.push(started.elapsed().as_secs_f64());
                }
                first_generated = gens[0].clone();
            }
            let cohort_seconds = cohort_started.elapsed().as_secs_f64();
            let peak_pool_bytes = pool.metrics().layers.assigned_bytes;
            if let Some(expected) = &expected {
                ensure!(&first_generated == expected, "fresh-state generation differs");
            } else {
                expected = Some(first_generated.clone());
            }
            for kv in kvs {
                kv.release();
            }
            ensure!(
                pool.metrics() == initial,
                "session resources were not released"
            );
            let workspace = model.workspace_metrics();
            ensure!(
                workspace.in_use_workspaces == model.cuda_graph_metrics().cached_graphs,
                "workspace checkout was not released"
            );
            if iteration >= args.warmup && args.warmup > 0 && args.concurrency == 1 {
                ensure!(
                    model.cuda_graph_metrics().captures == captures_before,
                    "warm sample captured a graph"
                );
                ensure!(
                    workspace.allocated_buffers == allocations_before,
                    "warm sample allocated scratch buffers"
                );
            }
            let decode_sum: f64 = first_times[1..].iter().sum();
            let decode_cnt = first_times.len().saturating_sub(1);
            println!(
                "{}",
                json!({
                    "event": "sample",
                    "iteration": iteration,
                    "warmup": iteration < args.warmup,
                    "batch_size": args.concurrency,
                    "speculative_steps": 0,
                    "forward_count": first_times.len(),
                    "generated_tokens": first_generated.len(),
                    "total_cohort_tokens": total_tokens,
                    "cohort_seconds": cohort_seconds,
                    "cohort_tokens_per_second": total_tokens as f64 / cohort_seconds,
                    "prefill_seconds": first_times[0],
                    "decode_step_seconds": &first_times[1..],
                    "decode_ms_per_token": if decode_cnt > 0 { decode_sum * 1000.0 / decode_cnt as f64 } else { 0.0 },
                    "decode_tokens_per_second": if decode_sum > 0.0 { decode_cnt as f64 / decode_sum } else { 0.0 },
                    "peak_pool_assigned_bytes": peak_pool_bytes,
                    "generated_ids": first_generated,
                    "kv_released": true,
                    "workspace": workspace,
                    "cuda_graph": model.cuda_graph_metrics(),
                    "workspace_allocations": workspace.allocated_buffers - allocations_before
                })
            );
        }
    }
    if args.profile {
        policy.next_stream()?.context().bind_to_thread()?;
        // SAFETY: measured forwards and readbacks have completed.
        ensure!(unsafe { profiler_stop() } == 0, "cuProfilerStop failed");
    }
    Ok(())
}

async fn run_w14_matrix(args: &Args) -> Result<()> {
    let policy = cuda_async::device_context::global_policy(0)?;
    let model = Arc::new(Qwen3_5Engine::<bf16>::load_with_mtp(&args.model_dir, &policy).await?);
    let max_new = args.output_tokens;
    let warmup = args.warmup;
    let iters = args.iterations;
    let max_conc = 4usize;
    let cap = 256usize;
    let mut pool_cfg = model.kv_pool_config(cap)?;
    pool_cfg.max_rows = max_conc;
    pool_cfg.num_slots = cap * max_conc;
    let pool = Qwen3_5StatePool::new(&model, pool_cfg, &policy).await?;
    let initial = pool.metrics();

    println!(
        "{}",
        json!({
            "event": "w14_matrix_loaded",
            "weight_bytes": model.weight_bytes(),
            "mtp_weight_bytes": model.mtp_weight_bytes(),
            "output_tokens": max_new,
            "warmup": warmup,
            "iterations": iters,
        })
    );

    let prompts: Vec<(&str, PromptKind)> = if args.w14_single_sweep {
        let label = match args.prompt_kind {
            PromptKind::Synthetic => "synthetic",
            PromptKind::Code => "code",
            PromptKind::Prose => "prose",
            PromptKind::LowAccept => "low_accept",
        };
        vec![(label, args.prompt_kind)]
    } else {
        vec![
            ("code", PromptKind::Code),
            ("prose", PromptKind::Prose),
            ("low_accept", PromptKind::LowAccept),
        ]
    };

    // 1. Eager K=0 baseline + K=1,2,3,4 sweep across selected prompts (B=1).
    let mut baselines: std::collections::HashMap<&str, Vec<u32>> = std::collections::HashMap::new();
    for &(label, kind) in &prompts {
        let prompt_ids = build_prompt_ids(kind, args.tokens, &model)?;
        // K=0 Eager baseline
        let mut base_toks = Vec::new();
        for iter in 0..(warmup + iters) {
            let mut kv = KVContext::new(pool.clone())?;
            let mut history = prompt_ids.clone();
            let mut gen = Vec::with_capacity(max_new);
            let mut times = Vec::with_capacity(max_new);
            let t_all = Instant::now();
            for _ in 0..max_new {
                let t0 = Instant::now();
                let mut out = model
                    .forward(
                        &mut [ModelInput {
                            token_ids: history.as_slice().into(),
                            kv: &mut kv,
                        }],
                        policy.clone(),
                    )
                    .await;
                let tok = out.pop().unwrap()?.read().await?;
                times.push(t0.elapsed().as_secs_f64());
                gen.push(tok);
                history.push(tok);
                if model.is_eos(tok) && kind != PromptKind::LowAccept {
                    break;
                }
            }
            let total_s = t_all.elapsed().as_secs_f64();
            let peak_pool = pool.metrics().layers.assigned_bytes;
            kv.release();
            ensure!(pool.metrics() == initial, "pool leak on baseline");
            let dec_s: f64 = times[1..].iter().sum();
            let dec_n = times.len().saturating_sub(1);
            if iter == 0 {
                base_toks = gen.clone();
            } else {
                ensure!(gen == base_toks, "baseline non-deterministic on {label}");
            }
            println!(
                "{}",
                json!({
                    "event": "matrix_sample",
                    "prompt": label,
                    "input_tokens": prompt_ids.len(),
                    "mode": "baseline_eager",
                    "k": 0,
                    "concurrency": 1,
                    "iteration": iter,
                    "warmup": iter < warmup,
                    "generated_tokens": gen.len(),
                    "prefill_ms": times[0] * 1000.0,
                    "decode_ms_per_tok": if dec_n > 0 { dec_s * 1000.0 / dec_n as f64 } else { 0.0 },
                    "decode_tok_s": if dec_s > 0.0 { dec_n as f64 / dec_s } else { 0.0 },
                    "total_ms": total_s * 1000.0,
                    "peak_pool_bytes": peak_pool,
                })
            );
        }
        baselines.insert(label, base_toks);

        // K=1, 2, 3, 4 Speculative Eager
        for k in [1usize, 2, 3, 4] {
            let cfg = SpeculativeConfig { num_draft_steps: k };
            let mut session = model.new_speculative_session(cap, cfg).await?;
            for iter in 0..(warmup + iters) {
                let mut kv = KVContext::new(pool.clone())?;
                let mut history = prompt_ids.clone();
                let out = model
                    .generate_speculative_pooled(&mut kv, &mut session, &mut history, max_new, cfg, None)
                    .await?;
                let peak_pool = pool.metrics().layers.assigned_bytes;
                kv.release();
                ensure!(pool.metrics() == initial, "pool leak on spec {label} k={k}");
                let base = &baselines[label];
                let exact_match = out.tokens == *base;
                let s = out.stats;
                println!(
                    "{}",
                    json!({
                        "event": "matrix_sample",
                        "prompt": label,
                        "input_tokens": prompt_ids.len(),
                        "mode": "spec_eager",
                        "k": k,
                        "concurrency": 1,
                        "iteration": iter,
                        "warmup": iter < warmup,
                        "generated_tokens": out.tokens.len(),
                        "exact_match_baseline": exact_match,
                        "verify_rounds": s.verify_rounds,
                        "proposed": s.proposed_draft_tokens,
                        "accepted": s.accepted_draft_tokens,
                        "accept_rate": s.acceptance_rate(),
                        "mean_tok_per_verify": s.mean_tokens_per_verify(),
                        "prefill_ms": s.prefill_seconds * 1000.0,
                        "decode_ms_per_tok": s.decode_ms_per_token(),
                        "decode_tok_s": s.decode_tokens_per_second(),
                        "draft_extend_ms": s.draft_extend_seconds * 1000.0,
                        "draft_decode_ms": s.draft_decode_seconds * 1000.0,
                        "verify_ms": s.verify_seconds * 1000.0,
                        "rollback_ms": s.rollback_seconds * 1000.0,
                        "gdn_snap_bytes": s.gdn_snapshot_bytes,
                        "mtp_kv_bytes": s.mtp_kv_bytes,
                        "peak_pool_bytes": peak_pool,
                        "workspace_resident_bytes": model.workspace_metrics().resident_bytes,
                        "mtp_workspace_resident_bytes": model.mtp_workspace_metrics().resident_bytes,
                    })
                );
                session = model.new_speculative_session(cap, cfg).await?;
            }
        }
    }

    // 2. Concurrency B=2, 4 on `code` prompt: K=0 eager vs K=3 speculative eager.
    if !args.w14_single_sweep {
    let code_ids = build_prompt_ids(PromptKind::Code, args.tokens, &model)?;
    for conc in [2usize, 4] {
        // K=0 Eager
        for iter in 0..(warmup + iters) {
            let mut kvs: Vec<_> = (0..conc)
                .map(|_| KVContext::new(pool.clone()))
                .collect::<std::result::Result<_, _>>()?;
            let mut histories = vec![code_ids.clone(); conc];
            let mut done = vec![false; conc];
            let mut total_toks = 0usize;
            let t_all = Instant::now();
            for _ in 0..max_new {
                let active: Vec<usize> = (0..conc).filter(|&i| !done[i]).collect();
                if active.is_empty() {
                    break;
                }
                let mut inputs: Vec<ModelInput<'_, Qwen3_5StatePool<bf16>>> = kvs
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| !done[*i])
                    .map(|(i, kv)| ModelInput {
                        token_ids: histories[i].as_slice().into(),
                        kv,
                    })
                    .collect();
                let outputs = model.forward(&mut inputs, policy.clone()).await;
                for (idx, res) in active.into_iter().zip(outputs) {
                    let tok = res?.read().await?;
                    histories[idx].push(tok);
                    total_toks += 1;
                    if model.is_eos(tok) {
                        done[idx] = true;
                    }
                }
            }
            let wall_s = t_all.elapsed().as_secs_f64();
            let peak_pool = pool.metrics().layers.assigned_bytes;
            for kv in kvs {
                kv.release();
            }
            ensure!(pool.metrics() == initial, "pool leak on B={conc} baseline");
            println!(
                "{}",
                json!({
                    "event": "matrix_sample",
                    "prompt": "code",
                    "mode": "baseline_eager",
                    "k": 0,
                    "concurrency": conc,
                    "iteration": iter,
                    "warmup": iter < warmup,
                    "total_cohort_tokens": total_toks,
                    "cohort_seconds": wall_s,
                    "cohort_tok_s": total_toks as f64 / wall_s,
                    "peak_pool_bytes": peak_pool,
                })
            );
        }

        // K=3 Speculative Packed Batch
        let cfg = SpeculativeConfig { num_draft_steps: 3 };
        for iter in 0..(warmup + iters) {
            let mut kvs = Vec::with_capacity(conc);
            let mut sessions = Vec::with_capacity(conc);
            for _ in 0..conc {
                kvs.push(KVContext::new(pool.clone())?);
                sessions.push(model.new_speculative_session(cap, cfg).await?);
            }
            let mut histories = vec![code_ids.clone(); conc];
            let t_all = Instant::now();
            let outs = {
                let mut reqs: Vec<SpeculativeRequest<'_, bf16>> = kvs
                    .iter_mut()
                    .zip(sessions.iter_mut())
                    .zip(histories.iter_mut())
                    .map(|((kv, session), history)| SpeculativeRequest {
                        kv,
                        session,
                        history,
                        max_new_tokens: max_new,
                    })
                    .collect();
                model
                    .generate_speculative_batch_pooled(&mut reqs, cfg, None)
                    .await?
            };
            let wall_s = t_all.elapsed().as_secs_f64();
            let peak_pool = pool.metrics().layers.assigned_bytes;
            let total_toks: usize = outs.iter().map(|o| o.tokens.len()).sum();
            let gdn_snap_total: usize = outs.iter().map(|o| o.stats.gdn_snapshot_bytes).sum();
            for kv in kvs {
                kv.release();
            }
            drop(sessions);
            ensure!(pool.metrics() == initial, "pool leak on B={conc} spec");
            println!(
                "{}",
                json!({
                    "event": "matrix_sample",
                    "prompt": "code",
                    "mode": "spec_eager",
                    "k": 3,
                    "concurrency": conc,
                    "iteration": iter,
                    "warmup": iter < warmup,
                    "total_cohort_tokens": total_toks,
                    "cohort_seconds": wall_s,
                    "cohort_tok_s": total_toks as f64 / wall_s,
                    "accept_rate": outs[0].stats.acceptance_rate(),
                    "mean_tok_per_verify": outs[0].stats.mean_tokens_per_verify(),
                    "gdn_snap_bytes": gdn_snap_total,
                    "peak_pool_bytes": peak_pool,
                })
            );
        }
    }
    }

    // 3. K=0 CUDA Graph baseline on the same prompts (enable graphs on the loaded engine).
    let model_graph = Arc::try_unwrap(model)
        .map_err(|_| anyhow::anyhow!("model Arc still shared"))?
        .with_cuda_graphs();
    for &(label, kind) in &prompts {
        let prompt_ids = build_prompt_ids(kind, args.tokens, &model_graph)?;
        for iter in 0..(warmup + iters) {
            let mut kv = KVContext::new(pool.clone())?;
            let mut history = prompt_ids.clone();
            let mut gen = Vec::with_capacity(max_new);
            let mut times = Vec::with_capacity(max_new);
            let t_all = Instant::now();
            for _ in 0..max_new {
                let t0 = Instant::now();
                let mut out = model_graph
                    .forward(
                        &mut [ModelInput {
                            token_ids: history.as_slice().into(),
                            kv: &mut kv,
                        }],
                        policy.clone(),
                    )
                    .await;
                let tok = out.pop().unwrap()?.read().await?;
                times.push(t0.elapsed().as_secs_f64());
                gen.push(tok);
                history.push(tok);
                if model_graph.is_eos(tok) && kind != PromptKind::LowAccept {
                    break;
                }
            }
            let total_s = t_all.elapsed().as_secs_f64();
            kv.release();
            ensure!(pool.metrics() == initial, "pool leak on graph baseline");
            let dec_s: f64 = times[1..].iter().sum();
            let dec_n = times.len().saturating_sub(1);
            println!(
                "{}",
                json!({
                    "event": "matrix_sample",
                    "prompt": label,
                    "input_tokens": prompt_ids.len(),
                    "mode": "baseline_graph",
                    "k": 0,
                    "concurrency": 1,
                    "iteration": iter,
                    "warmup": iter < warmup,
                    "generated_tokens": gen.len(),
                    "prefill_ms": times[0] * 1000.0,
                    "decode_ms_per_tok": if dec_n > 0 { dec_s * 1000.0 / dec_n as f64 } else { 0.0 },
                    "decode_tok_s": if dec_s > 0.0 { dec_n as f64 / dec_s } else { 0.0 },
                    "total_ms": total_s * 1000.0,
                })
            );
        }
    }
    Ok(())
}
