//! Qwen3.5 BF16 text generation through Scheduler -> ModelRunner -> cuTile.

use anyhow::{ensure, Result};
use clap::Parser;
use cuda_async::scheduling_policies::SchedulingPolicy;
use engine::{
    runner::{
        kv_pool::{KVContext, KVPool},
        loader::WeightLoader,
        model::{
            inspect_mtp_contract, CausalModel, Qwen3_5Engine, Qwen3_5ParallelConfig,
            Qwen3_5ParallelEngine, Qwen3_5ParallelStatePool, Qwen3_5StatePool, SpeculativeConfig,
        },
        model_runner::RunnerBuilder,
    },
    scheduler::Scheduler,
    types::{SamplingConfig, SessionRequest},
};
use std::{num::NonZeroUsize, path::PathBuf, sync::Arc, time::Instant};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    /// Total stage ranks; defaults to the single-GPU engine.
    #[arg(long, default_value_t = 1)]
    tp_size: usize,
    /// Attention group width; defaults to the stage rank count.
    #[arg(long)]
    attention_tp_size: Option<usize>,
    /// Whole-expert group width over the same stage ranks.
    #[arg(long, default_value_t = 1)]
    ep_size: usize,
    /// Execute logical ranks on one device using host reductions.
    #[arg(long)]
    simulate: bool,
    /// One device for simulation, otherwise one distinct device per stage rank.
    #[arg(long, value_delimiter = ',', default_value = "0")]
    devices: Vec<usize>,
    #[arg(
        long,
        default_value = "Explain what a language model is in one sentence."
    )]
    prompt: String,
    #[arg(long, default_value = "16")]
    max_new_tokens: NonZeroUsize,
    /// Maximum uncached input tokens per Runner forward.
    #[arg(long, alias = "chunk-size", default_value = "32")]
    max_batch_tokens: NonZeroUsize,
    /// Repeat independent requests to check state release and output equality.
    #[arg(long, default_value = "1")]
    repeat: NonZeroUsize,
    /// Replay single-token pooled decode with CUDA Graphs.
    #[arg(long)]
    cuda_graph: bool,
    /// Enable built-in MTP greedy speculative decoding with K draft steps per round
    /// (defaults to 3 when passed without a value, aligned with SGLang Qwen3.5 NEXTN).
    #[arg(long, num_args = 0..=1, default_missing_value = "3")]
    speculative_steps: Option<usize>,
    /// Write standalone first-step FP32 logits before running the Runner example.
    #[arg(long)]
    logits: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(!args.devices.is_empty(), "provide at least one device");
    let policy = cuda_async::device_context::global_policy(args.devices[0])?;
    let started = Instant::now();
    let text = format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        args.prompt
    );
    if args.tp_size != 1
        || args.ep_size != 1
        || args.attention_tp_size.unwrap_or(1) != 1
        || args.simulate
    {
        ensure!(
            !args.cuda_graph,
            "parallel Runner CUDA Graph replay is not implemented"
        );
        ensure!(
            args.speculative_steps.is_none(),
            "parallel MTP speculative decoding is not implemented"
        );
        let layout = Qwen3_5ParallelConfig {
            tp_size: args.tp_size,
            attention_tp_size: args.attention_tp_size.unwrap_or(args.tp_size),
            ep_size: args.ep_size,
        };
        let model = if args.simulate {
            ensure!(args.devices.len() == 1, "simulation uses one physical GPU");
            Qwen3_5ParallelEngine::<cutile::core::bf16>::simulated(
                &args.model_dir,
                args.devices[0],
                layout,
            )
            .await?
        } else {
            #[cfg(feature = "nccl")]
            {
                Qwen3_5ParallelEngine::<cutile::core::bf16>::nccl(
                    &args.model_dir,
                    &args.devices,
                    layout,
                )
                .await?
            }
            #[cfg(not(feature = "nccl"))]
            {
                anyhow::bail!("build with --features nccl for physical ranks, or use --simulate");
            }
        };
        let (ids, max_seq_len) = encode(&args, model.tokenizer(), &text)?;
        if let Some(path) = &args.logits {
            let mut context = model.new_context(max_seq_len).await?;
            let (_, logits) = model.step_with_logits(&ids, &mut context).await?;
            write_logits(path, logits)?;
        }
        let pool =
            Qwen3_5ParallelStatePool::new(&model, model.kv_pool_config(max_seq_len)?).await?;
        eprintln!(
            "Loaded {} ranks in {:.2}s",
            args.tp_size,
            started.elapsed().as_secs_f64()
        );
        return run(&args, model, pool, policy, text).await;
    }
    ensure!(
        args.devices.len() == 1,
        "single-rank execution uses one device"
    );
    let model = if args.speculative_steps.is_some() {
        ensure!(
            !args.cuda_graph,
            "speculative CUDA Graph replay is not yet enabled; omit --cuda-graph"
        );
        Qwen3_5Engine::<cutile::core::bf16>::load_with_mtp(&args.model_dir, &policy).await?
    } else {
        let model = Qwen3_5Engine::<cutile::core::bf16>::load(&args.model_dir, &policy).await?;
        if args.cuda_graph {
            model.with_cuda_graphs()
        } else {
            model
        }
    };
    if let Ok(loader) = WeightLoader::new(&args.model_dir) {
        if loader.tensor_names().any(|name| name.starts_with("mtp.")) {
            if let Some(mtp) = inspect_mtp_contract(&loader, model.config())? {
                eprintln!(
                    "MTP contract verified: layers={} tensors={} fp8_proj={} unquant_proj={} scales={} per_expert={}",
                    mtp.num_hidden_layers,
                    mtp.total_tensors,
                    mtp.fp8_projections,
                    mtp.unquantized_projections,
                    mtp.scale_tensors,
                    mtp.per_expert_layout
                );
            }
        }
    }
    eprintln!(
        "Loaded {} weight bytes ({}, mtp={} bytes) in {:.2}s",
        model.weight_bytes(),
        if model.config().is_fp8() {
            "fp8"
        } else {
            "bf16"
        },
        model.mtp_weight_bytes(),
        started.elapsed().as_secs_f64()
    );
    let (ids, base_max_seq_len) = encode(&args, model.tokenizer(), &text)?;
    let max_seq_len = base_max_seq_len + args.speculative_steps.unwrap_or(0);
    eprintln!(
        "State budget: {} bytes/session",
        model
            .config()
            .text_config
            .state_bytes::<cutile::core::bf16>(max_seq_len)
            .unwrap()
    );
    let pool = Qwen3_5StatePool::new(&model, model.kv_pool_config(max_seq_len)?, &policy).await?;
    if let Some(path) = &args.logits {
        eprintln!(
            "Prompt ids ({}): {}",
            ids.len(),
            ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
        );
        let mut context = model.new_context(max_seq_len).await?;
        let (_, logits) = model.step_with_logits(&ids, &mut context).await?;
        write_logits(path, logits)?;
    }
    if let Some(k) = args.speculative_steps {
        let cfg = SpeculativeConfig { num_draft_steps: k };
        cfg.validate()?;
        let initial = pool.metrics();
        let mut session = model.new_speculative_session(max_seq_len, cfg).await?;
        let mut first_output = None;
        let mut last_stats = None;
        let run_started = Instant::now();
        let mut warm_started = None;
        for iter in 0..args.repeat.get() {
            if iter == 1 {
                warm_started = Some(Instant::now());
            }
            let mut kv = KVContext::new(pool.clone())?;
            let mut history = ids.clone();
            let out = model
                .generate_speculative_pooled(
                    &mut kv,
                    &mut session,
                    &mut history,
                    args.max_new_tokens.get(),
                    cfg,
                    None,
                )
                .await?;
            kv.release();
            ensure!(
                pool.metrics() == initial,
                "speculative session KV/state was not released"
            );
            if let Some(expected) = &first_output {
                ensure!(
                    &out.text == expected,
                    "repeated speculative output differs"
                );
            } else {
                first_output = Some(out.text);
            }
            last_stats = Some(out.stats);
            session = model.new_speculative_session(max_seq_len, cfg).await?;
        }
        let s = last_stats.unwrap();
        println!("{}", first_output.unwrap());
        eprintln!(
            "Speculative (greedy MTP K={}): {} tokens, rounds={}, accept={}/{} ({:.1}%), mean_tok/verify={:.2}, prefill={:.1}ms, decode={:.2}ms/tok ({:.1} tok/s), breakdown[ext={:.1}ms draft={:.1}ms verify={:.1}ms rollback={:.1}ms], gdn_snap={} MiB, mtp_kv={} KiB; total={:.3}s{}",
            k,
            s.total_generated_tokens,
            s.verify_rounds,
            s.accepted_draft_tokens,
            s.proposed_draft_tokens,
            s.acceptance_rate() * 100.0,
            s.mean_tokens_per_verify(),
            s.prefill_seconds * 1000.0,
            s.decode_ms_per_token(),
            s.decode_tokens_per_second(),
            s.draft_extend_seconds * 1000.0,
            s.draft_decode_seconds * 1000.0,
            s.verify_seconds * 1000.0,
            s.rollback_seconds * 1000.0,
            s.gdn_snapshot_bytes / (1024 * 1024),
            s.mtp_kv_bytes / 1024,
            run_started.elapsed().as_secs_f64(),
            warm_started
                .map(|w| format!(
                    " (warm {:.2}ms/req)",
                    w.elapsed().as_secs_f64() * 1000.0 / (args.repeat.get() - 1) as f64
                ))
                .unwrap_or_default(),
        );
        return Ok(());
    }
    run(&args, model, pool, policy, text).await
}

fn encode(args: &Args, tokenizer: &tokenizers::Tokenizer, text: &str) -> Result<(Vec<u32>, usize)> {
    let encoded = tokenizer
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let max_seq_len = encoded
        .get_ids()
        .len()
        .checked_add(args.max_new_tokens.get())
        .ok_or_else(|| anyhow::anyhow!("sequence length overflow"))?;
    Ok((encoded.get_ids().to_vec(), max_seq_len))
}

fn write_logits(path: &std::path::Path, logits: Vec<f32>) -> Result<()> {
    std::fs::write(
        path,
        logits
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )?;
    Ok(())
}

async fn run<M: CausalModel<P> + 'static, P: KVPool + 'static>(
    args: &Args,
    model: M,
    pool: Arc<P>,
    policy: Arc<dyn SchedulingPolicy>,
    text: String,
) -> Result<()> {
    let initial = pool.metrics();
    let cancel = CancellationToken::new();
    let (commands, command_rx) = mpsc::unbounded_channel();
    let (replies, reply_rx) = mpsc::unbounded_channel();
    let scheduler = Scheduler::new(cancel.child_token(), commands, reply_rx);
    let owned_pool = pool.clone();
    let runner = RunnerBuilder::default()
        .with_max_batch_tokens(args.max_batch_tokens)
        .with_overlap(false)
        .with_model_factory(move || async move { Ok(model) })
        .with_pool_factory(move |_| async move { Ok(owned_pool) })
        .with_policy_factory(move || Ok(policy))
        .build(command_rx, replies)
        .await?;
    let task = tokio::spawn(runner.run(cancel.child_token()));
    let mut request = SessionRequest::new(None, text);
    request.sampling = Some(SamplingConfig {
        max_new_tokens: Some(args.max_new_tokens.get()),
        ..Default::default()
    });
    let started = Instant::now();
    let result: Result<_> = async {
        let response = scheduler.execute(request.clone()).await?;
        let warm_started = Instant::now();
        for _ in 1..args.repeat.get() {
            let next = scheduler.execute(request.clone()).await?;
            ensure!(
                next.output == response.output,
                "repeated request output differs"
            );
        }
        let warm_count = args.repeat.get() - 1;
        let warm_elapsed = if warm_count > 0 {
            Some((warm_count, warm_started.elapsed()))
        } else {
            None
        };
        Ok((response, warm_elapsed))
    }
    .await;
    cancel.cancel();
    scheduler.wait_stopped().await;
    task.await?;
    let (response, warm_elapsed) = result?;
    ensure!(
        pool.metrics() == initial && pool.can_append(0, 1),
        "session state was not released"
    );
    println!("{}", response.output);
    if let Some((warm_count, elapsed)) = warm_elapsed {
        let ms_per_req = elapsed.as_secs_f64() * 1000.0 / warm_count as f64;
        eprintln!(
            "Runner: {:.3}s, {} requests (warm {} in {:.3}s, {:.2}ms/req); session state released",
            started.elapsed().as_secs_f64(),
            args.repeat,
            warm_count,
            elapsed.as_secs_f64(),
            ms_per_req
        );
    } else {
        eprintln!(
            "Runner: {:.3}s, {} requests; session state released",
            started.elapsed().as_secs_f64(),
            args.repeat
        );
    }
    Ok(())
}
