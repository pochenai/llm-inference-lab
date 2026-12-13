//! Coordinated TP text inference, with explicit single-GPU simulation.

use std::path::PathBuf;

use anyhow::{ensure, Result};
use clap::Parser;
use cutile::core::bf16;
use engine::runner::model::{Qwen3_5ParallelConfig, Qwen3_5ParallelEngine};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    /// Total ranks in the stage, following SGLang's TP-world convention.
    #[arg(long, default_value_t = 2)]
    tp_size: usize,
    /// Attention operator width; defaults to stage TP width.
    #[arg(long)]
    attention_tp_size: Option<usize>,
    /// Whole-expert ownership on the same ranks; 1 replicates expert work.
    #[arg(long, default_value_t = 1)]
    ep_size: usize,
    /// Execute all logical ranks on one GPU, using host reductions.
    #[arg(long)]
    simulate: bool,
    /// One physical device per rank; simulation requires one device.
    #[arg(long, value_delimiter = ',', default_value = "0")]
    devices: Vec<usize>,
    #[arg(long, default_value = "1,7,9,3,12", value_delimiter = ',')]
    input_ids: Vec<u32>,
    #[arg(long, default_value_t = 3)]
    output_tokens: usize,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.input_ids.is_empty() && args.output_tokens > 0,
        "input-ids and output-tokens must be nonempty"
    );
    let layout = Qwen3_5ParallelConfig {
        tp_size: args.tp_size,
        attention_tp_size: args.attention_tp_size.unwrap_or(args.tp_size),
        ep_size: args.ep_size,
    };
    let model = if args.simulate {
        ensure!(args.devices.len() == 1, "simulation uses one physical GPU");
        Qwen3_5ParallelEngine::<bf16>::simulated(&args.model_dir, args.devices[0], layout).await?
    } else {
        ensure!(
            args.devices.len() == args.tp_size,
            "provide one distinct device per TP rank"
        );
        #[cfg(feature = "nccl")]
        {
            Qwen3_5ParallelEngine::<bf16>::nccl(&args.model_dir, &args.devices, layout).await?
        }
        #[cfg(not(feature = "nccl"))]
        {
            anyhow::bail!("build with --features nccl for physical GPU ranks, or use --simulate");
        }
    };
    let mut history = args.input_ids;
    let capacity = history
        .len()
        .checked_add(args.output_tokens)
        .ok_or_else(|| anyhow::anyhow!("token capacity overflow"))?;
    let mut context = model.new_context(capacity).await?;
    for _ in 0..args.output_tokens {
        let (token, logits) = model.step_with_logits(&history, &mut context).await?;
        println!(
            "{}",
            serde_json::json!({"token":token,"tp_size":args.tp_size,"ep_size":args.ep_size,"attention_tp_size":layout.attention_tp_size,"simulation":args.simulate,"logits":logits.len()})
        );
        history.push(token);
        if model.is_eos(token) {
            break;
        }
    }
    Ok(())
}
