"""Matched SGLang 0.5.9 baseline (K=0) vs NEXTN speculative (K=3) comparison for W14.

Runs on the exact same local Qwen3.5-35B-A3B BF16 checkpoint, prompts (`code`, `prose`,
`low_accept`), greedy decoding (`temperature=0.0`), `max_new_tokens=64`, FP32 Mamba/GDN
state (`mamba_ssm_dtype="float32"`), and disabled radix cache as `benches/qwen3_5 --w14-matrix`.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROMPTS: list[tuple[str, str]] = [
    (
        "code",
        "<|im_start|>user\nWrite a Rust module with struct Vec2 { x: f64, y: f64 } implementing new, add, dot, and length methods with concise doc comments.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    ),
    (
        "prose",
        "<|im_start|>user\nExplain how speculative decoding accelerates large language model inference while preserving exact output quality in one detailed paragraph.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    ),
    (
        "low_accept",
        "<|im_start|>user\nOutput 20 unrelated obscure single words from different languages (Japanese romaji, Finnish, Swahili, Welsh, Basque) separated by commas, no explanation.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    ),
]


def run_worker(args: argparse.Namespace) -> None:
    import sglang as sgl
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    encoded_prompts = [(name, tokenizer.encode(text, add_special_tokens=False).ids) for name, text in PROMPTS]

    engine_kwargs: dict[str, Any] = {
        "model_path": str(args.model_dir),
        "dtype": "bfloat16",
        "attention_backend": "triton",
        "mem_fraction_static": 0.90,
        "max_total_tokens": 1024,
        "max_running_requests": 4,
        "max_mamba_cache_size": 8,
        "mamba_ssm_dtype": "float32",
        "context_length": 512,
        "disable_radix_cache": True,
        "disable_cuda_graph": not args.cuda_graph,
        "cuda_graph_max_bs": 4,
        "log_level": "warning",
    }
    if args.speculative_steps > 0:
        engine_kwargs.update(
            {
                "speculative_algorithm": "NEXTN",
                "speculative_num_steps": args.speculative_steps,
                "speculative_eagle_topk": 1,
                "speculative_num_draft_tokens": args.speculative_steps + 1,
            }
        )

    t_load = time.perf_counter()
    llm = sgl.Engine(**engine_kwargs)
    load_s = time.perf_counter() - t_load

    records: list[dict[str, Any]] = [
        {
            "event": "sglang_loaded",
            "sglang_version": sgl.__version__,
            "mode": args.mode_name,
            "k": args.speculative_steps,
            "cuda_graph": args.cuda_graph,
            "load_seconds": load_s,
        }
    ]

    try:
        # 1. Measure B=1 prefill-only (1 token) + full 64-token generation per prompt.
        for name, ids in encoded_prompts:
            prefill_ms_samples: list[float] = []
            for it in range(args.warmup + args.iterations):
                t0 = time.perf_counter()
                out_p = llm.generate(
                    input_ids=[ids],
                    sampling_params={"temperature": 0.0, "max_new_tokens": 1},
                )[0]
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if it >= args.warmup:
                    prefill_ms_samples.append(dt_ms)
            prefill_med_ms = statistics.median(prefill_ms_samples)

            for it in range(args.warmup + args.iterations):
                t0 = time.perf_counter()
                out = llm.generate(
                    input_ids=[ids],
                    sampling_params={"temperature": 0.0, "max_new_tokens": args.output_tokens},
                )[0]
                total_ms = (time.perf_counter() - t0) * 1000.0
                meta = out.get("meta_info", {})
                comp_toks = int(meta.get("completion_tokens", 0))
                dec_toks = max(comp_toks - 1, 1)
                dec_ms = max(total_ms - prefill_med_ms, 1e-3)
                verify_ct = meta.get("spec_verify_ct", 0)
                rec = {
                    "event": "sglang_sample",
                    "mode": args.mode_name,
                    "prompt": name,
                    "input_tokens": len(ids),
                    "k": args.speculative_steps,
                    "cuda_graph": args.cuda_graph,
                    "concurrency": 1,
                    "iteration": it,
                    "warmup": it < args.warmup,
                    "generated_tokens": comp_toks,
                    "prefill_ms": prefill_med_ms,
                    "total_ms": total_ms,
                    "e2e_latency_ms": float(meta.get("e2e_latency", 0.0)) * 1000.0,
                    "decode_ms_per_tok": dec_ms / dec_toks,
                    "decode_tok_s": dec_toks / (dec_ms / 1000.0),
                    "spec_verify_ct": verify_ct,
                    "mean_tok_per_verify": (
                        (comp_toks / verify_ct) if verify_ct else 0.0
                    ),
                    "text_preview": out.get("text", "")[:120],
                }
                records.append(rec)

        # 2. Measure B=4 concurrency on `code`.
        code_ids = encoded_prompts[0][1]
        for it in range(args.warmup + args.iterations):
            t0 = time.perf_counter()
            outs = llm.generate(
                input_ids=[code_ids for _ in range(4)],
                sampling_params={"temperature": 0.0, "max_new_tokens": args.output_tokens},
            )
            wall_s = time.perf_counter() - t0
            total_toks = sum(int(o.get("meta_info", {}).get("completion_tokens", 0)) for o in outs)
            verify_ct = int(outs[0].get("meta_info", {}).get("spec_verify_ct", 0))
            records.append(
                {
                    "event": "sglang_sample",
                    "mode": args.mode_name,
                    "prompt": "code",
                    "input_tokens": len(code_ids),
                    "k": args.speculative_steps,
                    "cuda_graph": args.cuda_graph,
                    "concurrency": 4,
                    "iteration": it,
                    "warmup": it < args.warmup,
                    "total_cohort_tokens": total_toks,
                    "cohort_seconds": wall_s,
                    "cohort_tok_s": total_toks / wall_s,
                    "spec_verify_ct": verify_ct,
                }
            )
    finally:
        llm.shutdown()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--mode-name", default="")
    parser.add_argument("--speculative-steps", type=int, default=0)
    parser.add_argument("--cuda-graph", action="store_true")
    args = parser.parse_args()

    if args.worker:
        run_worker(args)
        return

    out_path = Path(args.output)
    if out_path.exists():
        out_path.unlink()

    modes = [
        ("sglang_baseline_eager", 0, False),
        ("sglang_baseline_graph", 0, True),
        ("sglang_spec_k3_eager", 3, False),
        ("sglang_spec_k3_graph", 3, True),
    ]
    env = os.environ.copy()
    env.setdefault("CUDA_HOME", "/usr/local/cuda")
    env["HF_HUB_OFFLINE"] = "1"
    env["SGLANG_DISABLE_CUDNN_CHECK"] = "1"
    env.pop("LD_LIBRARY_PATH", None)

    for mode_name, k, use_graph in modes:
        print(f"=== Running {mode_name} (K={k}, cuda_graph={use_graph}) ===", flush=True)
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            "--model-dir",
            args.model_dir,
            "--output",
            args.output,
            "--output-tokens",
            str(args.output_tokens),
            "--warmup",
            str(args.warmup),
            "--iterations",
            str(args.iterations),
            "--mode-name",
            mode_name,
            "--speculative-steps",
            str(k),
        ]
        if use_graph:
            cmd.append("--cuda-graph")
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
