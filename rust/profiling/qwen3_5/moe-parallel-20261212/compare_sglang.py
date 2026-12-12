"""Run a fresh SGLang CUDA Graph reference for the matched B1 BF16 case."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
from pathlib import Path


OUT = Path(__file__).absolute().parent
MODEL = Path("/root/autodl-tmp/now/models/Qwen3.5-35B-A3B")
PYTHON = Path("rust/engine/artifacts/sglang-0.5.9-venv/bin/python").absolute()
ADAPTER = OUT / "sglang_adapter.py"
CPU_SET = "24-31"
ENV = dict(os.environ)
ENV.update(
    CUDA_HOME="/usr/local/cuda",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    MAX_JOBS="2",
    TOKENIZERS_PARALLELISM="false",
)
ENV.pop("LD_LIBRARY_PATH", None)
ENV["PATH"] = str(PYTHON.parent) + os.pathsep + ENV.get("PATH", os.defpath)

versions = json.loads(
    subprocess.check_output(
        [
            str(PYTHON),
            "-c",
            "import importlib.metadata as m, json; print(json.dumps({k: m.version(k) for k in ['sglang', 'torch', 'transformers', 'flashinfer-python']}))",
        ],
        text=True,
    )
)
assert versions["sglang"] == "0.5.9"
metadata = {
    "versions": versions,
    "model": str(MODEL),
    "gpu": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
        text=True,
    ).strip(),
    "gpu_local_cpu_set": CPU_SET,
    "boundary": "BF16, B1, 32 repeated token-9707 inputs, 8 outputs, CUDA Graph decode, Triton attention, FP32 SSM, GPU sampling, 2 warmups + 3 measured samples.",
    "processes": [],
}
(OUT / "sglang-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

for repetition in range(3):
    result_path = OUT / f"sglang-r{repetition}.jsonl"
    if not result_path.exists():
        command = [
            "taskset",
            "-c",
            CPU_SET,
            str(PYTHON),
            str(ADAPTER),
            "--model-path",
            str(MODEL),
            "--attention-backend",
            "triton",
            "--dtype",
            "bfloat16",
            "--mem-fraction-static",
            "0.9",
            "--max-total-tokens",
            "128",
            "--max-running-requests",
            "1",
            "--max-mamba-cache-size",
            "4",
            "--mamba-ssm-dtype",
            "float32",
            "--context-length",
            "512",
            "--batch-size",
            "1",
            "--input-len",
            "32",
            "--output-len",
            "8",
            "--comparison-warmup",
            "2",
            "--comparison-iterations",
            "3",
            "--disable-radix-cache",
            "--result-filename",
            str(result_path),
            "--cuda-graph-max-bs",
            "1",
        ]
        metadata.setdefault("commands", []).append(command)
        (OUT / "sglang-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"sglang-r{repetition}", flush=True)
        with (OUT / f"sglang-r{repetition}.stdout").open("w") as stdout, (OUT / f"sglang-r{repetition}.stderr").open("w") as stderr:
            subprocess.run(command, env=ENV, stdout=stdout, stderr=stderr, check=True, timeout=1800)
    record = json.loads(result_path.read_text().strip().splitlines()[-1])
    assert record["cuda_graph"] is True
    assert record["attention_backend"] == "triton"
    assert record["batch_size"] == 1 and record["input_len"] == 32 and record["output_len"] == 8
    summary = {
        "repetition": repetition,
        "prefill_ms": record["prefill_mean_seconds"] * 1000,
        "decode_ms": record["decode_median_seconds"] * 1000,
        "total_ms": statistics.median(sample["total_latency"] * 1000 for sample in record["samples"]),
    }
    metadata["processes"].append(summary)
    (OUT / "sglang-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(summary, flush=True)

(OUT / "sglang-summary.json").write_text(
    json.dumps(
        {
            "processes": metadata["processes"],
            "median": {
                metric: statistics.median(process[metric] for process in metadata["processes"])
                for metric in ("prefill_ms", "decode_ms", "total_ms")
            },
        },
        indent=2,
    )
    + "\n"
)
print("complete", flush=True)
