"""Rotate serial and parallel Rust graph runs on the same BF16 workload."""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import subprocess
from pathlib import Path


OUT = Path(__file__).absolute().parent
MODEL = Path("/root/autodl-tmp/now/models/Qwen3.5-35B-A3B")
CPU_SET = "24-31"  # Local to GPU 0 according to nvidia-smi topo -m.
RUNS = {
    "serial": OUT / "baseline",
    "parallel": OUT / "candidate",
}
ENV = dict(os.environ)
ENV.update(
    CUDA_HOME="/usr/local/cuda",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
)
ENV.pop("LD_LIBRARY_PATH", None)

metadata = {
    "model": str(MODEL),
    "gpu": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
        text=True,
    ).strip(),
    "gpu_local_cpu_set": CPU_SET,
    "cpu_affinity_before_taskset": sorted(os.sched_getaffinity(0)),
    "binary_sha256": {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in RUNS.items()
    },
    "commands": [],
    "boundary": "BF16, B1, 32 repeated token-9707 inputs, 8 outputs, CUDA Graph decode, 2 warmups + 3 measured samples; Rust full-logit validation and host token feedback included.",
}
(OUT / "native-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

processes: list[dict[str, object]] = []


def summarize_run(name: str, variant: str, repetition: int) -> dict[str, object] | None:
    path = OUT / f"{name}.jsonl"
    if not path.exists():
        return None
    records = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    samples = [record for record in records if record.get("event") == "sample" and not record["warmup"]]
    if len(samples) != 3:
        return None
    assert all(record["cuda_graph"]["captures"] == 1 for record in samples)
    assert len({tuple(record["generated_ids"]) for record in samples}) == 1
    return {
        "variant": variant,
        "repetition": repetition,
        "prefill_ms": statistics.median(record["prefill_seconds"] * 1000 for record in samples),
        "decode_ms": statistics.median(
            statistics.mean(record["decode_step_seconds"]) * 1000 for record in samples
        ),
        "total_ms": statistics.median(
            (record["prefill_seconds"] + sum(record["decode_step_seconds"])) * 1000
            for record in samples
        ),
        "generated_ids": samples[0]["generated_ids"],
    }


def write_summary() -> None:
    summary = {
        "processes": processes,
        "median": {
            variant: {
                metric: statistics.median(
                    result[metric] for result in processes if result["variant"] == variant
                )
                for metric in ("prefill_ms", "decode_ms", "total_ms")
            }
            for variant in RUNS
            if any(result["variant"] == variant for result in processes)
        },
    }
    (OUT / "native-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


for repetition in range(3):
    order = ["serial", "parallel"] if repetition % 2 == 0 else ["parallel", "serial"]
    for variant in order:
        name = f"r{repetition}-{variant}"
        previous = summarize_run(name, variant, repetition)
        if previous is not None:
            processes.append(previous)
            print({"reused": previous}, flush=True)
            write_summary()
            continue
        command = [
            "taskset",
            "-c",
            CPU_SET,
            str(RUNS[variant]),
            "--model-dir",
            str(MODEL),
            "--tokens",
            "32",
            "--output-tokens",
            "8",
            "--warmup",
            "2",
            "--iterations",
            "3",
            "--cuda-graph",
        ]
        metadata["commands"].append({"label": name, "command": command})
        (OUT / "native-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(name, flush=True)
        with (OUT / f"{name}.jsonl").open("w") as stdout, (OUT / f"{name}.stderr").open("w") as stderr:
            subprocess.run(command, env=ENV, stdout=stdout, stderr=stderr, check=True, timeout=1200)
        result = summarize_run(name, variant, repetition)
        assert result is not None
        processes.append(result)
        write_summary()
        print(result, flush=True)
print("complete", flush=True)
