# LLM Inference 学习路线图

更新日期：2026-11-02。资料优先采用官方文档、原始论文和项目源码；文档中的 `latest` / `main` 会变化，做实验时固定实际使用的版本或 commit。

## Current checkpoint and next work

Qwen2.5-0.5B-Instruct runs through Scheduler -> Runner -> CausalModel with packed
ragged GPU batches, streaming greedy generation, session continuation, reusable
scratch and metrics. Continuous batching and token-budgeted chunked prefill are
implemented. Qwen supports native BF16/mixed precision and FP32, with eager execution and an optional decode CUDA Graph path in W8.

### W8 complete: comparable Qwen execution and kernel benchmarks

The three comparison-alignment tasks are GPU token feedback/CPU overlap,
Qwen CUDA Graph, and native BF16 execution. The first task initially proposed CPU
decoding every 64/128 tokens; we instead chose asynchronous readback and one-round
submission-first overlap, preserving per-token EOS and continuous scheduling.

| Alignment item | Completed implementation / validation | Separate follow-up |
| --- | --- | --- |
| GPU feedback and submission-first overlap | Implemented; Runner A/B matrix and all 12 Nsight captures validated | Extend to mixed arrivals and other dtypes; the current fixed-cohort speedup is workload-dependent |
| Native BF16 storage and computation | Implemented; BF16 weights, activations and KV with FP32 reductions/accumulation/logits | Numerical/memory smoke checks passed; broader quality/performance and quantization remain separate |
| Qwen CUDA Graph option | Implemented opt-in decode replay; eager/replay logits, ownership and release validated; matched SGLang comparison complete | Additional workload/GPU tuning is optional; W8 is Done |

BF16 is a lower-precision floating-point execution path. It is separate from the
INT8/INT4/FP8 or KV quantization experiment: loading BF16 weights into FP32 tensors
is not BF16 execution, and BF16 support must not mark quantization complete.

### Overlap: implementation and fixed-cohort performance validation complete

- Runner submits F(N) before waiting/committing/processing F(N-1), using one ordered
  compute stream. GPU token handles feed the next forward without a CPU-ID/H2D round trip.
- CausalModel::enqueue_append_batch handles stream checks, queued KV reservation
  and context restoration. KVContext stores ready_len plus at most two pending_ends;
  FIFO commit follows the matching completion, never submission alone.
- GpuTokenReadback provides one shared deferred D2H per output batch on an independent
  stream, with reusable pinned buffers. CPU token acceptance, EOS and text decoding
  still happen per token; there is no fixed 64/128-token CPU blackout or unbounded GPU queue.
- Qwen enables overlap by default; [the example](rust/engine/examples/qwen2.rs) exposes
  --disable-overlap for the serial baseline. EOS can leave one extra submitted step,
  which drains before cleanup. Gate tests cover handoff/lifetime behavior and regressions
  cover FIFO, mixed/reordered feedback, streaming and session continuation.
- Latest release regression evidence: 101 engine tests and 3 compile-fail doc tests
  passed. The explicit real BF16 B1/B2/B4 eager/Graph test separately checks 384 batch
  steps / 896 per-request predictions with exact logits/tokens and KV release. Earlier real-weight
  serial/overlap smoke runs separately matched the FP32 CPU reference and released KV.

[Runner benchmark](rust/engine/benches/qwen2_runner.rs) and
[comparison/Nsight analyzer](rust/engine/benches/qwen2_runner_compare.py) now measure
serial and overlap on identical cohorts. The local
[report](rust/profiling/qwen2/runner-overlap/RESULTS.md) preserves commands, native
samples, memory and profiler captures: three independent processes per mode/case,
batch 1/2/4, input 32/4096, 64 outputs. Short batch 2 improves about 8% by process
medians; other cases are small/noisy or approximately flat. Every overlap trace
completes the next submission before the previous D2H in 63/63 adjacent pairs;
serial is 0/63. CPU accept and D2H genuinely intersect subsequent GPU work.

Keep the measurement boundaries separate: [benches/qwen2.rs](rust/engine/benches/qwen2.rs)
retains its per-step CPU-readback baseline and now supports --gpu-feedback for
static model comparisons. That mode uses forward().await, keeps predictions on
GPU, checks final IDs against an untimed host-feedback control and reads final IDs
outside timers. It does not exercise Runner serving overlap. The official SGLang
static loop likewise synchronizes after each step; its serving scheduler is separate.

The BF16 static comparison is reproducible with:

```bash
/usr/bin/python3 rust/engine/benches/qwen2_sglang_compare.py --model-dir MODEL_DIR --include-rust-graph --include-sglang-graph
```

This runs eager against eager and Rust decode Graph against SGLang decode Graph;
B=1/2/4, input=32/4096, 64 outputs, two warmups, three measured samples and three
independent process repetitions. Engine order rotates and GPU jobs run sequentially.
Both use the same snapshot and 16640 physical KV token slots for this matrix.
Raw samples, frozen sources/binary, backend/capture logs and version/hardware metadata
are retained with the local [static comparison report](rust/profiling/qwen2/sglang-comparison/RESULTS.md).
The completed Runner A/B is not a SGLang serving-performance result.

W8 is Done: native BF16, GPU feedback/overlap, optional decode Graph, prefill
GQA/KV-tile reuse, finite M/N/K buckets, projection/FFN fusion, CTA swizzling,
causal K-loop/exp2/FTZ tuning and split-KV decode are implemented and validated.
Small multi-row QKV/down tiles now use Tensor Core-compatible shapes; QKV SASS
confirms `HMMA.16816.F32.BF16` where the earlier M=4 tile used SIMT. Isolated
B4/4K profiles show about 34% lower QKV GPU time and 15% lower down+merge time.
The final current-source benchmark tables are recorded under
[W8 benchmark results](#w8-final-current-source-benchmark-results); earlier
[FFN](rust/profiling/qwen2/decode-small-m-20261101/RESULTS.md),
[B4/4K decode](rust/profiling/qwen2/decode-b4-4k-20261101-110247/RESULTS.md) and
[prefill](rust/profiling/qwen2/bf16-eager-tuning/SUMMARY.md) experiments retain
historical baselines and one-change attribution, not replacement cells for the final matrix.

### Next work after W9

W9 is complete. Keep all recorded static and fixed-cohort comparisons as baselines;
they do not establish sustained-load serving throughput or generation quality.

The remaining spine follows execution ownership first: Qwen3.5-35B-A3B BF16
greedy text-only inference (W10), multi-GPU execution (W11), and homogeneous
BF16 PD handoff (W12). Then add official FP8 (W13), MTP speculative decoding (W14),
integrated load validation (W15), and local HTTP/SSE serving with Codex integration
(W16). Hierarchical state caching is an optional
follow-up driven by measured cache pressure and prefix-recomputation costs. This order
validates parallel execution and state handoff before adding precision or speculative
state transitions. W6/W9 mixed-arrival follow-ups feed W15, not separate projects.

W10–W12 require enough aggregate GPU memory for BF16 weights, state and workspace;
use rented sufficient-memory hardware. FP8 is not a prerequisite for these units,
and W13 does not promise the model will fit a 24 GiB GPU.

### Scope: complete mechanisms, one representative implementation

The goal is a complete text-generation inference path, not SGLang feature parity.
Keep Qwen2.5-0.5B as the regression/performance baseline; choose **one** modern
serving checkpoint and pin its revision. The chosen target is the BF16 text path of Qwen3.5-35B-A3B: hybrid DeltaNet/attention,
MoE and later its bundled MTP. The vision encoder is outside this track; this
selection is not a claim of implemented support.
Add architecture-specific operators only for that target. A draft checkpoint or an
adapter, if needed, is an auxiliary artifact rather than another model-support track.

| Mechanism | Main-track decision | Smallest complete scope |
| --- | --- | --- |
| Modern model and greedy generation | Required, W10 | Official Qwen3.5-35B-A3B BF16 checkpoint, text-only inference; its attention/recurrent state; greedy generation, EOS and reference checks |
| Random sampling | Optional TODO; deferred | GPU temperature/top-k/top-p and seeded categorical sampling; not required for W10 completion or TP/EP and PD work |
| True quantization | Required, W13 | Official Qwen3.5-35B-A3B-FP8; block-scaled weights, dynamic activation quantization, excluded high-precision modules and memory/quality/latency against BF16 |
| Parallel execution and routing | Required, W11/W12/W15 | Follow [the architecture contract](design/parallelism_routing.md); prove TP and external replica routing, plus PP/EP execution where required by the chosen model/placement |
| PD disaggregation | Required, W12 | Same model/dtype/layout/partition shape; whole-state transfer with completion, ownership and failure cleanup |
| Hierarchical KV/model-state caching | Optional | GPU/CPU residency, asynchronous write-back/reload, bounded capacity and safe eviction; a storage backend remains optional |
| Speculative decoding | Required, W14 | One draft/verify algorithm, accepted-prefix commit and rejected-state rollback; measure total draft/verify/transfer costs |
| LoRA serving | Optional | A single adapter can be merged into weights; runtime multi-adapter batches and adapter paging are a separate serving problem |
| Strata-style out-of-core weights/experts | Optional | Weight placement and CPU/GPU/SSD execution are separate from KV residency; pursue only if the chosen model must exceed available aggregate memory |
| Loaded serving correctness and performance | Required, W15 | Mixed arrivals, admission/backpressure, cancellation, cache/transfer pressure, TTFT/ITL and SLO goodput; reuse current benchmarks and metrics |
| Local HTTP/SSE API and Codex integration | Required, W16 | Minimal Responses API subset over localhost HTTP/SSE, model-specific tool-call adaptation and one real Codex tool loop; WebSocket and public hosting are outside acceptance |

These classifications are project scope choices. Their mechanisms differ:
[speculative sampling](https://arxiv.org/abs/2302.01318) verifies proposed tokens;
[LoRA](https://arxiv.org/abs/2106.09685) changes weights through a low-rank update.
[SGLang HiCache](https://lmsysorg.mintlify.app/docs/advanced_features/hicache_design)
extends KV caching into host memory and storage. By contrast,
[Strata's documented memory placement](https://github.com/Niko1221/Strata/blob/main/docs/DEEPSEEK41.md)
also places model experts across GPU/CPU and reads data from SSD. Implementing
hierarchical KV caching does not implement weight offload, or vice versa.

**Stop rule:** one validated implementation per required mechanism is sufficient.
Do not add model families, multiple quantization formats, every TP/PP/EP combination,
custom collectives, draft training, multiple transfer/storage backends, or a new
benchmark/observability platform. Long-context context parallelism, heterogeneous
PD layouts, chunked transfer overlap, multi-LoRA, multimodal input, structured
outputs and autoscaling stay outside the acceptance checklist unless a measured
requirement of the selected workload makes one necessary. Interfaces can retain
these capabilities without promising their implementation now.

### SGLang benchmark recipe and measurement boundary

Reference entry: installed SGLang **0.5.9**, sglang.bench_one_batch. Use our
[adapter](rust/engine/benches/sglang_qwen2.py), which replaces synthetic input
preparation and repeated sampling but leaves SGLang model kernels unchanged.
Version changes require rechecking the adapter; use the same HF snapshot/revision
as Rust. The matrix driver above is the preferred measured protocol; the following runs the SGLang adapter alone.

```bash
# Run from the repository root; replace with the same local checkpoint used by Rust.
MODEL_DIR=/absolute/path/to/Qwen2.5-0.5B-Instruct/snapshot
RESULT_DIR=rust/profiling/qwen2/sglang-comparison
mkdir -p "$RESULT_DIR"
CUDA_HOME=/usr/local/cuda HF_HUB_OFFLINE=1 ~/.venvs/py3.12/bin/python \
  rust/engine/benches/sglang_qwen2.py \
  --model-path "$MODEL_DIR" --dtype bfloat16 --mem-fraction-static 0.5 \
  --context-length 8192 --disable-cuda-graph \
  --batch-size 1 2 4 --input-len 32 4096 --output-len 64 \
  --comparison-warmup 2 --comparison-iterations 3 \
  --result-filename "$RESULT_DIR/sglang-bf16-eager.jsonl"
```

For a separate graph-enabled baseline, omit --disable-cuda-graph and use a different
result filename, such as sglang-bf16-graph.jsonl. Record the actual graph capture/
replay shapes and attention backend in addition to the requested setting. Result files
are appended; use a new filename/run directory for each independent experiment.

| Setting | SGLang adapter | Rust comparison requirement |
| --- | --- | --- |
| Inputs | Every request uses token ID 9707 repeated to input_len; batch 1/2/4, length 32/4096 | Same token IDs, batch sizes and cached-prefix state |
| Generation | Greedy temperature=0; one prefill plus output_len-1 decode steps; fixed loop without EOS early exit | Equal number of forwards and actual outputs; output_len=64 matches decode_steps=63 |
| Cache/warmup | Fresh Req objects and cleared request/KV allocation state per run; weights and runtime caches stay warm | Fresh request KV for every warmup/measured sample; keep weights/workspaces warm |
| Samples | Two adapter warmups and three measured runs per configuration; upstream also has a first-case warmup | Separate warmup and measurement; repeat at least three independent process runs |
| Precision/graphs | BF16; explicit eager baseline, then a separate graph-enabled run | Native BF16 required for matched-dtype claims; graph modes must match |
| Scope | One fixed batch through ModelRunner, no HTTP, request queue or text decode | Compare to a model-level path first; serving latency is a separate experiment |

**What the upstream timer measures:** latency_test_run_once clears both
req_to_token_pool and token_to_kv_pool_allocator. Prefill and every decode step
use device synchronization around a host perf_counter interval. The measured wall
time includes CPU step preparation/submission and GPU completion; it is not pure
CUDA-event kernel time. The latency loop passes sampled IDs directly on GPU:

```python
next_token_ids, _, batch = extend(reqs, model_runner)
# decode() assigns batch.output_ids = next_token_ids before preparing the next step.
next_token_ids, _ = decode(next_token_ids, batch, model_runner)
```

extend() constructs ScheduleBatch with **enable_overlap=False**, and the latency
loop synchronizes after each step. Consequently this benchmark does not exercise
SGLang's serving overlap scheduler, continuous arrivals, cancellation or text D2H/
decoding. It cannot establish whether our Runner overlap matches SGLang serving.
For a later serving A/B, compare the resolved default overlap configuration against
--disable-overlap-schedule, keeping graph/dtype/workload settings identical and
checking the actual timeline; do not substitute this static benchmark for that test.
Keep two experiments distinct: model-step timing with GPU-resident sampled IDs,
and an independent Runner/server serial-vs-overlap test with matching delivery policy.
The direct Rust benchmark defaults to pinned D2H per step. The comparison driver
explicitly selects --gpu-feedback to exclude per-step D2H in its static model timings.

**Results to retain:** adapter output includes version/dtype/graph settings, batch/
input/output lengths, warmup/iteration counts and raw samples. prefill_mean_seconds
is the mean prefill latency; decode_median_seconds is the median of per-run median
decode latencies. output_len=1 has no decode and reports null. Upstream decode
throughput is batch_size / median_decode_latency; overall_throughput uses
(input_len + output_len) * batch_size / total_latency, counting input and output
tokens together. Compare that only with the same definition; Runner output tokens/s
and request/first-text latency are separate metrics. Preserve raw JSONL and launch
settings under rust/profiling/qwen2/sglang-comparison; disable profiling/tracing for
latency samples and capture a separate diagnostic run when needed.

### Completed kernel groundwork

Packed Qwen profiling is recorded in the local
[packed report](rust/profiling/qwen2/packed-nsys/RESULTS.md). The initial
[attention tiling](rust/profiling/qwen2/attention-tiling/RESULTS.md) diagnostic reduced
B1/4K prefill from 32.86 s to 5.78 s and decode from 45.19 ms to 17.28 ms/step.
Subsequent [batch tuning](rust/profiling/qwen2/batch-tuning/RESULTS.md) covers
32/4096-token inputs at batch 1/2/4: linear uses 16x64 tiles for at least 16 packed
rows and 4x32 otherwise; SM120 occupancy targets are 2 for linear and 4 for attention.
These historical FP32 kernel comparisons do not establish an overlap or SGLang speedup.

Unit labels describe implementation/learning milestones. W4 establishes Graph
foundations; W8 extends them to Qwen and groups real-model kernel optimization; BF16 alignment is prioritized before W9 prefix caching. Modern model architectures
follow in W10; one speculative-decoding implementation is planned in W14.

## 1. 目标、投入与学习边界

**Goal: learn inference mechanisms by extending one working engine: start with the smallest MLP, validate execution and state-management techniques on that model, then support Qwen2.5-0.5B-Instruct. Each phase leaves a reproducible baseline; production completeness and performance records are not required.**

已有基础：Rust / 系统性能优化经验；熟悉推理主链路；已有 [llm-inference-calculator](https://github.com/pochenai/llm-inference-calculator)，理解 roofline、显存容量、KV 和并行布局等静态成本模型。因此不从 Transformer 入门课程重新开始。

- 时间：**16 implementation/learning units, including the completed W1–W9; plan roughly 20–30 hours per unit, not a fixed completion date.** W7 BF16 is complete; W13 official FP8 execution remains planned. Units can span multiple weeks; hardware experiments are scheduled only when their prerequisites are ready.
- Hardware: use the existing single-GPU environment for the toy engine and initial Qwen2.5-0.5B-Instruct validation. Rent a larger GPU only for a specific experiment; W11/W12/W15 use the smallest GPU allocation that can demonstrate the selected topology; the 35B target may need more memory than the existing two-card experiment provides. Record memory capacity and topology for comparisons.
- 深度：每类抓住 2–4 个核心概念，完成一个代表性实验。能解释、能定位源码、能复现现象，即可进入下一类。
- 产出：每周一个轻量实验产物和一页结论。博客、公开代码、issue / PR 都可由它们自然产生，**不要求每周发布，也不要求发现创新点**。
- 选题：使用现有项目时记录问题，学完一轮后再讨论是否值得做开源项目。

### 学明白的统一标准

对每项核心技术，能不看资料回答四个问题：

1. 它解决什么问题？什么 workload 下问题最明显？
2. 它改变了计算量、数据流量、容量、调度或通信中的哪一项？
3. 它引入什么成本，什么时候可能没有收益或变慢？
4. 它在现有引擎的什么位置，如何设计实验验证？

通过当周验收后，把进一步优化记到兴趣清单，避免一个 kernel 或框架细节占据数周。

## 2. 整个技术栈地图

```mermaid
flowchart TD
    A[模型包：权重、config、tokenizer、量化元数据] --> B[加载：分片、布局转换、设备传输、warmup]
    C[请求：模板、tokenization、长度与采样参数] --> D[服务：路由、队列、准入、取消、流式输出]
    D --> E[调度：continuous batching、chunked prefill、抢占]
    E <--> F[状态：KV-cache indirection、prefix cache、回收与分层]
    B --> G[执行器：模型 forward、buffers、异步执行]
    E --> G
    G <--> H[执行优化：融合、workspace、CUDA Graph]
    G --> I[算子：GEMM/GEMV、Attention、Norm、RoPE、Sampling]
    I --> J[GPU：SM、Tensor Core、寄存器、共享内存、L2、HBM]
    E <--> K[W14: speculative decoding / draft, verify, state rollback]
    G <--> L[多卡：TP、PP、DP、EP、通信与重叠]
    F <--> M[分布式状态：KV 传输、CPU/NVMe、PD 分离]
    D <--> M
    N[贯穿全栈：正确性、质量、profiling、延迟、goodput] -.-> D
    N -.-> G
    N -.-> J
```

The first eight units follow the current implementation sequence. Unit labels
represent learning units rather than calendar weeks; historical commits retain
their original labels.
Profiling and correctness checks apply throughout rather than occupying a separate
prerequisite week.

### Foundations: a working single-GPU inference engine (W1–W9)

| Unit | Main change | Evidence / acceptance |
| --- | --- | --- |
| W1 | Model loader: formats, Safetensors, config/tokenizer, host/device storage | Load and round-trip deterministic model weights |
| W2 | Scheduler/Runner framework + minimal MLP; GEMM/ReLU kernels | Concurrent requests, request IDs, channel lifecycle, CPU/GPU agreement |
| W3 | KVPool/KVContext + KV-cache indirection; attention and KV-write kernels | Session continuation, cache addressing, typed views, fused writes, release |
| W4 | CUDA Graph foundations and reusable execution buffers (SimpleMLP) | Pooled replay, dynamic inputs and mapped output; Qwen extension belongs to W8 |
| W5 | Qwen2.5-0.5B-Instruct baseline — Done | Reference logits/tokens, sessions/streaming, scratch reuse, metrics and benchmark |
| W6 | Continuous batching, chunked prefill and submission-first overlap | Implemented; fixed-cohort Runner A/B and Nsight complete; mixed-arrival evaluation pending |
| W7 | Native BF16 Qwen and mixed-precision execution — Done | BF16 storage/compute and reference checks complete; real quantization moves to W13 |
| W8 | Qwen kernel and execution optimization, beginning at 52f19b0 — Done | Prefill/decode tuning, HMMA-compatible QKV/down tiles, optional decode Graph, full matched eager/Graph SGLang matrix and separate Nsight/SASS validation |
| W9 | Radix prefix caching, sharing/reclamation, and cache-aware routing — Done | Exact prefix reuse, shared KV ownership, LRU eviction and local routing implemented; fixed-cohort cold/warm SGLang comparison complete; sustained-arrival and routing evaluation pending |

### Advanced: modern models and distributed inference (W10–W16)

Develop each mechanism with small tensors or reduced configurations first, then
validate real checkpoint correctness, memory and performance on suitable rented
GPUs. Multi-GPU and PD experiments require the corresponding GPU allocation.

| Unit | Main change | Evidence / acceptance |
| --- | --- | --- |
| W10 | Qwen3.5-35B-A3B BF16 text engine and single-GPU Runner | Done; random sampling is an optional TODO outside acceptance |
| W11 | Execution domains, model parallelism and replica routing | Done; TP/attention-TP/EP Runner integration, physical 2-GPU NCCL (including 35B BF16), 4-size NCCL bandwidth, and TP=2 vs 2-replica controls validated |
| W12 | PD disaggregation and whole-state handoff | Done; direct shard copy plan, pre-registered `HostStagingPool`, GPUDirect-ready `TransferBackend` + Mooncake TCP, Runner P/D roles, failure/disconnect tests, and physical 2-GPU 1P1D vs colocated controls validated |
| W13 | Official Qwen3.5-35B-A3B-FP8 execution | Done; block-scaled `u8` FP8 storage (33.26 GiB single-GPU / 18.50 GiB/GPU TP=2 EP=2), dynamic `1x128` act quant, MTP contract, CUDA Graph, PyTorch 2.8 FP8 (`cos=0.9990`) & W10 BF16 parity validated; decode GEMV follow-up 3.1× (`8.5 ms/tok` single-GPU Graph, [w13.md §6](rust/docs/w13.md)) |
| W14 | Speculative decoding | Done; built-in 1-layer Qwen3.5 MTP (`K=3` default aligned with SGLang NEXTN), non-destructive GDN intermediate snapshots + O(1) KV rollback, corrected rejection sampling tests; 1.57×–1.72× code / 1.57× prose / honest low-accept `0.85×` at `K=4` / `B=4` `2.05×` on RTX 6000D ([w14.md](rust/docs/w14.md)) |
| W15 | End-to-end load validation and integrated acceptance | Done; mixed arrivals, resource cleanup, routing/SLO evaluation, small ablations and one reproducible report ([w15.md](rust/docs/w15.md)) |
| W16 | Local HTTP/SSE API and Codex integration | Done; `rust/server` Responses subset over the unchanged engine, streaming XML tool calls, disconnect cancellation with zero-leak cleanup, and two real codex-cli 0.177.3 read/edit/test tool loops on localhost ([w16.md](rust/docs/w16.md)) |

Current checkpoint: the Qwen FP32/BF16 engine supports packed ragged batches,
continuous batching, chunked prefill, submission-first overlap and optional decode
Graph replay. W8 kernel/execution optimization and matched static comparison are
complete. W9 local prefix sharing and LRU eviction are implemented; mixed-owner
serving evaluation, true
quantization and held-out quality remain separate. See the [engine guide](rust/engine/README.md)
for commands and metric contracts.

多模态编码器、LoRA 服务、structured output、弹性伸缩在扩展表中了解位置；本轮主线覆盖文本自回归 LLM inference，不要求深入所有相邻工作负载。

## 3. 固定学习与实验方式

### 3.1 One implementation spine

- Main implementation: `rust/engine`, using Rust, cuTile, and cuda-async. Keep shared Scheduler/Runner/KV contracts; use Qwen for subsequent performance, scheduling, prefix reuse and quantization experiments.
- Main model progression: deterministic MLP -> MLP with causal attention/KV -> [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) baseline -> one pinned modern Qwen target. Keep earlier models as regression fixtures; do not add further model families to complete the roadmap.
- References: use the local SGLang and vLLM source trees for focused interface/control-flow comparisons. Their production architecture is a reference, not a requirement to reproduce every subsystem.
- Python/PyTorch or Transformers provide independent numerical references and evaluation. Triton/CUDA kernels are optional comparison baselines. Mojo/MAX and torch.compile remain optional follow-up references rather than parallel required implementations.
- Preserve public request/session semantics while changing model/backends. Scheduler handles ingress/routing; Runner owns local session state and execution resources. Add an abstraction when the next concrete implementation requires it.
- Add profiling with each performance experiment: warmup, explicit synchronization/completion boundaries, CUDA events, host submission time, and Nsight Systems/Compute as needed. Keep capture/JIT/initialization separate from steady state.
- Pin source/model revisions and record hardware, dtype, shapes, cache state, and sampling settings. Read only the documentation and source required for the current phase.

### 3.2 每周时间预算

| 工作 | 20 小时版本 | 30 小时版本 |
|---|---:|---:|
| 读资料与源码 | 5h | 7h |
| 跑实验 / 写简单代码 | 10h | 16h |
| 解释结果、整理图表与周记 | 3h | 4h |
| 回答验收问题、记录疑问 | 2h | 3h |

30 小时版本增加重复验证和一个选做项，不增加一整条学习支线。环境排障连续超过约 4 小时，应先尝试官方固定版本示例，或把学习实验缩小；把未完成项如实记录，不能把“读过”算成“跑通”。

### 3.3 每周最低产出

- **一个证据产物**：脚本 / notebook / 运行配置 / 小 patch / 明确标注假设的模拟器，至少选一种。
- **一页结论**：问题、实验设置、结果图或表、原因解释、限制、剩余问题。
- **完成当周验收**：能解释核心机制；需要实测的项目应有原始结果。

“开源项目产出”也可以是使用现有项目的复现配置、源码阅读图或小修复，不等于新建产品仓库。公开博客和 PR 都是可选发布形式；每周的必交项是学习证据。

## 4. Implementation phases and acceptance criteria

```text
model loader
  -> Scheduler / Runner + minimal MLP (GEMM, ReLU)
  -> KVPool / KVContext + token-slot indirection + attention / cache writes
  -> CUDA Graph on SimpleMLP
  -> Qwen2.5-0.5B-Instruct + shared causal steps / Runner streaming
  -> scratch reuse + metrics / benchmarks
  -> profile and optimize Qwen + packed batch execution
  -> continuous batching / chunked prefill / submission-first overlap (implemented)
  -> Runner overlap measurement (validated) -> native BF16 (implemented)
  -> W8: Qwen kernel/split-KV optimization + optional decode CUDA Graph
  -> matched eager/Graph SGLang performance comparison
  -> radix prefix reuse + cache-aware routing; separate quantization follow-up
  -> W10: Qwen3.5-35B-A3B BF16 greedy text-only inference
  -> W11: model parallelism + replica routing -> W12: BF16 PD handoff
  -> W13: official FP8 -> W14: MTP speculative decoding
  -> W15: load validation + integrated report
  -> W16: local HTTP/SSE Responses API -> Codex provider/tool-loop validation
```

### Phase A: establish the smallest working engine (W1–W3)

#### W1: model loader and storage lifecycle

**Focus**

- Model package boundaries: tensor names/shapes/dtypes, config, tokenizer, and optional generation settings.
- Safetensors, mmap ownership, authoritative shard indexes, host/device loading, and dtype conversion. Loader dtype support does not imply kernel dtype support.
- Retain the earlier format experiments as evidence; use the engine's deterministic tiny weights for execution checks.

**References**

1. [Safetensors documentation](https://huggingface.co/docs/safetensors/index).
2. Local [engine loader](rust/engine/src/runner/loader.rs) and [format experiment](d1_model_formats/README.md).

**Acceptance**

- [ ] Verify single-file/sharded loading, tensor metadata, round-trip serialization, and ownership lifetimes.
- [ ] Compare loaded values against fixtures and report file/storage/device byte counts separately.
- [ ] Missing model directories and existing invalid model directories have distinct behavior; never silently replace invalid checkpoints.

#### W2: Scheduler/Runner framework and the minimal MLP

**Focus**

- Request admission -> candidate batching -> Runner -> Model -> per-request response; independent component construction and shutdown.
- RequestId per invocation, SessionId across invocations, concurrent `&self` APIs, cancellation, and error boundaries.
- Implement the smallest embedding/MLP path with GEMM/GEMV and ReLU; understand tiles, padding, stream submission, and completion.
- Keep CPU weights/references deterministic. Understand allocator and buffer ownership before adding more model operators.

**References**

1. [Engine interfaces and lifecycle](design/spec.md), [engine implementation](rust/engine/README.md), local SGLang Scheduler/ModelRunner, and local vLLM interfaces.
2. [cuTile tutorials](rust/cutile-tutorials) and [Triton matrix multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) for operator comparisons.
3. [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) and [Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html) when interpreting a concrete trace/kernel.

**Acceptance**

- [ ] CPU/GPU MLP outputs agree for individual and ragged batches, including padding.
- [ ] Concurrent callers receive their own results/errors; IDs, cancellation, and shutdown behave as specified.
- [ ] Explain DeviceOp construction, GPU submission, Tensor handles, stream ordering, and execution completion using one actual call chain.

#### W3: KV architecture, indirection, and attention on the toy model

**Focus**

- KVPool owns physical storage/allocation; KVContext owns ready/pending progress; Runner owns sessions. Logical `(context_row, token_position)` maps through slot_table to physical KV storage.
- Incremental token-slot allocation, typed ReadView/WriteView, in-flight leases, initialization/append/read/write/release, and per-layer cache indexing.
- Add Q/K/V projection, causal attention with online softmax, residual, and KV writes to the MLP. Fuse K/V addressing/writes into projection while retaining the standalone store baseline.
- Token slots and multi-token pages are alternative allocation granularities. The current token-slot implementation already validates non-contiguous KV access; a separate PagedKVPool is optional.

**References**

1. [Current KV contracts](design/spec.md), local SGLang [ReqToTokenPool](../sglang/python/sglang/srt/mem_cache/memory_pool.py) and token/page allocators.
2. [PagedAttention paper](https://arxiv.org/abs/2309.06180) for indirection, sharing, and allocation tradeoffs; [SGLang backend matrix](https://docs.sglang.io/docs/advanced_features/attention_backend) for compatible layouts.
3. [Triton fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) and [Flash-Decoding](https://pytorch.org/blog/flash-decoding/) for numerical/parallelism references; production-grade kernel tuning is optional.

**Acceptance**

- [ ] Full prefill, chunked appends, and one-token appends match an independent CPU reference; actual K/V entries match projected values.
- [ ] Different sessions remain isolated; nonzero append positions, fragmented slots, and padding do not overwrite another context.
- [ ] Read/write view misuse fails to compile; dynamic bounds and missing pending state fail at runtime. Release waits for in-flight GPU resource ownership.
- [ ] Report pool allocation/mapping bytes and free/assigned capacity. Prefix sharing and radix indexing remain W9 work.

### Phase B: real-model baseline and execution improvements (W4–W9)

#### W4: CUDA Graph and reusable execution buffers

Status: Done for SimpleMLP; Qwen supports eager and optional decode Graph execution
completed in W8. See [engine execution notes](rust/engine/README.md),
[graph implementation](rust/engine/src/runner/model/simple_mlp/graph.rs), and the
local [profiling results](rust/profiling/simple_mlp_attn/RESULTS.md). Recent source
milestones include `24a6ce6` (pooled scoped capture) and `60dd84a` (mapped output).

**Focus**

- Separate per-call CPU preparation/KV allocation, graph-replayable GPU computation, and result readback/commit.
- Preallocate tokens, metadata, activations, and output workspace. Keep addresses stable; update per-request contents without recapture.
- Initialize GEMM/GEMV accumulators independently of previous workspace contents. Keep synchronous host readback outside capture.
- Manage pool/weight/workspace lifetime separately from each replay's session leases. Order metadata updates and replay on the same execution stream.
- Current replay is cached by exact packed geometry, KV backing storage, and weight identity. Warmup/capture are separate from steady state; fixed buckets and padding policy can be added with W6 scheduling.

**References**

1. [CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html).
2. Local [cuTile graph example](rust/cutile-tutorials/examples/cuda_graphs.rs), cuda-async 0.4.0 graph implementation, and [vLLM graph design](https://docs.vllm.ai/en/latest/design/cuda_graphs/).

**Completed baseline and evidence**

- [x] Pooled graph instances own fixed input/scratch buffers and mapped host output; concurrent executions use separate instances.
- [x] Replay accepts changed tokens, context rows, slots, and history positions through the uploaded payload; graph tests cover eager agreement, padding, reuse, and lifetime boundaries.
- [x] Per-batch allocation/clearing and separate scalar DtoH commands are removed from the retained graph path. CPU reservation/upload and per-request KV leases remain outside capture.
- [x] Local profiling records startup versus steady state and short/long workloads. The selected implementation bounds inline completion polling at 2 ms and falls back to DeviceFuture completion.

Performance conclusions distinguish graph replay from workspace, upload, mapped
output, and completion-policy changes. Eager and the final graph path have different
host transfer/completion behavior, so their whole-path latency difference must not
be reported as an isolated graph-launch speedup. W8 adds Qwen fixed-buffer replay
with dynamic metadata; larger mixed-arrival evaluation remains separate W6 work.

#### W5: Qwen2.5-0.5B-Instruct baseline

Status: Done. The FP32 numerical/lifecycle baseline is implemented. The real
checkpoint uses the shared CausalModel/Runner path. Reusable scratch removes
per-layer temporary accumulation and redundant zero fills. Scheduler observers
report request/first-text timing and actual generated tokens; model counters and
histograms and pool gauges handle concurrent observations without attributing
shared totals to one batch. Packed GPU batches support ragged prefill and decode;
Qwen graph replay is complete in W8; prefix sharing and quantized execution remain separate follow-ups.

**Focus**

- Treat real-model support as architecture integration: config-driven dimensions, repeated decoder layers, GQA, normalization, positions, vocabulary logits, and tokenizer/chat-template/stopping semantics.
- Add the operators missing from the toy model: RMSNorm, RoPE, Q/K/V projection biases, attention output projection, gated SiLU/SwiGLU MLP, final normalization, and tied embedding/LM-head handling as defined by the checkpoint.
- Use the actual config/checkpoint as the authority. The published model has 24 layers and 14 query heads / 2 KV heads; do not generalize the toy model's single head or 16-wide vectors.
- Bring up a supported floating-point compute path first, then enable earlier graph/cache/scheduling and quantization features one at a time. Loading BF16 weights alone does not prove BF16 kernel support.
- Keep the toy model as the fast architecture/lifecycle fixture. Fix interface assumptions exposed by a real model instead of duplicating the whole serving stack.

**References**

1. Official [model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [config](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json), tokenizer, and generation settings; pin a revision.
2. The pinned Transformers Qwen2 implementation for independent logits/token references, and local SGLang/vLLM Qwen2 model implementations for execution organization.

**Acceptance**

- [x] Load the real checkpoint and compare final logits/greedy token IDs with an independent Transformers FP32 reference.
- [x] Full/chunked prefill logits, cached decode, reference token IDs, session continuation and KV release are validated.
- [x] Qwen-only benchmark covers fresh-KV warmup/samples, prefill/decode timings, scratch ownership and CUDA-pool peaks; no serving throughput claim is implied.

**Follow-up work (outside W5 acceptance)**

- [x] Profile the release packed GPU path for short/long prefill and decode at batch sizes 1 and 4; separate wall time, kernel time, host submission and readback.
- [x] Add KV-block attention, compare block sizes/occupancy targets, and validate ragged/causal/cache behavior against CPU and real-model references.
- [x] Compare prefill linear tiles and attention occupancy at batch sizes 1, 2 and 4; retain measured improvements with CPU/checkpoint regressions and unchanged workspace capacity.
- [x] Improve long-context decode parallelism against the recorded release baseline.
  W8 shares the prefill GQA/MMA tile with long BF16 decode and merges bounded
  split-KV states; short histories and FP32 retain scalar paths. Continue inspecting
  compiler-generated warp mapping and reductions: source-level tiles do not establish
  FlashInfer's explicit `NUM_WARPS_KV` layout. Keep intra-CTA warp partitioning
  distinct from cross-CTA splitting, and measure each change separately.
- [x] Port optional Qwen CUDA Graph as the comparison-alignment follow-up in W8;
  W6 already supports changing membership and chunked prefill using the packed executor.

#### W6: step-level generation, continuous batching, and chunked prefill

Status: minimal continuous batching, token-budgeted chunked prefill and submission-first
overlap implemented; fixed-cohort Runner serial/overlap measurements and Nsight are
complete, while mixed-arrival workload evaluation remains open.
Runner admits requests at forward boundaries, dynamically changes packed batch membership,
protects active requests' future KV budget, and rejects accidental same-session overlap
under the client-serialized session contract.
Runner's internal MixedChunkPolicy reserves decode tokens and fills the remaining
budget with prefill chunks. It returns borrowed ScheduledRequest entries through
BatchPolicy::plan; intermediate prefill chunks commit KV without
emitting or counting their discarded prediction. The default budget is 512 input
tokens per forward and is configurable through RunnerBuilder. The existing model
API computes an unused LM head on intermediate chunks; measure before separating it.

**Focus**

- Reuse packed Qwen through the completed next_tokens path for serial execution and
  enqueue_forward_and_return_completion for overlap; keep Runner greedy/EOS/length
  handling, per-request errors and completion-before-KV-commit.
- Move from batching whole requests to scheduling model steps: waiting/running requests, token budgets, arrivals, completions, cancellation, and local KV admission.
- Interleave chunked prefill with decode. Maintain the invariant between accepted tokens, computed KV, and any last generated token whose KV is not computed yet.
- Keep Runner lifecycle independent from the ingress Scheduler. Place execution-batch decisions where local KV/workspace capacity is known.

**References**

1. Local SGLang scheduling paths, [vLLM architecture](https://docs.vllm.ai/en/latest/design/arch_overview/), and [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm).
2. [Sarathi-Serve](https://arxiv.org/abs/2403.02310) for chunked-prefill scheduling and latency/throughput tradeoffs.
3. Reuse [inference-perf](https://github.com/kubernetes-sigs/inference-perf) or a bounded synthetic arrival trace as appropriate; no separate benchmark framework is required.

**Acceptance**

- [x] Runner token stepping, EOS/length stopping, session continuation, streaming and independent request completion are covered by regressions.
- [x] Packed and serial Qwen execution agree for ragged prefill, different cached-prefix lengths and decode.
- [x] Dynamic arrivals and session continuations agree with serial generation; existing packed Qwen numerical checks remain required.
- [x] New requests join ongoing decodes, completed requests release resources independently, and shutdown cancellation releases active/pending work. Per-request cancellation remains deferred.
- [x] One-round lookahead, GPU feedback, FIFO KV commits and safe extra-step draining
  are covered by submission/lifetime and Runner regressions.
- [x] Runner serial vs overlap measured under identical fixed-cohort settings;
  36 native processes and 12 Nsight captures validate output, release and ordering.
  Speedup depends on the workload; mixed arrivals are not covered by this result.
- [ ] Compare at least two prefill budgets on the same mixed long/short workload; report request/first-text latency, per-step latency and throughput. Add an explicit Runner-start event before claiming exact queue time.
- [ ] Extend Graph bucket/dynamic-metadata validation to a measured mixed-arrival workload; W8 already covers eager/replay equality and resource-lifetime regressions.

#### W7: native BF16 Qwen and mixed-precision execution

Status: Done. BF16 weight/activation/KV storage and cuTile computation are implemented;
reductions/accumulation/logits retain the documented FP32 paths. Loader dtype support,
typed Qwen kernels and NaiveKVPool are reused. True quantization is the separate W13
milestone; BF16 completion does not satisfy it.

**Acceptance**

- [x] Validate native BF16 prefill/decode against Transformers BF16/CUDA SDPA;
  English/Chinese fixture text, ragged/cached/chunked KV and serial/overlap checks pass.
  At batch 4 / 4096 input tokens, scratch is about 638 MiB vs 1274 MiB in FP32.
  See the local [BF16 validation report](rust/profiling/qwen2/bf16/RESULTS.md) for
  errors, memory and short latency samples; held-out generation quality remains unmeasured.

#### W8: Qwen kernel and execution optimization

Status: Done (2026-11-01). Kernel/execution optimizations, optional decode Graph,
current-source prefill/decode comparison with SGLang and independent correctness /
Nsight / SASS validation are complete. Completion does not require every shape to
outperform SGLang or establish serving throughput / quality equivalence.
This unit starts at `52f19b0d734c1526a3e5be9ee23df6d00f152829`.

**Focus**

- Reuse prefill KV tiles across query rows and GQA heads with BF16 MMA/FP32 accumulation.
  This is within-kernel reuse; cross-request prefix caching remains W9.
- Use finite shape buckets for linear/pointwise tiles and CTA swizzling. Preserve
  guarded single-row decode/FP32 fallbacks; retain changes based on isolated correctness and timing.
- Fuse projection bias and FFN epilogues, specialize causal K loops, and evaluate
  query ordering, early V loads, FMA and exp2/FTZ with explicit numerical contracts.
- Split long decode histories across CTAs, then stably merge FP32 partial states.
  Fixed split buckets1/2/4/8/16 and bounded per-forward scratch support Graph replay.
- Offer opt-in decode CUDA Graphs through Qwen/Scheduler/Runner and benchmark CLIs.
  Fixed GPU/pinned input buffers carry dynamic row/position/token-address metadata.
  Reuse the eager Transformer stages; never capture request/session leases.
- Select multi-row BF16 projection tiles through finite M/N/K buckets: packed QKV
  and FFN expansion/compression use `[16,32,64]` where selected, while single-row decode, FP32,
  square O and vocabulary fallbacks remain separate. Confirm HMMA in generated SASS;
  source-level `mma` alone does not establish Tensor Core execution.
- Separate capture/warmup cost, native latency, GPU kernel attribution, graph cache
  residency and KV release. Compare eager/eager and Graph/Graph on identical settings.

**References**

1. [NVIDIA cuTile flash-attention tuning](https://developer.nvidia.com/blog/tuning-flash-attention-for-peak-performance-in-nvidia-cuda-tile/).
2. [NVIDIA TileGym split-KV decode](https://github.com/NVIDIA/TileGym/blob/main/src/tilegym/ops/cutile/flash_decode.py) and stable split reduction.
3. [NVIDIA cuTile matrix multiply](https://developer.nvidia.com/blog/how-to-write-high-performance-matrix-multiply-in-nvidia-cuda-tile/) for CTA rasterization/swizzling.
4. Existing SimpleMLP Graph implementation and the installed cuda-async capture/replay APIs.
5. [NVIDIA HMMA/BF16 Tensor Core operations](https://docs.nvidia.com/cuda/archive/12.4.0/ampere-tuning-guide/index.html#improved-tensor-core-operations).
6. SGLang v0.5.9 [Qwen2 projections](https://github.com/sgl-project/sglang/blob/v0.5.9/python/sglang/srt/models/qwen2.py) and [unquantized F.linear delegation](https://github.com/sgl-project/sglang/blob/v0.5.9/python/sglang/srt/layers/quantization/unquant.py#L132-L152); actual kernels are verified by NCU/SASS.

**Acceptance**

- [x] Independent all-query/head CPU attention oracles, partial-tile/sentinel checks,
  cached/ragged/fragmented KV and native BF16 execution pass without relaxed tolerances.
- [x] Three-process BF16 4K prefill/decode experiments at B1/B2/B4; preserve raw
  commands, source/binary hashes and separate Nsight captures under local profiling.
- [x] Optional Graph matches eager logits/tokens on identical real BF16 histories;
  Gate tests cover in-flight instance ownership, and session release restores KV capacity.
- [x] Complete the full current-source eager/eager and Graph/Graph prefill/decode
  matrix at B1/B2/B4 and 32/4096 inputs; preserve source/binary hashes, exact commands,
  raw samples and independent-process variation. See the final tables below.
- [x] Reuse GQA/MMA for long decode, pack QKV, split skinny down projection K and
  select HMMA-compatible small-M tiles. Isolated profiles and native comparisons
  distinguish individual GPU-role improvements from combined decode wall time.
- [x] Verify warmed Graph reuse, 63 replays/cohort, current 389 nodes/long-history
  replay (365 for short history), final readback and independent KV release.

##### W8 final current-source benchmark results

Measured 2026-11-01 from one frozen working-tree source/binary snapshot containing
all retained W8 optimizations, including QKV/down HMMA-compatible tile selection.
This frozen matrix predates the later Runner runtime/argmax follow-up; it has not
been rerun with that code. See the latest-available comparison below for coverage.
This matrix supersedes earlier baseline/targeted timing cells; it does not merge
measurements from different revisions. The local [full report](rust/profiling/qwen2/w8-final-20261101-114737/matrix/RESULTS.md)
retains commands, source/binary hashes, raw samples, total latency/TPS, allocator
peaks and per-process variation; `validation.json` checks all 216 measured samples.

- Model: Qwen2.5-0.5B-Instruct, snapshot `7ae557604adf67be50417f59c2c2f167def9a775`.
- RTX 5060 Ti 8 GiB, SGLang 0.5.9, PyTorch 2.9.1, FlashInfer 0.6.3; Rust uses
  optimized `cargo bench`/release code and warmed cuTile JIT. Native BF16 storage,
  with FP32 reductions/accumulation/logits on the Rust path.
- Initial inputs 32/4096 repeated token IDs (9707) per request, B1/B2/B4, fixed
  64 outputs without EOS early exit: one prefill and 63 decode forwards. History
  grows during decode; request KV is fresh for every sample.
- 16640 physical KV slots, two warmups, three measured samples/process and three
  independent processes per case/mode. Rotate engine order; run GPU jobs serially.
- Eager/eager and Graph/Graph are separate comparisons. Graph enables decode replay;
  prefill remains eager in both engines. Predictions stay on GPU; final Rust readback
  and text decoding are outside timers. Static-model timers include CPU submission
  and GPU completion, without serving queues, HTTP or Runner serving overlap.
- No profiler during native timing; GPU clocks are unlocked. Prefill is the median
  of process sample means; decode is median(process median(sample median(step))).

**Prefill latency (ms)**

| Initial tokens/request | Batch | Rust eager | SGLang eager | Rust CUDA Graph | SGLang CUDA Graph |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1 | 5.47 (↓37.3%) | 8.72 | 6.41 (↓38.6%) | 10.44 |
| 32 | 2 | 6.14 (↓33.8%) | 9.28 | 6.05 (↓34.2%) | 9.20 |
| 32 | 4 | 7.42 (↓18.0%) | 9.05 | 7.40 (↓27.1%) | 10.15 |
| 4096 | 1 | 90.93 (↓4.8%) | 95.56 | 90.35 (↓9.1%) | 99.43 |
| 4096 | 2 | 175.92 (↓5.1%) | 185.42 | 173.46 (↓7.1%) | 186.69 |
| 4096 | 4 | 344.80 (↓8.8%) | 377.92 | 343.11 (↓8.4%) | 374.49 |

**Decode latency (ms/step)**

| Initial tokens/request | Batch | Rust eager | SGLang eager | Rust CUDA Graph | SGLang CUDA Graph |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1 | 5.383 (↓24.0%) | 7.080 | 3.874 (↓7.5%) | 4.186 |
| 32 | 2 | 5.227 (↓34.0%) | 7.914 | 3.466 (↓7.3%) | 3.737 |
| 32 | 4 | 5.452 (↓30.4%) | 7.831 | 3.581 (↓2.4%) | 3.668 |
| 4096 | 1 | 5.665 (↓22.0%) | 7.266 | 4.151 (↓4.2%) | 4.335 |
| 4096 | 2 | 5.528 (↓30.3%) | 7.934 | 3.799 (↓7.7%) | 4.116 |
| 4096 | 4 | 5.563 (↓32.6%) | 8.253 | 4.221 (↓1.8%) | 4.297 |


Rust parentheses show latency reduction versus SGLang in the same execution mode:
`(SGLang - Rust) / SGLang × 100%`, calculated from displayed values.

Graph-enabled columns still time eager prefill; they belong to separately measured
Graph-enabled execution cohorts and are not a prefill Graph speedup claim.

Earlier one-change evidence remains separate: multi-query/GQA prefill MMA, CTA
swizzling, exp2/FTZ and fused FFN experiments; then small-M FFN tuning; finally
QKV/down tiles with about 34% / 15% lower isolated GPU-role time. The targeted
six-process B4/4K comparison previously reduced own decode wall time about 5.1%.
These historical percentage gains are not recomputed by mixing them into this matrix.

Validation accompanying the retained implementation: 101 engine tests and three
compile-fail doctests passed; explicit real BF16 B1/B2/B4 eager/Graph checks cover
384 batch steps / 896 per-request predictions with exact within-implementation
logits/tokens and KV release. Generated SASS/NCU confirms QKV HMMA; SGLang B4
projections also use HMMA while its sampled B1 GEMV does not. Full-matrix Rust IDs
are stable within each execution mode; cross-mode final-ID differences, if any,
are recorded in the validation artifact. BF16 tile/reduction changes can alter
token trajectories. No held-out quality, serving-throughput or cross-engine
bitwise-equivalence claim follows from these measurements.

**Limits outside W8 completion**

Mixed arrivals/chunk-budget evaluation (W6), quantization (W13), held-out generation
quality and serving/SLO evaluation remain open. BF16 reduction/tile changes can
alter logits and token trajectories; eager/Graph equality is not a quality study.

#### W9: radix prefix caching, shared ownership, and cache-aware routing

Status: Done (implementation). Local multi-destination routing is implemented with bounded
4 KiB prefix hints, random longest-match selection, session affinity and isolated
forwarding/accounting. Engine-local exact token-prefix reuse now supports rowless
node-owned KV segments, stable-ID splits, path protection, opt-in Qwen execution and
unpinned-leaf LRU eviction. Cold/hot and mixed-owner serving evaluation remain pending; routing hints alone
do not prove prefill savings. W8 static comparison remains unchanged.

**Focus**

- Cache identity uses token IDs plus execution namespace, not raw text alone. Match/publish only computed KV and keep cached ownership separate from active-request ownership.
- Add radix prefix lookup, prefix reuse/publication, reference counts, eviction, and shared-state lifecycle; add fork/truncate/COW only where the chosen sharing path requires them.
- Start with one Runner: repeated prefixes avoid repeated prefill. Then route by cached-prefix locality while accounting for load and ownership freshness.
- Prefix lookup/routing must not enter per-layer GPU KV reads/writes. W15 retains the broader distributed routing/SLO plan.

**References**

1. Local SGLang radix cache and scheduler integration; [SGLang paper](https://arxiv.org/abs/2312.07104).
2. [vLLM prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/) and its [usage examples](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/).

**Validation and follow-up evaluation**

Implementation is complete; unchecked items below are benchmark/evaluation follow-ups,
not claims of demonstrated serving throughput or distributed deployment.

- [x] Separate Runner-level `qwen2_prefix_cache` harness validates exact cold/warm reused/computed tokens, text equality and KV cleanup; release smoke covers BF16 overlap/Graph, FP32 serial, zero prefix and 4K/2K input/prefix.
- [x] Repeat matched SGLang Engine comparisons across three independent processes per engine/configuration, retaining all cold/warm samples and output differences (tables below).
- [ ] Evaluate sustained arrivals, eviction pressure and multi-worker routing; fixed-cohort latency is not serving-throughput evidence.
- [x] Opt-in Qwen prefix reuse matches uncached logits/tokens, including exact/partial/no-hit prefixes, chunking, serial/overlap and decode Graphs.
- [x] Rowless cached prefixes survive session close; child contexts append independent slots; final Runner/cache release restores capacity. Tight-capacity Runner tests prove reuse is required for admission.
- [x] Unpinned-leaf LRU eviction reclaims slots under publication/admission pressure; active and gated in-flight paths remain protected. Cache limits and context-row exhaustion stay separate.
- [ ] A small controlled multi-owner routing experiment chooses the appropriate cached owner and handles misses/stale hints; label any mock routing as simulation.
- [x] Report cache-hit/work counters separately from fixed-cohort latency; saturated serving throughput remains a separate measurement.


### W9 Runner/Engine prefix-cache comparison — 2026-11-01

The W9 implementation is complete. This follow-up measures a fixed cohort through
our Scheduler/Runner versus SGLang's Engine API, including tokenization, scheduling,
generation and streamed text, with HTTP disabled. It is separate from the W8 static
model-only tables above and does not establish saturated serving throughput.

Protocol: Qwen2.5-0.5B-Instruct snapshot `7ae557604adf67be50417f59c2c2f167def9a775`,
BF16, Rust optimized bench profile, installed SGLang 0.5.9/FlashInfer, overlap on,
greedy/ignored EOS, identical round-trip token IDs, and 20,480 usable KV token slots
in each engine. Rust's retained-cache budget is also 20,480. SGLang uses page size
1, native batch-tokenizer ingress and context limit 8192 for its input guard's
headroom; actual inputs are 4096 tokens. Full prefill fits each engine's token
budget. The working sets fit the pool; this does not benchmark LRU pressure.

Every sample starts with empty KV; warm samples seed only the shared prefix outside
timing. Each state gets two warmup cohorts and three measured cohorts in each of
three independent process repetitions, alternating engine order. Values below are
**medians of per-process mean cohort wall times**, in milliseconds. There are 216
measured cohorts per engine. Model/JIT/workspace/Graph state remains warm, while
KV is reset. No profiler is attached and clocks/background load are uncontrolled.

**One-output eager cohorts.** Percentages in Rust cells are latency changes relative
to the matching SGLang state. P=0's warm column is a second empty-cache control.

| Shared prefix tokens/request | Cohort | Rust cold (ms) | SGLang cold (ms) | Rust warm (ms) | SGLang warm (ms) |
| --- | --- | --- | --- | --- | --- |
| 0 | 1 | 93.83 (↓16.4%) | 112.25 | 94.33 (↓16.5%) | 112.95 |
| 0 | 2 | 181.35 (↓12.5%) | 207.30 | 181.97 (↓13.4%) | 210.21 |
| 0 | 4† | 359.98 (↓11.5%) | 406.75 | 360.61 (↓11.2%) | 406.07 |
| 2048 | 1 | 93.55 (↓16.4%) | 111.94 | 57.87 (↓18.0%) | 70.56 |
| 2048 | 2 | 181.03 (↓12.6%) | 207.17 | 109.31 (↓13.0%) | 125.71 |
| 2048 | 4 | 360.33 (↓11.5%) | 407.28 | 212.25 (↓9.5%) | 234.59 |
| 3584 | 1 | 93.05 (↓16.9%) | 111.96 | 24.69 (↓27.1%) | 33.89 |
| 3584 | 2 | 179.63 (↓13.3%) | 207.27 | 44.09 (↓15.9%) | 52.44 |
| 3584 | 4† | 358.16 (↓11.7%) | 405.51 | 79.46 (↓10.3%) | 88.58 |

**64-output CUDA Graph control.** Input is 4096 tokens with a 2048-token shared prefix.
This is whole-cohort generation latency including prefill, not isolated decode time.

| Shared prefix tokens/request | Cohort | Rust cold (ms) | SGLang cold (ms) | Rust warm (ms) | SGLang warm (ms) |
| --- | --- | --- | --- | --- | --- |
| 2048 | 1 | 340.58 (↓1.0%) | 344.16 | 304.88 (↑0.4%) | 303.79 |
| 2048 | 2 | 410.70 (↓1.4%) | 416.68 | 336.28 (↑0.3%) | 335.29 |
| 2048 | 4† | 610.98 (↓2.0%) | 623.38 | 455.72 (↑0.1%) | 455.42 |

For nonzero shared prefixes, Rust warm latency is **9.5–27.1% lower** in this run.
Graph generation is practically close: Rust warm medians are **0.07–0.36% higher**.
Do not extend the prefill-only advantage to all generation workloads.

**Validation and limits.** Each engine's cold/warm outputs are stable across all
samples and process repetitions. Actual input lengths, output budgets and cache
hits are checked; Rust also checks computed token/forward counts and KV release.
Warm prefill rows/request are 4096, 2048 and 512 for prefixes 0, 2048 and 3584.
† Cross-engine text matches in 9/12 rows: the third request differs in B4/P0
prefill, B4/P3584 prefill and B4/P2048 Graph generation. The cause is not isolated;
these marked rows compare fixed budgets rather than prove output equivalence.
The marked generation row may have different autoregressive histories. This is
not held-out quality evidence. SGLang's standard IPC/cumulative-text stream and
Rust's in-process/delta stream are included, so the difference cannot be attributed
solely to kernels or language. Cache seeding cost is excluded from warm latency.

Reproduce from the repository root:

```bash
~/.venvs/py3.12/bin/python rust/engine/benches/qwen2_prefix_cache_compare.py --model-dir MODEL_DIR --include-graph-control
```

See the
[full report and raw provenance](rust/profiling/qwen2/prefix-cache-comparison-20261101-143149/RESULTS.md),
[summary](rust/profiling/qwen2/prefix-cache-comparison-20261101-143149/summary.json),
and [comparison driver](rust/engine/benches/qwen2_prefix_cache_compare.py).
Cold/hot sustained arrivals, eviction-pressure behavior and multi-worker routing
remain independent evaluations.

#### 64-output follow-up: decode Graph cost, not a missing overlap

Benchmark/results were committed as `f8b7384`. Decomposing the same native samples
shows Rust first text is earlier, but the post-first-text interval per remaining
token is 3.914/3.604/3.860 ms for B1/B2/B4 versus SGLang 3.830/3.470/3.621 ms.
These intervals include generation and delivery, not just GPU kernels; phase
medians do not necessarily add to the total median.

Separate warmed Nsight captures show 63 useful decode Graphs in each cohort.
Rust submits all 62 following Graphs before the previous GPU Graph finishes;
there are no stream/event synchronize calls in its decoded Graph interval.
Graph gaps are about 97–101 µs for Rust versus 170–179 µs for SGLang, including
outside-Graph work. The measured GPU Graph body is about 3.904 vs 3.686 ms at B1,
and 3.791 vs 3.537 ms at B4. Rust includes argmax in its Graph; SGLang samples
outside it. These are diagnostic single-capture times, not replacement benchmarks.

The clearest local gap is B4 argmax: ~64.7 µs/step in Rust versus ~6.4 µs in
PyTorch. Rust's 256-element partial reduction launches 2376 CTAs versus 76 for
PyTorch's observed vectorized reduction. Small-M FFN and pointwise fusion also
matter: Rust captures 389 kernels/Graph versus SGLang 268 (B1) / 316 (B4), with
separate Gate/Up, residual-add/norm and Q/K RoPE. B4 Gate/Up is ~1145 vs 1058 µs,
and attention+merge ~553 vs 493 µs per step in node-level attribution.

SGLang additionally executes one unused lookahead Graph that finishes after its
public stream ends; that Graph is excluded from the 63-useful-step normalization.
Thus stream-finish latency and GPU quiescence are distinct boundaries. The tiny
total ranking should not be read as identical GPU work or saturated throughput.

Next candidates, not implemented here: enlarge/vectorize argmax reduction work per
CTA while preserving tie/invalid-input behavior, then test decode-specific FFN and
pointwise fusion and per-batch attention/Down policies. No model kernel or scheduling
policy changed in this investigation. See [the full analysis, SQL and traces](rust/profiling/qwen2/prefix-cache-decode-analysis-20261101/RESULTS.md).

Stream-delivery check: separate warmed release captures instrument Runner emit,
Scheduler receive and actual benchmark consumer polling. Runner→Scheduler median
latency is 4.0/8.6 µs for B1/B4, but Scheduler→consumer is 237.7/377.6 µs
(p95 333.9/535.9 µs). All consumer and Scheduler markers share the same thread;
62/64 and 248/256 delivery waits contain the next CUDA Graph launch on that thread.
The benchmark's current-thread Tokio runtime therefore delays intermediate
consumer polling during the next submission. Scheduler first-text metrics precede
actual consumer receipt and must not be treated as equivalent client TTFT.
This is not a delay accumulated once per token: final Scheduler finish→stream
drain is only 4.5 µs at B1 and median 6.1 µs at B4. Original unprofiled native
samples also bound terminal drain overhead to ≤12.9 µs across B1/B2/B4.
Profiling markers perturb these small intervals; no scheduling change was made.
See [stream delivery evidence and reproducible analysis](rust/profiling/qwen2/stream-delivery-confirmation-20261101/RESULTS.md).
The first delivery follow-up switched the prefix-cache benchmark to two Tokio
workers so stream consumption could proceed during Runner submission. The
argmax A/B below uses that runtime on both sides. A later runtime experiment
temporarily switched to current-thread Tokio; the B4 SGLang repeat restores two
workers. Each table retains its actual measured runtime.

Argmax follow-up: const-generic 4096-logit partials replace the 256-logit tiles,
with a 64-element final reduction. Qwen needs 38 instead of 594 partials/request
(B4: 152 instead of 2376 CTAs). Both reductions exclude padding from index ties;
all-NaN rows produce an invalid sentinel. Workspace accounting uses the same tile
constant, and shared decode scratch precedes argmax partials so its addresses do
not change with argmax tiling. Supported vocabulary size remains ≤262144.
Separate warmed node traces measure argmax at 16.43→3.89 µs/step for B1 (~76%
lower) and 76.82→13.33 µs for B4 (~83% lower). A fresh release native A/B using
two Tokio workers on both sides, three processes × five measured cohorts each,
gives B1 316.65→316.66 ms, B2 350.44→350.06 ms, B4 476.86→468.54 ms for the
warm P2048/L4096/D64 workload. All generated texts match before/after. B1/B2
have no established e2e improvement; the observed B4 reduction is ~1.7%, with
unlocked-clock/process variation. These are Rust-only tuning results, not an
updated SGLang matrix. See [argmax measurements and frozen A/B artifacts](rust/profiling/qwen2/argmax-aligned-20261101/RESULTS.md).

#### Latest available Rust/SGLang comparison

The latest B4 follow-up remeasures both engines in the same window and restores
two Tokio workers while retaining optimized argmax. Earlier tables remain the
record for cases not remeasured; do not interpret their Rust cells as measurements
of the post-argmax source. Historical cross-window references are labeled below.

| Coverage | Latest available Rust measurement | SGLang measurement | Full results |
| --- | --- | --- | --- |
| Model-only prefill, 32/4096 tokens, B1/B2/B4, eager and Graph-enabled cohorts | Frozen W8 source, before argmax follow-up | Retained W8 matrix | [Prefill and decode tables](#w8-final-current-source-benchmark-results) |
| Model-only decode, 32/4096 initial tokens, B1/B2/B4, eager and CUDA Graph | Frozen W8 source, before argmax follow-up | Retained W8 matrix | [Prefill and decode tables](#w8-final-current-source-benchmark-results) |
| Runner one-output, 4096 input tokens, shared prefixes 0/2048/3584, B1/B2/B4, cold and warm | Original W9 comparison, current-thread runtime | Original W9 comparison | [Nine cold/warm rows](#w9-runnerengine-prefix-cache-comparison--2026-11-01) |
| Runner 64-output CUDA Graph, P2048/L4096, B1/B2/B4, cold | Original W9 comparison, current-thread runtime | Original W9 comparison | [Three cold/warm rows](#w9-runnerengine-prefix-cache-comparison--2026-11-01) |
| Runner 64-output CUDA Graph, P2048/L4096, B1/B2, warm | Earlier current-thread/two-worker runtime control with optimized argmax | Original W9 reference; auxiliary newer SGLang data retained separately | Historical table below |
| Runner 64-output CUDA Graph, P2048/L4096, B4, warm | Latest two-worker Rust + optimized argmax | Remeasured alongside Rust | Latest paired B4 table below |

**Latest paired B4 repeat.** Native BF16, L4096/P2048/D64, overlap and CUDA Graph
enabled, 20480 usable KV slots/engine. Both engines get two warmups and five
measured cohorts/process across three independent processes; engine order
alternates. No profiler or agent GPU tests overlap timing. Values are medians
of process means, in whole-cohort milliseconds including prefill and stream
completion. Rust is restored to two Tokio workers.
The user reports a browser was running during earlier measurements and all other
external programs were closed before this final paired repeat. This is reported
test context, not a GPU-utilization trace or proof of the sole cause of variation.

| Batch | Rust, two workers (ms) | SGLang, remeasured (ms) | Rust latency reduction |
| ---: | ---: | ---: | ---: |
| 4† | 454.31 | 455.88 | ↓0.34% |

The difference is smaller than observed process variation. Rust process means
are 454.31/455.80/448.97 ms; SGLang means are 455.30/455.88/467.29 ms. The earlier
several-percent B4 gap does not reproduce in this run; treat this as effectively
close on the fixed workload, not a statistically significant Rust win or proof
that every historical difference was environmental. † Text matches 3/4 requests,
so the fixed-budget/output-equivalence limitation remains. All 30 primary B4
cohorts pass token-work, cache-hit, completion and per-engine output checks.
SGLang retains the original fixture list and Graph buckets [1,2,4]; B1/B2 are
auxiliary measurements, with no new Rust counterpart in this follow-up.
See [paired B4 commands, frozen sources/binary and raw samples](rust/profiling/qwen2/sglang-b4-recheck-20261101/RESULTS.md).

**Historical single-thread experiment versus retained SGLang.** Values are whole-cohort
wall times in milliseconds, including prefill and consumption of all 64 output
tokens/request, not isolated decode latency. Input is 4096 tokens/request with
2048 cached prefix tokens, native BF16, overlap and CUDA Graph enabled. Both sides
have 20480 usable KV slots. `↑` means Rust latency is higher than retained SGLang:
`(Rust / SGLang - 1) × 100%`.

| Batch | Current-thread Rust, earlier run (ms) | Two-worker Rust, same earlier run (ms) | Retained SGLang (ms) | Current-thread Rust vs SGLang |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 321.23 | 321.57 | 303.79 | ↑5.74% |
| 2 | 354.76 | 350.63 | 335.29 | ↑5.81% |
| 4† | 477.20 | 474.50 | 455.42 | ↑4.78% |

Rust values are medians of three process means, with two warmups and five measured
samples/process; retained SGLang uses two warmups and three measured samples/process
across three processes. Both Rust columns have optimized argmax and identical
model/workspace code; runtime order alternates between repetitions. Relative to
the two-worker control, current-thread is 0.11% lower at B1, 1.18% higher at B2,
and 0.57% higher at B4. This run does not show a clear current-thread advantage.
That experiment temporarily used current-thread; the benchmark is now restored
to two workers. The earlier two-worker argmax
A/B measured 316.66/350.06/468.54 ms after optimization; the original current-thread
run measured 304.88/336.28/455.72 ms before it. Switching back did not restore that
older result, so multi-thread Tokio cannot be blamed from these data. The full
historical gap remains unisolated: a same-window old-argmax current-thread control
is still needed, rather than declaring it purely environmental. The earlier
argmax A/B's B4 ~1.7% reduction is separate from this runtime comparison.
The retained W8 static-model wins, W9 prefill wins and this Runner generation gap
measure different execution boundaries; none establishes serving-throughput parity.

The runtime experiment's Rust outputs were checked against retained SGLang JSONL: B1 matches
1/1 requests, B2 matches 2/2, and B4† matches 3/4. The marked B4 row therefore still
compares fixed budgets with potentially different autoregressive histories, not
equivalent outputs. Rust before/after argmax matches exactly for all measured
cohorts. Sources: [earlier runtime control](rust/profiling/qwen2/tokio-runtime-comparison-20261101/RESULTS.md),
[earlier argmax A/B](rust/profiling/qwen2/argmax-aligned-20261101/RESULTS.md)
and [retained SGLang comparison](rust/profiling/qwen2/prefix-cache-comparison-20261101-143149/RESULTS.md).

### Phase C: one modern BF16 model (W10)

#### W10: Qwen3.5-35B-A3B BF16 text-only inference, state, and greedy generation

Status: the BF16 greedy text-engine and single-GPU Runner milestone is complete.
Temperature/top-k/top-p and seeded categorical sampling are an optional TODO,
outside W10 acceptance and the current TP/EP-to-PD critical path. Implementation
and validation are recorded in the [engine guide](rust/engine/examples/qwen3_5.md).

**Focus**

- Pin the official Qwen3.5-35B-A3B BF16 checkpoint, config, tokenizer/chat template
  and reference implementation; implement only the language backbone and text input/output path, leaving vision out of scope. Implement its actual architecture rather than adding unrelated
  MLA/MoE/hybrid model families. Implement this target's routed/shared experts;
  no additional model family is needed to exercise EP.
- Account for weights, KV/recurrent state and workspace together. Fit the model with
  a sufficient-memory rented GPU for the initial BF16 baseline; W11 then adds sharding.
  W10 does not depend on FP8 or assume 35B fits the current GPU.
- Preserve greedy generation, EOS, token budgets and overlap semantics.
- For a hybrid target, define state snapshots/restoration and prefix-reuse boundaries;
  recurrent state is not an arbitrary sliceable sequence of KV slots.

**Acceptance**

- [ ] Check layer outputs/logits and full vs cached/chunked generation against the
  pinned independent reference; cover multiple lengths and session continuation.
- [ ] Record resident weights, state bytes/token or bytes/request, workspace peak and
  one short/long prefill + decode baseline. Recheck after quantization.
- [ ] Explain MHA/GQA/MLA, MoE and recurrent state with a small cost/state table;
  implementation depth follows the chosen target, not the number of architecture names.

**Optional TODO: random sampling (deferred)**

- [ ] Implement GPU temperature, top-k/top-p and seeded categorical sampling.
  Validate masks/normalization, seeded repeatability and small-distribution
  frequencies. Seeded output need not match a different library's RNG stream.
  This TODO does not block W10 completion, W11 parallel execution or W12 PD.

References: the chosen model's official config/report and Transformers reference;
[DeepSeek-V2](https://arxiv.org/abs/2405.04434) and
[Mamba-2](https://arxiv.org/abs/2405.21060) are comparison readings, not extra targets.

### Phase D: parallel execution and PD state handoff (W11–W12)

The [parallelism/routing specification](design/parallelism_routing.md) defines state,
actions and control ownership. It is a proposed architecture, not implemented support.
Its full CLI/capability surface is broader than the minimum experiments below.

#### W11: execution domains, parallelism and collectives

Status: **Done** (validated on 2 × RTX 4090 48 GiB, PCIe `NODE`, NCCL `2.32.3`).
TP/attention-TP/EP integrates with local Runner batching, sessions, and streaming
through rank-local hybrid state pools and an all-rank completion boundary, and
external replica routing is implemented via `Scheduler` + `RoutingRuntime`.
Real `Qwen3.5-35B-A3B` BF16 runs on 2 physical GPUs via NCCL (peak 34,783 /
34,781 MiB, 120.52 s load, 22.424 s for 2 × 16-token requests with full state
release). Capability boundary: **implemented** — dense TP, attention-TP (head
sharding/replication), whole-expert EP, rank-local pooled KV/GDN state, and
external multi-replica / role-aware `Scheduler` routing; **design-only** — PP,
internal request-level attention-DP, distributed CUDA Graphs, and cross-node
multi-host launch. See [parallel validation record](rust/engine/README.md#qwen35-tensor-and-expert-parallel-correctness-baseline)
and local [closeout report](rust/engine/artifacts/w11-w12-closeout-20261230/RESULTS.md).

- Route across independent domains; keep local batching in ModelRunner. There is
  no request-level DP inside a domain in this design. Attention TP, dense TP, EP
  and PP describe operator groups/placement, not dimensions to multiply blindly.
- Prove TP and external replica routing with real execution. Exercise PP/EP where
  the target model/placement requires them. Otherwise keep their interfaces and
  demonstrate group/dataflow semantics with small tensors; do not add another full
  model simply to tick an EP checkbox. Label these as design/component evidence.
- Reuse a collective library; study startup latency, bandwidth and compute overlap
  without writing custom NCCL kernels or testing every topology combination.

**Acceptance**

- [x] Record rank/group topology and four message sizes; distinguish algorithm and
  bus bandwidth. Check a sharded layer against its unsharded reference.
  - 2 × RTX 4090 PCIe `NODE` (`ncclAllReduce` BF16, NCCL `2.32.3`, median of 3 runs;
    for `N = 2`, `busbw = algbw * 2(N-1)/N = algbw`):
    `64 KiB`: `35.84 µs` (`1.829 GB/s`); `1 MiB`: `164.51 µs` (`6.374 GB/s`);
    `16 MiB`: `2.10 ms` (`7.981 GB/s`); `64 MiB`: `8.28 ms` (`8.101 GB/s`).
- [x] Compare single-domain execution and TP=2 using a fitting checkpoint/fixture;
  compare TP=2 and two replicas under equal total GPU resources where memory permits.
  - Tiny BF16 fixture (23 prompt + 16 generated tokens, warm medians over 3 runs × 10 reqs):
    Single-GPU TP=1 `24.10 ms/req` (~664 tok/s), Physical TP=2 NCCL `23.23 ms/req`
    (~689 tok/s), Two Physical Replicas `18.25 ms/req` effective (~877 tok/s aggregate).
- [x] Run the modern target on its selected GPU group with correct state ownership;
  document implemented vs design-only TP/attention-TP/EP/PP capabilities.
  - Real `Qwen3.5-35B-A3B` BF16 TP=2/EP=2 physical NCCL verified on 2 × RTX 4090
    (34,783 / 34,781 MiB peak, exact repeated output, full state release).

References: [NCCL collectives](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html),
[nccl-tests](https://github.com/NVIDIA/nccl-tests), and local SGLang group construction.

#### W12: PD disaggregation and whole-state handoff

Status: **Done** (commits `f7de3fe`, `720b070`, `76b5ffd`, `f68f63e`, `e741e51`,
`2a7c051`). Implemented complete-state snapshots, direct shard copy planning
(`Qwen3_5StateCopyPlan`), replaceable GPUDirect-ready `TransferBackend` /
`TransferRuntime` (`MemoryKind::Host` / `Device`, `RegistrationId`), pre-registered
`HostStagingPool` slabs (zero per-transfer allocation/registration), optional
`MooncakeTransferBackend` (`libloading` + `P2PHANDSHAKE` TCP), `PrefillRunner` /
`DecodeRunner` + `WorkerRole`-aware `Scheduler`, lightweight length-prefixed JSON
TCP control (`runner::pd::tcp`), and multi-process `examples/qwen3_5_pd.rs`.
See [w11.md](rust/docs/w11.md), [Runner PD lifecycle](rust/engine/README.md#runner-pd-lifecycle),
and local [closeout report](rust/engine/artifacts/w11-w12-closeout-20261230/RESULTS.md).

- Follow the [minimal PD implementation plan](design/parallelism_routing.md#current-task-minimal-qwen35-pd):
  complete-state export/import first, then a replaceable transfer boundary with
  one Mooncake TE adapter, Runner P/D roles, and end-to-end validation. Initially
  use GPU-to-CPU staging, Mooncake TCP between processes, and CPU-to-GPU import.
  NIXL is a later replacement candidate, not another required implementation.
- First implement BF16 PD with the same model, dtype and canonical state schema.
  Support different P/D stage, attention-TP and EP widths through CPU head-based
  state assembly/repartitioning. FP8 PD is a later regression after W13. Transfer
  whole committed model state; keep routing metadata separate from tensor transport.
- Include tokens/positions, sampling progress and the target's recurrent components
  where applicable. Preserve leases until transfer and destination GPU visibility
  complete. Existing delta-only sessions stay with their Unified owner in v1.
- Canonical state conversion across supported Qwen layouts is required. Direct
  shard-to-shard network resharding, same-request partial transfer/compute overlap
  and live session migration are later capabilities.

**Acceptance**

- [x] P prefill -> export -> transfer -> D import -> continued generation matches
  colocated execution; assert ownership/completion ordering and resource release.
- [x] Hold A's transfer completion and require capacity-admitted B to finish
  prefill before releasing A. Source-state freezing is request-local; the Runner
  must continue ingress, scheduling and completion handling during network waits.
- [x] Cover destination capacity rejection, cancellation and transfer failure;
  drain in-flight work without publishing incomplete state or leaking reservations.
- [x] Record bytes, transfer latency, TTFT/ITL and equal-GPU-budget colocated controls.
  A working handoff is acceptance; universal PD speedup is not assumed.
  - Physical 2-GPU 1P1D (GPU 0 Prefill → Mooncake TCP + `8 × 471,040 B` pre-registered
    `HostStagingPool` → GPU 1 Decode ← `Scheduler`, tiny BF16 fixture, 23 prompt +
    16 output tokens): `425,984 B` (416.0 KiB) transferred per request (92.3% fixed
    GDN recurrent state); sequential warm median `TTFT = 4.0 ms`, `total = 15.85 ms`,
    derived mean `ITL = 0.79 ms/tok` (~1,000 tok/s); 4-concurrent warm median
    `TTFT = 6.6 ms`, `total = 49.1 ms` (`50 ms` cohort = ~1,280 tok/s), compared
    against equal-2-GPU TP=2 Unified (`23.23 ms/req`, ~689 tok/s) and 2 Replicas
    (`18.25 ms/req` eff., ~877 tok/s), with identical outputs and `pool released=true
    staging_free=8/8`. (RDMA/GPUDirect and dual-resident 35B PD remain outside the
    current 2 × 48 GiB container environment.)

References: [DistServe](https://arxiv.org/abs/2401.09670) and the specification's
SGLang source links. Choose one transport backend; NIXL/Mooncake/RDMA are not three
additional projects. PD transfer and persistent caching are separate mechanisms.

### Phase E: FP8 and speculative decoding (W13–W14)

#### W13: official Qwen3.5-35B-A3B-FP8 execution

Status: Done (2026-12-30; details in [rust/docs/w13.md](rust/docs/w13.md)). Pinned
official [checkpoint](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8) revision
`9d1823d2dee688a6b25e77009dc727688c44936e` (`quant_method="fp8"`, dynamic `1x128`
activations, `128x128` weight blocks, 287 excluded modules, per-expert 2D MoE,
and 1,560 `mtp.*` tensors), validated against W10 BF16 and independent PyTorch
`2.8.0+cu128` native `torch.float8_e4m3fn` (`rust/engine/examples/qwen3_5_reference.py`).

**Acceptance**

- [x] Load serialized FP8 weights and their block scales without expanding and
  retaining the whole model as BF16 (`FrozenWeight<u8>` + FP32 `weight_scale_inv`,
  cached safetensors shard metadata cutting 35B load from `310 s` to `27.9 s`).
  Exhaustive 256-entry GPU E4M3FN decode, 512-sample IEEE RNE encode, scale
  indexing, non-128 tails, and `1x128` dynamic activation quantization validated
  against independent CPU/FP64 and PyTorch 2.8 references (`tiny_fp8` 4-layer
  logits `max_abs = 0.000000`).
- [x] Execute dense/expert projections with scale-aware `Feature::Baseline`
  (`sm_80+`/`sm_89`) cuTile kernels (`linear_fp8_block`, `expert_mma_fp8_block[_partition]`)
  with FP32 block-scaled accumulation, shared `QuantizedInput<T>` reuse across
  sibling projections, and full `WorkspacePool` (`WorkspaceMetrics`) accounting
  (`11.06 MiB` at `t=32`, `73.19 MiB` at `t=256`, 0 warm allocations).
- [x] Preserve declared unquantized modules (`modules_to_not_convert`) and FP32
  GDN recurrent state; validate the official 1,560-tensor MTP contract
  (`inspect_mtp_contract`: 1 layer, 775 FP8 + 3 unquantized projections, 775
  scales, per-expert 2D layout) for W14 without running speculation in W13.
- [x] Compare real 35B logits and held-out quality against W10 BF16 and
  independent PyTorch 2.8 FP8: Rust 35B FP8 vs PyTorch 2.8 FP8 `cos = 0.998977`
  (`rel_rms = 0.0465`, `mean_abs = 0.0916`, top-1 `32`, exact top-5 set);
  Rust 35B FP8 vs W10 BF16 `cos = 0.997402` (`rel_rms = 0.0772`), token-for-token
  identical 16-token greedy generation plus exact held-out math (`391`) and Rust
  code (`fn add(a: i32, b: i32) -> i32 { a + b }`). (W13 acceptance build; the
  decode GEMV follow-up changes the reduction tree, so single-GPU near-tie greedy
  outcomes can differ while held-out answers stay exact — see
  [w13.md §6](rust/docs/w13.md).)
- [x] Measure resident weights, state, workspace, Graph peaks, and latency on
  RTX 4090 (48 GiB): single-GPU 35B FP8 fits in `33.26 GiB` weights / `63.91 MiB`
  state (`cap=128`) / `34.10 GiB` peak VRAM (`t=32` prefill `301.0 ms`, Graph
  decode `26.15 ms/tok` = `38.24 tok/s`, eager `27.71 ms/tok`, `t=256` prefill
  `2270.6 ms` / decode `27.05 ms/tok`, `kv_released = true`, 0 warm allocs/recaptures);
  physical 2-GPU TP=2/EP=2 NCCL uses `18.50 GiB/GPU` (`497.59 ms/req` vs W10
  2-GPU BF16 `~34.0 GiB/GPU`, `220.36 ms/req`, reflecting `sm_89` BF16-MMA decode
  emulation without `sm_90+` native FP8 MMA). Prefix-cache rejection, multi-turn
  continuation, and snapshot round-trip verified.

INT4/AWQ, GGUF, KV quantization, custom calibration algorithms and additional FP8
formats are optional follow-ups, not required backends. References: the official
artifact/config above and [vLLM quantization](https://docs.vllm.ai/en/latest/features/quantization/).

#### W14: speculative decoding

Speculation is now a main-track mechanism; it was intentionally outside W8/W9
acceptance. Choose one proposal source, bounded verification length and linear
accept/reject algorithm. Do not train a draft, implement multiple EAGLE/MTP variants,
or add tree attention simply to reproduce a full production feature set.

**Acceptance**

- [x] Implement draft -> batched target verification -> accepted-prefix commit ->
  rollback/discard of rejected state -> next round. Start with greedy equality;
  cover accept-none, accept-all, partial acceptance, EOS and cancellation.
  (`rust/engine/src/runner/model/qwen3_5/{mtp.rs,speculative.rs}`; exact
  PyTorch 2.8 MTP parity `max_abs = 0.000000` on `tiny_mtp`, token-for-token
  greedy parity on 35B BF16 across `K = 1..4`, plus explicit unit tests for
  accept-none/partial/accept-all, EOS, multi-turn, and pre/mid cancellation.)
- [x] For hybrid state, restore/replay or snapshot recurrent components correctly;
  truncating KV alone does not roll back a recurrent layer.
  (`conv_verify` / `delta_verify` non-destructive per-step GDN intermediate
  snapshots committed via async D2D + O(1) `NaiveKVPool`/`Qwen3_5StatePool`
  and `MtpState` truncation; bit-exact live-kernel parity verified.)
- [x] Explain distribution-preserving speculative sampling and validate corrected
  rejection sampling on small distributions. A greedy-only engine path must be
  labeled as such; do not claim stochastic correctness from matching greedy text.
  (`speculative::sampling` implements Leviathan/Chen corrected rejection
  sampling verified to `< 0.005` TVD over 200k trials on 1-step & 2-step chains;
  engine path is explicitly labeled greedy speculative decoding.)
- [x] Measure net decode latency/throughput, accepted tokens per verification,
  draft/verify cost, state/workspace peak and rollback cost at low/high concurrency.
  Include low-acceptance inputs and a disabled baseline. A speedup is an experimental
  result, not a requirement to hide negative cases.
  (RTX 6000D 35B BF16 matrix in [w14.md §4](rust/docs/w14.md): `code` up to
  `1.72×` / `4.56 ms/tok`, `prose` peak `1.57×` at `K=2`, `low_accept`
  `1.22×` at `K=1` → `0.98×` at `K=3` → `0.85×` at `K=4`, `B=4` `2.05×`.)

References: [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192),
[Speculative Sampling](https://arxiv.org/abs/2302.01318) and the selected SGLang
implementation. A small draft is an auxiliary artifact for the same target model.

### Phase F: end-to-end load validation and integrated acceptance (W15)

#### W15: end-to-end load validation and integrated acceptance

This closes W6/W9 evaluation gaps, tests the complete engine under sustained arrivals,
and produces the final integrated report. It combines workload experiments and
acceptance rather than adding a separate reporting milestone. Reuse existing Runner
benchmarks, metrics and routing policies; do not build another benchmark framework,
a monitoring stack or an orchestration product. Add mechanisms only when these
experiments expose a concrete correctness or resource-boundary gap.

Drive this unit through existing Runner interfaces. HTTP and OpenAI-compatible
client integration belong to W16 and are not prerequisites for W15 acceptance.

**Acceptance** (completed 2027-01-01; see [rust/docs/w15.md](rust/docs/w15.md))

- [x] Mix long/short prompts, output lengths, fresh/continued sessions and shared/
  unique prefixes under fixed offered arrival rates. Include a cache-pressure case
  and compare chunk budgets and one simple vs cache/load-aware routing policy.
- [x] Bound waiting/in-flight requests and memory; test admission rejection,
  per-request cancellation, streamed-response backpressure and destination failure.
  Preserve routing-accounting and resource-release invariants after cleanup.
- [x] Report offered/completed/rejected/failed work, queue/TTFT/ITL distributions,
  token throughput, per-domain load/memory and goodput under declared SLOs. Record
  the sample count; fixed cohorts cannot establish a stable serving P99.
- [x] Measure colocated and PD controls with equal total GPU resources. Keep state
  transfer, compute and CPU submission costs distinguishable; report hierarchy
  loading separately if the optional hierarchical cache is implemented.

- [x] Pin one modern target, hardware layout and representative workload. Record
  correctness, held-out quality and the floating/quantized memory/performance tradeoff.
- [x] Produce a small ablation matrix for caching, overlap/Graph, quantization,
  speculation and deployment choices. Use compatible combinations, not a Cartesian
  product of every option. Keep the old Qwen2.5 baseline comparable separately.
- [x] Trace one request through routing, scheduling, model execution, state movement,
  token acceptance and cleanup; link every implemented mechanism to code and evidence.
- [x] Publish one reproducible report with measured vs estimated results, negative
  cases and hardware limits. Mark optional/designed-but-unimplemented paths explicitly.

References: [SGLang Model Gateway](https://github.com/sgl-project/sglang/tree/main/sgl-model-gateway),
the parallelism specification and W6's existing arrival-trace tooling.

This completes engine-level load acceptance. W16 then validates the local HTTP/SSE
adapter with a real Codex client.

### Phase G: local HTTP/SSE serving and Codex integration (W16)

#### W16: local HTTP/SSE API and Codex integration

Expose the existing Runner through a small API adapter bound to `127.0.0.1`.
Target the Responses API subset used by one pinned local Codex CLI version, using
`POST /v1/responses` with SSE output. Configure a custom Codex provider with the
local base URL, the served model name, `wire_api = "responses"` and
`supports_websockets = false`. This is a planned integration, not an implemented
server or a claim that the model already handles Codex tools correctly.

Reuse the current model, tokenizer, chat template, generation and cancellation
paths. Keep transport parsing and event encoding outside model execution. SSE
streams events in the HTTP response; Codex submits tool results in subsequent
requests and remains responsible for executing tools.

**Transport independence**

Preserve the existing channel/Stream boundary between engine execution and output
consumption. Runner and Scheduler produce transport-independent deltas, completion
and errors; the API adapter maps them to protocol events, and the transport layer
encodes SSE frames. A future WebSocket adapter should reuse that event mapping
without changing model execution or scheduling. Connection management, reconnects
and multi-turn input handling remain transport-specific responsibilities.

The current output channel is unbounded, and dropping `execute_stream()` does not
cancel the admitted request. Complete this boundary with bounded output buffering
and an explicit per-request cancellation path. A slow or disconnected consumer
must not cause unbounded queue growth or block unrelated requests. Dropping a
transport must trigger cancellation while retaining resources until GPU work drains.

**Acceptance** (completed 2027-01-01; see [rust/docs/w16.md](rust/docs/w16.md))

- [x] Keep engine output types and execution paths independent of HTTP, SSE and
  WebSocket framing. Exercise the shared API event mapping with an in-memory
  consumer; require no model/scheduler changes to replace the SSE writer. A
  WebSocket implementation is not required for this check.
  (`rust/server` `events.rs` transport-independent `ResponseEmitter`;
  `FakeBackend` in-memory + real-SSE integration tests; `rust/engine` unchanged.)
- [x] Pin the Codex CLI version and document the actual request fields, tool types
  and response events needed for the chosen workflow. Implement that explicit
  subset; reject unsupported options rather than silently claiming compatibility.
  A Chat Completions endpoint alone does not satisfy this integration.
  (codex-cli 0.177.3 requests captured via `tools/capture_codex.py`;
  `protocol.rs` allow-list with named 400/404/429 rejection; subset documented
  in w16.md §2.)
- [x] Adapt instructions, message history, tool definitions and tool results to
  the model's chat template. Parse generated tool calls into the required protocol
  items, preserving call IDs and continuation semantics across requests. Start
  with full-history requests; document any client-required response-state support.
  (`template.rs` Qwen3.5 ChatML + XML tool format; `toolparse.rs` incremental
  parser; stateless `store: false` full-history continuation verified with the
  real client; no response-state storage required.)
- [x] Emit correctly framed SSE text/tool-call deltas, item completion and response
  completion/failure events. Validate event ordering and parsing when network
  reads split an event or combine several events. Do not report a failed or
  cancelled generation as successful completion.
  (exact event-order assertions; every single split point + 1/7/64-byte chunking
  parse identically; engine failure → `response.failed`, budget truncation →
  `response.incomplete`, never `response.completed`.)
- [x] Bound request/header sizes, input/output token budgets, concurrent requests
  and outbound buffering. Test malformed input, unsupported routes/methods, slow
  consumers and disconnect cancellation; propagate cancellation into Runner and
  verify that request/KV/workspace resources are released after in-flight work drains.
  (4 MiB body limit → 413, hyper header defaults, prompt+output capacity → 400,
  admission cap → 429, bounded pump buffer; slow-consumer and disconnect tests
  cancel via `Scheduler::cancel_request`; live shutdown
  `in_flight_after = 0, kv_assigned_after = 0`.)
- [x] Configure the local Codex provider and run a small disposable-repository task
  through a real read/edit/test tool loop. Record the client configuration without
  secrets, commands, model revision and results; distinguish API compatibility
  failures from model tool-use failures. No tool calls are fabricated by the adapter.
  (two codex exec runs on a disposable repo: 5 + 7 request rounds, 4 + 6 real
  `exec_command` executions, seeded bugs fixed and new tests added, all green;
  config, commands, model revision and session rollouts archived in w16.md §5.)
- [x] Compare direct Runner and HTTP/SSE execution for a matched text-only request,
  reporting TTFT, total latency and cancellation cleanup. Extend W15 evidence with
  this adapter check instead of creating another load-test framework.
  (`tests/live_compare.rs`: TTFT 35.34 → 37.95 ms, total 503.90 → 518.71 ms,
  cancel/disconnect cleanup 20.85 / 21.72 ms, greedy text exact match, zero leak;
  `artifacts/w16-compare-20270101.jsonl`.)

WebSocket transport, public-network hosting/authentication, browser UI, full
OpenAI API coverage and hosted tools are outside this unit. Additional endpoints
are needed only if the pinned client requires them. Keep hierarchical caching
optional; HTTP transport does not require a new cache-residency mechanism.

References: [Responses SSE streaming](https://developers.openai.com/api/docs/guides/streaming-responses),
[tool calling](https://developers.openai.com/api/docs/guides/function-calling),
and [Codex provider configuration](https://developers.openai.com/codex/config-advanced/).

The main track is complete: W15 engine-level acceptance and W16 local client
integration are both validated (2027-01-01). No extra model family,
record-breaking benchmark or production platform is needed.

## Future plans

These are optional branches, not prerequisites for W15/W16 completion:

### Hierarchical KV/model-state caching

Revisit when measured prefix-recomputation costs justify a larger cache. Existing
stream/event ordering and state-transfer foundations can be reused; this branch
focuses on residency policy and cache integration.

Implement the core lesson of
[HiCache](https://lmsysorg.mintlify.app/docs/advanced_features/hicache_design):
keep reusable state beyond GPU capacity, then reload it safely before execution.
Start with GPU and bounded pinned CPU memory. Local CPU residency does not create
cross-instance reuse; shared storage needs an explicitly shared backend/namespace.

**Acceptance if pursued**

- [ ] Extend existing prefix ownership/residency with CPU write-back and GPU reload;
  preserve target-model state semantics and avoid per-token/layer routing lookups.
- [ ] Exercise GPU pressure -> CPU retention -> GPU eviction -> cache hit -> reload
  -> generation; compare with recomputing the prefix under the same GPU budget.
- [ ] Enforce GPU/CPU budgets and distinguish resident, in-flight and evictable bytes.
  Test reload cancellation/failure, concurrent readers and bounded memory growth;
  a failed cache load can fall back to recomputation only with valid input history.
- [ ] Report transferred bytes, copy/stall times, computed tokens, hit rates and
  TTFT/throughput. A multi-rank hit becomes executable only when every required
  shard is ready. Never reclaim storage merely because a copy was submitted.

NVMe or remote storage is one optional extension after the two-tier path. Weight
or expert offload is separate and optional; this unit does not require a Strata clone.

### Other optional extensions

- **LoRA:** first a single adapter, with merge equivalence and adapter/version-aware
  cache identity. If dynamic adapters become a real workload, add their residency
  and batched low-rank compute. No adapter training or multi-tenant hot-swap service
  now. Reference: [LoRA](https://arxiv.org/abs/2106.09685).
- **Out-of-core weights/experts:** a Strata-style GPU/CPU/SSD path only if selected
  hardware cannot hold the model even after the chosen quantization/parallel layout.
  It needs weight placement and transfer/compute scheduling beyond hierarchical state caching;
  use [Strata](https://github.com/Niko1221/Strata) as a focused source reference.
- Long-context context parallelism, heterogeneous/chunk-overlapped PD and one shared
  storage backend when their measured workload requires them. Reuse existing transport
  libraries rather than adding custom RDMA kernels.
- Multi-adapter serving, multimodal encoders, structured generation, elastic scaling,
  Kubernetes, training/RL rollout infrastructure and additional model families stay out.

## 5. 资料与原始清单的取舍

第一轮覆盖基础机制；以下主题保留入口，**不形成额外必做清单**。

| 原始 / 扩展主题 | 本轮处理 | 后续深入触发条件 / 入口 |
|---|---|---|
| GPT 架构、LLM workload、KV | 利用已有基础快速核对，贯穿实测 | 模型实现或成本推导出现具体疑问 |
| GEMM/ReLU, attention/softmax, RMSNorm/GEMV | W2 MLP, W3 attention, W5 real-model operators | 某算子在 profile 中占据显著时间 |
| FlashAttention、Flash-Decoding | W3 numerical/parallelism references; mature-kernel integration optional | 对 Attention kernel 感兴趣时，再读 [FlashAttention 实现](https://github.com/Dao-AILab/flash-attention)及硬件专项优化 |
| ChunkAttention | 暂不要求；不等于 chunked prefill | 需要研究共享前缀的 attention 计算复用时再读原论文 |
| KV-cache indirection, allocation granularity, prefix cache | W3 mapping/allocation; W9 radix sharing/reuse and routing | PagedAttention is a paged example; [vAttention](https://arxiv.org/abs/2405.04437) compares a virtual-memory approach |
| 分布式 / 异构 KV | W12 PD handoff is required; hierarchical GPU/CPU residency is optional | 在 CPU / NVMe / RDMA 的实际瓶颈出现后再扩展 |
| TP、PP、EP、DP、all-reduce | W11 核心，TP 与 DP 实测 | 实际受通信限制后再考虑 custom collective、拓扑调优 |
| 序列并行、序列流水并行 | W11 了解划分对象与通信 | 长上下文成为主兴趣后深入具体 context parallel / pipeline 实现 |
| 分离式架构 | W12 学一次交接与成本 | 需要研究资源配比、多机容错时再深入 |
| 异步调度、NanoFlow | W2 submission/completion, W4 replay, W6 step scheduling; NanoFlow optional | 对算子级流水与资源重叠感兴趣时读 [NanoFlow](https://arxiv.org/abs/2408.12757) |
| Weight-only、W8A8、FP8 | W13 official block-scaled FP8 with dynamic activation quantization against W10 BF16; INT4/other formats optional | 质量 / 性能出现具体差异后再深挖 AWQ、GPTQ、SmoothQuant 等 |
| torch.compile、CUDA Graph | W4 CUDA Graph; torch.compile is an optional reference comparison | 产生编译瓶颈后再学 Inductor / Triton / MLIR 细节 |
| Speculative decoding / tree attention | W14 requires one linear draft/verify path; tree variants are optional | Add variants only for a measured acceptance/verification bottleneck |
| MoE, MLA, hybrid state | W10 implements only the selected target architecture; compare the others conceptually | No additional model family is required |
| Sampling、structured output | Random sampling is an optional TODO outside W10 acceptance; W14 speculative verification remains planned; structured output optional | 需要语法约束输出时读 [vLLM Structured Outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/) |
| LoRA、多模态、RL rollout serving | 了解额外状态 / 编码 / 权重版本会影响调度 | 遇到相关使用场景时选择一条支线，不同时展开 |
| Mojo / MAX | Optional language/runtime comparison; Rust/cuTile remains the implementation spine | Revisit one validated operator if the language/runtime itself becomes a research question |
| 本地模型托管 | 不列为本轮必做周任务 | 未来本地部署的参考：[Strata](https://github.com/Niko1221/Strata) |
| 自动伸缩、Kubernetes、跨地域服务 | 了解所属服务层 | 有真实部署问题后再学，不作为理解 GPU inference 的前置条件 |

## 6. 通用实验规范

### 6.1 每次至少记录

- 模型 ID / revision、tokenizer / template、精度 / 量化配置、采样与 stopping 条件。
- 引擎 / backend / 编译模式及版本；GPU 型号、显存、拓扑、驱动与 CUDA 版本。
- 输入与输出长度分布、到达率或固定并发、共享前缀比例、冷 / 热缓存、warmup 与测量窗口。
- 配置文件、运行命令、原始 CSV / JSON、随机种子；实际生成长度也要保存。
- 是否启用 profiler、是否有其他进程竞争资源；不知道的环境条件如实注明。

性能实验至少做三次独立运行检查稳定性。小样本可以观察趋势，但不足以支撑稳定的 P99 结论；尾延迟分析需要报告样本量并扩大请求数。对照实验交替运行，减少机器状态随时间变化的偏差。

### 6.2 统一指标含义

| 指标 | 本路线中的含义 |
|---|---|
| TTFT | 从请求开始到首个输出 token 的时间；注明客户端 / 服务端口径和是否包含排队 |
| ITL | 相邻输出 token 之间的间隔分布；SSE chunk 不一定恰好是一个 token，客户端测量需注明限制 |
| TPOT | 每请求首 token 后的平均每 token 时间；不是所有请求 ITL 的尾部分布。只有一个输出 token 时该值不定义 |
| 吞吐 | 单位时间的请求或 token 数；注明输入 / 输出 token、统计窗口与 GPU 总数 |
| Goodput | 单位时间内满足预先定义 SLO 的完成请求数；同时报告总到达、完成、失败与拒绝量 |
| Kernel 延迟 | 指定 shape / dtype / 语义下的设备执行时间，与端到端延迟分开 |
| 质量 | 同一评价数据上的指标与误差；量化前后、不同采样方式比较时明确各自的正确性标准 |

固定并发与固定到达率回答不同问题。学习时先用固定并发理解执行效率，再用固定到达率观察排队与服务饱和。不能把改变 batch / 输出长度 / 缓存状态后的结果直接当成某个 kernel 的加速。

### 6.3 避免无效工作

- 小 tensor correctness 用可信参考实现比较；整模型不以“生成了一段看起来合理的话”作为唯一验收。
- 量化比较先保证模型来源、数据与配置可比；做校准时避免使用评价集。
- 不为学习脚本搭建复杂框架，不用代码行数、读完论文数、star 或 PR 数衡量进度。
- 不要求每周一定变快。稳定复现“没有收益”并解释原因，同样算完成。
- 多卡与模拟结果注明拓扑和假设；模拟不能替代真实 serving 验证。

## 7. 周记、博客与问题清单

### 7.1 周记模板

```markdown
# Wxx：本周主题

## 想回答的问题
一个核心问题；实验前的预测是什么？

## 实现位置与资料
主资料链接、固定版本 / commit、关键模块或函数。

## 实验
环境、模型、负载、对照组、变化因素、正确性检查、复现命令。

## 结果
一张图或表＋原始数据路径。标明实测 / 估算 / 模拟。

## 解释与边界
为什么这样？还有什么其他解释？哪些配置没有验证？

## 本周验收
- [ ] 有可重跑的实验产物
- [ ] 能回答本周核心问题
- [ ] 已写明限制与未完成部分

## 后续兴趣 / 使用问题
具体观察与相关链接；暂不扩展成项目方案。
```

### 7.2 什么时候值得写公开博客

不要仅因为别人写过这个主题就放弃，也不必为每个已学概念重新写教程。满足以下任意一项即可考虑发布：

- 有可复现的实验，使某个原理更容易验证。
- 原资料的结论在自己的配置下不同，并找到了原因。
- 给出了适用边界、负例或多个优化之间的取舍。
- 有清楚的源码导航、小工具、修复或一张有信息量的图。

纯知识整理留作短笔记。整个周期可选择约 3–5 篇最有证据的周记展开，**不是硬性数量要求**。每篇控制编辑投入，优先引用原资料，保留作者归属和实验版本。

### 7.3 使用现有项目时的问题记录

| 项目 / 版本 | 具体场景与复现 | 实际不便或瓶颈 | 当前 workaround | 证据 / issue 链接 | 自己是否感兴趣 |
|---|---|---|---|---|---|
| 待填写 |  |  |  |  |  |

先区分配置误用、文档不足、版本限制、bug 与真实能力缺口。W15 再整理反复出现、值得继续研究的问题；这轮学习不要求提前证明哪个方向值得做开源。

## 8. 最终完成清单

- [ ] 能从模型文件一路解释到请求返回，并定位主要实现层。
- [ ] 能独立做 Systems 时间线诊断，并对一个热点使用 Compute 深入分析。
- [ ] 能解释 Attention、KV、调度、编译、量化各自的收益和代价。
- [ ] 有两卡通信 / 并行实验，以及一条 KV 分层或交接实验。
- [ ] 有两副本路由实验，能区分路由器和引擎调度器。
- [ ] 每周有轻量代码 / 配置 / 模拟或源码证据与结论，未实测项目清楚标注。
- [ ] 最终选择三个真正想深入的方向，并能说明兴趣来自哪次实验或使用体验。

本轮完成后，再依据这些证据安排专项学习或讨论开源项目。
