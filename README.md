# LLM Inference Lab

An experiment-driven, learning-first roadmap for understanding LLM inference mechanisms, where they are implemented in real inference engines, performance trade-offs, and validation methods from model files to distributed serving.

## Roadmap

See the detailed [learning roadmap](roadmap.md) for goals, references, experiments, and acceptance criteria.

The Rust/cuTile engine runs Qwen2.5-0.5B-Instruct through Scheduler/Runner with
streaming greedy generation, sessions, reusable scratch and metrics. Packed GPU
batches support ragged prefill/decode, continuous batching, chunked prefill and
one-round submission-first overlap. Native BF16 is implemented.

W8 is Done. It groups the real-model kernel/execution optimizations starting at `52f19b0`:
KV-tile/GQA reuse, shape-based tile-size selection, fused operators, CTA traversal swizzling, split-KV decode
and optional Qwen decode CUDA Graphs. Multi-row BF16 projection tuning uses
Tensor Core-compatible tile shapes; generated SASS confirms the QKV HMMA path.
Measurements distinguish eager and Graph
modes; neither static-model latency nor fixed-cohort overlap establishes serving
throughput. W9 prefix reuse, shared KV ownership, LRU eviction and local cache-aware
routing are implemented. Runner/Engine cold/warm comparison results are recorded
in [the roadmap](roadmap.md#w9-runnerengine-prefix-cache-comparison--2026-11-01).

### Foundations: a working single-GPU inference engine (W1–W9)

| Week / unit | Brief content | Status |
| --- | --- | --- |
| 1 | [Model loader, formats, and storage](d1_model_formats/README.md) | ✅ Implemented |
| 2 | [Scheduler/Runner framework + minimal GEMM/ReLU MLP](rust/engine/README.md), 预备知识 [Nvidia cutile-rs tutorials](https://nvlabs.github.io/cutile-rs/main/index.html) | ✅ Baseline implemented |
| 3 | KVPool/KVContext, token-slot indirection, attention, and fused KV writes | ✅ Baseline implemented |
| 4 | CUDA Graph foundations, pooled workspace/replay, and mapped host output | ✅ SimpleMLP implemented; Qwen extension in W8 |
| 5 | Qwen2.5-0.5B-Instruct: operators, reference checks, scratch reuse, metrics and benchmark | ✅ Done |
| 6 | Continuous batching, chunked prefill and submission-first overlap | ✅ Fixed-cohort overlap A/B and Nsight validated; mixed arrivals pending |
| 7 | Native BF16 Qwen and mixed-precision execution | ✅ Done; real quantization is W13 |
| 8 | Qwen kernel/execution optimization: KV-tile/GQA reuse, M/N/K tile selection, HMMA QKV/down, fusion/swizzling, split-KV and CUDA Graph | ✅ Done; current-source prefill/decode SGLang comparison and Nsight/SASS validation |
| 9 | Radix prefix caching, shared KV lifecycle, and cache-aware routing | ✅ Done; local routing, shared prefix KV, LRU eviction and fixed-cohort cold/warm SGLang comparison complete |

### Advanced: modern models and distributed inference (W10–W16)

Develop each mechanism with small tensors or reduced configurations first, then
validate real checkpoint correctness, memory and performance on suitable rented
GPUs. Multi-GPU and PD experiments require the corresponding GPU allocation.

| Week / unit | Brief content | Status |
| --- | --- | --- |
| 10 | [Qwen3.5-35B-A3B BF16 text engine](rust/engine/examples/qwen3_5.md), target-specific state/operators, and single-GPU Runner | ✅ Done; random sampling is an optional TODO |
| 11 | Execution domains, model parallelism and replica routing | ✅ Done; TP/attention-TP/EP integrated with Runner + rank-local pools; physical 2-GPU NCCL (including 35B BF16), bandwidth, and TP=2 vs 2-replica controls validated |
| 12 | Prefill/decode disaggregation and whole-state handoff | ✅ Done; direct shard copy plan, pre-registered `HostStagingPool`, GPUDirect-ready `TransferBackend` + Mooncake TCP, Runner P/D roles, TCP control plane, failure tests, and physical 2-GPU PD validated |
| 13 | [Official Qwen3.5-35B-A3B-FP8 execution](rust/docs/w13.md) | ✅ Done; 33.26 GiB single-GPU / 18.50 GiB/GPU TP=2 EP=2, `1x128` dynamic act quant, MTP contract, CUDA Graph, PyTorch 2.8 FP8 (`cos=0.9990`) & W10 BF16 parity validated; decode GEMV follow-up 3.1× (`8.5 ms/tok` single-GPU Graph) |
| 14 | [Speculative decoding (built-in MTP)](rust/docs/w14.md) | ✅ Done; built-in 1-layer Qwen3.5 MTP (`K=3` default aligned with SGLang), non-destructive GDN intermediate snapshots + O(1) KV rollback, corrected rejection sampling, packed multi-request `B>1` + grouped MoE + `PackedGraph`; `B=1` `1.57×–1.72×` on code (`4.56 ms/tok`), honest low-accept regression (`0.85×` at `K=4`), `B=4` `648.9 tok/s` (`K=3` Graph, exceeding SGLang `644.9 tok/s`) & `409.1 tok/s` (`K=0` Graph) on RTX 6000D |
| 15 | [End-to-end load validation and integrated acceptance](rust/docs/w15.md) | ✅ Done; bounded admission (`Overloaded`), per-request cancellation (`CancelRequest`), non-blocking stream backpressure, `LeastLoadedPolicy` vs `CacheLoadAwarePolicy`, sustained Poisson mixed-arrival & cache-pressure benchmarks (`Qwen3.5-35B-A3B` & 2-replica `Qwen2.5-0.5B`), equal-resource 2×Unified vs 1P+1D Mooncake TCP control, mid-flight destination failure, single-request trace, ablation matrix & zero-leak invariants |
| 16 | [Local HTTP/SSE API and Codex integration](rust/docs/w16.md) | ✅ Done; `rust/server` Responses API subset over the unchanged engine (127.0.0.1, SSE), Qwen3.5 ChatML/XML tool adaptation, disconnect cancellation with zero-leak cleanup, direct-vs-HTTP parity (+2.6 ms TTFT overhead), and two real codex-cli 0.177.3 read/edit/test tool loops |

The main track (W1–W16) is complete: the modern BF16 text engine with its official FP8 path
(W13), parallel execution/PD, speculation, loaded serving validation (W15),
and a local HTTP/SSE API exercised through Codex (W16).
Qwen2.5-0.5B remains the regression baseline; the primary target is the BF16 text path of
Qwen3.5-35B-A3B, including its MoE and later MTP,
rather than adding many model families or the vision encoder.
[Scope and acceptance boundaries](roadmap.md#scope-complete-mechanisms-one-representative-implementation)
and [the proposed parallelism/PD architecture](design/parallelism_routing.md) separate
required mechanisms from future capabilities. Week labels are milestones, not dates.

The [W10 experiment](rust/engine/examples/qwen3_5.md) completes the BF16 greedy text engine,
reference checks, hybrid state budget and single-GPU Runner integration.
Temperature/top-k/top-p and seeded random sampling are deferred as an optional
TODO, outside W10 acceptance and the current TP/EP-to-PD critical path.
W13 adds the official FP8 checkpoint
against this baseline; INT4/AWQ/GGUF support is optional. FP8 alone does not make the
35B model fit a 24 GiB GPU.

## Current baseline

- W15 is complete on `1 × RTX 6000D` (`83.6 GiB`): closed concrete serving
  boundaries in `Scheduler` / `ModelRunner` (`max_in_flight_requests` admission
  cap, `RunnerCommand::CancelRequest` active/waiting drain, non-blocking
  `max_stream_buffer` backpressure, and `LeastLoadedPolicy` vs
  `CacheLoadAwarePolicy` with live destination load), ran sustained seeded
  Poisson mixed-arrival benchmarks (`Qwen3.5-35B-A3B` BF16 + 2-replica
  `Qwen2.5-0.5B` routing/chunk-budget/LRU-cache-pressure/destination-failure +
  equal-resource 2×Unified vs 1P+1D Mooncake TCP control + single-request 35B
  trace with K=3 MTP exact parity) with zero KV/accounting leaks, and published
  the integrated report in [w15.md](rust/docs/w15.md) (including honest dynamic-shape
  cuTile JIT tail-latency limits).
- W16 is complete: the new [`rust/server`](rust/server/README.md) crate exposes the
  unchanged engine through a localhost `POST /v1/responses` SSE adapter (explicit
  codex-cli 0.177.3 subset, Qwen3.5 ChatML/XML tool adaptation, bounded buffering,
  disconnect cancellation with zero-leak cleanup). Matched direct-vs-HTTP request:
  greedy text exact match, +2.6 ms TTFT / +14.8 ms total adapter overhead, ~22 ms
  cancel cleanup. Two real Codex read/edit/test tool loops (5 + 7 request rounds,
  4 + 6 tool executions) passed on a disposable repo; see [w16.md](rust/docs/w16.md).
  Follow-ups landed: MTP speculative decoding wired into continuous-batching
  serving (`--mtp-draft-steps`, live 35B 2.03× speedup, greedy token-exact) and
  multi-GPU TP/EP serving (`--tp-size/--ep-size/--devices`, NCCL or `--simulate`).
  The main roadmap track (W1–W16) is complete.
- W14 is complete on single RTX 6000D (83.6 GiB): built-in 1-layer MTP greedy
  speculative decoding for `Qwen3.5-35B-A3B` BF16 (sharing `LinearWeight<T>`
  for FP8 compatibility, default `K = 3` draft steps aligned with SGLang NEXTN)
  matches independent PyTorch 2.8 MTP (`max_abs = 0.000000`, `cos = 1.000000`
  across 3 chained steps on `tiny_mtp`), matches non-speculative 35B greedy
  output token-for-token across `K = 1..4`, rolls back hybrid GDN recurrent
  state via non-destructive per-step GPU snapshots (`conv_verify` /
  `delta_verify`) and O(1) KV truncation, validates corrected rejection
  sampling (`speculative::sampling`), and achieves **1.57×–1.72×** decode
  speedup on code (`4.56 ms/tok`, `219.1 tok/s` at `K = 4`; `5.01 ms/tok` at
  `K = 3`), **1.57×** on prose (`5.16 ms/tok` at `K = 2`), **2.05×** aggregate
  throughput at `B = 4`, and documents the low-acceptance inflection/regression
  (`0.98×` at `K = 3`, `0.85×` at `K = 4` on obscure multilingual words), and
  matches/beats SGLang 0.5.9 NEXTN `K = 3` CUDA Graph at `B = 1` E2E (`code`:
  `359.1` vs `356.3 ms`; `prose`: `378.0` vs `450.6 ms`; `low_accept`: `568.9`
  vs `581.1 ms`), and with packed multi-request execution (`compute_packed` /
  `compute_mtp_packed`), token-grouped MoE (`expert_mma_grouped`), GPU-checked
  argmax, batched 2-kernel GDN commit, and `PackedGraph` CUDA Graphs reaches
  **`648.9 tok/s`** at `B = 4, K = 3` (`394.5 ms`, exceeding SGLang `644.9 tok/s`)
  and **`409.1 tok/s`** at `B = 4, K = 0` (`92.3%` of SGLang Graph `443.0 tok/s`).
  See [w14.md](rust/docs/w14.md),
  [w13.md](rust/docs/w13.md), [w11.md](rust/docs/w11.md), [parallel validation record](rust/engine/README.md#qwen35-tensor-and-expert-parallel-correctness-baseline),
  and [Runner PD lifecycle](rust/engine/README.md#runner-pd-lifecycle).
- Unified `CausalModel::next_tokens`; Runner owns greedy generation, EOS/budgets,
  sessions and streamed text. Qwen executes ragged suffixes in one packed GPU forward.
- Independent reference logits/tokens and full/chunked KV checks; exclusive
  per-forward scratch is reused across decoder layers without zero fills.
- Scheduler observer plugins and `metrics` counters/gauges/histograms; optional
  structured tracing. No exporter or external monitoring service is installed.
- [Qwen benchmark](rust/engine/benches/qwen2.rs) uses fresh KV per sample and
  reports prefill/decode latency, tokens/s, scratch ownership and CUDA-pool peaks.
  A separate [Runner prefix-cache benchmark](rust/engine/benches/qwen2_prefix_cache.rs)
  compares cold/warm cohorts with measured reuse and computed-token checks.
  See the [engine guide](rust/engine/README.md) for runnable commands.

## W8: Qwen kernel and execution optimization — Done

This unit begins with commit `52f19b0d734c1526a3e5be9ee23df6d00f152829`.
It covers multi-query BF16 prefill attention MMA, K/V tile reuse across queries
and GQA heads, shape-dependent linear/pointwise tiles, bias/SwiGLU fusion, CTA traversal swizzling,
causal K-loop specialization, early V loads, FMA, exp2/FTZ and adaptive split-KV
decode. Shape-based tile-size selection groups input sizes into buckets and selects a tile configuration for each bucket;
CTA traversal swizzling remaps tile indices to improve cache reuse.
Kernel tile reuse is distinct from W9's cross-request prefix reuse.
Long BF16 decode reuses the prefill GQA/MMA and online-softmax computation, with
bounded split-KV packets and the same FP32 merge. Small BF16 forwards pack Q/K/V
into one launch; skinny decode down projections use split-K and reuse attention
scratch after its merge on the same stream.


Qwen's optional decode Graph uses the same Transformer stages as eager. Fixed
scratch/input buffers and dynamic GPU metadata allow request reordering and
history growth without recapture for the same batch size and KV-split count. Cache keys include
KV storage identity; cached graphs retain storage, never session row/slot leases.
Capture/JIT warmup is a cold-path cost. Prefill remains eager and Graph defaults off.

```bash
cargo run --manifest-path rust/Cargo.toml --offline --release -p engine --example qwen2 -- --model-dir MODEL_DIR --cuda-graph
cargo bench --manifest-path rust/Cargo.toml --offline --locked -p engine --bench qwen2 -- --model-dir MODEL_DIR --dtype bf16 --tokens 4096 --batch-size 1 --decode-steps 63 --warmup 2 --iterations 3 --gpu-feedback --cuda-graph
/usr/bin/python3 rust/engine/benches/qwen2_sglang_compare.py --model-dir MODEL_DIR --include-rust-graph --include-sglang-graph
```

The comparison driver builds optimized binaries, warms JIT/capture, runs B1/B2/B4
at 32/4096 initial tokens with 64 fixed outputs, and rotates independent process
order. GPU feedback avoids per-step token readback; final D2H/text decoding and
serving queueing are outside these static-model timers. Eager and Graph results
are reported separately, with raw samples and frozen binaries under the ignored
local `rust/profiling/qwen2/` directory. Numerical/lifecycle checks accompany the
measurements; BF16 reduction/fast-math choices can alter logits and argmax selections.

W8 is complete. Its frozen final comparison measured the W8 source against SGLang
in both eager and decode Graph modes at B1/B2/B4 and 32/4096 initial tokens.
The complete prefill/decode tables and measurement contracts are in the
[roadmap](roadmap.md#w8-final-current-source-benchmark-results); raw samples,
frozen sources/binary and validation are in the local [full report](rust/profiling/qwen2/w8-final-20261101-114737/matrix/RESULTS.md).
These static-model results predate the later Runner runtime/argmax changes and
have not been rerun with that code.

The 4K-input subset is below (Rust / SGLang, milliseconds). Parentheses show
Rust latency reduction versus SGLang in the same execution mode:
`(SGLang - Rust) / SGLang × 100%`.

| Batch | Eager prefill ms | Eager decode ms/step | CUDA Graph decode ms/step |
| ---: | ---: | ---: | ---: |
| 1 | 90.93 / 95.56 (↓4.8%) | 5.665 / 7.266 (↓22.0%) | 4.151 / 4.335 (↓4.2%) |
| 2 | 175.92 / 185.42 (↓5.1%) | 5.528 / 7.934 (↓30.3%) | 3.799 / 4.116 (↓7.7%) |
| 4 | 344.80 / 377.92 (↓8.8%) | 5.563 / 8.253 (↓32.6%) | 4.221 / 4.297 (↓1.8%) |

Rust uses optimized release code; both engines use BF16, two warmups, three measured
samples per process and three independent process repetitions. Modes are compared separately.
Graph replay accelerates decode; prefill remains eager. Clocks are unlocked; these
static-model results do not establish serving throughput or generation quality.

The final small-M tuning uses Tensor Core-compatible tiles for packed QKV and
split-K down, selected through private M/N/K policies. QKV SASS changes from SIMT
to `HMMA.16816.F32.BF16`; independent profiles lower QKV GPU time about 34% and
down+merge about 15%, with no new kernel or scratch Tensor. The earlier isolated
[B4/4K experiment](rust/profiling/qwen2/decode-b4-4k-20261101-110247/RESULTS.md)
records its own 5.1% decode wall-time improvement, hardware counters and rejected
candidates. That targeted percentage is separate from the final matrix above.
BF16 reduction/tile changes may alter logits and generated IDs; CPU/operator,
lifecycle and exact real-model eager/Graph checks accompany the implementation.

Runner-level prefix-cache benchmarks and the matched SGLang Engine comparison are
complete; see [the roadmap results](roadmap.md#w9-runnerengine-prefix-cache-comparison--2026-11-01). True quantization is planned in W13.

The benchmark is restored to **two Tokio workers**, retaining optimized argmax.
The latest requested B4 repeat remeasures **both Rust and SGLang in the same
window**, alternating engine order. Workload: BF16, 4096 input tokens/request,
2048 cached prefix tokens, 64 output tokens/request, overlap and CUDA Graph
enabled, no HTTP. Values are whole-cohort milliseconds, including prefill and
streamed text delivery, separate from model-only decode-per-step timing above.

| Batch | Rust, two workers (ms) | SGLang, remeasured (ms) | Rust vs SGLang |
| ---: | ---: | ---: | ---: |
| 4† | 454.31 | 455.88 | ↓0.34% |

Both engines use two warmups and five measured cohorts/process across three
processes. You reported closing other external programs before this final repeat;
a browser had been running during earlier measurements and could contend for GPU
resources. Values are medians of process means. The difference is smaller than
process variation: Rust means span 448.97–455.80 ms; SGLang 455.30–467.29 ms.
The earlier several-percent B4 gap did not reproduce; this is effectively close
on this workload, not evidence of a statistically significant Rust win. † Text
matches for 3/4 requests, so this is a fixed-budget comparison, not output equivalence.

The original short/long prefill/decode tables, cold/warm prefix-cache comparison,
previous runtime controls and their provenance remain in the
[roadmap](roadmap.md#latest-available-rustsglang-comparison).
See the [latest paired B4 report](rust/profiling/qwen2/sglang-b4-recheck-20261101/RESULTS.md).
Rust B1/B2 were not repeated in this B4 follow-up; SGLang auxiliary B1/B2 cases
are retained to preserve its original Graph capture buckets [1,2,4].


Graph cache counters report captures, replays, cached instances and retained
workspace bytes. This permanent storage is included in workspace in-use bytes;
KV row/slot release and in-flight scratch ownership are checked separately.
The [engine guide](rust/engine/README.md) documents the execution contracts.
Radix caching/routing is W9; true quantization is planned in W13.

## Optional extensions

- [Hierarchical KV/model-state caching](roadmap.md#hierarchical-kvmodel-state-caching):
  bounded GPU/CPU residency, asynchronous write-back/reload and safe eviction;
  revisit when measured prefix-recomputation costs justify a larger cache.
- LoRA: one adapter/merge experiment if needed; dynamic multi-adapter serving is
  outside the main acceptance checklist.
- Strata-style GPU/CPU/SSD weight or expert offload: a capacity-driven branch,
  separate from hierarchical KV/state caching.
- Context parallelism, heterogeneous/chunk-overlapped PD, or one shared storage
  backend only when the selected workload requires them. Custom RDMA, additional
  model families, multimodal input and orchestration platforms are not required.

See [the scope decisions](roadmap.md#scope-complete-mechanisms-one-representative-implementation)
for the distinctions and source references. Speculative decoding is now W14 in the
main track, not an unbounded list of optional algorithms.

## References
- https://github.com/patchy631/time-to-first-token
