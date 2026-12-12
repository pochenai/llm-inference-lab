# Qwen3.5 BF16 benchmark evidence

Start with the [machine handoff and iteration log](../../engine/task.md).
The shared/routed MoE CUDA Graph overlap is now implemented and committed. The
current user priority is W11; remaining Qwen3.5 decode-parity work is deferred.
The overlap result and new-machine comparison are in
[`moe-parallel-20261212/RESULTS.md`](moe-parallel-20261212/RESULTS.md).

Latest matched Rust parallel CUDA Graph result is prefill31.760ms,
decode7.476ms/token and E2E84.156ms. Fresh SGLang graph measured
68.717/7.024/117.914ms. Rust E2E is faster, but decode remains about6.4% slower.
Per-iteration tables are paired comparisons; benchmark boundaries remain explicit.

## Evidence map

| Directory | Content |
| --- | --- |
| `cutile-0.5.0-20261109/` | Migration baseline and validation |
| `cuda-graph-20261108/` | Original graph comparison and SGLang configuration |
| `sglang-gap-20261108/` | Paired profiling and MoE overlap ablation |
| `replay-storage-20261108/` | Scratch storage deduplication |
| `expert-mma-20261108/` | BF16 expert MMA, raw GPU code/SASS evidence |
| `shared-gate-up-20261109/` | Shared fusion; failed B1-only variant retained |
| `router-vectors-20261109/` | Accepted scalar/router vector kernels |
| `skinny-projections-20261109/` | Rejected all-vector a/b and precision screen |
| `packed-ab-20261109/` | Accepted precision-preserving a/b packing |
| `frozen-weights-20261109/` | Capture-owned immutable weights and lifetime checks |
| `post-packed-profile-20261109/`, `post-frozen-profile-20261109/` | CPU attribution before/after frozen weights |
| `blocked-gqa-20261109/` | Blocked attention and old/new/fenced memcheck logs |
| `finite-scan-20261109/` | Latest accepted complete CPU finite scan |
| `expert-tile16-20261109/` | Rejected tile16 performance screen |
| `moe-parallel-20261109/probe/` | Passing child-node/dependency insertion prototype |
| `moe-parallel-20261212/` | Production shared/routed graph overlap, Gate lifetime check and fresh paired benchmarks |
| `validation-references/` | Small reference logits and SHA256 manifest |
| `reference-notes/` | Copied Qwen2 Tensor Core precedent used during this work |

Reports, raw JSON/JSONL/logs, commands, source snapshots/diffs, plots, SASS,
small extracted GPU-code images and Nsight reports are versioned.
SQLite exports and sidecars are ignored; derive them without a GPU when needed:

```bash
nsys export --type=sqlite --output=/path/to/report.sqlite /path/to/report.nsys-rep
```

Host executables named baseline/candidate/etc and temporary jit-store caches
remain ignored. Binary hashes identify the original runs; rebuild the appropriate
commit or recorded candidate patch on the replacement machine. Historical scripts
contain old absolute paths and should write new directories when rerun.

Full model weights, generated tiny weights, Python virtual environments and
build outputs are not included. Transfer/regenerate these separately. The CUDA
and GPU architecture, CPU NUMA affinity, SGLang/dependency versions and performance
tiles must be checked afresh; old numbers/CPU24-31 are not new-machine guarantees.

`parallel-design.md` is an unimplemented proposal. `frozen-weights-plan.md` records
historical reasoning for the implemented private weight type. Preserve rejected
experiments as evidence, not as alternate production defaults.
