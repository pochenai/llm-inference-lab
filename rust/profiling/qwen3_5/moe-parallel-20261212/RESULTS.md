# Shared/routed MoE CUDA Graph overlap

## Result

The decode graph now runs each layer's shared MoE branch as a child graph on an
alternate stream while the routed branch runs on the main stream. A fork event
orders both branches after post-normalization; a join orders merge and the next
layer after both branches. The child graph uses fixed private buffers, with a
device-to-device copy for each layer's normalized input.

On the RTX 6000D, three rotated independent Rust processes per variant measured
the same BF16 B1, 32-token repeated-input, 8-output workload. Each process used
two warmups and three measured samples. CPU affinity was pinned to 24–31, which
`nvidia-smi topo -m` reports local to GPU 0.

| Engine | Prefill ms | Decode ms/token | E2E, 8 outputs ms |
| --- | ---: | ---: | ---: |
| Rust CUDA Graph, serial MoE branches | 31.748 | 7.637 | 85.200 |
| Rust CUDA Graph, parallel MoE branches | 31.760 | 7.476 | 84.156 |
| SGLang 0.5.9 CUDA Graph | 68.717 | 7.024 | 117.914 |

Parallel branches reduce Rust decode by 2.1% and E2E by 1.2%; prefill is
unchanged. Rust E2E is 28.6% below the fresh SGLang result, while decode remains
6.4% slower. These results do not establish decode parity. Rust includes full
logit D2H, finite-value validation and host token feedback; SGLang uses GPU
sampling. Both use CUDA Graph for decode and eager prefill. SGLang uses Triton
attention, FP32 SSM, and the default MoE configuration.

All six Rust processes generated the same eight token IDs. The tiny-model graph
versus eager logits test and the existing Qwen3.5 suite passed (22 tests); the
new gated child-graph ownership test passed separately. A real-model smoke run
also completed with matching greedy token IDs. The full real-model independent
logit reference was not rerun for this graph-only scheduling change.

## Reproduction

Run `compare_native.py` for the rotated Rust serial/parallel matrix and
`compare_sglang.py` for three fresh SGLang graph processes. The scripts preserve
raw JSONL, stdout/stderr and exact commands in `native-metadata.json` and
`sglang-metadata.json`. Binary hashes are recorded there; the binaries themselves
are ignored by Git.

The earlier scratch-layout failure in `parallel-smoke-scratch-layout-failure.log`
was fixed by reserving the same scratch slots as the serial warmup. The retry,
which is now passing, is in `parallel-smoke.log`.
