# W16: Local HTTP/SSE Responses API + Codex Integration

A small localhost API adapter that exposes the existing engine
`Scheduler`/`ModelRunner` through the subset of the OpenAI **Responses API**
used by `codex-cli 0.177.3`, and validates it with a real Codex tool loop.
See [rust/docs/w16.md](../docs/w16.md) for the acceptance evidence.

## Layout

| Module | Responsibility |
| --- | --- |
| `src/protocol.rs` | Explicit request subset; named rejection of unsupported options |
| `src/template.rs` | Qwen3.5 ChatML rendering (text-only, non-thinking, XML tool format) |
| `src/toolparse.rs` | Incremental text-delta → text/tool-call parser (split-tag safe) |
| `src/events.rs` | Transport-independent Responses event state machine |
| `src/backend.rs` | `GenerationBackend` boundary over `Scheduler` (no engine changes) |
| `src/http.rs` | axum routing, SSE framing, bounded pump, disconnect cancellation |
| `src/setup.rs` | Qwen3.5 engine stack construction (shared with the live test) |
| `src/main.rs` | CLI server binary (127.0.0.1 only, no auth) |
| `tools/capture_codex.py` | Records the pinned client's real request shape |
| `tools/run_codex_check.sh` | Disposable-repo read/edit/test Codex acceptance run |
| `codex/config.toml` | Codex provider configuration; the directory doubles as `CODEX_HOME` (no secrets) |

Transport independence: engine execution produces text deltas; `events.rs`
maps them to protocol events; `http.rs` only frames SSE. Replacing the SSE
writer requires no model/scheduler changes (exercised by in-memory tests).

## Run

```bash
# Build (from the repository root)
cargo build --release --manifest-path rust/Cargo.toml -p server

# Serve Qwen3.5-35B-A3B BF16 on 127.0.0.1:8000
CUDA_ASYNC_SPIN_BUDGET_US=25000 rust/target/release/server \
  --model-dir /root/autodl-tmp/now/models/Qwen3.5-35B-A3B \
  --port 8000 --max-seq-len 32768 --max-rows 2 --max-in-flight 2 --cuda-graph

# Smoke test
curl -N http://127.0.0.1:8000/v1/responses -H 'content-type: application/json' \
  -d '{"model":"qwen3.5-35b-a3b","stream":true,"max_output_tokens":32,
       "input":[{"type":"message","role":"user",
                 "content":[{"type":"input_text","text":"Say hello."}]}]}'

# Codex acceptance (disposable repo, real read/edit/test tool loop)
bash rust/server/tools/run_codex_check.sh

# MTP speculative serving (single GPU; K draft steps per round, verify K+1).
# Admission reserves K extra KV positions; greedy output stays token-exact.
CUDA_ASYNC_SPIN_BUDGET_US=25000 rust/target/release/server \
  --model-dir /root/autodl-tmp/now/models/Qwen3.5-35B-A3B \
  --port 8000 --max-seq-len 32768 --max-rows 2 --max-in-flight 2 \
  --cuda-graph --mtp-draft-steps 3

# Multi-GPU serving: one process drives all TP/EP ranks.
# Physical NCCL (e.g. 2x RTX 4090 48 GiB, BF16 ~34 GiB/GPU with EP=2):
cargo build --release --manifest-path rust/Cargo.toml -p server --features nccl
CUDA_ASYNC_SPIN_BUDGET_US=25000 rust/target/release/server \
  --model-dir /root/autodl-tmp/now/models/Qwen3.5-35B-A3B \
  --port 8000 --tp-size 2 --attention-tp-size 2 --ep-size 2 --devices 0,1 \
  --max-seq-len 16384 --max-rows 2 --max-in-flight 2
# Single-GPU logical-rank simulation (validates partitioning, not NCCL):
rust/target/release/server --model-dir ... --tp-size 2 --ep-size 2 --simulate
```

Parallel-path limits (engine): no CUDA Graphs, no MTP speculation, no prefix
cache; `--attention-tp-size` defaults to `--tp-size`; `tp_size` must be
divisible by both attention TP and EP widths. TP changes FP reduction order,
so greedy text can differ from single GPU on arbitrary prefixes.

## Codex configuration

With the server running (above), use [`codex/config.toml`](codex/config.toml)
directly — its directory doubles as an isolated `CODEX_HOME`, so your personal
`~/.codex` stays untouched. From the repository root:

```bash
CODEX_HOME="$PWD/rust/server/codex" codex
```

Codex writes runtime state (`sessions/`, `log/`, …) into that directory; those
paths are gitignored, only `config.toml` is tracked. Keep `CODEX_HOME` outside
`/tmp` (a temp-dir home triggers a helper-binary warning).

Alternatives: merge the block below into `~/.codex/config.toml`, or copy it to
`~/.codex/local.config.toml` and use `codex exec -p local …` (`-p/--profile`
layers `$CODEX_HOME/<name>.config.toml` on top of the base config). There is
no flag for an arbitrary config-file path.

```toml
# ~/.codex/config.toml  (or $CODEX_HOME/config.toml)
# Pinned client: codex-cli 0.177.3. No secrets; the local server has no auth.

model = "qwen3.5-35b-a3b"
model_provider = "local"
web_search = "disabled"
sandbox_mode = "danger-full-access"
approval_policy = "never"

[model_providers.local]
name = "local engine"
base_url = "http://127.0.0.1:8000/v1"
wire_api = "responses"
supports_websockets = false
requires_openai_auth = false

# Keep the tool set inside the documented Responses subset: only `function`
# tools plus the `message_user` namespace of functions. These switches remove
# web_search / goals / view_image / subagent tools from client requests.
[agents]
enabled = false

[features]
goals = false
view_image = false
defer_async_user_messaging = false
```

Key points:

- `model` must equal the server's `--model-name` (default `qwen3.5-35b-a3b`);
  `base_url` must match `--port` and end with `/v1`.
- `wire_api = "responses"` selects `POST /v1/responses` + SSE (this server does
  not serve Chat Completions); `requires_openai_auth = false` skips login/API
  keys — the server has no token validation.
- The `[agents]` / `[features]` / `web_search` switches keep requests inside
  the implemented subset; without them the client sends `web_search` and
  subagent tools the server rejects with a named 400.
- `sandbox_mode` / `approval_policy` live in the config, so tool tasks need no
  CLI flags. `danger-full-access` is required in this container (bubblewrap
  cannot create user namespaces); on a normal host prefer `workspace-write`.
- Codex also writes its own runtime keys back into this file (`[tui]`,
  `[projects."…"]` trust, model-notification counters). They are harmless
  client state, not provider configuration; expect occasional diffs.

## Tests

```bash
# No GPU: protocol/template/parser/event unit tests + HTTP/SSE integration
# tests against an in-memory backend (framing splits, slow consumers,
# disconnect cancellation, limits, error mapping).
cargo test --manifest-path rust/Cargo.toml -p server

# Live GPU: matched direct-Runner vs HTTP/SSE request + cancellation cleanup
CUDA_ASYNC_SPIN_BUDGET_US=25000 cargo test --release --manifest-path rust/Cargo.toml \
  -p server --test live_compare -- --ignored --nocapture
```

## Scope

Local experiment only: loopback bind, no authentication, greedy decoding,
stateless full-history requests (`store: false`). WebSocket transport, public
hosting, full OpenAI coverage and hosted tools are outside W16.
