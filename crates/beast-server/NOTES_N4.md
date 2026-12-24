# N4 — `beast-server` (Swarm Lane 3)

Standalone OpenAI + Anthropic HTTP/SSE API server, decoupled from
`beast-native` via the async `InferenceBackend` trait
(`src/backend.rs`). Ships with a deterministic scripted `MockBackend`
so the full surface is testable with no GGUF. The production backend
plugs into `InferenceBackend::stream_generate`; dropping the returned
stream cancels generation.

Branch: `feat/n4-server` (off `origin/main` at `184e5f5`).
Scope: only `crates/beast-server/` was touched. Self-contained crate
with its own `[workspace]` table; run with
`cargo test --manifest-path crates/beast-server/Cargo.toml -j 4`.
`#![forbid(unsafe_code)]`. Deps: `axum 0.8`, `tokio 1`, `serde`,
`serde_json`, `blake3`, `futures-util`, `tokio-stream`.

## Steps

1. **Backend** (`src/backend.rs`): `ModelInfo`, `GenerateRequest`
   (carries `prefill_cache_hit` / `matched_prefix_tokens` telemetry),
   `GenerateEvent::{TokenDelta, ReasoningDelta, ToolCallDelta, Usage,
   Done(FinishReason)}`. `MockBackend` is scripted on prompt content:
   prompts containing `DSML` tool definitions yield reasoning + a
   `get_weather` tool call; `max_tokens` caps deltas with
   `FinishReason::Length`. Cancellation is real: generation runs on a
   spawned task feeding an mpsc; a failed send (receiver dropped)
   records a cancellation. Verified by `mock_drop_cancels_generation`.

2. **Encoding** (`src/encoding.rs`): `ds41_encoding` renderer aligned
   with the authoritative `tokenizer.chat_template` in
   `docs/native/deepseek41-tensors.json` (verified by extraction, not
   assumed): `<｜begin▁of▁sentence｜>`, `<｜System｜>` / `<｜User｜>` /
   `<｜Assistant｜>`, `Reasoning Effort:` header, `<think>`/`</think>`
   handling, DSML tool definitions on the leading system message and
   DSML tool-call blocks for assistant turns, `<tool_result>` user
   turns, `<｜end▁of▁sentence｜>` terminators.
   `allow_special = false` guard: every user-supplied string (content,
   reasoning, tool names/args, tool outputs) passes through
   `escape_special`, which inserts U+200B before the closing `>` of any
   `<｜…｜>` / DSML / think / tool_result span, so injected special
   tokens can never reach the tokenizer as specials. Adversarial tests
   prove injected `<｜System｜>`, `<｜end▁of▁sentence｜>`, `<think>`,
   DSML and `<tool_result>` spoofs are neutralized. `DeltaParser`
   incrementally splits arbitrary chunk boundaries into reasoning /
   content / structured tool-call JSON (string and JSON parameters).

   Deviations from the full Jinja template (speculation where the
   template was not re-implemented): consecutive-user merging,
   tool-result reordering by `tool_call_id`, `task`/`latest_reminder`
   roles and `response_format` are not rendered; message order is
   preserved as supplied. Special tokens are textual markers in the
   template — they do not appear in the GGUF vocab table (verified),
   so the guard is text-based, matching how the native tokenizer
   partitions on special text only when `parse_special` is on.

3. **Cache** (`src/cache.rs`): `TurnTokenCache`, in-memory LRU over
   incremental BLAKE3 hashes (`h_i = blake3(h_{i-1} || normalized_turn_i)`,
   version-tagged seed). `lookup` returns the longest cached
   turn-prefix match (`matched_prefix_tokens`, `prefix_hash`) and
   falls back to the last matching turn boundary on divergence; hit /
   miss counters are exposed via `CacheStats`. Tests cover identical
   prefix hits on turn 2, mid-conversation divergence, misses, and
   bounded LRU eviction.

4. **Routes + binary** (`src/routes.rs`, `src/bin/beast-server.rs`):
   `GET /health`, `GET /metrics` (JSON, or Prometheus text via
   `?format=prometheus` / `Accept: text/plain`), `GET /v1/models`,
   `POST /v1/chat/completions` (streaming SSE `data: {...}\n\n` ending
   `data: [DONE]`, with `reasoning_content`, `tool_calls`, `usage`,
   `stop`/`temperature`/`top_p`/`max_tokens`), `POST /v1/messages`
   (streaming SSE `message_start` → `content_block_start`/`_delta` for
   `thinking`/`text`/`input_json_delta` → `content_block_stop` →
   `message_delta` → `message_stop`). Optional `--api-key`
   (Bearer or `x-api-key`), `--listen 0.0.0.0:8080`, `--model-id`;
   graceful shutdown on SIGINT/SIGTERM.

## Tests

26 tests, all executed and passing:

- Unit (15): backend scripting + drop-cancellation; renderer format
  (thinking/chat modes, DSML calls, tools in system); adversarial
  special-token escaping; incremental parser across chunk boundaries
  (incl. multi-byte markers); cache hit/divergence/miss/eviction and
  incremental-hash stability.
- Integration (11, `tests/api.rs`, real axum over loopback TCP with
  the raw socket client converted to async tokio to avoid blocking
  the test runtime): health/models, OpenAI non-streaming
  (text + reasoning + tool calls) and streaming (`[DONE]`), Anthropic
  non-streaming (thinking + text + tool_use) and streaming event
  sequence, `TurnTokenCache` prefix hit on turn 2 via `/metrics`,
  adversarial injection served-but-escaped, API-key auth, and client
  disconnect mid-stream cancelling the backend exactly once.

Verification gate run 2026-12-24: `cargo test -j 4` (26 passed),
`cargo clippy --all-targets -- -D warnings` (clean),
`cargo fmt --check` (clean), `git grep -i "matan"` (no matches),
`git status` shows only `crates/beast-server/`.

## Known limitations / next steps

- `MockBackend` is the only backend; wire the production inference
  backend behind `InferenceBackend` when N3-3/N3-4 land.
- `matched_prefix_tokens` is a word-count estimate, not a real token
  count (no tokenizer in this crate by design).
- SSE `Usage` events are consumed into metrics but only emitted on
  the OpenAI path when `stream_options.include_usage` is set.
