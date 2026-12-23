# M2-1 Status — RPC transport telemetry (IMPLEMENTED + loopback-validated)

Authorized 2026-12-18 ("M2-0 Acceptance and M2-1 Authorization"). M2-0 accepted
at runtime `9122105` / native `9c48d4d1e`. M2-1 implements RPC transport
instrumentation in the isolated Beast native engine; macOS + real-model
validation remain explicitly pending.

Scope guard honored: measuring the existing transport, not redesigning it. No
transport optimization, no worker-local loading, no M2-2, no Studio/Ubuntu/
speculative work, no large-model inference, oMLX untouched, reference repos
read-only, RPC protocol unchanged.

## A. Transport telemetry — DONE

Self-contained emitter inside the ggml-rpc backend module
(`ggml/src/ggml-rpc/ggml-rpc-telemetry.{h,cpp}`) — no cross-DLL symbol exports,
M2-0 core untouched, separate `<telemetry>.rpc.jsonl` file (same schema),
merged by Rust. Disabled by default (`LLAMA_BEAST_TELEMETRY` gate); per-event
detail opt-in (`LLAMA_BEAST_TELEMETRY_DETAIL=1`).

Captured: RPC command type, request/response counts, bytes sent/received (wire
= 9-byte request header + 8-byte response header + payload), protocol overhead
vs tensor payload (counted separately), client-node round-trip latency (sum/
max/min/avg + 5-bucket histogram), transport errors, connection/reconnect
events, tensor upload/download traffic, remote graph-execution requests, remote
tensor-copy requests. Actual transport bytes distinguished from nominal tensor
sizes; failures counted as errors, never as complete transfers.

## B. Phase attribution — DONE (in-engine init/inference split)

The RPC backend cannot see llama-level phase names, so traffic is classified
against the first remote graph execution: before = one-time INITIALIZATION,
after = RECURRING INFERENCE (`init_bytes`/`inference_bytes`/`init_requests`/
`inference_requests`). The Rust layer further refines attribution by
correlating `rpc_snapshot` timestamps with M2-0 phase-record timestamps (same
node, same monotonic clock). Bytes-per-token is derived in the Rust benchmark
summary by joining RPC inference-phase bytes with token counts where available;
marked unavailable where token counts are unknown (never fabricated).

## C. Persistent RPC tensor cache — DONE

`rpc_set_tensor_from_cache` / `rpc_use_hash_cache` instrumented: lookups, hits,
misses, bytes avoided (hit), bytes transferred (miss). Explicitly the
persistent RPC tensor cache ONLY — not conflated with MoE expert / engram / KV
caches (noted in the record).

## D. Timing and overhead — DONE

Disabled by default; buffered; lightweight atomic aggregate counters; detailed
tracing opt-in; RTT measured on the ORIGINATING (client) node's monotonic clock
(`std::chrono::steady_clock`), no naive cross-node subtraction; RPC protocol
unchanged (observational only); no GPU/device synchronization added.

## E. Rust integration — DONE

`crates/beast-check/src/telemetry.rs`: `ingest_rpc`, typed RPC records
(header/summary/commands/cache/rtt/phase/snapshot/event), `validate_rpc_
consistency` (overhead == req*9+rsp*8; per-command sums == totals; cache
hits+misses == lookups; init+inference == bytes_sent; RTT avg == sum/count),
`rpc_benchmark_summary` (machine-readable per-node). `beast-check telemetry
--rpc-file <path>` wires it in. Missing RPC data reported unavailable, never
fabricated. 8 new fixture tests.

## F. Validation — DONE (loopback) + overhead measured

Local RPC loopback (`scripts/m2-1/validate-rpc-loopback.ps1`: ggml-rpc-server
+ allocation-free llama-fit-params client, no inference, no Mac): **24/24
checks PASS** — 161 req/rsp incl. 38 HELLOs, protocol overhead reconciles
exactly (2737 = 161*9 + 161*8), RTT captured (avg ~243 µs), init/inference
split correct (metadata-only run: inference_bytes=0, graph_compute=0),
disabled-run emits nothing. Rust ingest validated on the real loopback data
(consistency_issues: []).

Overhead (lightweight controlled workload, 3 runs each): telemetry ON median
687 ms vs OFF median 681 ms — within measurement noise (ranges overlap); the
workload is metadata-load-bound. Per-message aggregate cost (atomics, no
alloc/lock/sync) is negligible vs the ~243 µs network RTT. Definitive
heavy-RPC overhead requires an inference workload (pending owner approval).

Bugs found + fixed during validation: recursive-mutex EDEADLK in begin_run
("Resource deadlock would occur"); missing closing braces in rpc_header/
rpc_event/rpc_snapshot; run_id stability (now set once per process); HELLO
attribution (sent outside the dispatcher — now counted explicitly).

## Acceptance gates

- [x] Original reference repository + binaries unchanged.
- [x] RPC backend + server build (Windows, GGML_RPC=ON).
- [~] macOS Metal build procedure prepared (docs/m2/M2-1-MACOS-PREP.md +
      verified git bundle C:\Beast\beast-m2.bundle); Metal validation PENDING
      (no Mac access; Windows success does not establish Metal compat).
- [x] All existing Rust tests pass (132 total) + new RPC tests pass.
- [x] Loopback fixture validates instrumentation (24/24).
- [x] Instrumentation-disabled behavior unchanged (loopback + M2-0 fixture).
- [x] No additional synchronization introduced (atomics + buffered records).
- [x] M2-0 telemetry remains compatible (separate file, same schema).
- [x] Missing data represented as unavailable, never fabricated.
- [x] All native changes traceable to the pinned revision (BEAST-FORK.md).
- [x] Real-model verification explicitly pending (tensor-upload/cache/inference
      traffic under real weight transfer needs a model = owner approval).

## Commits

- Native fork (`C:\Beast\beast-engine`, branch `beast-m2`): `e2e6cf873`
  (M2-1 RPC telemetry), on `9c48d4d1e` + `c1fb5ee2d` (M2-0), upstream
  `77d428cd1`.
- Transfer bundle: `C:\Beast\beast-m2.bundle` (verified, head e2e6cf873).
- Runtime: see the M2-1 runtime commit (telemetry.rs RPC ingest + cli
  --rpc-file + loopback script + docs).

## Pending (owner approval / Mac required)

1. macOS Metal build + telemetry smoke-check (docs/m2/M2-1-MACOS-PREP.md).
2. Tensor-upload / cache hit-miss / inference-traffic validation under real
   weight transfer (large-model inference — separate owner approval).
3. Heavy-RPC instrumentation-overhead measurement (inference workload).