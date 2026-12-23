# M2-2 Status — Graph scheduling + execution telemetry (IMPLEMENTED + loopback-validated)

Authorized 2026-12-18 ("M2-1 Acceptance and M2-2 Authorization"). M2-1 accepted
at native `e2e6cf873` / runtime `a8e632c`. M2-2 instruments the existing ggml
scheduler + execution path BEFORE any optimization. macOS + real-model
validation remain explicitly pending.

Scope guard honored: measure the existing scheduler accurately. No transport
redesign, no scheduler optimization, no numerical-kernel/fusion-behavior
changes, no M2-3, no Studio/Ubuntu/speculative work, no large-model inference,
oMLX untouched, reference repos read-only.

## A. Graph scheduling telemetry — DONE

ggml-core-level emitter (`ggml/src/ggml-beast-sched-telemetry.{h,cpp}`),
separate `<telemetry>.sched.jsonl`, same schema family, merged by Rust.
Disabled by default; detailed per-split/per-compute opt-in
(`LLAMA_BEAST_TELEMETRY_DETAIL=1`).

Captured: graph construction/reservation (sched_reserve phase from M2-0 +
split result), graph node counts, graph split counts, backend/device
assignments (per-split backend device), operations per split (node ranges +
counts), tensor-copy operations (n_copies), scheduler allocation/reallocation
(split_events). Logical splits are distinguished from actual network transfers
(the M2-1 RPC emitter owns transfer bytes; the scheduler emitter does NOT
re-count them, and a split is never assumed to imply an RPC round trip).

Loopback-validated: 163 splits / 12296 nodes / devices [CUDA0, RPC0, CPU],
matching the source-derived 1:5 placement (CUDA layers 1–7, RPC 8–39) and
Phase D's ~12258 PP nodes.

## B. Transfer attribution — DONE (reuse, no double-counting)

Remote RPC transfer bytes/counts are the M2-1 emitter's counters (reused, not
duplicated). The scheduler emitter records logical split structure + n_copies
WITHOUT re-counting network bytes. CPU↔CUDA local copy byte-level attribution
and per-split op-level enumeration are recorded as node ranges/counts here;
byte-level local-copy attribution is a pending refinement (scheduler copy-path
instrumentation) — see Limitations.

## C. Synchronization + execution timing — DONE (submission ≠ execution)

Submission (the async `ggml_backend_sched_graph_compute_async` call) is
measured SEPARATELY from execution+wait (`ggml_backend_sched_synchronize`),
using the EXISTING synchronization boundaries. NO new blocking synchronization
is introduced. CPU submission is never presented as GPU execution time. RPC
request duration is the M2-1 emitter's GRAPH_COMPUTE round-trip. CUDA-specific
event-level execution timing (beyond the submission/sync split) is pending
(see Limitations) — it would require CUDA-event surgery in ggml-cuda.

## D. DeepSeek fused-operation diagnostics — DONE

`resolve_fused_ops` (src/llama-context.cpp) records structured diagnostics for
HC pre / HC comb / HC post / Flash Attention / top-k mask: requested vs
selected backend, enabled before/after, device mismatch, layer, fallback
reason. Fusion behavior is UNCHANGED (observation only); records are marked
"observed behavior only; not a performance/correctness claim."

Loopback-validated — EXACTLY reproduces the Phase D observations:
- HC pre: disabled, layer 8, requested RPC0, fused CUDA0, device_mismatch.
- HC post: disabled, layer 0, requested CPU, fused CUDA0, device_mismatch.
- HC comb / Flash Attention / top-k mask: enabled (ok).

## E. Phase attribution — DONE

M2-0 phases (init/metadata, weight_load, graph_construct_reserve, prefill,
decode) are preserved. M2-2 adds graph reservation detail (splits/nodes) and
the submission/execution split. Run/graph/split/node/connection identifiers
are preserved where applicable. No cross-machine timeline is synthesized
(per-node monotonic timestamps only; a validated clock-correlation
methodology would be required first — not done).

## F. Rust integration — DONE

`crates/beast-check/src/telemetry.rs`: `ingest_sched`, typed records
(SchedSummary/SchedSplit/SchedCompute/FusedOpDiag), `validate_sched_consistency`
(split node sums == n_nodes; n_splits matches; fused-op resolution invariant
enabled_after == !device_mismatch; non-negative compute counts),
`sched_benchmark_summary` (machine-readable, Studio-timeline-ready: per-node
timestamps + splits + fused ops preserved, nothing synthesized). CLI:
`beast-check telemetry --sched-file <path>`. 6 new fixture tests. Schema is
compatible with M2-0/M2-1 (same schema version, merged by the Rust layer).

## G. Validation — DONE (loopback + fixtures) + overhead measured

- RPC loopback (allocation-free fit-params client): scheduler telemetry
  produced and Rust-ingested with `consistency_issues: []`; fused-op
  diagnostics reproduce Phase D; M2-1 RPC still `consistency_issues: []`.
- Rust fixtures: 6 sched tests (ingest, consistency pass, split-node
  mismatch, fused-op inconsistency, missing-data unavailable, Studio-ready
  summary).
- Disabled instrumentation: no-op when LLAMA_BEAST_TELEMETRY unset (gated).
- M2-0/M2-1 compatibility: M2-0 fixture still 15/15; M2-1 loopback still 24/24.
- Overhead (fit-params, metadata-bound, 3 runs each): OFF 510 ms / AGGREGATE
  486 ms / DETAILED 499 ms medians — within measurement noise. Detailed mode
  produces ~10× more data (127 KB vs 12 KB sched.jsonl) without measurable
  wall-time cost on this workload. The per-token hot path (graph_compute /
  synchronize during decode) is NOT exercised by fit-params; definitive
  hot-path overhead requires an inference workload (pending owner approval).

## Acceptance gates

- [x] Original reference repository + binaries unchanged.
- [x] Beast engine builds (Windows, CUDA 13.5, GGML_RPC=ON).
- [~] macOS Metal build procedure unchanged from M2-1 (pending Mac access).
- [x] All existing Rust tests pass (138 total) + new sched tests pass.
- [x] Loopback fixture validates scheduler + fused-op telemetry.
- [x] Disabled instrumentation behavior unchanged.
- [x] M2-0 + M2-1 compatibility preserved (fixtures still pass).
- [x] No new blocking synchronization; submission ≠ execution.
- [x] Missing data unavailable, never fabricated.
- [x] All native changes traceable to the pinned revision (BEAST-FORK.md).
- [x] Real-model verification explicitly pending.

## Commits

- Native fork (`beast-engine`, branch `beast-m2`): `16155e676` (M2-2), on
  `e2e6cf873` (M2-1) + `9c48d4d1e`/`c1fb5ee2d` (M2-0), upstream `77d428cd1`.
- Runtime: see the M2-2 runtime commit (telemetry.rs sched + cli --sched-file
  + docs).

## Limitations / pending (owner approval / Mac / inference required)

1. CUDA event-level execution timing (beyond submission/sync split) — needs
   CUDA-event surgery in ggml-cuda; not done (risk to the verified CUDA build).
2. Local CPU↔CUDA copy byte-level attribution + per-split op-level (individual
   op names) enumeration — scheduler copy-path instrumentation; node ranges /
   counts are recorded now, byte/op detail pending.
3. Per-token hot-path overhead (graph_compute/synchronize during decode) —
   needs an inference workload (large-model inference, owner approval).
4. Scheduler dependency-wait time attribution — scheduler internals; pending.
5. macOS Metal build + telemetry validation (Mac access).
6. Real distributed inference (tensor-upload/cache/inference traffic) — owner
   approval.