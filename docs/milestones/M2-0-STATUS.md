# M2-0 Implementation Status (native instrumentation)

Authorized 2026-12-17 ("Close M1B and Begin M2-0"). M1B was closed with
limitations first (commit 72e988e, D-013); M2-0 implements the instrumentation
prerequisite for revisiting the controlled distributed comparison.

Scope guard: no numerical kernel rewritten; no large-model inference; no
M2-1; reference repositories read-only; oMLX untouched.

## A. Native engine isolation — DONE

- Isolated fork: `C:\Beast\beast-engine` (local clone of the pinned
  reference), branch `beast-m2` at upstream `77d428cd108ce44220489bd8539ee296d18db498`.
- Reference checkout `C:\Beast\llama.cpp` + its builds untouched (verified
  clean at the same revision).
- Separate build dir (`build-beast-msvc`) + distinct executable identities.
- `BEAST-FORK.md` records the upstream revision, the full Beast patch
  history, license/attribution preservation, and reproducible Windows +
  macOS build commands.

## B. Structured tensor placement telemetry — DONE (core + hooks)

- New `src/llama-beast-telemetry.{h,cpp}`: buffered, thread-safe, gated
  (`LLAMA_BEAST_TELEMETRY=<path>`; detail via `LLAMA_BEAST_TELEMETRY_DETAIL=1`),
  flushed on exit. No device synchronization added.
- Per-tensor placement hooks in `llama_model_loader::create_tensor` (both
  return paths): layer index, tensor name, class, quantization, size,
  assigned buffer type + device, local/remote (RPC buft detection), mapped
  (CPU_Mapped) vs allocated, lazy, and CPU-override flag (captured from the
  override loop). Aggregate summaries per device/class always accumulated.
- Rust validation (`crates/beast-check/src/telemetry.rs`) checks detailed
  records against source-derived expectations (the `llama-model.cpp` split
  logic) and reports mismatches.

## C. Independent timing instrumentation — DONE (library + bench)

Independent phases (legacy contaminated fields NOT reused):
- `model_metadata_load`, `weight_load` — `src/llama.cpp` (llama_model_load).
- `graph_construct_reserve` — `src/llama-context.cpp` (sched_reserve; graph
  construction + reservation are fused there, recorded as one phase; the
  separate graph_construct/graph_reserve stay UNAVAILABLE rather than
  fabricated).
- `prefill`, `decode` — `tools/llama-bench/llama-bench.cpp` (test_prompt /
  test_gen), the controlled measurement tool.
- Time-to-first-token from request submission and end-to-end request time are
  recorded by the Rust runner/wrapper (process + request boundaries), not by
  the contaminated engine fields. Async intervals are NOT assumed additive;
  the Rust layer validates structure only and marks missing phases
  unavailable.

## D. Basic numerical correctness diagnostics — DONE (core + bench capture)

- Opt-in (`LLAMA_BEAST_DIAG=<path>`) capture: input token IDs, first-token
  logits top-k (ids + scores), EOS rank + score, NaN/Inf detection, greedy
  token sequence.
- Wired into `llama-bench` test_prompt (first-token logits after the full
  prompt). Cross-backend comparison uses DECLARED tolerances
  (`DiagTolerances`: score_delta_max 1e-2, topk_overlap_min 0.9 by default);
  bit-identical logits across backends are NOT required.

## E. Native crash diagnostics — DONE (workflow + inspection checklist)

- `docs/m2/M2-0-CRASH-DIAGNOSTICS.md`: symbol-enabled diagnostic build,
  faulting-thread identification, native exception code collection, mini-dump
  backtrace workflow (no automatic full dumps), thread stack reserve/commit
  inspection, backend/graph context correlation, a source-inspection
  checklist (RPC dispatcher threads, graph/fused-op resolution, deepseek41
  graph — all HYPOTHESES, stack-trace-gated), and a prepared owner-approved
  reproduction experiment. No root cause claimed; no blind stack-size changes
  or exception suppression.

## F. Rust integration — DONE

- `crates/beast-check/src/telemetry.rs`: versioned schema (v1, matches
  native), JSONL ingestion, phase-timing validation (missing → unavailable,
  never fabricated; negative durations flagged), tensor-placement validation
  against source-derived expectations, numerical comparison utility with
  declared tolerances, native-exception re-export.
- `beast-check telemetry --file <jsonl> [--placement n_layer ngl ts_a ts_b
  ncmoe [dev0,dev1]] [--compare-diag <file>]` subcommand.
- Fixture-based regression tests (10 tests) cover ingest, phase availability,
  placement expectation/mismatch, and diag tolerance comparison.
- Instrumentation disabled by default; the Rust layer never fabricates.

## Acceptance gates status

- [x] Original reference repository + binaries unchanged (verified clean at
      77d428cd1; fork is a separate clone).
- [x] Isolated Beast engine builds on Windows — VERIFIED 2026-12-17/18: clean
      CUDA 13.5 / sm_75 build, 0 errors, ~38.6 min; ggml-cuda.dll 67 MB
      linked; exes match reference structure (thin exes + DLLs). Fork commits
      c1fb5ee2d (instrumentation) + 9c48d4d1e (timings/sccache) on branch
      beast-m2. NOTE: CUDA toolkit must be pinned via CUDAToolkit_ROOT=13.5
      (13.1 double-links the CUDA runtime → LNK2005); documented in
      BEAST-FORK.md.
- [~] macOS build procedure prepared (BEAST-FORK.md); Metal build validation
      on the actual Mac PENDING (no Mac access this session). Source is
      Metal-compatible (instrumentation uses only ggml_time_us + stdlib).
- [x] Existing Rust tests pass; new telemetry tests pass (124 Rust tests).
- [x] Lightweight fixture validates instrumentation — Rust fixtures done AND
      native end-to-end fixture PASSED (scripts/m2-0/validate-instrumentation
      .ps1: allocation-free llama-fit-params telemetry run → 1043 placement
      records + phases ingested by beast-check telemetry; disabled-run emits
      nothing). 15/15 checks pass.
- [x] Disabled instrumentation preserves behavior (all hooks gated; no-op
      when env unset — fixture confirms disabled run emits no telemetry).
- [x] Missing metrics represented as unavailable, never fabricated (fixture
      confirms prefill/decode reported unavailable on a metadata-only run).
- [x] All native changes traceable to the pinned revision (BEAST-FORK.md).
- [x] Remaining real-model verification explicitly identified as pending
      (crash reproduction + controlled comparison need owner approval).

## Build optimization (owner-directed, measured 2026-12-17/18)

- CUDA arch: SM75 only (CMAKE_CUDA_ARCHITECTURES=75) — keep it.
- Incremental isolation VERIFIED twice: one llama-library source edit = 9.6 s
  rebuild, ggml-cuda.dll NOT rebuilt (mtime frozen). ggml-cuda includes zero
  llama.h; llama core sources + llama.h are unity-build-excluded. Instrumentation
  changes stay in the ~10 s regime.
- Timings: cold ~38.6 min; incremental ~9.6 s; cached rebuild n/a (below).
- MSB8027 (src/llama.cpp vs src/models/llama.cpp): investigated, BENIGN —
  distinct outputs (llama.obj vs unity_6_cxx.obj), both upstream, no change.
- sccache v0.21.0 installed (official, SHA-256 verified). Measured: MSVC 19.50
  cl COMPATIBLE (standalone miss→hit); NVCC 13.5 NOT SUPPORTED; ggml's
  RULE_LAUNCH_COMPILE integration INEFFECTIVE (0 hits/0 misses, sccache absent
  from generated vcxproj). Build set to GGML_CCACHE=OFF for determinism.
  Details: BEAST-FORK.md "Compiler caching".

## Pending (requires owner approval / resources)

1. macOS Metal build validation (Mac access).
2. ~~Native end-to-end telemetry fixture~~ — DONE (fixture passes, see gates).
3. STATUS_STACK_OVERFLOW reproduction (large-model inference — separate
   owner approval; see M2-0-CRASH-DIAGNOSTICS.md §7).
4. Controlled 1:5 comparison (deferred to M2 per D-013).