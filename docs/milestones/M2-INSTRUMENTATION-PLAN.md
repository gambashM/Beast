# M2 Instrumentation Plan (v2 — owner-amended 2026-12-17; PLAN ONLY)

Purpose: make the distributed path measurable before further placement
tuning. Anchors cite real paths in pinned llama.cpp `77d428cd108ce44220489bd8539ee296d18db498`;
items marked *proposed* need a spike before commitment. Language split per
ADR-0002: Rust for orchestration/telemetry/scheduling/storage/APIs; native
C/C++/CUDA/Metal for kernels and in-engine probes. Reference repos stay
read-only; Strata/MacSeek/Splash are idea sources only.

Isolation rule (owner): M2 native work happens in an isolated Beast
worktree/fork at the pinned revision; the original llama.cpp reference build
(`C:\Beast\llama.cpp`, `build-beast-cu135-fixed`) stays unchanged.

## 1. Timing — independent phase measurements (owner amendment)

Do NOT reuse overwritten llama.cpp timing fields as independent
measurements. Known contamination: `t_load_us` is overwritten at first eval
(`src/llama-context.cpp:1161-1165`); `common_perf_print`
(`common/sampling.cpp:560`) therefore cannot separate load from prefill.

Eight independently measured phases, each with its own start/end capture:

1. Model metadata loading (GGUF header/tensor list; the
   `no_alloc`+`LOAD_MODE_NONE` path already exercises it —
   `common/fit.cpp:69-71`).
2. Weight allocation (buffer creation per device; anchor: buffer alloc in
   `load_tensors`, sizes already logged per device).
3. Weight loading + RPC transfers (anchors: `ggml_backend_rpc_buffer_set_tensor`
   `ggml/src/ggml-rpc/ggml-rpc.cpp:1051`; hash-cache path `:1031-1036`).
4. Graph construction + reservation (`llama_context::sched_reserve`
   `src/llama-context.cpp:949`; split counts `:1046`/`:1074`).
5. Prefill (first forward on the prompt batch).
6. Time to first token (prefill end → first sampled token).
7. Subsequent decode (per-token boundaries; aggregate counters lightweight).
8. End-to-end wall time (process spawn → exit, from the Rust runner).

Capture points are additive native timestamps emitted as buffered records
(§3); the Rust layer joins them to run phases. No phase may be derived by
subtracting an overwritten field from another.

## 2. Numerical correctness — moved EARLY (owner amendment)

Basic numerical correctness diagnostics are part of **M2-0**, not a late
milestone. Deterministic comparison harness across configurations
(e.g. CPU-only vs CUDA-assisted vs distributed; arm 1 vs arm 2) comparing:

- input token IDs (via `llama-tokenize` parity first),
- first-token logits,
- top-k token IDs and scores,
- EOS rank and score,
- greedy generated token sequence,
- NaN/Inf detection on logits/activations at checkpoints.

Tolerances: appropriate for heterogeneous CPU/CUDA/Metal execution —
**bit-identical logits are NOT required across backends**; define
per-quantity tolerances (e.g. top-k set equality plus score deltas within a
declared bound) and record the chosen tolerances in the harness config.
Verified-flag-only rule stays for user-facing diagnostics: no logits-dump
flag exists in llama-completion; the harness uses an in-engine probe
(*proposed*, M2-0) or the server path. EOS suppression remains diagnostic
only and never establishes correctness.

## 3. Instrumentation overhead constraints (owner amendment)

- Configurable; **disabled by default**. Every probe compiles/runs in the
  uninstrumented configuration unless explicitly enabled.
- No unnecessary device synchronization (no `cudaDeviceSynchronize` /
  blocking waits injected into hot paths).
- Native backend timing mechanisms where available (CUDA events, Metal
  counters, `std::chrono` on CPU path).
- CPU submission time distinguished from actual GPU execution time
  (enqueue timestamp vs completion timestamp).
- Clock handling: Windows and Mac clocks are NOT synchronized; per-node
  timestamps carry node id + monotonic clock + wall clock, and cross-node
  intervals are computed only from a declared reference (e.g. RPC request
  round trips measured on the originating node), never by naive subtraction.
- Telemetry is BUFFERED (append-only batches flushed at phase boundaries /
  process end), never synchronous per-operation logging.
- Overhead measured against an uninstrumented build of the same revision
  (same workload, A/B, recorded in BENCHMARKS.md per repo rules).
- Aggregate counters lightweight (atomics/relaxed); detailed per-op tracing
  is opt-in and off in all scheduled runs.

## 4. Cache telemetry — six classes, never conflated (owner amendment)

1. **RPC persistent tensor transfer cache** — anchor: `rpc_use_hash_cache` /
   `rpc_set_tensor_from_cache` (`ggml-rpc.cpp:1031-1036`); counters for
   hits/misses/bytes are the gap.
2. **OS file/page cache** — process-window IO counters (Windows) joined to
   token boundaries in Rust; not attributable in-engine without a spike.
3. **Runtime MoE expert residency/cache** — which experts/layers are
   resident vs streamed; anchors: routing state `topk_of`/`comp_row_of`
   (`src/models/deepseek41.cpp:956-957`), expert tensors (`:212`),
   `-ncmoe` overrides (`common/common.h:1314-1329`).
4. **Engram lookup/cache** — lazy engram (`src/llama-model-loader.h:70`,
   `src/models/deepseek41.cpp:163`); lookups, hits, bytes.
5. **Prompt-prefix cache** — context-level prompt cache state at decode
   start (fields to verify in spike — *proposed*).
6. **KV cache allocation and reuse** — per-device allocation (load-log
   anchors exist) and reuse counters (*proposed*).

Each class gets its own counters and its own schema field; reports must not
sum across classes.

## 5. Memory telemetry — categories (owner amendment)

Distinguish, per device: mapped virtual address space; committed memory;
resident physical pages; dedicated VRAM (CUDA); unified memory (Metal);
compute scratch; temporary staging allocations. **Mapped model size is not
resident memory** (experiment B: 128910 MiB engram mapped ≠ resident).
Anchors: `llama_get_memory_breakdown` per-buffer-type accounting
(`common/fit.cpp:85-110`, `common_memory_breakdown_rows` `:1006+`);
`common_memory_breakdown_print` output format already separates
model/context/compute. Mapped vs resident split needs OS-level paging
counters per process window (Rust side) plus buffer-usage flags in-engine.

## 6. Other metrics (carried from v1, anchors unchanged)

- Per-layer/per-op latency: *proposed* (spike; backend timer hooks).
- Graph split/sync overhead: `sched_reserve` splits `src/llama-context.cpp:1046/1074`,
  copies `ggml_backend_sched_get_n_copies` (logged `:1135`),
  `resolve_fused_ops` (HC pre/post cross-device disables observed in
  experiment B). Whether splits change between arms is measured, not assumed.
- RPC round trips/bytes: `ggml_backend_rpc_graph_compute`
  (`ggml-rpc.cpp:1388`), `RPC_CMD_COPY_TENSOR` (`:242-247`, `:330`); RPC
  caps `host_buffer=false` (`:2992-2993`).
- Placement ground truth: device order (`src/llama.cpp:180-184`,
  `:275-276`), split formula (`src/llama-model.cpp:1962-1971`), `-ncmoe`
  (`common/common.h:1314-1329`); M2-0 emits this as machine-readable
  placement JSON at load time.
- SSD bytes/token: page-fault/IO counters per token window (Rust join);
  in-engine attribution *proposed*.

## 7. Revised sequencing (owner amendment; each step gated)

Every submilestone ships with explicit acceptance criteria and regression
tests (fixture-based where possible; repo rule: automated test or explicit
manual-only marking).

- **M2-0** — isolated Beast native-engine worktree/fork at the pinned
  revision (reference build untouched); structured model/tensor placement
  telemetry (JSON at load); independent phase timing (§1); basic numerical
  correctness diagnostics (§2); Rust telemetry schema, ingestion and tests.
  Acceptance: placement JSON matches the source-derived prediction for the
  1:5 split (CUDA 1–7 / RPC 8–39+output); phase timings sum-consistent with
  wall time; correctness harness runs deterministic prompts with declared
  tolerances; `cargo test` + native tests green; overhead of M2-0 probes
  measured vs uninstrumented build.
- **M2-1** — RPC message counts, bytes, round trips, persistent tensor-cache
  telemetry (§4.1). Acceptance: counters reconcile with observed transfer
  volumes on a monitored short run; hash-cache hit/miss distinguished.
- **M2-2** — scheduler graph splits, copy attribution, synchronization and
  backend execution latency (§6). Acceptance: split counts and copy bytes
  recorded per arm; tests H2 with data instead of assumption.
- **M2-3** — expert routing, runtime expert residency, SSD reads, engram
  attribution (§4.3-4.4, §6). Acceptance: per-token expert-hit histogram +
  SSD bytes/token on a monitored run; tests H3.
- **M2-4** — CPU/GPU overlap, idle-time attribution, detailed numerical
  comparison (§2 full battery), instrumentation overhead evaluation (§3).
  Acceptance: overhead report vs uninstrumented build within a declared
  bound; cross-node clock methodology documented and tested.

No submilestone starts without owner approval of the previous exit (ROADMAP
gate). No kernel work during M1B.