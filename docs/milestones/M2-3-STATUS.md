# M2-3 Status — Expert / Engram / SSD-IO telemetry (IMPLEMENTED + loopback-validated core)

Authorized 2026-12-18 ("M2-2 Acceptance and M2-3 Authorization"). M2-2 accepted
at native `16155e676` / runtime `131ec5a`. M2-3 measures MoE expert selection
locality, Engram access, and OS-level SSD/page-fault I/O across init/prefill/
decode phases. macOS + real-model (inference) validation remain pending.

Scope guard honored: observation only — zero changes to expert routing,
placement, mmap/mlock, caching, prefetching, or model outputs; no new blocking
GPU/RPC sync; no llama.h / ggml-cuda changes (incremental build preserved);
disabled by default; oMLX untouched; reference repos read-only.

## Native engine (beast-engine, branch beast-m2)

Self-contained emitter `src/llama-beast-expert-telemetry.{h,cpp}` compiled into
the llama library (same DLL as the hook sites → no cross-DLL exports, no
llama.h/ggml-cuda changes). Writes `<telemetry>.expert.jsonl` (same schema
family), aggregate default / detailed opt-in.

### OS I/O sampling (platform-guarded, #ifdef _WIN32 / __APPLE__ / #else)
- Windows: `GetProcessIoCounters` (read_ops, read_bytes) +
  `GetProcessMemoryInfo` (page_faults, working_set_bytes); psapi linked.
- macOS: `getrusage(RUSAGE_SELF)` (major/minor faults) + `proc_pid_rusage`
  (disk_read_bytes, phys_footprint_bytes).
- Linux: `getrusage(RUSAGE_SELF)` (major/minor faults).

### Records (schema v1, kinds expert_*)
- `expert_header`: n_layers, n_experts, n_experts_used, is_moe, engram_present,
  mmap_total_bytes, expert_tensor_bytes_est, mode, platform, run_id.
- `expert_io_phase`: init/prefill/decode boundaries — duration, n_tokens,
  OS deltas (read_ops/read_bytes/page_faults/working_set or phys_footprint or
  faults), derived read_bytes_per_token (0 for init).
- `expert_layer`: layer_id, phase, device, n_tokens, n_selections,
  unique_experts, indices_host_accessible, compact expert_counts histogram
  (only when host-accessible).
- `expert_engram`: engram_present, mapped_bytes, lookup_count, device.
- `expert_summary`: totals (selections, unique experts, read_bytes, page_faults,
  engram_present, host-accessible layers).
- `expert_step` (detailed opt-in): per-step I/O deltas + selected experts.

### Loopback-validated (init phase)
The model-load hook (expert_begin_phase("init") + post-load header/engram +
expert_end_phase) is validated by the RPC loopback (allocation-free
llama-fit-params, no inference):
- expert_header: n_layers=40, n_experts=384, n_experts_used=6, is_moe=true,
  engram_present=true, platform=windows.
- expert_io_phase init: read_bytes=5,868,381 (5.8 MB), read_ops=1431,
  page_faults=42950 — NON-ZERO OS I/O confirmed.
- Rust ingest: consistency_issues [] (with M2-1 rpc [] + M2-2 sched []).

## Live-wiring status (honest)

- **INIT phase (model load): WIRED + loopback-validated.**
- **PREFILL/DECODE OS-I/O + expert_layer (expert selection): emitter API +
  Rust ingestion fully support them; LIVE wiring PENDING.** The decode hot
  path / graph-build sites require an inference run to validate, and no small
  local MoE GGUF exists for a smoke check (owner prohibits large-model
  inference). Shipping unvalidated decode-hot-path code was deliberately
  avoided. Real MoE routing is device-resident (ggml_argsort_top_k →
  selected_experts, no host copy), so expert histograms are
  host-inaccessible in production (`indices_host_accessible=false`); locality
  is validated via Rust fixtures (synthetic histograms).

## Rust runtime (crates/beast-check)

`telemetry.rs`: `ingest_expert` + typed records (ExpertHeader/ExpertIoPhase/
ExpertLayer/ExpertEngram/ExpertSummaryRec/ExpertStep),
`validate_expert_consistency` (layer selection sums, unique_experts == histogram
entries, read_bytes_per_token reconciliation, init==0, summary total == phase
sum, is_moe == (n_experts>0)), `expert_locality` (80/90/95% working-set
coverage + experts_needed + expert_fraction + estimated_gb + top-expert/top-
decile skew), `expert_benchmark_summary` (Studio-ready phase breakdown +
locality + flags). CLI: `beast-check telemetry --expert-file <path>`. 8 new
fixture tests. Backward-compatible with M2-0/M2-1/M2-2.

## Validation & overhead

- Rust: 146 tests total (134 lib incl. 8 expert + 10 e2e + 2 functional);
  clippy `-D warnings` clean.
- Working-set math verified: 8 experts (500/300/25×6) → 80%→2, 90%→5, 95%→7
  experts; estimated_gb correct.
- Non-MoE/non-Engram graceful: is_moe=false → locality null, flags correct.
- Loopback: expert.jsonl consistency_issues [], non-zero OS I/O.
- Backward compat: M2-0 fixture 15/15, M2-1 loopback 24/24, M2-2 sched [].
- Overhead (fit-params model-load path, 3 runs each): OFF 429 ms / AGGREGATE
  440 ms (+2.5%, within noise) / DETAILED 469 ms (+9%, detailed writes more
  records across all emitters; smaller fraction on longer real runs).
- Incremental build: ggml-cuda NOT rebuilt for src/-only changes (verified:
  touch llama.cpp → 8.7 s, ggml-cuda.dll timestamp frozen, llama.dll relinked).

## Acceptance gates

- [x] Reference repo + binaries unchanged.
- [x] Beast engine builds (Windows, CUDA 13.5); no llama.h/ggml-cuda changes.
- [~] macOS portability: OS I/O guarded (#ifdef); Metal build pending Mac.
- [x] Rust tests pass + new expert tests pass; clippy clean.
- [x] Loopback validates expert.jsonl (consistency [], non-zero OS I/O).
- [x] Disabled instrumentation unchanged; no new blocking sync.
- [x] M2-0/M2-1/M2-2 compatibility preserved.
- [x] Missing data unavailable, never fabricated.
- [x] Native changes traceable (BEAST-FORK.md).
- [~] Prefill/decode + expert-selection LIVE wiring pending inference validation.

## Limitations / pending

1. Prefill/decode OS-I/O + expert_layer live wiring (requires inference
   validation; no small MoE model for smoke check).
2. Expert histograms host-inaccessible for real (device-resident) routing —
   locality validated via fixtures; production locality needs a host-copy
   boundary or M2-4+ work.
3. Engram mapped_bytes/lookup_count (loader lazy table is private; lookup site
   not hooked) — recorded as 0; engram_present is accurate.
4. macOS Metal build + telemetry validation (Mac access).
5. expert_tensor_bytes_est is a documented rough estimate (hparams × nominal
   bytes/param) — locality estimated_gb is order-of-magnitude.

## Commits

- Native fork (beast-engine, beast-m2): M2-3 commit `f829f2598` (see git log).
- Runtime: M2-3 commit `a22e1d9` (telemetry.rs expert + cli --expert-file + docs).

---

## M2-3b addendum (2026-12-18) — prefill/decode OS-I/O hooks + runbook

M2-3 accepted. M2-3b wires the accumulating prefill/decode OS-I/O phases into
the decode hot path so a real inference run captures SSD `read_bytes_per_token`
during prefill and decode, and adds a unified M2 validation runbook.

- **Native** (`beast-engine` `849d8d57b`): phase tracker in
  `src/llama-beast-expert-telemetry.{h,cpp}` (`expert_phase_begin/end/
  close_all`); `src/llama-context.cpp` `llama_decode` wraps `ctx->decode` with
  begin/end (gated) and `~llama_context` calls `close_all()` first. OS counters
  sampled only at phase open/close (per-step in DETAILED), never per token in
  aggregate. init `expert_io_phase` now also carries `duration_ns`. No
  llama.h/ggml-cuda changes (ggml-cuda.dll timestamp frozen).
- **Validated**: build clean; M2-1 loopback 24/24; M2-0 fixture 15/15; expert
  init phase emits `duration_ns` (322 ms) with `consistency_issues: []`.
  Prefill/decode hooks compile-verified; record layout matches the Rust fixtures
  (which already validate prefill/decode `read_bytes_per_token`).
- **Runbook** (`docs/m2/M2-VALIDATION-RUNBOOK.md`): Mac M4 Pro build/smoke
  (`__APPLE__` getrusage + proc_pid_rusage) + real-inference capture
  (Windows+CUDA local RPC peer, then Windows+Mac) feeding `beast-check` for the
  unified baseline (RPC RTT/bytes, sched splits/sync, prefill/decode SSD
  `read_bytes_per_token`).
- **Runtime**: `2f90023` rustfmt 1.11.0 normalization (mechanical, pre-existing
  drift) + this runbook/PROGRESS update.
- **M2-3b hotfix** (`beast-engine` `b7955bb96`): macOS `__APPLE__` compile fix
  in `expert_sample_io` — `struct proc_rusage`/`RUSAGE_INFO_V0` -> complete
  `struct rusage_info_v2`/`RUSAGE_INFO_V2`; added `<unistd.h>`. **macOS Metal
  build PASSED** (owner, §1.3).
- **M2-3b llama_process hook fix** (`beast-engine` `0679cac34`): completion
  decodes via `llama_process` (not `llama_decode`), so the M2-3b phase hooks
  were missing from that path (prefill/decode never captured). Added the gated
  `expert_phase_begin/end` to `llama_process` (DECODE only). Found via §2a.
- **§2a capture** (Windows+CUDA0, `-ngl 20`, mmap, AGGREGATE, owner-approved):
  prefill hook VALIDATED (227 tokens, 642 ms/token SSD-bound). Windows mmap
  `read_bytes=0` (GetProcessIoCounters counts ReadFile, not mmap page-ins) ->
  `page_faults` (23.8 M) is the Windows SSD proxy (owner: accept, no ETW; macOS
  keeps `ri_diskio_bytesread`). Model is EOS-first (decode needs `--ignore-eos`).
  Sched validated (n_splits=44, n_nodes=11152, submission 145.6 s vs sync_wait
  2.6 ms, fused-op HC-post layer-20 GPU/CPU-boundary mismatch correctly caught).
- **Bundle**: `C:\Beast\beast-m2.bundle` head `0679cac34` (M2-0..M2-3b+fixes).
- **BEAST_EXPERT_TRACE_READBACK**: DEFERRED — a host readback of
  `selected_experts` (device-resident argsort) needs a blocking GPU->CPU copy on
  the hot path or invasive ggml-cuda/graph changes; not wired in M2-3b.
- **Done**: §1 macOS Metal build PASSED. §2a prefill capture (Windows mmap ->
  `page_faults` SSD proxy; `read_bytes=0` inherent).
- **Still pending**: §2a-decode re-run with `--ignore-eos` (real 16-token decode
  phase); §2b Windows+Mac distributed (owner confirms Mac RPC worker up, oMLX
  unloaded); expert_layer live wiring; engram mapped_bytes/lookup_count.
  M2-4 NOT started.