# M2 COMPLETE — Native Telemetry Stack (placement / phases / RPC / scheduler / expert-IO)

**Status: M2 COMPLETE.** M2-0 → M2-3c implemented, validated, and accepted.
**M2-4 (CPU/GPU overlap) is DEFERRED** on telemetry evidence (sync-wait < 3% of
wall time — see below). This document archives the verified M2 baseline numbers
and the findings that steer M3+.

Upstream pin: `77d428cd108ce44220489bd8539ee296d18db498`. Beast fork
`C:\Beast\beast-engine` branch `beast-m2`, final M2 head `6cc818f36`. Bundle
`C:\Beast\beast-m2.bundle`. Runtime `C:\Beast\runtime` branch `master`.

## Milestones + validation status

| Milestone | What it measures | Validation |
|---|---|---|
| M2-0 | placement, phase timing, correctness diag | fixture **15/15** |
| M2-1 | RPC transport (RTT, bytes, connections, overhead) | loopback **24/24** |
| M2-2 | graph scheduling (splits, sync-wait, fused-ops) | loopback reproduces Phase D |
| M2-3 | expert / engram / SSD-IO phases (init/prefill/decode) | loopback (init) `consistency_issues: []` |
| M2-3b | prefill/decode OS-I/O hooks (via `llama_process`) + macOS hotfix | §2a-decode captured |
| M2-3c | opt-in expert-index readback + permanent MSVC `/STACK:16777216` | Physics Gate captured |

All instrumentation is gated (`LLAMA_BEAST_TELEMETRY`), observation-only, no
`llama.h` / ggml-cuda edits (Windows incremental build preserved, ggml-cuda.dll
frozen), macOS-portable (`#ifdef`-guarded OS I/O). Rust `beast-check`: **148
tests**, clippy `-D warnings` clean.

## Verified M2 baseline numbers

### §2a-decode — Windows + CUDA0, `-ngl 20 -ncmoe 40`, mmap, AGGREGATE
- **PP 1.61 tok/s** (227-token prompt), **TG 1.76 tok/s** (15 decode steps).
- **101,447 decode page-faults/token** (Windows mmap SSD proxy; `read_bytes=0`
  because `GetProcessIoCounters` counts ReadFile, not mmap page-ins).
- **submission 149.3 s vs sync_wait 49.3 ms** → graph submission/compute
  (SSD-paging-bound) dominates; explicit sync negligible.
- n_splits 44, n_nodes 11114, devices [CUDA0, CPU].

### §2b — Windows + Mac (distributed), `-ngl 40 -ncmoe 40`
- **PP 1.52 tok/s / TG 1.55 tok/s.**
- **97,166 decode page-faults/token.**
- **83 splits/token** — incl. **32× `RPC0 ↔ CPU` 4-node bounces** per token
  (the cross-device routing churn M3/M4 target).
- **RPC RTT 7.86 s = 60% of the run** (RPC latency is the bottleneck).
- **155/155 RPC tensor-cache hits (5.01 GB upload avoided)** — the persistent
  tensor cache works; repeat runs skip re-upload.
- sync_wait 398.5 ms.

### §2b — Windows + Mac (distributed), `-ngl 40 -ncmoe 35`  ← best M2 config
- **PP 2.31 tok/s / TG 2.08 tok/s** = **+52% PP / +34% TG** vs `-ncmoe 40`,
  with coherent output.
- Why: `-ncmoe 35` keeps the first 35 MoE layers' experts on CPU but makes
  **5 layers' routed experts GPU-resident on the Mac (Metal)** — avoiding the
  per-token CPU↔RPC expert round-trips that dominate `-ncmoe 40`. This is the
  key placement finding that motivates M3+ (worker-local loading + expert
  residency).

### M2-3c Physics Gate — real expert locality (99 coding tokens, readback)
Of 15,360 routed experts (40 layers × 384), only **5,348 (34.8%)** were touched
on a coding task (per-layer median 123/384). **Simulated hot-expert cache hit
rate (decode phase): 40 GB → 86.4%, 64 GB → 96.5%, 90 GB → 100%** (90 GB holds
the entire task working set ≈ 76 GB). `beast-check`'s formalized per-(layer,
expert) locality (`expert_locality_per_layer`, all host-accessible phases) gives
the consistent picture: 40 GB → 85.2%, 64 GB → 95.3%, 90 GB → 100%; coverage
50/80/90/95% ← 715/2,303/3,486/4,428 experts. **Expert activations are highly
concentrated (strong Zipf) → a modest 40-64 GB expert cache captures 85-97% of
activations.** Caveats: single-task snapshot; GB from the M2-3
`expert_tensor_bytes_est` (~0.4 B/param; real IQ2_XXS ~0.26 B/param → hit rates
are conservative lower bounds). **VERDICT: STRONG GO** for a hot-expert cache /
overlap strategy.

## M2-4 (CPU/GPU overlap) — DEFERRED on telemetry

Across the captured runs, explicit **sync-wait is < 3% of wall time** (§2a-decode
49.3 ms of ~155 s ≈ 0.03%; §2b 398.5 ms of a ~13 s run ≈ 3%). The bottlenecks
are **RPC RTT (60% of §2b)** and **SSD expert paging (§2a)**, *not* CPU/GPU
compute overlap. Overlapping CPU/GPU compute (M2-4) would therefore yield
little; the high-value work is **M3 (worker-local model loading — kill the RPC
RTT / SET_TENSOR uploads)** and expert placement/residency. M2-4 is deferred
until telemetry shows sync-wait becoming a real fraction of wall time.

## What M2 enables (steers M3+)
1. **RPC RTT dominates distributed decode (60%)** → M3 worker-local model
   loading (workers read their tensors from local GGUF shards, not TCP
   SET_TENSOR) is the top lever.
2. **83 splits/token + 32× RPC0↔CPU bounces** → placement/residency work (M4/M5)
   to keep expert routing device-local.
3. **`-ncmoe 35` (+52% PP) > `-ncmoe 40`** → GPU-resident experts (Mac Metal)
   matter; informs the M6-M7 hot-expert cache design.
4. **Expert locality is concentrated (40-64 GB cache → 85-97%)** → a bounded
   hot-expert cache is viable; the cold tail can stay SSD-paged.
5. **Windows mmap SSD signal = page_faults** (read_bytes=0); macOS
   `proc_pid_rusage.ri_diskio_bytesread` gives true bytes.