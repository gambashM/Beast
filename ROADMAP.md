# ROADMAP — Project Beast

Gates: each milestone ends with acceptance criteria + automated tests, then STOPs
for explicit owner approval. Nothing below M1 is committed work; later milestones
may be re-scoped by measurement (that is the point of the order).

## M0 — Research and architecture foundation (DONE, commit 2e9adfa)

## M1A — Strata research amendment + beast-check implementation (DONE)

Research delivered: `docs/research/strata.md` (main + v0.2.13 DeepSeek history,
external-benchmark methodology audit), `docs/research/optimization-gap-matrix.md`
(14 objectives vs our pin; the four "trails on" items marked research
hypotheses until benchmarked), updates to RESEARCH.md (§2b + evidence-tier
discipline + Q7/Q8), ARCHITECTURE.md (§3/§4), LICENSES.md (§3b), BENCHMARKS.md
(§6 protocol).

Implementation delivered (review round 2): **beast-check** harness under
`tools/beast-check/` — stdlib-only Python 3.11+ CLI: inventory, verify-models
(GGUF manifests), discover, validate-config, preflight (RAM/disk/download/
oMLX-probe), run (+ --dry-run), compare (A/B), metrics-schema; subprocess
orchestration with exact command/env recording, timeout + cancellation;
llama-bench/llama-server/strata adapters (strata: absent-install path, never
installs); cold/warm profiles; JSON result envelopes v1; 59 hermetic unittests
(no model loading). Instrumentation schema + reserved capture formats:
`docs/research/instrumentation-schema.md`; offline routing-replay simulator
spec: `docs/research/expert-routing-replay-spec.md` (spec only). Requirements
traceability: `docs/M1A-REQUIREMENTS.md`. No benchmarks executed, no kernels
modified, ADR-0001 untouched, Strata clones gitignored, reference repos
untouched.

## M0 (original scope, retained for the record)

Deliverables: AGENTS.md, ARCHITECTURE.md, RESEARCH.md, HARDWARE.md, BENCHMARKS.md,
ROADMAP.md, LICENSES.md, PROGRESS.md, docs/adr/, docs/research/. No inference code.
Acceptance: M0 gate checklist (mission §8). Status: see PROGRESS.md.

## M1A-R — Rust-first migration of beast-check (DONE)

Per the owner's Rust-First Architecture Amendment and the persisted
authorization in docs/milestones/M1A-R.md:

- ADR-0002 (Rust-first architecture; C ABI vs CXX evaluation; dependency
  licenses verified; macOS compatibility classified; r2 revision records
  anyhow removal, zero-unsafe audit, cancellation limitation).
- Cargo workspace (`Cargo.toml` + `crates/beast-check`), minimal dependency set
  (clap, serde, serde_json, thiserror; tokio/tracing deferred; anyhow removed).
- Rust beast-check: full CLI parity (inventory, verify-models, models,
  discover, validate-config, preflight, run + dry-run, compare, metrics-schema),
  safety gates (owner-approval, model-completeness, tri-state probes), 9-config
  matrix + 5 length profiles preserved, manifest v2 + checksums, HF snapshot and
  Strata discovery.
- 83 Rust tests pass (77 Python scenarios mapped + additions); cargo fmt/clippy
  clean; debug + release Windows executables built and verified
  (target/release/beast-check.exe, ~1.5 MB standalone).
- Python↔Rust parity: tools/beast-check/parity_harness.py — 8/8 checks on
  identical fixtures; mapping in docs/research/parity-m1a-r.md.
- Python implementation retained as correctness reference (not deleted).
- Flag correction: matrix 05/06 now use LLAMA_MOE_CACHE_DIRECT_IO=0/1 with
  --load-mode mmap retained (verified against pinned llama-moe-cache.cpp),
  matching the previously validated experiments; workload.mode field
  distinguishes synthetic llama-bench workloads from prompt-file workloads.

## M1 — DeepSeek load gate + measured baseline (proposed scope)

Goal: convert the two biggest unknowns (can DeepSeek-V4.1-Flash load here at all;
what does stock llama.cpp achieve on our hardware) into measured facts. **Zero
Beast-specific inference code.** Only build scripts, configs, test harnesses, and
documentation.

Preconditions: DeepSeek shard download complete (owner-gated); Mac idle windows
confirmed with owner (oMLX must not be disturbed).

Scope:
1. Hardware micro-benchmarks per BENCHMARKS.md §5.1 (Win: RAM GB/s, SN850X aligned
   random/seq, AVX2-vs-AVX512 quant probe, IQ2_XXS CUDA GEMM probe; Mac: unified
   RAM GB/s, external-NVMe GB/s, Metal IQ2 probe). Tools: llama.cpp's own bench
   binaries where sufficient, else small measurement programs (approved as M1 code,
   not inference kernels).
2. DeepSeek-V4.1-Flash load diagnosis: GGUF metadata dump (quant mix, tensor
   table, engram sizes) → load attempts across a documented flag matrix
   (`-fit`, `--n-cpu-moe`, `--moe-cache-mib`, `TENSOR_READ_LAZY`/lazy mode,
   `-ctk/-ctv`, direct-I/O env, stack-size workaround for the 0xC00000FD class of
   failure) on: (a) Win single-node, (b) Win CPU-only subset, (c) Mac single-node,
   (d) two-node RPC split. Record every attempt verbatim.
3. Qwen4 regression re-runs of the four §2 BENCHMARKS configs → citable raw logs.
4. Automated test harness v0: `beast-check` script that runs the micro-benchmarks
   + a Qwen4 smoke generation and emits a structured report (exit non-zero on
   failure), runnable on both nodes. **Plus the Strata benchmark adapter**
   (spec: BENCHMARKS.md §6.3): preflight (install + Qwen GGUF compatibility),
   matched-control runs per §6.1 (drafter off, matched cache/KV, cold/warm,
   ≥5 trials), side-by-side report vs the llama.cpp-pin rows. Strata install
   itself requires owner approval (new dependency).
5. Docs: update RESEARCH.md §6 open questions with answers; BENCHMARKS.md §2/§3
   with measured numbers; ADR-0002 if M1 findings change the M2 plan.

Acceptance criteria (measurable):
- [ ] DeepSeek load outcome documented for all four configurations: success with
      recorded PP/TG, or a diagnosed, reproduced failure with root cause and the
      exact error — no "unknown" left.
- [ ] All micro-benchmarks measured on both nodes, recorded with protocol §1.
- [ ] Qwen4 four-config re-run complete with raw outputs committed/hashed.
- [ ] `beast-check` passes on Windows and (during an approved idle window) Mac.
- [ ] Reference repos still clean (`git status` empty in all three).
- [ ] No oMLX interruption, no downloads, no global config changes (owner-verified).

Out of scope for M1: kernels, RPC patches, expert-store code, serving changes,
speculative decoding experiments beyond flag-level A/B on Qwen4 if free.

## M2 — Expert streaming core (proposed, re-scope after M1 data)

Candidate scope (decided by M1 findings + ADR):
- Extend the validated direct-I/O expert ring into a proper slot arena on Windows
  (16 KiB-aligned in-place layout, GU-first two-phase reads, CRF/LRU eviction with
  stats), behind the existing `llama_moe_cache` interfaces where possible.
- Worker-local tensor loading for the RPC path (kill the stream-all-weights
  startup) OR the Beast-native node transport decision (ADR-0002/0003).
- Memory ledger + budget enforcement in the partition planner.
- Tests: eviction policy simulation, slot layout unit tests, two-node Qwen4
  regression, restricted-cache DeepSeek generation gate (if M1 made DeepSeek
  loadable).

## M3 — Worker-local model loading — COMPLETE (2026-12-18)

Delivered as the manifest + `LOAD_TENSOR` protocol (increments 1-5; native
`beast-m3` @ `10141c020`, protocol loopback 4/4, Windows + macOS/Metal
verified, `C:\Beast\beast-m3.bundle`). Workers read their tensors from local
GGUF shards (nbytes+SHA-256 verified, clean `SET_TENSOR` fallback);
`beast-check manifest` builds the sidecars in Rust. The original M3 sketch
(expert arena, partition planner) was re-scoped by the M2 findings into M4
(placement policy) and M6/M7 (expert residency/cache) below.

## M4 — Placement policy & split/RTT elimination — COMPLETE (2026-12-18)

Attacked the verified #1 non-SSD bottleneck (M2 §2b: 83 splits/token, 32×
RPC0↔CPU bounces, 7.86 s RPC RTT = 60% of wall). Plan + audit:
`docs/milestones/M4-PLAN.md`; archive: `docs/milestones/M4-COMPLETE.md`.

- **Live-verified winner: pure 2-stage boundary placement** `-ngl 8 --device
  CUDA0,RPC0 -sm layer -ts 0,1` (zero `-ot`, zero `-ncmoe`): Mac holds layers
  33-39 + output as FULL contiguous layers; TG **2.16 tok/s** (+44.0% vs
  `-ncmoe 35`), splits/token 83 → **6**, GET/tok -98.9%, load 86 s (vs ~226 s).
  The earlier `-ot`-override route was INVALIDATED live (RPC0 unregistered at
  `-ot` parse time; `-ot` never moves `layer_dev`/KV → 472 splits/tok, TG
  0.57); `beast-check plan` v2 emits the boundary recipe as primary.
- `beast-check anatomy`: per-token splits / transitions / bounces / transfers /
  RTT from paired sched+rpc captures, with `--compare` delta tables.
- Sweep harness `scripts/m4/run-placement-sweep.ps1` (baseline40/35 vs
  stage<N> arms; `-DryRun` validates without launching inference).
- Targets: ALL MET — RPC0↔CPU bounces 32 rt → ~1.5 rt-equivalent (3 directed),
  splits/token ≤ 6 ✓, RTT no longer wall-dominant ✓, TG 2.16 ≥ 2.08 incumbent ✓.
- Remaining bottleneck: 462 ms/tok = Windows NVMe expert paging (layers 0-32)
  → M6/M7. (Stock `-c` hash cache used; `--model-dir` + M3 LOAD_TENSOR
  auto-activate once shards are copied to the Mac.)

## M5 — Speculative decoding + serving (moved from the old M4 slot)

- n-gram spec decode on DeepSeek (E/U → measured); DSpark evaluation only if a
  compatible draft is approved/available.
- Serving: streaming + tool-calling verification on the Beast stack; metrics;
  start React/TS management UI.

## M6/M7 — Per-node hot-expert caching (RATIFIED 2026-12-18)

Build on the audited `src/llama-moe-cache.cpp` hooks (`get_experts`/
`get_scales`, compute-buffer borrowing; M3-PLAN §1). M2 Physics Gate:
expert activations are strongly Zipf-concentrated — a 40-64 GB hot-expert
cache captures 85-97% of activations (90 GB → 100% of the task working set);
the cold tail stays SSD-paged. Existing `--moe-cache-mib` /
`--moe-cache-cpu-share` args are the integration surface.

## M8+ — Performance hardening backlog (old "M5+")

- Predictor-driven prefetch (Q4_0 EMA), speculative-LFU, prefill chunk overlap
  porting, soak testing, target chasing within hardware honesty (BENCHMARKS §4).

## Standing risks register

| Risk | Impact | Mitigation |
|---|---|---|
| DeepSeek never loads (unknown root cause) | program stalls | M1 isolates with full flag matrix; fallback: ship Beast value on loadable models (Qwen4-class) while diagnosing |
| Mac external-NVMe too slow for expert streaming | Mac TG limited | M1 measures; fallback = larger Mac arena, smaller Mac layer share |
| Turing IQ2 GEMM inefficiency | PP target missed | honest budget (BENCHMARKS §4.2); kernel work only with approval |
| Upstream churn vs fork | merge cost | hard pin, deliberate cherry-picks |
| oMLX/download interference | corrupted results/machine state | idle-window protocol in AGENTS.md §6 |