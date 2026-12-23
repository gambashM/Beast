# NATIVE-ROADMAP — `beast-native` milestones N0 → N4

Companion to `docs/adr/ADR-0003-beast-native.md` (the pivot decision) and
`docs/native/DEEPSEEK41-SPEC.md` (the model contract). Gate discipline is inherited from
ROADMAP.md: **every milestone ends with acceptance criteria + evidence, then STOPs for explicit
owner approval.** Nothing past an approved gate is committed work. Targets quoted from the
owner's pivot brief: **10-20 tok/s TG, 100+ tok/s PP** on the fixed 2-node topology.

Standing rules that bind every milestone below (AGENTS.md): never fabricate benchmarks (numbers
enter BENCHMARKS.md only with date/commit/hardware-state/command/raw-output); ceiling-first
kernel validation; oracle parity via the G1 chaos envelope (ADR-0004, supersedes the original
`DiagTolerances` 1e-2/0.9 numeric gate — `beast-check oracle`: score delta ≤ 4.0, topk overlap
≥ 0.6, window-logit cosine ≥ 0.97 enforced at nt ≥ 8 and reported-not-gated below, zero NaN/Inf
always, coherent generation human-verified — widened only by declared amendment, never silently);
no model downloads / large installs / global config changes without
approval; oMLX and the Mac are never interrupted outside an owner-approved idle window;
`beast-m5` (`9083e4348`, `build-m5`), `include/llama.h`, and all reference repos stay frozen.

---

## N0 — Gate 0: audit + spec + oracle prep (THIS milestone)

**Deliverables (all read-only / tooling only; zero engine code):**

1. `docs/native/DEEPSEEK41-SPEC.md` — exact tensor contract + forward-pass equations from the
   frozen oracle + header-verified quant census (+ `deepseek41-tensors.json`,
   `deepseek41-hparams.json` artifacts).
2. `docs/adr/ADR-0003-beast-native.md` — pivot decision, layout, FFI, memory ledger, wire protocol.
3. `docs/milestones/NATIVE-ROADMAP.md` — this document.
4. `scripts/native/gate0-oracle.ps1` (+ `gate0-engram-rows.py`, `gate0-prompt.txt`) — owner-run
   golden capture: `build-m5` llama-bench `LLAMA_BEAST_DIAG`/`LLAMA_BEAST_TELEMETRY` (input token
   ids, first-token top-20 logits, EOS rank/score, NaN/Inf) + llama-completion 32-token greedy
   golden + Engram access-pattern/paging-floor measurement (exact per-token row ids/offsets from
   the hash on captured tokens; empirical decode-phase page_faults/read_bytes cross-check).
   `-DryRun` validated by the agent; **inference is owner-run only.**

**Acceptance criteria:**

- [x] All four deliverables written; every tensor/hparam number traceable to the header scan or a
      cited oracle file:line (no invented APIs/numbers — AGENTS.md §1).
- [x] Header scan executed cleanly: 1043 tensors / 279.83 GiB accounted; shard-6 engram geometry
      exact (Q5_K, 176.00 B/row, 768,022,850 rows, offset 384).
- [x] `gate0-oracle.ps1 -DryRun` passes: binaries, 6 shards, prompt, output layout, exact commands
      + env printed; no process spawned.
- [ ] **Owner executes** `gate0-oracle.ps1` (est. 15-25 min: ~7 min bench prefill + 32-tok decode +
      golden completion; CPU-only `-ngl 0` default) → golden artifacts + engram measurements land
      under `artifacts/native/gate0/`.
- [ ] Owner reviews the engram paging-floor numbers and the quant-mix surprises (SPEC §9) and
      **approves N1**.

**Fail/stop conditions:** DryRun failure = fix tooling, re-validate (no inference attempt);
oracle run failure = diagnose against M1B/M4 precedent (stack size, CUDA pin, shard integrity)
before any retry; any need to touch `beast-m5`/`build-m5` = immediate STOP (oracle is frozen).

---

## N1 — Bare-metal `deepseek41` reference forward pass + oracle parity

**Goal:** the *correctness* wall. A from-scratch engine (Rust orchestrator + naive scalar kernels,
**no** AVX-512/CUDA/Metal optimization yet) that runs the full 40-layer `deepseek41` forward on
Windows CPU and reproduces the frozen oracle within declared tolerances. Slow is expected and
fine; this milestone is not speed-gated.

**Scope:**

- Crates: `beast-native` (engine loop, static partition — all layers local for N1),
  `beast-proto` (wire types, unused on one node but unit-tested), `beast-ffi` skeleton (no native
  libs linked yet). `beast-check` extended additively: `oracle` subcommand (diff two diag captures
  with `compare_diag`; exit non-zero on fail).
- Loaders: GGUF manifest via `beast-check` parser; shard-aware pread/mmap; quant dequant for all
  11 formats present (naive, scalar, **bit-exact against llama.cpp dequantize** — test-only
  reference link allowed, MacSeek `tools/oracle/dequant_check` precedent).
- Forward: SPEC §4 equations 1:1 (HC mixes + sinkhorn, lagged FFN pre-mix, sparse MLA + indexer +
  candidate blocks, MoE sqrt-softplus top-6 + 1.5 normalize + swiglu clamp ±10/10, shared expert,
  engram inject at 1/14, output collapse). KV state per SPEC §7 (window + compressed + index +
  candidate plans).
- Tokenizer: GPT-2 BPE + `joyai-llm` pre-tokenizer from GGUF vocab/merges; chat template parity
  checked against the frozen engine's rendered prompt for the golden prompt.
- Parity harness: replay the Gate-0 captured input tokens (diag JSON) → G1 chaos-envelope compare
  (top-k overlap / score delta / window cosine / NaN-Inf; `beast-check oracle`); coherent
  generation human-verified on the golden prompt; EOS/greedy/exact-text reported as informational
  (chaos-sensitive, retired as gates — ADR-0004). N1 is dense-recompute (no incremental KV state),
  so chunked-vs-one-shot and save/load round-trip are N/A at this milestone.

**Acceptance criteria (quantitative):**

- [x] Loader: 1043/1043 tensors load; per-tensor nbytes == `deepseek41-tensors.json` (automated;
      offsets validated vs live shard headers — issue 13).
- [x] Dequant: bit-exact vs llama.cpp dequantize for IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
      Q2_K, Q5_K, Q6_K, Q8_0, BF16, F32 (golden capture from frozen `ggml-base.dll`,
      `tools/n1-quant-golden`); activation quantizers (q8_k/q8_0) also bit-exact vs `_ref`.
- [x] **Oracle parity (hard gate — G1 chaos envelope, ADR-0004):** on a multi-token reference
      (nt ≥ 8) — top-k overlap ≥ 0.6, max score delta ≤ 4.0, window-logit cosine ≥ 0.97, zero
      NaN/Inf; coherent generation human-verified. **MET 2026-12-21**: nt=8 gate PASS (overlap
      0.65, delta 3.18, cosine 0.993). The original 1e-2/0.9/exact-text gate was retired: the
      engine is proven spec-exact on every rung, the oracle is itself unstable across its own
      configs (thread −1.22 / CUDA −1.29 nats), and two spec-exact implementations sit ~2.9–4.1
      nats apart — the old tolerances were below the inter-implementation chaos floor (ADR-0004).
      EOS rank / greedy / exact-text are informational under G1 (chaos-sensitive).
- [x] Self-consistency: N/A at N1 — dense-recompute design (no incremental KV state); the
      single-token and 8-token chains were verified spec-exact by independent numpy recompute
      (dump-anchored, six layer bodies + full 40-layer chain).
- [x] `cargo test` + clippy `-D warnings` + fmt clean; M2/M3/M4 regression suites untouched/green.
- [x] PP/TG recorded (not gated) with full protocol metadata: 1-tok forward 98 s, 33-tok 298 s,
      8-tok 145 s (release, scalar, single-threaded; ~92 s I/O + ~6.2 s/token — PLAN.md §3b).

**STOP:** owner approves N1 exit before any kernel optimization begins.

---

## N2 — Standalone silicon kernel hill-climb (ceiling-first)

**Goal:** prove each hardware path standalone against its theoretical ceiling *before* wiring.
Three independent kernel packs, each with: scalar fallback, bit-exact dequant, ceiling benchmark
vs the machine-measured bandwidth/FLOP budget (M1-style micro-benches re-run first: DDR5 GB/s,
SN850X GB/s, sm_75 GEMM TFLOPS, M4 unified GB/s — numbers enter BENCHMARKS.md per protocol).

1. **Zen 4 AVX-512 pack (`native/kernels-cpu`):** fused on-the-fly dequant → FMA GEMV (M=1) and
   micro-GEMM (M=2..8) for the 6 expert formats + Q5_K/Q8_0/Q6_K/BF16/F32; 96 MB V-Cache tiling;
   pinned doorbell worker pool.
   - Gate: per-format GEMV ≥ **70% of measured sustained DDR5 bandwidth** (bytes-read bound) and
     ≥ 2× scalar fallback; micro-GEMM M=4 ≥ 1.5× aggregate M=1 time; reduction order documented
     (parity tolerance impact declared).
2. **sm_75 pack (`native/kernels-cuda`, CUDA 13.5, arch 75 only, `CUDAToolkit_ROOT` pinned v13.5):**
   decode sparse MLA + indexer + HC×4 + quantized KV; expert-major streamed prefill (double-buffered
   Direct I/O → pinned `cudaMemcpyAsync` overlapped with FP16 TC GEMM; 256-512 MiB staging ring).
   - Gate: sustained streamed prefill ≥ **70% of measured NVMe single-stream GB/s** with GPU idle
     gaps ≤ 10% in steady state; **IQ2-family `mul_mat_id` on sm_75: PROVEN or REJECTED with
     numbers** (closes M6-PLAN §1.6 gap 3 — a rejection re-scopes N3 to CPU-expert compute,
     declared before N3 starts).
3. **M4 Metal pack (`native/kernels-metal`):** layers 33-39 + LM head kernels, NO Metal 4 tensor
   API (MPP absent on M4 Pro — non-tensor paths, HARDWARE.md §2). Owner-run in an approved
     oMLX-stopped window.
   - Gate: weight-streaming matvec ≥ **50% of measured unified bandwidth**; dequant bit-exact;
     kernel set covers every op in SPEC §4 for layers 33-39 (coverage test).

**Integration gate:** swapping N1 naive kernels → N2 packs keeps oracle parity (top-k overlap ≥
0.9, score delta ≤ 1e-2, greedy text exact on the golden prompt) on the single-node N1 config.

**Acceptance:** all three packs pass their gates + integration parity; every benchmark recorded
with date/commit/hardware-state/command/raw-output (BENCHMARKS.md §1); no engine-loop changes
beyond kernel swap-in. **STOP:** owner approval (includes the sm_75 MoE verdict).

---

## N3 — Full 2-stage engine + memory tiers + streamed prefill

**Goal:** the production topology. Windows stages 1 (layers 0-32: CPU experts from the 40-48 GB
pinned slab + NVMe tail, GPU for the measured-resident attention subset, overlapped Direct I/O
prefill); Mac stages 2 (layers 33-39 + final norm + LM head, resident ~30 GB); raw-TCP wire
protocol (ADR-0003 §5) live; engram tier sized from the Gate-0 measurements.

**Scope:**

- Memory ledger enforcement at runtime (budget fail-closed, ADR-0003 §4); hot-expert slab with
  ClassCRF-style eviction (M6-PLAN §1.7 design reused; scan-resistant, 128-token half-life) over
  routed **+ shared** experts (closes the M6 gap-1 residual); engram row cache/prefetch tier
  (sized from Gate-0 data: 48 rows/token, ~48 random pages/token floor).
- Streamed prefill end-to-end (expert-major, expert-sorted routing, GU-first two-phase reads).
- Wire protocol live + failure policy (hard stop + flush); Mac worker binary (owner-run window).
- Parity re-validated 2-stage: golden-token replay vs frozen oracle + 2-stage greedy == N1
  single-node greedy (text-exact) on the golden prompt set (≥ 3 prompts).

**Acceptance criteria (the N3 gate — quantitative):**

- [ ] **TG ≥ 8 tok/s floor / 12 stretch** (median of 3 runs × 3 golden prompts, 32 tok each,
      protocol recorded); **PP ≥ 100 tok/s** on 2048-token prefill.
- [ ] SSD bytes/token ≤ 15% of the Gate-0 measured baseline (M6-PLAN's -85% target, re-based on
      Gate-0 numbers); slab hit rate within ±10 pts of the M2-3c prediction band (86% @40 GB /
      97% @64 GB) for the golden workload.
- [ ] Oracle parity maintained (overlap ≥ 0.9, delta ≤ 1e-2, greedy exact, zero NaN/Inf).
- [ ] 10-minute decode soak (thermal stability, no drift; MacSeek gate C precedent); no oMLX
      interruption; Mac swap-usage guard clean before/after (MacSeek never-swap rule).
- [ ] Reference repos + `beast-m5`/`build-m5` verified untouched (`git status` clean ×4).

**Fail policy:** miss TG floor → profile against the ledger's per-path byte budget (attribution
check like M6-PLAN §6 / M4's 462 ms/tok decomposition); no target-chasing without measured
attribution. **STOP:** owner approval.

---

## N4 — Native MTP / multi-token verify + OpenAI server

**Goal:** 15-20+ tok/s TG and a serving surface.

**Scope:**

- Speculation: **dspark drafter** (separate `dspark-...-Q8_0.gguf`, arch `dflash`: 3-layer block
  drafter, block 5, 128 experts top-3, markov rank 256, noise token 128799, target layers 37-39 —
  the frozen engine's `--spec-type draft-dspark` path is the semantic reference; `deepseek41` has
  NO in-graph MTP, `deepseek41.cpp:223-226`) with n-gram fallback (M5 precedent). Draft GGUF is
  local (7.43 GB, already on disk — no download).
- Verify: micro-GEMM M=4..6 on the AVX-512 pack (N2); verify-step logits == single-step within
  declared tolerance (0-ULP target via documented reduction order, MacSeek
  `encode_matvec_exact_n` precedent — tolerance-based gate, not bit-identity demand).
- Server: OpenAI-compatible HTTP/1.1 + SSE (MacSeek `src/server` design precedent), streaming,
  tool-calling E2E verification (M5 scope carried over), metrics; management UI deferred.

**Acceptance criteria (the N4 gate):**

- [ ] **TG ≥ 15 tok/s floor / 20 stretch** (same protocol as N3); acceptance rate + draft latency
      recorded (no fabricated expectations — dspark acceptance is measured, first-run unknown).
- [ ] Verify parity: M=6 verify logits vs N3 single-step within declared tolerance on golden set.
- [ ] Server: OpenAI API compliance suite green; streaming + tool-calling E2E green; 30-min soak.
- [ ] All N3 gates still green (regression).

**STOP:** owner approval; post-N4 backlog (long-ctx depth, 200K+ correctness, multi-slot batching,
hardening) gets its own plan.

---

## Dependency / risk summary

| Risk | Milestone | Mitigation |
|---|---|---|
| From-scratch parity never lands | N1 | scalar-first, op-by-op unit tests vs oracle-derived references; tolerance amendment path is declared, not silent |
| sm_75 IQ2 MoE rejection | N2 | declared decision point; N3 re-scopes to CPU-expert compute (fallback exists by construction) |
| M4 Pro kernel set underperforms | N2/N3 | Mac holds only 29.83 GiB (resident); Metal gate is 50% BW floor; fallback = smaller Mac stage share (ROADMAP risk register precedent) |
| Engram paging floor binds decode | N0→N3 | Gate-0 measures it before design; row cache + PrefetchVirtualMemory-style batching are known levers |
| oMLX / Mac interference | N2-N4 | owner idle-window protocol (AGENTS.md §6); Mac runs are owner-executed, never agent-spawned |
| Scope creep back to generic engine | all | ADR-0003 §1 scope fence; additions require ADR amendment |
