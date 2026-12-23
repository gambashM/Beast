# ADR-0003: Pivot to `beast-native` — dedicated `deepseek41` inference engine

- Status: **Proposed** (this ADR *is* the Gate-0 deliverable; awaiting owner approval before N1)
- Addendum (2026-12-21, N1 close): this ADR's *oracle-gating principle* is retained, but the N1
  **numeric parity gate it motivated** (top-k overlap ≥ 0.9 / score delta ≤ 1e-2 / exact 32-token
  text, via `DiagTolerances`) is **superseded by ADR-0004** (G1 chaos envelope: delta ≤ 4.0 /
  overlap ≥ 0.6 / cosine ≥ 0.97 at nt ≥ 8, NaN/Inf zero, coherent generation human-verified).
  Reason: the engine was proven spec-exact while the oracle proved numerically unstable across its
  own configs (thread −1.22 / CUDA −1.29 nats) — the old tolerances sat below the
  inter-implementation chaos floor. See `docs/adr/ADR-0004-oracle-parity-chaos-envelope.md`.
- Supersedes: **ADR-0001** (extend the pinned llama.cpp as the execution foundation) as the
  *primary execution path*. ADR-0001's oracle-gating principle (§4) is retained and strengthened:
  the oracle becomes the frozen `beast-m5` build. ADR-0002 (Rust-first) is **unchanged and fully
  inherited** — beast-native is its first production workload.
- Also supersedes (as primary path): `docs/milestones/M6-PLAN.md`. Its audit findings (cache
  inert on the M4 winner topology, shared-expert gap, engram floor risk, unverified IQ2 device
  matmul) remain valid *inputs* to this design.
- Date: 2026-12-20
- Deciders: implementation engineer (author), owner (approver)

## Context

1. **What the llama.cpp-fork path bought us** (all measured, see PROGRESS.md / M4-COMPLETE.md):
   a complete telemetry stack (M2-0 diag, M2-1 RPC, M2-2 sched, M2-3/3b expert+engram+OS-IO),
   worker-local loading (M3), and the M4 winner topology (`-ngl 8 --device CUDA0,RPC0 -sm layer
   -ts 0,1`): **TG 2.16 tok/s**, 6 splits/token, 86 s load. The fork also produced the frozen
   `deepseek41` reference implementation that documents the exact model semantics
   (`src/models/deepseek41.cpp` @ `9083e4348`).

2. **Why it stops paying.** Decode is bound by per-token byte movement, not by anything
   llama.cpp-specific (DEEPSEEK41-SPEC.md §3/§6):
   - routed experts: 33 layers × 6 experts × ~10.8 MiB ≈ **2.14 GB/token** (M6-PLAN §6,
     attribution verified against the measured 462 ms/tok);
   - dense/attention/shared/router/hc/engram_kv/output: ≈ **7.7 GiB/token** (SPEC §6.6);
   - engram table: 48 random rows/token = 8.4 KB row bytes over 126 GiB (SPEC §5).
   The best case for the fork path was M6's host-RAM expert tier: predicted **4-8 tok/s**
   (M6-PLAN §6) — still 2.5-5× short of the 10-20 tok/s target, while carrying the full generic
   engine: graph scheduler, RPC protocol, fused-op resolution, multi-arch model code, backend
   abstraction. Every generic layer is overhead against a *single* architecture on *fixed*
   hardware, and the two structural blockers M6 could not remove (shared experts never cached;
   engram not an expert tensor; no host-RAM bank path without new fork code) are exactly the
   gaps a purpose-built engine deletes.

3. **The dedicated-engine precedent is proven on this exact model family**: MacSeek
   (`references/MacSeek/SPEC.md`, MIT) is a from-scratch `deepseek41` engine hitting its targets
   on M5 Pro with zero ggml/llama.cpp code; its SPEC §3 forward-pass algebra matches our frozen
   oracle line-for-line (verified in the Gate-0 audit, DEEPSEEK41-SPEC.md §8). Splash proves the
   expert-streaming/store design pattern. Neither runs on our topology; both are design inputs,
   not code sources (LICENSES.md §5).

4. **Hardware ceilings are fixed and known** (HARDWARE.md §4): DDR5 ~55-65 GB/s sustained,
   SN850X ~5-6.5 GB/s single-stream, RTX 2070 448 GB/s + FP16-only tensor cores (sm_75),
   M4 Pro ~273 GB/s unified (no Metal 4 tensor API), Ethernet ~110 MB/s (cross-node expert
   traffic during decode is forbidden by the physics: 10.8 MiB/expert ≈ 98 ms at line rate).

## Decision

Build **`beast-native`**: a dedicated, zero-bloat, hardware-specific inference engine for
`DeepSeek-V4.1-Flash-1214` (arch `deepseek41`) only, targeting **10-20 tok/s TG / 100+ tok/s PP**
on the fixed 2-node topology. No generic graph engine, no other architectures, no dynamic
scheduler, no RPC generalization. `beast-m5` (`9083e4348`, `build-m5`) is **FROZEN as the golden
numerical oracle**; `include/llama.h`, `beast-engine` branches, and all reference repos stay
untouched.

### 1. Scope fence

- In: `deepseek41` text inference (greedy + sampled), 2-stage Windows↔Mac pipeline, the quant
  mix actually present in our shards (DEEPSEEK41-SPEC.md §3: IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S,
  IQ3_XXS, Q2_K, Q5_K, Q6_K, Q8_0, BF16, F32 — **not** the IQ4_NL/IQ1_M pair an earlier brief
  assumed), dspark-draft speculation (N4, via the separate `dflash` GGUF).
- Out (explicitly): other archs, dynamic batch > small MTP verify widths, >2 nodes, vision/
  embedding inputs, 200K+ context correctness (state machinery designed in N1, depth-tested later),
  Windows-on-Mac or Mac-on-Windows role swap.

### 2. Crate / module layout (ADR-0002 layering honored)

```
crates/
  beast-check/      EXISTING — GGUF v2/v3 header parser (gguf_manifest.rs), manifest verifier,
                    telemetry ingest/parity (telemetry.rs, DiagTolerances), plan/anatomy tooling.
                    Reused as-is; extended only with additive subcommands (oracle diff, ledger).
  beast-native/     NEW — orchestrator lib+bin (safe Rust, zero-unsafe policy kept):
                      engine loop (prefill/decode/verify), layer scheduler (static, compile-time
                      partition), memory ledger + budget enforcement, sampler, tokenizer (GPT-2
                      BPE + joyai-llm pre-tokenizer, from GGUF vocab/merges), wire client/server,
                      checkpoint/state manager.
  beast-proto/      NEW — wire protocol types + fixed-layout codecs (hand-rolled POD, no serde
                    in the hot path; versioned magic+header), unit-tested byte-exact.
  beast-ffi/        NEW — the ONLY unsafe boundary: build.rs links the three kernel libs;
                    extern "C" decls + audited safe wrappers (pointer/length/ownership contracts
                    per ADR-0002 §2 copy policy; no tensor clones across the boundary).
native/
  kernels-cpu/      NEW — C23 + Zen 4 AVX-512 (VNNI/BF16 via AVX512-BF16): fused on-the-fly
                    dequant → FMA for the 6 expert formats + Q5_K/Q8_0/Q6_K/BF16/F32 GEMV (M=1)
                    and micro-GEMM (M=2..8, native MTP verify); tiled for 96 MB V-Cache;
                    pinned doorbell worker pool (design input: RESEARCH.md / ARCHITECTURE.md §3).
                    Slow-but-correct scalar fallback per kernel (MacSeek principle, adopted).
  kernels-cuda/     NEW — sm_75 only (CMAKE_CUDA_ARCHITECTURES=75; CUDAToolkit_ROOT pinned to
                    v13.5 — dual-CUDA LNK2005 hazard, PROGRESS.md M5-prep): decode sparse MLA +
                    indexer + HC×4 + quantized KV; expert-major streamed prefill (double-buffered
                    Direct I/O → pinned H2D cudaMemcpyAsync overlapped with FP16 tensor-core GEMM,
                    256-512 MiB VRAM staging ring, zero spill).
  kernels-metal/    NEW — M4 Pro (MTLGPUFamilyApple9-class; NO Metal 4 tensor API — MacSeek MPP
                    paths do not port, HARDWARE.md §2): fused kernels for layers 33-39 + LM head;
                    non-tensor fallback paths validated against CPU references.
```

Dependency policy: kernel libs build with the existing MSVC/clang/CUDA/Metal toolchains (no new
large installs without approval — AGENTS.md §4). Rust side stays on the ADR-0002 minimal dep set.

### 3. FFI boundaries

- One C ABI per kernel lib, narrow surface: `bn_cpu_init/config/forward_layer(...)`,
  `bn_cuda_*`, `bn_metal_*` — buffers by pointer + explicit length + ownership docs; activations
  F32 (F16/BF16 internal tiles documented per kernel); weights passed as raw GGUF block bytes or
  a documented repack layout produced once at load (MacSeek SPEC §4.1 convention adopted).
- Rust orchestrator never parses GGUF in the hot path (beast-check's parser loads the manifest
  at startup); kernel libs never touch the network or the OS page cache directly (the ledger owns
  I/O; see §5).
- Parity hooks: every kernel lib exports an optional `bn_*_diag` capture matching the
  `LLAMA_BEAST_DIAG` schema (input tokens, top-k logits, EOS rank/score, NaN/Inf, greedy) so
  `beast-check telemetry`/`compare_diag` validates native output against the frozen oracle with
  the declared tolerances (score_delta_max 1e-2, topk_overlap_min 0.9, NaN/Inf agreement —
  telemetry.rs:283-298). Bit-identity is NOT required (M2-0 design principle).

### 4. Memory budget ledger

**Windows node (64 GB DDR5 = 63.2 GiB visible; 8 GB VRAM; SN850X):**

| Region | Bytes | Source |
|---|---|---|
| OS + system + harness | 6-8 GB | HARDWARE.md §1 (measured free 38.8 GiB at M1 with OS only) |
| Dense layers 0-32 (attn+shared+hc+router+indexer+compressor+engram_kv) | **5.75 GiB** resident | SPEC §3.3 (header-verified) |
| token_embd (Q8_0) | 0.66 GiB | resident or pread (MacSeek precedent: pread-on-demand) |
| Hot-expert slab (pinned, routed `ffn_*_exps` + shared `ffn_*_chexps`, layers 0-32) | **40-48 GB target** | M2-3c Physics Gate: 40 GB → 86%, 64 GB → 97% of decode activations; brief pins 40-48 |
| Engram row cache + prefetch tier | ≤ 0.5-1 GB | MacSeek precedent (≤0.5 GB); sized from Gate-0 engram measurements |
| KV + compressed/index state (ctx ≤ 4K initially) | « 1 GiB | SPEC §7 (MQA 512-dim latent, window 128) |
| Compute/workspace | 2-4 GB | N2 measurement |
| **RAM subtotal** | **~54-62 GB** — fits 63.2 GiB visible only with the slab at ≤48 GB and OS lean; ledger enforces | |
| VRAM: attention/dense subset + KV + staging ring (256-512 MiB) + workspace | ≤ 8 GB − 1 GB driver reserve | N2/N3 measurement gate; 5.75 GiB dense does NOT all fit → N3 picks the GPU-resident layer subset by measurement, not assumption |
| NVMe: cold expert tail (~70-78 GiB) + engram table (125.89 GiB) + shard layout | SN850X 2 TB | SPEC §3 |

Shared-expert note: the brief's slab includes `ffn_*_chexps` (shared) — 1.08 GiB for layers
0-32 (SPEC §3.2); pinning them resident removes the M6 gap-1 residual (356 MiB/token paging).

**Mac node (48 GB unified, ~273 GB/s):**

| Region | Bytes | Source |
|---|---|---|
| Layers 33-39 (experts 28.91 + dense 0.92) | **29.83 GiB resident** | SPEC §3.3 (matches M4's measured ~30 GB) |
| output_norm + output head (Q6_K) | 0.51 GiB | SPEC §3.2 |
| KV/compressed mirror + index state (layers 33-39 + deltas) | « 1 GiB | SPEC §7 |
| Metal workspace + logits buffer | 1-2 GiB | MacSeek pf_ws precedent (1 GiB aliased) |
| Headroom (oMLX coexistence windows, swap guard) | ≥ 14 GB | MacSeek never-swap rule adopted (`MACSEEK_GPU_BUDGET_GB` precedent) |

No engram on the Mac (layers 1/14 are Windows-side); no token_embd on the Mac (embedding is a
Windows-side op; the wire carries hidden states, not ids).

### 5. Stage-1↔Stage-2 wire protocol (raw TCP, 1 round-trip/step)

Zero ggml-rpc: fixed-layout binary frames over one persistent TCP connection
(Windows = client/initiator, Mac = server; versioned magic + header, little-endian, all POD):

```
REQUEST  (Win → Mac, once per step — the ONLY per-step upstream traffic):
  header:  magic u32 | version u16 | flags u16 | step_id u64 | n_tokens u32
  body:    pos          [n_tokens] i32          (absolute positions)
           hidden       [n_tokens][4][5120] f32 (hc copies; 80 KiB/token)
           state_delta: compressed rows + index keys + candidate-block ids produced by
                        Windows-side sources (layers 2..36) since the last step
                        (decode step: KB-scale; prefill chunk: MB-scale, chunked)
RESPONSE (Mac → Win, once per step — the ONLY per-step downstream traffic):
  header:  magic | version | flags | step_id | status u32
  body:    logits     [n_outputs][129280] f32   (503.4 KiB per output row; default full row
                                                 for oracle parity + sampling flexibility)
           (low-latency mode flag: top-k ids+scores + EOS summary instead of the full row —
            N4 option, measured, default OFF so parity tooling always sees full logits)
```

Budget check at target: 20 tok/s × (80 KiB + ~503 KiB + deltas) ≈ 12 MB/s ≈ 11% of the 1 Gbps
practical line — comfortably inside HARDWARE.md §4's "network carries activations, KV or
cache-control traffic only". Failure policy: connection drop = hard engine stop + telemetry
flush (no silent re-split; the M4 lesson: placement changes are owner decisions, not runtime
adaptations).

### 6. Why `beast-m5` stays frozen as the oracle

1. Every parity surface already exists and is *validated against it*: M2-0 diag (LLAMA_BEAST_DIAG),
   M2-3b OS-IO phases (LLAMA_BEAST_TELEMETRY), `beast-check telemetry`/`compare_diag` with
   declared tolerances. Un-freezing invalidates every recorded artifact and the Gate-0 golden
   capture protocol.
2. It is the cleanest expression of `deepseek41` semantics: rebased onto upstream `5079a972`
   with a zero-conflict 14-commit Beast diff and `llama.h` pristine — spec extraction stays
   auditable (DEEPSEEK41-SPEC.md cites it line-by-line).
3. Oracle discipline is the load-bearing wall of this pivot: a from-scratch engine's only
   defense against silent numerical drift is an immutable reference. ADR-0001 §4 said "keep a
   llama.cpp-oracle correctness gate"; beast-native makes it a *hard gate per milestone*
   (NATIVE-ROADMAP.md).
4. Frozen means: no commits, no rebuilds with different flags, `build-m5` binaries are the
   capture tools for Gate 0 (llama-bench diag + llama-completion golden greedy).

## Alternatives considered

1. **Continue the fork path (M6/M7 as planned).** Cheapest near-term, but the M6-PLAN's own
   projection caps at 4-8 tok/s vs the 10-20 target, and its three structural gaps (no host-RAM
   bank path, shared experts uncached, engram out-of-mechanism) each require new fork code in
   the exact generic subsystems we want to delete. Rejected as primary; kept as fallback if
   beast-native N1/N2 gates fail (the fork artifacts remain runnable and documented).
2. **Port MacSeek to our topology.** Its engine is M5-Pro-tuned (Metal 4 tensor API absent on
   M4 Pro — the single biggest portability item, HARDWARE.md §2), macOS-only (no Windows stage
   1, no CUDA path, no wire protocol), single-process, and targets the 1017 build (different
   quant mix). We would rewrite ~everything that matters (distribution, Windows kernels, I/O
   tier) while inheriting an M5-shaped kernel set. Rejected; its SPEC/designs are inputs.
3. **ggml-rpc between a native engine and itself.** Rejected by the brief's 1-RTT constraint and
   the M4 evidence (RPC0↔CPU bounces were the #1 bottleneck until M4 removed them; generic RPC
   would reintroduce per-op transport for no benefit when the partition is static).

## Consequences

- **Positive:** every byte of the decode path is accounted for by the ledger (§4); kernels are
  benchmarked against per-path ceilings before wiring (ceiling-first rule); parity is machine-
  checked against a frozen oracle at every milestone; the Windows/Mac split is a compile-time
  partition, not a runtime negotiation.
- **Negative / cost:** we own correctness end-to-end (no upstream fixes); MacSeek-class feature
  debt (speculative drafter, server) lands on us at N4+; two native toolchains (CUDA 13.5 sm_75,
  Metal without MPP) plus AVX-512 intrinsics = three kernel surfaces to test.
- **Risk controls:** N1 ships a *correct-but-slow* full reference forward pass with oracle parity
  BEFORE any optimization (MacSeek/AGENTS.md principle); every kernel has a scalar fallback;
  Gate-0 engram/expert measurements (scripts/native/gate0-oracle.ps1) size the I/O tiers from
  data, not guesses; each milestone STOPs for owner approval (ROADMAP gate discipline).
