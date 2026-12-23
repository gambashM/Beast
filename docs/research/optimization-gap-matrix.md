# Optimization gap matrix — Strata vs pinned llama.cpp (77d428cd)

M1A deliverable. For each of the 14 research objectives: what Strata does
(commit `4f07a6b1` main / `d2f096475` v0.2.13, paths relative to each tree),
whether our pinned llama.cpp already implements the equivalent, relevance to
Beast hardware (RTX 2070 sm_75 + 7800X3D Zen 4 + M4 Pro), correctness notes,
porting complexity, and the benchmark/acceptance criterion that would justify
any work. Classification keys as in RESEARCH.md (E&V / E-U / P-A / H-S / P&E /
N-S). "llama.cpp status" was verified against `C:\Beast\llama.cpp` git history
and source, not assumed from older benchmarks (see strata.md §5.3).

Summary verdict: of 14 objectives, llama.cpp-at-our-pin already matches or
exceeds Strata on 5 (grouped GEMM, quant kernels, CUDA-graph-adjacent cache
lookup, multi-device layer split, prefix caching), partially matches on 5
(concurrency doorbell, residency adaptivity, PCIe overlap, large-chunk prefill,
SSD expert storage), and genuinely trails on 4 (decode-kernel micro-optimization
[EXPDEC], CPU/GPU doorbell concurrency as a first-class schedule, learned
routing profiles + policy replay tooling, KV streaming to host RAM). None of
the 14 covers multi-machine inference — Strata has none either (strata.md §4.3),
so Beast's two-node design remains unclaimed by every reference.

**Evidence status of the four "trails on" items: RESEARCH HYPOTHESES ONLY.**
They are source-inspected differences, not measured advantages on our hardware:
no Strata-vs-our-pin benchmark has been run by Beast (Strata is not installed;
running one requires owner approval and M1B idle windows — BENCHMARKS.md §6).
Third-party measurements (pepitedata, strata-vs-llamacpp) exist but used older
llama.cpp builds and different hardware (strata.md §5). Evidence tiers used in
this repo: *documented* (repo claims), *inspected* (read at a pinned commit),
*experimentally verified* (run by us with recorded output). Nothing below
"inspected" unless explicitly cited from BENCHMARKS.md §2.

---

## 1. Turing SM75 CUDA kernels (RTX 2070)

- **Strata**: BF16→FP16 tensor-core projection GEMM below sm_80
  (`engine/src/prefill/gemm.cu`, `STRATA_BF16_TC`; 20–34% prompt gain, output
  changes); Turing row-selection in fused prompt kernels (`t75`/`t75_ww`,
  `engine/src/prefill/moe_fused_iq.cu`, `fused_tile_rule.hpp:114–116`,
  `STRATA_PF_FUSED_SM75`); Turing-aware MLA kernels (no cp.async, m16n8k8 pairs,
  64 KiB smem pipelines, `engine/src/ling32/ling32_dev.cuh:218,305`); MMVQ-IL
  disabled on SM75 by design (`docs/MMVQ_IL_TABLE.md:21`); CI emulates
  `STRATA_EMULATE_CC=75`.
- **llama.cpp@pin**: CUDA arch matrix built per-device; IQ2 dequant + MMQ/MMVQ
  compile for sm_75 (E-U on our card — Qwen4 ran on it). No BF16-tensor-core
  emulation switch (Turing has no BF16 TC; llama.cpp uses FP16/FP32 paths
  natively). No SM75-specific fused MoE prompt kernel series.
- **Relevance**: HIGH — every Beast prefill number runs on this card.
- **Correctness**: STRATA_BF16_TC changes numerics (documented); EXPDEC-class
  kernels are bitwise-neutral; avoid BF16-TC-style trades in Beast without an
  oracle gate.
- **Porting complexity**: N/A as code (different engine). As *knowledge*: the
  m8n8k16 int8 path + 64 KiB smem constraints are design inputs if we ever write
  sm_75-specific kernels. LOW as reference-reading, HIGH as implementation.
- **Benchmark/acceptance**: M1 micro-bench: IQ2_XXS GEMM/matvec throughput on
  RTX 2070 via llama.cpp bench binaries; acceptance = measured baseline recorded,
  no regression vs upstream defaults.

## 2. AVX-512 expert kernels (Zen 4)

- **Strata**: full AVX-512/AVX2 ladder for IQ2-family + K-quants + Q2_0
  (`engine/src/kernels/cpu/iq_avx512.cpp` `iq512_gu_rows`/`iq512x_rows`
  ["DeepSeek-lane exact order"], `kq_avx512.cpp`, `q2_avx2.cpp`); Zen 4-specific
  decisions: grid-gather OFF (microcoded gathers, `iq_avx512.cpp:38–45`),
  256-bit AVX-VNNI unroll to dodge 512-bit lane penalties
  (`engine/src/quant/x86/dot_avx512.cpp:60`), per-quant Zen4 rates
  (`dot_x4_policy.hpp:6`), +25% decode measured on Ryzen 7600
  (`docs/release-notes-0.2.4.md:43`). Runtime CPUID dispatch
  (`expert_layout.cpp`).
- **llama.cpp@pin**: AVX-512 support exists in ggml-cpu (repack + vecdot paths,
  runtime-dispatched); Zen-4-tuned gather/VNNI policy **not verified present** —
  our pin's quant kernels predate any Strata-style Zen4 tuning claims and no
  equivalent policy comments were found. Class: E-U (AVX2 path validated via
  Qwen4 runs; AVX-512 dispatch on 7800X3D untested).
- **Relevance**: HIGH — Windows-node CPU MoE compute reads DDR5 at ~60 GB/s;
  kernel efficiency directly caps CPU-computed expert throughput.
- **Correctness**: both approaches must be oracle-gated (dot-order changes move
  logits).
- **Porting complexity**: as code — N/A (different codebase, MIT-compatible but
  kernel interfaces incompatible). As knowledge — the Zen4 gather-off and
  256-bit-VNNI findings are directly testable in llama.cpp via env/flags in M1.
- **Benchmark/acceptance**: M1: CPU quant-kernel probe (AVX2 vs AVX-512 forced
  via `GGML_CPU_ALL_VARIANTS`/ISA env where available) on 7800X3D; acceptance =
  recorded GB-core-ops/s + no correctness delta vs F32 reference on fixed prompt.

## 3. Concurrent CPU+GPU expert computation

- **Strata**: the doorbell protocol — two CUDA graphs per layer split at the
  router; `doorbell_publish/ring` copies activations+routes to mapped pinned
  host memory inside the graph (`engine/src/core/layer.cpp:438–453`); host
  spin-polls sequence, launches GPU hits-kernel and CPU pool misses
  concurrently (`engine/src/core/session.cpp:749–960`, comment :889–895);
  `--pcie-frac` divides misses between upload and CPU compute
  (`expert_source.hpp:454–536`); concurrency harness `concurrent_main.cpp`.
- **llama.cpp@pin**: partial. `--moe-cache-cpu-share` computes a share of cache
  misses on CPU **within the graph** (`d8f2a2a26` #34267 — E-U), and host
  experts compute on CPU by design; but the schedule is not a
  GPU-graphs/CPU-pool two-half-per-layer concurrency protocol with pinned
  doorbell handoff. Class for the doorbell schedule: N-S in llama.cpp; the
  *capability* (CPU computes some experts) is E-U.
- **Relevance**: HIGH — this is precisely how Beast wants Windows DDR5 +
  RTX 2070 used simultaneously.
- **Correctness**: combine step must be order-stable; Strata's moe_combine sums
  hits+misses on device.
- **Porting complexity**: HIGH (graph surgery in ggml-scheduler/CUDA backend).
  Defer: first measure how much `--moe-cache-cpu-share` + direct-I/O ring
  already recovers in M1; consider upstream PR #33946-class overlap first.
- **Benchmark/acceptance**: M2 candidate. Acceptance: measured CPU+GPU overlap
  (Nsight or timing counters) + TG gain ≥10% over best serial config on Qwen4,
  oracle top-1 unchanged.

## 4. Adaptive expert residency and routing profiles

- **Strata**: trace (`--dump-routing`) → offline profile builder + **policy
  replay/simulation tooling** (`make_profile.py`, `replay_cache_policy.py`,
  `bench_eviction.py`) → runtime profile preload (`--expert-profile`) + adaptive
  swaps every 4 windows (`--adapt-every`, "compulsory-miss" policy,
  `expert_source.hpp:569`) + learned-profile persistence (`--expert-profile-save`)
  + `STRATA_RAM_ADAPT`. Shipped DeepSeek profiles `data/dsv41/profile-*.bin`.
- **llama.cpp@pin**: CRF-classed LRU eviction is adaptive but count-driven, not
  profile-driven; no routing-trace dump, no offline policy replay, no shipped
  profiles. `--fit` sizes but doesn't rank. Class: profile tooling N-S; adaptive
  eviction E&V.
- **Relevance**: HIGH — hit rate is the TG lever (BENCHMARKS §4.1; Strata sweep
  shows the cliff below ~83% residency on a slow bus).
- **Correctness**: none (placement only) — big advantage: testable without
  oracle.
- **Porting complexity**: LOW-MED. A trace dumper + replay tool around
  `llama_moe_cache` stats is additive, non-invasive. Best ROI item in this matrix.
- **Benchmark/acceptance**: M1/M2: dump traces on Qwen4 + (when loadable)
  DeepSeek; replay against LRU vs CRF-class vs profile-static; acceptance =
  simulated hit-rate table + measured TG delta ≥5% for best policy at fixed
  cache MiB.

## 5. Asynchronous PCIe transfers and double buffering

- **Strata**: layer-overlap prefetch (next layer's experts stream while current
  layer's attention runs; `pl_stream[]`, double-buffered `pl_mtp_ev` events,
  `generate.cpp` ~:25067); batched uploads `cudaMemcpyBatchAsync` +
  `cudaMemcpyFlagPreferOverlapWithCompute` (`--pcie-mode dma`,
  `STRATA_DMA_BATCH`; **opt-in, no published end-to-end win**); expert swap
  stream `adapt_stream`.
- **llama.cpp@pin**: direct-I/O ring pipelines reads with uploads for host
  experts (E&V); prefill host-expert upload/compute overlap (#33946) **absent**;
  `ggml_backend_dev_caps.async` exists; CUDA pinned-memory API present
  (`ggml/include/ggml-cuda.h:33`). Class: ring E&V; layer-overlap prefetch N-S;
  batched-DMA N-S.
- **Relevance**: MED-HIGH — our PCIe is Gen3/Gen4-class on a desktop 2070;
  pepitedata shows overlap was worth 0.32 s/4K-prompt (TTFT) on their box.
- **Correctness**: event ordering only; low risk.
- **Porting complexity**: MED (scheduler + backend work). Watch for upstream
  #33946 landing first — then this becomes a rebase, not a build.
- **Benchmark/acceptance**: M2/M3. Acceptance: TTFT improvement ≥15% at 4K
  prompts with GPU-idle time reduced (Nsight or cudaEvent timing), TG unchanged.

## 6. GPU-side synchronization and CUDA graph execution

- **Strata**: captured per-window decode/verify graphs, recaptured on VRAM
  pressure (`generate.cpp:19296,19431,23524–23539`); graph-exec caches
  `win_graphs`/`mtp_graphs`; PDL guarded by capture checks.
- **llama.cpp@pin**: CUDA graphs already a core execution mode; **plus the piece
  Strata's design predates**: in-graph moe-cache lookup+fill (`ade310008` #33963,
  which removes the per-layer host round trip that motivated Strata's split
  graphs) and in-graph CPU share (`d8f2a2a26`). Class: E&V/E-U — parity or lead.
- **Relevance**: HIGH but already covered. Action = verify our pin's graph +
  cache interaction on Qwen4 in M1 (the strata-vs-llamacpp repo measured the
  *old* build paying 50 graph splits/token; our pin should not).
- **Benchmark/acceptance**: M1: graph-mode on/off A/B on Qwen4 decode; log
  splits/token; acceptance = recorded, no regression.

## 7. Grouped expert GEMM and quantized matrix ops

- **Strata**: default = llama.cpp MMQ grouped int8 GEMM (they vendored the rules
  — `fewrows.hpp`, `equal_cut_rule.hpp`); own fused int8 TC prompt kernels
  `STRATA_PF_FUSED` (sm_80+; MMQ on sm_75); EXPDEC decode kernels
  (`expdec_gu_kernel`/`expdec_down_kernel`, shared-memory activation staging,
  **bitwise identical**, tuned on RTX 2080 Ti — `docs/EXPERTDEC.md`,
  `iq_kernels.cu`).
- **llama.cpp@pin**: MMQ/MMVQ grouped paths E-U (ran Qwen4 on 2070); IQ2 dequant
  kernels for sm_75 present; Gate/Up/Swiglu fusion landed (`4fd791031` #34973);
  no EXPDEC-class shared-memory staging for routed-expert decode matvec — that
  specific micro-optimization is N-S.
- **Relevance**: MED-HIGH — EXPDEC measured ~1.5 ms/token decode kernel delta in
  pepitedata's traces (part of Strata's residual lead); 2080 Ti tuning
  transfers conceptually to 2070.
- **Correctness**: EXPDEC is bitwise-neutral by construction (their test
  `expdec_bench`) — the model to imitate.
- **Porting complexity**: HIGH (new CUDA kernel in ggml-cuda, verify-window
  semantics). M4+ candidate, only after M1-M3 data shows decode kernels bound.
- **Benchmark/acceptance**: micro-bench routed-expert matvec (IQ2_XXS, n=1..8)
  before/after; acceptance = ≥10% kernel-time reduction, bitwise-identical
  outputs on fixed prompts.

## 8. Large-chunk prefill optimization

- **Strata**: `--prefill auto` = largest chunk the expert cache can lend, cap
  8192 (variants 16K/32K) (`generate.cpp:1205–1228,4441–4459`); `--prefill-pipe`
  pipeline chunks; yield-tokens 512; fused kernels +16–22% prompt (0.1.36).
- **llama.cpp@pin**: `-b/-ub` batching fully configurable (pepitedata's tuned
  profile used `-ub 2048` for a ~2× TTFT win — same lever); chunk scheduling via
  scheduler; no "cache-lends-VRAM-to-prefill" coupling. Class: E-U (batch knobs),
  cache-coupled auto-chunk N-S.
- **Relevance**: MED — mostly a tuning lever we already have; the auto-sizing is
  a convenience.
- **Porting complexity**: LOW if desired (planner-side), but low priority.
- **Benchmark/acceptance**: M1 flag sweep already covers `-ub`; acceptance =
  recorded PP curve vs `-ub`.

## 9. SSD-backed expert storage

- **Strata**: three-tier (VRAM cache → RAM copies → file tier); per-drive
  startup benchmark choosing mmap vs O_DIRECT (`expert_source.cpp:867–890`;
  Windows unbuffered handle); staged `pread_full()` reads with counters, never
  page-faulted on the hot path (:1491); router-lookahead io-prefetch with
  confidence scheduling + page-cache-watermark gating; v0.2.13 DeepSeek path:
  `--ssd-cache GB --ssd-policy lru|lfu|lfulru` + runtime-learned placement.
- **llama.cpp@pin**: direct-I/O expert ring for host experts E&V (Windows
  F_NOCACHE, our validated 18.46 TG restricted-cache run); `--load-mode dio`
  whole-model; macOS direct I/O (`4f70dda52`); lazy row reads for engram/embd
  (E-U). Missing: multi-tier RAM/SSD expert movement with policies, prefetch
  scheduling, per-drive auto-choice. Class: ring E&V; tiers N-S (as integrated
  system); MacSeek designs cover the gap (P-A).
- **Relevance**: HIGH — both nodes stream experts from SSD; this is Beast's
  core module (ARCHITECTURE §3).
- **Correctness**: read-path only; oracle-gated at integration.
- **Porting complexity**: MED — extending `llama_moe_cache`'s ring with a RAM
  tier + policy hooks is additive.
- **Benchmark/acceptance**: M2. Acceptance: sustained TG at forced low residency
  (e.g. 25% of experts) ≥ current 511-MiB-test baseline + hit-rate/GB-s counters
  exposed; no swap/page-fault storms (recorded).

## 10. Speculative decoding and acceptance

- **Strata**: controller maximizing E[tokens]/T across none|suffix|MTP, K_MAX 8,
  EMA per-position acceptance, admission tests (`src/spec/controller.cpp`,
  `verify.hpp`, v0.2.13); zero-weight suffix drafter (trigram, ~20 B/token);
  DFlash2 block drafter (+Metal); DeepSeek DSpark drafter with
  `min(1, p/q)` acceptance (`ds4_model.hpp:160`).
- **llama.cpp@pin**: broader menu — DSpark/DFlash/DFlash2/LiliCorr/MTP + four
  n-gram variants with server-side acceptance instrumentation
  (`common/speculative.cpp`, RESEARCH.md §3E). What Strata has that llama.cpp
  lacks as a *system*: the cross-drafter E[tokens]/T controller with online
  acceptance EMA and admission control. Class: impls E-U; controller N-S
  (P&E to port the idea).
- **Relevance**: MED — n-gram path is free upside for Beast TG; controller idea
  matters if we run multiple drafters.
- **Correctness**: acceptance must preserve target distribution (rejection) or
  greedy exactness (synth); llama.cpp's paths are upstream-tested.
- **Porting complexity**: LOW for n-gram (config); MED for a Beast controller.
- **Benchmark/acceptance**: M1 flag-level A/B (ngram-simple/mod) on Qwen4;
  acceptance = acceptance-rate + TG table, output equality under greedy.

## 11. KV cache streaming and prefix caching

- **Strata**: KV streaming — authoritative K/V in pinned host RAM, VRAM page
  pool with clock eviction, in-graph resolve + zero-copy refill
  (`kv_stream.hpp`, v0.2.13; auto from 64K ctx); `--kv-grow` VMM elasticity;
  prompt-cache tail/boundary caching; KVA approximate state (opt-in).
- **llama.cpp@pin**: prefix cache + context shift E&V; KV quant `-ctk/-ctv` E-U;
  dsv4/dsa/msa compressed caches E-U; **no KV streaming to host RAM with VRAM
  page pool** — N-S (Splash's KvPageTier is the other P-A source).
- **Relevance**: MED now (128K target), HIGH later (Beast wants 128K+ with
  expert arenas hungry for VRAM/RAM).
- **Correctness**: streaming must be transparent to attention math; highest
  subtle-bug risk in this matrix.
- **Porting complexity**: HIGH. Defer past M3 unless 128K forces it.
- **Benchmark/acceptance**: only when 128K gate is approached: NIAH-style needle
  at 128K, KV-quant KL gate, TG@128K recorded.

## 12. Multi-device partitioning

- **Strata**: layer split w/ Main/Helper roles + pipeline windows; helper expert
  caches + peer tier over pinned host buffers; sFNX tensor-split (page-locked
  host sums). **Single machine only; no multi-machine transport** (verified).
- **llama.cpp@pin**: ggml-rpc layer split E&V (our 433 PP/26 TG run); `-sm
  tensor/row` E-U; NCCL multi-node TP exists upstream (`71efc559a`) but needs
  NCCL/RDMA class fabric — not 1 Gbps Ethernet. Per-device cached experts
  (`c4b6890f8`) E-U.
- **Relevance**: HIGH — and here llama.cpp+Beast leads all references: none of
  the four engines does two-machine inference. Beast's differentiation stands.
- **Correctness**: partition boundaries only.
- **Porting complexity**: N/A (use RPC first); the M2+ work is worker-local
  loading + expert path (ARCHITECTURE §4).
- **Benchmark/acceptance**: M1 re-run of the validated two-node Qwen4 config;
  acceptance = reproduced within noise of recorded 26.16 TG synthetic.

## 13. Metal implementation and M4 compatibility

- **Strata**: real Metal engine with own MSL kernels + CUDA-names compat shim
  (`metal_compat/`); full DeepSeek path at v0.2.13 on Metal
  (`metal/src/engine/ds4_*`, `msl/ds4_*.metal`), measured M5 Max 128 GB **and
  M4 Mac mini 32 GB**; macOS 15+; only M5-specific hint is
  `STRATA_METAL_PROMPT_EXPERTS=v3` layout (off on pre-M5). No Metal 4 tensor
  API usage found (`simdgroup_matrix` only).
- **llama.cpp@pin**: ggml-metal backend with IQ2 kernels E-U (ran Qwen4 via
  oMLX-adjacent paths? — no: our Metal runs were llama.cpp RPC on the Mac,
  E&V); Metal 4 not required.
- **Relevance**: MED — Mac node needs working Metal IQ2/DSv4 paths; Strata
  proves M4-class feasibility for this model class (32 GB M4 mini streaming).
- **Correctness**: standard oracle gating.
- **Porting complexity**: N/A — use ggml-metal. Strata's Metal code is a design
  reference for expert streaming on macOS (their ds4 Metal engine handled the
  same 280 GB-class problem on 32–128 GB Macs).
- **Benchmark/acceptance**: M1 (idle window): Mac single-node load attempt +
  Metal IQ2 probe; acceptance = recorded, loadability answer.

## 14. Historical DeepSeek-specific execution paths (v0.2.13)

- **Strata**: `src/dsv41/` engine (Maya port): dense in VRAM, experts
  VRAM+CPU-in-place-from-file, Engram 202.8 GB on SSD with reader-thread row
  prefetch + bounded clock cache (`ds4_engram_io.hpp`), `--ssd-cache` +
  lru/lfu/lfulru, learned runtime placement, shipped profiles, DSpark drafter,
  `--tp N` multi-GPU dense blocks, split-KV sparse attention
  (`ds4_attn_split.cuh`), fp4 KV layout, 5-vs-6-expert "faster mode" rule.
- **llama.cpp@pin**: `deepseek41` arch + Engram lazy reads + dsv4/dsa/msa caches
  + MoE cache/direct-I/O (RESEARCH.md §3) — same problem space, different
  maturity: Strata's version was shipped, profiled and user-measured on real
  DeepSeek-V4.1-Flash boxes (R9700 4×, M5 Max); ours is upstream code never
  successfully loaded by us.
- **Relevance**: HIGH — a complete, source-inspected out-of-core DeepSeek
  execution path (status: *inspected*; its performance claims are *documented*
  by Strata's authors on R9700/Mac hardware, *not experimentally verified* by
  us). Reconciliation with MacSeek: MacSeek is the other reference with a
  DeepSeek-V4.1-Flash out-of-core engine — it is *actively maintained for 1214*
  (README documents 1214 UD-IQ1_S and IQ2_XXS-Engram runs) and its design docs
  are the most detailed, but it is Metal/M5-only and its numbers are also
  author-reported. Neither engine's DeepSeek capability is verified on our
  hardware, and **Strata's v0.2.13 compatibility must not be assumed to extend
  to our UD-IQ2_XXS 1214 checkpoint** (their shipped profiles/targets were
  IQ1-class packs on different hardware; RESEARCH.md Q8). Strata's flag matrix
  (`--vram-experts`, `--ssd-cache`, profiles, engram threads) remains a
  ready-made hypothesis list for our M1 DeepSeek load diagnosis.
- **Correctness**: their docs acknowledge determinism caveats (Mac engram thread
  pinning; Strata temp-0 repeatability complaints in SOTAAZ testing when experts
  split GPU/CPU) — Beast must oracle-gate any adopted idea.
- **Porting complexity**: N/A as code (removed from main; would require
  checking out v0.2.13 and its Maya lineage — MIT, permissible with notices).
  As design: feeds ARCHITECTURE §3 directly.
- **Benchmark/acceptance**: M1 load-diagnosis matrix informed by their flags;
  acceptance = DeepSeek load outcome documented (ROADMAP M1 criterion 1).

---

## Cross-cutting notes

1. **Benchmark hygiene**: all three external references have confounds (old
   llama.cpp builds, different KV formats, drafter on/off, home-model bias,
   thermal states). Beast's comparison protocol (BENCHMARKS.md §6) fixes: same
   GGUF, same tokenized prompts, spec off initially, matched budgets, cold+warm,
   repeats, our pin.
2. **License path**: Strata MIT + ggml MIT + Maya MIT notices — any design
   adoption is clean; any code adoption carries notices (LICENSES.md §3).
3. **What we should NOT copy**: hy4-flash's model-specific tricks until its
   relationship to DeepSeek-V4.1-Flash is established (strata.md §4.5);
   `STRATA_BF16_TC`-style numerics-changing switches without oracle gates;
   the 5-vs-6-expert "faster mode" rule (quality trade, `DS4_DEFAULTS=026`).