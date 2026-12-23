# Research note: Strata

- Repo: https://github.com/Niko1221/Strata
- Main HEAD inspected: `4f07a6b1821ddb9f367ed113d68341d7761b1ceb` (2026-12-16,
  "Merge x1-rtx30-defaults … into int-0233") → cloned to `references/Strata`.
- Historical DeepSeek source: tag `v0.2.13` = commit
  `d2f096475817d4666c364c820b0ca830f751cfc5` (2026-11-08) → worktree at
  `references/Strata-v0.2.13` (both gitignored). **Verified, not assumed**:
  `docs/DEEPSEEK41.md` at HEAD states "Version 0.2.13 was the last one that set
  it up and started it"; removal happened via the "DeepSeek out (1..7/7)" commit
  series plus `1ce0a315a` "Delete third_party/strata-llama and the two-release
  ggml / gguf-py overrides". 425 files mention deepseek at v0.2.13.
- License: **MIT** — `LICENSE`: "Copyright (c) 2026 Niko1221 and the Strata
  contributors". Component licenses (docs/HOW_IT_WORKS.md "License" +
  `notices/`, verified):
  - `engine/third_party/` (listed): `ggml`, `strata-ggml` (frozen ggml-base +
    ggml-cpu + llama.cpp MMQ kernels; at v0.2.13 pinned to upstream `3cf03257f`
    per its UPSTREAM.md), `strata-gguf-py`, `sfnx` (MIT, John Fink — powers
    `strata-split`), `zstd-dec`, `gufo`, `libstrix`, `stb`. At HEAD there is
    **no llama.cpp fork in the tree**; the historical full fork
    `third_party/strata-llama` was deleted by `1ce0a315a`. At v0.2.13,
    `third_party/` also carried `project-maya` (MIT notice; source of the
    DeepSeek engine port) and `antirez-ds4` (notice stub).
  - `notices/DFLASH2-TJM8874-MIT.txt` — two DFlash2 kernels
    (`k_df2_tile_part`, `k_df2_select` in `engine/src/inkling2/cuda/ink_dflash2_kernels.cuh`)
    adapted from tjm8874's DFlash2 implementation, MIT.
  - `notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt` — DFlash2 drafter weights
    derived from `incoai/Inkling-2-Mini-DFlash2` (Inco AI / z-lab, Apache-2.0).
  - `notices/QWEN4-35B-A3B-APACHE-2.0.txt` — small Qwen4 tokenizer/chat-template
    test files, Apache-2.0.
  - Web-app font SIL OFL 1.1; one docs vector Qwen Community License 1.0.
  - Credits (docs/HOW_IT_WORKS.md): "built with parts of llama.cpp/ggml (MIT)";
    ideas acknowledged from **Splash**, ninfer, HyperQwen.
- Backends: CUDA (`engine/src`), HIP, SYCL (`engine/sycl/`), and a real Metal
  engine in `engine/metal/` (MSL kernels + host runtime; measured on M5 Max/M4/
  M1 Max per docs).

## 1. What Strata is

A single-machine MoE inference engine tuned for Qwen3.8-Flash-Next-class models
(48–64 layers × 256 experts) on consumer PCs where experts exceed VRAM. Its
headline architecture (docs/HOW_IT_WORKS.md): **all experts pinned in system
RAM; a VRAM expert-cache holds the most-used experts; the CPU computes uncached
experts concurrently in place (AVX-512/AVX2); large lookup tables live on SSD
with row-granular reads.** DeepSeek-V4.1-Flash was supported through v0.2.13
(removed Nov 2026 — owner decision; model files left on disk).

Vendor-measured speeds (docs/DETAILS.md, RTX 5070 12 GB laptop, Qwen3.8-Flash-
Next, MTP spec on): e.g. Q2_0 1 299–2 171 tok/s prefill at 4K–32K, 73–93 tok/s
decode at 1K–64K. Different model class and hardware than Beast — not targets,
context only.

## 2. GPU-side findings (main HEAD)

### 2.1 Turing SM75 (directly relevant to RTX 2070)

- BF16 projections below sm_80 convert BF16→FP16 and run FP16 tensor cores with
  FP32 accumulation: `engine/src/prefill/gemm.cu`; `STRATA_BF16_TC` env (doc
  reports 20–34% prompt gain on Turing, output changes — correctness tradeoff).
- Fused int8 tensor-core prompt kernels have a **Turing row-selection path**
  (`t75`, `t75_ww` 64→128-row widening): `engine/src/prefill/moe_fused_iq.cu`,
  rules in `engine/include/strata/prefill/fused_tile_rule.hpp:114-116`
  (sm_75 int8 m8n8k16, 128 routed rows), env `STRATA_PF_FUSED_SM75`
  (`engine/include/strata/prefill/own_only_switches.hpp:77`).
- MLA/GDN kernels handle Turing limits explicitly: no `cp.async` (register
  copies), two `mma.sync.m16n8k8` per k16 step, 64 KiB smem one-stage pipeline:
  `engine/src/ling32/ling32_dev.cuh:218,305`, `ling32_mla_exp.cu:50,77,284`;
  64 KiB opt-in smem block limit `engine/include/strata/prefill/gdn_chunk_layout.hpp:10`.
- MMVQ interleaved-activation matvec (`native_mmvq_il`,
  `engine/src/kernels/cuda/native_mmvq.cu`) is **off on SM75 by design**
  (docs/MMVQ_IL_TABLE.md:21) — its fast table path needs sm_80+; only sm_61 has
  a special table.
- Build/test infrastructure: `engine/cmake/backends/cuda.cmake` refuses
  pre-sm_75 (except `STRATA_EXPERIMENTAL_SM60`); `STRATA_SM75_PERF=0` disables
  the Turing kernel series (default on); CI test `prefill_fused_iq_test_sm75`
  emulates `STRATA_EMULATE_CC=75`.

### 2.2 Quant kernels and grouped expert GEMM

- IQ2-family dot kernels: `engine/src/kernels/cuda/iq_kernels.cu` —
  `vec_dot_q2_0_q8_1` (:147), IQ2_XXS `Split<16>` (:1207), IQ2_XS `Split<17>`
  (:1282), `dq_q2_0` (:3800).
- **EXPDEC** (docs/EXPERTDEC.md, `STRATA_EXPDEC`): the flagship decode-kernel
  optimization. For a verify window's routed experts resident in VRAM, stage the
  group's activation entries in shared memory in a bank-conflict-free layout
  (two 16-byte loads per call), R rows per lane, rb rows per block amortizing
  staging over 35–140 KB of weights, codebooks in smem. Kernels
  `expdec_gu_kernel` / `expdec_down_kernel` in `iq_kernels.cu`; API
  `native_expert_set_expdec*` (`engine/include/strata/kernels/iq_kernels.hpp`).
  **Bitwise identical to the default kernels** (checked by `expdec_bench`).
  Tuned and measured on an **RTX 2080 Ti (Turing)** — the closest published
  tuning target to our RTX 2070. Default off on CUDA (opt-in), default on for
  gate/up + Q2_0-down on RDNA4.
- Grouped expert GEMM for prefill: default is llama.cpp's MMQ grouped int8 GEMM
  (rules `engine/include/strata/prefill/fewrows.hpp`, `equal_cut_rule.hpp`,
  `fp16_rows_rule.hpp`); Strata's own fused int8 TC prompt kernels
  (`engine/src/prefill/moe_fused.cu`, `moe_fused_iq.cu`, opt-in
  `STRATA_PF_FUSED=1`, sm_80+; **sm_75 falls back to MMQ** per
  `engine/include/strata/prefill/moe_fused.hpp:2`). +16–22% prompt on RTX 5070
  (docs/DETAILS.md:1670, 0.1.36).

### 2.3 Expert residency, profiles, elasticity

- `engine/src/core/expert_cache.cpp` — slot storage + residency table;
  segmented VRAM allocation via CUDA VMM (`--vram-elastic`,
  `vram_segment_mib` default 512) so `POST /v1/vram` can unmap/remap segments
  to lend VRAM to other programs (docs/VRAM_ELASTIC.md); floor 128 slots;
  NVML free-VRAM sensing (`STRATA_VRAM_FREE=device`, Windows).
- `engine/src/core/expert_source.cpp` (435 KB) — the storage adapter: pinned
  host blobs, file tier, expert-pool workers, nibble packs
  (`expert_nibble.hpp`), foresight swap, peer/remote experts.
- **Routing profiles**: run once with `--dump-routing trace.bin`, build a
  ranking profile with `terminal/tools/make_profile.py`, load with
  `--expert-profile` (format pinned by
  `engine/tests/core/expert_profile_save_test.cpp`); `--reorder` orders by the
  user trace first. Offline policy evaluation: `terminal/tools/replay_cache_policy.py`,
  `bench_eviction.py` (replays a routing trace against eviction policies).
  Runtime policy: adaptive tier promotes most-routed missing experts; grow-back
  returns experts to the same slots (docs/VRAM_ELASTIC.md).
- Disjoint multi-card caches: `STRATA_DISJOINT_ADAPT=1` excludes helper-owned
  experts from primary promotion (`engine/src/core/remote_experts.hpp`,
  `peer_experts.hpp`; docs/DISJOINT_EXPERT_CACHE.md — noted there as a
  draft-stage port, not fully validated).

### 2.4 PCIe overlap and double buffering

- `--pcie-mode dma` + `STRATA_DMA_BATCH=0|1|2`: batched expert uploads via
  `cudaMemcpyBatchAsync` (CUDA ≥13.0; `=2` adds
  `cudaMemcpyFlagPreferOverlapWithCompute`, CUDA 13.4); sources must be pinned
  host blobs; parity test `dma_batch_parity`. **Default 0 (opt-in); no
  demonstrated end-to-end speedup published.**
- Layer-overlap prefetch: next layer's experts stream over PCIe while the
  current layer's attention runs (docs/HOW_IT_WORKS.md:51); pipeline streams
  `pl_stream[]` + events `pl_mtp_ev[l1 & 1]` (double-buffered) in
  `engine/src/program/generate.cpp` (~:25067, :27092); `--pipeline-windows`.
- Expert swap stream `adapt_stream`/`adapt_ev` (generate.cpp:17903–18343);
  per-block copy events `pm_copied[]`.

### 2.5 CUDA graphs and synchronization

- Decode/verify run through **captured per-window CUDA graphs** cached by
  token-count and recaptured on VRAM pressure
  (`engine/src/program/generate.cpp:19296,19431,23524-23539`); capture pattern
  visible in `engine/src/kernels/gr_parity.cpp:214-251`. Graph-exec caches
  `win_graphs`/`mtp_graphs` (SYCL mirror
  `engine/src/split/sycl/src/engine_common.dp.cpp`).
- Event-based sync throughout (`cudaEventRecord`/`cudaStreamWaitEvent`/
  `cudaEventSynchronize`); programmatic dependent launch guarded by capture
  checks (`engine/include/strata/kernels/pdl.hpp`).
- Relevance: this is the same class of machinery as llama.cpp PR #33963
  (in-graph moe-cache lookup) which **our pin already has** (`ade310008`).

### 2.6 Large-chunk prefill

`--prefill CHUNK` / `--prefill auto` (largest chunk the expert cache can lend,
default cap 8192, `:16384`/`:32768` variants) —
`engine/src/program/generate.cpp:1205-1228,4441-4459`; env
`STRATA_PREFILL_AUTO_MAX`; `--prefill-pipe R` (layer-split pipeline chunks);
`--prefill-yield-tokens` (`engine/src/program/prefill_yield.hpp`, default 512).

### 2.7 SSD-backed expert storage

`engine/src/core/expert_source.cpp`: **chooses mmap vs O_DIRECT per drive by a
startup benchmark** (:867-890: probes `O_DIRECT` open, `mmap(PROT_READ,
MAP_SHARED)`, and buffered mmap; Windows `CreateFileMappingW` :1643, unbuffered
handle #286/:857). Reads go through `pread_full()` (:1134) into staging buffers
with counters (`io_pread_bytes_/us/n`) — experts are **staged, not page-faulted**
(:1491); io-prefetch of what the page cache lacks (:1922). Same principle as
MacSeek (no mmap faults on the hot path) and as our validated llama.cpp
direct-I/O ring — three independent convergences on this design.

### 2.8 Multi-device

- **Layer split** (docs/MULTI_GPU.md): contiguous layer ranges per card; last
  card = "Main" (head + MTP draft), others = "Helper" (layers + own expert
  caches); `--layer-split auto|18|16,32`, `--gpu-roles`, pipeline windows;
  fit math `terminal/strata_control/gpu_fit.py`.
- **Helper expert caches**: `--expert-cache-device1..3` (extra cards holding
  expert slots only) + `--peer-device` peer tier; results return "through
  private pinned host buffers" (docs/SECOND_GPU.md).
- **Tensor split** (`strata-split`, docs/SPLIT_ENGINE.md): every card gets a
  share of every layer, layer sums exchanged through **page-locked host
  memory**; vendored from sFNX (MIT). No P2P/NVLink transport.
- **Split-serve** (docs/SPLIT_SERVE.md): prompt read on one card, decode on
  another, session handed over in RAM.
- CPU+GPU concurrency is the expert-cache design itself (§2.3), not a split.

### 2.9 Metal backend and M4 compatibility

- `engine/metal/` is a genuine Metal engine: MSL kernels
  (`kernels/gemv.metal`, `dense_mm.metal`, `mm_i8.metal`, `gdn*.metal`,
  `gr*.metal`, `mma.metal`, `hcf.metal`, …), host runtime
  (`metal/src/gpu/runtime.cpp`, `metal/include/strata/gpu/{metal,runtime}.hpp`).
  Experts stream from SSD on 32/34 GB Macs; docs claim measurement on **M5 Max,
  M4 and M1 Max** — i.e. evidence the code runs on pre-M5 (M4-class) hardware,
  though no published M4 numbers were found in docs at inspection time.
- `engine/metal/include/metal_compat/` is a **CUDA-names compat shim** (mirrors
  HIP's `hip_compat/cuda_runtime.h`): `cuda_runtime.h`, `cuda_fp16.h`,
  `mma.h`, `immintrin.h` etc. forward to the Metal runtime so shared host
  sources compile unchanged. No SM75/tensor-API concept on Metal
  (`cudaStreamIsCapturing` reads "not a Turing card").
- Beast relevance: proves a shared-CUDA-source/Metal-port strategy works
  outside ggml; but Strata's Metal path targets its own model families
  (Qwen3.8-Flash-Next/GDN/etc.), not DeepSeek-V4.1 (removed from main).

## 3. CPU side and CPU+GPU concurrency (main HEAD)

### 3.1 AVX-512 / AVX2 expert kernels

Layout: `engine/include/strata/kernels/cpu/` + `engine/src/kernels/cpu/`.
Per-format coverage (verified in headers + dispatch switches):

| Format | AVX-512 | AVX2 |
|---|---|---|
| IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ3_S(21), IQ2_S(22) | `iq_avx512.cpp`: `iq512_gu_rows`, `iq512_rows`, `iq512x_rows` ("DeepSeek-lane exact order"), `iq512_fused_gu_rows`; per-format `Fmt<16/17/18/21/22>` switch at :621–681 | `iq_avx2.cpp` + `iq_avx2_rows.inl`: `iq256_gu_rows`, `iq256_rows`, `iq256x_rows`, `kIq256Gather`/`kIq256Vnni` variants |
| Q4_K/Q5_K/Q6_K/Q5_1/Q8_0 | `kq_avx512.cpp`: `kq512_gu_rows`, `kq512_rows`; fused int8 experts `i8_cpu_avx512_quantize/_expert/_expert_wide` | `kq_avx2.cpp`: `kq256_gu_rows`/`kq256_rows` |
| Q2_0 (Strata canonical pack) | `expert.cpp` (`s2_expert_vnni*`) | `q2_avx2.cpp` (+AVX-VNNI via `__attribute__((target("avxvnni")))`, :22–26) |
| IQ4_XS/IQ4_NL, Q5_0, NVFP4, trellis TQ, Q4S | partial (`iq4nl256_down_rows`, `q50_512_down_rows`, `nvfp4_avx512.cpp`, `tq_avx512.cpp`, `q4s_cpu.cpp`) | yes for most |

All ops are multi-token dot products / gate-up SwiGLU rows against Q8_K/Q8_0/Q8_1
activations; pool dispatch in `engine/src/kernels/cpu/native_expert.cpp`.

**Zen 4 relevance (our 7800X3D):**
- Runtime ISA detection: `cpu_avx512_ok()` (F/BW/VL/VNNI/VBMI), `cpu_vnni_ok()`,
  `cpu_avxvnni_ok()` (CPUID 7.1:EAX[4]), `cpu_gather_fast()` —
  `engine/include/strata/kernels/cpu/expert_layout.{hpp,cpp}`.
- **Zen 4 gather policy**: Zen 4's 512-bit gathers are microcoded, so grid-gather
  decode is OFF by default on Zen 4 (`iq_avx512.cpp:38–45`; policy notes
  `expert_layout.hpp:104–114`), override `STRATA_IQ_GATHER=1/0`.
- **Zen 4 codegen note**: 2-way-unrolled 256-bit AVX-VNNI chosen to avoid 512-bit
  cross-lane insert/extract and k-mask transition penalties on Zen 4
  (`engine/src/quant/x86/dot_avx512.cpp:60`).
- Measured-on-Zen4 tuning: per-quant rates for Ryzen 7 255
  (`engine/include/strata/quant/dot_x4_policy.hpp:6`); "default rows win at 1
  token on Zen 4" (`native_expert.cpp:740`); a shape 5–11% slower on Zen 4 was
  dropped (`iq_avx512.cpp:777`); release note 0.2.4: AVX-512 auto-selected on
  Zen 4/5, +25% decode on Ryzen 5 7600 + RTX 5070
  (`docs/release-notes-0.2.4.md:43`).
- Software prefetch distance `STRATA_IQ_PREFETCH` (default 2048,
  `iq_avx512.cpp:48–53`).

### 3.2 Thread pool and placement

- `engine/src/kernels/cpu/pool.cpp` (100 KB) — `ExpertPool`: flat batch,
  epoch-tagged CAS job claims (one 64-bit word), spin-then-sleep park protocol.
  Tests: `pool_test.cpp`, `pool_determinism.cpp`, `pool_stress.cpp`.
- Worker plan (`engine/include/strata/kernels/cpu/pool_plan.hpp`): 1 worker/physical core (never SMT), −1 core at
  ≥17 cores, socket-aware, cgroup-quota-aware. Flags `--pool-workers`,
  `--pool-cores LIST` (manual chiplet control, DETAILS.md:1447), `--pool-affinity`
  (hybrid P/E), `--host-core` (Windows GPU-IRQ avoidance), `--aux-cpus`.
- Pinning: yes, one per physical core, named threads; topology via
  `GetLogicalProcessorInformationEx` (Win) / sysfs (Linux). NUMA: 2-node split on
  Linux only (`numa_pool.hpp`); Windows count-only. **No Zen4/CCD auto-placement
  in the Qwen engine** (CCD spreading exists only in the separate hy4flash/Inkling
  engines, `engine/src/hy4flash/run/hy4_cpu_experts.cpp:1912`).
- `portable.cpp` = aarch64 stub TU (x86 kernels abort; NEON bf16 router dot only).

### 3.3 Concurrent CPU+GPU expert computation — the doorbell protocol

This is Strata's core architectural answer to "use both devices for MoE":

- `engine/src/core/layer.cpp:438–453` (`moe_route`): after routing, a kernel
  `doorbell_publish` copies the layer's normed activation + routed ids/weights
  into **mapped pinned host memory**, then `doorbell_ring` bumps a sequence
  number — captured into the CUDA graph.
- `engine/src/core/session.cpp:749–960` (`session_loop`): **two CUDA graphs per
  layer, split at the router** (`pre[l]` ends at the doorbell ring; `post[l]`
  combines). Host spin-polls the sequence number (mapped pinned; note
  `cudaEventQuery` per iteration is required, :856–863), then launches the GPU
  half for VRAM-resident experts **and** the CPU pool for misses concurrently —
  "THE GPU'S HALF GOES FIRST, SO IT RUNS WHILE THE CPU DOES ITS HALF"
  (:889–895). `moe_combine` sums hits+misses in `post[l]`.
- Miss division: `--pcie-frac` splits misses between PCIe upload and CPU compute
  (`PciePick::pick`, `expert_source.hpp:454–536`), minimizing max(GPU, CPU) time.
- Concurrency harness: `engine/src/core/concurrent_main.cpp`.
- Router look-ahead: `STRATA_L3_PF=1` prefetches next-layer routing (DETAILS.md:1288).

### 3.4 Routing profiles and adaptive residency

- Trace: `--dump-routing PATH` (`generate.cpp:1076,1551,4338,12450–12458`) —
  per layer per position: routed ids+weights.
- Profile: `terminal/tools/make_profile.py` → `expert-profile.bin` (magic STRP,
  v1; ranked **(layer, expert)** pairs — not expert-pair co-occurrence; format
  pinned by `engine/tests/core/expert_profile_save_test.cpp`). `--reorder` is a
  make_profile flag (`rank_profile()`, :73–97), not an engine flag.
- Runtime: `--expert-profile P` preloads VRAM tier ordering; **adaptive on top**:
  `--adapt-every N` (default 4 windows) swaps most-routed missing experts into
  free VRAM slots ("compulsory-miss" policy, `expert_source.hpp:569`),
  `--adapt-async`, `--adapt-swaps` (default 96); `STRATA_RAM_ADAPT` swaps RAM
  copies; `--expert-profile-save` persists what the tier learned (#477).
  Offline evaluation: `replay_cache_policy.py`, `bench_eviction.py`.

### 3.5 SSD/file tier and memory modes

`engine/src/core/expert_source.cpp` (~7 900 lines), `FileExpertSource`
(`expert_source.hpp:777`):

- Three tiers: VRAM expert cache (`expert_cache.hpp:86`) → RAM copies
  (`engine/include/strata/core/resident_ram_copy.hpp`, `foresight_swap.hpp`) → file tier (page cache or
  unbuffered SSD).
- Load paths: pinned arena; in-place mmap of `experts.bin`/GGUF
  (`--mmap-experts`, `STRATA_ARENA_MMAP=1`); unbuffered `O_RDONLY|O_DIRECT`
  (Linux, :890) / `FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED` (Windows, :2800)
  with 4 KiB-aligned windowed `read_direct` (:2824) for `--ssd-experts`.
- Prefetch: `prefetch()/prefetch_begin()/end()` on I/O threads
  (`STRATA_FETCH_THREADS` default 8); Linux `io_submit` aio (:76); io-prefetch of
  router-predicted next layers (`STRATA_IO_PREFETCH`, `_LOOKAHEAD_K`,
  confidence-scheduled `STRATA_IO_PF_SCHED=1`); page-cache-watermark-gated
  read-ahead (`STRATA_IO_PF_GATE`, 0.55/0.65).
- Memory modes (DETAILS.md:244–301, parsed in `generate.cpp`): `--mmap-experts`,
  `--resident-experts`, `--resident-budget-gib N` / `--ram-experts-gb N`,
  `--ssd-experts` ("GPU+SSD Only"/"CPU+SSD Only"), plus env switches
  (`STRATA_PIN_BY_NEED`, `STRATA_EXCHANGE_ROTATE`, …).

### 3.6 Quant formats supported (main HEAD)

Canonical packs: Q2_0 (ggml type 42, custom expert blob + own kernels), IQ2_XXS/
IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S native packs (`tools/iq_pack.py`, manifest v1–v6).
Unsloth UD mixes (docs/QUANTS.md), Orca Q4_K_S, NVFP4 (three pack variants,
CPU kernels exist), trellis TQ 144–149 (+internal 224–227), Q4S (.strata custom).
**"GSQ-RCO" is a pack/provider name only; "oQh" does not exist in Strata**
(grep: 0 hits — it is a Splash concept).

## 4. Historical DeepSeek engine (v0.2.13) and the hy4-flash successor

### 4.1 strata-dsv41 at v0.2.13

DeepSeek support lived in Strata's own code, **not** in vendored llama.cpp:
engine `strata-dsv41` (`-DSTRATA_BUILD_DSV41=ON`), ported from **Project Maya's
`maya-ds4`** (MIT; notice `third_party/project-maya/NOTICE.md`;
docs/DEEPSEEK41.md:3–6). At v0.2.13, `third_party/strata-ggml` was a frozen
ggml-base + ggml-cpu + llama.cpp MMQ kernels only (pin `3cf03257f`, UPSTREAM.md)
— used for the CPU expert pool and the Qwen prompt path. The earlier full
llama.cpp fork `third_party/strata-llama` was deleted at HEAD by `1ce0a315a`.
No `hy4flash` code existed at v0.2.13.

Core files (`src/dsv41/`): `ds4_main.cpp` (CLI: `--vram-experts F`,
`--expert-profile`, `--ssd-cache GB`, `--ssd-policy lru|lfu|lfulru`,
`--no-expert-cache`, `--tp N`, `--prefill-chunk`, `--dspark on|off|none|auto`,
`--dspark-block/-conf`, `--experts N|auto`), `ds4_model.cu/.hpp` (layer forward,
YaRN, F32 router, DSpark drafter, acceptance `min(1, p(d)/q(d))` at
`ds4_model.hpp:160`, `kv=fp4` cache layout), `ds4_kernels.cu/.cuh` (EXL3 GEMMs),
`ds4_attn_split.cuh` (split-KV flash-decoding sparse attention), `ds4_gguf.cu`,
`ds4_iq.cu` + HIP/CPU lanes (CPU computes experts the GPU doesn't hold),
`ds4_engram_io.hpp`, `ds4_experts_rule.hpp` ("faster mode" 5-vs-6-expert rule,
`DS4_DEFAULTS=026` revert switch), vendored Maya kernels
(`vendor/exl3.cu`, `moe_win.cu`, `sampler.cu`).

**Out-of-core design (docs/DEEPSEEK41.md)** — the closest published design to
Beast's problem: 40 layers, 384 experts (6/word); routed experts 288.8 GB split
as many-as-fit-in-VRAM + **the rest computed on CPU read in place from the model
files**; dense 16.8 GB in VRAM, layer-blocked per card (~3.9 GB/card on 4×R9700);
**Engram 202.8 GB on SSD**, a few rows per word, NVMe required. Fit planning:
`strata_control/dsv41_fit.py`. Shipped hot-expert profiles
`data/dsv41/profile-2.00.bin`, `profile-2.25.bin`, `profile-coder.bin`.
Engram rows: `ds4_engram_io.hpp` — rows depend only on token ids, prefetched off
the critical path on reader threads with per-thread file handles, bounded
clock-evicted row cache (Mac pins `DS4_ENGRAM_THREADS=2` for determinism,
DEEPSEEK_MAC.md:79–81). Expert placement **learned at runtime** ("moves experts
between memory and the SSD as it learns", DEEPSEEK_MAC.md:82–83;
`--profile-readonly` freezes it).

**DeepSeek speculative decoding**: DSpark drafter = 8 GB Q8_0 draft GGUF (pack
tool `tools/dsv41/drafter_pack.py`, reference `tools/dsv41/dspark_ref.py`);
flags `--dspark on|off|none|auto`, `--dspark-conf` (default 0.5 on gfx1200/1201
only), `--dspark-block/-depth`; env `STRATA_DS4_DSPARK_CUM`; per-request
`dspark_conf`/`dspark_cum`. Off on Mac (no speed-up, DEEPSEEK_MAC.md:74).
Same drafter family as MacSeek's dspark GGUF and llama.cpp's `--spec-type
dspark` — three implementations, one lineage.

**Qwen-path spec stack at v0.2.13** (informs Beast's design regardless of model):
MTP draft layer (`src/core/mtp.cpp`, `--mtp`, `--mtp-window`); zero-weight suffix
drafter (`src/spec/suffix_drafter.cpp` — trigram index, open addressing,
~20 B/history token); DFlash2 block drafter (`src/core/dflash2.cpp`, 5-layer,
7 drafts/forward, Metal `msl/dflash2.metal`); and a **controller that maximizes
E[tokens]/T across none|suffix|MTP** with K_MAX=8 and EMA per-position
acceptance (`src/spec/controller.cpp`, `include/strata/spec/controller.hpp`;
verify machinery `include/strata/core/verify.hpp` 58 KB, `gated_proposal.hpp`,
`draft_policy.cpp`, `spec_admission_test.cpp`).

### 4.2 KV streaming and prefix caching (v0.2.13)

- **KV streaming to host RAM**: `include/strata/kernels/kv_stream.hpp` — QSA
  layers keep authoritative K/V in pinned device-mapped host memory; VRAM page
  pool (page = 4 cells = one indexer block, 4 224 B int8); page table doubles as
  residency map; `kv_stream_resolve` inside captured graphs does clock-eviction
  victim selection + zero-copy PCIe refill; writers always write the host copy.
  `--kv-streaming on|off|auto` + `--kv-resident 32768`; enabled from 64K context
  when RAM fits (~13.7 KB/token, `setup.py:6486`).
- KV growth: `--kv-grow`/`STRATA_KV_GROW=1` — KV takes VRAM only for reached
  cells; expert cache gives slots back; VMM arena (`include/strata/core/vmm.hpp`).
- KV quant: `--kv fp16|int8|q4_0|k8v4` (`generate.cpp:1044`); **int8 is the
  unconditional default** (correcting a common misreading of DETAILS.md); q4_0
  (Hadamard-rotated) is the >8K-context setup question.
- Prefix/prompt cache: `--prompt-cache{,-every,-root,-tail}`, `--short-read`;
  `include/strata/program/conv_cache.hpp` + parked conversations
  (`conversation_cache.hpp`, `conversation_file.cpp`, snapshot copies);
  docs/PROMPT_CACHE_TAIL.md, MESSAGE_BOUNDARY_CACHE.md.
- KVA approximate late-layer state (opt-in `STRATA_KVA=1`, docs/KVA.md);
  KV prefetch overlap `STRATA_KV_PREFETCH=1` (prefill −4–5% at 32–64K).

### 4.3 Multi-device at v0.2.13 — single machine only

Three mechanisms, all local: (1) layer split with Main/Helper roles
(`--gpu-roles`, `--layer-split`, `--pipeline-windows`); (2) helper expert caches
+ peer tier (`--expert-cache-device1..3`, `--peer-device`,
`--expert-cache-remote-placement stripe|layer`, private pinned host buffers,
P2P probed, `src/core/remote_experts.cpp`, `peer_experts.cpp`); (3) sFNX
all-cards split engine (data-parallel over layers, sums via page-locked host
memory, `src/split/`; DeepSeek used `--tp N` + per-card dense blocks + expert
sharing, MULTI_GPU.md:209). **Multi-machine: does NOT exist** — zero
network/socket/RDMA code in `src/split` (grep-verified). Beast's two-node
requirement remains unclaimed territory in all four references.

### 4.4 Metal at v0.2.13 and M4 evidence

- Real Metal engine: `metal/kernels/*.metal` (quant, gemv/gemvu, moe_mm 86 KB,
  router, sample, gdn*, qsa*, gr/gr2, hcf, mma) using `simdgroup_matrix`; host
  runtime `metal/src/gpu/runtime.cpp`.
- **Full DeepSeek path on Metal**: `metal/src/engine/ds4_finish.cpp` (140 KB),
  `ds4_host.cpp`, `ds4_ctx.cpp`, MSL `ds4_init/ds4_iq/ds4_mm/ds4_quant.metal`;
  target `strata_ds4`; build `packaging/mac/build_dsv41_engine.sh`. Measured on
  M5 Max 128 GB (docs/DEEPSEEK_MAC.md) and an **M4 Mac mini 32 GB** (streaming
  arena) — evidence the engine runs on M4-class hardware.
- M4/M5 handling: no hard chip gates; only `STRATA_METAL_PROMPT_EXPERTS=v3`
  ("the M5 layout … fails on an M1 Max, so it is off there, default v2",
  docs/MAC.md:262) and F16 defaults keyed to M5 Max measurements (MAC.md:270).
  Requirement: macOS 15+ (residency-set API, MAC.md:34).

### 4.5 The removal, and the hy4-flash successor at HEAD

"DeepSeek out" was a 17-commit series (Nov 11, 2026): `5d5029be4` (retirement
recognizer) → `5369576ff` (server) → `dd96b5318` (setup/launch/catalog, deletes
`strata_control/dsv41_*.py`) → `efa9d6dbe` (desktop app) → `e5806740a` (**engine
sources**: all `src/dsv41/*`, `include/strata/dsv41/*`, `data/dsv41/*`) →
`c6f84f281` (**Metal DeepSeek**: `metal/src/engine/ds4_*`, `msl/ds4_*`) →
`f1fce3286`/`4f66847b4` (packaging) → `ac306afb2` (docs). Owner decision; model
files stay on user disks.

**However**: at HEAD, `engine/src/hy4flash/` is an actively developed engine
(release commits through 0.2.33; e.g. `a8fadb672` dual-GPU XMX overlap,
`2e8f436d2` memory-plan fixes) whose docs (`docs/hy4-flash/README.md`, dated at
clone time) describe a model with **built-in MTP, an on-demand-read Engram table
in shard 2, `deepseek_sparse_attention` GGUF rope parameters**
(`engine/src/hy4flash/run/hy4_manifest.h`), ~83.4 GiB trunk experts in RAM with
a VRAM expert cache, a Prune25 variant, and a "DFly" drafter. The exact
relationship between hy4-flash and DeepSeek-V4.1-Flash (same architecture?
renamed lineage? different model?) is **not established** — tensor names/shapes
were not compared. Follow-up item, not a conclusion.

## 5. External benchmark references — methodology audit

### 5.1 pepitedata (Julien Laurenceau, 2026-12-08)

https://pepitedata.com/llama-cpp-moe-tuning-8gb-gpu-part-1/

- Hardware: RTX 5070 **Laptop** 8 GB (PCIe 5.0 x16), Core Ultra 9 275HX, 96 GB
  DDR5-5600. Model: Qwen4-35B-A3B-abliterated **UD-IQ2_XS** (SC117, same GGUF
  both engines). llama.cpp `307ffd874` vs Strata 0.2.29. 32K context; KV FP16
  (llama fit) / q8_0 (tuned llama) / int8 (Strata) — **not identical**.
- Method quality: high. AIPerf concurrency 1, greedy, thinking off, unique
  prompt per request, prompt-cache counters checked (they caught a warmup-prompt
  reuse bug inflating results 1.4–5.6 tok/s), 5 runs, cold vs sustained thermal
  protocols, Nsight Systems traces, predictions written before runs.
- Results: Strata default 2.5–2.8× llama.cpp `--fit on` decode; **tuned llama.cpp
  (`--n-cpu-moe 40 --moe-cache-mib 3800 --moe-cache-cpu-share 0 -ub 2048
  --load-mode none -ctk/-ctv q8_0 -t 8`) reaches 76.4 tok/s vs Strata-drafter-off
  95.3** → remaining lead 17–30% decode, 25–40% TTFT. MTP off both engines.
- Residual gap attribution (Nsight, 4K prompt): Strata hides 0.32 s of weight
  copies under kernels (llama.cpp: none → 0.31 s GPU idle vs 0.07 s); decode
  kernels 10.1 vs 11.6 ms/token; decode uploads 4 vs 14 MB/token. Strata loses
  7–10% decode when hot; tuned llama.cpp loses ~0.
- Article's own corrections: the "PCIe bottleneck" was actually **pageable-memory
  staging copies**; only routed experts cross the bus (24 GB→8 GB at `-ub 2048`);
  CPU-computing cache misses costs 8 tok/s (upload is cheaper).

### 5.2 strata-vs-llamacpp (christopherrobertbrooks-tech, 2026-10-18)

https://github.com/christopherrobertbrooks-tech/strata-vs-llamacpp @ `39ce90eb0`
(cloned to references/strata-vs-llamacpp)

- Hardware: Tesla V100 32 GB (sm_70), **PCIe Gen3 x4 = 3.3 GB/s measured**,
  i7-13700KF, **16 GB RAM**, NVMe ~2 GB/s. Model: Qwen3.8-Flash-Next GSQ-RCO
  Coder IQ1_M (54.4 GiB: 23.4 GiB experts + 26.8 GiB per-layer lookup table +
  4 GiB core) — same two GGUF files both engines. Strata 0.1.41 vs llama.cpp
  `547208dca` (b11718, Oct 2026 — **predates the matured moe-cache**).
- Method: one client (scripts/bench.py), streamed chat, temp 0, 256 out,
  prompts 256/1000/4096 tokens via the model's tokenizer; round 2 = unique
  prompt per request + 1000-token warmup, cold start, 3 runs, repeats agree
  within 1%.
- Results (round 2): like-for-like all-experts-on-card: Strata ~100 vs llama.cpp
  ~42 tok/s decode (2.4×), ~1 200 vs ~420 tok/s prefill (2.9×); Strata without
  MTP drafter still ~1.5×. llama.cpp moe-cache cost ~10% decode vs plain load —
  attributed to 50 graph splits/token vs 2 (their build; **our pin fixed this
  class of issue via `ade310008` in-graph lookup**).
- Cache-size sweep (their round 1): flat to 83% expert residency, then cliff —
  3 points of hit rate quadruple PCIe traffic; at 33% residency the run waits
  on NVMe. Confirms BENCHMARKS.md §4.1 hit-rate sensitivity on a much slower
  bus than ours.
- Caveats: Strata's home model; llama.cpp had no drafter for this model; old
  llama.cpp build; 16 GB RAM forced unusual configs. Directionally useful, not
  transferable to Beast numbers.

### 5.3 What our pinned llama.cpp (77d428cd, 2026-12-17) already has

Verified in `C:\Beast\llama.cpp` git history (not assumed from the articles):

| Strata advantage (per articles) | Status in our pin |
|---|---|
| In-graph expert-cache lookup/fill (removes per-layer host round trip) | **PRESENT** — `ade310008` (#33963) |
| Pinned host experts with mmap + cache on Windows | **PRESENT** — `90a6562cd` (#33612, merged 2026-12-07) |
| CPU-share of misses computed in graph | **PRESENT** — `d8f2a2a26` (#34267) |
| Per-device cached experts (multi-GPU) | **PRESENT** — `c4b6890f8` (#34911) |
| Gate/Up/Swiglu kernel fusion | **PRESENT** — `4fd791031` (#34973) |
| Prefill copy/compute overlap (PR #33946) | **ABSENT** at our pin (not found in log) |
| `--moe-cache-mib auto` (PR #34056) | **ABSENT** (flag parses numbers only, common/arg.cpp:2794–2802) |
| `--load-mode {auto,none,mmap,mlock,mmap+mlock,dio}` | **PRESENT** — common/arg.cpp:2708–2725 |
| Direct-I/O load mode | **PRESENT** — `LLAMA_LOAD_MODE_DIRECT_IO` (src/llama-model-loader.cpp) |
| moe-cache direct I/O on macOS | **PRESENT** — `4f70dda52` (#34226) |

Conclusion (per the amendment's warning): the 2026-10/12 Strata leads were
measured against llama.cpp builds **without** the in-graph cache lookup and
Windows pinning; a meaningful re-comparison must use our pin. The genuinely
open llama.cpp gaps vs Strata are prefill copy/compute overlap (#33946-class),
cache auto-sizing, and decode-kernel-level work (EXPDEC-class shared-memory
staging) — the gap matrix quantifies each.