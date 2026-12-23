# RESEARCH — M0 synthesis

Method: four repositories inspected at pinned commits (see LICENSES.md for exact
hashes and license texts). Per-repo detail with file/function citations lives in
`docs/research/llamacpp.md`, `docs/research/macseek.md`, `docs/research/splash.md`,
`docs/research/strata.md` (M1A amendment). The Strata-vs-llama.cpp optimization
comparison — the "why is Strata faster" question — is
`docs/research/optimization-gap-matrix.md` (14 objectives, each with source
citations, pin-status verification, porting complexity and acceptance criteria).
Every optimization below is classified as one of:

- **E&V** — existing and validated (ran in our environment)
- **E/U** — existing but untested (code verified present, never run by us)
- **P/A** — portable with adaptation (design transfers, code does not)
- **H/S** — hardware-specific (tied to Metal/M5/Apple silicon as inspected)
- **P&E** — proposed and experimental (no existing implementation found)
- **N/S** — unsupported (does not exist in any inspected repo)

E&V entries cite the prior-milestone validation recorded in BENCHMARKS.md.

## 1. Model architecture findings

DeepSeek-V4.1-Flash-1214 (GGUF arch `deepseek41`), facts cross-confirmed between
MacSeek `SPEC.md` §2 (derived from the GGUF itself) and llama.cpp
`src/llama-arch.cpp` / `src/models/deepseek41.cpp`:

- 40 layers, dim 5120, vocab 129 280; MQA (single shared KV, kv_heads 1),
  head_dim 512 with rope on the last 64 dims; q_lora 1280; grouped output proj.
- **Hyper-connections**: hidden state carried as 4 parallel copies (5120×4) mixed
  each sublayer by sigmoid+Sinkhorn mixes (`hc_attn_*`/`hc_ffn_*` tensors). This is
  non-standard: generic runtimes need explicit support (llama.cpp has fused
  pre/post weights, commit e4a2ac751; MacSeek has dedicated `arch_hc` kernels).
- **MoE**: 384 routed experts, top-6 + 1 shared, expert intermediate 2304.
  Active experts ≈ 1.7 GiB/token (IQ1_S-class build); total routed ≈ 107 GiB
  (IQ1_S) — larger in our IQ2_XXS build.
- **Sparse/compressed attention**: 128-token sliding window + compressed KV at
  ratios {0,2,1} per layer + lightning indexer selecting top-k (512) positions
  over up to 200K context; llama.cpp models this with dedicated KV cache classes
  (`src/llama-kv-cache-dsv4.cpp`, `-dsa`, `-msa`) and hybrid memory
  (`src/llama-memory-hybrid-idx.cpp`).
- **Engram**: n-gram-hash keyed lookup tables at layers 1 and 14 —
  `per_layer_token_embd` IQ4_NL [256, 768 022 850] ≈ 103 GiB in the IQ1_S build;
  the 125.9 GB shard 6 of our UD-IQ2_XXS build is dominated by this table.
  llama.cpp supports it with lazy row reads: `TENSOR_READ_LAZY`
  (`src/llama-model-loader.h:70`, mmap-only) wired in `src/models/deepseek41.cpp:163`;
  MacSeek fetches rows by CPU hash + GPU dequant (`src/model/engram_hash.cpp`,
  `arch_engram.metal`). Classification: E/U (llama.cpp path present, never run by
  us on this model).
- **Quant**: our UD-IQ2_XXS is a *mix* of standard types (no "UD" type exists —
  verified in `ggml/include/ggml.h:218–265`). IQ2_XXS has CUDA
  (`ggml/src/ggml-cuda/dequantize.cuh:282`), Metal, CPU-repack and Vulkan/OpenCL
  kernels. E/U for our exact mix.
- Qwen4-35B-A3B compatibility: llama.cpp checkout has Qwen4 support incl.
  DFlash2 fix (commit 6d44fea7e); Splash's flagship target is the same model.
  Qwen4 remains our regression/canary model, not the Beast target.

## 2. Subsystem comparison

| Subsystem | llama.cpp @77d428cd | MacSeek @1c9de450 | Splash @dc47951c |
|---|---|---|---|
| Platform | CUDA/Metal/Vulkan/CPU, Win+macOS | macOS/Metal only, M5-tuned | macOS/Metal (+ANE), Apple silicon |
| Model scope | many archs incl. `deepseek41`, `hy_v4_flash`, Qwen4 | DeepSeek-V4.1-Flash 1017/1214 only | Qwen-family list only; **no DeepSeek** |
| Weight loading | mmap + direct-I/O file mode; per-tensor placement via `-ot`; auto-fit (`common/fit.cpp`) | from-scratch GGUF parser; no mmap hot path; `pread` F_NOCACHE into arena | own GGUF/MLX/AWQ loaders; repack into slot/chunk store |
| Expert residency | `llama_moe_cache` host-expert banks, CRF-classed LRU, direct-I/O ring for host experts | sized slot arena (LFU/LRU/static), GU-first two-phase SSD reads, ticket/event GPU sync | elastic-chunk slot store, SlotRecycler, routing-weighted read-ahead, identical kernels resident/streamed |
| Expert SSD streaming | host-resident experts only (ring); GPU-resident experts = whole-tensor mmap; lazy row reads for engram embd only | full expert-granular streaming, 384 KiB chunks, 8 threads, prefetch+predict | expert-granular streaming with read-ahead; KV also spills to SSD (`KvPageTier`) |
| CPU MoE compute | `--n-cpu-moe`, `--moe-cache-cpu-share`, in-graph CPU-share compute | n/a (GPU-only engine) | n/a (GPU/ANE only) |
| Distributed | ggml-rpc: client loads model, streams tensors to worker backends; RPC device caps `host_buffer=false` (no remote pinned I/O); RDMA/TCP | none (single process, model lock) | none (single Mac) |
| Spec decode | DFlash, **DSpark**, DFlash2, LiliCorr, MTP, n-gram variants (`common/speculative.cpp`, `src/models/`) | SpecDrafter v6.2 zero-weight + dspark draft GGUF; 0-ULP verify | DFlash2 trained per-family drafts (safetensors) |
| KV / long ctx | KV quant `-ctk/-ctv`, dsv4/dsa/msa caches, YaRN, context shift, prefix cache | 200K sparse attention tuned; staged KV rollback <3 µs | INT8/NVFP4 KV, elastic KV pool, SSD KV spilling, prefix reuse |
| Batching/serving | multi-slot continuous batching, resumable SSE, tools, MCP | single-stream CLI/server | concurrent requests, prefix cache, OpenAI+Anthropic APIs |
| Memory accounting | `-fit` measures free device memory; no persistent ledger | memguard + arena sizing rules | MemoryGovernor/Ledger/Audit — most explicit |
| Quality gating | pytest server suite; oracle usage only | KL/top-1 vs llama.cpp oracle, bit-exact hashes, NIAH gates | engine sim tests, property tests, logit compare tooling |

## 2b. Strata (M1A amendment)

Strata (MIT; main `4f07a6b1`, DeepSeek-era `v0.2.13` = `d2f096475`) is a
single-machine MoE engine for Qwen3.8-Flash-Next-class models whose headline
design matches Beast's shape: all experts pinned in RAM, VRAM expert cache for
the hot set, **CPU computes uncached experts concurrently via a doorbell
protocol** (two CUDA graphs per layer split at the router), file/SSD tier with
unbuffered staged reads, learned routing profiles + runtime adaptive swaps, and
(per v0.2.13) a complete DeepSeek-V4.1-Flash out-of-core engine
(`src/dsv41/`, ported from Project Maya's maya-ds4) with SSD-resident Engram and
runtime-placed experts. It has **no multi-machine support** — Beast's two-node
requirement is unclaimed by all four references.

Key correction the amendment forces (per its own warning): the published Strata
leads (pepitedata 2.5–2.8× default, 17–30% tuned; strata-vs-llamacpp 2.4×) were
measured against llama.cpp builds **predating** our pin's in-graph moe-cache
lookup (`ade310008`), Windows pinned host experts (`90a6562cd`), in-graph CPU
share (`d8f2a2a26`), per-device expert caches (`c4b6890f8`) and Gate/Up/Swiglu
fusion (`4fd791031`) — all verified present at `77d428cd`. The genuine remaining
llama.cpp gaps are: prefill copy/compute overlap (upstream PR #33946-class,
absent), EXPDEC-style routed-expert decode kernels (bitwise-neutral smem
staging, tuned on RTX 2080 Ti), routing-trace/profile tooling, KV streaming to
host RAM, and the doorbell concurrency schedule as a first-class design. Full
per-objective analysis: `docs/research/optimization-gap-matrix.md`.

External benchmark methodology audit (pepitedata, strata-vs-llamacpp repo,
Strata docs/DETAILS.md) and Beast's corrected comparison protocol:
`docs/research/strata.md` §5 + BENCHMARKS.md §6.

Evidence discipline (M1A review correction): this repo distinguishes
*documented* (repo claims), *inspected* (source read at a pinned commit) and
*experimentally verified* (run by us, output recorded — only BENCHMARKS.md §2
entries qualify). The four Strata areas where our pin "trails" (gap-matrix
verdict) are **research hypotheses until benchmarked on our hardware**, not
established advantages. Likewise, MacSeek — not Strata — is the reference with
an actively 1214-targeted DeepSeek engine, and Strata's v0.2.13 DeepSeek
compatibility must not be assumed to extend to our UD-IQ2_XXS 1214 checkpoint
(Q8). Instrumentation availability: `docs/research/instrumentation-schema.md`;
future policy evaluation: `docs/research/expert-routing-replay-spec.md`.

## 3. Classification of researched optimizations

### A. Model architecture
| Item | Class | Evidence |
|---|---|---|
| deepseek41 arch + Engram tensors + lazy engram reads | E/U | `src/models/deepseek41.cpp:163`, `src/llama-model-loader.h:70` |
| Fused hyper-connection weights | E/U | commit e4a2ac751 |
| dsv4/dsa/msa KV cache classes | E/U | `src/llama-kv-cache-dsv4.cpp` etc. |
| MacSeek arch_hc/arch_router/arch_engram kernels | H/S | `src/kernels/arch_*.metal` (M5) |
| Splash Qwen4-family loops | N/S for DeepSeek | no deepseek hits in `runtime/model/` |

### B. Memory and storage
| Item | Class | Evidence |
|---|---|---|
| Hybrid CPU expert cache + CRF-classed LRU | E&V (Qwen4, restricted 511 MiB test) | `src/llama-moe-cache.cpp:53,216`; BENCHMARKS.md |
| Direct-I/O (O_DIRECT/F_NOCACHE) expert ring → pinned slots → upload | E&V (Windows unbuffered async SSD reads, Qwen4) | `src/llama-moe-cache.cpp:527,603–610,1631–1647` |
| Auto-fit partitioning (`--fit`) | E/U | `common/fit.cpp:717–831` |
| Whole-tensor mmap for GPU-resident experts | E&V (baseline behavior) | `src/llama-mmap.cpp` |
| Expert-granular SSD streaming for GPU-resident experts | **N/S** in llama.cpp; E/U-in-spirit in MacSeek/Splash designs (P/A to port) | gap analysis §docs/research/llamacpp.md §7 |
| GU-first two-phase expert I/O + ticket sync | P/A | MacSeek `docs/modules/store.md` §2 |
| LFU-with-decay / static pinned routing-stats policies | P/A | MacSeek `src/store/policy.cpp` |
| Q4_0 EMA next-layer expert prediction | P&E (design exists in MacSeek, untested elsewhere) | MacSeek `docs/integration.md` |
| Speculative-LFU commit for verify | P&E | MacSeek `docs/speculative.md` |
| Elastic chunk give-back under memory pressure | P/A | Splash `runtime/model/ExpertStore.hpp` |
| Explicit memory ledger/audit/governor | P/A | Splash `runtime/engine/Memory{Governor,Ledger,Audit}.cpp` |
| KV spilling to SSD (KvPageTier, WriteBehind) | P/A | Splash `runtime/engine/KvPageTier.cpp` |
| Unified-memory residency (zero-copy MTLBuffer arena) | H/S | MacSeek store design |
| Pinned staging for **remote** expert I/O over RPC | **N/S** (RPC caps `host_buffer=false`) — must be built | `ggml/src/ggml-rpc/ggml-rpc.cpp:2992–2993` |

### C. Compute
| Item | Class | Evidence |
|---|---|---|
| CUDA IQ2_XXS dequant + MMQ/MMVQ | E/U | `ggml/src/ggml-cuda/dequantize.cuh:282`, commit 27b93cbd1 |
| Metal IQ2 dequant / fused DeepSeek MoE routing | H/S, E/U | `ggml/src/ggml-metal/kernels/dequantize.h`, commit ea40a3a1e |
| CPU AVX2/AVX512 quant kernels + repack | E/U (AVX2 validated via Qwen4 runs; AVX-512 path untested) | `ggml/src/ggml-cpu/repack.cpp` |
| MacSeek register-dequant grouped MoE GEMM (Metal 4 tensor API) | H/S (M5 `MTLGPUFamilyApple10`; **M4 Pro lacks tensor API**) | MacSeek `src/kernels/quant_moe_prefill.metal`, `quant_tile.h` |
| Splash int8-activation decode on M5 (2× int8 rate) | H/S (M5+) | Splash `docs/models.md` |
| Prefill/decode specialization (x16 conversion, chunk overlap) | H/S (MTLEvent) / P/A (concept) | MacSeek `docs/integration.md` |
| AVX-512 on 7800X3D: present (Zen 4) but llama.cpp runtime dispatch coverage unverified | E/U | verify in M1 microbench |

### D. Distributed execution
| Item | Class | Evidence |
|---|---|---|
| Layer-split CUDA+Metal RPC inference | E&V (Qwen4: 433 PP/26 TG synthetic) | BENCHMARKS.md |
| Persistent RPC tensor hash cache | E&V (Qwen4) | `rpc_server::set_tensor_hash` ggml-rpc.cpp:2190 |
| Worker-local GGUF loading (weights never cross wire) | **N/S** — client streams all tensors | §docs/research/llamacpp.md §1 |
| Per-worker local expert streaming | **N/S** via generic RPC (no pinned remote staging) | caps at ggml-rpc.cpp:2992 |
| Activation-only transfers | E&V in effect for layer split (activations cross, weights don't, post-load) | RPC graph compute model |
| RDMA transport | E/U (irrelevant at 1 Gbps Ethernet; exists) | `transport.cpp`, 8ebee8b13 |
| Distributed KV-cache ownership | **N/S** (KV lives with the layer that computes it; no cross-node KV) | no comm code beyond allreduce (`comm_init/allreduce` ggml-rpc.cpp) |
| Layer partition vs alternatives | layer split = only practical option at 1 Gbps; row/tensor split multiplies activation traffic ∝ width — reject for LAN | analysis, ARCHITECTURE.md §5 |

### E. Speculative decoding
| Item | Class | Evidence |
|---|---|---|
| DSpark (draft-model spec decode) in llama.cpp | E/U | `common/speculative.cpp:1419`, `src/models/dspark.cpp`, arg.cpp:356–700 sidecar auto-resolution |
| DFlash / DFlash2 in llama.cpp | E/U | speculative.cpp:985/1688, `src/models/dflash{,2}.cpp` |
| dspark draft GGUF for DeepSeek-V4.1 | E/U at best — MacSeek ships one for 1017 (MXFP4 experts); **none on our disk; we do not download weights** | MacSeek `docs/dspark_tensors.txt` |
| N-gram/suffix spec (no draft weights) | E/U in llama.cpp (`ngram-*` impls); P/A from MacSeek SpecDrafter tiers | speculative.cpp:2515–2614; MacSeek `spec_drafter.hpp` |
| 0-ULP bit-exact multi-token verify | H/S (Metal fast-math exactness); llama.cpp uses ordinary rejection/synth acceptance | MacSeek `docs/speculative.md` |
| Distributed target/draft placement (`--spec-draft-device`) | E/U | arg.cpp:4384 |
| Draft compatibility across lineages (llama.cpp DFlash2 ↔ Splash DFlash2 ↔ MacSeek dspark) | **N/S** — three distinct checkpoint formats/plumbing; verified no cross-consumption | §docs/research/splash.md §4 |

### F. Serving
| Item | Class | Evidence |
|---|---|---|
| Prefix/prompt caching + context shift | E&V (chat API runs) / E/U (shift path) | server-context.cpp:4177, 3877 |
| Continuous batching (multi-slot) | E/U | server-context.cpp:1552–1586 |
| Resumable SSE streaming | E&V (chat API) | `server-stream.cpp` |
| Tool calling (JSON schema → GBNF) | E/U | `server-tools.cpp`, `common/json-schema-to-grammar.cpp` |
| KV quantization | E/U | arg.cpp:2463/2476 |
| Performance instrumentation (pp/tg, draft stats) | E&V | server-context.cpp:750–812 |
| Oracle/KL quality gating vs reference logits | P/A (process) | MacSeek `docs/modules/oracle.md` |

## 4. M4 vs M5 hardware differences (relevant to porting MacSeek/Splash ideas)

| Capability | M4 Pro (ours) | M5 Pro (MacSeek/Splash reference) | Source |
|---|---|---|---|
| Metal family | MTLGPUFamilyApple9-class | `MTLGPUFamilyApple10` | MacSeek SPEC.md §1 |
| Metal 4 tensor API (MPP matmul2d) | **absent** | present, ~31 TFLOPS fp16 | MacSeek SPEC.md §1; Splash docs |
| int8 matmul rate | 1× bf16 (baseline) | 2× bf16 | Splash `docs/models.md` |
| RAM bandwidth | ~273 GB/s (vendor spec; measure) | ~285 GB/s measured | MacSeek SPEC.md §1 |
| Internal SSD | n/a (ours is external enclosure — measure) | 11.5 GB/s seq, 14–15 GB/s MT random | MacSeek SPEC.md §1 |
| Neural Engine prefill | present (Splash uses ANE on M3+) | present | Splash README |

Consequence: any MacSeek kernel path that assumes tensor-API tiles
(`quant_tile.h`, `q_tile_deq`) must have non-tensor fallbacks on M4 Pro, and every
MacSeek throughput number is an upper bound we cannot directly reuse. Splash's
int8-activation decode is M5-only.

## 5. Theoretical bandwidth limits (why the architecture looks the way it does)

Numbers in HARDWARE.md §4. Key arithmetic for 20 tok/s decode with top-6/384 MoE:

- Active expert bytes/token (IQ2_XXS-class, expert intermediate 2304, dim 5120):
  6 experts × 3 matrices × 5120×2304 × ~0.32 B ≈ **68 MB/token** from
  RAM/NVMe if hit rate were 0%. At 20 tok/s that is ~1.4 GB/s — comfortable for
  NVMe (7.3 GB/s) **if reads are parallel and aligned**, impossible through
  serialized mmap faults (MacSeek measured stock llama.cpp at <2 tok/s for the
  same reason: demand-paged random 4K-ish faults).
- With 40%+ expert residency (MacSeek achieves 41.9% on 64 GB), streamed bytes drop
  to <1 GB/s. This is the single most important lever for TG.
- Engram rows: 144 B/row IQ4_NL-class; hash-miss cost is one row fetch — cheap if
  cached/batched, fatal if synchronous per token.
- Ethernet at 125 MB/s: one expert slot (~7 MB) ≈ 60 ms. **No expert traffic may
  cross the network during decode.** Activations per token per layer boundary:
  5120×4 copies×2 B (bf16) ≈ 41 KB/hop — fine.

## 6. Open questions (must not be answered by assumption)

1. Why has DeepSeek-V4.1-Flash-1214 never loaded here? (shards incomplete →
   first retry only after download finishes; then diagnose: RAM budget, `--fit`,
   engram lazy-read, backend gaps.)
2. Exact quant mix + metadata of our UD-IQ2_XXS build (read GGUF headers when
   shard 4+ complete; compare against MacSeek `docs/tensors.txt` format).
3. Does a dspark draft GGUF exist for 1214, and would llama.cpp's DSpark impl
   accept it? (No download permitted without approval.)
4. M4 Pro actual RAM bandwidth and external-enclosure sequential/random I/O.
5. AVX-512 vs AVX2 throughput on 7800X3D for llama.cpp CPU quant kernels.
6. Whether llama.cpp's `-sm layer` RPC split plus `--n-cpu-moe` can already place
   *some* expert banks on each node with local NVMe backing (the validated
   hybrid-cache path) — i.e., how much of Beast is config vs code.
7. (M1A) What exactly is Strata's `engine/src/hy4flash/` engine at HEAD — its
   docs describe Engram tables + `deepseek_sparse_attention` GGUF metadata +
   MTP, i.e. the DeepSeek-V4.1-Flash problem space under a new name. Tensor
   names/shapes not yet compared; do not assume it *is* DeepSeek-V4.1-Flash
   support (strata.md §4.5).
8. (M1A) Whether Strata v0.2.13's `src/dsv41` would load our UD-IQ2_XXS 1214
   shards. **Do not assume older Strata DeepSeek compatibility extends
   automatically to the 1214 checkpoint**: their shipped profiles/targets were
   IQ1-class packs on R9700/Mac boxes, our quant mix and shard layout differ,
   and their DeepSeek support was removed from main in Nov 2026. Research-only
   question — building/running Strata is an owner decision.

## 7. Future read-only research backlog

Reference repos already cloned (read-only, see AGENTS.md hard prohibitions):
MacSeek (`references/MacSeek`), Splash (`references/splash`), Strata
(`references/Strata`, `references/Strata-v0.2.13`). Pinned llama.cpp upstream
remains the foundation (ADR-0001).

Backlog (future investigation; NOT part of any current milestone):

- **Unsloth llama.cpp** — https://github.com/unslothai/llama.cpp (added
  2026-12-18, owner directive). A llama.cpp fork with Unsloth-specific
  training/inference optimizations. Intent: investigate which Unsloth
  optimizations are **compatible with Beast's pinned upstream revision**
  (`77d428cd108ce44220489bd8539ee296d18db498`) and could be ported as isolated,
  ADR'd changes. Constraints (owner): **read-only research only — do NOT
  migrate the Beast engine onto their fork, do NOT merge their fork, and do
  NOT expand the current M2-0 scope.** Any port would be a separate,
  revision-diffed, license-preserving change evaluated against the pinned
  baseline. Treat as a backlog item until an owner-approved investigation.