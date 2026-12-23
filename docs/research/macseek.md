# Research note: MacSeek

- Repo: https://github.com/arnavprabhu/MacSeek
- Commit inspected: `1c9de4501292867330afb1c4035c262143ff983f` (2026-12-15)
- License: MIT (`LICENSE`, "Copyright (c) 2026 MacSeek contributors")
- Scope: single-model engine for DeepSeek-V4.1-Flash (1017/1214) on one Apple
  Silicon Mac. From-scratch C++20 / Objective-C++ / Metal Shading Language 4.
  **No llama.cpp/ggml code** (SPEC.md §0 explicitly forbids it; llama.cpp is used
  only as correctness oracle + speed baseline).
- All file references below are relative to the repo root at the pinned commit.

## 1. What it is

A hand-tuned inference engine whose entire design targets one constraint: serving a
~233 GB (UD-IQ1_S) or ~280 GB (our UD-IQ2_XXS class) MoE model with hyper-connections
and Engram tables from 64 GB unified memory + fast NVMe. Dense weights resident in
GPU-visible memory; routed experts streamed from SSD through a sized arena; Engram
tables fetched by hash on demand.

Reference machine (SPEC.md §1, measured by MacSeek authors): Apple M5 Pro, 20-core
GPU, Metal 4 (`MTLGPUFamilyApple10`), Metal 4 tensor API (`MetalPerformancePrimitives`
matmul2d) at ~31 TFLOPS, internal SSD 11.5 GB/s seq / 14–15 GB/s multithreaded random,
RAM ~285 GB/s GPU streaming read. **Our Mac is an M4 Pro (16-core GPU, 48 GB) —
no Metal 4 tensor API; external NVMe enclosure, not internal.** Every MacSeek number
must be re-derived on our hardware before it means anything for Beast.

## 2. Model facts (SPEC.md §2; matches `deepseek41` GGUF metadata)

- dim 5120, 40 layers, vocab 129 280, 64 heads, head_dim 512 (rope = last 64 dims),
  MQA single shared KV (kv_heads 1), q_lora 1280, o_groups 8.
- MoE: 384 experts, top-6 + 1 shared, expert intermediate 2304.
- Hyper-connections: hidden state is 4×5120 ("hc copies"); per-sublayer mixes via
  sigmoid+sinkhorn (`hc_split_sinkhorn`, `src/kernels/arch_hc.metal`).
- Attention: 128-token sliding window ring + compressed KV (compress_ratios per
  layer) + lightning indexer top-k over up to 200K positions
  (`src/kernels/attn_sparse*.metal`, `attn_index.metal`).
- Engram: lookup tables at layers 1 and 14; table `per_layer_token_embd`
  IQ4_NL [256, 768022850] ≈ 103 GiB in the IQ1_S build; CPU-side hashing
  (`src/model/engram_hash.cpp`) then GPU row dequant (`arch_engram.metal`).
- Byte budget (IQ1_S build): ~5.91 GiB dense resident reads/token; ~1.68 GiB
  active experts/token; experts total 107.3 GiB; engram 103 GiB.

## 3. Storage / expert streaming (`docs/modules/store.md`, `src/store/`)

The most directly reusable design in the entire research set:

- **No mmap on hot paths.** All model I/O is `pread` on `F_NOCACHE` fds through a
  thread pool (`src/store/io_pool.cpp`), landing in page-aligned memory wrapped as
  no-copy MTLBuffers.
- **Expert slot** = gate+up+down of one (layer, expert), placed at
  `file offset mod 16 KiB` inside a 16 KiB-rounded region → every read lands in
  place, zero copy, zero bounce buffer. Region sizes computed per layer-class;
  padding <1%.
- **Two-Phase GU-first I/O**: each expert's gate+up chunks (384 KiB, 16 KiB-aligned)
  are read before its down chunks; `lease.wait_gu()` releases the GPU's routed
  gate+up matvec while the SSD finishes `down`. 8 worker threads, one blocking pread
  each (queue depth = N).
- **GPU sync via monotonic tickets + one shared event**: a command buffer can be
  encoded before reads finish; `encodeWaitForEvent` on the highest completed ticket.
- **Policies** (`src/store/policy.cpp`): LRU (O(1) intrusive list), LFU with decay
  and 64-candidate sampling, Static (routing-stats-file pinned 85% preloaded).
  Custom `EvictionPolicy` subclass supported.
- **Speculative LFU**: during spec verify only the firm token bumps LFU
  (`ensure(..., n_firm)`); accepted draft tokens commit post-verify
  (`commit_access`), rejected ones stay cold.
- **Prediction**: layer-0 token-ID memo table; layers 1–39 use a Q4_0 weight matrix
  `pred_w[l+1]` with per-layer/expert bias-corrected EMA of (actual − predicted)
  to prefetch next-layer experts (`docs/integration.md`).
- **Safety**: slot evictable only if Ready + refcount 0 + unpinned; refs dropped by
  Metal completion handlers (`release_after(cmdbuf)`). `ensure()` blocks (aborts 30 s)
  if a class is fully held.
- **Prefault + mlock**: arena pages touched at startup (faults ~2 µs/16 KiB page off
  the miss path); optional `mlock` to defeat macOS memory compression (measured:
  without mlock macOS compressed ~4.8 GB of freshly DMA-filled weights).

Arena sizing on M5 Pro: 45.40 GiB = 6 440 slots = 41.9% of all experts resident,
96%+ hit rate at decode, zero swap growth.

## 4. Speculative decoding (`docs/speculative.md`, `src/model/spec_drafter.hpp`)

Two distinct mechanisms — do not conflate:

1. **SpecDrafter v6.2 — zero-weight, built-in** (default on, `MACSEEK_SPEC=8`):
   suffix-match tiers (S4+/S3), resync cursor, byte-level continuation, margin-tagged
   trigram/bigram table, IDF rare-token PPM, identifier/indent completion. Adaptive
   verify width K∈{1,2,4,6,8} from online per-tier acceptance calibration. No draft
   weights → 100% of arena stays for experts.
2. **dspark draft model**: a separate GGUF
   (`dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf`, arch `dflash`, "native 3-layer block
   drafter, block 5"). Tensor table in `docs/dspark_tensors.txt` — MXFP4 experts
   [5120,2304,128] per layer + Q8_0 attention. MacSeek's engine treats it as the
   later tier; README claims up to 44.9 tok/s 0-ULP spec decode.

Verification is **0-ULP bit-exact** vs `n=1` decode under Metal fast-math:
virtual-`ks` F32-staged matvec preserving exact reduction order
(`encode_matvec_exact_n`), 3-way GPU-indirect routed-expert dedup for multi-token
verify, <3 µs rollback (staged KV rows + compressor partials + engram hash rewind).
Measured: 1.81× on CJK/code, 1.02–1.27× on prose/chat, bit-exact 512/512.

## 5. Execution schedules (`docs/integration.md`)

- Decode: single pre-encoded command buffer (pre-encoded during previous token's
  ~2.1 ms GPU tail), per-layer GPU→CPU→GPU handshakes (`rdy`/`go`/`go_dn` fences),
  2-CB progressive encoding when pre-encode unavailable.
- Prefill: 4K chunks, single-`x16` activation conversion, layer-l MoE tail overlapped
  with layer-(l+1) attention via `MTLEvent`, token-weighted prefill LFU recording,
  balanced per-layer scan-resistant pinning.
- Everything switchable by env var with slow-but-correct fallback.

## 6. Quality/oracle methodology (`docs/modules/oracle.md`)

Gated against llama.cpp logits on a fixed prompt set: 98.8% top-1 agreement, mean KL
0.002; bit-reproducible runs; needle-in-haystack at 200K with 0-byte diff vs `n=1`.
This oracle-vs-target testing pattern is worth adopting verbatim for Beast's
correctness gates.

## 7. Relevance to Beast — classification

| MacSeek element | Classification for Beast |
|---|---|
| Expert slot arena, in-place 16 KiB-aligned layout | Portable with adaptation (concept; our buffers are CUDA/host, not MTLBuffer) |
| Two-Phase GU-first SSD I/O + ticket/event sync | Portable with adaptation (event sync → CUDA events / host futures) |
| LFU/decay + sampling eviction, Static pinned set | Portable with adaptation |
| Speculative LFU commit for verify | Proposed & experimental (depends on our spec-decode path) |
| Q4_0 EMA next-layer expert predictor | Proposed & experimental |
| Engram hash-fetch design | Hardware-specific knowledge; llama.cpp already has Engram lazy-read (`TENSOR_READ_LAZY`) — compare in M1 |
| SpecDrafter zero-weight tiers | Portable with adaptation (pure CPU logic, no Metal deps except margins input) |
| 0-ULP verify kernels | Hardware-specific (Metal fast-math exactness); llama.cpp DSpark path is our baseline instead |
| Metal kernels (quant_moe, attn_sparse, arch_hc) | Hardware-specific (M5-tuned, tensor API); M4 Pro needs fallback paths — cannot port as-is |
| Prefill MTLEvent overlap | Hardware-specific |
| Oracle/KL quality gating methodology | Portable with adaptation (adopt as process) |

## 8. Compatibility caution

MacSeek's execution model (hand-encoded Metal command buffers, MTLBuffers, single
process owns the model, no ggml tensor abstraction) is **incompatible as a drop-in**
with llama.cpp/ggml's graph + backend model. Combining MacSeek and Splash as black
boxes is impossible: different weight layouts (MacSeek reads raw GGUF block rows;
Splash repacks into its own slot/chunk format via `moe_expert_load`), different
kernels, different schedulers. Only their *designs* transfer, not their binaries.