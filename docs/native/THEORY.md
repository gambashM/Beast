# THEORY — Beast-native hardware ceilings (deepseek41 on the 3-chip rig)

Generated + maintained by `scripts/n1/ceiling.py` + `scripts/n1/model-beast-native.json`
(adapted from the inference-optimisation skill's ceiling calculator). Re-run after any
hardware measurement lands. Byte counts are header-verified from
`docs/native/deepseek41-tensors.json`; measured anchors from
`artifacts/native/gate0/gate0-summary.md` (owner run 2026-12-20); spec-only figures
flagged UNMEASURED (HARDWARE.md: M1 micro-benches were never run — N2 must measure
DDR5/NVMe/GPU/Mac bandwidth before kernel gating, per NATIVE-ROADMAP N2).

## 0. Machine inventory (HARDWARE.md + Gate-0)

| Path | Figure | Status |
|---|---|---|
| DDR5-4800 2ch (4×16 GB, 7800X3D) | **MEASURED 58.75 GB/s read / 30.34 copy** (8 thr pinned 1/physical core, idle host, ≥6 medians); 76.8 theoretical | measured 2026-12-21 (N2-0, `tools/n2-ceilings`); XMP/EXPO state unverified, 4-DIMM off-spec — 58.75 is the sustained figure to budget |
| L3 V-Cache | 96 MB | spec (no reuse benefit for per-token weight streaming; N2 tiling input) |
| SN850X NVMe | **MEASURED Direct-I/O**: seq QD8 **5.264** / QD1-largeblock ~3.9 / QD1-1MB 2.076 GB/s; random-4K QD48 **54,376 IOPS / 0.444 ms / 0.223 GB/s**; 7.3 spec seq | measured 2026-12-21 (FILE_FLAG_NO_BUFFERING, SN850X on C:, ≥6 medians). NOTE: engine's current synchronous per-slab pread achieves only ~0.78 GB/s effective at nt=8 (per-pread overhead, NOT drive BW) — N3 batched/async-read target |
| RTX 2070 sm_75 | **MEASURED**: device-read **431 GB/s** / D2D 186 (372 eff) / **FP16-TC GEMM 4096³ FP32-acc 31.5 TFLOPS** plateau / pinned H2D **12.37 GB/s**; 448.1 theoretical mem BW | measured 2026-12-21 (nvcc 13.5, sm_75, cuBLAS 131100, ≥6 medians). Co-tenant caveat: ComfyUI (owner workload) ran during CUDA runs — GEMM plateau 31.5 reproduces across 2 runs (dips 21-28 under co-tenant); read/H2D stable. **RECONCILIATION: the old "15.75 TFLOPS FP16-TC" figure was shader-FP16, not tensor-core — Turing FP32-acc TC runs ~half-rate ≈ 30, measured 31.5** |
| M4 Pro unified | ~273 GB/s | **UNMEASURED** (no Metal 4 tensor API; owner idle window — out of N2-0 Windows-only scope) |
| Ethernet 1 Gbps | ~110 MB/s practical | measured LinkSpeed (HARDWARE.md) |
| 7800X3D scalar FMA | ~8C × 1 FMA/cyc × ~4.7 GHz ≈ 75 GFLOP/s theoretical scalar | N1 reference bound (not speed-gated) |

**Gate-0 measured anchors (frozen oracle, single Windows node, `-dev none -ngl 0`):**
pp2048 = **17.72 tok/s** (115.6 s; 18.43M page faults ≈ 73.7 GB touched; working set
41.5 GB — semi-warm), tg32 = **1.36 tok/s** (737 ms/tok), engram floor =
**196,314 B/token** (98,157 unique 4K pages / 2048 tok; 0.15% page reuse),
startup load 34.0 s (init phase). mmap random-4K paging is IOPS-bound
(73.7 GB / 115.6 s ≈ 637 MB/s effective) — native aligned Direct-I/O streaming is a
4-5× lever the oracle cannot take (it has no expert-major streamer).

## 1. Bytes per decode token (header-verified)

| Component | Windows (L0-32) | Mac (L33-39 + head) |
|---|---:|---:|
| dense (attn/shared/router/hc/idx/comp/engram_kv/norms) | 5.754 GiB | 1.429 GiB (incl. 0.506 output head) |
| routed experts active (6/384) | 1.831 GiB | 0.452 GiB |
| engram table (page granularity, gate0 measured) | 196,314 B | 0 (no engram layers) |
| **total** | **7.585 GiB** | **1.881 GiB** |

KV @2K ctx: window ring 5.0 MiB total (40L × 128 × 512 × F16, K==V, ctx-independent);
compressed/index caches ≈ +2× window at 2K. Negligible vs weights at short ctx; at
200K the compressed caches dominate (separate budget, out of N1-N3 scope).

## 2. Decode ceilings, serial 2-stage (no speculation)

| DDR5 GB/s | Win ms | Mac ms (273) | wire ms (600 KiB @110 MB/s) | serial ms/tok | tok/s |
|---:|---:|---:|---:|---:|---:|
| 55 | 148.1 | 7.4 | 5.6 | 161.1 | 6.21 |
| 60 | 135.7 | 7.4 | 5.6 | 148.7 | **6.72** |
| 65 | 125.3 | 7.4 | 5.6 | 138.3 | 7.23 |
| 70 | 116.4 | 7.4 | 5.6 | 129.3 | 7.73 |

NVMe cold tail (slab hit from M2-3c Physics Gate): 86% → 42-54 ms; 93% → 21-27 ms;
97% → 9-12 ms — all overlappable with compute; the RAM stream (135.7 ms @60) is the
wall, not the SSD.

### 2b. Exact Stage-1→Stage-2 wire payload (B=1 decode step, L32→L33 boundary)

Re-derived 2026-12-20 from the boundary state (supersedes the earlier 602 KiB estimate;
conclusion unchanged):

| Field | Bytes | Derivation |
|---|---:|---|
| hidden state (hc copies) | 81,920 | 4 × 5120 × F32 |
| compressed-row delta | ≤ 5,120 | sources 2,8,14 (ratio 2, fire on odd pos) + 20 (ratio 1, every pos): ≤ 4 rows × 640 dims × F16; rows = [comp_latent 512 roped \| index_key 128 roped] |
| indexer top-k ids (source 32 → consumers 33-35) | 2,048 | 512 × i32; cand-block masking already applied AT source 32 (deepseek41.cpp:724-790), so consumers need no block ids |
| candidate block ids (layer 20 → Mac layer 36's own top-k, use_blk) | 8,192 | 2048 × i32; layers 33-35 do NOT need them (reuse 32's masked top-k); layer 36 is a Mac-local source |
| pos/step/meta | 16 | header |
| **Win→Mac subtotal** | **≤ 97,296** | ≈ 95 KiB |
| logits (Mac→Win, full-row mode) | 517,120 | 129,280 × F32 |
| **Total per step** | **614,416 B = 600.0 KiB** | @110 MB/s = 5.5 ms; @20 tok/s = 12.3 MB/s ≈ 11% of the 1 Gbps practical line |

Notes: window K for L33-39 is computed Mac-local (its own `wkv`) — never crosses the
wire. Source 36's indexer weights (10.3 MiB) + its comp/index state are Mac-resident.
Low-latency mode (top-k instead of full logits) is an N4 option, default OFF so parity
tooling always sees full rows. Prefill chunks carry hidden ×chunk + per-query top-k
(2 KiB/query) + comp deltas — ~200 MB for a 2048-token prompt ≈ 1.8 s at line rate
(overlappable with chunked compute; not a decode-path concern).

### 2c. HYBRID decode (owner-directed N3 topology candidate — do NOT lower the N3 ≥8 gate on the serial row alone)

Move the Windows L0-32 **dense** weights (5.0-5.75 GiB: attn Q8_0/Q6_K + shared +
router + hc + indexer/compressor + engram_kv + norms) **resident on the RTX 2070**
(448 GB/s GDDR6), keeping **routed experts (1.831 GiB active/token) on the DDR5 slab**
(NVMe cold tail overlapped) and Mac L33-39 unchanged:

| Path | Bytes/token | Rate | ms/token |
|---|---:|---:|---:|
| GPU dense reads (L0-32) | 5.75 GiB | 448 GB/s | 12.8 |
| CPU expert reads (DDR5, slab-resident part) | 1.831 GiB | 55-70 GB/s | 26-33 |
| CPU expert compute (AVX-512 fused dequant GEMV, N2) | 14.0 GFLOP | 360-600 GFLOP/s eff. | 23-39 |
| Mac L33-39 + head | 1.881 GiB | 273 GB/s | 6.9 |
| Wire (exact §2b) | 600 KiB | 110 MB/s | 5.5 |
| **Serial sum (memory+compute, GPU/CPU phases per-layer serial)** | — | — | **~75-97** |

→ **hybrid no-spec ceiling ≈ 10.3-13.3 tok/s** (memory-only floor); with expert-compute
efficiency at the low end and DDR5 at 55: ~8.5-10 tok/s. The N3 ≥8 TG gate is therefore
**plausible WITHOUT speculation** under the hybrid topology — the serial row (6.2-7.7)
is a floor for the CPU-dense variant, not the gate's ceiling. Binding assumptions
(ALL UNMEASURED until N2 micro-benches land): DDR5 ≥55-60 GB/s sustained; AVX-512
fused-dequant GEMV ≥360 GFLOP/s effective across 8 cores; sm_75 GEMV ≥70% of 448 GB/s;
slab hit ≥93% for the golden workload. **VRAM headroom budget (B=1 decode):**
dense 5.75 GiB + window KV 5 MiB + compressed/index KV ~10 MiB + decode scratch
<250 MiB ≈ **6.0 GiB ≤ 8 GiB − ~1 GiB driver reserve ≈ 7 GiB** → ~1 GiB margin
(vs llama.cpp's ~3 GiB CUDA compute overhead measured in M1B Phase D — the native
engine's workspace is the enabler; N2/N3 must verify the <250 MiB scratch claim
on-device). token_embd (0.66 GiB) stays host-side pread in this variant (it is a
gather, not a stream); moving it to VRAM still fits (~6.7 GiB).

**Verdict vs targets (skill rule — stated early):**
- **TG 10-20 is ABOVE the no-speculation ceiling (6.2-7.7 tok/s).** Reaching it requires
  N4 MTP verify amortization (dense read once per verify step for M rows):
  M=4/a=2.5 → ~11.7; M=5/a=3.2 → ~13.5; M=6/a=3.8 → ~14.6 tok/s @DDR5-60
  (union-expert estimates; measured at N4). 15-20 additionally needs measured DDR5
  ≥ 65-70 GB/s and/or acceptance above estimate. **The NATIVE-ROADMAP N3 gate
  (≥8 floor) is above the no-spec ceiling and is conditional on measured DDR5
  ≥ ~68 GB/s** — owner decision at N3 exit: re-scope N3 to 6.5-8, or pull MTP
  forward. Flagged now, not at the gate.
- **PP ≥100:** random-token worst case floors at **67-85 tok/s** (full 146.1 GiB
  expert pass @5.1-6.5 GB/s — the diag replay will NOT hit 100); real-text expert
  locality (M2-3c: 60-85% coverage) gives **78-141 tok/s** → ≥100 reachable for the
  golden prompt set with warm cache. Compute never binds (61.8 TFLOP / 7.9 TF = 7.9 s).

## 3. Prefill (2048-token ubatch, expert-major streamed — N3 design)

- Expert stream: 146.1 GiB full pass = 24.1-30.8 s @6.5-5.1 GB/s → 67-85 tok/s floor.
- Real-text coverage 60-85%: 78-141 tok/s.
- Oracle anchor 17.72 tok/s is mmap-IOPS-bound, NOT the NVMe floor — do not compare
  native streamed prefill against it without the protocol note (BENCHMARKS.md §1).

## 4. Engram architecture decision (LOCKED — Gate 0 measurement)

- **Zero DDR5 slab allocation for the 125.889 GiB engram table.** Measured access is
  a uniform random walk: 98,304 lookups → 98,157 unique 4K pages over 2048 tokens,
  0.15% page reuse (gate0 `engram-access.json`). A slab cannot win; row/page caching
  at >1 GB would hold <0.5% of the table with ~0% hit.
- **Dedicated 192 KiB scratch (48 slots × 4 KiB, page-aligned) + upfront 48-read async
  batching before Layer 0** per decode step: 48 rows/token (24 heads × layers 1,14)
  pread'd page-aligned into the scratch while Layer 0 computes; consumed at Layers
  1/14. Measured floor 196,314 B/token ≈ 48 × 4096 − 0.15% shared pages.
- Prefill: same mechanism batched per ubatch chunk (2048 tok × 48 rows = 98,304 rows
  ≈ 383 MiB page reads ≈ 60-75 ms @5.1-6.5 GB/s — negligible vs the expert stream).
- Cross-check: the frozen oracle already batch-prefetches all ubatch rows via
  `PrefetchVirtualMemory` (llama-mmap.cpp:1065-1127); N1 mirrors the *pattern*
  (batch-before-L0) with pread-into-scratch instead of mmap page faults.

## 5. Startup / TTFT floors

- Startup: full weight read 280 GiB @6.5 GB/s = 43-55 s cold; oracle measured 34-86 s
  (lazy + partial page cache). N1/N2 load is lazy-by-shard (only touched tensors read).
- TTFT floor (2K prompt): one forward (prefill ceiling above) + tokenize + schedule.

## 6. Measurement debt — CLEARED in N2-0 (2026-12-21), except Mac/Ethernet

1. ~~DDR5 sustained GB/s~~ — **MEASURED 58.75 read / 30.34 copy** (8 thr pinned 1/physical core, idle host, ≥6 medians).
2. ~~SN850X aligned seq + random-4K~~ — **MEASURED** (Direct I/O, FILE_FLAG_NO_BUFFERING): seq QD8 **5.264** / QD1-largeblock ~3.9 / QD1-1MB 2.076 GB/s; random-4K QD48 **54,376 IOPS / 0.444 ms / 0.223 GB/s**.
3. ~~RTX 2070 FP16-TC GEMM + H2D pinned~~ — **MEASURED**: GEMM 4096³ FP32-acc **31.5 TFLOPS** plateau; device-read 431 / D2D 186 / pinned H2D **12.37 GB/s**. (8192³ omitted — 4096³ plateau reproduces across 2 runs; co-tenant ComfyUI ran, read/H2D stable.)
4. M4 Pro unified GB/s — **STILL UNMEASURED** (owner window, oMLX stopped; out of N2-0 Windows-only scope).
5. Ethernet sustained MB/s — out of N2-0 scope (loopback-verify at a later milestone).

Tools: `tools/n2-ceilings/` (ddr5_bench.c / nvme_bench.c / cuda_bench.cu + build.ps1); raw per-trial output in `tools/n2-ceilings/results/`. ≥6-trial medians (9 trials, cold trial 1 discarded); nonzero checksums prove reads/GEMMs real; model shards opened read-only; sm_75 verified on nvcc 13.5.

## 6b. MEASURED CEILINGS (N2-0, 2026-12-21) — lock the N2-1/N2-2 kernel targets

`scripts/n1/ceiling.py` re-run with measured inputs (`model-beast-native.json`):

| Ceiling | Value | Basis |
|---|---|---|
| **CPU-only decode (memory floor)** | **6.60 tok/s** (151.6 ms/tok) | Win dense+experts on DDR5 58.75 + Mac + wire, serial 2-stage |
| **Hybrid decode (memory floor)** | **16.45 tok/s** (60.8 ms/tok) | L0-32 dense on GPU 431 + experts on DDR5 58.75 + Mac + wire |
| No-spec decode (serial, DDR5 55-65) | 6.6-7.8 tok/s | confirms §2 verdict |
| N4 MTP verify (M=4-6) | 11.4-14.3 tok/s | estimate; dense amortized over M rows |
| **Prefill random-token floor** | **51-69 tok/s** | 146.1 GiB expert pass @ 3.9-5.264 GB/s |
| **Prefill real-text warm band** | **60-115 tok/s** | 60-85% expert locality (M2-3c) |
| Prefill compute | NOT binding | 61.8 TFLOP @ 15.8 TF (50% of 31.5) = 3.9 s vs 30-40 s I/O |
| Startup floor | 57 s cold | 280 GiB @ 5.264 GB/s |

**N2-1 (AVX-512) / N2-2 (RTX 2070 sm_75) target implications:**
- **N3's ≥8 TG gate is NOT reachable CPU-only without speculation** (no-spec 6.6-7.8 < 8; measured DDR5 58.75 < the ~68 threshold §2 flagged). **The hybrid topology (dense resident on GPU) reaches 16.45 tok/s memory-floor — clears ≥8 with headroom.** So N2-2 (GPU kernels) is the decode-≥8 lever; N2-1 (AVX-512 expert GEMV) attacks the CPU expert-compute term (33.5 ms/tok floor at DDR5 58.75) and prefill compute.
- **Prefill is NVMe-I/O-bound, NOT compute-bound** (30-40 s I/O vs 3.9 s compute): the prefill ceiling is set by NVMe streaming, so N2-1's AVX-512 helps decode + prefill compute but the prefill lever is batched/async Direct-I/O expert reads (N2-2/N3). The engine's current synchronous per-slab pread reaches only ~0.78 GB/s effective (per-pread overhead; nt=8 measured 27.5 s) vs the drive's 3.9-5.26 GB/s sequential — **batched QD>1 expert reads are the single biggest prefill lever.**
- **Engram floor**: random-4K QD48 = 54K IOPS / 0.223 GB/s → 48 rows/token (196 KB) ≈ 0.88 ms/token if latency-bound; overlappable with Layer-0 compute (D1 batch-before-L0).
- **N1 chassis fixes LANDED in N2-0** (sparse routed-expert reads + row-parallel matmul, both bit-exact): nt=1 98→4.3 s (22.8×), nt=8 145→27.5 s (5.3×), G1 parity bit-identical (delta 0.0). The residual nt=8 cost is per-pread overhead → confirms the batched-read N3 target above. Append-only KV decode (#3) deferred to N2-1 (parity-risk + it belongs with the kernel-iteration loop).
