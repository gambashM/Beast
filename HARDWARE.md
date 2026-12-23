# HARDWARE — Project Beast

Last updated: 2026-12-17. All Windows figures measured on the development machine
on this date unless marked "vendor spec". Mac figures are vendor/spec figures not
yet re-measured on our unit (marked accordingly).

## 1. Windows node ("node-win") — primary development machine

| Component | Value | Source |
|---|---|---|
| CPU | AMD Ryzen 7 7800X3D, 8 cores / 16 threads | `Win32_Processor` |
| CPU cache | 96 MB L3 (V-Cache) | vendor spec |
| SIMD | AVX-512 capable (Zen 4: AVX-512 incl. VNNI, BF16 via AVX512-BF16), AVX2 | Zen 4 spec |
| RAM | 64 GB (4×16 GB Corsair DDR5-4800), 63.2 GiB visible; 38.8 GiB free at time of measurement | `Win32_OperatingSystem` / `Win32_PhysicalMemory` |
| RAM bandwidth | Theoretical 2-channel DDR5-4800 ≈ 76.8 GB/s; realistic sustained ≈ 55–65 GB/s (must be measured in M1). 4-DIMM AM5 populate is off-spec for rated speed; XMP/EXPO state unverified. | spec + TBD |
| GPU | NVIDIA GeForce RTX 2070, 8 GB GDDR6, compute capability 7.5 (Turing) | `nvidia-smi` |
| GPU bandwidth | 448 GB/s (256-bit GDDR6 @14 Gbps) | vendor spec |
| GPU tensor | FP16 tensor cores (Turing, no BF16 tensor cores, no FP8) | Turing spec |
| Driver / CUDA | Driver 621.14; CUDA Toolkit 13.5 (V13.5.79) | `nvidia-smi`, `nvcc` |
| Primary NVMe | WD Black SN850X 2 TB, NVMe PCIe 4.0 x4. Vendor spec: seq read ~7.3 GB/s, 4K random read ~1.1M IOPS. **Must be measured on our unit in M1.** | vendor spec |
| Secondary disks | Hitachi HDS721050CLA362 466 GB SATA; WDC WD20EZRZ 1.86 TB SATA | `Get-PhysicalDisk` |
| Network | 1 Gbps Ethernet (measured LinkSpeed 1 Gbps) → ~125 MB/s wire, ~110–118 MB/s practical TCP | `Get-NetAdapter` |
| OS | Windows 11 | env |
| Toolchain | MSVC 19.50, CMake 4.4.4, CUDA 13.5 | env |

Notes:
- RTX 2070 is Turing (sm_75). CUDA 13.x still supports sm_75. No BF16/FP8 hardware;
  llama.cpp CUDA path uses FP16/FP32 accumulation — relevant for quant-matmul kernel choices.
- 8 GB VRAM cannot hold DeepSeek-V4.1-Flash dense weights (~6 GB at Q6/Q8 mix) plus KV
  cache plus workspace simultaneously with much headroom; GPU holds attention/shared/dense
  layers, experts stream from RAM/NVMe.
- 64 GB DDR5 must host: OS (~6–8 GB), expert cache arena, KV cache spillover, and
  compute buffers. Budget must be explicit (see ARCHITECTURE.md §Memory).

## 2. Mac worker ("node-mac")

| Component | Value | Source |
|---|---|---|
| Chip | Apple M4 Pro | user spec |
| CPU | 12 cores (8P+4E per Apple spec for M4 Pro; **verify on device**) | vendor spec |
| GPU | 16-core (user-reported; M4 Pro ships 16- or 20-core — **verify**) | user spec |
| Unified memory | 48 GB (shared CPU+GPU) | user spec |
| RAM bandwidth | M4 Pro spec ~273 GB/s (16-core-GPU variant). **Must be measured** (MacSeek method: `bench/membw.mm` on M5 Pro measured ~285 GB/s). | vendor spec |
| External storage | APFS NVMe at `/Volumes/Work` (USB/TB enclosure — **bandwidth TBD, likely ≤1.5–3 GB/s, measure**). MacSeek's 11.5–15 GB/s figures are internal-SSD figures and do NOT apply to the enclosure unless Thunderbolt. | TBD |
| Network | 1 Gbps Ethernet (192.168.50.193) | env |
| Role today | Serves Qwen4-35B-A3B via oMLX. Must not be interrupted. | env |

Notes:
- MacSeek's reference machine is an **M5 Pro** (Metal 4, `MTLGPUFamilyApple10`,
  Metal 4 tensor API / `MetalPerformancePrimitives` matmul2d, ~31 TFLOPS matmul peak,
  int8 at 2× bf16 rate). Our **M4 Pro lacks the Metal 4 tensor API** — MacSeek kernels
  that use `quant_tile.h`/MPP tiles must fall back to non-tensor paths or be rewritten.
  This is the single biggest "portable with adaptation" item from MacSeek.
- 48 GB unified on the Mac is smaller than the Windows 64 GB; the Mac cannot be the
  primary expert-residency host for a ~280 GB model either. Both nodes are expert-streaming peers.

## 3. Model footprint (target: DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS)

Measured from the local HuggingFace tree manifest
(`C:\Beast\models\DeepSeek-1214\.cache\huggingface\trees\d84dcdef7b153330554f89c54070152486b12b8f.json`):

| Shard | Size |
|---|---|
| 00001-of-00006 | 0.01 GB (metadata) |
| 00002-of-00006 | 46.53 GB |
| 00003-of-00006 | 46.52 GB |
| 00004-of-00006 | 45.61 GB |
| 00005-of-00006 | 15.29 GB |
| 00006-of-00006 | 125.89 GB (dominated by the Engram table, cf. MacSeek: 103 GiB IQ4_NL engram in IQ1_S build) |
| **Total** | **≈ 279.9 GB** |

Download state at time of writing: shards 1–3 complete on the Windows NVMe
(≈93 GiB on disk); shard 4 in progress (`.lock` present); shards 5–6 not started.
**Do not interrupt the download** (project rule).

Architecture facts relevant to memory (from MacSeek `SPEC.md` §2, which documents
the same model family `deepseek41`; our UD-IQ2_XXS build differs only in quant mix):
dim 5120, 40 layers, vocab 129 280, MQA (kv_heads 1), 384 routed experts top-6 + 1
shared per layer, expert intermediate 2304, hyper-connections ×4, sparse compressed
attention with indexer, Engram lookup tables at layers 1 and 14.

Consequence: the model is ~2.5× the combined RAM of both machines (112 GB). No
in-RAM or in-VRAM fully-resident execution is possible. Out-of-core expert + engram
streaming is a hard requirement, not an optimization.

## 4. Bandwidth budget (theoretical ceilings)

| Path | Ceiling | Notes |
|---|---|---|
| Windows NVMe SN850X seq | ~7.3 GB/s (spec) | single-stream real ~5–6.5 GB/s |
| Windows NVMe random | ~1M+ IOPS (spec, QD32) | MacSeek saw 14–15 GB/s on M5 Pro internal SSD at 8–16 threads; SN850X will not beat 7.3 GB/s seq |
| Windows DDR5 | ~55–65 GB/s sustained (TBD, M1 task) | shared by CPU compute + expert cache + OS |
| RTX 2070 GDDR6 | 448 GB/s | VRAM-local only |
| Mac unified mem | ~273 GB/s spec (M4 Pro), TBD measure | |
| Mac external NVMe | TBD (enclosure-bound, maybe ≤3 GB/s) | measure before trusting any Mac SSD number |
| Ethernet 1 Gbps | 125 MB/s wire / ~110 MB/s practical | 88× slower than the slowest local path; cross-node expert traffic must be near-zero during decode |

Design consequence: any scheme that moves expert weights over Ethernet per token is
dead on arrival at 20+ tok/s (one 7 MB expert slot ≈ 60 ms at line rate). Each node
must serve its own experts from its own RAM/NVMe; the network carries activations,
KV or cache-control traffic only.

## 5. Verified reference measurements (from prior milestone, Qwen4-35B-A3B UD-Q4_K_XL)

Recorded here so they are not lost; full context in BENCHMARKS.md.

- Synthetic distributed benchmark: 433.03 PP / 26.16 TG.
- Standard distributed chat: 20.97 TG.
- Hybrid expert cache: 26.92 TG.
- Restricted 511 MiB expert cache with direct SSD I/O: 18.46 TG.

These ran different benchmark configurations and are not directly comparable to each
other, nor to the 500 PP / 20–30 TG targets.