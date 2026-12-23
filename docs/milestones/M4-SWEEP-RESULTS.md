# M4 Sweep Results — VERIFIED (live Win↔Mac sweep, 2026-12-18)

> This file supersedes the earlier harness-generated table (which had empty
> PP/TG cells and a missing baseline35 anatomy row — both harness bugs fixed
> in closeout: `common_perf_print` timings live on **stderr** with decode
> counted in "runs"; `--compare` writes a `{anatomy, compare}` envelope that
> the row-population now unwraps). Future harness runs regenerate this file.
> Full analysis: `M4-COMPLETE.md`.

## Run conditions

- Model: DeepSeek V4.1 Flash 1214B UD-IQ2_XXS (6 shards, 279.9 GB, 40 layers);
  prompt 491 tokens (`medium-coding.txt`); `-c 2048 -n 32 --ignore-eos --temp 0`.
- Mac M4 Pro 48 GB, **oMLX stopped**; server `ggml-rpc-server --host 0.0.0.0
  --port 50052 --device MTL0 -c` (stock persistent hash cache; no `--model-dir`
  — shards not yet on the Mac).
- Windows client: RTX 2070 8 GB + 64 GB RAM + SN850X NVMe, 1 Gbps link.
- Captures: `%TEMP%\beast-m4-sweep-20261218-203801` (ephemeral).
- Anatomy normalized `--tokens 32`; structural metrics (splits/transitions/
  bounces) are single-graph counts; transfers/RTT are run totals ÷ tokens
  (include weight-load RPCs).

## Results

| arm | recipe | PP tok/s | TG tok/s | ms/tok | splits/tok | trans/graph (directed) | RPC↔CPU/graph | GET/tok | SET/tok | GRAPH/tok | RECOMP/tok | RTT ms/tok | load s | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline40 | `-ngl 40 -ncmoe 40 -ts 1,5` | 1.67 | 1.12 | 892.57 | 83 | 80 | 64 (32 rt) | 110.09 | 136.38 | 11.22 | 36.88 | 1239.58 | ~226 | 354.80 |
| baseline35 | `-ngl 40 -ncmoe 35 -ts 1,5` | 2.18 | 1.50 | 666.41 | 73 | 70 | 54 (27 rt) | 93.06 | 129.41 | 9.62 | 31.50 | 1662.48 | ~226 | 330.54 |
| stage8-real | `-ot` arm — FAILED | – | 0.57 | – | 472 | 393 | 113 | 452.69 | 620.25 | 22.56 | 226.88 | 2816.50 | – | – |
| **stage8-clean ★ WINNER** | **`-ngl 8 -ts 0,1`** | – | **2.16** | **462.18** | **6** | **3** | **3** | **1.03** | 58.91 | 0.38 | 3.75 | 1191.59 | **86.05** | – |
| stage9-cuda1-rpc8 | `-ngl 9 -ts 1,8` | – | 1.87 | 534.76 | 9 | 6 | 0 | 1.03 | 34.16 | 0.19 | 1.88 | 1186.03 | 85.29 | – |
| stage8-live | early `-ot` attempt — aborted | – | – | – | 255 | 171 | 0 | 0 | 0 | 0 | 0 | 9.41 | – | – |

★ Winner: **+44.0% TG vs baseline35, +92.9% vs baseline40**, above the 2.08
M2 incumbent; coherent output; splits `CPU→RPC0→CPU→RPC0→RPC0→RPC0`.

RTT ms/tok is run-total ÷ 32 decode tokens (inflated by load-phase RPC waits —
see anatomy notes); use it for relative comparison only. TG/wall are the
owner-verified `common_perf_print` / stopwatch figures.

## Root cause — why `-ot` stage arms failed (stage8-real / stage8-live)

1. `RPC0` is not registered at `-ot` parse time (available buffer types:
   `CPU, CUDA0`) — the RPC device appears only after `--rpc` connects.
2. `-ot` moves **weight tensors only** — never `layer_dev` or the KV cache.
   Upper layers stayed `layer_dev=RPC0` while weights moved → scheduler
   explosion: 472 splits/tok, 393 directed transitions, 452.69 GET/tok,
   Flash Attention + fused DeepSeek V4 HC ops disabled, TG 0.57.

`-ot` remains valid for CPU/CUDA0-only weight moves (first-match-wins,
`llama-model-loader.cpp:1425-1451`); `beast-check plan` now emits the
live-verified boundary recipe as its primary output and flags the `-ot`
route `ot_live_status: INVALIDATED` for RPC0 staging.

## Winner mechanics

`-ngl 8` → `i_gpu_start = 40+1-8 = 33` → layers 33-39 + output assigned to
GPU devices; `-ts 0,1` → all to RPC0 (Mac) as **full contiguous layers**
(no `-ncmoe` → experts stay on their layer's device = Mac; ≈ 30 GB ≤ 48 GB
oMLX-stopped). Layers 0-32 on Windows CPU (mmap/NVMe). Per token: one ~20 KB
activation seam + Mac-internal stage + logits readback. The 3-backend variant
(`-ts 1,8`) is slower (1.87): the `CUDA0→RPC0` seam disables `fused DeepSeek
V4 HC pre`.

## Remaining bottleneck

462 ms/tok = Windows NVMe expert paging for layers 0-32 (§2a regime) →
M6/M7 hot-expert caching (Physics Gate: 40-64 GB → 85-97% of activations).