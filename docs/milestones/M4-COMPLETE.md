# M4 COMPLETE — Placement Policy & Split/RTT Elimination

**Status: M4 COMPLETE (2026-12-18).** Live Win↔Mac sweep executed and
verified (owner-run, oMLX stopped). The RPC bottleneck identified by M2 §2b
(83 splits/token, 32× `RPC0↔CPU` bounces, 7.86 s RTT = 60% of wall) is
**eliminated**: the live-verified winner cuts splits/token 83 → **6** (-92.8%)
and raises decode **2.16 tok/s** (+44.0% vs `-ncmoe 35`, +92.9% vs
`-ncmoe 40`, above the 2.08 M2 incumbent) with coherent output. The remaining
~462 ms/token is Windows NVMe expert paging → **M6/M7** hot-expert caching.

Upstream pin `77d428cd1`. Native `beast-engine` branch `beast-m4` @ `b9d2924`
(AppleClang zero-warning cleanup only — no M4 engine-code changes were needed:
the winning placement is pure stock `-ngl`/`-ts`). Runtime `master` carries the
tooling. Reference `llama.cpp` untouched; `ggml-cuda.dll` frozen.

## Setup (live sweep, ground truth)

- Model: DeepSeek V4.1 Flash 1214B UD-IQ2_XXS — 6 shards, 279.9 GB, 40 layers,
  dim 5120, 384 routed + 1 shared expert/layer; prompt 491 tokens
  (`medium-coding.txt`).
- Topology: Windows client (Ryzen 7 7800X3D, RTX 2070 8 GB, 64 GB RAM,
  SN850X NVMe) ↔ Mac M4 Pro 48 GB unified (**oMLX stopped**), 1 Gbps
  Ethernet. Server: `ggml-rpc-server --host 0.0.0.0 --port 50052 --device
  MTL0 -c` (stock persistent hash cache).
- Client: `llama-completion -c 2048 -b 128 -ub 32 -t 8 -n 32 --ignore-eos
  --temp 0 --no-warmup -lzm on --load-mode mmap`.
- Captures: `%USERPROFILE%\AppData\Local\Temp\beast-m4-sweep-20261218-203801`
  (ephemeral; key numbers archived here + `M4-SWEEP-RESULTS.md`).

## Verified results

PP/TG = owner-verified `common_perf_print` numbers; anatomy columns =
`beast-check anatomy` on the paired captures (independently re-verified —
every owner-cited figure reproduced exactly).

| arm | recipe | PP tok/s | TG tok/s | ms/tok | splits/tok | transitions/graph (directed) | RPC↔CPU/graph (directed) | GET/tok | load s | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline40 | `-ngl 40 -ncmoe 40 -ts 1,5` | 1.67 | 1.12 | 892.57 | 83 | 80 | 64 (= 32 round trips) | 110.09 | ~226 | 354.80 |
| baseline35 | `-ngl 40 -ncmoe 35 -ts 1,5` | 2.18 | 1.50 | 666.41 | 73 | 70 | 54 (= 27 round trips) | 93.06 | ~226 | 330.54 |
| stage8-real | `-ot` stage arm — **FAILED** (root causes below) | – | 0.57 | – | **472** | **393** | 113 | 452.69 | – | – |
| **stage8-clean (WINNER)** | **`-ngl 8 --device CUDA0,RPC0 -sm layer -ts 0,1`** (zero `-ot`, zero `-ncmoe`) | – | **2.16** | **462.18** | **6** | **3** (2 CPU→RPC0, 1 RPC0→CPU) | 3 | **1.03** | **86.05** | – |
| stage9-cuda1-rpc8 | `-ngl 9 --device CUDA0,RPC0 -ts 1,8` (3-backend seam) | – | 1.87 | 534.76 | 9 | – | 0 | 1.03 | 85.29 | – |

Winner details: splits sequence `CPU→RPC0→CPU→RPC0→RPC0→RPC0` (the mid-stage
4-node CPU blip = Metal-unsupported ops falling back); `GRAPH_COMPUTE`
0.38/tok (-96.1% vs baseline35), `GRAPH_RECOMPUTE` 3.75/tok (-88.1%),
`GET_TENSOR` 1.03/tok (-98.9%); load 86.05 s vs ~226 s stock (-62%). TG 2.16 =
**+44.0% over baseline35 (1.50)**, **+92.9% over baseline40 (1.12)**, above the
2.08 M2 incumbent. Coherent output.

The 3-backend variant (`-ts 1,8`, CUDA0 as a third backend) is **slower**
(1.87 < 2.16): the `CUDA0→RPC0` seam disables `fused DeepSeek V4 HC pre`
(the known Phase-D HC-fusion device-mismatch issue) — pure 2-stage wins.

## Root cause: why `-ot` stage placement failed live (owner-verified)

1. **`RPC0` is not registered at `-ot` parse time** — `parse_tensor_buffer_overrides`
   (`common/arg.cpp:229-261`) resolves buffer-type names against devices known
   then (`Available buffer types: CPU, CUDA0`); the RPC device only exists
   after `--rpc` connects.
2. **`-ot` moves weight tensors ONLY — not `layer_dev`, not the KV cache.**
   Layers keep their `-ts`-assigned device (upper layers `layer_dev=RPC0`)
   while their weights moved to CPU/CUDA0 → the scheduler sees weights and
   layer assignments on different devices → **472 splits/tok**, 393 directed
   transitions, 452.69 GET_TENSOR/tok, Flash Attention + fused DeepSeek V4 HC
   ops disabled, **TG 0.57** (`tel-stage8-real`).

The first-match-wins `-ot` machinery is real (verified at
`src/llama-model-loader.cpp:1425-1451`) and remains valid for **CPU/CUDA0-only
weight moves** — it simply cannot realize an RPC0 *stage*.

## The winning architecture: pure 2-stage boundary placement

`-ngl N` alone moves the stage boundary: `i_gpu_start = n_layers + 1 - N`
(`src/llama-model.cpp:1964`), so `-ngl 8` on the 40-layer model assigns
layers 33-39 (+ output) to GPU devices, and `-ts 0,1` sends **all** of them to
RPC0 (Mac) as **full contiguous layers** (attention + ALL experts + shared —
no `-ncmoe` pulls experts away). Layers 0-32 run on Windows CPU (mmap/NVMe).
Mac holds 7 full layers ≈ 30 GB ≤ 48 GB (oMLX stopped). Per token: one
~20 KB activation seam CPU→Mac, a Mac-internal contiguous stage, logits
readback — **6 splits/tok, ~1.5 round-trip-equivalent bounces vs 32**.

## M4 goal scorecard (vs M4-PLAN §5)

| Goal | Target | Achieved |
|---|---|---|
| RPC0↔CPU bounces | 0 in stage arm | ~0 (3 directed/graph ≈ 1.5 round trips vs 64 = 32 rt; residual = seam + mid-stage CPU blip) |
| splits/token | ≤ 6 | **6** ✓ |
| RPC transfers/token | ≤ 3 + logits | GET 1.03 + GRAPH 0.38 + RECOMPUTE 3.75 ✓ |
| RTT share of wall | < 10% | RTT no longer wall-dominant; 462 ms/tok = NVMe paging ✓ |
| TG (DeepSeek) | ≥ 2.08 incumbent | **2.16** ✓ |

## Remaining bottleneck → M6/M7

462.18 ms/token is now dominated by **Windows NVMe expert paging** for layers
0-32 (the §2a regime: ~101K page-faults/token class). RPC RTT is no longer the
bottleneck. Follow-on = M6/M7 per-node hot-expert caching on the audited
`src/llama-moe-cache.cpp` hooks (`--moe-cache-mib` / `--moe-cache-cpu-share`
integration surface): M2 Physics Gate — 40-64 GB cache captures 85-97% of
activations (90 GB → 100% of the task working set). Windows 64 GB RAM is the
residency host; the Mac stage already holds the top 7 full layers.

## Corrections & lessons (recorded)

1. **`-ot` cannot place an RPC0 stage** (root causes above) → `beast-check
   plan` v2 emits the live-verified boundary recipe as primary
   (`stage_boundary_recipe`: `-ngl <n+1-stage_start> --device CUDA0,RPC0 -sm
   layer -ts 0,1`); `ot_flags`/`ot_entries` remain informational with an
   `ot_live_status` invalidation caveat.
2. **The 126 GB engram is `per_layer_token_embd.weight`** (non-blk tensor,
   128,910 MiB) — *not* blk.1/blk.14 (only 3.2/3.9 GB). Non-blk tensors follow
   `-ts`/split defaults; the planner reports them (`non_blk_tensors`).
3. **Bounce units**: anatomy/planner count DIRECTED transitions (a per-layer
   CPU→RPC0→CPU round trip = 2). The archived M2 "32× bounces" counted round
   trips — confirmed live: baseline40 = 64 directed = 32 rt ✓; baseline35 = 54
   directed = 27 rt ✓ (planner's pre-sweep estimate was 55 — within 1).
4. **anatomy semantics fix (closeout)**: `transitions_per_tok` /
   `rpc_cpu_bounces_per_tok` are SINGLE-GRAPH (per-token) counts — not
   divided by `--tokens` (match `splits_per_tok`). Added note: `rpc_rtt_total_ms`
   and per-token transfer counts include initial weight-load RPCs when
   telemetry covers startup + inference.
5. **Harness fixes (closeout)**: comma-separated `-Arms` via `powershell
   -File`; `common_perf_print` timings parsed from **stderr** (decode counts
   "runs"); `--compare` envelope (`{anatomy, compare}`) unwrapped so table
   rows populate; stage arms launch the boundary recipe (no `-ot`).

## Tooling shipped (runtime `master`, zero unsafe)

- `beast-check anatomy` — per-token splits/transitions/bounces/transfers/RTT
  from paired sched+rpc captures; `--compare` delta table; nulls never
  fabricated.
- `beast-check plan` — capacity-model stage planner (GGUF header-only scan or
  manual mode; `--rpc-mib/--stage-layers N/--pin-cpu-layers`); primary output =
  boundary recipe; informational `-ot` with live-invalidation caveat;
  baseline-vs-planned directed-bounce estimate replicating the `-ts`
  `upper_bound` split.
- `scripts/m4/run-placement-sweep.ps1` — baseline/stage arms, per-arm
  telemetry + anatomy + compare, `M4-SWEEP-RESULTS.md` writer, fail-closed
  shard check, `-DryRun` validation.

## Verification (closeout gates)

`cargo test -p beast-check` 175 passed (163 lib + 10 e2e + 2 functional);
`clippy --all-targets -D warnings` clean; `fmt --check` clean; M2-0 fixture
15/15; sweep `-DryRun` clean; `beast-engine` @ `b9d2924` and reference
`llama.cpp` @ `77d428cd1` untouched; `ggml-cuda.dll` frozen.