# M6 Implementation Plan - Hot-Expert Caching (Mechanism, Policy, Telemetry) + M7 (Prefetch/Overlap, Multi-Node)

**Status: PLAN ONLY - awaiting architect review. No engine code written.**
Read-only audit with exact file:line citations. `beast-engine` (`b9d2924`,
branch `beast-m4`) and the reference `llama.cpp` (`77d428cd1`) untouched.

Upstream pin `77d428cd1`. M4 CLOSED 2026-12-18: the RPC split/bounce wall is
gone (83 → 6 splits/tok, TG 2.16). The final DeepSeek bottleneck is the
**~462 ms/tok dominated by Windows NVMe SSD expert paging for layers 0-32**
(M4-COMPLETE.md). M2-3c Physics Gate: decode expert locality is strongly
Zipf - **40 GB cache → 86.4%, 64 GB → 96.5%** of decode accesses (90 GB →
100% of the ~76 GB task working set; `M2-COMPLETE.md:57-69`).

Milestone split (per architect ratification, ROADMAP "M6/M7"):
- **M6 = hot-expert cache mechanism + policy + telemetry** (this document §3-§5,
  increments 0-3 + closeout).
- **M7 = prefetch/overlap + multi-node cache coordination** (§4, increments 4+;
  designed here at scope level, detailed plan after M6 inc-3 measurements).

---

## 1. Audit - the existing MoE cache (deep, with live re-verification)

Prior audit: `M3-PLAN.md:30-95` (accepted). Re-verified today against
`b9d2924`; new findings marked **[NEW]**.

### 1.1 What it is

Caches **routed expert weight tensors** from CPU memory into per-GPU
device-buffer "banks"; per-(layer, expert) slots; layers on the same device
with the same expert layout share banks + LRU (`llama-moe-cache.cpp:356-367`,
`:1032-1077`; M3-PLAN `:32-39`). It does NOT cache activations, routing, or
lookups. Computed path: cached experts swap into `ggml_mul_mat_id_ext` on bank
views and the matmul is **pinned to the layer's GPU backend** when borrowed
(`llama-graph.cpp:2007-2023`, `set_matmul_backend` `llama-moe-cache.cpp:2904-2912`);
misses compute on CPU via `host_part` (a CPU backend + threadpool, scratch on
host buffers `:633-643`, `:1969-2008`).

### 1.2 Flags, defaults, env switches (complete)

- `--moe-cache-mib N` (`common/arg.cpp:2793-2802`): total cache bytes;
  **default 0 = disabled**. Public param `llama.h:410` (`moe_cache_size`).
- `--moe-cache-cpu-share F` (`common/arg.cpp:2803-2813`): share of misses
  computed on CPU instead of uploaded once full; **default 0.0f**
  (`common/common.h:625-626`); public `llama.h:411`. Auto-disabled when any
  group's experts are not host-memory (`llama-moe-cache.cpp:1319-1324`).
- Env: `LLAMA_MOE_CACHE_IN_GRAPH=0` (keep host-side lookup for all ubatches,
  `:1385-1386`); `LLAMA_MOE_CACHE_TRACE` (offline policy simulation "MCT1",
  `:1668-1704` - **also disables in-graph lookup**); `LLAMA_MOE_CACHE_DIRECT_IO=0/1`
  (reader toggle, `:1614`, `:1631`).
- Side effect: pipeline parallelism is **disabled** when `moe_cache_size > 0`
  (`llama-context.cpp:625-632`).

### 1.3 Trigger / disable conditions (complete)

Build: only when `moe_cache_size > 0` (`llama-context.cpp:660-661`); if 0 but
`llama_moe_cache::required(model)` (any expert in a non-host CPU buffer,
`:2877-2885` + `:410-411`) → **load throws** (`llama-context.cpp:662-663`).
Hard throws: no GPU backend (`:1222-1223`), tensor-split mode (`:1225-1226`),
non-MoE (`:1228-1229`), budget < slots (`:1399-1415`, M3-PLAN). Silent
disable: **no layer with all experts in CPU memory** (`:1313-1316`).
Per-layer cacheable rule **[audit-critical]**: layer `il` is cached iff
`model.dev_layer(il)` is one of the GPU devices AND **all** its routed experts
are CPU weights (`:1247-1261`, `llama_moe_cache_is_cpu_weight :397-407`).
Lookup: in-graph path requires `grp.dev.ok && cb_eval == nullptr &&
n_tokens ∈ [1, max_in_graph=8] && min(n_tokens*n_expert_used, n_expert) <=
n_slots && (!borrowed || build_has_banks) && (carry==null || host_threads_spare)`
(`:2273-2279`, `max_in_graph=8` at `:1097`); host-side slot-map path serves
ubatches 1..32 and returns nullptr above `max_batch=32` or when selected
experts exceed slots (`:2283-2294`). Off entirely under `LLAMA_MOE_CACHE_TRACE`,
Hadamard-folded experts, or `LLAMA_MOE_CACHE_IN_GRAPH=0`.

### 1.4 Telemetry interaction (owner question: does BEAST telemetry disable the cache?)

- `LLAMA_BEAST_TELEMETRY` **alone does NOT touch `cb_eval`** → the in-graph
  cache path is unaffected (`lookup_in_graph` `:2276` only requires
  `cb_eval == nullptr`).
- `LLAMA_BEAST_TELEMETRY` **+ `BEAST_EXPERT_TRACE_READBACK=1`** injects the
  eval callback (`llama-context.cpp:249-256`: only when `cb_eval == nullptr`
  and `expert_readback_enabled()`, which itself requires the telemetry base,
  `llama-beast-expert-telemetry.cpp:541-547`) → **silently disables the
  in-graph cache lookup**, and readback is an UNTIMED diagnostic (~20 min vs
  ~2.6 min/run, M2-3c). The two are measurement-mutually-exclusive today.
- `LLAMA_MOE_CACHE_TRACE` disables in-graph lookup (simulation only).
- **Consequence [audit-critical]: there is NO live cache hit/miss/eviction
  telemetry today** - the only observability is the offline TRACE simulation
  and log lines. M6 inc-1 adds cache-native counters that never use `cb_eval`.

### 1.5 Host RAM vs GPU VRAM banks (owner's critical hardware question)

**GPU VRAM ONLY. Host-RAM banks do not exist.** Evidence:
- Device enumeration keeps only `GGML_BACKEND_DEVICE_TYPE_GPU/IGPU` backends
  (`:1215-1220`); no GPU → throw (`:1222-1223`).
- Banks are allocated on `devices[g.id].buft` - the GPU device's buffer type
  (`:1329-1342`); budget splits among GPU devices "like the layers" by
  `-ts`, or by free memory when `-ts` is all-zero (`:1344-1364`).
- A layer is cached only if its `dev_layer(il)` **is one of those GPU
  devices** (`:1255-1260`) - CPU-assigned layers are skipped entirely.
- `host_part`/`cpu_map`/`carry` are CPU **compute** for misses, not storage.
- RPC0 counts: the RPC device reports `GGML_BACKEND_DEVICE_TYPE_GPU`
  (`ggml-rpc.cpp:3314-3316`) → **Mac Metal (38 GiB free) is a valid bank
  device** in multi-GPU splits.

**Direct consequence for the M4 winner topology** (`-ngl 8 -ts 0,1`): layers
0-32 have `dev_layer = CPU` → skipped (`:1258-1260`); layers 33-39 have
`dev_layer = RPC0` but their experts are GPU-resident (not CPU weights) →
skipped (`:1251`). **Stock `--moe-cache-mib` is INERT on the winner
topology** - zero cacheable layers → silent disable (`:1313-1316`). The cache
only engages on GPU-attention + CPU-expert topologies (`-ncmoe N` with
`-ngl` covering those layers).

### 1.6 DeepSeek V4.1 Flash compatibility (does stock work today?)

Mechanism-compatible: cacheable tensors are the `llama_layer` routed-expert
fields (`ffn_gate_up_exps/ffn_gate_exps/ffn_up_exps/ffn_down_exps`,
`:356-367`) which DeepSeek's `blk.N.ffn_*_exps` naming populates; IQ-style
weight+input scales are handled (`:1263-1279`, `LLAMA_MOE_CACHE_SCALE_*`);
384 experts / top-6 decode slot math is trivially satisfied
(`min(1*6, 384) = 6 <= n_slots`); `-ncmoe` puts exactly these experts in CPU
buffers (`common/fit.cpp:607-612`, M3-PLAN `:71-73`). **But four gaps:**
1. **Shared experts (`ffn_*_chexps`) are NEVER cached** - `layer_experts`
   lists routed tensors only (`:356-367`) even though `-ncmoe`'s regex covers
   `_(ch|)exps` (`common/common.h:1310-1312`). Residual paging ≈ 33 layers ×
   ~10.8 MiB ≈ **356 MiB/token** (~60-70 ms at NVMe speed) unless M6 extends
   coverage.
2. **Engram `per_layer_token_embd.weight` (126 GB, non-blk)** is not an
   expert tensor → never cached; its per-token access pattern is unmeasured
   (risk: it may set a paging floor M6 cannot remove - inc-0 measures).
3. **IQ2_XXS device matmul on CUDA sm_75 + Metal is unverified** - cached
   experts compute on the bank's GPU (`set_matmul_backend`); kernel support
   for IQ2_XXS `mul_mat_id` on Turing/Metal must be proven (inc-0).
4. **Budget-share trap**: with `-ts 1,5`, CUDA0's ~1/6 share of a modest
   budget can fall below the 384-slot group minimum → that group silently
   uncached (`:1399-1406`, M3-PLAN). Host-RAM banks (M6) sidestep this.

### 1.7 Eviction policy + direct-I/O reader

- **Eviction = ClassCRF (frequency-weighted, decayed), NOT pure LRU**: 8
  frequency classes, CRF = uses decayed with a **128-token half-life**,
  class = `floor(log2(CRF))`, victim = empty slot or oldest/max-age per class
  (`:53-351`, `plan()` `:250-350`; M3-PLAN `:41-43`). Scan resistance:
  prefill ubatches (<= 32 tokens) do consume slots (`:2283-2294`), but
  decay + decode re-use rebuild the hot set within ~128 tokens - acceptable;
  inc-3 validates against M2-3c hit rates.
- **Reader**: `moe_cache_reader` (`:527-850`) reads mmap'd non-host experts
  with **O_DIRECT (Linux) / `FILE_FLAG_NO_BUFFERING` (Windows) / `F_NOCACHE`
  (macOS `:602-606`)** into pinned ring slots (`n_slots = 4*n_threads` per
  device, reads run ahead, `:539`); `moe_cache_pins` page-locks mmap'd
  weights (`:852-1001`); macOS memory-pressure probe via
  `host_statistics64` (`:512`). Host-memory experts fill by plain upload from
  data (`:396`, `:1305` `host_bytes` accounting).

---

## 2. Baseline-before-code (owner question 2): FEASIBLE today, zero code

Stock `--moe-cache-mib` runs on the `-ncmoe` topology need **no engine
changes**. Three owner-run commands (Mac oMLX-stopped window; M2-3b OS-I/O
telemetry ON for page-fault deltas; **never** with
`BEAST_EXPERT_TRACE_READBACK`):

**B0 - prove inertness on the winner topology** (expected: no cache build
log, TG unchanged ~2.16, "no layer has all of its experts in CPU memory"
warning `:1314`):
```
llama-completion -m <shard1> --rpc 192.168.50.193:50052 --device CUDA0,RPC0
  -sm layer -ts 0,1 -ngl 8 -lzm on --load-mode mmap -c 2048 -b 128 -ub 32 -t 8
  -n 32 --temp 0 -no-cnv --no-warmup --moe-cache-mib 36864 -f medium-coding.txt
```
**B1 - prove the mechanism on DeepSeek today** (GPU-bank cache; expect build
log "local model"-style bank allocation, banks split CUDA0/RPC0 by free
memory or -ts, TG vs baseline40's 1.12, page-fault/SSD-byte deltas):
```
llama-completion ... -sm layer -ts 1,5 -ngl 40 -ncmoe 40
  --moe-cache-mib 36864 --moe-cache-cpu-share 0.75 ... (same runtime args)
```
**B2 - offline policy simulation at target budgets** (no live inference;
MCT1 trace `:1668-1704` predicts hit rates for 40/64 GB against M2-3c's
86.4%/96.5%):
```
LLAMA_MOE_CACHE_TRACE=1 llama-completion ... -ngl 40 -ncmoe 40 --moe-cache-mib 40960 ...
```
**B1/B2 prove**: cache builds on DeepSeek V4.1 Flash; IQ2_XXS scales +
naming work; device matmul support (CUDA sm_75 / Metal); real hit-rate vs
prediction; SSD-byte/page-fault reduction; shared-expert residual (gap 1).
**They do NOT prove**: any win on the M4 winner topology (cache is inert
there - that is exactly what M6's host-RAM path must unlock).

---

## 3. M6 architecture - host-RAM hot-expert cache (mechanism + policy + telemetry)

**Thesis**: keep the M4 winner topology (pure 2-stage, 6 splits/tok) and add
a **host-RAM bank tier** for the CPU-executed layers 0-32: hot experts live
in Windows DDR5 (~32-48 GB free), filled from NVMe on miss, computed on CPU
from RAM at DDR5 bandwidth - no topology change, no bounces, no VRAM pressure.

### 3.1 Design

- **Host groups**: extend the group model so a layer whose `dev_layer` is CPU
  can form a group with banks allocated on a **host buffer** (the
  `host_part` scratch pattern `:633-643` already allocates host buffers -
  reuse the mechanism, not the compute role). GPU groups keep today's
  behavior; host groups are additive.
- **Budget flag without touching `llama.h`** (frozen): new env
  `LLAMA_MOE_CACHE_HOST_MIB` (mirrors the existing `LLAMA_MOE_CACHE_*` env
  family `:1385-1386`/`:1631`); `--moe-cache-mib` keeps its public GPU
  semantics (`llama.h:410-411` untouched). Host banks activate when the env
  is set and host-group-eligible layers exist.
- **Fill path**: mmap'd experts → existing `moe_cache_reader` direct-I/O ring
  (`FILE_FLAG_NO_BUFFERING`/`F_NOCACHE`, toggle env already exists) or host
  upload path (`:396`, `:1305`); Windows page-cache pollution avoided by
  NO_BUFFERING (measured in inc-2/3).
- **Compute path**: expert matmuls stay on the CPU backend reading bank views
  (`get_experts`/`get_scales` swap-in points M3-PLAN `:82-84`); NO
  `set_matmul_backend` pinning for host groups (nothing to pin - same device).
- **Policy**: ClassCRF eviction reused verbatim; `cpu_share` is a no-op for
  host groups (miss compute == the layer's own CPU). Slot math for DeepSeek:
  ~10.8 MiB/expert (4151 MiB / 384) → a 40 GB tier ≈ 3,800 slots vs 33×384 =
  12,672 candidates - CRF/LRU manages; decode lookup trivially in-budget.
- **Shared experts (gap 1)**: extend `layer_experts` (`:356-367`) + the
  group layout to include `ffn_*_chexps` (routed+shared in one slot geometry;
  `-ncmoe`'s regex already places them in CPU buffers). ~356 MiB/token of
  residual paging removed - inc-2 scope, small and testable.
- **Engram (gap 2)**: OUT of M6 mechanism (not expert tensors). inc-0/3
  measure its per-token access pattern; if it dominates the residual floor,
  it becomes a separate milestone item (lookup-table caching), documented
  here so the floor is not misattributed.

### 3.2 Telemetry (M6 inc-1; observation-only, no `cb_eval`)

Native counters in `llama-moe-cache` (atomics, flushed with the BEAST
telemetry family): per-group and per-run `hits`, `misses`, `evictions`,
`fill_bytes`, `ssd_read_bytes` (reader path), `host_fill_bytes`, split by
phase (prefill/decode via the existing phase hooks). Emitted as
`moe_cache_summary` / `moe_cache_layer` records into
`<LLAMA_BEAST_TELEMETRY>`-adjacent JSONL; `beast-check` gains a `cache`
report: hit rate vs the M2-3c prediction band, SSD bytes/token, eviction
rate, phase split. Coexists with readback (never both enabled in a timed
run - documented, but no silent interaction).

### 3.3 Constraints (standing)

`ggml-cuda.dll` frozen (no CUDA source changes; host path is CPU/host code);
`llama.h` untouched (env-flag design above); all C++ macOS arm64 portable
(host buffers + reader `F_NOCACHE` path already exist; no Windows-only APIs
without `#ifdef`); M2/M3/M4 regression suites stay green; reference
`llama.cpp` untouched.

---

## 4. M7 scope (designed here, planned in detail after M6 inc-3)

- **Prefetch**: CRF frequency tables already rank experts per layer; prefetch
  the top-frequency cold-slot experts of layer L+1 while layer L computes.
  Hook: `copy()`'s coalesced fill loop (`:2514-2547`, M3-PLAN `:84-86`) +
  the reader's run-ahead ring (`:539`). Router output is data-dependent -
  frequency-based speculation only, no routing prediction.
- **Overlap**: double-buffered slot fills (NVMe→RAM bank || CPU compute);
  the reader ring already reads ahead - extend to per-slot events and a
  fill-ahead watermark.
- **Multi-node coordination - honest assessment**: per-token remote expert
  fetch is dead on arrival (10.8 MiB @ ~110 MB/s ≈ 98 ms/expert vs ~0.2 ms
  DDR5 - HARDWARE.md §4 rule: "cross-node expert traffic must be near-zero
  during decode"). Mac Metal (38 GiB free, RPC device = GPU type
  `ggml-rpc.cpp:3314-3316`) remains viable only as an **async capacity
  tier** (prefill-gap or idle-window pre-warm of the hot set over RPC,
  consumed by later bursts) - measurement-gated experiment, LOW expected
  decode value, documented so it is not built blind.

---

## 5. Increments (compile-verified, bounded, commit + STOP between)

- **inc 0 - zero-code baseline (owner-run)**: B0/B1/B2 (§2). Decisions
  fed back: host-tier sizing, chexps necessity, engram floor, IQ2_XXS device
  matmul viability (affects only the GPU-bank variant, not the host path).
- **inc 1 - cache-native telemetry** (native counters + JSONL records +
  `beast-check cache` report). Observation-only; no behavior change.
  Gates: cargo test, clippy/fmt, M2-0 15/15, M2-1 24/24, M3 loopback 4/4.
- **inc 2 - host-RAM bank path** (env-flagged, default off; shared-expert
  coverage; unit coverage extending `tests/test-moe-cache-ops.cpp`).
  Gates: all M2/M3/M4 regressions; ggml-cuda frozen; llama.h diff empty.
- **inc 3 - policy + live validation (owner-run)**: DeepSeek winner topology
  + `LLAMA_MOE_CACHE_HOST_MIB` ∈ {40960, 65536}; hit rate vs M2-3c band,
  TG/page-fault/SSD-bytes vs 2.16 baseline; decay/eviction tuning.
- **inc 4+ - M7** (prefetch/overlap; multi-node experiment) under its own
  approval after inc-3 measurements.
- **Closeout**: `M6-COMPLETE.md`, PROGRESS.md, bundle.

## 6. Targets & projections (grounded math, hypotheses until inc-3)

Per-token routed-expert reads (winner topology, layers 0-32):
33 × 6 × ~10.8 MiB ≈ **2.14 GB/token**. The owner-verified ~90% paging share
of 462 ms/tok ≈ 416 ms ≈ 2.14 GB / 5.1 GB/s - consistent with SN850X
single-stream reality (HARDWARE.md §4) - the attribution checks out.

| Config | SSD reads/tok (M2-3c hit) | SSD ms @5-6 GB/s | RAM-bank ms @55-65 GB/s | Predicted ms/tok | Predicted TG |
|---|---|---|---|---|---|
| today (0 GB) | ~2.14 GB + 0.36 GB shared | ~416 | 0 | ~462 (measured) | 2.16 (measured) |
| +40 GB host tier | ~0.29 GB | ~55 | ~30 (overlap-able) | ~120-180 | **~4-8** |
| +64 GB host tier | ~0.075 GB | ~15 | ~30 | ~100-160 | **~5-8** |
| +64 GB & chexps cached | ~0.075 GB | ~15 | ~32 | ~100-150 | **~5-8.5** |

Floor caveats: CPU attention/compute residual (~46 ms implied), engram
access pattern (unmeasured - could dominate), Windows page-cache interaction.
Splits/bounces stay at the M4 winner values (6/tok) - the cache is
topology-invisible. **Target statement: decode TG 2.16 → 4-8 band; SSD
bytes/token -85% or better; hit rate within ±10 pts of M2-3c; all M4 gains
preserved.**

## 7. Open questions / risks (for architect review)

1. Engram (`per_layer_token_embd.weight`, 126 GB) per-token access pattern -
   unmeasured; if random-read dominated, it caps M6's win (inc-0 measures).
2. IQ2_XXS `mul_mat_id` support on CUDA sm_75 / Metal (only matters for the
   GPU-bank variant B1; the host path computes on CPU - unaffected).
3. Host-tier budget vs Windows RAM headroom (38.8 GiB free measured at M1;
   OS + page cache + KV must coexist; env flag keeps it owner-controlled).
4. `LLAMA_MOE_CACHE_HOST_MIB` env-flag vs a future `llama.h` param when the
   freeze lifts (tracked, not done now).
5. Whether B1's GPU-bank numbers on DeepSeek change M6 sizing (they inform,
   but the host path is the primary bet for the winner topology).
6. Multi-node (M7) expected value is LOW for decode by network math - kept
   as a gated experiment, not a commitment.

## 8. Out of scope

Speculative decoding + serving (M5), ggml-cuda kernels, `llama.h` changes,
engram-table caching (possible future milestone), engram/MoE placement
changes (M4 winner topology is frozen as the M6 baseline), Mac-side expert
compute services.