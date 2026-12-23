# M4 Implementation Plan - Graph-Split Convergence & RPC Hop Elimination

**Status: PLAN ONLY - awaiting architect review. No engine code written.**
Scope of this document: read-only audit (exact file:line citations) + the
proposed M4 architecture, increments and gates. `beast-engine` and the pinned
reference `llama.cpp` remain untouched until increments are approved.

> **LIVE CORRECTION (2026-12-18, post-sweep):** the `-ot`-based stage recipe
> (§1.5/§3) was INVALIDATED by the live Win↔Mac sweep: RPC0 is not registered
> at `-ot` parse time, and `-ot` moves weight tensors only — never
> `layer_dev`/KV (live failure: 472 splits/tok, TG 0.57). The live-verified
> winner is pure 2-stage boundary placement `-ngl 8 --device CUDA0,RPC0 -sm
> layer -ts 0,1` (TG 2.16 tok/s, 6 splits/tok). `beast-check plan` v2 emits
> this as `stage_boundary_recipe` (primary); its `-ot` output is
> informational-only (`ot_live_status`). M4 status: **COMPLETE** — full
> archive in `M4-COMPLETE.md`.

Upstream pin: `77d428cd108ce44220489bd8539ee296d18db498`. Beast fork
`C:\Beast\beast-engine` branch `beast-m3` head `10141c020` (M3 inc 1-5,
CLOSED on Windows and macOS/Metal). Runtime `C:\Beast\runtime` branch
`master`.

---

## Context - why M4 (from the accepted M2 telemetry + closed M3)

M2 §2b (Windows CUDA0 + Mac RPC0, distributed DeepSeek V4.1 Flash 1214B
UD-IQ2_XXS) established the #1 **non-SSD** bottleneck
(`docs/milestones/M2-COMPLETE.md:38-55`):

- **83 splits/token**, including **32× `RPC0 ↔ CPU` 4-node bounces** per token.
- **RPC RTT 7.86 s = 60% of the run** (528 `GRAPH_COMPUTE`, 1,040 `GET_TENSOR`).
- `-ncmoe 35` (5 layers' routed experts GPU-resident on Mac Metal) was the best
  M2 config: **+52% PP / +34% TG** vs `-ncmoe 40` — early proof that
  co-locating experts with their compute wins.

M3 (closed) removed the *load-cost* of placement: workers read their tensors
from local GGUF shards (`LOAD_TENSOR`, verified loopback 4/4 + real Mac Metal
build). Per `docs/milestones/M3-PLAN.md:175-195`: **"M3's manifest is the
mechanism; M4/M5 supply the policy (choose T per worker to minimize
cross-device edges)."** M4 is that policy milestone.

M3 increment-5 also added the partial-write guard (`rpc_try_local_load`
refuses `offset != 0` divert; `ggml-rpc.cpp:1158-1175`) and the protocol
loopback harness (`tests/test-beast-m3-loopback.cpp`), so placement changes in
M4 can be regression-tested at the protocol level.

---

## 1. Audit - §2b split & RTT anatomy (exact causes)

### 1.1 Topology & placement mechanics (all citations verified in-tree)

- Devices: `--device CUDA0,RPC0` (Windows RTX 2070 8 GB + Mac M4 Pro 48 GB
  unified over 1 Gbps Ethernet). `-ts 1,5` + `-ngl 40` on the 40-layer model:
  `i_gpu_start` + `upper_bound` split assigns **layer 0 → CPU, layers 1-7 →
  CUDA0, layers 8-39 + output → RPC0 (Mac)**
  (`src/llama-model.cpp:1964-1976`; input layer always CPU `:1978-1980`;
  device order per `llama.cpp:180-184` as recorded in the Phase-D config notes).
- `-ncmoe N` is **not** a placement engine — it appends per-layer CPU buffer
  overrides: `llm_add_n_cpu_ffn_overrides` pushes
  `blk.<i>\.ffn_(up|down|gate|gate_up)_(ch|)exps → ggml_backend_cpu_buffer_type()`
  for i in 0..N-1 (`common/common.h:1310-1329`; arg wiring
  `common/arg.cpp:2784-2792`).
- `-ot <regex>=<buft>` resolves buffer-type names against every device's
  default buffer type (`common/arg.cpp:229-261`) — `RPC0`, `CUDA0`, `CPU` are
  all valid targets.
- **Override precedence is first-match-wins**: the loader iterates the
  override vector in order, `regex_search`es the tensor name, applies the buft
  and `break`s (`src/llama-model-loader.cpp:1425-1451`). CLI order = vector
  order, so an `-ot` arm placed BEFORE `-ncmoe` on the command line overrides
  it. **Consequence: contiguous stage placement is expressible as pure
  configuration — no engine code and no `llama.h` change is required for the
  placement itself.**
- Capacity reality (`HARDWARE.md:14,42,64-84`): model ≈ 279.9 GB / 40 layers
  (≈ 4 GB/layer non-engram; Engram tables at layers 1 & 14 dominate shard 6
  at 125.9 GB); Mac 48 GB unified shared with oMLX (~26 GB free measured while
  oMLX resident, Phase-D gate probe); Windows 64 GB RAM + 8 GB VRAM; network
  1 Gbps ≈ 110 MB/s practical. Layers 8-39 are *assigned* to RPC0 by `-ts`,
  but Mac cannot hold 32 full layers — that is exactly why `-ncmoe` pushes
  their experts to Windows CPU, creating the bounces.

### 1.2 Why 83 splits/token

Splits form at every backend transition in the per-token graph
(`ggml/src/ggml-backend.cpp:1778-1846`, pass 5: a new split starts whenever a
node's backend differs from the current split's, plus a weights-buffer rule at
`:1815-1826`; cross-backend inputs get duplicated copy tensors at
`:1849-1910`). Node backends follow the weight placement (pass 1-4,
`:1557-1776`; CPU is lowest priority, `:1596-1611`).

With `-ngl 40 -ncmoe 40` the per-layer node sequence alternates devices:

- **Layers 8-39 (32 layers)**: attention nodes on RPC0 (Mac) → routed/shared
  expert nodes on CPU (Windows) → back to RPC0 for the next attention. Each
  layer contributes ≈ 2 device transitions → ≈ 2 splits, and each transition
  boundary appears in the sched capture as the observed **4-node
  `RPC0 ↔ CPU` bounce pattern** (compute node + input-copy node on each side).
  32 × 2 ≈ 64.
- **Layers 1-7 (7 layers)**: attention on CUDA0, experts on CPU → ≈ 2 local
  (PCIe) transitions each ≈ 14 splits.
- Layer 0 (CPU), the CUDA0↔RPC0 seam (layers 7→8), the output layer boundary
  and prefill/decode graph differences make up the remainder → **≈ 83
  splits/token** (archived: `M2-COMPLETE.md:41`).

`-ncmoe 35` removes 5 of the 32 Mac-bouncing layers (35-39 fully Mac-local),
which is why it won +52% PP — but **27 RPC0↔CPU bounces remain**.

### 1.3 Why 528 `GRAPH_COMPUTE` and 1,040 `GET_TENSOR`

- **GRAPH_COMPUTE**: the RPC dispatcher caches graphs per (device, uid); a
  repeat of a known uid is the cheap **async** `GRAPH_RECOMPUTE`, a first-time
  uid pays the full serialized `GRAPH_COMPUTE`
  (`ggml-rpc.cpp:1552-1578`, esp. `:1561-1576`). With ~83 split segments per
  token and distinct graphs per (split, batch-shape), first-sight submissions
  across prefill chunks + decode account for the archived 528; steady-state
  decode tokens ride `GRAPH_RECOMPUTE`. (Raw §2b jsonl captures were NOT
  archived in the runtime repo — verified by search; the numbers live in
  `M2-COMPLETE.md:38-46`. M4 inc 1 re-captures to attribute exactly.)
- **GET_TENSOR**: every device→host activation transfer is a synchronous
  GET_TENSOR RPC. The copy ladder (`ggml-backend.cpp:849-870`): host-src →
  `tensor_set`; **host-dst → `tensor_get` (GET_TENSOR when src is an RPC
  buffer)**; device→device → `buffer_copy_tensor` → RPC `cpy_tensor`, which
  only handles same-server RPC→RPC and otherwise returns false
  (`ggml-rpc.cpp:1298-1316`) falling back to a malloc+GET+SET host staging
  copy (`ggml-backend.cpp:860-868`). So each Mac→CPU bounce = 1 GET_TENSOR
  (activation down to Windows host), and each CPU→Mac bounce = 1 SET_TENSOR
  (up to Metal). Plus the per-token logits readback (output layer on RPC0).
  32 bounces × 2 directions ≈ 64 transfers/token ≈ the archived 1,040
  GET_TENSOR order across the run (exact split attributed in inc 1).

### 1.4 Per-split RPC overhead trace (what one split boundary costs)

Per split, `ggml_backend_sched_compute_splits`
(`ggml-backend.cpp:2404-2474`) does, in order:

1. **Previous-backend sync** when the backend changed and the split has no
   inputs (`:2417-2423`) — for RPC this waits out queued async work
   (a full round-trip per boundary).
2. **Input copies** (`:2428-2446`) — cross-device activations via the
   GET/SET ladder above; each is a synchronous RPC round-trip plus payload
   over 1 Gbps (`ggml_backend_tensor_set` sync path `ggml-rpc.cpp:1215-1242`;
   async variants exist at `:1467-1498` but the sched copy path uses sync).
3. **One `graph_compute_async` per split** (`:2449`) — RPC: GRAPH_COMPUTE /
   GRAPH_RECOMPUTE (`ggml-rpc.cpp:1552-1578`).

Server side, **every handler calls `sync_all_backends()` first** (15 call
sites, `ggml-rpc.cpp:2158…3073`, impl `:2725`) — a Mac-side full-backend sync
before each op; small individually, but paid per transfer.

Already-cooperative machinery M4 should reuse, not reinvent:

- uid graph cache + async GRAPH_RECOMPUTE (`ggml-rpc.cpp:1561-1564`);
- persistent tensor hash cache / SET_TENSOR_HASH (opt-in via server
  `cache_dir`; `ggml-rpc.cpp:1189-1213`) — skips re-uploads, not RTT;
- **M3 LOAD_TENSOR** worker-local weight loads with the inc-5 `offset==0`
  guard — makes *placing* weights on either machine cheap at load time;
- sched prefetch events (`ggml-backend.cpp:2400,2440`) — the hook a seam
  pipeline would drive.

**Coalescing/pipelining wins that matter once bounces collapse**: with a
single stage seam, per-token cross-node payload is one activation
(5120 dims × 2-4 B ≈ 10-20 KB) + logits — sub-millisecond on 1 Gbps. The
remaining wins are (a) prefill seam chunks (`-b 128` → 1.3-2.6 MB/chunk ≈
12-24 ms) — overlap via the existing prefetch/async-set paths; (b) the
per-handler `sync_all_backends()` micro-cost. Both are measured-before-built
items (inc 2 → inc 3), not assumptions.

### 1.5 Contiguous full-layer stage placement - evaluation

**Proposal**: put N *complete* layers (attention + ALL experts + shared) on
Mac `MTL0` as one contiguous top-stage (with the output layer, already RPC0 by
`-ts`), and the remaining layers on Windows (CUDA0 where VRAM fits, else CPU;
experts on Windows CPU/RAM/NVMe). Implemented today as **pure config**:
`-ot "blk\.(3[5-9])\."=RPC0,...` placed before a smaller `-ncmoe M` (or no
`-ncmoe` at all for the staged layers), exploiting first-match-wins
(`llama-model-loader.cpp:1427-1451`).

Capacity math (HARDWARE.md + Phase-D gate probe):

- Non-engram layer ≈ 4 GB (experts dominate; attn ≈ 185 MiB/layer from the
  5,808 MiB RPC0 attn-only probe). Engram layers 1 & 14 are huge → **stages
  must be top-layer stages**; layers 1/14 stay on Windows.
- Mac free ≈ 26 GB with oMLX resident, ≈ 44 GB with oMLX stopped
  (owner-managed window). Minus the staged layers' attention (already there):
  **N ≈ 5 full layers with oMLX resident, N ≈ 8-10 with oMLX stopped**
  (benchmarks should run oMLX-stopped; M3 local loading makes stage
  re-provisioning cheap).

Effect on the anatomy (arithmetic from §1.2-1.3, to be confirmed by inc-2
measurement):

| Metric | `-ngl 40 -ncmoe 40` | `-ncmoe 35` (best M2) | Contiguous stage (N=5, oMLX resident) |
|---|---|---|---|
| RPC0↔CPU bounces/token | 32 | 27 | **0** |
| RPC data transfers/token | ~64 + logits | ~54 + logits | **~1-2 + logits** |
| Splits/token | ~83 | (not captured - inc 1) | **~2-4** (Win-internal CUDA0↔CPU splits may remain; Mac stage = 1 split incl. output) |
| RTT share of wall | 60% (7.86 s) | reduced | **target < 10%** |

**Honest trade-off (must be measured, not assumed)**: the stage moves the
attention of the de-staged layers (e.g. 8-34) from Metal to Windows CPU —
slower per-FLOP, but attention is bandwidth-bound (~5 GB/token reads for 27
layers ≈ 0.1 s at 55-65 GB/s DDR5) versus the measured ~0.39 s/token of RPC
RTT it eliminates. Net direction is strongly positive; magnitude is inc-2's
job. If Windows CPU attention dominates, the fallback policy is a *mixed*
stage (Mac keeps a larger attn share with fewer expert-bouncing layers), which
the same `-ot`/`-ncmoe` knob space expresses.

**RAM-resident MoE vehicles** (e.g. Mistral 5 Nano 95B class): with no SSD
paging confound, these isolate the split/RTT win cleanly — the primary
measurement vehicle for inc-2, with DeepSeek as the hard case where M4
removes the RTT term but §2a-class SSD expert paging remains (M6/M7's job).

---

## 2. Roadmap alignment & scope

- `ROADMAP.md` currently frames **M4 = speculative decoding + serving polish**
  and **M5+ = performance hardening**. But `M2-COMPLETE.md:85-86` ("83
  splits/token + 32× bounces → placement/residency work (**M4/M5**)") and
  `M3-PLAN.md:175-195` ("M4/M5 supply the policy") already pre-frame M4 as the
  placement-policy milestone. This document adopts that framing:
  **M4 = graph-split convergence & RPC hop elimination** (the verified 60%
  wall-time term); speculative decoding + serving polish defer to M5+ per the
  existing ROADMAP bucket. `ROADMAP.md` is deliberately NOT edited here
  (scope: M4-PLAN.md + PROGRESS.md only) — the reframe needs architect
  ratification.
- **M6/M7 setup** (unchanged from `M3-PLAN.md:78-88,281-282`): hot-expert
  *cache* policy builds on the audited `src/llama-moe-cache.cpp` hooks
  (`get_experts`/`get_scales`, compute-buffer borrowing). M4 deliberately
  leaves `llama-moe-cache.cpp` untouched; the existing `--moe-cache-mib` /
  `--moe-cache-cpu-share` args (`common/arg.cpp:2793-2813`) stay as-is. M4's
  stage seams and placement telemetry are exactly what M6/M7 will layer
  cache-policy on top of.

---

## 3. Proposed M4 architecture (policy, not machinery)

1. **Placement policy = configuration arms** generated by `beast-check` from
   an explicit capacity model (per-node free RAM/VRAM, per-layer sizes from
   GGUF headers, engram-layer avoidance), emitted as `-ot`/`-ncmoe`/`-ts`
   command lines through the existing `gen-run-config` typed patching.
   Engine-side placement code: **none required** (first-match-wins `-ot`).
2. **Measurement**: existing M2-2 sched telemetry (per-split device + node
   range, `ggml/src/ggml-beast-sched-telemetry.cpp:90-149`) + M2-1 RPC
   telemetry (per-command counts incl. LOAD_TENSOR/GET_TENSOR/SET_TENSOR) +
   M3 counters. New `beast-check` **anatomy report** (Rust-only): splits/token,
   bounces/token (RPC0↔CPU boundary count from the split device sequence),
   transfers/token, RTT/token, per-arm deltas.
3. **Seam pipelining (conditional, inc 3)**: only if inc-2 shows the seam
   (prefill chunk transfers, per-handler `sync_all_backends()`) materially
   costs: drive the existing sched prefetch hooks (`ggml-backend.cpp:2400,
   2440`) + RPC async set path (`ggml-rpc.cpp:1467-1498`). No new protocol
   ops unless measurement forces it (then: appended after LOAD_TENSOR=25,
   minor-version bump, old-worker compatible — M3 discipline).
4. **Out of scope**: hot-expert cache policy (M6/M7), speculative decoding,
   serving polish, ggml-cuda kernels, `llama.h` changes, `llama-moe-cache.cpp`
   edits.

---

## 4. Increments (compile-verified, bounded, commit + STOP between)

Standing constraints for every increment: `ggml-cuda.dll` stays frozen
(timestamp+hash), no `llama.h`/ggml include edits, macOS arm64 portable,
M2-0 (15/15) + M2-1 (24/24) + M3 loopback (4/4) + `cargo test -p beast-check`
(160+) stay green, reference `llama.cpp` untouched.

- **inc 1 - warning cleanup + measurement baseline** (native tiny + Rust):
  - AppleClang cleanup in `ggml-rpc.cpp`: **:1097** (`beast_manifest()`
    function-local `static unordered_map` — exit-time-destructor class
    warning; fix: intentionally-leaked heap static) and **:1182** (partial
    aggregate-init of `rpc_msg_load_tensor_req` — missing-field-initializers
    class warning; fix: explicit full brace-init incl. `sha256`).
  - `beast-check` anatomy report (Rust-only): parse sched+rpc jsonl →
    splits/token, bounces/token, transfers/token, RTT/token; fixture tests
    from the M2-2/M2-1 record shapes.
  - Re-capture §2b baselines (`-ncmoe 40` AND `-ncmoe 35` — the latter's
    split count was never captured) to replace the un-archived raw numbers;
    archive captures under `tools/beast-check/results/`.
  - Gates: Win + Mac builds clean (zero new warnings), cargo tests green,
    M3 loopback 4/4 (guard/harness untouched behaviorally).
- **inc 2 - placement sweep (config-only, no engine code)**: matrix arms via
  `gen-run-config`: `-ncmoe ∈ {25,30,35}`, `-ot` stage arms (N=3/5/8, oMLX
  stopped window — owner-approved), `-ts` variants; vehicles: RAM-resident
  MoE (Mistral 5 Nano 95B class) first (clean signal), then DeepSeek.
  Measure anatomy + PP/TG + output coherence; pick the policy; write
  `docs/milestones/M4-SWEEP-RESULTS.md`.
  - Gates: owner approval for Mac/oMLX windows; no repo-code changes
    (results + configs only).
- **inc 3 - seam pipelining (CONDITIONAL on inc-2 evidence)**: only if the
  seam/prefill cost is material: sched prefetch + RPC async-copy work in
  `ggml-backend.cpp`/`ggml-rpc.cpp` (no protocol change unless forced; if
  forced, M3 discipline: appended op, minor bump, old-worker compatible).
  - Gates: M3 loopback extended with a seam-transfer scenario if the async
    path changes; full regression.
- **inc 4 - close-out**: full regression suite, `docs/milestones/M4-COMPLETE.md`
  (verified before/after anatomy + wall-time table), PROGRESS.md, bundle
  regeneration (`77d428cd1..beast-m4` or `..beast-m3` per final branch
  decision) + verify.

---

## 5. Validation gates & targets (DeepSeek V4.1 Flash + RAM-resident MoE)

| Metric | Baseline (§2b, archived) | M4 target |
|---|---|---|
| RPC0↔CPU bounces/token | 32 (`-ncmoe 40`) / 27 (`-ncmoe 35`) | **0** in the chosen stage arm |
| Splits/token | ~83 | **≤ 6** (Win-internal only) |
| RPC data transfers/token | ~64 + logits | **≤ 3** + logits |
| RPC RTT share of wall | 60% (7.86 s) | **< 10%** |
| TG (DeepSeek) | 2.08 tok/s (`-ncmoe 35` best) | **≥ 2.08**, stretch ≥ 2.5; stage arm REJECTED if it regresses below the incumbent (policy fallback documented) |
| PP (DeepSeek) | 2.31 tok/s | ≥ 2.31 |
| RAM-resident MoE (95B class) | bounce-heavy baseline (inc-2) | splits/token ≤ 4; TG improvement measured without SSD confound |

Regression gates (every increment): M2-0 fixture 15/15, M2-1 loopback 24/24,
M3 protocol loopback 4/4, `cargo test -p beast-check` all green,
`clippy -D warnings` + `fmt --check` clean, ggml-cuda.dll frozen,
llama.h untouched, clean trees + no stray processes.

---

## 6. Open questions / risks (for architect review)

1. **Mac shard availability**: M3 worker-local loading needs the GGUF shards
   present on the Mac's `--model-dir` (external NVMe `/Volumes/Work`). Are all
   6 DeepSeek shards (or at least the staged layers' shards) copied there?
   Deployment prerequisite for stage arms on DeepSeek; inc-2 verifies.
2. **oMLX coexistence**: Mac RAM contention (~26 GB free resident vs ~44 GB
   stopped). Benchmarks need owner-approved oMLX-stopped windows (AGENTS.md:
   never interrupt oMLX).
3. **Windows CPU attention throughput**: 7800X3D + DDR5 (~55-65 GB/s) for the
   de-staged layers' attention + the surviving §2a-class SSD expert paging —
   the new bottleneck after M4. Expected; M6/M7 (hot-expert cache, Physics
   Gate STRONG GO) is the follow-on. Inc-2 measures the real number.
4. **Engram layers 1 & 14** (shard-6-dominated, ~126 GB): must never land in
   a Mac stage; the capacity model in inc-1/2 encodes this.
5. **§2b raw captures were not archived** (verified): inc-1 re-capture is the
   baseline of record; the archived `M2-COMPLETE.md` numbers stand until then.
6. **ROADMAP reframe** (M4 spec-decode → M5+, M4 = split convergence) needs
   architect ratification; ROADMAP.md untouched in this increment.

---

## 7. Out of scope (preview, NOT designed here)

- M6/M7: hot-expert cache policy on the audited `llama-moe-cache.cpp` hooks
  (40-64 GB cache → 85-100% simulated hit rates, `M2-COMPLETE.md:57-69`).
- Speculative decoding + serving polish (ROADMAP's original M4).
- Prefill chunk overlap porting, predictor-driven prefetch (ROADMAP M5+).
- Any ggml-cuda kernel work; any `llama.h` public-API change.