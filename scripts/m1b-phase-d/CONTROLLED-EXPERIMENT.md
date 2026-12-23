# M1B Phase D — Controlled Resident-Expert Experiment (DESIGN, not executed)

Status: design only. Execution requires owner approval. No correctness claim
is made for either arm. Candidate selection (2026-12-17, owner authorization
"Phase D Decision and M2 Authorization") used the pinned engine's standalone
allocation-free estimator `llama-fit-params` (`tools/fit-params`, built at
`77d428cd1`); NO weights were loaded and NO inference was run for the
estimates below.

## 1. Question and hypotheses (all labeled)

Question: does keeping a small, contiguous set of routed-expert layers
resident on the Mac (Metal) instead of the Windows CPU change throughput,
and does the current distributed configuration behave as assumed?

- H1 (HYPOTHESIS, unmeasured): Mac-resident expert weights for a few layers
  remove CPU expert matmuls from the critical path and raise TG.
- H2 (HYPOTHESIS, unmeasured): cross-device fused-op assignment (HC pre/post)
  and graph splits (152 PP / 74 TG observed in experiment B) add per-token
  overhead. **Not asserted**: whether split counts stay identical between
  arms, or what they cost — M2 measures.
- H3 (HYPOTHESIS, unmeasured): the RPC staging path (no host pinning on RPC
  buffers, ggml-rpc.cpp:2992-2993) dominates remote-layer cost.
- The single-activation-boundary transfer model does NOT describe this
  architecture; no cost model assumes it.

## 2. Arms (differ ONLY in CPU MoE placement)

Configs: `tools/beast-check/configs/phase-d/arm1-all-experts-windows.json`
and `arm2-mac-resident-5layers.json`. Identical in EVERYTHING except
`-ncmoe`:

| Parameter | Arm 1 | Arm 2 |
|---|---|---|
| `-ncmoe` | **40** (all routed experts CPU) | **35** (experts of zero-based layers 35–39 on RPC0/Metal) |
| everything else | identical | identical |

Identical settings (both arms): model UD-IQ2_XXS 6-shard manifest;
`--rpc 192.168.50.193:50052`; `--device CUDA0,RPC0`; `-sm layer`;
**`-ts 1,5`** (selected candidate, §4); `-ngl 40`; `-lzm on`;
`--load-mode mmap`; `-c 2048`; `-b 128`; `-ub 32`; `-t 8`; `-n 32`;
`--temp 0` (greedy); seed default; warmup off; speculative state off;
prompt bytes EXACTLY `tools/beast-check/prompts/short-coding.txt` (the
227-token Experiment A prompt that produced coherent output); controlled
bench workload `-p 512 -n 64 -r 3` via llama-bench.

Batch/microbatch were NOT reduced: `-b 128 -ub 32` is the configuration
with measured compute evidence (experiment B), and the selected candidate
passes the gate at that setting (owner approved reduction "for preparation"
only if necessary — it was not necessary).

## 3. Exact placement derivation (from pinned source `77d428cd`)

Model n_layer = 40 (zero-based 0–39; `print_info: n_layer = 40` in the
experiment B log):

1. **Device order.** Explicit `--device` is respected: `mparams.devices` ←
   `params.devices` (common.cpp `common_model_params_to_llama`;
   `src/llama.cpp:180-184`). The RPC-front rule (`src/llama.cpp:275-276`)
   applies ONLY to default selection. ⇒ devices = [CUDA0, RPC0].
2. **Tail-anchored offload.** `i_gpu_start = max(n_layer_all + 1 -
   n_gpu_layers, 0)` = 1 (`src/llama-model.cpp:1962`); layer 0 always CPU.
3. **Per-layer assignment.** `upper_bound(cumulative ts splits,
   (il - i_gpu_start)/act_gpu_layers)` (`src/llama-model.cpp:1969-1971`).
   At `-ts 1,5`: splits = [1/6, 1] ⇒ **CUDA0 layers 1–7**, **RPC0 layers
   8–39 + output layer**. Cross-check method: experiment B's
   `resolve_fused_ops` warning (layer 21 → RPC0) validated the same formula
   at ts 1,1.
4. **`-ncmoe N`.** Per-layer CPU overrides for zero-based layers 0…N−1
   (`common/common.h:1314-1329`; `common/arg.cpp:2783-2791`). ⇒ Arm 2
   GPU-resident routed experts = layers **35–39** (5 layers) on RPC0/Metal;
   they remain on RPC0 under every candidate split (all ≥ 8).

## 4. Candidate evaluation via the pinned engine's allocation-free estimator

Mechanism (verified in pinned source, no invented flags):
`tools/fit-params/llama-fit-params` with `--fit-print on` calls
`common_fit_print` → `common_get_device_memory_data_impl`, which loads the
model with `no_alloc = true` + `LLAMA_LOAD_MODE_NONE`
(`common/fit.cpp:69-71`) and prints per-device `model / context / compute`
MiB from `llama_get_memory_breakdown`. Binary:
`build-beast-cu135-fixed\bin\Release\llama-fit-params.exe` (version string
confirms commit `77d428cd1`). `--device`, `-ts`, `-ngl`, `-ncmoe` all flow
into the fit params (common.cpp/common.h).

CUDA-side estimates measured 2026-12-17 (allocation-free; RPC-side layers
emulated as CPU via documented `-ot ...=CPU` pinning, which makes the
estimate CONSERVATIVE because the output-layer family is then counted on
CUDA):

| Candidate | CUDA layers | CUDA model MiB | ctx MiB | compute MiB (fit) | Gate headroom* |
|---|---|---|---|---|---|
| baseline (no split) | 1–39 + output | 7180 | 16 | 1719 | — |
| exp-B split emulated | 1–20 | 4349 | 16 | 1664 | (actual was 6881 total) |
| 1:3 | 1–10 | 2436 | 16 | 1664 | 764 ✗ |
| 1:4 | 1–8  | 2085 | 16 | 1664 | 1115 ✓ (thin) |
| **1:5 (SELECTED)** | 1–7 | **1889** | 16 | 1664 | **1311 ✓** |

\* headroom = 8191 (total) − 1037 (existing usage, 8191−7154 measured) −
(model + context + compute) − 900 (allowance); requirement ≥ 1024.

Compute term derivation (no cross-split carry-over of the 6886 MiB
experiment-B allocation, per owner instruction):
- The fit estimator's compute is split-invariant at 1664 MiB in all
  emulations ⇒ the RPC/cross-device staging delta is measured, not assumed:
  experiment B actual CUDA compute 3038 − fit estimate 1664 = **1374 MiB
  observed delta**. Experiment A independently showed an internal
  expectation gap of 890 MiB (2772 actual vs 1882 expected).
- Projected compute for candidates = 1664 + 1374 = **3038 MiB**.
- The 900 MiB allowance covers residual variance (desktop-usage drift,
  Mac-state, allocation discrepancy beyond the observed ones).

**Selection: CUDA:RPC 1:5.** Only candidate with a robust margin (1311 ≥
1024 with 287 MiB to spare); 1:4 passes narrowly (1115) but erases its
margin under small existing-usage drift; 1:3 fails (764).

**Real-topology probe result (owner-run 2026-12-17, PASSED)**: both
allocation-free `llama-fit-params --fit-print` probes exited 0 against the
live RPC worker:

| Arm | CUDA0 model/ctx/compute MiB | RPC0 model/ctx/compute MiB |
|---|---|---|
| 1 (`-ncmoe 40`) | 1371 / 3 / 3038 | 5808 / 13 / 239 |
| 2 (`-ncmoe 35`) | 1371 / 3 / 3038 | 26564 / 13 / 239 |

Device state at probe: CUDA0 8191 total / 7154 free; RPC0 38338 total /
38338 free. CUDA conservative projected headroom:
7154 − (1371+3+3038) − 900 = **1842 MiB ≥ 1024** for BOTH arms. The
real-topology compute (3038) already includes RPC staging — the earlier
emulated 1374 MiB delta is NOT added again. The emulated CUDA weight
figure (1889) was conservative vs reality (1371): the emulation counted
the output-layer family on CUDA. Both arm configs carry the real numbers
in `projection_gate`. The 1:5 selection is CONFIRMED unchanged.

**Documented residual risk (RESOLVED by the probe)**: if RPC staging had
scaled with the number of boundary layers, projected compute could have
reached ~3862 MiB and headroom ~487 MiB. The real-topology probe measured
CUDA0 compute at 3038 MiB — identical to experiment B's observed value —
so the flat-delta assumption held for this split. The probe remains the
standing go/no-go mechanism for any FUTURE placement change.

Mac budget (1:5, conservative): RPC0 weights ≈ experiment B's 24104 MiB +
13 additional attention layers × ~178 MiB ≈ 26.4 GB, plus compute ~0.2–1.6
GB, on a 38.3 GB usable Mac ⇒ ≳ 10 GB free. Engram stays lazy/mapped
(128910 MiB mapped ≠ resident; `-lzm on`).

Rejected owner options recorded: thin-margin override REJECTED; disabling
fitting REJECTED; extensive stock sweeps REJECTED.

## 5. Probe gate — real-topology, allocation-free, BEFORE the arms

**STATUS: EXECUTED 2026-12-17 (owner) — PASSED for both arms.** Results in
§4 ("Real-topology probe result"). The gate below remains the standing
mechanism for any future placement change.

The probe connects to the Mac rpc-server (owner starts it) and asks the
pinned engine for candidate-specific per-device projections under the REAL
topology (no weight allocation, no inference, oMLX untouched):

```
powershell -NoProfile -ExecutionPolicy Bypass -File C:\Beast\runtime\scripts\m1b-phase-d\run-distributed.ps1 -Probe
```

Go/no-go rule (automatic, printed by the wrapper): for BOTH arms,
`8191 − existing(nvidia-smi at probe time) − (CUDA0 model + context +
compute from probe output) − 900 ≥ 1024`. If either arm fails → **DEFER the
comparison to M2 instrumentation** (do not run the arms; record the blocker
in the Phase D notes). Update `existing_usage_mib` in both configs if the
probe-time baseline drifted from 1037.

## 6. Diagnostics battery (correctness)

Process state, metric validity and output correctness are SEPARATE axes in
every envelope; the runner NEVER sets correctness to verified.

EOS question (experiment B immediate EOS — recorded as metrics-invalid, NOT
evidence of incorrect Metal computation):
- `--ignore-eos` / `--logit-bias <id>=-inf`: DIAGNOSTIC ONLY; coherent
  output under suppression proves neither that the original EOS was
  behavioral nor that logits are correct.
- Verified flags only: `--ignore-eos`, `--logit-bias`, `-v/--verbose`,
  `llama-tokenize`. NO logits-dump flag exists in llama-completion — do not
  invent one; logits comparison awaits M2-0 correctness diagnostics.
- Server chat with `--reasoning off` is the verified-working content path.
- Tokenizer parity: `llama-tokenize.exe` on the prompt file, both arms.

Timing contamination: completion-engine load/PP share one interval
(`src/llama-context.cpp:1161-1165`); raw values preserved, every
completion-engine measurement marked `controlled_comparison_suitable:
false`. Controlled PP/load comparisons use llama-bench only.

## 7. Owner-executable commands (in order; STOP conditions built in)

```
# 0. Mac worker (owner; do NOT stop oMLX):
#    cd /Volumes/Work/Beast/llama.cpp
#    export LLAMA_CACHE=/Volumes/Work/Beast/cache
#    caffeinate -i ./build-beast/bin/ggml-rpc-server --host 192.168.50.193 --port 50052 --device MTL0 --cache

# 1. Allocation-free real-topology probe (no inference):
powershell -NoProfile -ExecutionPolicy Bypass -File C:\Beast\runtime\scripts\m1b-phase-d\run-distributed.ps1 -Probe
#    -> if go/no-go rule fails: STOP, defer to M2 (documented blocker)

# 2. Probe pass -> monitored controlled arms (completion + llama-bench p512 n64 r3):
powershell -NoProfile -ExecutionPolicy Bypass -File C:\Beast\runtime\scripts\m1b-phase-d\run-distributed.ps1 -Arm both

# 3. Cleanup (owned, name+creation-time-verified PIDs only):
powershell -NoProfile -ExecutionPolicy Bypass -File C:\Beast\runtime\scripts\m1b-phase-d\run-distributed.ps1 -Cleanup
```

Monitor thresholds (final): avail RAM <200 MB sustained 90 s / commit >92%
10 s / VRAM >7800 MiB 5 s → taskkill of the OWNED pid tree only, with
name+creation-time re-verification. Run-specific CSVs; stale files cannot
classify a run.

## 8. What this design does NOT claim

- No claim that either arm computes correctly (Metal expert path included).
- No claim that 500 PP or 20–30 TG is achievable.
- No claim about graph-fragmentation or RPC-staging costs (H2/H3) — M2
  measures; the 1374 MiB delta is an observed aggregate, not a mechanism.
- The 1:3 candidate FAILED the gate and is dropped; 1:4 recorded as narrow
  fallback only if the probe rejects 1:5 AND the owner accepts a 91 MiB
  margin (not pre-approved).