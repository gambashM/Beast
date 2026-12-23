# M1B Phase D notes — distributed DeepSeek baseline (Windows CUDA/CPU + Mac Metal)

Status: PREPARED, awaiting owner execution (scripts in
`scripts/m1b-phase-d/`, guide in `scripts/m1b-phase-d/README.md`). This file
is filled in after the owner runs the tests; results must survive the oMLX
disconnection, so every measurement lands on disk first.

## 0. Purpose and scope

First distributed DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS baseline across
Windows (RTX 2070 CUDA + 7800X3D CPU) and Mac (M4 Pro Metal) over ggml-rpc
(1 Gbps Ethernet). No additional Windows-only configuration exploration
(Phase C closed that). Distributed inference was NOT run by the coding agent:
stopping oMLX disconnects the sessions, so execution is owner-manual per
README.md.

## 1. Placement derivation (evidence-based)

See README.md §0 for the full derivation with source citations. Summary:
`-ngl 40 -ts 0.5,0.5 -ncmoe 40 -lzm on --rpc 192.168.50.193:50052`; RPC
devices front-of-list (llama.cpp:275-276); tail-anchored offload with
tensor_split proportions (llama-model.cpp:1964+); experts CPU-resident on
Windows (mmap NVMe); Engram lazy on Windows; first-run Mac transfer budget
≈3.0-3.5 GB (20 layers × ~150-173 MB + KV), cached thereafter; no remote
pinned staging assumed (RPC caps host_buffer=false, ggml-rpc.cpp:2992-2993).

Budget table (MB, from gguf-tensor-dump.json):

| Class | Total | Per layer | Distributed home |
|---|---:|---:|---|
| attn | 5,107 | 104-128 | split 20/20 Mac Metal / Win CUDA |
| experts | 156,881 | ~4,353 | Windows CPU host (mmap NVMe) |
| shared | 1,332 | ~33 | with their layer's device |
| embedding/engram | 136,677 | — | lazy on Windows (-lzm on) |
| small | 473 | ~12 | with their layer's device |

## 2. Execution record (owner-run experiments A and B)

Both experiments ran under owner approval while oMLX was stopped; artifacts
landed in `tools/beast-check/results/phase-d/` and were re-inspected by the
coding session after oMLX restoration.

### Experiment A — distributed attention smoke (runner-reported SMOKE FAILED)

Config: `-ngl 40 -ncmoe 40 -ts 1,1 --rpc 192.168.50.193:50052`, ctx 2048,
32 generated tokens, greedy, short coding prompt (`-no-cnv`).
Verified from `dist-smoke.err` / `dist-smoke.log` / `dist-smoke.csv`:

- perf lines: load 80 204.04 ms; prompt eval 80 202.38 ms / 227 tokens
  (2.83 t/s — **contaminated**: load and prompt-eval share one interval,
  llama-context.cpp:1161-1165); eval 22 595.68 ms / 31 runs (1.37 t/s);
  total 102 815.47 ms / 258 tokens.
- coherent output confirmed in `dist-smoke.log` ("# Issues 1.
  **`merge_intervals` assumes sorted input but never checks or sorts...").
- resource samples (`dist-smoke.csv`): peak VRAM 7002 MiB, peak commit
  33.39 GB, min available RAM 304 MB, peak SSD reads 1137.9 MB/s; no abort.
- **Runner defect**: the PowerShell runner classified the run as SMOKE
  FAILED because the child ExitCode was null under its process handling; the
  inference itself succeeded (exit evidence: coherent output + perf lines).
  Corrected in the Rust runner (state model + native exit-code collection,
  §7). TG 1.37 t/s is a completion-workload number, not a controlled
  synthetic comparison.

### Experiment B — Mac resident experts (manual owner command)

Command (owner, verbatim in the Phase D acceptance message): `llama-completion`
with `--rpc`, `--device "CUDA0,RPC0"`, `-sm layer -ts "1,1" -ngl 40 -ncmoe 35
-lzm on --load-mode mmap -c 2048 -b 128 -ub 32 -t 8 -n 32 --temp 0 -no-cnv
--no-warmup -p "<10-token inline prompt>" -lv 4`.
Verified from `dist-resident-experts.log`:

- memory breakdown: CUDA0 8191 = 7154 + (6881 = 3832 weights + compute);
  RPC0 38338 = 38337 + (24350 = 24104 weights + 239 compute); fit reported
  CUDA0 272 free vs margin and **did not stop the load** because `-ngl` was
  explicit (finding A).
- offload: 40/41 layers to GPU; CPU_Mapped buffers for host-resident
  experts/engram.
- fused ops: `resolve_fused_ops` disabled fused DeepSeek V4 HC pre (layer 21
  assigned to RPC0 but fused HC pre assigned elsewhere) and HC post (layer 0
  on CPU); HC comb and fused top-k mask enabled (finding B).
- graph: 12258 PP / 12220 TG nodes; **152 PP / 74 TG splits** (finding B —
  fragmentation hypothesis, to be instrumented in M2, not asserted).
- generation: prompt eval 9 983.98 ms / 10 tokens; **eval 0.00 ms / 1 runs →
  inf t/s; immediate EOS**; exit 0; no valid TG (finding C).
- Mac RPC worker cached tensors and compiled the Metal expert kernel
  `kernel_mul_mv_id_iq2_s_f32` → allocation/initialization of resident
  expert weights on Metal demonstrated; end-to-end correctness NOT
  demonstrated (owner restriction: no correctness claim).

## 3. Smoke verification results (checklist gate)

Experiment A satisfied the placement checklist except two items that the
first runner could not report reliably (exit code; per-run owned-PID
tracking) — both fixed in the Rust runner (§7). Mac-side transfer volume for
experiment A was not captured by a Mac-side log (the worker log lives on the
Mac; owner to attach on re-run). Experiment B's placement was verified from
its own log (weights split 3832 MiB CUDA / 24104 MiB RPC matches the derived
prediction: CUDA layers 1-20 attention ≈ 2.3-3.8 GB; RPC layers 21-39 +
output layer attention + experts of layers 35-39 ≈ 23.5 GB; derivation in
CONTROLLED-EXPERIMENT.md §3).

## 4. Controlled benchmark (designed, not yet executed)

Design per owner corrections 1/3/4/5/6: two arms identical in device order
(`--device CUDA0,RPC0`), tensor split (1,1), GPU layer count (-ngl 40),
prompt bytes (short-coding.txt), context (2048), batch/microbatch (128/32),
sampling (temp 0, greedy), seed default, token count (32), warmup (off),
speculative state (off), model revision/quant — differing ONLY in `-ncmoe`
(40 vs 35). Configs: `tools/beast-check/configs/phase-d/arm1-all-experts-
windows.json`, `arm2-mac-resident-5layers.json`; wrapper substitutes
run-specific prompt/monitor/owned-PID paths. The CUDA:RPC 1:3 split is a
SEPARATE candidate experiment, not part of the controlled pair, and is
gated by the headroom projection in CONTROLLED-EXPERIMENT.md.
Results: pending owner execution.

**Gate finding (blocks execution as configured)**: with the projection gate
(correction 10; formula and terms in CONTROLLED-EXPERIMENT.md §4), the
`-ngl 40` ts 1,1 layout projects CUDA0 headroom of
8191 − 1037 (existing) − 6886 (observed weights 3832 + compute 3038 + kv 16)
− 900 (allowance) = **−632 MiB**, failing the ≥1024 MiB requirement. The
harness refuses BEFORE any tensor load (verified: run exits with "projection
gate FAILED", nothing spawned) — the pinned engine's own fit is advisory
when `-ngl` is explicit (experiment B loaded through to 272 MiB free after
reporting a fit margin).
Placement derivation corrected during this pass: with explicit `--device`
the user order is respected (`src/llama.cpp:180-184`; RPC-front applies
only to default selection, `:275-276`), so layers 1–20 → CUDA0 and
21–39 + output → RPC0 at ts 1,1 (llama-model.cpp:1962-1971, n_layer=40
from the experiment B log), cross-checked against the layer-21→RPC0
fused-op warning.

**Candidate resolution (owner decision 2026-12-17; D-011)**: thin-margin
override and fitting disable REJECTED; split recalculation approved. The
pinned engine's standalone allocation-free estimator `llama-fit-params`
(`--fit-print on`; `no_alloc` + `LLAMA_LOAD_MODE_NONE`, common/fit.cpp:69-71)
measured CUDA-side projections: 1:3 = 2436 / 1:4 = 2085 / **1:5 = 1889 MiB**
model, ctx 16, compute estimate 1664 (split-invariant). RPC staging delta
measured from experiment B: 3038 − 1664 = 1374 MiB. Gate headroom: 1:3 =
764 ✗, 1:4 = 1115 (thin), **1:5 = 1311 ✓ (SELECTED)**. Arms updated to
`-ts 1,5` with candidate-specific gate numbers. Residual risk (staging
scaling with boundary layers → ~487 MiB headroom) is resolved by the
real-topology allocation-free probe `run-distributed.ps1 -Probe` (requires
Mac rpc-server; NO inference) as the go/no-go gate; probe failure defers
the comparison to M2. No weights loaded, no inference run for any estimate.

## 5. Serving blocker record + diagnostic plan

Open blocker (NOT root-caused): llama-server legacy `/completion` and
`/v1/completions` return EOS at token 1 for this model; `/v1/chat/completions`
with default reasoning separates thinking tokens into `message.reasoning_content`
(probe-s4: 32 tokens computed, 19.6 s, `content` empty, `finish=length`) —
consistent with a THINKING model whose reasoning consumed max_tokens; probe-s5
(`--reasoning off` + `reasoning_effort: none`) returned NON-EMPTY content
("1. ..." continuation), verifying the separation hypothesis. The legacy
EOS-first symptom is a separate unresolved anomaly. No server patching in
Phase D; distributed baseline uses llama-completion/llama-bench.

Diagnostic plan (future, not executed): raw token IDs via verbose logging;
chat-template application diff (257 vs 227 prompt tokens); reasoning-content
parsing across max_tokens budgets and `--reasoning-budget`; stop-reason
matrix; legacy-vs-v1-vs-chat endpoint reproduction matrix across placement
flags (Phase C probes s1-s4 as starting evidence).

## 6. Preparation-script validation record (correction pass, 2026-12-17)

Owner execution of the first prepare.ps1 failed with PowerShell parser
errors (prose lines outside the comment block parsed as code; errors at
lines 3/7/9/10). Root cause: documentation prose not prefixed with `#`.
Corrections and validation (actual output):

- prepare.ps1 and run-distributed.ps1 rewritten with all prose inside `#`
  comments; Windows PowerShell 5.1-compatible syntax throughout.
- `[System.Management.Automation.Language.Parser]::ParseFile` validation
  (validate-parse.ps1), engines 5.1.26100.10248 and 7.7.1:
  prepare.ps1 0 errors/0 warnings; run-distributed.ps1 0/0;
  monitor.ps1 0/0 (both engines).
- prepare.ps1 executed under 5.1: completed exit 0 (six shards verified,
  inventory/preflight/env written, RPC probe False as expected pre-worker).
- run-distributed.ps1 validated without launching inference: parse-clean on
  both engines; `-Cleanup` executed exit 0 (no owned PIDs recorded).
- Ownership semantics functionally verified: tracked PID terminated by
  -Cleanup; untracked unrelated process with identical image name survived.
- start-mac-worker.sh: `bash -n` (git bash) exit 0.
- Cleanup ownership model changed from image-name/directory filtering to
  PID+name+start-time tracking (owned-pids.json), per review requirement.

## 7. Acceptance summary (partial — Phase D corrections pass)

1. **Findings**: A (memory fitting: explicit `-ngl` bypasses the engine's fit
   refusal; CUDA free reached 0 MiB without OOM), B (fused HC pre/post
   disabled by cross-device assignment; 152/74 graph splits — hypothesis),
   C (immediate EOS in B under a different prompt/batch/device-order; NOT
   evidence of incorrect Metal expert computation; diagnostic battery
   designed, not yet run).
2. **Configurations attempted**: A (distributed attention smoke), B (Mac
   resident experts manual).
3. **Successes/failures**: A inference succeeded (runner misclassified); B
   allocated/initialized but produced immediate EOS (no valid TG).
4. **PP/TG**: A completion-workload TG 1.37 t/s (contaminated PP excluded);
   B none valid.
5. **Load**: A load→first-eval 80.2 s (contaminated interval); B load ~282.6 s
   owner-reported (first-run Mac cache population).
6. **Memory**: A VRAM peak 7002 MiB, commit peak 33.39 GB, min RAM 304 MB;
   B CUDA 6881 MiB total inference alloc (3832 weights + compute), RPC
   24350 MiB, CUDA free 0 MiB.
7. **Disk/network**: A SSD peak 1137.9 MB/s; network transfer volume not
   captured for A (Mac log pending); B Mac cache population observed.
8. **Correctness**: A output coherent; B output EOS-only; no correctness
   claims made for either beyond observed text; runner state model now
   separates process/metrics/correctness (correctness = unverified by design).
9. **Best config**: unchanged from Phase C (Windows-only
   `-ngl 24 -ncmoe 40 -lzm on`); distributed has no performance win yet.
10. **Distributed recommendation**: unchanged (Phase C §6.10), pending the
    controlled experiment.
11. **Artifacts**: results/phase-d/* (both experiments), new runner configs,
    wrapper, CONTROLLED-EXPERIMENT.md.
12. **Commit**: recorded in the Phase D corrections commit.

## 8. Runner corrections record (this pass)

- Rust beast-check gained: `llama-completion` engine adapter with stderr perf
  parsing (`parsers::parse_completion_perf`, fixtures taken from the actual
  Phase D logs); tri-field state model (`process_state` / `metrics_valid` /
  `output_correctness`, correctness never auto-verified); invalid-throughput
  guards (inf/NaN/zero-duration/immediate-EOS ⇒ metrics invalid); monitor
  integration (pid-based `monitor.ps1`, run-specific CSV, abort reason read
  from the run's own CSV); owned-PID tracking (`owned.rs`: pid + name +
  creation time; `cleanup-owned` subcommand re-verifies before taskkill);
  cancellation preserved; completion timings flagged contaminated.
- PowerShell wrapper reduced to config templating + exe invocation (5.1-safe,
  parse-validated on 5.1 and 7).
- Tests: 101 total (89 lib + 10 e2e + 2 functional). Functional tests prove:
  cleanup kills the tracked PID and SPARES an unrelated process with an
  identical executable name; cancellation stops the child, preserves logs,
  and does not wait for the child's sleep.
- clippy `-D warnings` clean; fmt clean; release build clean.

## 9. M2 readiness

See `docs/milestones/M2-INSTRUMENTATION-PLAN.md`. Baseline numbers carried
forward from Phase C §6 unchanged; distributed adds allocation/initialization
evidence only. No M2 implementation started.

## 10. Execution defects (owner run 2026-12-17) and corrections

Owner ran the real-topology probes (BOTH PASSED; numbers in
CONTROLLED-EXPERIMENT.md §4) and then hit three wrapper defects. Failed-run
artifacts preserved at `tools/beast-check/results/phase-d/run-20261217-213451/`
(results/ is gitignored; key evidence inlined here).

### Defect 1 — NativeCommandError on informational stderr (PS 5.1)

`-Probe` died because native llama-fit-params stderr logging under
`$ErrorActionPreference = "Stop"` makes PS 5.1 raise NativeCommandError.
FIX: all native invocations (wrapper + probe + generation) go through
`Invoke-Native` (Start-Process with independent -RedirectStandardOutput /
-RedirectStandardError files); exit codes read from the process object,
never from PS error streams.

### Defect 2 — generated config rejected: `invalid JSON: expected value at line 1 column 1`

Byte inspection of the preserved `config-arm1.json`: first three bytes
`EF BB BF` — a UTF-8 BOM written by PS 5.1 `Set-Content -Encoding UTF8`;
serde_json rejects it at line 1 column 1. Second defect in the same file:
the prompt path was substituted as RAW TEXT into the JSON string
(`"C:\Beast\runtime\..."`), producing invalid escape sequences (`\B`, `\s`,
`\r` becomes CR) — this is what broke `ConvertFrom-Json` in the bench
section. FIX: textual substitution eliminated. New Rust subcommand
`beast-check gen-run-config` deserializes the template, patches typed
fields (prompt value after `-f`, absolute `model_manifest` so relocated
configs still resolve, absolute owned-PID/monitor paths, bench workload
rebuilt from the template's placement flags), validates the result with the
SAME validator `run` uses, and writes UTF-8 WITHOUT BOM (Rust bytes).
Fail-closed: any error → message + exit 2 + NO output file.

### Defect 3 — benchmark attempted despite completion exit 2

The wrapper ignored the completion exit code. FIX: fail-closed sequencing —
gen → validate → run; any nonzero exit stops the workflow BEFORE bench
config generation; `beast-check run` exit codes are now state-aware
(resource-aborted → 4; process failure / invalid metrics / unknown → 1;
only success → 0), so immediate-EOS and resource aborts can never exit 0.

### Additional defect found during correction — monitor raced the child

The Phase D monitor was spawned AFTER the child exited: it could never
abort a running child and would have written a false
"owned-pid-never-appeared" line. FIX: `runner::run_with_spawn_hook` starts
the monitor CONCURRENTLY with the exact owned pid; monitor.ps1 now writes
an EMPTY abort-reason column when the pid never appears (a fast run is not
an abort); optional threshold overrides (`abort_vram_mb` etc.) flow from
the config for fixture-based abort testing.

### Functional validation (owner mandate: parser validation insufficient)

`scripts/m1b-phase-d/validate-wrapper.ps1` executes the ACTUAL wrapper
end-to-end with fixture executables (beast-check hidden selftest modes via
.cmd shims; no model, no inference). All 9 scenarios PASS under Windows
PowerShell 5.1:

- S1 both arms' real-template configs: valid JSON, no BOM, absolute
  manifest resolving, validator exit 0.
- S2 prompt path with spaces + Unicode (`...wrap ünïcodé.../prompts dir/ünï
  coding promp.txt`) patched correctly, JSON valid, no BOM.
- S3 config relocated → still validates (absolute manifest).
- S4 E2E success BOTH arms: completion (informational native stderr, exit
  0) → bench progression; envelopes state=success / metrics_valid /
  correctness=unverified; monitor CSVs + owned-pids.json written; NO false
  abort on fast runs.
- S5 immediate EOS: wrapper exit 1, benchmark NEVER generated, metrics
  invalid, correctness unverified.
- S6 native nonzero exit (2): wrapper stops before benchmark.
- S7 bad template: fail-closed, nothing spawned.
- S8 resource-monitor abort (VRAM threshold 1 MiB + slow fixture):
  state=resource-aborted, wrapper stops (~19 s including overhead).
- S9 cleanup-owned: tracked PID killed, UNRELATED same-name PID survives.

Cancellation + owned-process cleanup remain covered functionally by
`crates/beast-check/tests/owned_functional.rs` (tracked-vs-unrelated
survival; cancellation stops the child and preserves logs).

Gates: cargo fmt + clippy `-D warnings` clean; 108 tests (96 lib + 10 e2e +
2 functional); wrapper + harness parse-clean on PS 5.1 and 7.

## 11. Final controlled-experiment attempts and M1B closure (2026-12-17)

The owner attempted the final controlled 1:5 comparison twice. Neither
attempt produced a valid controlled distributed benchmark. M1B is therefore
closed as COMPLETED WITH LIMITATIONS (docs/milestones/M1B.md, D-013), NOT as
a successful controlled distributed result.

### Attempt 1 — run-20261217-215934 (model-path defect)

- Config generation + validation succeeded; runner correctly PREVENTED the
  subsequent benchmark (fail-closed chain worked).
- Process duration 0.173 s; native exit 1.
- Root cause: incorrect model-path resolution. The verifier correctly
  identified the install dir `C:\Beast\models\DeepSeek-1214`, but the runner
  passed `.\UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf`
  — relative to the CWD, not the verified install directory.
- Fixed permanently in commit 6f49350 (models::resolve_first_shard + fail-closed
  pre-spawn validation + native exception classification). Verified from an
  unrelated cwd with spaces/Unicode in the path.

### Attempt 2 — run-20261217-220358 (native stack overflow)

- Owner worked around the path defect by running from the model install dir.
- Process duration 58.667 s; signed native exit -1073741571 = 0xC00000FD =
  Windows STATUS_STACK_OVERFLOW.
- Model initialization progressed to threadpool init (8 threads) and
  generation init (ctx 2048, batch 128, prediction limit 32); terminated
  during apparent initial prompt processing. No confirmed generated tokens;
  no valid performance metrics. Arm 2 was correctly prevented from executing.
- Native messages: fused DeepSeek V4 HC pre disabled (layer 8 → RPC0, fused
  op → CUDA0); fused HC post disabled (layer 0 → CPU, fused op → CUDA0).
  Stdout content was echoed input, not generated output.
- The same exception code was previously seen in the distributed Qwen
  all-layer MoE-cache experiment. WITHOUT stack traces these crashes must
  NOT be assumed to share a root cause, and the crash must NOT be attributed
  to Metal, memory exhaustion, recursion, RPC, fused-op fallback, or any
  specific kernel without evidence. Investigation is part of M2-0 (§E), via
  source inspection + a monitored owner-approved reproduction.

### Accepted M1B results (preserved baselines — these stand)

- CPU: PP 4.651 ± 0.223 t/s; TG 1.869 ± 0.195 t/s.
- CUDA-assisted (`-ngl 24 -ncmoe 40 -lzm on`): PP 5.240 ± 0.029 t/s;
  TG 2.191 ± 0.083 t/s.
- Distributed attention: TG 1.37 t/s on a DIFFERENT completion workload
  (not a controlled comparison); coherent output observed.
- Previous Mac resident-expert experiment: ~24 GiB Metal allocation,
  immediate EOS, no valid TG.
- Final real-topology memory projections (allocation-free probes): CUDA
  4412 MiB in both arms; Metal arm 1 6060 MiB; Metal arm 2 26816 MiB;
  conservative CUDA headroom 1842 MiB.

### Outstanding issues (handed to M2)

1. Native STATUS_STACK_OVERFLOW (0xC00000FD) on the distributed path —
   root cause unestablished.
2. Distributed resident-expert correctness — unverified.
3. Cross-device fused-operation fallback (HC pre/post disabled across
   devices) — cost unmeasured.
4. RPC overhead — unmeasured.
5. SSD streaming (mmap expert/engram) — per-token attribution missing.
6. Timing attribution — incomplete (load/prefill contaminated in the
   completion path).

The controlled 1:5 comparison remains UNEXECUTED successfully. M2-0
(instrumentation) is the prerequisite for revisiting it.