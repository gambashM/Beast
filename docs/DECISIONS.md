# DECISIONS — Project Beast decision ledger

Living index of binding decisions. Architecture decisions with full context
live in `docs/adr/`; this ledger records scope/safety/process decisions that
also bind future sessions. Immutable once recorded; supersede with a new entry.

## D-001 (2026-12-17) — Foundation: extend pinned llama.cpp

ADR-0001 (`docs/adr/ADR-0001-foundation.md`). Approved by owner at M1A final
acceptance review ("ADR-0001 remains approved"). Not superseded by the Strata
amendment: Strata has no multi-machine support and no Windows serving path.

## D-002 (2026-12-17) — Milestone instructions must be persisted in-repo

Origin: M1A acceptance review. The original M1A authorization existed in the
lead-architect conversation and was lost from session context, causing a
scope dispute. Rule: every milestone's requirements, acceptance gates,
authorized actions and unresolved limitations are written to
`docs/milestones/<ID>.md` BEFORE implementation begins. Current files:
M1A.md (record), M1B.md (proposal — requires owner approval before work).

## D-003 (2026-12-17) — Real benchmark execution requires explicit owner authorization

Origin: M1A acceptance review ("a warning alone must not permit accidental
execution"). Enforced in the harness: `beast-check run` without
`--owner-approved` refuses (exit 2) for any non-dry-run. Preflight warnings
(including download-active and oMLX-reachable) never substitute for the flag.

## D-004 (2026-12-17) — Remote-state probes are tri-state; unreachable ≠ idle

Origin: M1A acceptance review. An unreachable oMLX endpoint proves nothing
about oMLX state or Mac memory: preflight classifies it UNKNOWN, and Mac
memory is always UNKNOWN until owner-confirmed. No "pass" may be inferred from
absence of evidence.

## D-005 (2026-12-17) — Model completeness gates inference launch

Origin: M1A acceptance review. A benchmark config with a `model_manifest` may
not launch unless every shard verifies (exact size + GGUF magic by default;
SHA-256 when declared and requested). Incomplete → refusal (exit 4, envelope
status `model_incomplete`). The harness never downloads or repairs model
files. Size verification is explicitly distinguished from checksum
verification in results (`verification_level`).

## D-006 (2026-12-17) — Evidence tiers

Origin: M1A acceptance review. All Beast docs distinguish:
*documented* (repo claims) < *inspected* (source read at a pinned commit) <
*experimentally verified* (executed by us, output recorded — only entries in
BENCHMARKS.md §2 with raw outputs qualify). Research conclusions about
performance are hypotheses until tier-3 evidence exists.

## D-007 (2026-12-17) — Resource isolation

Standing (AGENTS.md §6, reaffirmed by M1A review): never interrupt oMLX, the
DeepSeek download, or unrelated processes; no model downloads; no large
installs without approval; no global system config changes; reference repos
read-only. Workload classes: (a) lightweight Windows-local diagnostics —
allowed; (b) anything loading a model or saturating disk/network — owner
approval + idle window (D-003).

## D-008 (2026-12-17) — Corrected model-discovery facts

Origin: M1A acceptance review correction. The Windows node DOES have
Qwen4-35B-A3B UD-Q4_K_XL (HF snapshot
`3260a77d6f04ad2a5b227b1915b6a1d148140fad`, both shards verified: exact sizes
+ magic). The M1A round-1 claim "no Qwen GGUF on this node" was wrong (search
covered only C:\Beast, not the user HF cache). Strata: PARTIAL installation
exists (engine 0.1.55 binary, sm_75-capable; control plane and model packs
missing). Future discovery must search HF hub caches and app-data locations,
not project directories alone - `beast-check models` / `discover` now do.

## D-009 (2026-12-17) - Runner state model: process / metrics / correctness are separate axes

Origin: M1B Phase D runner-correction pass (owner experiments A/B; old
PowerShell runner misclassified a successful run because ExitCode was null).
Decision: every beast-check run envelope carries a tri-field state:
process_state (success | failure | unknown | resource-aborted), metrics_valid
(inf/NaN/zero-duration/immediate-EOS throughput is INVALID), and
output_correctness (unverified | verified | incorrect). The runner NEVER
sets verified; a zero exit code plus valid throughput does not prove correct
inference, and coherent output under --ignore-eos / EOS=logit-bias -inf does
not establish that the original EOS was behavioral or that logits are
correct. Completion-engine load/PP timings are flagged contaminated (t_load
overwritten at first eval, llama-context.cpp:1161-1165) with raw values
preserved. Cleanup/cancellation act only on owned PIDs re-verified by name +
creation time (PID-reuse safe), never by image name.

## D-010 (2026-12-17) - Controlled resident-expert experiment design and pre-load memory gate

Origin: M1B Phase D controlled-experiment design (owner corrections 1/5/9/10).
Decision: the two controlled arms are identical in device order
(--device CUDA0,RPC0 - user order respected, llama.cpp:180-184), tensor
split (1,1), -ngl 40, prompt bytes (prompts/short-coding.txt), context,
batch/microbatch, sampling, seed, token count, warmup and spec state, and
differ ONLY in -ncmoe (40 vs 35). Placement derived exactly from pinned
source: i_gpu_start tail anchor + upper_bound split (llama-model.cpp:1962-
1971) gives layers 1-20 CUDA0, 21-39 + output RPC0 at n_layer=40; -ncmoe N
overrides zero-based layers 0..N-1 to CPU (common.h:1314-1329), so arm 2
resides experts of layers 35-39 on Metal. Memory projections distinguish
total / existing usage / available / projected (weights+compute+kv, using
OBSERVED values 3832+3038+16) / uncertainty allowance (900 MiB, the observed
expectation discrepancy), with no double-counting. The harness enforces a
pre-load projection gate (headroom = total - existing - projected - allowance
>= 1024 MiB) BEFORE any tensor load, because the pinned engine's own fit
check is advisory when -ngl is explicit (experiment B loaded through to
272 MiB free). GATE FINDING: the -ngl 40 layout projects -632 MiB headroom
and is REFUSED; execution requires an owner decision (re-scope -ngl, shrink
compute, or a recorded thin-margin override). The CUDA:RPC 1:3 split remains
an unapproved candidate. Graph-fragmentation and RPC-staging explanations
stay hypotheses until M2 instrumentation measures them.

## D-011 (2026-12-17) - Controlled-experiment candidate selection: CUDA:RPC 1:5

Origin: owner decision message "Phase D Decision and M2 Authorization"
(thin-margin override REJECTED; fitting disable REJECTED; batch reduction
and split recalculation approved for preparation; extensive stock sweeps
REJECTED; do not carry the 6886 MiB allocation across splits). Decision:
candidate evaluation used the pinned engine's standalone allocation-free
estimator llama-fit-params (tools/fit-params; common_fit_print ->
common_get_device_memory_data_impl with no_alloc + LLAMA_LOAD_MODE_NONE,
common/fit.cpp:69-71; binary at build 77d428cd1). Measured CUDA-side
projections (RPC side emulated CPU via documented -ot pinning,
conservative): 1:3 = 2436 MiB, 1:4 = 2085 MiB, 1:5 = 1889 MiB model;
context 16 MiB; compute estimate split-invariant at 1664 MiB. RPC staging
delta measured, not assumed: experiment B actual 3038 - fit 1664 = 1374
MiB. Gate headroom (total 8191 - existing 1037 - projected - 900 allowance,
requirement >= 1024): 1:3 = 764 FAIL, 1:4 = 1115 pass-thin, 1:5 = 1311
pass-robust. SELECTED: 1:5 (CUDA0 layers 1-7, RPC0 layers 8-39 + output;
arm 2 Metal-resident experts remain layers 35-39). Residual risk documented:
if RPC staging scales with boundary layers, headroom could fall to ~487
MiB; therefore a real-topology allocation-free probe
(run-distributed.ps1 -Probe, requires Mac rpc-server, no inference) is the
go/no-go gate before the arms; probe failure defers the comparison to M2.
1:3 dropped; 1:4 is a narrow fallback only with explicit owner acceptance.

## D-012 (2026-12-17) - Fail-closed config generation and monitoring chain

Origin: M1B Phase D owner execution defects (notes section 10): PS 5.1 BOM
(EF BB BF) + raw-path textual substitution corrupted generated configs; the
wrapper benchmarked after a failed completion; the resource monitor was
spawned after the child exited. Decision: (1) all run-config generation
moves into Rust (beast-check gen-run-config): deserialize template, patch
typed fields, absolutize model_manifest/owned-PID/monitor paths, validate
with the run validator, write UTF-8 without BOM; fail-closed with no output
file on any error. (2) PowerShell invokes native processes only via
Start-Process with independent stdout/stderr redirection (NativeCommandError
cannot occur); exit codes come from the process object. (3) beast-check run
exit codes are state-aware: resource-aborted=4, failure/invalid-metrics/
unknown=1, success=0; the wrapper never generates or runs a benchmark after
a non-success completion. (4) The resource monitor runs CONCURRENTLY with
the owned child (runner spawn hook), re-verifies pid by name + creation
time, and never records an abort reason when the pid never appears.
Functional validation is end-to-end with fixture executables
(scripts/m1b-phase-d/validate-wrapper.ps1, 9 scenarios) - parser validation
alone is insufficient per owner mandate.

## D-013 (2026-12-17) - M1B closed with limitations; controlled 1:5 deferred to M2

Origin: owner closure directive after two final controlled-experiment
attempts. Decision: M1B is recorded as COMPLETED WITH LIMITATIONS, not as a
successful controlled distributed benchmark. Accepted standing results:
Windows baselines (CPU PP 4.651+/-0.223 / TG 1.869+/-0.195; CUDA-assisted
PP 5.240+/-0.029 / TG 2.191+/-0.083), distributed-attention TG 1.37 t/s on
a different completion workload (coherent output), the Mac resident-expert
allocation evidence (~24 GiB Metal, immediate EOS, no valid TG), and the
real-topology memory projections (CUDA 4412 MiB both arms; Metal 6060 /
26816 MiB; conservative CUDA headroom 1842 MiB). Attempt 1 exposed the
model-path resolution defect (fixed permanently, commit 6f49350); attempt 2
terminated in native STATUS_STACK_OVERFLOW (0xC00000FD) after 58.7 s with
root cause NOT established - the crash is not attributed to any subsystem
without evidence, and the two crashes sharing an exit code is not evidence
of a shared root cause. Outstanding issues (stack overflow, resident-expert
correctness, fused-op fallback cost, RPC overhead, SSD streaming, timing
attribution) are prerequisites for M2 instrumentation; the controlled 1:5
comparison is deferred until M2-0 lands and the owner approves a new run.
