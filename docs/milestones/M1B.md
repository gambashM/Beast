# Milestone M1B - DeepSeek load gate + measured baseline (AUTHORIZED)

> **Status: CLOSED 2026-12-17 — COMPLETED WITH LIMITATIONS.** NOT a
> successful controlled distributed benchmark. The controlled 1:5
> resident-expert comparison was never executed successfully (attempt 1:
> model-path resolution defect, fixed permanently in 6f49350; attempt 2:
> native STATUS_STACK_OVERFLOW 0xC00000FD after 58.7 s, root cause NOT
> established). Accepted results are the Windows baselines below plus the
> Phase D allocation/initialization evidence. Outstanding issues are handed
> to M2 (instrumentation first, tuning later). See
> docs/bench-results/M1B-PHASE-D-NOTES.md §11 and
> docs/DECISIONS.md D-013.

> **Original status: AUTHORIZED** at the M1B authorization message (accepted
> commit 22f902f). Phase A (prepare) complete 2026-12-17: model availability
> verified (DeepSeek shards 1-5 complete, shard 6 downloading - do not
> interrupt); reference binaries verified; every matrix flag verified against
> the pinned executables (`llama-bench --help`, `llama-server --help`,
> `ggml-rpc-server --help`); execution guide written to
> `docs/M1B-EXECUTION-GUIDE.md`; result template at
> `docs/bench-results/M1B-TEMPLATE.md`. Phase B (owner-executed benchmarks)
> awaits explicit benchmark-execution approval. Speculative decoding OFF in
> all prepared commands. No additional infrastructure refactoring authorized
> unless a real benchmark exposes a blocking defect.

> Persistence rule: this file must be reviewed/approved by the owner BEFORE any
> M1B implementation begins. Scope below = ROADMAP.md M1 + the Strata amendment
> adapter obligations, corrected by the M1A acceptance review.

## Goal

Convert the two biggest unknowns into measured facts, using only the existing
reference binaries and the beast-check harness:

1. Can DeepSeek-V4.1-Flash-1214 load here, in which configuration?
2. What do the validated Qwen4 reference settings actually measure on our
   hardware today (with raw, citable outputs)?

Zero Beast inference code. No kernel changes. Harness extensions only.

## Preconditions (owner-gated)

- DeepSeek download complete AND `beast-check verify-models` reports all six
  shards complete (the harness enforces this: launch is refused otherwise).
- Owner-approved idle windows per the run guide below.
- Strata comparison additionally requires: compatible installation restored or
  freshly installed (owner decision — beast-check never installs), and Qwen4
  UD-Q4_K_XL compatibility confirmed against that build.

## Scope

1. **Micro-benchmarks** (BENCHMARKS.md §5.1): Win RAM GB/s, SN850X aligned
   random/seq, AVX2-vs-AVX512 quant probe, IQ2_XXS CUDA GEMM probe; Mac
   unified RAM GB/s, external-NVMe GB/s, Metal IQ2 probe (idle window).
2. **DeepSeek load diagnosis** across the documented flag matrix on four
   configurations (Win single-node, Win CPU-subset, Mac single-node, two-node
   RPC), every attempt recorded verbatim; hypothesis list informed by Strata
   v0.2.13 dsv41 flags (gap-matrix item 14).
3. **Qwen4 matrix execution**: profiles 01–06 of
   tools/beast-check/configs/matrix/ with cold+warm trials, prompt workloads
   short/medium/long, per BENCHMARKS.md §6.1 controls.
4. **Qwen4 reference re-runs** of the four BENCHMARKS.md §2 configurations to
   regenerate citable raw outputs.
5. **beast-check extensions** (harness-only): server HTTP metric collection
   (timings + draft stats + slot info), workload client that builds
   target_tokens prompts from the prompt files, node-mac runner (ssh or
   agent) for profiles 02/03, Strata adapter completion if unblocked.
6. Docs: RESEARCH.md §6 answers, BENCHMARKS.md §2/§3 measured numbers,
   ADR-0002 if findings change the M2 plan.

## Acceptance criteria (measurable)

- [ ] DeepSeek load outcome documented for all four configurations: success
      with recorded PP/TG, or diagnosed + reproduced failure with root cause —
      no "unknown" left.
- [ ] Matrix profiles 01–06 executed cold+warm with ≥5 trials (bench) /
      recorded protocol (server), raw outputs hashed into BENCHMARKS.md.
- [ ] Micro-benchmarks measured on both nodes (Mac during approved window).
- [ ] `beast-check` extended per scope item 5; its test suite still fully
      hermetic and passing.
- [ ] Reference repos clean; oMLX undisturbed outside approved windows;
      no downloads initiated by the harness.

## Out of scope

- Inference kernels, RPC patches, expert-store code, serving changes.
- Speculative decoding beyond flag-level A/B on Qwen4 when free.
- M2+ items (worker-local loading, expert streaming, doorbell schedule).

---

## Run guide (owner-executed; harness refuses without --owner-approved)

M1A-R acceptance correction: the guide now uses the **Rust release
executable** as the primary harness. The Python implementation remains an
optional reference (`python -m beast_check.cli`) until M1B confirms the Rust
harness works with real inference processes; it is not the production path.

Conventions:

```
set BC=C:\Beast\runtime\target\release\beast-check.exe     :: or beast-check-rs.cmd
cd C:\Beast\runtime\tools\beast-check
```

Exit codes: 0 ok · 1 engine/error · 2 validation or missing
--owner-approved · 3 preflight blocking · 4 model incomplete.

### A. Windows-only, safe anytime (no model loading; oMLX may run; download may run)

```
%BC% inventory --out results\rs-inventory.json
%BC% preflight --out results\rs-preflight.json
%BC% verify-models --manifest manifests\deepseek-1214-ud-iq2-xxs.json --dir C:\Beast\models\DeepSeek-1214
%BC% verify-models --manifest manifests\qwen4-35b-a3b-ud-q4-k-xl.json --dir "%USERPROFILE%\.cache\huggingface\hub\models--unsloth--Qwen4-35B-A3B-GGUF\snapshots\3260a77d6f04ad2a5b227b1915b6a1d148140fad"
%BC% discover --out results\rs-discover.json
python dryrun_matrix.py C:\Beast\runtime\target\release\beast-check.exe
```

(Note: verify-models on the 135 GB shard reads sizes + 4-byte magic only;
`--checksums` is optional and was NOT run in M1A-R per the correction-pass
rule against full checksums of large models.)

### B. Windows-only Qwen benchmarks (oMLX keeps running; owner approval required)

oMLX runs on the Mac, so local Qwen benches do not disturb it; they DO contend
with the DeepSeek download's disk I/O. Prefer a download pause window, or accept
and record the I/O contention.

```
%BC% run --config configs\matrix\01-win-qwen.json --profile cold --owner-approved --out results\01-cold.json
%BC% run --config configs\matrix\01-win-qwen.json --profile warm --owner-approved --out results\01-warm.json
:: controlled cache-comparison pair (identical except LLAMA_MOE_CACHE_DIRECT_IO):
%BC% run --config configs\matrix\05-restricted-cache-mmap.json --profile cold --owner-approved --out results\05-cold.json
%BC% run --config configs\matrix\06-restricted-cache-dio.json  --profile cold --owner-approved --out results\06-cold.json
%BC% compare results\05-cold.json results\06-cold.json --out results\cmp-mmap-dio.json
```

### C. Hardware measurements needing an idle download window (disk-bound probes)

Run only when the DeepSeek download is paused or complete (owner decision;
never interrupt mid-shard):

```
:: memory/NVMe micro-benchmarks per BENCHMARKS.md §5.1 (tooling chosen in M1B)
```

### D. Mac tests (UNVERIFIED until executed on the actual Mac)

Mac compilation of the Rust harness and any Mac-side inference testing remain
unverified: the crate has never been built on macOS (ADR-0002 classification).
Owner checklist before any Mac run:
1. Stop oMLX on the Mac manually (the harness will not touch it; preflight
   reports Mac state as UNKNOWN by design).
2. Build on the Mac: `cargo build --release` (requires a Mac Rust toolchain —
   owner approval for installation).
3. Confirm Mac free memory for the model slice (owner judgment).

```
:: Mac-only Qwen (profile 02) requires the node-mac runner (M1B scope item 5)
:: and a Mac-built beast-check; until then this profile stays gated.
```

### E. Distributed tests (oMLX stopped manually; rpc-server up)

Owner checklist:
1. Stop oMLX on the Mac.
2. Start the Mac rpc-server on 192.168.50.193:50052.
3. Confirm both nodes' free memory (owner judgment; preflight cannot see the Mac).

```
%BC% run --config configs\matrix\03-dist-qwen.json --profile cold --owner-approved --out results\03-cold.json
```

### F. DeepSeek tests (require ALL SIX shards verified complete)

```
%BC% verify-models --manifest manifests\deepseek-1214-ud-iq2-xxs.json --dir C:\Beast\models\DeepSeek-1214
:: ONLY when the command above reports complete (exit 0):
%BC% run --config configs\matrix\07-win-deepseek.json --profile cold --owner-approved --out results\07-cold.json
:: distributed DeepSeek (profile 08) additionally requires profile 07 success
:: plus the section-E checklist.
```

### G. Strata comparison (requires compatible installation — currently BLOCKED)

Current state (2026-12-17 filesystem evidence): engine 0.1.55 binary present
(sm_75-capable CUDA 13 build), control plane missing, model packs empty,
Qwen4 UD-Q4_K_XL compatibility unverified. Owner must restore/install a
compatible Strata (owner decision), then:

```
%BC% run --config configs\matrix\09-strata-qwen.json --profile cold --owner-approved --out results\09-cold.json
```

Controls (BENCHMARKS.md §6.1): drafter off, matched expert-cache MiB, q8_0 KV,
unique prompts per request, cold+warm, ≥5 trials, Strata revision pinned in
results.

## Phase D status (updated 2026-12-17, results + runner-correction pass)

- Owner experiments A (distributed smoke) and B (Mac resident experts) ran;
  artifacts analyzed in docs/bench-results/M1B-PHASE-D-NOTES.md §2-§4.
  A succeeded (old runner misclassified it — defect fixed); B allocated and
  initialized but produced immediate EOS → no valid TG, no correctness claim.
- Runner corrected (Rust beast-check): tri-field state model
  (process/metrics/correctness), invalid-throughput guards, pid-based
  monitor with owned-PID tracking and cleanup-owned, contaminated-timing
  flags, pre-load projection gate (D-009/D-010).
- Controlled resident-expert experiment DESIGNED, NOT executed:
  scripts/m1b-phase-d/CONTROLLED-EXPERIMENT.md. Arms identical except
  -ncmoe 40/35. The -ngl 40 ts 1,1 layout failed the headroom gate
  (-632 MiB); owner rejected thin-margin override and fitting disable.
- Candidate RESOLVED via the pinned engine's allocation-free estimator
  (llama-fit-params --fit-print; D-011): SELECTED CUDA:RPC 1:5 (CUDA0
  layers 1-7; headroom 1311 MiB >= 1024). Residual staging-scaling risk
  gated by `run-distributed.ps1 -Probe` (allocation-free, real topology,
  no inference) before the arms; probe failure defers to M2.
- M2 instrumentation plan v2 (owner-amended):
  docs/milestones/M2-INSTRUMENTATION-PLAN.md (plan only; no M2
  implementation started; M2-0 begins only with milestone approval).