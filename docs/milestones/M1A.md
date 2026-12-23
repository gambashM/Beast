# Milestone M1A — Strata amendment + beast-check (persisted authorization record)

> Persistence rule (M1A review): milestone instructions MUST be recorded in
> docs/milestones/ BEFORE implementation begins, because lead-architect
> conversation context is not guaranteed to survive sessions. This file
> reconstructs M1A from the two authorization messages (research amendment +
> final acceptance review) and the work actually performed. Where the original
> wording is unavailable, this is marked *reconstructed*.

## Authorization history

1. **M1A research amendment** (received 2026-12-17): add Strata as fourth
   research reference; research main + v0.2.13 DeepSeek history; 14 objectives;
   compare against pin 77d428cd without assuming gaps; audit external
   benchmarks; deliver strata.md, optimization-gap-matrix.md, updated
   RESEARCH/ARCHITECTURE/LICENSES/ROADMAP; "Extend beast-check with a Strata
   benchmark adapter"; no new downloads, no expensive benchmarks, no kernel
   changes, no ADR-0001 change without approval.
2. **M1A final acceptance review** (received 2026-12-17): conditional PASS on
   research; declared the beast-check framework part of original M1A
   requirements (enumeration of 18 framework items); ordered a bounded
   correction pass: model-discovery fix, milestone persistence, 9-config
   benchmark matrix, preflight tri-state, model-verification strengthening,
   M1B execution guide, regression tests, full-matrix dry-run.
3. The "original M1A authorization" pre-dating both messages existed in the
   lead-architect conversation but is not available in this session's context
   or the repository; the review's enumeration is treated as authoritative
   (docs/M1A-REQUIREMENTS.md).

## Requirements (consolidated) and status

| Area | Requirement | Status |
|---|---|---|
| Research | Strata main + v0.2.13 inspected; 14-objective gap matrix; benchmark methodology audit | DONE (commits 8cee70a, 3139f29) |
| Research | Gaps = hypotheses until benchmarked; MacSeek reconciliation; evidence tiers; no assumed 1214 compat | DONE (correction pass) |
| Harness | beast-check CLI: inventory, verify-models, discover, validate-config, preflight, run, compare, metrics-schema, models | DONE |
| Harness | Orchestration: cmd/env recording, timeout, cancellation, dry-run | DONE |
| Harness | Adapters: llama-bench, llama-server, strata (absent-install path) | DONE (server HTTP collection = M1B; strata install-gated) |
| Harness | Cold/warm profiles; JSON envelopes; A/B compare | DONE |
| Harness | 9-config benchmark matrix (win/mac/dist Qwen; hybrid cache; restricted mmap vs dio; win/dist DeepSeek; strata) | DONE |
| Harness | Short/medium/long coding prompt workloads | DONE |
| Safety | Owner-approval gate on real runs; model-completeness launch gate; tri-state oMLX probe; UNKNOWN Mac state | DONE |
| Safety | No downloads, no installs, no kernel changes, reference repos untouched, oMLX/download undisturbed | DONE (verified) |
| Docs | Milestone persistence (this file, M1B.md, DECISIONS.md) | DONE |
| Docs | M1B owner-run execution guide | DONE (M1B.md §Run guide) |
| Tests | Hermetic unit+integration tests, no model loading | DONE — 77 tests, all pass |

## Acceptance gate (as executed)

- [x] All automated tests re-run: 77/77 pass (exit 0).
- [x] Full benchmark matrix dry-run: 01–06 rc=0 with model gate PASS;
      07–08 dry-run rc=0 with gate correctly reporting DeepSeek INCOMPLETE;
      09 reports engine unavailable with local install diagnostics.
- [x] Model discovery corrected: Qwen4-35B-A3B UD-Q4_K_XL found and verified
      (both shards, exact sizes, GGUF magic OK) at HF snapshot
      3260a77d6f04ad2a5b227b1915b6a1d148140fad.
- [x] Strata installation state documented from filesystem evidence (partial).
- [x] Committed; working tree clean; reference repos clean.

## Authorized actions (this milestone)

- Read-only inspection of reference repos and model directories.
- Lightweight Windows-local diagnostics (CIM queries, file stats, nvidia-smi
  query, one TCP probe to 192.168.50.193:8080).
- Writing code/tests/docs inside C:\Beast\runtime.

## Explicitly NOT authorized / not done

- No model-loading benchmark execution (owner-gated; --owner-approved flag
  now enforces this in the harness).
- No Strata installation; no downloads; no global config changes.
- No inference kernel changes; no M1B work.

## Unresolved limitations carried forward

1. DeepSeek shards 4 and 6 incomplete (download active — untouched).
2. No Qwen GGUF on the Mac node side checked; Mac state unverifiable from
   Windows (UNKNOWN by design).
3. Strata: engine 0.1.55 binary present (sm_75-capable build), control plane
   and model packs missing, Qwen4 UD-Q4_K_XL compatibility unverified.
4. Eight instrumentation metrics unavailable pending M2+ capture patches.
5. Exact prior benchmark command lines not preserved (BENCHMARKS.md §2);
   matrix flag sets are reconstructed starting points.