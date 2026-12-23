# M1A requirements checklist

Restored from: (1) the M1A Strata amendment brief ("Extend beast-check with a
Strata benchmark adapter using the existing Qwen GGUF where supported"), and
(2) the M1A review message, which enumerates the original M1A implementation
requirements. Note for the record: no standalone "original M1A authorization"
document exists in the conversation history or the repository — M0 defined
documentation deliverables only, and the amendment referenced beast-check as an
existing/expected component. The review message's enumeration is therefore
treated as authoritative. Statuses below reflect commit-time reality; evidence
column names the file/test/command that demonstrates it.

Legend: DONE = implemented + tested this session; PARTIAL = implemented,
verification limited (named); BLOCKED = cannot complete without owner action.

| # | Requirement | Status | Implementation / evidence |
|---|---|---|---|
| 1 | beast-check CLI | DONE | `tools/beast-check/beast_check/cli.py`; wrapper `tools/beast-check/beast-check.cmd`; subcommands: inventory, verify-models, discover, validate-config, preflight, run, compare, metrics-schema |
| 2 | Hardware inventory | DONE | `beast_check/inventory.py` (Windows CIM + nvidia-smi; macOS best-effort with explicit unavailable markers); verified by live `inventory` run + `tests/test_inventory.py` (parsing) |
| 3 | GGUF shard + manifest verification | DONE | `beast_check/models.py`; manifest `tools/beast-check/manifests/deepseek-1214-ud-iq2-xxs.json` (exact byte sizes from local HF tree manifest); GGUF magic + size + split-count checks; `tests/test_models.py`; live run reports shards 4–6 missing/download-in-progress honestly |
| 4 | Benchmark configuration validation | DONE | `beast_check/config.py` (schema validation, placeholder resolution, engine/binary cross-check); `tests/test_config.py`; `validate-config` CLI |
| 5 | Reference binary discovery | DONE | `beast_check/discovery.py` (pinned build dir, PATH, configured paths; Strata reported absent — not installed, not installed-by-us per rules); live `discover` run |
| 6 | Benchmark subprocess orchestration | DONE | `beast_check/runner.py` (cmd+env+cwd+timestamps recorded, stdout/stderr to log files, timeout kill, Ctrl+C cancellation); `tests/test_runner.py` |
| 7 | llama-bench adapter | DONE | `beast_check/parsers.py::parse_llama_bench_json` — field names verified against pinned source `tools/llama-bench/llama-bench.cpp:1569–1583` (get_fields) and `:1770` (json_printer), not guessed; `tests/test_parsers.py` |
| 8 | llama-server adapter | DONE | `beast_check/parsers.py::parse_server_response` (timings + slot/draft stats extraction, defensive); `tests/test_parsers.py`. NOTE: server *launch* is orchestrated by `run` like any engine; live server benchmarking is M1B (model load = expensive, owner-gated) |
| 9 | Strata adapter (existing install where compatible) | DONE (absent-install path) | `beast_check/engines.py` + parsers raise `EngineUnavailable` with diagnostics; preflight reports Strata not installed; adapter runs only if a compatible install is discovered. Not installed by us (rule) |
| 10 | Cold and warm benchmark profiles | DONE | profile support in `config.py`/`cli.py` (`--profile cold\|warm`); profile = pre-run actions + repeat count + labeling in results; sample configs `tools/beast-check/configs/*.json` |
| 11 | Exact command + environment recording | DONE | runner writes full argv, cwd, filtered env, UTC timestamps, durations into every result envelope; logs under `tools/beast-check/results/` (gitignored) |
| 12 | Performance metric parsing | DONE | parsers for llama-bench JSON (`avg_ts`/`stddev_ts`, pp/tg derived from `n_prompt`/`n_gen`), server timings, draft stats; `tests/test_parsers.py` |
| 13 | JSON result serialization | DONE | `beast_check/report.py` envelope schema v1 (host, inventory digest, command, env, profile, parsed metrics, raw-log paths, config hash); `tests/test_report.py` |
| 14 | A/B benchmark comparison | DONE | `compare` CLI + `report.compare()` (per-metric deltas, config-drift warnings); `tests/test_report.py` |
| 15 | Dry-run functionality | DONE | `run --dry-run` resolves binary+args+profile, runs only lightweight preflight, prints planned commands, executes nothing heavy; verified live + `tests/test_cli.py` |
| 16 | Resource preflight checks | DONE | `beast_check/preflight.py`: RAM free, disk free, model presence, binary presence, oMLX reachability probe (opt-out), DeepSeek-download activity detection (.lock/.incomplete), Strata presence; severity pass/warn/fail; `tests/test_preflight.py` |
| 17 | Timeout + cancellation handling | DONE | runner timeout → kill + `timed_out` flag; KeyboardInterrupt → kill + `cancelled`; tested with a fake slow binary (`tests/test_runner.py`) |
| 18 | Automated unit + integration tests without model loading | DONE | `tools/beast-check/tests/` (unittest, stdlib only): parsers, config, models (tmp-dir fake shards), runner (fake scripts), report, preflight, CLI end-to-end with a fake engine emitting fixture JSON. `python -m unittest discover` — counts in completion report |
| 19 | Instrumentation interfaces + result schemas (10 metrics) | DONE | `beast_check/metrics.py` + `docs/research/instrumentation-schema.md`; availability marked per metric with source evidence; unavailable ones explicitly marked |
| 20 | Offline expert-routing replay simulator spec | DONE (spec only) | `docs/research/expert-routing-replay-spec.md`; no kernel changes, no speculative optimizations implemented |
| 21 | Research corrections (hypotheses, MacSeek reconciliation, 1214 compatibility) | DONE | edits to `docs/research/optimization-gap-matrix.md`, `RESEARCH.md` (§2b, Q8), evidence-tier legend added |
| 22 | Resource isolation rules respected | DONE | no oMLX contact beyond optional TCP probe; no downloads; no Strata install; reference repos untouched (verified `git status`); all M1A-executed commands are lightweight Windows diagnostics |

## Explicitly NOT done in M1A (by rule, deferred to M1B with owner approval)

- Any real benchmark execution against a model (llama-bench/llama-server/Strata
  runs load models → expensive → owner-gated; now also enforced in-harness via
  `--owner-approved`).
- Live llama-server benchmark sessions (same reason).
- Strata installation (installing = new dependency, needs approval).
- M1B execution itself (commands pre-written: docs/milestones/M1B.md §Run guide).

## Round-3 corrections (final acceptance pass)

Two factual claims in this file's round-2 state were corrected:

1. "No Qwen GGUF on the Windows node" — WRONG. Qwen4-35B-A3B UD-Q4_K_XL is
   present at HF snapshot 3260a77d6f04ad2a5b227b1915b6a1d148140fad (both
   shards verified, exact sizes + magic). See docs/DECISIONS.md D-008.
2. "Strata not present" — IMPRECISE. A partial installation exists (engine
   0.1.55 binary, sm_75-capable; control plane and model packs missing).
   Still not benchmark-capable; still not installed-by-us.

The 22-item table above remains the round-2 record; items 9 and 16 gained
regression tests and corrected behavior in round 3 (tri-state probe, install
diagnostics), item 3 gained manifest v2 (source revision, optional
checksums, launch gate).