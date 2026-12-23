# beast-check

Lightweight benchmark/check harness for Project Beast (M1A deliverable).
Python 3.11+, **stdlib only** — no installs, no dependencies.

**Design rule: nothing in beast-check loads a model.** It collects inventory,
verifies manifests, discovers binaries, plans and orchestrates external
benchmarks (llama-bench / llama-server / strata), parses their metrics, and
records exact commands + environments into JSON envelopes. Real benchmark
execution is owner-gated (M1B).

## Layout

```
beast_check/        package (cli, inventory, models, config, discovery,
                    runner, parsers, engines, metrics, preflight, report)
configs/            benchmark configs (validated; not executed in M1A)
manifests/          GGUF shard manifests (exact byte sizes from source records)
tests/              unittest suite — no model loading required
results/            run outputs (gitignored)
```

## Commands

```
python -m beast_check.cli inventory [--out f.json]
python -m beast_check.cli verify-models --manifest manifests\qwen4-35b-a3b-ud-q4-k-xl.json --dir <snapshot-dir> [--no-magic] [--checksums]
python -m beast_check.cli models [--snapshot-glob "*.gguf"]     # discover local GGUFs (read-only)
python -m beast_check.cli discover                               # binaries + Strata install status + local models
python -m beast_check.cli validate-config --config configs\matrix\01-win-qwen.json
python -m beast_check.cli preflight [--no-omlx-probe] [--model PATH]...
python -m beast_check.cli run --config CONFIG [--model PATH | --model-dir DIR] [--profile cold|warm] [--dry-run] [--owner-approved] [--timeout S]
python -m beast_check.cli compare A.envelope.json B.envelope.json
python -m beast_check.cli metrics-schema
python dryrun_matrix.py                                          # dry-run all 9 matrix configs
```

Or via `beast-check.cmd <command> ...` from this directory.

## Safety gates (M1A acceptance review)

- **Owner approval**: `run` without `--owner-approved` refuses any real
  execution (exit 2). Preflight warnings never substitute for the flag.
- **Model gate**: configs with a `model_manifest` verify all shards (exact
  size + GGUF magic by default; SHA-256 when declared, via `--checksums`)
  before launch; incomplete models are refused (exit 4, status
  `model_incomplete`). Nothing is ever downloaded or repaired.
- **Tri-state probes**: an unreachable oMLX endpoint reports UNKNOWN, never
  pass; Mac memory is always UNKNOWN from this node.
- **Strata**: discovered install state is reported honestly (engine binary /
  control plane / model packs); beast-check never installs engines.

## Benchmark matrix

`configs/matrix/` — 9 configs (win/mac/dist Qwen, hybrid cache, restricted
cache mmap vs direct I/O, win/dist DeepSeek, strata comparison), each with
gate/status metadata and a short/medium/long coding workload reference
(`prompts/`). Execution guide: `docs/milestones/M1B.md` §Run guide.

## Result envelopes

Every `run` writes a JSON envelope (schema v1, see `beast_check/report.py`):
host digest, config + config hash, profile, engine binary status, full argv /
cwd / recorded env / timestamps / durations, stdout+stderr log paths, parsed
metrics (pp and tg kept separate), metric-availability schema, and status
(`ok|error|timeout|cancelled|unavailable`). `compare` produces per-metric
deltas plus config-drift warnings; unavailable metrics are reported as
unavailable, never estimated.

## Metric availability

`metrics-schema` prints the M1A schema: `prefill_throughput_tps`,
`decode_throughput_tps`, `draft_acceptance_rate` (source-verified, runtime
shape to confirm in M1B) are **available**; the other eight instrumentation
metrics (per-layer routing, cache hits/misses, SSD/PCIe/Ethernet bytes per
token, CPU/GPU overlap, GPU idle, per-layer latency) are explicitly
**unavailable** with reasons — see `docs/research/instrumentation-schema.md`.

## Tests

```
cd tools/beast-check
python -m unittest discover -s tests -v
```

All tests are hermetic: tmp dirs, fake shard files, fake engine scripts.
No model files, no GPU, no network (the oMLX probe is disabled in tests).

## Engine availability

- llama-bench / llama-server: discovered in the pinned build dir
  `C:\Beast\llama.cpp\build-beast-cu135-fixed\bin\Release` or on PATH.
- strata: **not installed** on this machine; the adapter reports
  `unavailable` with diagnostics and never installs anything.