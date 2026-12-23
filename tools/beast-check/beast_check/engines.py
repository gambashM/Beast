"""Engine adapters: build command lines, execute via runner, parse metrics.

Each adapter returns (run_result, parsed_metrics_dict, engine_status).
Engines that are not installed raise EngineUnavailable with diagnostics —
beast-check never installs anything.
"""

from __future__ import annotations

import json

from . import discovery, parsers, runner
from .config import BenchConfig


def _resolve_binary(cfg: BenchConfig):
    if cfg.binary:
        from pathlib import Path
        p = Path(cfg.binary)
        status = discovery.EngineStatus(cfg.engine, p.is_file(),
                                        str(p) if p.is_file() else None,
                                        "configured", None)
        if not status.found:
            raise parsers.EngineUnavailable(
                f"configured binary not found: {cfg.binary}")
        return status
    status = discovery.discover(cfg.engine)
    if not status.found:
        msg = (f"engine '{cfg.engine}' not discovered (searched: configured paths, "
               f"pinned build dir {discovery.PINNED_LLAMA_BIN}, PATH, common dirs). "
               "beast-check does not install engines.")
        if cfg.engine == "strata":
            inst = discovery.strata_install_status()
            msg += (" | local Strata install status: " + json.dumps(inst))
        raise parsers.EngineUnavailable(msg)
    return status


def run_config(cfg: BenchConfig, profile: str | None = None,
               model_path: str | None = None, dry_run: bool = False,
               logdir=None, timeout_override: float | None = None):
    """Execute (or plan, when dry_run) a benchmark config.

    Returns (plan_or_result_dict). For dry_run: {"dry_run": True, "argv": [...],
    "engine_status": ..., "profile": ...} with nothing executed.
    """
    from .preflight import PreflightResult  # noqa: F401 (kept for symmetry)

    status = _resolve_binary(cfg)

    if profile is not None and profile not in cfg.profiles:
        raise ValueError(f"profile '{profile}' not in config "
                         f"(available: {sorted(cfg.profiles)})")
    prof = cfg.profiles.get(profile) if profile else None

    argv = [status.path] + cfg.resolve_model(model_path or "{model}")
    if prof and prof.repetitions > 1 and cfg.engine == "llama-bench":
        # llama-bench has its own -r flag; only add if config didn't set one.
        if not any(a in ("-r", "--repetitions") for a in cfg.model_args):
            argv += ["-r", str(prof.repetitions)]

    env = runner.recorded_env(cfg.env)

    if dry_run:
        return {
            "dry_run": True,
            "engine": cfg.engine,
            "engine_status": status.__dict__,
            "profile": profile,
            "argv": argv,
            "cwd": None,
            "env_keys": sorted(env.keys()),
            "timeout_s": timeout_override or cfg.timeout_s,
            "pre_actions": prof.pre_actions if prof else [],
            "settle_s": prof.settle_s if prof else 0.0,
            "note": "dry run: nothing executed",
        }

    res = runner.run(argv, env=env, timeout_s=timeout_override or cfg.timeout_s,
                     logdir=logdir, label=f"{cfg.engine}-{cfg.name}")

    parsed, raw = _parse(cfg, res)
    return {"dry_run": False, "engine_status": status.__dict__,
            "run": res, "metrics": parsed, "raw": raw}


def _parse(cfg: BenchConfig, res: runner.RunResult):
    """Parse stdout according to engine. Failures to parse are recorded, never
    raised silently: metrics come back empty with raw error text."""
    if res.exit_reason != "completed":
        return {}, {"parse": f"skipped: exit_reason={res.exit_reason}"}
    text = ""
    if res.stdout_path:
        from pathlib import Path
        text = Path(res.stdout_path).read_text(encoding="utf-8", errors="replace")
    try:
        if cfg.engine == "llama-bench":
            rows = parsers.parse_llama_bench_json(text)
            return parsers.bench_summary(rows), {
                "rows": [r.__dict__ for r in rows]}
        if cfg.engine == "llama-server":
            # Server mode: stdout is a log; structured metrics come from the
            # HTTP response, which the M1B server adapter collects. Here we
            # parse any per-request timing log lines present (format verified
            # against server-context.cpp print_timings()).
            lines = [t for line in text.splitlines()
                     if (t := parsers.parse_timings_log_line(line))]
            metrics = {}
            for t in lines:
                metrics[f"{t['kind']}_tps"] = t["tps"]
                metrics[f"{t['kind']}_n_tokens"] = t["n_tokens"]
            return metrics, {"timing_lines": lines}
        if cfg.engine == "strata":
            raise parsers.EngineUnavailable(
                "strata output parsing not implemented: no compatible Strata "
                "installation has been inspected for output format yet")
    except parsers.ParseError as exc:
        return {}, {"parse_error": str(exc)}
    return {}, {}