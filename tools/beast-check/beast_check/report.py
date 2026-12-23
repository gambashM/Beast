"""Result envelope serialization and A/B comparison.

Envelope schema v1 (all runs and comparisons serialize to this shape):
{
  "schema": 1,
  "kind": "run" | "compare",
  "name": str,
  "created_utc": str,
  "host": {...inventory digest...},
  "config": {...or null for ad-hoc...},
  "config_sha256": str | null,
  "profile": str | null,
  "engine": str,
  "binary": {...EngineStatus...},
  "run": {...RunResult.to_dict()...} | null,
  "metrics": {...canonical metric dict...},
  "metric_availability": {...from metrics.schema_dict()...},
  "raw": {...parser-specific extras...},
  "status": "ok" | "error" | "timeout" | "cancelled" | "unavailable"
}
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from . import SCHEMA_VERSION, __version__
from . import metrics as metrics_mod


def _sha256_file(path: str) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def new_envelope(kind: str, name: str, engine: str, **kw) -> dict:
    env = {
        "schema": SCHEMA_VERSION,
        "tool_version": __version__,
        "kind": kind,
        "name": name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": engine,
        "metric_availability": metrics_mod.schema_dict(),
    }
    env.update(kw)
    return env


def run_envelope(cfg, profile_name, run_result, parsed, engine_status,
                 model_path: str | None = None) -> dict:
    metrics = dict(parsed) if isinstance(parsed, dict) else {}
    return new_envelope(
        "run", cfg.name, cfg.engine,
        host=None,  # filled by CLI with inventory digest
        config=json.loads(json.dumps(_config_dict(cfg), default=str)),
        config_sha256=_sha256_file(cfg.source_path) if cfg.source_path else None,
        profile=profile_name,
        binary=engine_status.__dict__ if engine_status else None,
        model_path=model_path,
        run=run_result.to_dict() if run_result else None,
        metrics=metrics,
        status=_status_from_run(run_result),
    )


def _config_dict(cfg) -> dict:
    return {
        "name": cfg.name, "engine": cfg.engine, "binary": cfg.binary,
        "model_manifest": cfg.model_manifest, "model_args": cfg.model_args,
        "profiles": {k: v.__dict__ for k, v in cfg.profiles.items()},
        "timeout_s": cfg.timeout_s, "env": cfg.env, "notes": cfg.notes,
    }


def _status_from_run(run_result) -> str:
    if run_result is None:
        return "unavailable"
    if run_result.timed_out:
        return "timeout"
    if run_result.cancelled:
        return "cancelled"
    if run_result.exit_reason == "spawn_error":
        return "error"
    return "ok" if run_result.ok else "error"


def save(path: str | Path, envelope: dict) -> str:
    Path(path).write_text(json.dumps(envelope, indent=2, default=str),
                          encoding="utf-8")
    return str(path)


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------- A/B comparison ----------

_NUMERIC_METRIC_KEYS = ("pp_tps", "tg_tps", "pp_stddev", "tg_stddev")


def compare(a: dict, b: dict, labels: tuple[str, str] = ("A", "B")) -> dict:
    """Compare two run envelopes on canonical metrics. Never invents values:
    missing/unavailable metrics are reported as such."""
    out = {
        "schema": SCHEMA_VERSION,
        "kind": "compare",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            labels[0]: {"name": a.get("name"), "engine": a.get("engine"),
                        "profile": a.get("profile"),
                        "config_sha256": a.get("config_sha256"),
                        "status": a.get("status")},
            labels[1]: {"name": b.get("name"), "engine": b.get("engine"),
                        "profile": b.get("profile"),
                        "config_sha256": b.get("config_sha256"),
                        "status": b.get("status")},
        },
        "config_drift": bool(a.get("config_sha256") and b.get("config_sha256")
                             and a["config_sha256"] != b["config_sha256"]),
        "deltas": {},
        "warnings": [],
    }
    ma, mb = a.get("metrics") or {}, b.get("metrics") or {}
    for key in _NUMERIC_METRIC_KEYS:
        va, vb = ma.get(key), mb.get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va:
            out["deltas"][key] = {
                "a": va, "b": vb,
                "abs": round(vb - va, 3),
                "pct": round((vb - va) / va * 100, 2),
            }
        else:
            out["deltas"][key] = {"a": va, "b": vb, "abs": None, "pct": None,
                                  "note": "unavailable in one or both inputs"}
    if out["config_drift"]:
        out["warnings"].append(
            "config hashes differ — inputs may not be apples-to-apples; "
            "inspect 'inputs' and both envelopes")
    for side, env in ((labels[0], a), (labels[1], b)):
        if env.get("status") != "ok":
            out["warnings"].append(f"{side} status is '{env.get('status')}', not 'ok'")
    return out