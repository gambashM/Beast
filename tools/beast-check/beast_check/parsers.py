"""Metric parsers for supported engines.

llama-bench JSON field names were verified against the pinned source:
  C:\\Beast\\llama.cpp\\tools\\llama-bench\\llama-bench.cpp
  - get_fields() at :1569-1583 (build_commit, cpu_info, gpu_info, backends,
    model_filename, model_type, n_batch, n_ubatch, n_threads, type_k, type_v,
    n_gpu_layers, n_cpu_moe, split_mode, load_mode, lazy_mode, n_prompt,
    n_gen, n_depth, test_time, avg_ns, stddev_ns, avg_ts, stddev_ts, ...)
  - json_printer at :1770 emits one JSON array of such objects, plus
    samples_ns / samples_ts.
pp vs tg is derived from n_prompt / n_gen (a bench row with n_gen>0 is a
generation test; n_prompt>0 with n_gen==0 is prompt processing).

llama-server timings/draft stats: parsed from server JSON responses; field
names follow tools/server/server-common.cpp and server-context.cpp at the pin
(timings block; slot stats incl. draft_n_accepted / draft_ratio / mean_acc_len).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


class ParseError(ValueError):
    pass


@dataclass
class BenchRow:
    kind: str            # "pp" | "tg" | "unknown"
    avg_tps: float
    stddev_tps: float | None
    n_prompt: int | None
    n_gen: int | None
    raw: dict


def parse_llama_bench_json(text: str) -> list[BenchRow]:
    """Parse `llama-bench -o json` stdout. Tolerates leading non-JSON lines
    (device enumeration banners) by locating the outermost JSON array."""
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ParseError("no JSON array found in llama-bench output")
    try:
        records = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ParseError(f"invalid JSON array: {exc}") from exc
    if not isinstance(records, list) or not records:
        raise ParseError("llama-bench output: empty or non-list JSON")

    rows = []
    for rec in records:
        if not isinstance(rec, dict):
            raise ParseError("llama-bench record is not an object")
        n_prompt = rec.get("n_prompt")
        n_gen = rec.get("n_gen")
        if isinstance(n_gen, (int, float)) and n_gen and n_gen > 0:
            kind = "tg"
        elif isinstance(n_prompt, (int, float)) and n_prompt and n_prompt > 0:
            kind = "pp"
        else:
            kind = "unknown"
        avg = rec.get("avg_ts")
        if not isinstance(avg, (int, float)):
            raise ParseError(f"record missing numeric avg_ts: {rec.get('model_filename')}")
        std = rec.get("stddev_ts")
        rows.append(BenchRow(
            kind=kind, avg_tps=float(avg),
            stddev_tps=float(std) if isinstance(std, (int, float)) else None,
            n_prompt=int(n_prompt) if isinstance(n_prompt, (int, float)) else None,
            n_gen=int(n_gen) if isinstance(n_gen, (int, float)) else None,
            raw=rec,
        ))
    return rows


def bench_summary(rows: list[BenchRow]) -> dict:
    """Aggregate parsed rows into the canonical metric dict (pp/tg separately)."""
    out: dict = {"pp_tps": None, "tg_tps": None, "pp_stddev": None,
                 "tg_stddev": None, "rows": len(rows)}
    for kind, key in (("pp", "pp_tps"), ("tg", "tg_tps")):
        vals = [r.avg_tps for r in rows if r.kind == kind]
        if vals:
            out[key] = round(sum(vals) / len(vals), 3)
            stds = [r.stddev_tps for r in rows if r.kind == kind and r.stddev_tps is not None]
            if stds:
                out[f"{key.replace('_tps', '')}_stddev"] = round(sum(stds) / len(stds), 3)
    return out


_TIMINGS_KEYS = ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms",
                 "prompt_per_second", "predicted_per_second")


def parse_server_response(payload: dict) -> dict:
    """Extract timing + draft-acceptance metrics from a llama-server JSON
    response (chat/completions or completion). Defensive: missing fields are
    reported as None, never invented."""
    out: dict = {"timings": {}, "draft": {}}
    timings = payload.get("timings")
    if isinstance(timings, dict):
        for k in _TIMINGS_KEYS:
            if k in timings:
                out["timings"][k] = timings[k]
    # slot/draft stats: server-common.cpp emits draft_n_accepted etc. in slot
    # info; some responses echo slot stats. Search shallowly.
    for container in (payload, payload.get("slot"), payload.get("slots") or [{}]):
        if isinstance(container, dict):
            for k in ("draft_n_accepted", "draft_n_total", "draft_ratio",
                      "mean_acc_len", "n_draft_accepted", "n_draft_verif_steps"):
                if k in container and isinstance(container[k], (int, float)):
                    out["draft"][k] = container[k]
            if out["draft"]:
                break
    return out


_PP_LINE = re.compile(
    r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens "
    r"\(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second\)")
_TG_LINE = re.compile(
    r"^\s*eval time =\s*([\d.]+) ms /\s*(\d+) tokens "
    r"\(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second\)",
    re.MULTILINE)


def parse_timings_log_line(line: str) -> dict | None:
    """Parse llama-server per-request timing log lines.

    Formats verified against the pinned source
    tools/server/server-context.cpp print_timings() (:792-806):
      "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)"
      "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)"
    Returns {"kind": "pp"|"tg", "ms", "n_tokens", "tps"} or None.
    """
    m = _PP_LINE.search(line)
    if m:
        return {"kind": "pp", "ms": float(m.group(1)),
                "n_tokens": int(m.group(2)), "tps": float(m.group(3))}
    m = _TG_LINE.search(line)
    if m:
        return {"kind": "tg", "ms": float(m.group(1)),
                "n_tokens": int(m.group(2)), "tps": float(m.group(3))}
    return None


class EngineUnavailable(RuntimeError):
    """Raised when an engine's metrics cannot be produced (not installed,
    incompatible model, etc.)."""