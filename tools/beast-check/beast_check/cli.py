"""beast-check CLI.

Usage:
  python -m beast_check.cli <command> [options]

Commands:
  inventory        Collect hardware inventory (JSON to stdout/--out)
  verify-models    Verify GGUF shards against a manifest
  discover         Discover reference binaries
  validate-config  Validate a benchmark config file
  preflight        Resource preflight checks
  run              Run (or --dry-run plan) a benchmark config
  compare          A/B compare two result envelopes
  metrics-schema   Print the metric availability schema

All commands are JSON-output; --out writes to a file instead of stdout.
Exit codes: 0 ok, 1 error, 2 validation failure, 3 preflight blocking failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, discovery, engines, inventory, metrics, models
from . import preflight as pf
from . import report
from .config import ConfigError, load_config

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _emit(obj, out: str | None) -> None:
    text = json.dumps(obj, indent=2, default=str)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(text)


def cmd_inventory(args) -> int:
    inv = inventory.collect()
    inv["digest"] = inventory.digest(inv["inventory"])
    _emit(inv, args.out)
    return 0


def cmd_verify_models(args) -> int:
    result = models.verify(args.manifest, args.dir,
                           check_magic=not args.no_magic,
                           checksums=args.checksums)
    _emit(result.to_dict(), args.out)
    return 0 if result.complete else 1


def cmd_models(args) -> int:
    out = {"local_models": []}
    if args.snapshot_glob:
        out["snapshots"] = discovery.find_hf_snapshot(args.snapshot_glob)
    else:
        out["local_models"] = discovery.find_local_models()
    _emit(out, args.out)
    return 0


def cmd_discover(args) -> int:
    _emit(discovery.discover_all(), args.out)
    return 0


def cmd_validate_config(args) -> int:
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        _emit({"valid": False, "errors": str(exc)}, args.out)
        return 2
    _emit({"valid": True, "name": cfg.name, "engine": cfg.engine,
           "profiles": sorted(cfg.profiles),
           "binary": cfg.binary, "model_manifest": cfg.model_manifest}, args.out)
    return 0


def cmd_preflight(args) -> int:
    result = pf.run_preflight(
        model_paths=args.model or [],
        binaries=args.binary or [],
        omlx_probe=not args.no_omlx_probe,
    )
    _emit(result.to_dict(), args.out)
    return 0 if result.ok else 3


def cmd_run(args) -> int:
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    model_path = args.model
    manifest_path = cfg.manifest_path()
    if manifest_path and not model_path:
        # derive first-shard path from manifest + --model-dir
        man = models.load_manifest(manifest_path)
        first = sorted(man["shards"])[0]
        model_path = str(Path(args.model_dir or ".") / first)

    logdir = Path(args.results_dir) if args.results_dir else DEFAULT_RESULTS_DIR

    # Model gate (M1A review): a config with a manifest may never launch
    # inference unless every shard verifies complete. Incomplete/missing/
    # invalid => refuse. Never downloads or repairs.
    model_gate = None
    if manifest_path:
        man_src = models.load_manifest(manifest_path).get("source", {})
        default_dir = man_src.get("local_path") or str(manifest_path.parent)
        vdir = args.model_dir or default_dir
        vr = models.verify(manifest_path, vdir,
                           check_magic=not args.no_magic)
        model_gate = vr.to_dict()
        if not vr.complete and not args.dry_run:
            env = report.new_envelope(
                "run", cfg.name, cfg.engine, status="model_incomplete",
                error=f"model verification failed; refusing to launch "
                      f"(see model_gate); beast-check never downloads or repairs",
                model_gate=model_gate)
            report.save(args.out or (logdir / f"{cfg.name}.envelope.json"), env)
            print(f"model incomplete — launch refused: "
                  f"{[n for n in vr.notes]}", file=sys.stderr)
            return 4

    # Owner-authorization gate (M1A review): real execution loads models and
    # can compete with the DeepSeek download / oMLX. A preflight warning alone
    # must not permit execution — an explicit --owner-approved flag is
    # required for any non-dry-run.
    if not args.dry_run and not args.owner_approved:
        print("refusing to run: real benchmark execution requires explicit "
              "owner authorization (--owner-approved). Use --dry-run to plan.",
              file=sys.stderr)
        return 2

    if args.dry_run:
        try:
            plan = engines.run_config(cfg, profile=args.profile,
                                      model_path=model_path, dry_run=True)
        except (ValueError, engines.parsers.EngineUnavailable) as exc:
            _emit({"dry_run": True, "error": str(exc)}, args.out)
            return 1
        pre = pf.run_preflight(omlx_probe=not getattr(args, "no_omlx_probe", False))
        plan["preflight"] = pre.to_dict()
        if model_gate:
            plan["model_gate"] = model_gate
        _emit(plan, args.out)
        return 0 if pre.ok else 3

    inv = inventory.collect()
    try:
        outcome = engines.run_config(cfg, profile=args.profile,
                                     model_path=model_path,
                                     logdir=logdir,
                                     timeout_override=args.timeout)
    except engines.parsers.EngineUnavailable as exc:
        env = report.new_envelope(
            "run", cfg.name, cfg.engine,
            host={"digest": inventory.digest(inv["inventory"])},
            status="unavailable", error=str(exc))
        report.save(args.out or (logdir / f"{cfg.name}.envelope.json"), env)
        print(f"engine unavailable: {exc}", file=sys.stderr)
        return 1

    env = report.run_envelope(
        cfg, args.profile, outcome["run"], outcome["metrics"],
        discovery.EngineStatus(**outcome["engine_status"]),
        model_path=model_path)
    env["host"] = {"digest": inventory.digest(inv["inventory"]),
                   "hostname": inv["hostname"]}
    env["raw"] = outcome.get("raw")
    if model_gate:
        env["model_gate"] = model_gate
    out_path = args.out or (logdir / f"{cfg.name}.envelope.json")
    report.save(out_path, env)
    print(f"wrote {out_path} (status={env['status']})", file=sys.stderr)
    _emit(env, None) if args.out else None
    return 0 if env["status"] == "ok" else 1


def cmd_compare(args) -> int:
    try:
        a = report.load(args.a)
        b = report.load(args.b)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"compare error: {exc}", file=sys.stderr)
        return 2
    result = report.compare(a, b, labels=(args.label_a, args.label_b))
    _emit(result, args.out)
    return 0


def cmd_metrics_schema(args) -> int:
    _emit({"available": metrics.available_metrics(),
           "unavailable": metrics.unavailable_metrics(),
           "schema": metrics.schema_dict()}, args.out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="beast-check",
                                description=f"Beast check harness v{__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("inventory", help="hardware inventory")
    s.add_argument("--out")
    s.set_defaults(func=cmd_inventory)

    s = sub.add_parser("verify-models", help="verify GGUF shards vs manifest")
    s.add_argument("--manifest", required=True)
    s.add_argument("--dir", required=True)
    s.add_argument("--no-magic", action="store_true",
                   help="skip GGUF magic check (faster on huge files)")
    s.add_argument("--checksums", action="store_true",
                   help="also verify SHA-256 where the manifest declares them "
                        "(expensive on multi-GB files)")
    s.add_argument("--out")
    s.set_defaults(func=cmd_verify_models)

    s = sub.add_parser("models", help="discover local GGUF models (read-only)")
    s.add_argument("--snapshot-glob",
                   help="find HF snapshots containing files matching this glob")
    s.add_argument("--out")
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("discover", help="discover reference binaries")
    s.add_argument("--out")
    s.set_defaults(func=cmd_discover)

    s = sub.add_parser("validate-config", help="validate a benchmark config")
    s.add_argument("--config", required=True)
    s.add_argument("--out")
    s.set_defaults(func=cmd_validate_config)

    s = sub.add_parser("preflight", help="resource preflight checks")
    s.add_argument("--model", action="append", help="model path to check (repeatable)")
    s.add_argument("--binary", action="append", help="binary name to check on PATH")
    s.add_argument("--no-omlx-probe", action="store_true")
    s.add_argument("--out")
    s.set_defaults(func=cmd_preflight)

    s = sub.add_parser("run", help="run (or dry-run) a benchmark config")
    s.add_argument("--config", required=True)
    s.add_argument("--profile", choices=None, help="profile name from config")
    s.add_argument("--model", help="model path (overrides manifest derivation)")
    s.add_argument("--model-dir", help="directory for manifest-derived model path")
    s.add_argument("--dry-run", action="store_true",
                   help="plan and preflight only; execute nothing")
    s.add_argument("--no-omlx-probe", action="store_true",
                   help="skip the oMLX TCP probe during dry-run preflight")
    s.add_argument("--no-magic", action="store_true",
                   help="skip GGUF magic check in the model gate")
    s.add_argument("--owner-approved", action="store_true",
                   help="REQUIRED for real (non-dry-run) execution: explicit "
                        "owner authorization for a model-loading benchmark")
    s.add_argument("--timeout", type=float, help="override config timeout (seconds)")
    s.add_argument("--results-dir")
    s.add_argument("--out")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("compare", help="A/B compare two envelopes")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--label-a", default="A")
    s.add_argument("--label-b", default="B")
    s.add_argument("--out")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("metrics-schema", help="metric availability schema")
    s.add_argument("--out")
    s.set_defaults(func=cmd_metrics_schema)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())