"""Python <-> Rust beast-check functional parity harness (M1A-R).

Runs both implementations on IDENTICAL fixtures/inputs and compares
normalized JSON outputs. Volatile fields (timestamps, durations, host
digests, temp paths, machine-dependent numbers) are stripped before
comparison. This harness is research tooling; the production runtime is
the Rust binary (tools/beast-check Python is retained only as the
correctness reference until parity is accepted, per ADR-0002).

Usage:  python parity_harness.py [--rust <path-to-beast-check.exe>]
Exit 0 = all parity checks pass.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY_CLI = [sys.executable, "-m", "beast_check.cli"]
RUST_CLI = [str((HERE / ".." / ".." / "target" / "release" / "beast-check.exe").resolve())]

VOLATILE_KEYS = {
    "created_utc", "started_utc", "finished_utc", "duration_s", "digest",
    "hostname", "config_sha256", "tool_version", "runtime", "collected_at",
    "stdout_path", "stderr_path", "manifest", "directory",
}


def strip(obj):
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    return obj


def run(cmd, args, out: Path):
    r = subprocess.run(cmd + args + ["--out", str(out)],
                       capture_output=True, text=True)
    data = json.loads(out.read_text()) if out.exists() else {"_rc": r.returncode}
    return r.returncode, data


def check(name: str, args_py, args_rs, tmp: Path,
          extra_py=None, extra_rs=None) -> bool:
    out_py = tmp / f"py-{name}.json"
    out_rs = tmp / f"rs-{name}.json"
    rc_py, d_py = run(PY_CLI, args_py, out_py)
    rc_rs, d_rs = run(RUST_CLI, args_rs, out_rs)
    a, b = strip(d_py), strip(d_rs)
    ok = (rc_py == rc_rs) and (a == b)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  (rc {rc_py}/{rc_rs})")
    if not ok:
        print("  py:", json.dumps(a)[:400])
        print("  rs:", json.dumps(b)[:400])
    return ok


def main() -> int:
    rust = sys.argv[sys.argv.index("--rust") + 1] if "--rust" in sys.argv else None
    global RUST_CLI
    if rust:
        RUST_CLI = [rust]
    tmp = Path(tempfile.mkdtemp(prefix="beast-parity-"))
    results = []

    # 1. metrics-schema
    results.append(check("metrics-schema", ["metrics-schema"], ["metrics-schema"], tmp))

    # 2. validate-config on a repo config
    cfg = HERE / "configs" / "matrix" / "01-win-qwen.json"
    results.append(check("validate-config", ["validate-config", "--config", str(cfg)],
                         ["validate-config", "--config", str(cfg)], tmp))

    # 3. verify-models on an identical tmp fixture
    mdir = tmp / "models"
    mdir.mkdir()
    (mdir / "m-00001-of-00002.gguf").write_bytes(b"GGUF" + b"\0" * 60)
    (mdir / "m-00002-of-00002.gguf").write_bytes(b"GGUF" + b"\0" * 60)
    man = tmp / "manifest.json"
    man.write_text(json.dumps({
        "name": "parity-fake",
        "source": {"local_path": str(mdir)},
        "shards": {"m-00001-of-00002.gguf": 64, "m-00002-of-00002.gguf": 64},
    }))
    results.append(check("verify-models", ["verify-models", "--manifest", str(man), "--dir", str(mdir)],
                         ["verify-models", "--manifest", str(man), "--dir", str(mdir)], tmp))

    # 4. verify-models incomplete (gate state parity)
    mdir2 = tmp / "models2"
    mdir2.mkdir()
    (mdir2 / "m-00001-of-00002.gguf").write_bytes(b"GGUF" + b"\0" * 60)
    man2 = tmp / "manifest2.json"
    man2.write_text(json.dumps({
        "name": "parity-fake2",
        "source": {"local_path": str(mdir2)},
        "shards": {"m-00001-of-00002.gguf": 64, "m-00002-of-00002.gguf": 64},
    }))
    rc_py, d_py = run(PY_CLI, ["verify-models", "--manifest", str(man2), "--dir", str(mdir2)], tmp / "py-inc.json")
    rc_rs, d_rs = run(RUST_CLI, ["verify-models", "--manifest", str(man2), "--dir", str(mdir2)], tmp / "rs-inc.json")
    ok = rc_py == rc_rs and strip(d_py) == strip(d_rs)
    print(f"{'PASS' if ok else 'FAIL'}  verify-models-incomplete (rc {rc_py}/{rc_rs})")
    results.append(ok)

    # 5. dry-run plan on an identical fake config
    fixture = tmp / "fixture.json"
    fixture.write_text(json.dumps([
        {"model_filename": "fake.gguf", "n_prompt": 512, "n_gen": 0,
         "avg_ts": 500.0, "stddev_ts": 5.0, "n_batch": 2048, "n_ubatch": 512,
         "n_threads": 8, "n_gpu_layers": 99, "n_cpu_moe": 0, "split_mode": "layer",
         "load_mode": "auto", "lazy_mode": "auto", "type_k": "f16", "type_v": "f16",
         "backends": "CUDA", "cpu_info": "x", "gpu_info": "y", "build_commit": "z",
         "model_type": "T", "n_depth": 0, "avg_ns": 1, "stddev_ns": 1},
        {"model_filename": "fake.gguf", "n_prompt": 0, "n_gen": 128,
         "avg_ts": 25.0, "stddev_ts": 0.25, "n_batch": 2048, "n_ubatch": 512,
         "n_threads": 8, "n_gpu_layers": 99, "n_cpu_moe": 0, "split_mode": "layer",
         "load_mode": "auto", "lazy_mode": "auto", "type_k": "f16", "type_v": "f16",
         "backends": "CUDA", "cpu_info": "x", "gpu_info": "y", "build_commit": "z",
         "model_type": "T", "n_depth": 0, "avg_ns": 1, "stddev_ns": 1},
    ]))
    cmd_exe = r"C:\Windows\System32\cmd.exe"
    # dry-plan config: repetitions=2 exercises -r injection (argv parity)
    cfg_dry = tmp / "cfg-dry.json"
    cfg_dry.write_text(json.dumps({
        "name": "parity-dry", "engine": "llama-bench", "binary": cmd_exe,
        "model_args": ["/C", "type", str(fixture)],
        "profiles": {"cold": {"repetitions": 2}}, "timeout_s": 60,
    }))
    # real-run config: repetitions=1 so `cmd /C type` exits 0 (no -r tokens)
    cfg_fake = tmp / "cfg-fake.json"
    cfg_fake.write_text(json.dumps({
        "name": "parity-run", "engine": "llama-bench", "binary": cmd_exe,
        "model_args": ["/C", "type", str(fixture)],
        "profiles": {"cold": {"repetitions": 1}}, "timeout_s": 60,
    }))
    dry_args = ["run", "--config", str(cfg_dry), "--profile", "cold",
                "--dry-run", "--no-omlx-probe"]
    rc_py, d_py = run(PY_CLI, dry_args, tmp / "py-dry.json")
    rc_rs, d_rs = run(RUST_CLI, dry_args, tmp / "rs-dry.json")
    keep = {"dry_run", "engine", "profile", "argv", "timeout_s", "settle_s", "pre_actions"}
    a = {k: strip(d_py.get(k)) for k in keep}
    b = {k: strip(d_rs.get(k)) for k in keep}
    ok = rc_py == rc_rs and a == b
    print(f"{'PASS' if ok else 'FAIL'}  run-dry-plan (rc {rc_py}/{rc_rs})")
    if not ok:
        print("  py:", json.dumps(a)[:300])
        print("  rs:", json.dumps(b)[:300])
    results.append(ok)

    # 6. real run with fake engine (owner-approved) -> metrics parity
    run_args = ["run", "--config", str(cfg_fake), "--profile", "cold", "--owner-approved",
                "--results-dir", str(tmp / "r")]
    rc_py, d_py = run(PY_CLI, run_args, tmp / "py-run.json")
    rc_rs, d_rs = run(RUST_CLI, run_args, tmp / "rs-run.json")
    keep = {"status", "metrics"}
    a = {k: strip(d_py.get(k)) for k in keep}
    b = {k: strip(d_rs.get(k)) for k in keep}
    a["returncode"] = strip(d_py.get("run", {}).get("returncode"))
    b["returncode"] = strip(d_rs.get("run", {}).get("returncode"))
    ok = rc_py == rc_rs and a == b
    print(f"{'PASS' if ok else 'FAIL'}  run-fake-engine (rc {rc_py}/{rc_rs})")
    if not ok:
        print("  py:", json.dumps(a)[:300])
        print("  rs:", json.dumps(b)[:300])
    results.append(ok)

    # 7. models discovery parity (machine state identical for both)
    results.append(check("models", ["models"], ["models"], tmp))

    # 8. discover parity
    results.append(check("discover", ["discover"], ["discover"], tmp))

    shutil.rmtree(tmp, ignore_errors=True)
    passed = sum(results)
    print(f"\nPARITY: {passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())