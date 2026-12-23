"""Dry-run every matrix config and print a summary table (M1A correction pass).

Usage: python dryrun_matrix.py [path-to-beast-check-executable]
(default: the Python module CLI)
"""
import json
import subprocess
import sys
from pathlib import Path

EXE = ([sys.executable, "-m", "beast_check.cli"] if len(sys.argv) < 2
       else [sys.argv[1]])

for f in sorted(Path("configs/matrix").glob("*.json")):
    out = Path("results") / f"dryrun-{f.stem}.json"
    r = subprocess.run(
        EXE + ["run", "--config", str(f),
               "--profile", "cold", "--dry-run", "--out", str(out)],
        capture_output=True, text=True)
    d = json.loads(out.read_text()) if out.exists() else {}
    gate = d.get("model_gate") or {}
    err = (d.get("error") or "")[:70]
    print(f"{f.stem:32s} rc={r.returncode} dry={d.get('dry_run')} "
          f"engine={d.get('engine')} gate={gate.get('complete', 'n/a')} "
          f"preflight_ok={(d.get('preflight') or {}).get('ok', 'n/a')} err={err}")