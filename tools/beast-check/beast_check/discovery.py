"""Reference binary discovery.

Searches, in order: explicitly configured paths, the pinned llama.cpp build
directory, PATH, and a few common install locations. Reports found/absent per
engine with the resolved path (or null) and evidence. Never installs anything.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

# Known reference locations (Project Beast environment).
PINNED_LLAMA_BIN = Path(r"C:\Beast\llama.cpp\build-beast-cu135-fixed\bin\Release")

ENGINES = {
    "llama-bench": ["llama-bench.exe", "llama-bench"],
    "llama-server": ["llama-server.exe", "llama-server"],
    "llama-cli": ["llama-cli.exe", "llama-cli"],
    "strata": ["strata", "strata.exe", "strata-cli"],
}

STRATA_EXTRA_DIRS = [
    Path.home() / ".local/bin",
    Path("/opt/homebrew/bin"),
    Path("/usr/local/bin"),
]

# Owner-used Strata installation locations observed on this machine (M1A
# correction pass, 2026-12-17). Existence of these paths does NOT imply a
# usable installation — see strata_install_status(). Module-level so tests
# can patch them.
STRATA_APPDATA = Path(os.environ.get("LOCALAPPDATA", "")) / "Strata"
STRATA_HOME = Path.home() / ".strata"
STRATA_CONTROL_CANDIDATES = [Path(r"D:\Program Files\Strata\control")]
STRATA_MODELS_DIR = Path.home() / "Documents" / "Strata" / "models"


def strata_engine_candidates() -> list[Path]:
    """All strata.exe under the Strata components dir (newest last)."""
    comps = STRATA_APPDATA / "components" / "engine"
    if not comps.is_dir():
        return []
    found = []
    for d in sorted(comps.iterdir()):
        exe = d / "strata.exe"
        if exe.is_file():
            found.append(exe)
    return found


def strata_install_status() -> dict:
    """Honest completeness report for the local Strata installation.

    A benchmark-capable install needs: engine binary, control plane
    (server.py + bundled python, per the run-*.bat convention), and model
    packs. Any missing piece => not benchmark-capable; we never install.
    """
    status: dict = {"engine": None, "engine_version": None,
                    "control_plane": None, "models": None,
                    "benchmark_capable": False, "notes": []}
    engines = strata_engine_candidates()
    if engines:
        status["engine"] = str(engines[-1])
        build = engines[-1].parent / "BUILD.json"
        if build.is_file():
            import json
            try:
                status["engine_version"] = json.loads(
                    build.read_text(encoding="utf-8")).get("version")
            except (json.JSONDecodeError, OSError):
                pass
    else:
        status["notes"].append(
            "no strata.exe under %LOCALAPPDATA%\\Strata\\components\\engine")

    # control plane: the run-*.bat convention references a control dir; the
    # historical one on this machine was D:\Program Files\Strata\control.
    for bat in (STRATA_APPDATA / "install").glob("run-*.bat"):
        status["notes"].append(f"run script found: {bat} (verify its cwd target "
                               "exists before trusting it)")
    ctrl = next((c for c in STRATA_CONTROL_CANDIDATES
                 if (c / "serve" / "server.py").is_file()), None)
    status["control_plane"] = str(ctrl) if ctrl else None
    if ctrl is None:
        status["notes"].append("control plane (serve/server.py) not found at any "
                               "known location")

    models_dir = STRATA_MODELS_DIR
    if models_dir.is_dir() and any(models_dir.rglob("*.gguf")):
        status["models"] = str(models_dir)
    else:
        status["models"] = None
        status["notes"].append("no Strata model packs under Documents\\Strata\\models")

    status["benchmark_capable"] = bool(
        status["engine"] and status["control_plane"] and status["models"])
    return status


@dataclass
class EngineStatus:
    engine: str
    found: bool
    path: str | None
    source: str | None      # where it was found
    version: str | None     # only if --version is safe+fast; else None


def _version_of(path: str) -> str | None:
    """Best-effort version probe. Guarded: 5s timeout, output truncated."""
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True,
                             timeout=5)
        text = (out.stdout or out.stderr).strip().splitlines()
        return text[0][:200] if text else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def discover(engine: str, extra_paths: list[str] | None = None,
             probe_version: bool = False) -> EngineStatus:
    if engine not in ENGINES:
        raise ValueError(f"unknown engine '{engine}' (known: {sorted(ENGINES)})")
    names = ENGINES[engine]

    candidates: list[tuple[str, str]] = []  # (path, source)
    for p in extra_paths or []:
        candidates.append((str(Path(p) / names[0]), "configured"))
    if engine.startswith("llama"):
        for n in names:
            candidates.append((str(PINNED_LLAMA_BIN / n), "pinned-build-dir"))
    for n in names:
        w = shutil.which(n)
        if w:
            candidates.append((w, "PATH"))
    for d in STRATA_EXTRA_DIRS:
        for n in names:
            candidates.append((str(d / n), "common-install-dir"))

    for path, source in candidates:
        if os.path.isfile(path):
            return EngineStatus(engine, True, path, source,
                                _version_of(path) if probe_version else None)
    return EngineStatus(engine, False, None, None, None)


def discover_all(extra_paths: dict[str, list[str]] | None = None) -> dict:
    extra_paths = extra_paths or {}
    out = {
        e: discover(e, extra_paths.get(e), probe_version=False).__dict__
        for e in ENGINES
    }
    out["strata_install_status"] = strata_install_status()
    out["local_models"] = find_local_models()
    return out


# ---------- local model discovery (M1A correction pass) ----------

HF_HUB_CACHES = [
    Path.home() / ".cache" / "huggingface" / "hub",
    Path(os.environ.get("HF_HOME", "")) / "hub" if os.environ.get("HF_HOME") else None,
]

BEAST_MODEL_DIRS = [
    Path(r"C:\Beast\models"),
]


def find_local_models(patterns: list[str] | None = None) -> list[dict]:
    """Scan known HF hub caches and C:\\Beast\\models for GGUF files.

    Read-only directory listing; never downloads. Returns entries with path,
    size, and (for HF snapshots) the snapshot revision directory.
    """
    patterns = patterns or ["*.gguf"]
    results: list[dict] = []
    seen: set[str] = set()

    def scan(root: Path, revision: str | None) -> None:
        if not root.is_dir():
            return
        for pat in patterns:
            for p in root.rglob(pat):
                key = str(p).lower()
                if key in seen or not p.is_file():
                    continue
                seen.add(key)
                results.append({
                    "path": str(p),
                    "size_bytes": p.stat().st_size,
                    "revision": revision,
                    "root": str(root),
                })

    for hub in HF_HUB_CACHES:
        if not hub:
            continue
        for model_dir in hub.glob("models--*"):
            snaps = model_dir / "snapshots"
            if not snaps.is_dir():
                continue
            for snap in snaps.iterdir():
                scan(snap, snap.name)
    for d in BEAST_MODEL_DIRS:
        scan(d, None)
    results.sort(key=lambda r: r["path"])
    return results


_SNAPSHOT_RE = re.compile(r"^[0-9a-f]{40}$")


def find_hf_snapshot(glob_pattern: str) -> list[dict]:
    """Find HF hub snapshot dirs whose name matches a 40-hex revision and
    contain files matching glob_pattern. Returns [{snapshot, revision, files}].
    """
    out = []
    for hub in HF_HUB_CACHES:
        if not hub or not hub.is_dir():
            continue
        for model_dir in hub.glob("models--*"):
            snaps = model_dir / "snapshots"
            if not snaps.is_dir():
                continue
            for snap in snaps.iterdir():
                if not snap.is_dir() or not _SNAPSHOT_RE.match(snap.name):
                    continue
                files = [str(f.relative_to(snap)) for f in snap.rglob(glob_pattern)]
                if files:
                    out.append({
                        "model_repo": model_dir.name,
                        "snapshot": str(snap),
                        "revision": snap.name,
                        "files": sorted(files),
                    })
    return out