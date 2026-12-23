"""Subprocess orchestration with full command/environment recording,
timeout handling and cancellation.

Every run produces a RunResult whose to_dict() is embedded verbatim in the
result envelope (requirement: exact command and environment recording).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# Environment variables recorded verbatim (secrets are never recorded: this
# list is allowlist-based for inference-relevant vars, plus explicit extras).
RECORDED_ENV_KEYS = [
    "PATH", "CUDA_VISIBLE_DEVICES", "GGML_CUDA_FORCE_MMQ", "GGML_CUDA_FORCE_CUBLAS",
    "CUDA_LAUNCH_BLOCKING", "LLAMA_ARG_RPC", "GGML_RPC_NO_RDMA",
    "HWTHREADPOOL", "ZES_ENABLE_SYSMAN",
]


@dataclass
class RunResult:
    argv: list[str]
    cwd: str | None
    env: dict[str, str]
    started_utc: str
    finished_utc: str | None = None
    duration_s: float | None = None
    returncode: int | None = None
    timed_out: bool = False
    cancelled: bool = False
    stdout_path: str | None = None
    stderr_path: str | None = None
    exit_reason: str = "completed"   # completed | timeout | cancelled | spawn_error
    error: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "argv": self.argv,
            "cwd": self.cwd,
            "env": self.env,
            "started_utc": self.started_utc,
            "finished_utc": self.finished_utc,
            "duration_s": self.duration_s,
            "returncode": self.returncode,
            "timed_out": self.timed_out,
            "cancelled": self.cancelled,
            "stdout_path": self.stdout_path,
            "stderr_path": self.stderr_path,
            "exit_reason": self.exit_reason,
            "error": self.error,
            "extra": self.extra,
        }

    @property
    def ok(self) -> bool:
        return self.exit_reason == "completed" and self.returncode == 0


def recorded_env(overrides: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: os.environ[k] for k in RECORDED_ENV_KEYS if k in os.environ}
    if overrides:
        env.update({k: str(v) for k, v in overrides.items()})
    return env


def run(argv: list[str], cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float | None = None,
        logdir: str | Path | None = None,
        label: str = "run") -> RunResult:
    """Run a subprocess, capturing stdout/stderr to files under logdir.

    - timeout_s: on expiry the process is killed and exit_reason='timeout'.
    - KeyboardInterrupt: the process is killed and exit_reason='cancelled'.
    """
    started = datetime.now(timezone.utc)
    res = RunResult(argv=list(argv), cwd=str(cwd) if cwd else None,
                    env=env or {}, started_utc=started.isoformat(timespec="seconds"))

    logdir = Path(logdir) if logdir else None
    if logdir:
        logdir.mkdir(parents=True, exist_ok=True)
        stamp = started.strftime("%Y%m%dT%H%M%SZ")
        res.stdout_path = str(logdir / f"{label}.{stamp}.stdout.log")
        res.stderr_path = str(logdir / f"{label}.{stamp}.stderr.log")

    t0 = time.monotonic()
    try:
        with open(res.stdout_path, "wb") if res.stdout_path else _devnull() as out_f, \
             open(res.stderr_path, "wb") if res.stderr_path else _devnull() as err_f:
            proc = subprocess.Popen(
                argv, cwd=cwd, stdout=out_f, stderr=err_f,
                stdin=subprocess.DEVNULL,
                env={**os.environ, **(env or {})} if env else None,
            )
            try:
                res.returncode = proc.wait(timeout=timeout_s)
                res.exit_reason = "completed"
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=30)
                res.timed_out = True
                res.exit_reason = "timeout"
                res.returncode = proc.returncode
    except KeyboardInterrupt:
        # Popen may not exist yet; nothing to kill in that case.
        try:
            proc.kill()
            proc.wait(timeout=30)
        except Exception:
            pass
        res.cancelled = True
        res.exit_reason = "cancelled"
    except OSError as exc:
        res.exit_reason = "spawn_error"
        res.error = str(exc)
    finally:
        res.duration_s = round(time.monotonic() - t0, 3)
        res.finished_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return res


class _devnull:
    """Minimal writable-null stand-in when no log files are requested."""
    def __enter__(self):
        self._f = open(os.devnull, "wb")
        return self._f
    def __exit__(self, *a):
        self._f.close()
        return False


def write_envelope(path: str | Path, envelope: dict) -> None:
    Path(path).write_text(json.dumps(envelope, indent=2, default=str),
                          encoding="utf-8")