"""Preflight resource checks.

All checks are lightweight Windows-local diagnostics (file stats, OS queries,
optional single TCP probe). Nothing here loads a model or competes with oMLX:
the oMLX probe is one TCP connection attempt with a short timeout, and can be
disabled with --no-omlx-probe.
"""

from __future__ import annotations

import shutil
import socket
from dataclasses import dataclass, field

OMLX_HOST = "192.168.50.193"
OMLX_PORT = 8080

DEEPSEEK_DIR = r"C:\Beast\models\DeepSeek-1214"


@dataclass
class Check:
    name: str
    status: str          # pass | warn | fail | skipped | unknown
    detail: str
    severity: str = "info"   # info | warn | blocking


@dataclass
class PreflightResult:
    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(c.status == "fail" and c.severity == "blocking"
                       for c in self.checks)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "checks": [c.__dict__ for c in self.checks],
        }


def _ram_free_gb() -> float | None:
    try:
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat.ullAvailPhys / (1024**3)
    except Exception:
        pass
    return None


def check_ram_free(min_gb: float = 8.0) -> Check:
    free = _ram_free_gb()
    if free is None:
        return Check("ram_free", "skipped", "GlobalMemoryStatusEx unavailable", "info")
    if free >= min_gb:
        return Check("ram_free", "pass", f"{free:.1f} GiB available (min {min_gb})")
    return Check("ram_free", "warn",
                 f"{free:.1f} GiB available < {min_gb} GiB recommended", "warn")


def check_disk_free(path: str, min_gb: float = 5.0) -> Check:
    try:
        usage = shutil.disk_usage(path)
        free = usage.free / (1024**3)
        if free >= min_gb:
            return Check("disk_free", "pass",
                         f"{free:.1f} GiB free on {path} (min {min_gb})")
        return Check("disk_free", "warn",
                     f"{free:.1f} GiB free on {path} < {min_gb}", "warn")
    except OSError as exc:
        return Check("disk_free", "fail", str(exc), "blocking")


def check_download_active(path: str = DEEPSEEK_DIR) -> Check:
    """Detect in-progress DeepSeek downloads (.lock/.incomplete). Presence is a
    WARN for benchmark runs (I/O contention) and informational otherwise; we
    never touch the download."""
    from pathlib import Path
    p = Path(path)
    if not p.is_dir():
        return Check("download_active", "skipped", f"{path} not present", "info")
    artifacts = [a.name for a in p.rglob("*")
                 if a.suffix in (".lock", ".incomplete")]
    if artifacts:
        return Check("download_active", "warn",
                     f"{len(artifacts)} download artifact(s) under {path} — "
                     "do not interrupt; heavy I/O benchmarks contend with it",
                     "warn")
    return Check("download_active", "pass", "no download artifacts detected")


def check_omlx(host: str = OMLX_HOST, port: int = OMLX_PORT,
               timeout_s: float = 2.0) -> Check:
    """Single TCP connect attempt — a probe of the endpoint, nothing more.

    Tri-state by design (M1A review correction):
      - reachable  -> WARN: something is serving; treat oMLX as possibly
        active and avoid interfering workloads.
      - unreachable/timeout -> UNKNOWN: proves nothing. oMLX may be running
        with the port firewalled, the Mac may be asleep, or oMLX may be
        stopped. It also says nothing about available Mac memory. Never
        report 'pass' from an unreachable endpoint.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return Check("omlx_reachable", "warn",
                         f"{host}:{port} accepted a connection — oMLX may be active; "
                         "avoid GPU/Mac-heavy workloads", "warn")
    except (OSError, TimeoutError):
        return Check("omlx_reachable", "unknown",
                     f"{host}:{port} not reachable — UNKNOWN: oMLX state and Mac "
                     "free memory cannot be inferred from this; owner must confirm "
                     "idle state before Mac-side or interfering workloads")


def check_mac_memory() -> Check:
    """Mac free-memory state. beast-check has no authenticated Mac channel;
    this is always UNKNOWN until an owner-confirmed idle window or a future
    node agent exists (M1A review correction)."""
    return Check("mac_memory", "unknown",
                 "UNKNOWN: no Mac-side channel from this node; owner must confirm "
                 "oMLX stopped + free memory before Mac-side benchmarks")


def run_preflight(model_paths: list[str] = [], binaries: list[str] = [],
                  min_ram_gb: float = 8.0, omlx_probe: bool = True) -> PreflightResult:
    result = PreflightResult()
    result.checks.append(check_ram_free(min_ram_gb))
    result.checks.append(check_disk_free("."))
    result.checks.append(check_download_active())
    if omlx_probe:
        result.checks.append(check_omlx())
        result.checks.append(check_mac_memory())
    for mp in model_paths:
        from pathlib import Path
        if Path(mp).exists():
            result.checks.append(Check(f"model:{mp}", "pass", "path exists"))
        else:
            result.checks.append(Check(f"model:{mp}", "fail",
                                       "model path does not exist", "blocking"))
    for b in binaries:
        if shutil.which(b):
            result.checks.append(Check(f"binary:{b}", "pass", "on PATH"))
        else:
            result.checks.append(Check(f"binary:{b}", "warn",
                                       f"'{b}' not on PATH (may be discovered elsewhere)",
                                       "warn"))
    return result