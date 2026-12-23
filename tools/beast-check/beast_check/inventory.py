"""Hardware inventory collection.

Windows: CIM queries + nvidia-smi (lightweight, no model contact).
macOS/other: best-effort; every field that cannot be collected is explicitly
marked with "unavailable" plus a reason — never omitted silently.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone


def _run(cmd: list[str], timeout: int = 30) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if out.returncode == 0:
            return out.stdout
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _powershell_json(script: str) -> list[dict] | None:
    raw = _run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script])
    if raw is None:
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        return None


def collect_windows() -> dict:
    inv: dict = {"platform": "windows"}
    cpu = _powershell_json(
        "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,"
        "NumberOfLogicalProcessors | ConvertTo-Json"
    )
    inv["cpu"] = cpu[0] if cpu else "unavailable: CIM query failed"

    ram = _powershell_json(
        "$os=Get-CimInstance Win32_OperatingSystem; "
        "[pscustomobject]@{TotalGB=[math]::Round($os.TotalVisibleMemorySize/1MB,1);"
        "FreeGB=[math]::Round($os.FreePhysicalMemory/1MB,1)} | ConvertTo-Json"
    )
    inv["ram"] = ram[0] if ram else "unavailable: CIM query failed"

    mem = _powershell_json(
        "Get-CimInstance Win32_PhysicalMemory | Select-Object Manufacturer,"
        "Capacity,Speed,ConfiguredClockSpeed | ConvertTo-Json"
    )
    inv["memory_modules"] = mem if mem else "unavailable: CIM query failed"

    gpus = _run([
        "nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader",
    ])
    inv["gpu"] = [line.strip() for line in gpus.strip().splitlines()] if gpus \
        else "unavailable: nvidia-smi not found or failed"

    disks = _powershell_json(
        "Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType,Size | "
        "ConvertTo-Json"
    )
    inv["disks"] = disks if disks else "unavailable: CIM query failed"

    nics = _powershell_json(
        "Get-NetAdapter -Physical | Select-Object Name,LinkSpeed,Status | "
        "ConvertTo-Json"
    )
    inv["nics"] = nics if nics else "unavailable: CIM query failed"

    os_ = _powershell_json(
        "Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,"
        "BuildNumber | ConvertTo-Json"
    )
    inv["os"] = os_[0] if os_ else "unavailable: CIM query failed"
    return inv


def collect_other() -> dict:
    inv: dict = {"platform": sys.platform}
    inv["machine"] = platform.machine()
    inv["note"] = ("full inventory for non-Windows platforms is best-effort; "
                   "missing fields are marked unavailable")
    for field, cmd in {
        "cpu": ["sysctl", "-n", "machdep.cpu.brand_string"],
        "mem_gb": ["sysctl", "-n", "hw.memsize"],
        "os": ["sw_vers", "-productVersion"],
    }.items():
        if shutil.which(cmd[0]) is None:
            inv[field] = f"unavailable: {cmd[0]} not on PATH ({sys.platform})"
        else:
            inv[field] = _run(cmd) or f"unavailable: {' '.join(cmd)} failed"
    return inv


def collect() -> dict:
    return {
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "hostname": platform.node(),
        "inventory": collect_windows() if sys.platform == "win32" else collect_other(),
    }


def digest(inv: dict) -> str:
    import hashlib
    return hashlib.sha256(
        json.dumps(inv, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]