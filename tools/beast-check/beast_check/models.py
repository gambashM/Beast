"""GGUF model manifest verification.

A manifest declares the expected shards (filename -> exact byte size) for a
model directory. Verification checks: presence, exact size, GGUF magic
("GGUF" at offset 0), split-count consistency, and download activity
(.lock/.incomplete files). Read-only; never downloads anything.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

GGUF_MAGIC = b"GGUF"
_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


@dataclass
class ShardStatus:
    name: str
    expected_bytes: int | None
    actual_bytes: int | None
    present: bool
    magic_ok: bool | None          # None = not checked (absent)
    state: str                     # complete | size_mismatch | corrupt_header | missing
    downloading: bool = False
    sha256_ok: bool | None = None      # None = not requested
    sha256_actual: str | None = None


@dataclass
class VerifyResult:
    manifest: str
    directory: str
    shards: list[ShardStatus] = field(default_factory=list)
    complete: bool = False
    download_active: bool = False
    notes: list[str] = field(default_factory=list)
    source: dict = field(default_factory=dict)     # repo/revision provenance
    verification_level: str = "size+magic"          # or "size+magic+sha256"

    def to_dict(self) -> dict:
        return {
            "manifest": self.manifest,
            "directory": self.directory,
            "complete": self.complete,
            "download_active": self.download_active,
            "verification_level": self.verification_level,
            "source": self.source,
            "notes": self.notes,
            "shards": [s.__dict__ for s in self.shards],
        }


def _shard_size(spec) -> int:
    """Manifest shard spec: plain int (size) or {size, sha256?} object."""
    if isinstance(spec, int):
        return spec
    if isinstance(spec, dict) and isinstance(spec.get("size"), int):
        return spec["size"]
    raise ValueError(f"shard spec must be int or {{size, sha256?}}: {spec!r}")


def _shard_sha256(spec) -> str | None:
    if isinstance(spec, dict):
        v = spec.get("sha256")
        return v if isinstance(v, str) and len(v) == 64 else None
    return None


def load_manifest(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("name", "shards"):
        if key not in data:
            raise ValueError(f"manifest {path}: missing required key '{key}'")
    if not isinstance(data["shards"], dict) or not data["shards"]:
        raise ValueError(f"manifest {path}: 'shards' must be a non-empty object")
    for name, spec in data["shards"].items():
        if _shard_size(spec) <= 0:
            raise ValueError(f"manifest {path}: shard '{name}' size must be positive")
    return data


def _check_download_activity(directory: Path) -> bool:
    for pattern in ("*.lock", "*.incomplete"):
        if any(directory.rglob(pattern)):
            return True
    return False


def _sha256_of(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(manifest_path: str | Path, directory: str | Path,
           check_magic: bool = True, checksums: bool = False) -> VerifyResult:
    """Verify a model directory against a manifest.

    - Exact file sizes are always checked.
    - GGUF magic is checked by default (4-byte read; cheap).
    - SHA-256 only when `checksums=True` (expensive on multi-GB files; the
      manifest must declare expected hashes). Size checks are NOT checksum
      verification — the result records which level ran.
    - Nothing is ever downloaded or repaired.
    """
    manifest = load_manifest(manifest_path)
    directory = Path(directory)
    result = VerifyResult(manifest=str(manifest_path), directory=str(directory),
                          source=manifest.get("source", {}),
                          verification_level="size+magic" if check_magic else "size")

    if not directory.is_dir():
        result.notes.append(f"directory does not exist: {directory}")
        return result

    result.download_active = _check_download_activity(directory)

    expected = manifest["shards"]
    on_disk = {p.name: p for p in directory.glob("*.gguf")}

    # split-count consistency: all shards must agree on "-of-NNNNN"
    totals = {m.group(2) for n in expected for m in [_SPLIT_RE.search(n)] if m}
    if len(totals) > 1:
        result.notes.append(f"manifest declares inconsistent split totals: {totals}")

    for name, spec in sorted(expected.items()):
        size = _shard_size(spec)
        want_sha = _shard_sha256(spec)
        st = ShardStatus(name=name, expected_bytes=size, actual_bytes=None,
                         present=False, magic_ok=None, state="missing")
        path = on_disk.get(name) or (directory / name)
        if path.is_file():
            st.present = True
            st.actual_bytes = path.stat().st_size
            if st.actual_bytes != size:
                st.state = "size_mismatch"
            elif check_magic:
                with open(path, "rb") as fh:
                    st.magic_ok = fh.read(4) == GGUF_MAGIC
                st.state = "complete" if st.magic_ok else "corrupt_header"
            else:
                st.state = "complete"
            if checksums and st.state == "complete":
                if want_sha is None:
                    result.notes.append(
                        f"{name}: checksums requested but manifest declares no "
                        f"sha256 for this shard")
                else:
                    st.sha256_actual = _sha256_of(path)
                    st.sha256_ok = st.sha256_actual == want_sha
                    if not st.sha256_ok:
                        st.state = "checksum_mismatch"
                        result.notes.append(f"{name}: SHA-256 mismatch")
        else:
            st.downloading = result.download_active and name in _partial_names(
                directory, expected)
        result.shards.append(st)

    if checksums:
        result.verification_level = "size+magic+sha256"
    result.complete = all(s.state == "complete" for s in result.shards)
    missing = [s.name for s in result.shards if s.state == "missing"]
    if missing:
        result.notes.append(
            f"{len(missing)} shard(s) missing"
            + (" (download activity detected — do not interrupt)"
               if result.download_active else ""))
    return result


def _partial_names(directory: Path, expected: dict[str, int]) -> set[str]:
    """Names of expected shards that have a sibling download artifact."""
    partial = set()
    for artifact in directory.rglob("*"):
        if artifact.suffix in (".lock", ".incomplete"):
            stem = artifact.name.split(".")[0]
            for name in expected:
                if name.startswith(stem):
                    partial.add(name)
    return partial