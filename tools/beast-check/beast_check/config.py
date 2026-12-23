"""Benchmark configuration loading and validation.

Config schema (JSON):
{
  "name": str,                     required, unique run label
  "engine": "llama-bench" | "llama-server" | "strata",   required
  "binary": str | null,            optional explicit path; else discovery
  "model_manifest": str | null,    optional path to a manifests/*.json to verify first
  "model_args": [str],             args with optional {model} placeholder
  "profiles": {
     "cold": {"repetitions": int, "pre_actions": [str], "settle_s": float},
     "warm": {...}
  },
  "timeout_s": float,              default 3600
  "env": {str: str},               extra env for the subprocess
  "notes": str
}

Validation is structural + cross-referential; it never runs anything.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ENGINES = {"llama-bench", "llama-server", "strata"}
_PROFILE_NAME = re.compile(r"^[a-z0-9_-]+$")


class ConfigError(ValueError):
    pass


@dataclass
class Profile:
    name: str
    repetitions: int = 1
    pre_actions: list[str] = field(default_factory=list)
    settle_s: float = 0.0


@dataclass
class BenchConfig:
    name: str
    engine: str
    binary: str | None
    model_manifest: str | None
    model_args: list[str]
    profiles: dict[str, Profile]
    timeout_s: float
    env: dict[str, str]
    notes: str
    source_path: str | None = None

    def resolve_model(self, model_path: str) -> list[str]:
        return [a.replace("{model}", model_path) for a in self.model_args]

    def base_dir(self) -> Path:
        return Path(self.source_path).parent if self.source_path else Path(".")

    def resolve_path(self, p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (self.base_dir() / pp)

    def manifest_path(self) -> Path | None:
        return self.resolve_path(self.model_manifest) if self.model_manifest else None


def load_config(path: str | Path) -> BenchConfig:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"config not found: {path}")
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config {path}: invalid JSON: {exc}") from exc
    return validate(data, source_path=str(path))


def validate(data: dict, source_path: str | None = None) -> BenchConfig:
    errs: list[str] = []

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        errs.append("'name' must be a non-empty string")
        name = "<unnamed>"

    engine = data.get("engine")
    if engine not in ENGINES:
        errs.append(f"'engine' must be one of {sorted(ENGINES)}, got {engine!r}")
        engine = "llama-bench"

    # Relative binary/manifest/prompt paths resolve against the config file's
    # directory (configs live in configs/matrix/, manifests in manifests/).
    base = Path(source_path).parent if source_path else Path(".")

    def _resolve(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (base / pp)

    binary = data.get("binary")
    if binary is not None:
        if not isinstance(binary, str) or not binary:
            errs.append("'binary' must be a non-empty string or null")
            binary = None
        elif not _resolve(binary).is_file():
            errs.append(f"'binary' path does not exist: {binary}")

    manifest = data.get("model_manifest")
    if manifest is not None:
        if not isinstance(manifest, str):
            errs.append("'model_manifest' must be a string or null")
            manifest = None
        elif not _resolve(manifest).is_file():
            errs.append(f"'model_manifest' path does not exist: {manifest}")

    model_args = data.get("model_args", [])
    if not isinstance(model_args, list) or not all(isinstance(a, str) for a in model_args):
        errs.append("'model_args' must be a list of strings")
        model_args = []

    timeout_s = data.get("timeout_s", 3600)
    if not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
        errs.append("'timeout_s' must be a positive number")
        timeout_s = 3600

    env = data.get("env", {})
    if not isinstance(env, dict) or not all(
            isinstance(k, str) and isinstance(v, (str, int, float))
            for k, v in env.items()):
        errs.append("'env' must be an object of string->scalar")
        env = {}

    profiles_raw = data.get("profiles", {})
    if not isinstance(profiles_raw, dict) or not profiles_raw:
        errs.append("'profiles' must be a non-empty object")
        profiles_raw = {}
    profiles: dict[str, Profile] = {}
    for pname, praw in profiles_raw.items():
        if not _PROFILE_NAME.match(pname):
            errs.append(f"profile name invalid: {pname!r} (^[a-z0-9_-]+$)")
            continue
        if not isinstance(praw, dict):
            errs.append(f"profile {pname}: must be an object")
            continue
        reps = praw.get("repetitions", 1)
        if not isinstance(reps, int) or reps < 1:
            errs.append(f"profile {pname}: 'repetitions' must be a positive int")
            reps = 1
        settle = praw.get("settle_s", 0.0)
        if not isinstance(settle, (int, float)) or settle < 0:
            errs.append(f"profile {pname}: 'settle_s' must be >= 0")
            settle = 0.0
        pre = praw.get("pre_actions", [])
        if not isinstance(pre, list) or not all(isinstance(a, str) for a in pre):
            errs.append(f"profile {pname}: 'pre_actions' must be a list of strings")
            pre = []
        profiles[pname] = Profile(pname, reps, pre, float(settle))

    # workload prompt file (optional; matrix configs declare one)
    workload = data.get("workload")
    if workload is not None:
        if not isinstance(workload, dict):
            errs.append("'workload' must be an object or null")
        else:
            pf = workload.get("prompt_file")
            if pf is not None:
                base_w = Path(source_path).parent if source_path else Path(".")
                pfp = Path(pf) if Path(pf).is_absolute() else base_w / pf
                if not pfp.is_file():
                    errs.append(f"workload prompt_file does not exist: {pf}")

    if errs:
        raise ConfigError("config validation failed:\n- " + "\n- ".join(errs))

    return BenchConfig(
        name=name, engine=engine, binary=binary, model_manifest=manifest,
        model_args=model_args, profiles=profiles, timeout_s=float(timeout_s),
        env={k: str(v) for k, v in env.items()},
        notes=data.get("notes", ""), source_path=source_path,
    )