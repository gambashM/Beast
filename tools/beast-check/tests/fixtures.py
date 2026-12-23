"""Shared test helpers: fixture data and a fake engine script.

Fixture llama-bench JSON is SYNTHETIC — constructed to match the field names
verified in the pinned source (tools/llama-bench/llama-bench.cpp get_fields()
:1569-1583). It is test data, not a measurement, and is labeled as such.
"""

import json
import os
import stat
import sys
import textwrap
from pathlib import Path

FAKE_BENCH_JSON = [
    {
        "build_commit": "TESTNOTACOMMIT",
        "build_number": 0,
        "cpu_info": "FakeCPU (test fixture)",
        "gpu_info": "FakeGPU (test fixture)",
        "backends": "CUDA",
        "model_filename": "fake-model.gguf",
        "model_type": "TESTM",
        "model_size": 1000,
        "model_n_params": 100,
        "n_batch": 2048,
        "n_ubatch": 512,
        "n_threads": 8,
        "cpu_mask": "0x0",
        "cpu_strict": 0,
        "poll": 50,
        "type_k": "f16",
        "type_v": "f16",
        "n_gpu_layers": 99,
        "n_cpu_moe": 0,
        "split_mode": "layer",
        "main_gpu": 0,
        "no_kv_offload": 0,
        "flash_attn": 1,
        "devices": "CUDA0",
        "tensor_split": "",
        "tensor_buft_overrides": "none",
        "load_mode": "auto",
        "lazy_mode": "auto",
        "embeddings": 0,
        "no_op_offload": 0,
        "no_host": 0,
        "repack": 0,
        "fit_target": 0,
        "fit_min_ctx": 0,
        "n_prompt": 512,
        "n_gen": 0,
        "n_depth": 0,
        "test_time": "2026-12-17 00:00:00",
        "avg_ns": 1000000,
        "stddev_ns": 10000,
        "avg_ts": 500.0,
        "stddev_ts": 5.0,
        "samples_ns": [1000000, 1000100],
        "samples_ts": [1, 2],
    },
    {
        "build_commit": "TESTNOTACOMMIT",
        "cpu_info": "FakeCPU (test fixture)",
        "gpu_info": "FakeGPU (test fixture)",
        "backends": "CUDA",
        "model_filename": "fake-model.gguf",
        "model_type": "TESTM",
        "n_batch": 2048,
        "n_ubatch": 512,
        "n_threads": 8,
        "type_k": "f16",
        "type_v": "f16",
        "n_gpu_layers": 99,
        "n_cpu_moe": 0,
        "split_mode": "layer",
        "load_mode": "auto",
        "lazy_mode": "auto",
        "n_prompt": 0,
        "n_gen": 128,
        "n_depth": 0,
        "avg_ns": 40000000,
        "stddev_ns": 400000,
        "avg_ts": 25.0,
        "stddev_ts": 0.25,
        "samples_ns": [40000000],
        "samples_ts": [1],
    },
]

FAKE_BENCH_STDOUT = (
    "ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8191 MiB):\n"
    "  Device 0: FakeGPU, compute capability 7.5\n"
    + json.dumps(FAKE_BENCH_JSON, indent=2)
)


def make_fake_engine_script(dirpath: Path, name: str = "fake-bench") -> str:
    """Create a cross-platform fake 'engine' that prints FAKE_BENCH_STDOUT."""
    script = dirpath / f"{name}.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        sys.stdout.write({FAKE_BENCH_STDOUT!r})
        sys.exit(0)
    """), encoding="utf-8")
    return str(script)


def make_slow_script(dirpath: Path, name: str = "slow-engine",
                     seconds: float = 30) -> str:
    script = dirpath / f"{name}.py"
    script.write_text(textwrap.dedent(f"""
        import time, sys
        sys.stderr.write("starting\\n")
        time.sleep({seconds})
        sys.stdout.write("done\\n")
    """), encoding="utf-8")
    return str(script)


def python_cmd(script: str) -> list[str]:
    return [sys.executable, script]


def gguf_file(path: Path, size: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"GGUF")
        fh.write(b"\x00" * (size - 4))