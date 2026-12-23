"""Dump per-tensor byte sizes from DeepSeek GGUF shards using the pinned
repo's own gguf-py GGUFReader (research tool; reference repo unmodified).

Usage: python gguf_tensor_dump.py <dir-with-shards> [--out json]

Groups tensors by layer (blk.N.) and category (attn / experts / shared /
embedding / small / other), prints a per-layer table and category totals,
and writes JSON. Byte sizes come from ReaderTensor.n_bytes (the reader's
own accounting), not hand-rolled type tables.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

PINNED = Path(r"C:\Beast\llama.cpp\gguf-py")
sys.path.insert(0, str(PINNED))

from gguf.gguf_reader import GGUFReader  # noqa: E402


def category(name: str) -> str:
    if ".attn_" in name or "indexer" in name or "compressor" in name \
            or "attn_sinks" in name or "attn_output" in name:
        return "attn"
    if "_exps." in name or name.endswith("_exps.weight"):
        return "experts"
    if "shexp" in name:
        return "shared"
    if "engram" in name or "token_embd" in name or name.startswith("output") \
            or "embd" in name:
        return "embedding"
    if "hc_" in name or "norm" in name or "gate_inp" in name or "exp_probs" in name:
        return "small"
    return "other"


def layer_of(name: str):
    if name.startswith("blk."):
        try:
            return int(name.split(".")[1])
        except ValueError:
            return None
    return None


def main():
    d = Path(sys.argv[1])
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    shards = sorted(d.glob("*-of-*.gguf")) or sorted(d.glob("*.gguf"))
    per_layer = defaultdict(lambda: defaultdict(int))
    per_cat = defaultdict(int)
    per_type = defaultdict(int)
    n_tensors = 0
    for sh in shards:
        reader = GGUFReader(sh)
        for t in reader.tensors:
            n_tensors += 1
            nb = int(t.n_bytes)
            per_type[str(t.tensor_type)] += nb
            per_cat[category(t.name)] += nb
            L = layer_of(t.name)
            if L is not None:
                per_layer[L][category(t.name)] += nb
    result = {
        "shards": [s.name for s in shards],
        "n_tensors": n_tensors,
        "per_layer_mb": {
            str(L): {c: round(v / 1e6, 1) for c, v in sorted(cats.items())}
            for L, cats in sorted(per_layer.items())
        },
        "per_category_mb": {c: round(v / 1e6, 1) for c, v in sorted(per_cat.items())},
        "per_type_mb": {k: round(v / 1e6, 1) for k, v in sorted(per_type.items())},
        "total_bytes": sum(per_cat.values()),
    }
    print(json.dumps(result, indent=1))
    if out:
        Path(out).write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()