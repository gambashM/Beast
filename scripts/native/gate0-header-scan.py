"""Gate 0 (GATE 0 audit): header-only GGUF scan of the local
DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS shards.

READ-ONLY. Parses ONLY the GGUF header/metadata/tensor-info regions via the
pinned repo's own gguf-py GGUFReader (np.memmap; tensor DATA is never read,
never hashed, never loaded). Produces the machine-readable tensor + metadata
contract for docs/native/DEEPSEEK41-SPEC.md.

Usage:
  python gate0-header-scan.py <dir-with-shards> --out <json-path>

Output JSON:
  { shards: [...], general: {...}, metadata: {...}, tensors: [
      {name, type, shape, nbytes, shard, offset} ] }

Metadata policy: scalars recorded verbatim; arrays recorded as
{__array: type, len, first8}; tokenizer vocab/merges summarized by length
only (huge, not needed for the kernel contract).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PINNED = Path(r"C:\Beast\llama.cpp\gguf-py")
sys.path.insert(0, str(PINNED))

from gguf.gguf_reader import GGUFReader  # noqa: E402

# Metadata keys whose values are huge token tables: summarize only.
BIG_KEYS = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges",
            "tokenizer.ggml.token_type", "tokenizer.ggml.scores",
            "deepseek41.engram.token_map")


def summarize_value(field):
    """Summarize a gguf-py ReaderField: scalars verbatim, arrays as
    {__array, len, first8}. Never dumps huge token tables."""
    v = field.contents()
    if isinstance(v, list):
        first = v[:8]
        try:
            first = [int(x) if isinstance(x, (int, float)) else str(x)[:40] for x in first]
        except Exception:
            first = ["<unrepresentable>"]
        return {"__array": True, "len": len(v), "first8": first}
    if hasattr(v, "item"):  # numpy scalar
        try:
            return v.item()
        except Exception:
            return str(v)
    return v


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[2] != "--out":
        print(__doc__)
        return 2
    d = Path(sys.argv[1])
    out = Path(sys.argv[3])
    shards = sorted(d.glob("*-of-*.gguf"))
    if not shards:
        print(f"no shards in {d}", file=sys.stderr)
        return 1

    tensors = []
    meta = {}
    for sh in shards:
        reader = GGUFReader(sh)
        for t in reader.tensors:
            tensors.append({
                "name": t.name,
                "type": str(t.tensor_type),
                "shape": [int(x) for x in t.shape],  # ggml order
                "nbytes": int(t.n_bytes),
                "shard": sh.name,
                # absolute byte offset of tensor data within the shard file.
                # gguf-py's ReaderTensor.data_offset is ALREADY absolute
                # (gguf_reader.py: data_offs = start_offs + offset_tensor[0],
                # and .data reads at it). Do NOT add reader.data_offset here —
                # that double-counts the data-section base (BUG fixed
                # 2026-12-20: every table offset was high by a per-shard
                # constant, caught by the engine weight-access smoke test).
                "offset": int(t.data_offset),
            })
        if sh == shards[0]:  # metadata lives in shard 1 (splitter keeps it there)
            for k, f in reader.fields.items():
                try:
                    meta[k] = summarize_value(f)
                except Exception as e:  # keep the scan resilient
                    meta[k] = {"__error": str(e)}

    general = {k: meta.get(k) for k in (
        "general.name", "general.architecture", "general.file_type",
        "general.quantization_version", "general.alignment",
    )}
    result = {
        "shards": [s.name for s in shards],
        "general": general,
        "metadata": meta,
        "n_tensors": len(tensors),
        "total_tensor_bytes": sum(t["nbytes"] for t in tensors),
        "tensors": tensors,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {out} : {len(tensors)} tensors, "
          f"{result['total_tensor_bytes']/2**30:.2f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
