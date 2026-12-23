"""Gate 0 analysis tool: Engram access-pattern computation + expert-IO telemetry summary.

READ-ONLY analysis; never launches inference. Two subcommands:

  engram     Compute the EXACT Engram (per_layer_token_embd.weight) rows/offsets/pages accessed
             per token, by porting the frozen oracle's hash (beast-m5 src/models/deepseek41.cpp
             engram_hash, lines 242-280) and applying it to captured token ids. Sources:
               - hyperparameters: header-only read of GGUF shard 1 (pinned gguf-py, memmap)
               - table geometry:  docs/native/deepseek41-tensors.json (header scan)
             Token source (exactly one):
               --diag <path>       llama-beast diag JSON ("input_tokens" array)
               --tokens <path>     whitespace/newline-separated integer token ids
               --synthetic <N>     N random ids in [0, vocab), FIXED seed - GEOMETRY SANITY ONLY,
                                   output is labelled synthetic and must never be quoted as a
                                   measurement.
  io-summary Parse a Beast M2-3b expert telemetry file (<LLAMA_BEAST_TELEMETRY>.expert.jsonl)
             and summarize expert_io_phase records (prefill/decode/init): duration, n_tokens,
             read_ops, read_bytes, page_faults, read_bytes_per_token. Windows mmap note:
             GetProcessIoCounters does NOT count mmap page-ins (M2-3b finding) - page_faults is
             the SSD proxy there; read_bytes may be 0 on Windows.

Usage:
  python gate0-analyze.py engram --model-dir <shards> --diag <diag.json> --out <out.json>
  python gate0-analyze.py engram --model-dir <shards> --synthetic 64 --seed 0 --out <out.json>
  python gate0-analyze.py io-summary --expert <tel.expert.jsonl> --out <out.json>
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

PINNED = Path(r"C:\Beast\llama.cpp\gguf-py")
MASK64 = (1 << 64) - 1
DEAD = -1  # mirrors DSV41_ENGRAM_DEAD (deepseek41.cpp:16)


# ---------------------------------------------------------------- engram

def load_engram_hparams(shard1: Path) -> dict:
    sys.path.insert(0, str(PINNED))
    from gguf.gguf_reader import GGUFReader
    r = GGUFReader(shard1)

    def arr(key):
        f = r.fields.get(key)
        if f is None:
            raise SystemExit(f"missing metadata key {key}")
        return f.contents()

    hp = {
        "token_map": arr("deepseek41.engram.token_map"),
        "pad_id": r.fields["deepseek41.engram.pad_token_id"].contents(),
        "layers": arr("deepseek41.ple.layers"),
        "ngram_size": r.fields["deepseek41.ple.ngram_size"].contents(),
        "heads_per_ngram": r.fields["deepseek41.ple.heads_per_ngram"].contents(),
        "multipliers": arr("deepseek41.ple.layer_multipliers"),
        "head_offsets": arr("deepseek41.ple.head_offsets"),
        "head_vocab_sizes": arr("deepseek41.ple.head_vocab_sizes"),
    }
    n_gram = hp["ngram_size"]
    n_head = hp["heads_per_ngram"]
    hp["n_cols"] = (n_gram - 1) * n_head
    # loader-side consistency checks mirror deepseek41.cpp:100-123
    n_e = len(hp["layers"])
    assert len(hp["multipliers"]) == n_e * n_gram
    assert len(hp["head_offsets"]) == n_e * hp["n_cols"]
    assert len(hp["head_vocab_sizes"]) == n_e * hp["n_cols"]
    assert hp["pad_id"] < len(hp["token_map"])
    return hp


def engram_rows_for_token(tokens, i, pos, e, hp) -> list[int]:
    """Port of llama_model_deepseek41::engram_hash (deepseek41.cpp:242-280) for token i."""
    n_gram = hp["ngram_size"]
    n_prev = n_gram - 1
    n_head = hp["heads_per_ngram"]
    n_cols = hp["n_cols"]
    mult = hp["multipliers"][e * n_gram:(e + 1) * n_gram]
    primes = hp["head_vocab_sizes"][e * n_cols:(e + 1) * n_cols]
    offs = hp["head_offsets"][e * n_cols:(e + 1) * n_cols]
    tmap = hp["token_map"]
    pad = tmap[hp["pad_id"]]
    nmap = len(tmap)

    def cid(t):
        return t if 0 <= t < nmap else DEAD  # token_map applied below; DEAD for oob

    tok = tokens[i]
    c = DEAD if not (0 <= tok < nmap) else tmap[tok]
    blocked = c == DEAD
    toks = [pad if blocked else c]
    for s in range(1, n_gram):
        if pos - s < 0:
            cc = DEAD
        else:
            j = i - s  # prev[i*n_prev + (n_prev - s)] == token at i-s for a contiguous batch
            pt = tokens[j] if 0 <= j < len(tokens) else None
            cc = DEAD if pt is None or not (0 <= pt < nmap) else tmap[pt]
        blocked = blocked or cc == DEAD
        toks.append(pad if blocked else cc)

    rolling = (toks[0] * mult[0]) & MASK64
    rows = []
    for o in range(1, n_gram):
        rolling ^= (toks[o] * mult[o]) & MASK64
        for h in range(n_head):
            col = (o - 1) * n_head + h
            rows.append(int(rolling % primes[col]) + int(offs[col]))
    assert len(rows) == n_cols
    return rows


def cmd_engram(args) -> int:
    model_dir = Path(args.model_dir)
    shards = sorted(model_dir.glob("*-of-*.gguf"))
    if not shards:
        raise SystemExit(f"no shards under {model_dir}")
    hp = load_engram_hparams(shards[0])

    tj = json.loads(Path(args.tensors_json).read_text(encoding="utf-8"))
    eng = [t for t in tj["tensors"] if "per_layer_token_embd" in t["name"]]
    if len(eng) != 1:
        raise SystemExit("expected exactly one per_layer_token_embd tensor in the scan")
    eng = eng[0]
    table_rows = eng["shape"][1]
    bpr = eng["nbytes"] / table_rows  # bytes per row (exact for this build: 176.00)
    if abs(bpr - round(bpr)) > 1e-9:
        print(f"WARNING: non-integer bytes/row {bpr}", file=sys.stderr)
    bpr = int(round(bpr))
    shard_path = model_dir / eng["shard"]
    if not shard_path.exists():
        raise SystemExit(f"engram shard missing: {shard_path}")

    # token source
    synthetic = False
    if args.diag:
        tokens = json.loads(Path(args.diag).read_text(encoding="utf-8"))["input_tokens"]
        source = {"kind": "diag", "path": args.diag}
    elif args.tokens:
        tokens = [int(x) for x in Path(args.tokens).read_text(encoding="utf-8").split()]
        source = {"kind": "tokens_file", "path": args.tokens}
    elif args.synthetic:
        rnd = random.Random(args.seed)
        vocab = len(hp["token_map"])
        tokens = [rnd.randrange(vocab) for _ in range(args.synthetic)]
        synthetic = True
        source = {"kind": "SYNTHETIC-random", "seed": args.seed, "n": len(tokens),
                  "note": "geometry sanity only - NOT a measurement"}
    else:
        raise SystemExit("provide --diag, --tokens, or --synthetic")

    page = args.page_size
    per_layer = []
    all_pages = {}
    all_rows = {}
    for e, layer in enumerate(hp["layers"]):
        rows_per_tok = []
        for i, tok in enumerate(tokens):
            rows = engram_rows_for_token(tokens, i, i, e, hp)
            offs = [eng["offset"] + r * bpr for r in rows]
            pages = [o // page for o in offs]
            for r, o, p in zip(rows, offs, pages):
                all_rows[r] = all_rows.get(r, 0) + 1
                all_pages[p] = all_pages.get(p, 0) + 1
            rows_per_tok.append({"token": tok, "pos": i, "rows": rows, "offsets": offs,
                                 "pages": pages})
        per_layer.append({"engram_index": e, "layer": layer, "tokens": rows_per_tok})

    n = len(tokens)
    total_lookups = n * hp["n_cols"] * len(hp["layers"])
    unique_pages = len(all_pages)
    reuse_pages = sum(1 for c in all_pages.values() if c > 1)
    top_pages = sorted(all_pages.items(), key=lambda kv: -kv[1])[:10]
    top_rows = sorted(all_rows.items(), key=lambda kv: -kv[1])[:10]
    result = {
        "tool": "gate0-analyze.py engram",
        "synthetic": synthetic,
        "source": source,
        "n_tokens": n,
        "hash_port": "beast-m5 src/models/deepseek41.cpp:242-280 (engram_hash), u64 wrap",
        "table": {"name": eng["name"], "type": eng["type"], "shape": eng["shape"],
                  "nbytes": eng["nbytes"], "shard": eng["shard"], "offset": eng["offset"],
                  "rows": table_rows, "bytes_per_row": bpr},
        "engram_layers": hp["layers"],
        "heads_per_layer": hp["n_cols"],
        "page_size": page,
        "geometry": {
            "rows_per_token_total": hp["n_cols"] * len(hp["layers"]),
            "row_bytes_per_token": bpr * hp["n_cols"] * len(hp["layers"]),
            "table_pages_4k": (eng["nbytes"] + page - 1) // page,
        },
        "access": {
            "total_row_lookups": total_lookups,
            "unique_rows": len(all_rows),
            "unique_pages": unique_pages,
            "pages_reused": reuse_pages,
            "page_reuse_fraction": round(reuse_pages / unique_pages, 6) if unique_pages else 0.0,
            "mean_pages_per_token": round(unique_pages / n, 3) if n else 0,
            "floor_bytes_page_granularity": unique_pages * page,
            "floor_bytes_per_token": round(unique_pages * page / n, 1) if n else 0,
            "row_bytes_per_token": bpr * hp["n_cols"] * len(hp["layers"]),
            "top10_pages_by_access": [{"page": p, "count": c} for p, c in top_pages],
            "top10_rows_by_access": [{"row": r, "count": c} for r, c in top_rows],
        },
        "per_layer": per_layer,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    a = result["access"]
    g = result["geometry"]
    print(f"{'SYNTHETIC (geometry check only)' if synthetic else 'MEASUREMENT'}: "
          f"{n} tokens x {g['rows_per_token_total']} rows = {total_lookups} lookups")
    print(f"  unique rows {a['unique_rows']} | unique 4K pages {a['unique_pages']} "
          f"(reused {a['pages_reused']}, {a['page_reuse_fraction']*100:.3f}%)")
    print(f"  floor: {a['floor_bytes_page_granularity']/2**20:.2f} MiB "
          f"({a['floor_bytes_per_token']:.0f} B/token page-granularity; "
          f"row bytes {g['row_bytes_per_token']} B/token)")
    print(f"  wrote {out}")
    return 0


# ---------------------------------------------------------------- io-summary

def cmd_io_summary(args) -> int:
    path = Path(args.expert)
    if not path.exists():
        raise SystemExit(f"missing expert telemetry file: {path}")
    phases = []
    kinds = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        kinds[rec.get("kind", "?")] = kinds.get(rec.get("kind", "?"), 0) + 1
        if rec.get("kind") == "expert_io_phase":
            phases.append({k: rec.get(k) for k in (
                "phase", "duration_ns", "n_tokens", "read_ops", "read_bytes",
                "page_faults", "read_bytes_per_token", "major_faults", "minor_faults",
                "working_set_bytes", "phys_footprint_bytes")})
    result = {"tool": "gate0-analyze.py io-summary", "source": str(path),
              "record_kinds": kinds, "io_phases": phases,
              "note": "Windows mmap: read_bytes may be 0 (GetProcessIoCounters misses page-ins); "
                      "page_faults is the SSD proxy (M2-3b finding)."}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"kinds: {kinds}")
    for p in phases:
        print(f"  phase={p['phase']} n_tokens={p['n_tokens']} "
              f"read_bytes={p['read_bytes']} page_faults={p['page_faults']} "
              f"duration_ns={p['duration_ns']}")
    print(f"wrote {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("engram")
    e.add_argument("--model-dir", required=True)
    e.add_argument("--tensors-json",
                   default=str(Path(__file__).resolve().parents[2] / "docs/native/deepseek41-tensors.json"))
    e.add_argument("--diag")
    e.add_argument("--tokens")
    e.add_argument("--synthetic", type=int)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--page-size", type=int, default=4096)
    e.add_argument("--out", required=True)

    s = sub.add_parser("io-summary")
    s.add_argument("--expert", required=True)
    s.add_argument("--out", required=True)

    args = ap.parse_args()
    return cmd_engram(args) if args.cmd == "engram" else cmd_io_summary(args)


if __name__ == "__main__":
    raise SystemExit(main())
