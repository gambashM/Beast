#!/usr/bin/env python3
"""Generate native/kernels-cpu/bn_q8k_tables.h — INTEGER table views for the
N3-2 Step-1 Q8_K-activation AVX-512 VNNI/VBMI routed-expert kernel pack
(native/kernels-cpu/bn_q8k.c).

READ-ONLY on the source: parses ggml/src/ggml-common.h (beast-m5 @ 9083e4348;
tables identical in the pinned reference C:\\Beast\\llama.cpp @
77d428cd108ce44220489bd8539ee296d18db498) — the same frozen source and the
same parser conventions as scripts/n2/gen-kernel-tables.py (which emits the
f32-expanded views used by the dormant fp32-activation pack).

Why integer views: the Q8_K pack computes exact int32 block dots with
AVX-512 VNNI (`vpdpbusd`: u8 x i8 -> i32) + VBMI field extraction. Its grid
operands must be the RAW packed grid bytes (u64/u32 entries indexed by the
grid index), not f32 expansions:
  bn_q8k_ksigns[128]      — ksigns_iq2xs (7-bit idx -> sign byte; bit j = sign of lane j)
  bn_q8k_iq2xxs_grid[256] — u64 entries (8 u8 values each; values 8..43)
  bn_q8k_iq2xs_grid[512]  — u64 entries (values 8..43)
  bn_q8k_iq2s_grid[1024]  — u64 entries (values 8..43)
  bn_q8k_iq3xxs_grid[256] — u32 entries (4 u8 values each; values 4..62)
  bn_q8k_iq1s_grid[2048]  — u64 entries; bytes are TERNARY {-1, 0, +1}
                            (verified at generation). The IQ1_S kernel
                            sign-extends the raw bytes to i16 and uses
                            vpdpwssd (exact for the zero case; a sign-only
                            trick would be wrong — ~42% of bytes are 0).

Value sanity is re-checked at generation time (bytes must fit u8 / i8 as
declared) so a silent table drift cannot reach the kernel.

Usage: python gen-q8k-kernel-tables.py [--header <path>] [--out <path>]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_HEADER = Path(r"C:\Beast\beast-engine\ggml\src\ggml-common.h")
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "native/kernels-cpu/bn_q8k_tables.h"

BEGIN_RE = re.compile(r"GGML_TABLE_BEGIN\(\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*\)")


def parse_define_int(text: str, name: str) -> int | None:
    m = re.search(rf"#define\s+{re.escape(name)}\s+(\d+)", text)
    return int(m.group(1)) if m else None


def strip_comments(s: str) -> str:
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)
    s = re.sub(r"//[^\n]*", " ", s)
    return s


def parse_table(text: str, name: str) -> tuple[str, str, list[int]]:
    """Return (ctype, size_token, values) for a GGML_TABLE_BEGIN block."""
    for m in BEGIN_RE.finditer(text):
        if m.group(2) != name:
            continue
        ctype = m.group(1)
        size_tok = m.group(3)
        end = text.find("GGML_TABLE_END()", m.end())
        if end < 0:
            raise ValueError(f"no GGML_TABLE_END for {name}")
        body = strip_comments(text[m.end():end])
        vals = [int(v.strip(), 0) for v in body.split(",") if v.strip()]
        return ctype, size_tok, vals
    raise ValueError(f"table {name} not found")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--header", default=str(DEFAULT_HEADER))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    text = Path(args.header).read_text(encoding="utf-8", errors="replace")
    ngrid = parse_define_int(text, "NGRID_IQ1S")
    if ngrid is None:
        print("ERROR: NGRID_IQ1S not found", file=sys.stderr)
        return 1

    # (header table, expected size, per-entry bytes, signed?)
    specs = [
        ("iq2xxs_grid", 256, 8, False),
        ("iq2xs_grid", 512, 8, False),
        ("iq2s_grid", 1024, 8, False),
        ("iq3xxs_grid", 256, 4, False),
        ("iq1s_grid", ngrid, 8, True),
    ]

    tables: dict[str, list[int]] = {}
    for name, want, pb, signed in specs:
        _ctype, size_tok, vals = parse_table(text, name)
        if size_tok == "NGRID_IQ1S":
            if want != ngrid:
                print(f"ERROR: {name}: NGRID_IQ1S mismatch", file=sys.stderr)
                return 1
        elif int(size_tok) != want:
            print(f"ERROR: {name}: header size {size_tok} != {want}", file=sys.stderr)
            return 1
        if len(vals) != want:
            print(f"ERROR: {name}: expected {want} values, got {len(vals)}", file=sys.stderr)
            return 1
        # value sanity: every byte of every entry must fit its declared type
        # (the VNNI kernel feeds these bytes to vpdpbusd as u8 / i8 operands;
        # iq1s_grid additionally must stay in {-1, 0, +1} — the kernel
        # sign-extends the raw bytes to i16 for vpdpwssd).
        for v in vals:
            if v < 0 or v >= (1 << (8 * pb)):
                print(f"ERROR: {name}: value {v:#x} overflows {8 * pb} bits", file=sys.stderr)
                return 1
            for j in range(pb):
                b = (v >> (8 * j)) & 0xFF
                iv = b - 256 if b >= 128 else b
                if iv < -128 or iv > 127:
                    print(f"ERROR: {name}: byte {b:#x} not i8-representable", file=sys.stderr)
                    return 1
                if name == "iq1s_grid" and iv not in (-1, 0, 1):
                    print(f"ERROR: iq1s_grid byte {iv} outside {{-1,0,+1}} "
                          f"(entry {v:#x}) — kernel vpdpwssd design assumes ternary",
                          file=sys.stderr)
                    return 1
        tables[name] = vals

    _, ks_size, ksigns = parse_table(text, "ksigns_iq2xs")
    if ks_size != "128" or len(ksigns) != 128:
        print("ERROR: ksigns_iq2xs: expected 128 values", file=sys.stderr)
        return 1
    for s in ksigns:
        if s < 0 or s > 255:
            print("ERROR: ksigns_iq2xs value out of u8 range", file=sys.stderr)
            return 1

    out = []
    out.append("// GENERATED FILE — DO NOT EDIT BY HAND.")
    out.append("// Regenerate: python scripts/n2/gen-q8k-kernel-tables.py")
    out.append("//")
    out.append("// Source data: C:\\Beast\\beast-engine ggml/src/ggml-common.h (branch beast-m5,")
    out.append("// commit 9083e4348; tables identical in the pinned reference C:\\Beast\\llama.cpp")
    out.append("// @ 77d428cd108ce44220489bd8539ee296d18db498). Copyright (c) the ggml authors;")
    out.append("// MIT license (see LICENSES.md). Table VALUES are data, not code — transcribed")
    out.append("// verbatim; identical values to crates/beast-native/src/quant/tables_gen.rs")
    out.append("// (scripts/n1/gen-quant-tables.py) and to bn_tables.h (gen-kernel-tables.py).")
    out.append("//")
    out.append("// INTEGER views for the N3-2 Step-1 Q8_K-activation VNNI/VBMI pack (bn_q8k.c):")
    out.append("// raw packed grid entries (u64/u32) for vpdpbusd / vpdpwssd operands.")
    out.append("")
    out.append("#ifndef BN_Q8K_TABLES_H")
    out.append("#define BN_Q8K_TABLES_H")
    out.append("")
    out.append("#include <stdint.h>")
    out.append("")
    out.append("/* ksigns_iq2xs — 128 x u8: 7-bit index -> sign byte (bit j = lane j sign). */")
    out.append("static _Alignas(64) const uint8_t bn_q8k_ksigns[128] = {")
    for i in range(0, 128, 16):
        out.append("    " + ", ".join(f"{v}" for v in ksigns[i:i + 16]) + ",")
    out.append("};")
    out.append("")

    for name, n, pb, _signed in specs:
        vals = tables[name]
        c_name = "bn_q8k_" + name.lower()
        cty = "uint64_t" if pb == 8 else "uint32_t"
        out.append(f"/* {name}: {n} entries x {pb} packed bytes (raw ggml values"
                   + ("; ternary -1/0/+1 bytes). */" if name == "iq1s_grid" else "). */"))
        out.append(f"static _Alignas(64) const {cty} {c_name}[{n}] = {{")
        per_line = 64 // pb
        fmt = "#018x" if pb == 8 else "#010x"
        for i in range(0, n, per_line):
            out.append("    " + ", ".join(f"{v:{fmt}}" for v in vals[i:i + per_line]) + ",")
        out.append("};")
        out.append("")

    out.append(f"#define BN_Q8K_NGRID_IQ1S {ngrid}")
    out.append("")
    out.append("#endif /* BN_Q8K_TABLES_H */")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes; "
          f"5 grid tables + ksigns)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())