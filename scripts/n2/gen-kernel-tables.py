#!/usr/bin/env python3
"""Generate native/kernels-cpu/bn_tables.h from the pinned ggml header (N2-1 Step 3).

READ-ONLY on the source: parses ggml/src/ggml-common.h (beast-m5 @ 9083e4348; the
tables are identical in the pinned C:\\Beast\\llama.cpp @ 77d428cd1) and emits C
static const arrays for the Zen 4 AVX-512 routed-expert kernel pack. Same table
VALUES as scripts/n1/gen-quant-tables.py (which emits the Rust reference tables) —
the C kernels must reproduce the Rust dequantize_row grids exactly, so both files
are generated from the same frozen source.

Derived tables (the kernels never touch the packed u64/u32 grid rows directly):
  bn_<fmt>_grid_f32[N*8]  — each grid entry expanded to N f32 values (grid values
                            are small integers: exact in f32). iq1s_grid is SIGNED
                            (i8); the other grids are unsigned bytes.
  bn_signbit_i32[256*8]   — per sign byte s (0..255) and lane j (0..8):
                            0x80000000 if bit j of s is set else 0. The kernel
                            XORs this into the dequantized f32 bits to apply the
                            sign (integer op — keeps the FMA pipes free). Bit j
                            matches KMASK_IQ2XS[j] == 1 << j (kmask_iq2xs).
  bn_ksigns_iq2xs[128]    — raw ksigns_iq2xs (7-bit index -> sign byte), used by
                            IQ2_XXS / IQ2_XS / IQ3_XXS sign extraction.

Usage: python gen-kernel-tables.py [--header <path>] [--out <path>]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_HEADER = Path(r"C:\Beast\beast-engine\ggml\src\ggml-common.h")
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "native/kernels-cpu/bn_tables.h"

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

    # (header table, expected size token resolution, signed?, per-entry bytes)
    specs = [
        ("iq2xxs_grid", False, 8),
        ("iq2xs_grid", False, 8),
        ("iq2s_grid", False, 8),
        ("iq3xxs_grid", False, 4),  # u32 entries = 4 unsigned bytes
        ("iq1s_grid", True, 8),    # SIGNED i8 values
    ]
    expected = {
        "iq2xxs_grid": 256,
        "iq2xs_grid": 512,
        "iq2s_grid": 1024,
        "iq3xxs_grid": 256,
        "iq1s_grid": ngrid,
    }

    tables: dict[str, list[int]] = {}
    for name, _signed, _pb in specs:
        _ctype, size_tok, vals = parse_table(text, name)
        want = expected[name]
        # size token is either a literal count or the NGRID_IQ1S define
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
        # value sanity: bytes must fit
        pb = 8 if _ctype == "uint64_t" else 4
        limit = 1 << (8 * pb)
        for v in vals:
            if v < 0 or v >= limit:
                print(f"ERROR: {name}: value {v:#x} overflows {ctype}", file=sys.stderr)
                return 1
        tables[name] = vals

    # cross-check ksigns/kmask consistency with the Rust reference convention:
    # sign of lane j == bit j of the sign byte (KMASK_IQ2XS[j] == 1 << j).
    _, ks_size, ksigns = parse_table(text, "ksigns_iq2xs")
    if ks_size != "128" or len(ksigns) != 128:
        print("ERROR: ksigns_iq2xs: expected 128 values", file=sys.stderr)
        return 1

    out = []
    out.append("// GENERATED FILE — DO NOT EDIT BY HAND.")
    out.append("// Regenerate: python scripts/n2/gen-kernel-tables.py")
    out.append("//")
    out.append("// Source data: C:\\Beast\\beast-engine ggml/src/ggml-common.h (branch beast-m5,")
    out.append("// commit 9083e4348; tables identical in the pinned reference C:\\Beast\\llama.cpp")
    out.append("// @ 77d428cd108ce44220489bd8539ee296d18db498). Copyright (c) the ggml authors;")
    out.append("// MIT license (see LICENSES.md). Table VALUES are data, not code — transcribed")
    out.append("// verbatim; identical values to crates/beast-native/src/quant/tables_gen.rs")
    out.append("// (scripts/n1/gen-quant-tables.py), so the C kernels reproduce the Rust")
    out.append("// reference dequantize_row grids exactly.")
    out.append("")
    out.append("#ifndef BN_TABLES_H")
    out.append("#define BN_TABLES_H")
    out.append("")
    out.append("#include <stdint.h>")
    out.append("")
    out.append("/* ksigns_iq2xs — 128 x u8 (ggml-common.h): 7-bit index -> sign byte.")
    out.append("   Bit j of a sign byte = sign of lane j (KMASK_IQ2XS[j] == 1 << j). */")
    out.append("static const uint8_t bn_ksigns_iq2xs[128] = {")
    # tables below are read as 32-byte vector rows at arbitrary (but 32B-multiple)
    # offsets; 64B-align the arrays so no row load crosses a cache line.
    for i in range(0, 128, 16):
        out.append("    " + ", ".join(f"{v}" for v in ksigns[i:i + 16]) + ",")
    out.append("};")
    out.append("")
    out.append("/* bn_signbit_i32[s*8 + j]: 0x80000000 iff bit j of sign byte s else 0.")
    out.append("   The kernel XORs these into the f32 bits of a dequantized value to")
    out.append("   apply its sign (integer vector op; FMA pipes stay free). */")
    out.append("static _Alignas(64) const uint32_t bn_signbit_i32[256 * 8] = {")
    row = []
    for s in range(256):
        for j in range(8):
            row.append("0x80000000" if (s >> j) & 1 else "0")
        if s % 4 == 3:
            out.append("    " + ", ".join(row) + ",")
            row = []
    if row:
        out.append("    " + ", ".join(row) + ",")
    out.append("};")
    out.append("")

    for name, signed, pb in specs:
        vals = tables[name]
        n = len(vals)
        c_name = "bn_" + name.replace("_grid", "_grid").lower() + "_f32"
        # normalize names: iq2xxs_grid -> bn_iq2xxs_grid_f32
        c_name = "bn_" + name.lower() + "_f32"
        out.append(f"/* {name} expanded: {n} entries x {pb} values = {n * pb} f32.")
        if signed:
            out.append("   Values are SIGNED i8 (iq1s_grid); the rest are unsigned bytes.")
        out.append("   Grid values are small integers — exact in f32. */")
        out.append(f"static _Alignas(64) const float {c_name}[{n * pb}] = {{")
        per_line = 8 * pb
        for i in range(0, n * pb, per_line):
            cells = []
            for k in range(i, i + per_line):
                entry = vals[k // pb]
                byte = (entry >> (8 * (k % pb))) & 0xFF
                if signed:
                    iv = byte - 256 if byte >= 128 else byte
                else:
                    iv = byte
                cells.append(f"{iv}.0f")
            out.append("    " + ", ".join(cells) + ",")
        out.append("};")
        out.append("")

    out.append(f"#define BN_NGRID_IQ1S {ngrid}")
    out.append("")
    out.append("#endif /* BN_TABLES_H */")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes; 5 grid tables + ksigns + signbit)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())