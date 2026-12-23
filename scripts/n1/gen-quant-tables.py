#!/usr/bin/env python3
"""Generate crates/beast-native/src/quant/tables_gen.rs from the pinned ggml header.

READ-ONLY on the source: parses ggml/src/ggml-common.h (beast-m5 @ 9083e4348; the
tables are identical in the pinned C:\Beast\llama.cpp @ 77d428cd1) and emits Rust
const arrays. Table VALUES are data (per MacSeek SPEC §4.2 precedent: "the grid
values are data, not code — taking the table values is fine"); upstream copyright
header is preserved in the generated file.

Tables extracted (the only ones the deepseek41 quant set needs):
  kmask_iq2xs (8 x u8), ksigns_iq2xs (128 x u8),
  iq2xxs_grid (256 x u64), iq2xs_grid (512 x u64), iq2s_grid (1024 x u64),
  iq3xxs_grid (256 x u32), iq1s_grid (NGRID_IQ1S=2048 x u64)

Usage: python gen-quant-tables.py [--header <path>] [--out <path>]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_HEADER = Path(r"C:\Beast\beast-engine\ggml\src\ggml-common.h")
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "crates/beast-native/src/quant/tables_gen.rs"

# (header table name, rust const name, rust type, c type)
TABLES = [
    ("kmask_iq2xs", "KMASK_IQ2XS", "u8", "uint8_t"),
    ("ksigns_iq2xs", "KSIGNS_IQ2XS", "u8", "uint8_t"),
    ("iq2xxs_grid", "IQ2_XXS_GRID", "u64", "uint64_t"),
    ("iq2xs_grid", "IQ2_XS_GRID", "u64", "uint64_t"),
    ("iq2s_grid", "IQ2_S_GRID", "u64", "uint64_t"),
    ("iq3xxs_grid", "IQ3_XXS_GRID", "u32", "uint32_t"),
    ("iq1s_grid", "IQ1_S_GRID", "u64", "uint64_t"),
]

BEGIN_RE = re.compile(r"GGML_TABLE_BEGIN\(\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*\)")


def parse_define_int(text: str, name: str) -> int | None:
    m = re.search(rf"#define\s+{re.escape(name)}\s+(\d+)", text)
    return int(m.group(1)) if m else None


def strip_comments(s: str) -> str:
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)
    s = re.sub(r"//[^\n]*", " ", s)
    return s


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

    # locate each table body
    bodies: dict[str, str] = {}
    for m in BEGIN_RE.finditer(text):
        ctype, name, size_tok = m.group(1), m.group(2), m.group(3)
        if ctype != "uint64_t" and ctype != "uint32_t" and ctype != "uint8_t":
            continue
        end = text.find("GGML_TABLE_END()", m.end())
        if end < 0:
            print(f"ERROR: no GGML_TABLE_END for {name}", file=sys.stderr)
            return 1
        bodies[name] = strip_comments(text[m.end():end])
        bodies[name + "__size"] = size_tok

    out = []
    out.append("// GENERATED FILE — DO NOT EDIT BY HAND.")
    out.append("// Regenerate: python scripts/n1/gen-quant-tables.py")
    out.append("//")
    out.append("// Source data: C:\\Beast\\beast-engine ggml/src/ggml-common.h (branch beast-m5,")
    out.append("// commit 9083e4348; tables identical in the pinned reference C:\\Beast\\llama.cpp")
    out.append("// @ 77d428cd108ce44220489bd8539ee296d18db498). Copyright (c) the ggml authors;")
    out.append("// MIT license (see LICENSES.md). The table VALUES are data, not code — they are")
    out.append("// transcribed verbatim; the dequant algorithms that consume them are ported from")
    out.append("// ggml/src/ggml-quants.c (see dequant.rs, same license).")
    out.append("")
    out.append("#![allow(clippy::identity_op)]")
    out.append("")

    for hdr_name, rust_name, rust_ty, _c_ty in TABLES:
        if hdr_name not in bodies:
            print(f"ERROR: table {hdr_name} not found in header", file=sys.stderr)
            return 1
        size_tok = bodies[hdr_name + "__size"]
        if size_tok == "NGRID_IQ1S":
            size = ngrid
        else:
            size = int(size_tok)
        vals = [v.strip() for v in bodies[hdr_name].split(",") if v.strip()]
        if len(vals) != size:
            print(f"ERROR: {hdr_name}: expected {size} values, got {len(vals)}", file=sys.stderr)
            return 1
        # normalize: hex stays hex, decimal stays decimal; validate each literal
        norm = []
        for v in vals:
            if v.startswith("0x") or v.startswith("0X"):
                iv = int(v, 16)
                norm.append(f"0x{iv:016X}" if rust_ty == "u64" else
                            (f"0x{iv:08X}" if rust_ty == "u32" else f"0x{iv:02X}"))
            else:
                iv = int(v, 10)
                norm.append(str(iv))
        # sanity: value fits the rust type
        limit = {"u8": 256, "u32": 2**32, "u64": 2**64}[rust_ty]
        for v in vals:
            iv = int(v, 16) if v.lower().startswith("0x") else int(v, 10)
            if iv >= limit:
                print(f"ERROR: {hdr_name}: value {v} overflows {rust_ty}", file=sys.stderr)
                return 1
        out.append(f"/// {hdr_name} — {size} x {rust_ty} (ggml-common.h)")
        out.append(f"pub const {rust_name}: [{rust_ty}; {size}] = [")
        per_line = 4
        for i in range(0, size, per_line):
            out.append("    " + ", ".join(norm[i:i + per_line]) + ",")
        out.append("];")
        out.append("")

    out.append(f"/// NGRID_IQ1S (ggml-common.h): iq1s_grid entry count.")
    out.append(f"pub const NGRID_IQ1S: usize = {ngrid};")
    out.append("")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes, {len(TABLES)} tables + NGRID_IQ1S={ngrid})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
