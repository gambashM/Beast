## Summary

<!-- What changed and why. Keep it factual: files, mechanisms, and the measured
     outcome. No marketing language. -->

## Linked issue

Closes #

## Milestone / lane

- [ ] N3-2 — AVX-512 VNNI/VBMI routed-expert pack + CPU dense fallback + DDR5 slab
- [ ] N3-3 — FP8/FP4 KV compression, hot slot-keeping, SSD KV snapshots
- [ ] N3-4 Metal — Mac M4 Pro Stage-2 (`crates/beast-metal`)
- [ ] N4 Server — serving + speculative decoding (MTP / DFlash2 / SAM)
- [ ] Docs / Infra

## Verification

<!-- Every gate below must be run on the final tree. Paste the actual output
     snippets / exit codes; a claimed pass without evidence is not a pass. -->

- [ ] **SHA `A728EC0B` bit-exact parity (default mode)** — `replay2 --gen 8 --ignore-eos --incr --dump-logits` SHA256 == `A728EC0BAC4E4590AC605730BFFFA61CA19BF94750FF84E10AF98DDAEAAC1B22` (4,654,080 B)
- [ ] **G1v2** — `replay1 nt=8` vs frozen oracle: `cosine >= 0.985`, `KL_sym <= 1.0`, zero NaN/Inf (overlap / delta are informational)
- [ ] `cargo test --workspace` — green
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` — 0
- [ ] `cargo fmt --all --check` — 0
- [ ] Zero `unsafe` outside `crates/beast-ffi` / `beast-metal/src/ffi.rs`
- [ ] Zero personal paths / secrets — `git grep -i <username>` returns nothing; no `.bak` / `.exe` / `.dll` / `.pdb` / `.gguf` staged
- [ ] Frozen repos untouched (`llama.cpp`, `beast-engine`); model dir read-only

## Clean-window benchmark table

<!-- Required when the change touches performance. State the machine state:
     idle GPU + CPU load before the run; void contaminated runs. Report the
     median of interleaved control -> candidate -> control (n >= 6), not a
     single run. If the number moved, say why. -->

| Metric | Before | After | Host / state |
|---|---|---|---|
| replay2 `--gen 8` (wall) | | | |
| nt=1 / nt=8 (replay1) | | | |
| Routed experts (ms/tok) | | | |
| Spilled CPU dense (ms/tok) | | | |
| GPU dense residual (ms/tok) | | | |

Host: `<CPU> / <GPU> / <RAM>`, CPU load `<x>%`, GPU `<used>/<free> MiB, <util>%`, co-tenant: `<none / name>`

## Notes / deviations

<!-- Anything failed, surprising, or deviated from the plan — honestly. A
     measured miss with a diagnosis is a valid outcome; a hidden one is not. -->
