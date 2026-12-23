# LICENSES — third-party components and attribution

Recorded 2026-12-17 from the actual license files in each checkout. Beast itself:
license undecided (owner to choose; MIT or Apache-2.0 recommended so upstream
components can be incorporated without friction — see ADR-0001).

## 1. llama.cpp (reference + likely foundation)

- Repository: https://github.com/ggml-org/llama.cpp
- Pinned commit inspected: `77d428cd108ce44220489bd8539ee296d18db498`
  (local checkout C:\Beast\llama.cpp; macOS mirror /Volumes/Work/Beast/llama.cpp).
- License: **MIT**, `LICENSE` file: "MIT License — Copyright (c) 2023-2026 The ggml
  authors".
- Obligations if we vendor/modify: retain copyright notice + license text in source
  and binaries.

## 2. MacSeek (research reference)

- Repository: https://github.com/arnavprabhu/MacSeek
- Commit inspected: `1c9de4501292867330afb1c4035c262143ff983f` (2026-12-15),
  cloned to `references/MacSeek` (gitignored, never committed to Beast).
- License: **MIT**, `LICENSE`: "MIT License — Copyright (c) 2026 MacSeek contributors".
- Note: MacSeek is deliberately written with **no llama.cpp/ggml code** (SPEC.md §0:
  "no llama.cpp/ggml code, no code from any earlier DS41 engine repo"). Its ideas
  (expert arena design, Two-Phase GU-first I/O, LFU policies, zero-weight drafter
  tiers, 0-ULP verification) are documented in its repo; reimplementing documented
  ideas is not a license issue, but copying code would require the MIT notice.
- Its `reference/` directory contains a Python reference implementation of the
  DeepSeek-V4.1 model (model.py etc.) used as its correctness oracle — also MIT via
  the repo license.

## 3. Splash (research reference)

- Repository: https://github.com/incoai/splash
- Commit inspected: `dc47951c3e2b778f3acae00dfd598eaa1be59c1b` (2026-12-14),
  cloned to `references/splash` (gitignored, never committed to Beast).
- License: **Apache-2.0**, `LICENSE` file.
- `THIRD_PARTY_NOTICES` declares embedded third-party material that keeps its own
  license. Items relevant to us:
  - **ggml quant tables + Metal dequant/MoE kernels** (IQ4_NL, MXFP4, IQ1/IQ2/IQ3
    grids from ggml `ggml-common.h`; GGUF decoding follows ggml's Metal
    `dequantize.h`/`mul_mm.metal`) — ggml MIT. Any Beast code derived from Splash's
    quant kernels inherits this attribution chain.
  - **oMLX** (https://github.com/jundot/omlx) — int8-activation prefill fragment
    schedule adapted from oMLX's `qwen35_oq_a8_nax.metal`; oMLX is Apache-2.0.
  - **Looped Qwen** (jasontitus/loopedqwen-next) — MIT, loop adapter math.
  - **FITQ 1.0 spec** (Morrowmake/fitq) — CC BY 4.0 spec constants.
  - **HumanEvalPack prompts** in Splash benchmarks — MIT (Muennighoff/OpenAI).
- Apache-2.0 obligation if we incorporate Splash code: retain notices, state
  changes. Splash code is Apple-silicon/Metal-only today.

## 3b. Strata (research reference; added in M1A)

- Repository: https://github.com/Niko1221/Strata
- Commits inspected: main `4f07a6b1821ddb9f367ed113d68341d7761b1ceb`
  (2026-12-16) and tag `v0.2.13` = `d2f096475817d4666c364c820b0ca830f751cfc5`
  (2026-11-08, last DeepSeek-capable release), cloned/worktreeed under
  `references/` (gitignored).
- License: **MIT**, `LICENSE`: "Copyright (c) 2026 Niko1221 and the Strata
  contributors".
- Component notices verified in-tree (docs/research/strata.md header):
  - vendored `engine/third_party/`: ggml / strata-ggml (frozen ggml-base +
    ggml-cpu + llama.cpp MMQ kernels, MIT; v0.2.13 pin `3cf03257f`), sfnx
    (MIT, John Fink), zstd-dec, gufo, libstrix, stb; historical
    `third_party/strata-llama` (llama.cpp fork) deleted by `1ce0a315a`.
  - `notices/`: DFlash2 kernels adapted from tjm8874's implementation (MIT);
    Inkling-2-Mini DFlash2 draft weights derived from incoai (Apache-2.0,
    Inco AI / z-lab); Qwen4-35B-A3B tokenizer test files (Apache-2.0).
  - v0.2.13 `third_party/project-maya/NOTICE.md`: the DeepSeek engine
    (`src/dsv41/`) was ported from Project Maya's `maya-ds4` (MIT). Any Beast
    code derived from strata-dsv41 must carry the Maya notice.
  - Web-app font SIL OFL 1.1; one docs vector Qwen Community License 1.0.
- Obligations if we ever derive from Strata code: retain MIT notice + the
  component notices above; Apache-2.0 draft-weight notices apply to weights,
  which Beast never vendors.

## 4. Model weights (not code, recorded for completeness)

- DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS GGUF (local: `C:\Beast\models\DeepSeek-1214`):
  license terms are those of the upstream repository from which it was downloaded;
  weights are never committed to the Beast repository (gitignored).
- Model license verification is an owner action item before any redistribution;
  Beast itself does not redistribute weights.

## 4b. Rust dependencies (M1A-R; verified via `cargo metadata` 2026-12-17)

beast-check (Rust, `crates/beast-check`) depends on: clap 4.6.10, serde 1.0.230,
serde_json 1.0.157, thiserror 1.0.69, ctrlc 3.5.4, sha2 0.10.9 — all
**MIT OR Apache-2.0** (verified via `cargo metadata` 2026-12-17) — plus
transitives (clap_builder/clap_derive/clap_lex/anstyle*/colorchoice/heck/
is_terminal_polyfill/once_cell_polyfill/proc-macro2/quote/syn/strsim/thiserror-impl/
unicode-ident/utf8parse/windows-link/windows-sys/zmij/itoa/memchr/serde_core/
serde_derive; sha2 stack: digest/cfg-if/block-buffer/crypto-common/inout/
generic-array/typenum/cpufeatures), all MIT/Apache-2.0-family (memchr:
Unlicense OR MIT; unicode-ident: (MIT OR Apache-2.0) AND Unicode-3.0;
strsim/zmij/generic-array: MIT). Full list: `Cargo.lock` (committed for
reproducibility). `anyhow` was removed (ADR-0002 r2); the custom SHA-256 was
replaced by sha2 (ADR-0002 r3). tokio/tracing deferred (not yet justified).

Beast's own license posture unchanged (undecided, owner to choose; MIT or
Apache-2.0 recommended so MIT and Apache-2.0 upstreams can both be incorporated).

## 5. Rules for Beast

1. Every file Beast copies or derives from an upstream project carries the upstream
   copyright header and license text.
2. `LICENSES.md` is updated in the same commit that adds any new dependency.
3. Research clones (`references/`) never enter git history (`.gitignore`).
4. Apache-2.0 (Splash) and MIT (llama.cpp, MacSeek) are compatible; if Beast picks
   Apache-2.0 we can incorporate both; if MIT, Splash-derived code must carry its
   Apache notices.