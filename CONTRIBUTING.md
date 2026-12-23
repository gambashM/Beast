# Contributing

Beast is early-preview, milestone-gated work. Correctness comes before
optimization: an optimization that breaks parity does not land, however
fast it is.

## The bit-exact parity gate

The default path must stay bit-exact against the reference `matmul.rs`
implementation. The anchor is the `replay2 --incr --dump-logits` SHA-256
prefix `A728EC0B...AEAAC1B22`.

- Any change touching the forward path must re-verify that anchor and the
  `beast-check` oracle gate (G1v2, `docs/adr/ADR-0005-g1v2-parity-gate.md`).
- Fast kernels that cannot pass end-to-end parity/coherence stay opt-in
  (e.g. `--fast-kernels`), never the default.
- Every optimized path needs a slow-but-correct fallback.

## Unsafe code

`#![forbid(unsafe_code)]` applies to `beast-native` and `beast-check`.
`beast-ffi` is the only crate allowed to contain `unsafe` (ADR-0003 §2);
it exposes only safe handles to the rest of the workspace. Do not add
`unsafe` elsewhere without an ADR.

## Workspace hygiene

Before opening a change, run all of:

```sh
cargo test --workspace
cargo clippy --workspace -- -D warnings
cargo fmt --check
```

Keep the dependency set minimal (ADR-0002). Adding a dependency also
requires a `LICENSES.md` update in the same change. Do not commit model
weights, build outputs, reference checkouts (`references/`), or local
absolute paths / LAN addresses in new code or configs.

## Licensing

Contributions are dual-licensed MIT OR Apache-2.0, matching the workspace.
Preserve upstream copyright headers on any copied or derived file.
