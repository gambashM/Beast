# Beast

**Status: Active Development (Early Preview)** — milestones are gated and
verified incrementally (see `PROGRESS.md` and `PLAN.md`); do not expect a
stable release API.

Custom, bit-exact, hybrid inference engine for DeepSeek-V4.1 on consumer
hardware: Rust, CUDA (`sm_75`) for the GPU-dense path, Zen 4 AVX-512
VNNI+VBMI for the CPU routed-expert path, and Apple Silicon / Metal for the
planned Mac node. The design splits a model across a Windows node and a Mac
node by layer, so each node serves its own experts, engram rows, and KV from
its own RAM/NVMe and only activations cross the wire.

## Why bit-exact matters here

DeepSeek-V4.1's routing has many near-ties: a ~1e-7 logit perturbation can
flip a top-k member and cascade. Beast therefore treats parity as a gate, not
a guideline:

- The default path is **bit-exact** against the reference `matmul.rs`
  implementation. The regression anchor is the `replay2 --incr --dump-logits`
  SHA-256 prefix `A728EC0B...AEAAC1B22`, re-verified after every change to
  the default path.
- End-to-end parity is checked with `beast-check` (gate G1, now G1v2 in
  `docs/adr/ADR-0005-g1v2-parity-gate.md`): a fast kernel that fails the
  gate does not ship as the default, even if it is faster.
- Every optimized path keeps a slow-but-correct fallback (e.g. sequential
  pread when Direct I/O is unavailable, CPU scalar path when the GPU dense
  library did not build).

## Architecture highlights

- **VRAM-budgeted hybrid GPU/CPU execution.** `crates/beast-native/src/gpu.rs`
  queries `cudaMemGetInfo`, reserves headroom (`max(1 GiB, free/4)` plus
  scratch), uploads dense layers first, and spills the rest. Routed experts
  stay on the CPU; KV stays in DDR5 so VRAM use is flat against context.
- **Append-only KV decode.** Single-token streaming forwards reuse the
  captured dense prefill scratch and are byte-identical to dense forwards.
- **Measured hardware ceilings first.** N2-0 measured the development
  machine before writing kernels: DDR5 58.75 GB/s read, SN850X Direct-I/O
  sequential QD8 5.264 GB/s, RTX 2070 device-read 431 GB/s and FP16 tensor
  core GEMM 31.5 TFLOPS. See `docs/native/THEORY.md` and `BENCHMARKS.md`.
- **Dual-node, layer-partitioned roadmap.** `ARCHITECTURE.md` specifies a
  20/20-style layer split between a Windows node (RTX 2070, 64 GB DDR5)
  and a Mac node (Apple M4 Pro, 48 GB unified), with expert streaming from
  local NVMe and ~41 KB activation hops per token at partition boundaries.

## Verified milestones

Recorded in `PROGRESS.md` / `PLAN.md`; not re-run in every session.

- **M1A / M1A-R:** `beast-check` harness built in Python, then ported to a
  Rust workspace crate with CLI parity.
- **N1:** scalar/reference `beast-native` engine — 9 quantization formats
  bit-exact vs goldens (9 formats × 64 blocks), fp16↔f32 conversion exact
  over all 65,536 half patterns.
- **N2-0:** hardware ceilings measured (above); sparse expert reads and
  row-parallel matmul landed bit-exact.
- **N2-1:** append-only KV decode (dense 840 s → incremental ~128 s for
  `--gen 8`) and batched async Direct I/O, both SHA-verified bit-exact.
- **N2-2:** VRAM-budgeted resident GPU dense stack wired in; GPU-on and
  GPU-off both reproduce SHA `A728EC0B...`. Bit-exact `__dp4a` kernels
  verified for Q8_0/Q6_K/Q5_K.
- **N3-1:** G1v2 parity gate operationalized; fused dense launches landed
  bit-exact. Fast-kernel candidates failed end-to-end coherence, so the
  default remains bit-exact and fast kernels stay opt-in (`--fast-kernels`).

Roadmap beyond that: bit-exact Zen 4 AVX-512 VNNI+VBMI routed-expert pack
(N3-2), DDR5 routed-expert slab, and long-context work toward the model's
1,048,576-token `context_length` (gated today at 2K–4K; 200K+ is later
scope, per `docs/native/DEEPSEEK41-SPEC.md` §6).

## Prerequisites

- Rust toolchain (workspace: edition 2021, version 0.1.0).
- Windows + MSVC for the `beast-ffi` native Direct I/O library. On
  non-Windows hosts, or without the toolchain, that crate degrades to a
  stub and the engine falls back to the buffered path.
- CUDA Toolkit 13.5 (`nvcc`, `sm_75`) for the CUDA dense kernels; the
  `beast-ffi` build degrades to the stub without it.
- Python 3.11+ only for the retained Python reference harness in
  `tools/beast-check/`.
- Model weights are **not** included in this repository. Beast consumes
  GGUF shards matching the DeepSeek-V4.1 spec in `docs/native/`.

## Build and test

```sh
cargo build --workspace
cargo test --workspace
cargo clippy --workspace -- -D warnings
cargo fmt --check
```

## Layout

| Path | Contents |
|---|---|
| `crates/beast-native` | Scalar/reference DeepSeek-V4.1 engine, GPU dense wiring, quant, attention, tokenizer |
| `crates/beast-ffi` | The only `unsafe` boundary: safe Rust wrappers over `native/io-c` and the CUDA kernels |
| `crates/beast-check` | Rust benchmark/check harness (Rust port of `tools/beast-check`) |
| `native/cuda-sm75` | CUDA dense GEMV / streamed-prefill kernels (`sm_75`) |
| `native/kernels-cpu` | AVX-512 CPU kernel pack |
| `native/io-c` | Direct I/O C library used by `beast-ffi` |
| `tools/beast-check` | Python reference harness, configs, prompts, manifests |
| `docs/` | ADRs, milestone plans, research notes, DeepSeek-V4.1 spec |
| `scripts/` | Validation and table-generation scripts |
| `PLAN.md`, `PROGRESS.md`, `ROADMAP.md` | Run ledger, session-recovery state, milestone gates |

## License

Dual-licensed under either of:

- [MIT](LICENSE-MIT)
- [Apache-2.0](LICENSE-APACHE)

at your option (workspace `license = "MIT OR Apache-2.0"`). Third-party
components and their obligations are recorded in `LICENSES.md`; copied or
derived files keep their upstream copyright headers.
