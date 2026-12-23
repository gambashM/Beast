# N3-4 — `crates/beast-metal` Stage-2 backend (Direct Metal)

Pure Rust + Direct Metal backend for DeepSeek-V4.1 layers 33–39 dense +
`output.weight`. Zero `libmlx`, zero Python. Isolated crate on branch
`feat/n3-4-metal`; **not** wired into the root workspace and no shared
files were edited (`crates/beast-native/*`, root `Cargo.toml`, `PLAN.md`,
`PROGRESS.md` untouched). Build/test standalone:

```sh
cargo test --manifest-path crates/beast-metal/Cargo.toml -j 4
cargo clippy --manifest-path crates/beast-metal/Cargo.toml -j 4 --all-targets -- -D warnings
cargo fmt --manifest-path crates/beast-metal/Cargo.toml -- --check
```

Verified 2026-12-23 on Apple M4 Pro (Mac16,8), macOS 27.4, Xcode 27.4,
Metal toolchain 32023.921: 30 lib tests + 13 GPU parity tests pass in
debug and release.

## Layout

| Path | Role |
|---|---|
| `build.rs` | AOT-compiles `shaders/kernels.metal` with `xcrun -sdk macosx metal -std=metal3.2 -mmacos-version-min=14.0` into `OUT_DIR/beast.metallib` |
| `src/ffi.rs` | **The only `unsafe` module.** `objc2-metal 0.3.2` bindings, `MTLBuffer` read/write, `MTLEvent`, Darwin `TASK_VM_INFO` (`phys_footprint`) |
| `src/context.rs` | `MetalContext`: device, queue, `newLibraryWithData`, PSO cache, `dispatch_sync`, dual-buffer `dispatch_split` (`MTLEvent` kick/end), `warmup()`, memory snapshot/budget guard |
| `src/arena.rs` | Bump arena over one `StorageModeShared` `MTLBuffer` |
| `src/kernels.rs` | Safe GPU wrappers: `gemm`, `rmsnorm(_weighted)`, `swiglu_clamp`, `hc_pre/post`, `topk`, `logits_minmax`, `histogram_64` |
| `src/quant.rs` | CPU reference: fp16/BF16, Q8_K/Q8_0 activation quantization, dequantizers, integer dots for Q5_K/Q6_K/Q8_0, `gemm_cpu` |
| `src/ops.rs` | CPU reference: RMSNorm, SwiGLU clamp, deterministic top-k/argmax, 64-bin histogram |
| `src/hc.rs` | CPU reference: generic-HC `hc_pre`/`hc_post`, sinkhorn, `hc_mixes_from_row`, `build_hc_mixes` |
| `src/transport.rs` | Stage-1↔Stage-2 binary framing: zero-allocation `*_into` encode/decode, CRC32, loopback TCP tests |
| `shaders/kernels.metal` | 13 kernels (see below) |
| `tests/gpu_parity.rs` | GPU-vs-CPU parity tests, incl. synthetic 129,280-vocab Q6_K projection |

Ground truth (read-only): `crates/beast-native/src/quant/{matmul,dequant,fp16}.rs`,
`hc.rs`, `ops/{rmsnorm,act,topk}.rs`, `ops/sinkhorn.rs`,
`docs/native/DEEPSEEK41-SPEC.md`.

## Kernel design

- **GEMV/GEMM** (`M=1`, small-batch `M=2..8`): one thread per `(m, row)`,
  sequential ascending-k accumulation. F32/BF16 dot directly; Q8_0/Q5_K/Q6_K
  quantize activations on the host with the same routines as `gemm_cpu`
  (Q8_0 activations for Q8_0 weights, Q8_K otherwise) and the GPU runs
  integer grouped accumulation (per 32/16-element scale group), algebraically
  identical to the ggml aux32 dots. All kernels guard out-of-range tids.
- **RMSNorm** (+ fused weight): one thread per row, sequential accumulation.
- **SwiGLU**: elementwise, exact `swiglu_clamp` form (limit 10.0 in production).
- **HC**: `hc_pre` (h=0 seeds, then ascending) and `hc_post` (x·post seeds,
  then src ascending), weight-outer over `n_embd`, HC generic 1..=8
  (production HC=4). `hc_fn` GEMM runs on GPU; the 4×4 affine/sinkhorn
  stays CPU (`hc_mixes_from_row`).
- **Top-K**: exact SRAM kernel (per-thread local top-K, threadgroup-shared
  merge in thread order, thread 0 writes) — values descending, ties by
  ascending index, K ≤ 16, one 128-thread threadgroup. A separate
  64-bin `histogram_64` kernel (64-thread threadgroup) is provided as
  diagnostic/pruning telemetry only; the brief's "64-bin histogram top-K"
  is **not** used as the exact path because a pure histogram cannot
  resolve ties or return exact ids. `logits_minmax` feeds histogram bounds.

## Parity definition

`src/parity.rs`: all values finite; `max_rel = max|a−e| / max(1, max|e|)`
(scale-normalized, so near-zero logits don't explode the metric);
`cosine = (a·e)/(|a||e|)`. Gate: **`max_rel <= 1e-5`, `cosine >= 0.999999`**,
plus exact argmax and exact top-k index order on the synthetic
129,280-vocab Q6_K projection (256-wide block per row, 27.1 MiB weight).

## Deviations / findings

1. **No `double` in Metal on Apple Silicon** (compiler error, verified):
   CPU RMSNorm accumulates squares in f64; GPU uses sequential f32.
   Parity at n=5120 passes the 1e-5 gate (f32 error ~1e-7 relative).
2. **`-target arm64-apple-macos14.0` crashes the Metal frontend**
   (exit 133, even on a trivial kernel; omitting `-target` works — host
   arch is arm64). `build.rs` omits `-target` deliberately.
3. **`objc2-metal 0.3.2` uses camelCase ObjC method names**
   (`newBufferWithLength_options`, …), not snake_case. `signaledValue`
   lives on `MTLSharedEvent`, so events are created via `newSharedEvent`.
4. **`phys_footprint` struct trap**: `page_size` in `task_vm_info` is
   `integer_t` (i32), not `mach_vm_size_t`. Getting this wrong reads
   `phys_footprint == 0`; verified against a C probe
   (`offsetof(phys_footprint) == 144`).
5. Grid padding: `dispatchThreads` requires the grid to be a multiple of
   the threadgroup size, so every kernel guards out-of-range threads
   (caught by the n=5120 RMSNorm test — padded threads wrote past the
   output buffer).
6. **Transport header is 60 bytes** (three u64 timing fields), not 56.
   Format: `BMT1`, version, msg type, flags, payload_len, m, n,
   layer_start (33), dtype (F32/FP16/BF16), hc_count, k, seq_id, position,
   t_encode/t_compute/t_serialize (µs), payload, payload-only CRC32.
   Requests carry hidden `[m,5120]` + optional HC residuals; responses
   carry token ID, top-k ids/logits/logprobs, and optional full-logit
   debug. The loopback test pins encode+decode well under 1 ms.

## Scope limits

- Dense types only: F32 / BF16 / Q8_0 / Q5_K / Q6_K. IQ*/Q2_K expert
  formats live on Windows Stage-1 and are not duplicated here.
- Attention (Q6_K) and shared experts are covered by the same GEMM
  kernels; full L33–39 block orchestration (attention, MoE routing) is
  Lane-1 integration work, not this crate.
- Dispatches are synchronous in the safe layer except `dispatch_split`;
  persistent/batched command-buffer pipelining is future work.
