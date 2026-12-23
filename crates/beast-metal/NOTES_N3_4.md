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

## Part 2 — Stage-2 runner (commit after `c681c10`)

### L33–39 tensor audit (ground truth: `beast-native` engine/attention, tensors JSON)

- `compress_ratios[33..40]` are all **1 (HCA)**, not 0. Layers 33–39 read
  layer-20 compressed KV rows and indexer top-k from layer 32 (33–35) /
  layer 36 (37–39); only layer 36 is an indexer source (adds BF16
  `indexer.attn_q_b`/`indexer.proj`). No layer 33–39 is a compressor or
  KV source. Dense attention weights are all Q6_K; shared experts Q5_K;
  norms/biases/HC F32; routed experts `*_exps` are IQ3_XXS (L33–34) /
  IQ2_S (L35–39) 3-D tensors.
- Op order implemented exactly as `engine.rs::run_forward_at_inner`:
  attn HC mixes → `hc_pre(pre_prev)` (layer 0 = identity copy-0) →
  `attn_norm` → attention (Q LoRA, RoPE offset `head_dim - n_rot`,
  F16-rounded KV, softmax-with-sinks, inverse RoPE, `wo_a` per-group →
  `wo_b`) → `hc_post` → FFN HC mixes → `hc_pre(attn pre)` → `ffn_norm` →
  router (√softplus, bias on probs, unbiased normalized weights ×1.5) +
  routed/shared MoE → `hc_post`. Head: `hc_pre(last FFN pre)` →
  `output_norm` → `output.weight`.
- `hc_mixes` affine/sinkhorn stay on CPU (24×4 tiny); `hc_fn` runs on GPU
  via `kernels::gemm`. Router is CPU-side host selection (readback of
  router logits), expert GEMMs on GPU, accumulation in slot order.

### Math mode

`-fmetal-math-mode=safe` (strictest) compiles and passes the full suite
(debug and release). Default and `relaxed` also compile on metalfe
32023.921. `build.rs` pins `safe`.

### Deviations (documented, not silent)

1. **Window-path attention**: real L33–39 attention needs Stage-1
   compressed-KV/indexer state (layer-20 comp rows, top-k selections),
   which the current framing cannot carry. The runner executes the
   own-layer window path (sliding window `n_swa`, plain RoPE, sinks) with
   the exact beast-native math. The synthetic model uses the same path on
   both sides, so parity is an exact-math comparison; real-model
   end-to-end correctness requires a compressed-KV transport extension.
2. **IQ experts rejected**: `Stage2Weights::from_loaded` fails loudly on
   `*_exps` IQ2_S/IQ3_XXS tensors. The GGUF loader inventories them
   (metadata only, `bytes: None`) and never buffers them. Only the dense
   attn/shared/output path runs on real shards.
3. **RoPE regime**: plain regime (`freq_base` configurable; 160000 for
   `Stage2Config::real()`) instead of compressed YaRN — consequence of
   deviation 1 (no comp rows to rotate in the compressed regime).
4. HC pre-mix chaining: the runner stores the last FFN pre-mix across
   steps; a fresh runner at `pos > 0` falls back to the zero-weight
   collapse (matches the CPU reference when `pre_prev_in` is absent).

### New kernels

`rope` (consecutive pairs, offset, invert), `kv_append`, `attn_decode`
(one thread per head; softmax mirrors `ops::softmax_row_sinks` exactly:
`wp = x*scale + mask`, `M = max(max wp, sink)`, denominator includes
`exp(sink - M)`, `n_keys <= 1024`). All in `shaders/kernels.metal`,
wrapped in `kernels.rs` as `rope_into` / `kv_append` / `attn_decode`,
plus arena-backed `gemm_resident` / `*_into` variants and
`ResidentWeight`. Weight uploads use page-aligned staging (4096-byte
rounded `StorageModeShared` buffers, written at offset 0).

### Multi-layer parity (synthetic 7-layer, F32 weights, seed fixed)

`tests/stage2_parity.rs` — GPU `Stage2Runner` vs pure-Rust `forward_cpu`,
positions 0..4, thresholds `max_rel <= 1e-4`, `cosine >= 0.99999`,
exact argmax and top-k ids:

| pos | max_rel | max_abs | cosine | compute (debug) |
|----:|--------:|--------:|-------:|----------------:|
| 0 | 4.022e-7 | 5.364e-7 | 1.000000000 | 127 ms |
| 1 | 6.574e-7 | 8.345e-7 | 1.000000000 | 259 ms |
| 2 | 5.933e-7 | 8.941e-7 | 1.000000000 | 222 ms |
| 3 | 6.365e-7 | 9.537e-7 | 1.000000000 | 331 ms |

Release: same metrics to all printed digits; compute 90–186 ms (debug
figures are dominated by synchronous dispatch + host readbacks, not
kernel time). The output head uses `dispatch_split` (hc_pre on CB A,
`output_norm` on CB B, joined by an `MTLEvent` kick/end).

### TCP loopback (`tests/stage2_loopback.rs`)

Spawns the real `beast-stage2 --synthetic` binary; 4 sequential steps
(pos 0..3) over the 60-byte CRC32 framing match the CPU reference
(selected token, top-k ids/logits/logprobs); reconnect at pos 0
reproduces the first step (KV reset); `--full-logits` debug mode returns
the full 256-vocab logits. Server stderr timing sample (debug build):
`recv_us≈10–14k, compute_us≈160–350k, topk_us≈320, serialize_us≈2–3`.

### GGUF loader

`src/gguf_stage2.rs`: self-contained GGUF v2/v3 parser (KV types 0..=12,
tensor infos, `general.alignment`, data-section alignment), multi-shard
discovery, selective load of `start_layer..end_layer` +
`output_norm`/`output.weight`, executable-byte budget gate before any
tensor bytes are read (Jetsam guard), `upload_page_aligned`. Validated
only by synthetic fixtures in this commit — no DeepSeek-V4.1 shard was
present locally (only vocab GGUFs in the read-only llama.cpp checkout),
so real-shard header parsing is untested here.

### Verification (Part 2)

`cargo test -j 4` and `--release`: **53 passed, 0 failed** (35 lib +
13 GPU parity + 3 stage-2 parity + 2 loopback). `cargo clippy
--all-targets -- -D warnings` clean; `cargo fmt --check` clean. Still
isolated: `git status` shows only `crates/beast-metal/`.
