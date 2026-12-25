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

## Part 3 — IQ routed experts + HCA ratio-1 attention

### IQ GEMM kernels (Step 1)

`gemm_iq2_xxs` / `gemm_iq2_s` / `gemm_iq3_xxs` in `shaders/kernels.metal`
mirror the CPU Q8_K integer dots in `quant.rs` one-for-one (generated
`constant` lookup tables from `beast-native/src/quant/tables_gen.rs`,
shared with `src/quant_tables.rs`). GPU vs CPU, `m=2, n_rows=3,
n_cols=512`:

| format | max_rel | cosine |
|--------|--------:|-------:|
| IQ2_XXS | 6.785e-9 | 1.000000000 |
| IQ2_S | 1.916e-8 | 1.000000000 |
| IQ3_XXS | 1.243e-9 | 1.000000000 |

All finite values of the three frozen goldens are bit-exact vs
`dequantize_row`; the one NaN-scale block (fp16 `0x7d6e`) is accepted as
any NaN because NaN payload/sign propagation differs between debug and
release codegen. GGUF loader now buffers IQ expert tensors
(`is_executable_type` includes 16/18/22); `Stage2Weights::from_loaded`
slices 3-D expert tensors per expert. IQ2_S/IQ3_XXS are the L33-39
formats; IQ2_XXS is implemented for completeness.

### HCA ratio-1 attention (Step 2)

Transport: flag bit 2 `FLAG_HCA_STATE_PRESENT` on the unchanged 60-byte
header, with a 16-byte sub-header (`n_comp, comp_dim, n_topk, n_cand`)
then comp rows, `topk32`, `cand`. At M=1 with real geometry the HCA
state adds **4,636 bytes** (16 + 640×4 comp row + 512×4 topk32 + 3×4
cand); worst case with a full 2,048-entry candidate list it is 12,816
bytes. The runner appends one comp row per token into an HCA cache
reset at `pos == 0`; layers before the indexer layer use `topk32`,
the indexer layer computes its own top-k (RoPE'd `idx_qb`, scaled
`idx_proj`, relu-weighted tail scores, visibility `j < pos+1`,
candidate-block mask), and later layers reuse it. GPU side:
`attn_decode_hca` (window keys then compressed-latent keys, sink
softmax, `n_win + n_comp <= 2048`).

Multi-layer GPU vs `forward_cpu` parity, pos 0..3 (release), thresholds
`max_rel <= 1e-4`, `cosine >= 0.99999`, exact argmax/top-k, no
NaN/Inf — all four runs (window+F32, window+IQ2_XXS, HCA+IQ2_S,
HCA+IQ3_XXS) pass; observed `max_rel` 3.07e-7 .. 6.98e-7, `max_abs`
<= 1.67e-6, cosine 1.000000000, compute 28-50 ms. TCP loopback
(`loopback_hca_iq_experts`, `--hca` + IQ2_S) matches the CPU reference
over 4 steps and reproduces step 0 on reconnect.

### Remaining deviations

- Compressed RoPE (resolved in the polish commit): `RopeRegime` in
  `src/rope.rs` ports beast-native `ops/rope.rs` exactly — plain regime
  for ratio-0/window mode, compressed YaRN for HCA (freq_base 160000,
  freq_scale 1/16, ext_factor 1.0, attn_factor cancelling mscale,
  betas 32/1, n_ctx_orig 65536, corr_dims [15, 25] at n_rot 64). One
  host cache builder feeds both the GPU `rope` kernel and
  `forward_cpu`. GPU vs CPU parity at pos 0/17/4096/65536:
  max_rel <= 1e-6, cosine >= 0.999999, zero NaN/Inf; HCA+IQ
  multi-layer parity still passes with compressed RoPE enabled.
- The indexer layer's `idx_qb`/`idx_proj` run as F32 synthetic weights
  in tests; the real file stores them BF16 (runner handles BF16 via
  host-side activation conversion).
- GGUF loader still validated only by synthetic fixtures; no real
  DeepSeek-V4.1 shard was available locally — the only remaining
  unverified item.
- `max_seq` cap for the HCA kernel is 2048 total keys; real
  128-window + up to 512 comp rows fits comfortably.

### Verification (Part 3)

`cargo test -j 4` and `--release`: **66 passed, 0 failed** each
(40 lib + 17 GPU parity + 6 stage-2 parity + 3 loopback).
`cargo clippy --all-targets -- -D warnings` and `cargo fmt --check`
clean. Still isolated: `git status` shows only `crates/beast-metal/`.

### Polish: compressed RoPE

`cargo test -j 4` and `--release`: **71 passed, 0 failed** each
(44 lib + 18 GPU parity + 6 stage-2 parity + 3 loopback).
