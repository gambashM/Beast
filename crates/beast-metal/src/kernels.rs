//! Safe GPU kernel wrappers.
//!
//! Every function validates shapes exactly like its CPU reference, uploads
//! inputs as `StorageModeShared` buffers, dispatches synchronously, and
//! reads back `Vec`s. Quantized GEMMs quantize activations on the host with
//! the same routines as `gemm_cpu` (Q8_K for Q5_K/Q6_K, Q8_0 for Q8_0), so
//! GPU/CPU parity compares the same quantized math.

use crate::context::{f32_bytes, round_up, BufferBinding, Dispatch, MetalContext};
use crate::error::MetalError;
use crate::fp16::{bf16_bits_to_f32, f32_to_bf16_bits, fp16_to_f32};
use crate::quant::{quantize_row_q8_0, quantize_row_q8_k, Q8KBlock, Q8_0Block, QuantType};

/// Grid for the TM=4-tiled `*_batch` kernels: one simdgroup per
/// (weight row, 4-token tile), four simdgroups per 128-thread
/// threadgroup. `m % 4 != 0` tiles are guarded inside the kernel.
fn batch_grid(m: usize, n_rows: usize) -> usize {
    round_up(m.div_ceil(4) * n_rows, 4) * 128
}

fn upload(ctx: &MetalContext, bytes: &[u8]) -> Result<crate::ffi::Buffer, MetalError> {
    // Page-aligned staging: length rounded up to a 4096-byte page, bytes
    // written at offset 0 (never newBufferWithBytesNoCopy on unaligned
    // file offsets — see gguf_stage2::upload_page_aligned).
    let len = bytes.len().div_ceil(4096) * 4096;
    let buf = ctx.make_buffer_len(len)?;
    if !bytes.is_empty() {
        ctx.buffer_write(&buf, bytes, 0)?;
    }
    Ok(buf)
}

fn upload_f32(ctx: &MetalContext, v: &[f32]) -> Result<crate::ffi::Buffer, MetalError> {
    upload(ctx, &f32_bytes(v))
}

fn upload_u32(ctx: &MetalContext, v: &[u32]) -> Result<crate::ffi::Buffer, MetalError> {
    upload(ctx, &crate::context::u32_bytes(v))
}

fn alloc_out(ctx: &MetalContext, len: usize) -> Result<crate::ffi::Buffer, MetalError> {
    ctx.make_buffer_len(len * 4)
}

fn read_f32(
    ctx: &MetalContext,
    buf: &crate::ffi::Buffer,
    len: usize,
) -> Result<Vec<f32>, MetalError> {
    let mut bytes = vec![0u8; len * 4];
    ctx.buffer_read(buf, &mut bytes, 0)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_bits(u32::from_le_bytes(*c)))
        .collect())
}

fn read_u32(
    ctx: &MetalContext,
    buf: &crate::ffi::Buffer,
    len: usize,
) -> Result<Vec<u32>, MetalError> {
    let mut bytes = vec![0u8; len * 4];
    ctx.buffer_read(buf, &mut bytes, 0)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}

/// Quantized activation buffers for one GEMM: `qs` byte patterns and the
/// per-block dequant scales as f32.
struct ActBuffers {
    qs: crate::ffi::Buffer,
    d: crate::ffi::Buffer,
}

fn quantize_act_buffers(
    ctx: &MetalContext,
    wt: QuantType,
    x: &[f32],
    m: usize,
    n_cols: usize,
) -> Result<ActBuffers, MetalError> {
    match wt {
        QuantType::Q8_0 => {
            let n_blocks = n_cols / 32;
            let mut blocks = vec![Q8_0Block::default(); m * n_blocks];
            for mi in 0..m {
                quantize_row_q8_0(
                    &x[mi * n_cols..(mi + 1) * n_cols],
                    &mut blocks[mi * n_blocks..(mi + 1) * n_blocks],
                )?;
            }
            let mut qs = Vec::with_capacity(m * n_cols);
            let mut d = Vec::with_capacity(m * n_blocks);
            for b in &blocks {
                qs.extend(b.qs.iter().map(|&q| q as u8));
                d.push(fp16_to_f32(b.d));
            }
            Ok(ActBuffers {
                qs: upload(ctx, &qs)?,
                d: upload_f32(ctx, &d)?,
            })
        }
        _ => {
            let n_blocks = n_cols / 256;
            let mut blocks = vec![Q8KBlock::default(); m * n_blocks];
            for mi in 0..m {
                quantize_row_q8_k(
                    &x[mi * n_cols..(mi + 1) * n_cols],
                    &mut blocks[mi * n_blocks..(mi + 1) * n_blocks],
                )?;
            }
            let mut qs = Vec::with_capacity(m * n_cols);
            let mut d = Vec::with_capacity(m * n_blocks);
            for b in &blocks {
                qs.extend(b.qs.iter().map(|&q| q as u8));
                d.push(b.d);
            }
            Ok(ActBuffers {
                qs: upload(ctx, &qs)?,
                d: upload_f32(ctx, &d)?,
            })
        }
    }
}

fn check_gemm_shape(
    wt: QuantType,
    w: &[u8],
    n_rows: usize,
    n_cols: usize,
    x: &[f32],
    m: usize,
) -> Result<(), MetalError> {
    if m == 0 || n_rows == 0 || n_cols == 0 {
        return Err(MetalError::invalid("gemm: zero dimension"));
    }
    let be = wt.block_elems();
    if !n_cols.is_multiple_of(be) {
        return Err(MetalError::bad_shape("gemm: n_cols", n_cols, be));
    }
    let row_bytes = n_cols / be * wt.block_bytes();
    if w.len() != n_rows * row_bytes {
        return Err(MetalError::bad_shape(
            "gemm: w.len()",
            w.len(),
            n_rows * row_bytes,
        ));
    }
    if x.len() != m * n_cols {
        return Err(MetalError::bad_shape("gemm: x.len()", x.len(), m * n_cols));
    }
    Ok(())
}

/// GPU GEMM: `y[m * n_rows + r] = dot(W row r, x[m * n_cols..])` for
/// F32 / BF16 / Q8_0 / Q5_K / Q6_K / IQ2_XXS / IQ3_XXS / IQ2_S weights.
/// IQ types use Q8_K activation quantization, exactly like the K-quants.
pub fn gemm(
    ctx: &MetalContext,
    wt: QuantType,
    w: &[u8],
    n_rows: usize,
    n_cols: usize,
    x: &[f32],
    m: usize,
) -> Result<Vec<f32>, MetalError> {
    check_gemm_shape(wt, w, n_rows, n_cols, x, m)?;
    let y = alloc_out(ctx, m * n_rows)?;
    match wt {
        QuantType::F32 => {
            let wb = upload(ctx, w)?;
            let xb = upload_f32(ctx, x)?;
            if m == 1 {
                ctx.dispatch_sync(
                    "gemm_f32_m1",
                    &[
                        BufferBinding::new(wb, 0),
                        BufferBinding::new(xb, 1),
                        BufferBinding::new(y.clone(), 2),
                    ],
                    &[n_rows as u32, n_cols as u32, 0, 0],
                    round_up(n_rows, 4) * 128,
                    128,
                )?;
            } else {
                ctx.dispatch_sync(
                    "gemm_f32_batch",
                    &[
                        BufferBinding::new(wb, 0),
                        BufferBinding::new(xb, 1),
                        BufferBinding::new(y.clone(), 2),
                    ],
                    &[m as u32, n_rows as u32, n_cols as u32, 0, 0],
                    batch_grid(m, n_rows),
                    128,
                )?;
            }
        }
        QuantType::BF16 => {
            let mut xb_bytes = Vec::with_capacity(x.len() * 2);
            for &v in x {
                xb_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            let wb = upload(ctx, w)?;
            let xb = upload(ctx, &xb_bytes)?;
            if m == 1 {
                ctx.dispatch_sync(
                    "gemm_bf16_m1",
                    &[
                        BufferBinding::new(wb, 0),
                        BufferBinding::new(xb, 1),
                        BufferBinding::new(y.clone(), 2),
                    ],
                    &[n_rows as u32, n_cols as u32, 0, 0],
                    round_up(n_rows, 4) * 128,
                    128,
                )?;
            } else {
                ctx.dispatch_sync(
                    "gemm_bf16_batch",
                    &[
                        BufferBinding::new(wb, 0),
                        BufferBinding::new(xb, 1),
                        BufferBinding::new(y.clone(), 2),
                    ],
                    &[m as u32, n_rows as u32, n_cols as u32, 0, 0],
                    batch_grid(m, n_rows),
                    128,
                )?;
            }
        }
        QuantType::Q8_0
        | QuantType::Q5_K
        | QuantType::Q6_K
        | QuantType::IQ2_XXS
        | QuantType::IQ3_XXS
        | QuantType::IQ2_S => {
            let act = quantize_act_buffers(ctx, wt, x, m, n_cols)?;
            let (name, params, grid) = if m == 1 {
                // simdgroup GEMV: 4 simdgroups (128 threads) per row block.
                let n = match wt {
                    QuantType::Q8_0 => "gemm_q8_0_m1",
                    QuantType::Q5_K => "gemm_q5_k_m1",
                    QuantType::Q6_K => "gemm_q6_k_m1",
                    QuantType::IQ2_XXS => "gemm_iq2_xxs_m1",
                    QuantType::IQ3_XXS => "gemm_iq3_xxs_m1",
                    _ => "gemm_iq2_s_m1",
                };
                (
                    n,
                    vec![n_rows as u32, n_cols as u32, 0, 0],
                    round_up(n_rows, 4) * 128,
                )
            } else {
                let n = match wt {
                    QuantType::Q8_0 => "gemm_q8_0_batch",
                    QuantType::Q5_K => "gemm_q5_k_batch",
                    QuantType::Q6_K => "gemm_q6_k_batch",
                    QuantType::IQ2_XXS => "gemm_iq2_xxs_batch",
                    QuantType::IQ3_XXS => "gemm_iq3_xxs_batch",
                    _ => "gemm_iq2_s_batch",
                };
                (
                    n,
                    vec![m as u32, n_rows as u32, n_cols as u32, 0, 0],
                    batch_grid(m, n_rows),
                )
            };
            ctx.dispatch_sync(
                name,
                &[
                    BufferBinding::new(upload(ctx, w)?, 0),
                    BufferBinding::new(act.qs, 1),
                    BufferBinding::new(act.d, 2),
                    BufferBinding::new(y.clone(), 3),
                ],
                &params,
                grid,
                128,
            )?;
        }
    }
    read_f32(ctx, &y, m * n_rows)
}

/// RMSNorm over `rows` rows of length `n`.
pub fn rmsnorm(ctx: &MetalContext, x: &[f32], n: usize, eps: f32) -> Result<Vec<f32>, MetalError> {
    if n == 0 || !x.len().is_multiple_of(n) {
        return Err(MetalError::bad_shape("rmsnorm: x.len()", x.len(), n));
    }
    let rows = x.len() / n;
    let y = alloc_out(ctx, x.len())?;
    ctx.dispatch_sync(
        "rmsnorm",
        &[
            BufferBinding::new(upload_f32(ctx, x)?, 0),
            BufferBinding::new(y.clone(), 1),
        ],
        &[n as u32, eps.to_bits(), rows as u32],
        rows * 128,
        128,
    )?;
    read_f32(ctx, &y, x.len())
}

/// Fused RMSNorm + weight multiply.
pub fn rmsnorm_weighted(
    ctx: &MetalContext,
    x: &[f32],
    w: &[f32],
    n: usize,
    eps: f32,
) -> Result<Vec<f32>, MetalError> {
    if n == 0 || !x.len().is_multiple_of(n) || w.len() != n {
        return Err(MetalError::bad_shape("rmsnorm_weighted: shape", x.len(), n));
    }
    let rows = x.len() / n;
    let y = alloc_out(ctx, x.len())?;
    ctx.dispatch_sync(
        "rmsnorm_weighted",
        &[
            BufferBinding::new(upload_f32(ctx, x)?, 0),
            BufferBinding::new(upload_f32(ctx, w)?, 1),
            BufferBinding::new(y.clone(), 2),
        ],
        &[n as u32, eps.to_bits(), rows as u32],
        rows * 128,
        128,
    )?;
    read_f32(ctx, &y, x.len())
}

/// Elementwise SwiGLU with clamp (limit 10.0 in production).
pub fn swiglu_clamp(
    ctx: &MetalContext,
    gate: &[f32],
    up: &[f32],
    limit: f32,
) -> Result<Vec<f32>, MetalError> {
    if gate.len() != up.len() || gate.is_empty() {
        return Err(MetalError::bad_shape(
            "swiglu_clamp: gate/up len",
            gate.len(),
            up.len(),
        ));
    }
    let y = alloc_out(ctx, gate.len())?;
    ctx.dispatch_sync(
        "swiglu_clamp",
        &[
            BufferBinding::new(upload_f32(ctx, gate)?, 0),
            BufferBinding::new(upload_f32(ctx, up)?, 1),
            BufferBinding::new(y.clone(), 2),
        ],
        &[gate.len() as u32, limit.to_bits()],
        round_up(gate.len(), 128),
        128,
    )?;
    read_f32(ctx, &y, gate.len())
}

/// HC pre-mix: residual `[n_embd, hc, nt]`, weights `[hc, nt]`
/// -> `[n_embd, nt]`.
pub fn hc_pre(
    ctx: &MetalContext,
    x: &[f32],
    n_embd: usize,
    hc: usize,
    nt: usize,
    weights: &[f32],
) -> Result<Vec<f32>, MetalError> {
    if x.len() != hc * n_embd * nt || weights.len() != hc * nt {
        return Err(MetalError::bad_shape(
            "hc_pre: shape",
            x.len(),
            hc * n_embd * nt,
        ));
    }
    let y = alloc_out(ctx, n_embd * nt)?;
    ctx.dispatch_sync(
        "hc_pre",
        &[
            BufferBinding::new(upload_f32(ctx, x)?, 0),
            BufferBinding::new(upload_f32(ctx, weights)?, 1),
            BufferBinding::new(y.clone(), 2),
        ],
        &[n_embd as u32, hc as u32, nt as u32],
        round_up(n_embd * nt, 128),
        128,
    )?;
    read_f32(ctx, &y, n_embd * nt)
}

/// HC post-mix: `x [n_embd, nt]`, residual `[n_embd, hc, nt]`,
/// post `[hc, nt]`, comb `[(dst*hc+src)*nt + t]` -> residual layout.
#[allow(clippy::too_many_arguments)] // one argument per tensor/layout dimension
pub fn hc_post(
    ctx: &MetalContext,
    x: &[f32],
    residual: &[f32],
    post: &[f32],
    comb: &[f32],
    n_embd: usize,
    hc: usize,
    nt: usize,
) -> Result<Vec<f32>, MetalError> {
    if x.len() != n_embd * nt
        || residual.len() != hc * n_embd * nt
        || post.len() != hc * nt
        || comb.len() != hc * hc * nt
    {
        return Err(MetalError::bad_shape(
            "hc_post: shape",
            residual.len(),
            hc * n_embd * nt,
        ));
    }
    let y = alloc_out(ctx, hc * n_embd * nt)?;
    ctx.dispatch_sync(
        "hc_post",
        &[
            BufferBinding::new(upload_f32(ctx, x)?, 0),
            BufferBinding::new(upload_f32(ctx, residual)?, 1),
            BufferBinding::new(upload_f32(ctx, post)?, 2),
            BufferBinding::new(upload_f32(ctx, comb)?, 3),
            BufferBinding::new(y.clone(), 4),
        ],
        &[n_embd as u32, hc as u32, nt as u32],
        round_up(hc * n_embd * nt, 128),
        128,
    )?;
    read_f32(ctx, &y, hc * n_embd * nt)
}

/// Exact SRAM top-k: values descending, ties by ascending index.
/// `k` must be in 1..=16.
pub fn topk(
    ctx: &MetalContext,
    logits: &[f32],
    k: usize,
) -> Result<(Vec<u32>, Vec<f32>), MetalError> {
    if logits.is_empty() || k == 0 || k > 16 || k > logits.len() {
        return Err(MetalError::bad_shape("topk: k", k, 16));
    }
    let ids = upload_u32(ctx, &vec![0u32; k])?;
    let vals = alloc_out(ctx, k)?;
    ctx.dispatch_sync(
        "topk_sram",
        &[
            BufferBinding::new(upload_f32(ctx, logits)?, 0),
            BufferBinding::new(ids.clone(), 1),
            BufferBinding::new(vals.clone(), 2),
        ],
        &[logits.len() as u32, k as u32],
        128,
        128,
    )?;
    Ok((read_u32(ctx, &ids, k)?, read_f32(ctx, &vals, k)?))
}

/// (min, max) of a logits vector.
pub fn logits_minmax(ctx: &MetalContext, logits: &[f32]) -> Result<(f32, f32), MetalError> {
    if logits.is_empty() {
        return Err(MetalError::invalid("logits_minmax: empty input"));
    }
    let lo = alloc_out(ctx, 1)?;
    let hi = alloc_out(ctx, 1)?;
    ctx.dispatch_sync(
        "logits_minmax",
        &[
            BufferBinding::new(upload_f32(ctx, logits)?, 0),
            BufferBinding::new(lo.clone(), 1),
            BufferBinding::new(hi.clone(), 2),
        ],
        &[logits.len() as u32],
        128,
        128,
    )?;
    let l = read_f32(ctx, &lo, 1)?;
    let h = read_f32(ctx, &hi, 1)?;
    Ok((l[0], h[0]))
}

/// 64-bin histogram over `[lo, hi]` (bin rule matches `ops::histogram_64`).
pub fn histogram_64(
    ctx: &MetalContext,
    values: &[f32],
    lo: f32,
    hi: f32,
) -> Result<[u32; 64], MetalError> {
    if values.is_empty() {
        return Err(MetalError::invalid("histogram_64: empty input"));
    }
    let counts = upload_u32(ctx, &[0u32; 64])?;
    ctx.dispatch_sync(
        "histogram_64",
        &[
            BufferBinding::new(upload_f32(ctx, values)?, 0),
            BufferBinding::new(counts.clone(), 1),
        ],
        &[values.len() as u32, lo.to_bits(), hi.to_bits()],
        64,
        64,
    )?;
    let v = read_u32(ctx, &counts, 64)?;
    let mut out = [0u32; 64];
    out.copy_from_slice(&v);
    Ok(out)
}

/// Decode BF16 bit patterns (convenience for `gemm_bf16` test fixtures).
pub fn bf16_decode(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| bf16_bits_to_f32(b)).collect()
}

// ======================================================================
// Arena-backed / resident-weight variants (Stage-2 decode hot path).
//
// Weights are uploaded once as `ResidentWeight`; activations live in a
// pre-allocated `Arena` (rewound once per decode step). These dispatch
// into existing buffers via `BufferBinding::at` and never allocate a
// per-token MTLBuffer. Quantized-activation buffers are carved from the
// arena (after the caller's scratch slices) and written with
// `buffer_write` before dispatch.
// ======================================================================

use crate::arena::Arena;

/// A weight matrix uploaded once and reused across decode steps.
///
/// `buffer` is always the final, page-aligned `StorageModeShared`
/// `MTLBuffer`. For members of a 3-D expert stack (`ffn_*_exps`), one
/// buffer holds the whole stack and `byte_offset` selects expert `e`'s
/// slice (`e * rows * row_bytes`); the quant kernels take that offset
/// as a `u64` param and bind the buffer at offset 0, so no copy-slicing
/// into per-expert buffers ever happens. Standalone tensors have
/// `byte_offset == 0`.
#[derive(Clone)]
pub struct ResidentWeight {
    pub buffer: crate::ffi::Buffer,
    pub wt: QuantType,
    pub n_rows: usize,
    pub n_cols: usize,
    pub byte_offset: u64,
}

impl ResidentWeight {
    pub fn upload(
        ctx: &MetalContext,
        wt: QuantType,
        bytes: &[u8],
        n_rows: usize,
        n_cols: usize,
    ) -> Result<Self, MetalError> {
        Self::validate_geometry(wt, n_rows, n_cols, bytes.len() as u64)?;
        Ok(Self {
            buffer: upload(ctx, bytes)?,
            wt,
            n_rows,
            n_cols,
            byte_offset: 0,
        })
    }

    fn validate_geometry(
        wt: QuantType,
        n_rows: usize,
        n_cols: usize,
        nbytes: u64,
    ) -> Result<usize, MetalError> {
        let be = wt.block_elems();
        if !n_cols.is_multiple_of(be) || n_rows == 0 || n_cols == 0 {
            return Err(MetalError::invalid("ResidentWeight: bad geometry"));
        }
        let row_bytes = n_cols / be * wt.block_bytes();
        if nbytes != n_rows as u64 * row_bytes as u64 {
            return Err(MetalError::bad_shape(
                "ResidentWeight: bytes",
                nbytes as usize,
                n_rows * row_bytes,
            ));
        }
        Ok(row_bytes)
    }

    /// Allocate the final buffer once and fill it directly from a GGUF
    /// shard file at `file_offset` (1 MiB `pread` chunks into the
    /// buffer's `contents()`) — no host `Vec` staging copy.
    pub fn upload_file(
        ctx: &MetalContext,
        path: &std::path::Path,
        file_offset: u64,
        nbytes: u64,
        wt: QuantType,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<Self, MetalError> {
        Self::validate_geometry(wt, n_rows, n_cols, nbytes)?;
        let len = (nbytes as usize).div_ceil(4096) * 4096;
        let buffer = ctx.make_buffer_len(len)?;
        let file = std::fs::File::open(path)
            .map_err(|e| MetalError::invalid(format!("open {}: {e}", path.display())))?;
        crate::ffi::buffer_fill_from_file(&buffer, &file, file_offset, nbytes)?;
        Ok(Self {
            buffer,
            wt,
            n_rows,
            n_cols,
            byte_offset: 0,
        })
    }

    /// Upload one 3-D expert tensor (`[cols, rows, n_experts]`,
    /// dim0-contiguous) into a **single** `MTLBuffer` and return one
    /// `ResidentWeight` view per expert, all sharing that buffer and
    /// distinguished only by `byte_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_expert_stack(
        ctx: &MetalContext,
        path: &std::path::Path,
        file_offset: u64,
        nbytes: u64,
        wt: QuantType,
        n_rows: usize,
        n_cols: usize,
        n_experts: usize,
    ) -> Result<Vec<Self>, MetalError> {
        let row_bytes = Self::validate_geometry(wt, n_rows, n_cols, nbytes / n_experts as u64)?;
        let expert_bytes = n_rows * row_bytes;
        if nbytes != n_experts as u64 * expert_bytes as u64 {
            return Err(MetalError::bad_shape(
                "upload_expert_stack: nbytes",
                nbytes as usize,
                n_experts * expert_bytes,
            ));
        }
        let len = (nbytes as usize).div_ceil(4096) * 4096;
        let buffer = ctx.make_buffer_len(len)?;
        let file = std::fs::File::open(path)
            .map_err(|e| MetalError::invalid(format!("open {}: {e}", path.display())))?;
        crate::ffi::buffer_fill_from_file(&buffer, &file, file_offset, nbytes)?;
        Ok((0..n_experts)
            .map(|e| Self {
                buffer: buffer.clone(),
                wt,
                n_rows,
                n_cols,
                byte_offset: e as u64 * expert_bytes as u64,
            })
            .collect())
    }

    pub fn row_bytes(&self) -> usize {
        self.n_cols / self.wt.block_elems() * self.wt.block_bytes()
    }
}

fn arena_write_f32(
    ctx: &MetalContext,
    arena: &Arena,
    slice: crate::arena::ArenaSlice,
    v: &[f32],
) -> Result<(), MetalError> {
    ctx.buffer_write(arena.buffer(), &f32_bytes(v), slice.offset)
}

/// A GPU-quantized f32 activation in arena scratch: `qs` (int8 bytes),
/// `d` (f32 scale per 256-element block) and `bsums` (int16[16] per
/// block, computed for parity with the CPU `Q8KBlock` but not consumed
/// by the GEMM kernels). Produced by [`quantize_act_q8k`] and consumed
/// by [`gemm_resident_q8k`], so projections sharing one input vector
/// quantize it once instead of once per GEMM.
#[derive(Debug, Clone, Copy)]
pub struct QuantizedAct {
    pub qs_off: usize,
    pub d_off: usize,
    pub bsums_off: usize,
    pub n_cols: usize,
    pub m: usize,
    pub n_blocks: usize,
}

/// GPU `quantize_q8_k` (bit-exact vs CPU `quantize_row_q8_k`, incl.
/// the `nearest_int` magic rounding) writing `qs`/`d`/`bsums` directly
/// into arena scratch.
pub fn quantize_act_q8k<D: Dispatch>(
    dispatch: &D,
    x: &crate::ffi::Buffer,
    x_off: usize,
    n_cols: usize,
    m: usize,
    arena: &mut Arena,
) -> Result<QuantizedAct, MetalError> {
    if m == 0 || !n_cols.is_multiple_of(256) {
        return Err(MetalError::invalid(
            "quantize_act_q8k: need m > 0 and n_cols % 256 == 0",
        ));
    }
    let n_blocks = m * (n_cols / 256);
    let qs_s = arena.alloc(n_blocks * 256, 16)?;
    let d_s = arena.alloc(n_blocks * 4, 16)?;
    let bs_s = arena.alloc(n_blocks * 32, 16)?;
    dispatch.dispatch(
        "quantize_q8_k",
        &[
            BufferBinding::at(x.clone(), x_off, 0),
            BufferBinding::at(arena.buffer().clone(), qs_s.offset, 1),
            BufferBinding::at(arena.buffer().clone(), d_s.offset, 2),
            BufferBinding::at(arena.buffer().clone(), bs_s.offset, 3),
        ],
        &[n_cols as u32, n_blocks as u32],
        n_blocks * 128,
        128,
    )?;
    Ok(QuantizedAct {
        qs_off: qs_s.offset,
        d_off: d_s.offset,
        bsums_off: bs_s.offset,
        n_cols,
        m,
        n_blocks,
    })
}

/// Quantized GEMM from a pre-quantized activation (`act.n_cols` must
/// equal `w.n_cols`; `w.wt` must be a Q8_K-family format). No host
/// round-trip: the quantized buffers are already in the arena.
#[allow(clippy::too_many_arguments)]
pub fn gemm_resident_q8k<D: Dispatch>(
    dispatch: &D,
    w: &ResidentWeight,
    act: &QuantizedAct,
    arena: &Arena,
    y: &crate::ffi::Buffer,
    y_off: usize,
) -> Result<(), MetalError> {
    if !matches!(
        w.wt,
        QuantType::Q5_K
            | QuantType::Q6_K
            | QuantType::IQ2_XXS
            | QuantType::IQ3_XXS
            | QuantType::IQ2_S
    ) {
        return Err(MetalError::invalid(
            "gemm_resident_q8k: weight is not Q8_K-family",
        ));
    }
    if act.n_cols != w.n_cols || act.m == 0 {
        return Err(MetalError::bad_shape(
            "gemm_resident_q8k: act.n_cols",
            act.n_cols,
            w.n_cols,
        ));
    }
    let (n_rows, n_cols, m) = (w.n_rows, w.n_cols, act.m);
    if m == 1 {
        let name = match w.wt {
            QuantType::Q5_K => "gemm_q5_k_m1",
            QuantType::Q6_K => "gemm_q6_k_m1",
            QuantType::IQ2_XXS => "gemm_iq2_xxs_m1",
            QuantType::IQ3_XXS => "gemm_iq3_xxs_m1",
            _ => "gemm_iq2_s_m1",
        };
        dispatch.dispatch(
            name,
            &[
                BufferBinding::new(w.buffer.clone(), 0),
                BufferBinding::at(arena.buffer().clone(), act.qs_off, 1),
                BufferBinding::at(arena.buffer().clone(), act.d_off, 2),
                BufferBinding::at(y.clone(), y_off, 3),
            ],
            &[
                n_rows as u32,
                n_cols as u32,
                w.byte_offset as u32,
                (w.byte_offset >> 32) as u32,
            ],
            round_up(n_rows, 4) * 128,
            128,
        )?;
    } else {
        // Multi-row *_m1 form: bit-identical per row to the m == 1
        // dispatch (the scalar kernels accumulate whole blocks in
        // ascending order, unlike the *_m1 sub-block lane reduction).
        let name = match w.wt {
            QuantType::Q5_K => "gemm_q5_k_batch",
            QuantType::Q6_K => "gemm_q6_k_batch",
            QuantType::IQ2_XXS => "gemm_iq2_xxs_batch",
            QuantType::IQ3_XXS => "gemm_iq3_xxs_batch",
            _ => "gemm_iq2_s_batch",
        };
        dispatch.dispatch(
            name,
            &[
                BufferBinding::new(w.buffer.clone(), 0),
                BufferBinding::at(arena.buffer().clone(), act.qs_off, 1),
                BufferBinding::at(arena.buffer().clone(), act.d_off, 2),
                BufferBinding::at(y.clone(), y_off, 3),
            ],
            &[
                m as u32,
                n_rows as u32,
                n_cols as u32,
                w.byte_offset as u32,
                (w.byte_offset >> 32) as u32,
            ],
            batch_grid(m, n_rows),
            128,
        )?;
    }
    Ok(())
}

/// GEMM into arena/resident buffers: `y[y_off..] = W · x[x_off..]`,
/// `m` rows of `n_cols`. Quantized activations are carved from `arena`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_resident(
    ctx: &MetalContext,
    w: &ResidentWeight,
    x: &crate::ffi::Buffer,
    x_off: usize,
    m: usize,
    y: &crate::ffi::Buffer,
    y_off: usize,
    arena: &mut Arena,
) -> Result<(), MetalError> {
    gemm_resident_dispatch(ctx, ctx, w, x, x_off, m, y, y_off, arena)
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_resident_dispatch<D: Dispatch>(
    ctx: &MetalContext,
    dispatch: &D,
    w: &ResidentWeight,
    x: &crate::ffi::Buffer,
    x_off: usize,
    m: usize,
    y: &crate::ffi::Buffer,
    y_off: usize,
    arena: &mut Arena,
) -> Result<(), MetalError> {
    if m == 0 {
        return Err(MetalError::invalid("gemm_resident: m == 0"));
    }
    // Quantized scalar kernels take [lo, hi] offsets for any m; for
    // F32/BF16 the *_m1 kernels handle m == 1 with an offset and the
    // *_off kernels handle m > 1 (chunked-prefill wo_a groups).
    let (n_rows, n_cols) = (w.n_rows, w.n_cols);
    let grid = round_up(m * n_rows, 128);
    let params = &[m as u32, n_rows as u32, n_cols as u32];
    let quant_params = &[
        m as u32,
        n_rows as u32,
        n_cols as u32,
        w.byte_offset as u32,
        (w.byte_offset >> 32) as u32,
    ];
    match w.wt {
        QuantType::F32 => {
            // *_batch (the multi-row form of *_m1) for wide rows, and
            // whenever byte_offset != 0 (the scalar F32/BF16 kernels
            // take no weight offset). Narrow offset-free GEMMs keep
            // the scalar kernel. *_batch replicates the *_m1 lane
            // reduction per row, so chunked-prefill rows are
            // bit-identical to the m == 1 dispatch.
            if n_cols >= 1024 || w.byte_offset != 0 {
                dispatch.dispatch(
                    "gemm_f32_batch",
                    &[
                        BufferBinding::new(w.buffer.clone(), 0),
                        BufferBinding::at(x.clone(), x_off, 1),
                        BufferBinding::at(y.clone(), y_off, 2),
                    ],
                    quant_params,
                    batch_grid(m, n_rows),
                    128,
                )?;
            } else {
                dispatch.dispatch(
                    "gemm_f32",
                    &[
                        BufferBinding::new(w.buffer.clone(), 0),
                        BufferBinding::at(x.clone(), x_off, 1),
                        BufferBinding::at(y.clone(), y_off, 2),
                    ],
                    params,
                    grid,
                    128,
                )?;
            }
        }
        QuantType::BF16 => {
            // Activation must be bf16 bits; caller stores bf16-converted
            // bytes in the arena slice. (Used by the GGUF indexer path;
            // the synthetic runner uses F32 weights.)
            if n_cols >= 1024 || w.byte_offset != 0 {
                dispatch.dispatch(
                    "gemm_bf16_batch",
                    &[
                        BufferBinding::new(w.buffer.clone(), 0),
                        BufferBinding::at(x.clone(), x_off, 1),
                        BufferBinding::at(y.clone(), y_off, 2),
                    ],
                    quant_params,
                    batch_grid(m, n_rows),
                    128,
                )?;
            } else {
                dispatch.dispatch(
                    "gemm_bf16",
                    &[
                        BufferBinding::new(w.buffer.clone(), 0),
                        BufferBinding::at(x.clone(), x_off, 1),
                        BufferBinding::at(y.clone(), y_off, 2),
                    ],
                    params,
                    grid,
                    128,
                )?;
            }
        }
        QuantType::Q8_0 => {
            // Q8_0 activations use 32-element blocks with fp16 scales;
            // still host-quantized (only Q8_K is GPU-quantized). In a
            // Batch nothing is submitted yet, so the host read/write
            // below cannot race encoded kernels.
            let mut x_bytes = vec![0u8; m * n_cols * 4];
            ctx.buffer_read(x, &mut x_bytes, x_off)?;
            let xv: Vec<f32> = x_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from_le_bytes(*c)))
                .collect();
            let n_blocks = n_cols / 32;
            let mut blocks = vec![Q8_0Block::default(); m * n_blocks];
            for mi in 0..m {
                quantize_row_q8_0(
                    &xv[mi * n_cols..(mi + 1) * n_cols],
                    &mut blocks[mi * n_blocks..(mi + 1) * n_blocks],
                )?;
            }
            let qs: Vec<u8> = blocks
                .iter()
                .flat_map(|b| b.qs.iter().map(|&q| q as u8))
                .collect();
            let d: Vec<f32> = blocks.iter().map(|b| fp16_to_f32(b.d)).collect();
            let qs_s = arena.alloc(qs.len(), 16)?;
            ctx.buffer_write(arena.buffer(), &qs, qs_s.offset)?;
            let d_s = arena.alloc(d.len() * 4, 16)?;
            ctx.buffer_write(arena.buffer(), &f32_bytes(&d), d_s.offset)?;
            if m == 1 {
                dispatch.dispatch(
                    "gemm_q8_0_m1",
                    &[
                        BufferBinding::new(w.buffer.clone(), 0),
                        BufferBinding::at(arena.buffer().clone(), qs_s.offset, 1),
                        BufferBinding::at(arena.buffer().clone(), d_s.offset, 2),
                        BufferBinding::at(y.clone(), y_off, 3),
                    ],
                    &[
                        n_rows as u32,
                        n_cols as u32,
                        w.byte_offset as u32,
                        (w.byte_offset >> 32) as u32,
                    ],
                    round_up(n_rows, 4) * 128,
                    128,
                )?;
            } else {
                // Multi-row *_m1 form: bit-identical per row to the
                // m == 1 dispatch (the scalar kernel's block order
                // differs from the *_m1 lane reduction).
                dispatch.dispatch(
                    "gemm_q8_0_batch",
                    &[
                        BufferBinding::new(w.buffer.clone(), 0),
                        BufferBinding::at(arena.buffer().clone(), qs_s.offset, 1),
                        BufferBinding::at(arena.buffer().clone(), d_s.offset, 2),
                        BufferBinding::at(y.clone(), y_off, 3),
                    ],
                    quant_params,
                    batch_grid(m, n_rows),
                    128,
                )?;
            }
        }
        QuantType::Q5_K
        | QuantType::Q6_K
        | QuantType::IQ2_XXS
        | QuantType::IQ3_XXS
        | QuantType::IQ2_S => {
            // GPU-quantize the f32 activation into arena scratch, then
            // run the same *_m1/scalar GEMM on the quantized buffers.
            let act = quantize_act_q8k(dispatch, x, x_off, n_cols, m, arena)?;
            gemm_resident_q8k(dispatch, w, &act, arena, y, y_off)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_into(
    ctx: &MetalContext,
    x: &crate::ffi::Buffer,
    x_off: usize,
    y: &crate::ffi::Buffer,
    y_off: usize,
    n: usize,
    rows: usize,
    eps: f32,
) -> Result<(), MetalError> {
    rmsnorm_into_dispatch(ctx, x, x_off, y, y_off, n, rows, eps)
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_into_dispatch<D: Dispatch>(
    dispatch: &D,
    x: &crate::ffi::Buffer,
    x_off: usize,
    y: &crate::ffi::Buffer,
    y_off: usize,
    n: usize,
    rows: usize,
    eps: f32,
) -> Result<(), MetalError> {
    if n == 0 || rows == 0 {
        return Err(MetalError::invalid("rmsnorm_into: zero dimension"));
    }
    dispatch.dispatch(
        "rmsnorm",
        &[
            BufferBinding::at(x.clone(), x_off, 0),
            BufferBinding::at(y.clone(), y_off, 1),
        ],
        &[n as u32, eps.to_bits(), rows as u32],
        rows * 128,
        128,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_weighted_into(
    ctx: &MetalContext,
    x: &crate::ffi::Buffer,
    x_off: usize,
    w: &crate::ffi::Buffer,
    w_off: usize,
    y: &crate::ffi::Buffer,
    y_off: usize,
    n: usize,
    rows: usize,
    eps: f32,
) -> Result<(), MetalError> {
    rmsnorm_weighted_into_dispatch(ctx, x, x_off, w, w_off, y, y_off, n, rows, eps)
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_weighted_into_dispatch<D: Dispatch>(
    dispatch: &D,
    x: &crate::ffi::Buffer,
    x_off: usize,
    w: &crate::ffi::Buffer,
    w_off: usize,
    y: &crate::ffi::Buffer,
    y_off: usize,
    n: usize,
    rows: usize,
    eps: f32,
) -> Result<(), MetalError> {
    if n == 0 || rows == 0 {
        return Err(MetalError::invalid("rmsnorm_weighted_into: zero dimension"));
    }
    dispatch.dispatch(
        "rmsnorm_weighted",
        &[
            BufferBinding::at(x.clone(), x_off, 0),
            BufferBinding::at(w.clone(), w_off, 1),
            BufferBinding::at(y.clone(), y_off, 2),
        ],
        &[n as u32, eps.to_bits(), rows as u32],
        rows * 128,
        128,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn swiglu_into(
    ctx: &MetalContext,
    gate: &crate::ffi::Buffer,
    gate_off: usize,
    up: &crate::ffi::Buffer,
    up_off: usize,
    out: &crate::ffi::Buffer,
    out_off: usize,
    len: usize,
    limit: f32,
) -> Result<(), MetalError> {
    swiglu_into_dispatch(ctx, gate, gate_off, up, up_off, out, out_off, len, limit)
}

#[allow(clippy::too_many_arguments)]
pub fn swiglu_into_dispatch<D: Dispatch>(
    dispatch: &D,
    gate: &crate::ffi::Buffer,
    gate_off: usize,
    up: &crate::ffi::Buffer,
    up_off: usize,
    out: &crate::ffi::Buffer,
    out_off: usize,
    len: usize,
    limit: f32,
) -> Result<(), MetalError> {
    if len == 0 {
        return Err(MetalError::invalid("swiglu_into: empty input"));
    }
    dispatch.dispatch(
        "swiglu_clamp",
        &[
            BufferBinding::at(gate.clone(), gate_off, 0),
            BufferBinding::at(up.clone(), up_off, 1),
            BufferBinding::at(out.clone(), out_off, 2),
        ],
        &[len as u32, limit.to_bits()],
        round_up(len, 128),
        128,
    )
}

/// `y[i] += alpha * x[i]` over `n` floats.
pub fn axpy_into(
    ctx: &MetalContext,
    x: &crate::ffi::Buffer,
    x_off: usize,
    y: &crate::ffi::Buffer,
    y_off: usize,
    n: usize,
    alpha: f32,
) -> Result<(), MetalError> {
    axpy_into_dispatch(ctx, x, x_off, y, y_off, n, alpha)
}

pub fn axpy_into_dispatch<D: Dispatch>(
    dispatch: &D,
    x: &crate::ffi::Buffer,
    x_off: usize,
    y: &crate::ffi::Buffer,
    y_off: usize,
    n: usize,
    alpha: f32,
) -> Result<(), MetalError> {
    if n == 0 {
        return Err(MetalError::invalid("axpy_into: empty input"));
    }
    dispatch.dispatch(
        "axpy",
        &[
            BufferBinding::at(x.clone(), x_off, 0),
            BufferBinding::at(y.clone(), y_off, 1),
        ],
        &[n as u32, alpha.to_bits()],
        round_up(n, 128),
        128,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn hc_pre_into(
    ctx: &MetalContext,
    x: &crate::ffi::Buffer,
    x_off: usize,
    weights: &crate::ffi::Buffer,
    w_off: usize,
    out: &crate::ffi::Buffer,
    out_off: usize,
    n_embd: usize,
    hc: usize,
    nt: usize,
) -> Result<(), MetalError> {
    hc_pre_into_dispatch(ctx, x, x_off, weights, w_off, out, out_off, n_embd, hc, nt)
}

#[allow(clippy::too_many_arguments)]
pub fn hc_pre_into_dispatch<D: Dispatch>(
    dispatch: &D,
    x: &crate::ffi::Buffer,
    x_off: usize,
    weights: &crate::ffi::Buffer,
    w_off: usize,
    out: &crate::ffi::Buffer,
    out_off: usize,
    n_embd: usize,
    hc: usize,
    nt: usize,
) -> Result<(), MetalError> {
    dispatch.dispatch(
        "hc_pre",
        &[
            BufferBinding::at(x.clone(), x_off, 0),
            BufferBinding::at(weights.clone(), w_off, 1),
            BufferBinding::at(out.clone(), out_off, 2),
        ],
        &[n_embd as u32, hc as u32, nt as u32],
        round_up(n_embd * nt, 128),
        128,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn hc_post_into(
    ctx: &MetalContext,
    x: &crate::ffi::Buffer,
    x_off: usize,
    residual: &crate::ffi::Buffer,
    r_off: usize,
    post: &crate::ffi::Buffer,
    p_off: usize,
    comb: &crate::ffi::Buffer,
    c_off: usize,
    out: &crate::ffi::Buffer,
    out_off: usize,
    n_embd: usize,
    hc: usize,
    nt: usize,
) -> Result<(), MetalError> {
    hc_post_into_dispatch(
        ctx, x, x_off, residual, r_off, post, p_off, comb, c_off, out, out_off, n_embd, hc, nt,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn hc_post_into_dispatch<D: Dispatch>(
    dispatch: &D,
    x: &crate::ffi::Buffer,
    x_off: usize,
    residual: &crate::ffi::Buffer,
    r_off: usize,
    post: &crate::ffi::Buffer,
    p_off: usize,
    comb: &crate::ffi::Buffer,
    c_off: usize,
    out: &crate::ffi::Buffer,
    out_off: usize,
    n_embd: usize,
    hc: usize,
    nt: usize,
) -> Result<(), MetalError> {
    dispatch.dispatch(
        "hc_post",
        &[
            BufferBinding::at(x.clone(), x_off, 0),
            BufferBinding::at(residual.clone(), r_off, 1),
            BufferBinding::at(post.clone(), p_off, 2),
            BufferBinding::at(comb.clone(), c_off, 3),
            BufferBinding::at(out.clone(), out_off, 4),
        ],
        &[n_embd as u32, hc as u32, nt as u32],
        round_up(hc * n_embd * nt, 128),
        128,
    )
}

/// RoPE in place over `n_rows` rows of `row_len` floats in one buffer.
/// `invert` applies ROPE_BACK.
#[allow(clippy::too_many_arguments)]
pub fn rope_into(
    ctx: &MetalContext,
    rows: &crate::ffi::Buffer,
    rows_off: usize,
    row_len: usize,
    n_rows: usize,
    offset: usize,
    n_dims: usize,
    cache: &[f32],
    invert: bool,
    arena: &mut Arena,
) -> Result<(), MetalError> {
    rope_into_dispatch(
        ctx, ctx, rows, rows_off, row_len, n_rows, offset, n_dims, cache, invert, arena,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rope_into_dispatch<D: Dispatch>(
    ctx: &MetalContext,
    dispatch: &D,
    rows: &crate::ffi::Buffer,
    rows_off: usize,
    row_len: usize,
    n_rows: usize,
    offset: usize,
    n_dims: usize,
    cache: &[f32],
    invert: bool,
    arena: &mut Arena,
) -> Result<(), MetalError> {
    if n_dims == 0 || !n_dims.is_multiple_of(2) || offset + n_dims > row_len {
        return Err(MetalError::invalid("rope_into: bad dims"));
    }
    let cache_s = arena.alloc(cache.len() * 4, 16)?;
    arena_write_f32(ctx, arena, cache_s, cache)?;
    dispatch.dispatch(
        "rope",
        &[
            BufferBinding::at(rows.clone(), rows_off, 0),
            BufferBinding::at(arena.buffer().clone(), cache_s.offset, 1),
        ],
        &[
            n_rows as u32,
            row_len as u32,
            offset as u32,
            n_dims as u32,
            invert as u32,
        ],
        round_up(n_rows * (n_dims / 2), 128),
        128,
    )
}

/// Append one kv row (from `src` slice) into `kv` at `pos`.
#[allow(clippy::too_many_arguments)]
pub fn kv_append(
    ctx: &MetalContext,
    src: &crate::ffi::Buffer,
    src_off: usize,
    kv: &crate::ffi::Buffer,
    kv_off: usize,
    pos: usize,
    head_dim: usize,
    round_f16: bool,
) -> Result<(), MetalError> {
    kv_append_dispatch(ctx, src, src_off, kv, kv_off, pos, head_dim, round_f16)
}

#[allow(clippy::too_many_arguments)]
pub fn kv_append_dispatch<D: Dispatch>(
    dispatch: &D,
    src: &crate::ffi::Buffer,
    src_off: usize,
    kv: &crate::ffi::Buffer,
    kv_off: usize,
    pos: usize,
    head_dim: usize,
    round_f16: bool,
) -> Result<(), MetalError> {
    dispatch.dispatch(
        "kv_append",
        &[
            BufferBinding::at(src.clone(), src_off, 0),
            BufferBinding::at(kv.clone(), kv_off, 1),
        ],
        &[pos as u32, head_dim as u32, round_f16 as u32],
        round_up(head_dim, 128),
        128,
    )
}

/// Window attention decode for one token: one threadgroup (128 threads)
/// per head over the preallocated KV cache (`n_keys == pos+1`, K == V).
#[allow(clippy::too_many_arguments)]
pub fn attn_decode(
    ctx: &MetalContext,
    q: &crate::ffi::Buffer,
    q_off: usize,
    kv: &crate::ffi::Buffer,
    kv_off: usize,
    sinks: &crate::ffi::Buffer,
    sinks_off: usize,
    out: &crate::ffi::Buffer,
    out_off: usize,
    n_head: usize,
    head_dim: usize,
    n_keys: usize,
    n_swa: usize,
    kq_scale: f32,
) -> Result<(), MetalError> {
    attn_decode_dispatch(
        ctx, q, q_off, kv, kv_off, sinks, sinks_off, out, out_off, n_head, head_dim, n_keys, n_swa,
        kq_scale,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attn_decode_dispatch<D: Dispatch>(
    dispatch: &D,
    q: &crate::ffi::Buffer,
    q_off: usize,
    kv: &crate::ffi::Buffer,
    kv_off: usize,
    sinks: &crate::ffi::Buffer,
    sinks_off: usize,
    out: &crate::ffi::Buffer,
    out_off: usize,
    n_head: usize,
    head_dim: usize,
    n_keys: usize,
    n_swa: usize,
    kq_scale: f32,
) -> Result<(), MetalError> {
    if n_keys == 0 || n_keys > 1024 {
        return Err(MetalError::invalid(
            "attn_decode: n_keys out of range (1..=1024)",
        ));
    }
    dispatch.dispatch(
        "attn_decode",
        &[
            BufferBinding::at(q.clone(), q_off, 0),
            BufferBinding::at(kv.clone(), kv_off, 1),
            BufferBinding::at(sinks.clone(), sinks_off, 2),
            BufferBinding::at(out.clone(), out_off, 3),
        ],
        &[
            n_head as u32,
            head_dim as u32,
            n_keys as u32,
            n_swa as u32,
            kq_scale.to_bits(),
        ],
        n_head * 128,
        128,
    )
}

/// HCA (ratio-1) attention decode: window keys from the KV cache plus
/// compressed-latent keys (`comp`, `[n_comp, head_dim]`) gated by the
/// per-row selection flags `sel` (u32, arena slice). See
/// `attn_decode_hca` in shaders/kernels.metal.
#[allow(clippy::too_many_arguments)]
pub fn attn_decode_hca(
    ctx: &MetalContext,
    q: &crate::ffi::Buffer,
    q_off: usize,
    kv: &crate::ffi::Buffer,
    kv_off: usize,
    comp: &crate::ffi::Buffer,
    comp_off: usize,
    sel: &crate::ffi::Buffer,
    sel_off: usize,
    sinks: &crate::ffi::Buffer,
    sinks_off: usize,
    out: &crate::ffi::Buffer,
    out_off: usize,
    n_head: usize,
    head_dim: usize,
    n_win: usize,
    n_comp: usize,
    pos: usize,
    n_swa: usize,
    kq_scale: f32,
) -> Result<(), MetalError> {
    attn_decode_hca_dispatch(
        ctx, q, q_off, kv, kv_off, comp, comp_off, sel, sel_off, sinks, sinks_off, out, out_off,
        n_head, head_dim, n_win, n_comp, pos, n_swa, kq_scale,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attn_decode_hca_dispatch<D: Dispatch>(
    dispatch: &D,
    q: &crate::ffi::Buffer,
    q_off: usize,
    kv: &crate::ffi::Buffer,
    kv_off: usize,
    comp: &crate::ffi::Buffer,
    comp_off: usize,
    sel: &crate::ffi::Buffer,
    sel_off: usize,
    sinks: &crate::ffi::Buffer,
    sinks_off: usize,
    out: &crate::ffi::Buffer,
    out_off: usize,
    n_head: usize,
    head_dim: usize,
    n_win: usize,
    n_comp: usize,
    pos: usize,
    n_swa: usize,
    kq_scale: f32,
) -> Result<(), MetalError> {
    if n_win == 0 || n_comp == 0 || n_win + n_comp > 2048 {
        return Err(MetalError::invalid(
            "attn_decode_hca: n_win/n_comp out of range",
        ));
    }
    dispatch.dispatch(
        "attn_decode_hca",
        &[
            BufferBinding::at(q.clone(), q_off, 0),
            BufferBinding::at(kv.clone(), kv_off, 1),
            BufferBinding::at(comp.clone(), comp_off, 2),
            BufferBinding::at(sel.clone(), sel_off, 3),
            BufferBinding::at(sinks.clone(), sinks_off, 4),
            BufferBinding::at(out.clone(), out_off, 5),
        ],
        &[
            n_head as u32,
            head_dim as u32,
            n_win as u32,
            n_comp as u32,
            pos as u32,
            n_swa as u32,
            kq_scale.to_bits(),
        ],
        n_head * 128,
        128,
    )
}

/// Chunked prefill: causal window attention for `nt` tokens starting at
/// `base_pos` (token `b` attends over `0..=base_pos + b`).
#[allow(clippy::too_many_arguments)]
pub fn attn_decode_batch_dispatch<D: Dispatch>(
    dispatch: &D,
    q: &crate::ffi::Buffer,
    q_off: usize,
    kv: &crate::ffi::Buffer,
    kv_off: usize,
    sinks: &crate::ffi::Buffer,
    sinks_off: usize,
    out: &crate::ffi::Buffer,
    out_off: usize,
    n_head: usize,
    head_dim: usize,
    nt: usize,
    base_pos: usize,
    n_swa: usize,
    kq_scale: f32,
) -> Result<(), MetalError> {
    if nt == 0 || head_dim == 0 || head_dim > 1024 || base_pos + nt > 1024 {
        return Err(MetalError::invalid(
            "attn_decode_batch: nt/head_dim/pos out of range",
        ));
    }
    dispatch.dispatch(
        "attn_decode_batch",
        &[
            BufferBinding::at(q.clone(), q_off, 0),
            BufferBinding::at(kv.clone(), kv_off, 1),
            BufferBinding::at(sinks.clone(), sinks_off, 2),
            BufferBinding::at(out.clone(), out_off, 3),
        ],
        &[
            n_head as u32,
            head_dim as u32,
            nt as u32,
            base_pos as u32,
            n_swa as u32,
            kq_scale.to_bits(),
        ],
        nt * n_head * 128,
        128,
    )
}

/// Chunked prefill HCA attention. `sel` is `[nt, n_comp_total]` u32;
/// token `b` sees window keys and comp rows `0..=base_pos + b`.
#[allow(clippy::too_many_arguments)]
pub fn attn_decode_hca_batch_dispatch<D: Dispatch>(
    dispatch: &D,
    q: &crate::ffi::Buffer,
    q_off: usize,
    kv: &crate::ffi::Buffer,
    kv_off: usize,
    comp: &crate::ffi::Buffer,
    comp_off: usize,
    sel: &crate::ffi::Buffer,
    sel_off: usize,
    sinks: &crate::ffi::Buffer,
    sinks_off: usize,
    out: &crate::ffi::Buffer,
    out_off: usize,
    n_head: usize,
    head_dim: usize,
    nt: usize,
    base_pos: usize,
    n_swa: usize,
    kq_scale: f32,
    n_comp_total: usize,
) -> Result<(), MetalError> {
    if nt == 0
        || head_dim == 0
        || head_dim > 1024
        || base_pos + nt > 1024
        || n_comp_total < base_pos + nt
    {
        return Err(MetalError::invalid(
            "attn_decode_hca_batch: nt/head_dim/pos/n_comp out of range",
        ));
    }
    dispatch.dispatch(
        "attn_decode_hca_batch",
        &[
            BufferBinding::at(q.clone(), q_off, 0),
            BufferBinding::at(kv.clone(), kv_off, 1),
            BufferBinding::at(comp.clone(), comp_off, 2),
            BufferBinding::at(sel.clone(), sel_off, 3),
            BufferBinding::at(sinks.clone(), sinks_off, 4),
            BufferBinding::at(out.clone(), out_off, 5),
        ],
        &[
            n_head as u32,
            head_dim as u32,
            nt as u32,
            base_pos as u32,
            n_swa as u32,
            kq_scale.to_bits(),
            n_comp_total as u32,
        ],
        nt * n_head * 128,
        128,
    )
}

/// RoPE over `[nt, n_rows, row_len]` with a concatenated per-token
/// cache of length `nt * n_dims` (token order).
#[allow(clippy::too_many_arguments)]
pub fn rope_batch_dispatch<D: Dispatch>(
    ctx: &MetalContext,
    dispatch: &D,
    rows: &crate::ffi::Buffer,
    rows_off: usize,
    row_len: usize,
    n_rows: usize,
    offset: usize,
    n_dims: usize,
    caches: &[f32],
    invert: bool,
    arena: &mut Arena,
) -> Result<(), MetalError> {
    if n_dims == 0 || !n_dims.is_multiple_of(2) || offset + n_dims > row_len {
        return Err(MetalError::invalid("rope_batch: bad dims"));
    }
    if n_rows == 0 || caches.is_empty() || !caches.len().is_multiple_of(n_dims) {
        return Err(MetalError::invalid("rope_batch: bad caches"));
    }
    let nt = caches.len() / n_dims;
    let cache_s = arena.alloc(caches.len() * 4, 16)?;
    arena_write_f32(ctx, arena, cache_s, caches)?;
    dispatch.dispatch(
        "rope_batch",
        &[
            BufferBinding::at(rows.clone(), rows_off, 0),
            BufferBinding::at(arena.buffer().clone(), cache_s.offset, 1),
        ],
        &[
            n_rows as u32,
            row_len as u32,
            offset as u32,
            n_dims as u32,
            invert as u32,
            nt as u32,
        ],
        round_up(nt * n_rows * (n_dims / 2), 128),
        128,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gather_rows_dispatch<D: Dispatch>(
    dispatch: &D,
    src: &crate::ffi::Buffer,
    src_off: usize,
    idx: &crate::ffi::Buffer,
    idx_off: usize,
    dst: &crate::ffi::Buffer,
    dst_off: usize,
    row_len: usize,
    m: usize,
) -> Result<(), MetalError> {
    if row_len == 0 || m == 0 {
        return Err(MetalError::invalid("gather_rows: zero dimension"));
    }
    dispatch.dispatch(
        "gather_rows",
        &[
            BufferBinding::at(src.clone(), src_off, 0),
            BufferBinding::at(idx.clone(), idx_off, 1),
            BufferBinding::at(dst.clone(), dst_off, 2),
        ],
        &[row_len as u32, m as u32],
        round_up(m * row_len, 128),
        128,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn scatter_block_dispatch<D: Dispatch>(
    dispatch: &D,
    src: &crate::ffi::Buffer,
    src_off: usize,
    dst: &crate::ffi::Buffer,
    dst_off: usize,
    row_len: usize,
    nt: usize,
    dst_stride: usize,
    col_offset: usize,
) -> Result<(), MetalError> {
    if row_len == 0 || nt == 0 {
        return Err(MetalError::invalid("scatter_block: zero dimension"));
    }
    dispatch.dispatch(
        "scatter_block",
        &[
            BufferBinding::at(src.clone(), src_off, 0),
            BufferBinding::at(dst.clone(), dst_off, 1),
        ],
        &[
            row_len as u32,
            nt as u32,
            dst_stride as u32,
            col_offset as u32,
        ],
        round_up(nt * row_len, 128),
        128,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn wo_gather_dispatch<D: Dispatch>(
    dispatch: &D,
    src: &crate::ffi::Buffer,
    src_off: usize,
    dst: &crate::ffi::Buffer,
    dst_off: usize,
    n_head: usize,
    head_dim: usize,
    nt: usize,
    hpg: usize,
    g: usize,
) -> Result<(), MetalError> {
    if n_head == 0 || head_dim == 0 || nt == 0 || hpg == 0 || g >= n_head.div_ceil(hpg) {
        return Err(MetalError::invalid("wo_gather: bad geometry"));
    }
    dispatch.dispatch(
        "wo_gather",
        &[
            BufferBinding::at(src.clone(), src_off, 0),
            BufferBinding::at(dst.clone(), dst_off, 1),
        ],
        &[
            n_head as u32,
            head_dim as u32,
            nt as u32,
            hpg as u32,
            g as u32,
        ],
        round_up(nt * hpg * head_dim, 128),
        128,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn transpose_residual_dispatch<D: Dispatch>(
    dispatch: &D,
    src: &crate::ffi::Buffer,
    src_off: usize,
    dst: &crate::ffi::Buffer,
    dst_off: usize,
    n_embd: usize,
    hc: usize,
    nt: usize,
) -> Result<(), MetalError> {
    if n_embd == 0 || hc == 0 || nt == 0 {
        return Err(MetalError::invalid("transpose_residual: zero dimension"));
    }
    dispatch.dispatch(
        "transpose_residual",
        &[
            BufferBinding::at(src.clone(), src_off, 0),
            BufferBinding::at(dst.clone(), dst_off, 1),
        ],
        &[n_embd as u32, hc as u32, nt as u32],
        round_up(n_embd * hc * nt, 128),
        128,
    )
}

/// `y[dst_idx[row] * n + col] += alpha[row] * x[row * n + col]`.
#[allow(clippy::too_many_arguments)]
pub fn axpy_rows_dispatch<D: Dispatch>(
    dispatch: &D,
    x: &crate::ffi::Buffer,
    x_off: usize,
    y: &crate::ffi::Buffer,
    y_off: usize,
    alpha: &crate::ffi::Buffer,
    alpha_off: usize,
    dst_idx: &crate::ffi::Buffer,
    dst_idx_off: usize,
    n: usize,
    m: usize,
) -> Result<(), MetalError> {
    if n == 0 || m == 0 {
        return Err(MetalError::invalid("axpy_rows: zero dimension"));
    }
    dispatch.dispatch(
        "axpy_rows",
        &[
            BufferBinding::at(x.clone(), x_off, 0),
            BufferBinding::at(y.clone(), y_off, 1),
            BufferBinding::at(alpha.clone(), alpha_off, 2),
            BufferBinding::at(dst_idx.clone(), dst_idx_off, 3),
        ],
        &[n as u32, m as u32],
        round_up(m * n, 128),
        128,
    )
}
