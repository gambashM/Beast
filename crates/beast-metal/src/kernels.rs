//! Safe GPU kernel wrappers.
//!
//! Every function validates shapes exactly like its CPU reference, uploads
//! inputs as `StorageModeShared` buffers, dispatches synchronously, and
//! reads back `Vec`s. Quantized GEMMs quantize activations on the host with
//! the same routines as `gemm_cpu` (Q8_K for Q5_K/Q6_K, Q8_0 for Q8_0), so
//! GPU/CPU parity compares the same quantized math.

use crate::context::{f32_bytes, round_up, BufferBinding, MetalContext};
use crate::error::MetalError;
use crate::fp16::{bf16_bits_to_f32, f32_to_bf16_bits, fp16_to_f32};
use crate::quant::{quantize_row_q8_0, quantize_row_q8_k, Q8KBlock, Q8_0Block, QuantType};

fn upload(ctx: &MetalContext, bytes: &[u8]) -> Result<crate::ffi::Buffer, MetalError> {
    ctx.make_buffer(bytes)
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
/// F32 / BF16 / Q8_0 / Q5_K / Q6_K weights.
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
    let grid = round_up(m * n_rows, 128);
    match wt {
        QuantType::F32 => {
            let wb = upload(ctx, w)?;
            let xb = upload_f32(ctx, x)?;
            ctx.dispatch_sync(
                "gemm_f32",
                &[
                    BufferBinding::new(wb, 0),
                    BufferBinding::new(xb, 1),
                    BufferBinding::new(y.clone(), 2),
                ],
                &[m as u32, n_rows as u32, n_cols as u32],
                grid,
                128,
            )?;
        }
        QuantType::BF16 => {
            let mut xb_bytes = Vec::with_capacity(x.len() * 2);
            for &v in x {
                xb_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            let wb = upload(ctx, w)?;
            let xb = upload(ctx, &xb_bytes)?;
            ctx.dispatch_sync(
                "gemm_bf16",
                &[
                    BufferBinding::new(wb, 0),
                    BufferBinding::new(xb, 1),
                    BufferBinding::new(y.clone(), 2),
                ],
                &[m as u32, n_rows as u32, n_cols as u32],
                grid,
                128,
            )?;
        }
        QuantType::Q8_0 => {
            let act = quantize_act_buffers(ctx, wt, x, m, n_cols)?;
            ctx.dispatch_sync(
                "gemm_q8_0",
                &[
                    BufferBinding::new(upload(ctx, w)?, 0),
                    BufferBinding::new(act.qs, 1),
                    BufferBinding::new(act.d, 2),
                    BufferBinding::new(y.clone(), 3),
                ],
                &[m as u32, n_rows as u32, n_cols as u32],
                grid,
                128,
            )?;
        }
        QuantType::Q5_K => {
            let act = quantize_act_buffers(ctx, wt, x, m, n_cols)?;
            ctx.dispatch_sync(
                "gemm_q5_k",
                &[
                    BufferBinding::new(upload(ctx, w)?, 0),
                    BufferBinding::new(act.qs, 1),
                    BufferBinding::new(act.d, 2),
                    BufferBinding::new(y.clone(), 3),
                ],
                &[m as u32, n_rows as u32, n_cols as u32],
                grid,
                128,
            )?;
        }
        QuantType::Q6_K => {
            let act = quantize_act_buffers(ctx, wt, x, m, n_cols)?;
            ctx.dispatch_sync(
                "gemm_q6_k",
                &[
                    BufferBinding::new(upload(ctx, w)?, 0),
                    BufferBinding::new(act.qs, 1),
                    BufferBinding::new(act.d, 2),
                    BufferBinding::new(y.clone(), 3),
                ],
                &[m as u32, n_rows as u32, n_cols as u32],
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
        round_up(rows, 128),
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
        round_up(rows, 128),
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
