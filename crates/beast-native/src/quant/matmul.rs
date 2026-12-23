//! Reference matmul pipeline for the quant types present in
//! DeepSeek-V4.1-Flash-1214 (N1 scalar; NO SIMD).
//!
//! The frozen oracle's CPU path quantizes F32 activations to the weight's
//! `vec_dot_type` before the dot (ggml-cpu.c:1750-1831 dispatch; traits table
//! ggml-cpu.c:308-408):
//!
//! | weight type                          | activation path              | dot reference                      |
//! |--------------------------------------|------------------------------|------------------------------------|
//! | F32                                    | none (pure F32)              | scalar sequential f32              |
//! | BF16                                   | round to BF16 (RNE)          | bf16xbf16, f32 accum               |
//! | Q8_0                                   | quantize_row_q8_0 (32-blk)   | q8_0 dot (int sumi per 32-blk)     |
//! | Q2_K/Q5_K/Q6_K/IQ2_XXS/IQ2_XS/IQ2_S/  | quantize_row_q8_K (256-blk)  | per-family int32 aux + f32 sums    |
//! | IQ3_XXS/IQ1_S                          |                              |                                    |
//!
//! Sources (beast-m5 @ 9083e4348, all read-only):
//!   - quantize_row_q8_K_ref:  ggml/src/ggml-quants.c:2883-2920
//!   - quantize_row_q8_0_ref:  ggml/src/ggml-quants.c:273-296
//!   - nearest_int:            ggml/src/ggml-quants.c:630-635
//!   - fp32->bf16 (RNE+NaN):   ggml/src/ggml-impl.h:726-739
//!   - dot q2_K:               ggml/src/ggml-cpu/quants.c:676-726
//!   - dot q5_K:               ggml/src/ggml-cpu/quants.c:882-959
//!   - dot q6_K:               ggml/src/ggml-cpu/quants.c:962-1015
//!   - dot iq2_xxs:            ggml/src/ggml-cpu/quants.c:1017-1057
//!   - dot iq2_xs:             ggml/src/ggml-cpu/quants.c:1059-1107
//!   - dot iq2_s:              ggml/src/ggml-cpu/quants.c:1109-1159
//!   - dot iq3_xxs:            ggml/src/ggml-cpu/quants.c:1161-1203
//!   - dot iq1_s:              ggml/src/ggml-cpu/quants.c:1261-1302
//!   - dot q8_0:               ggml/src/ggml-cpu/quants.c:494-522
//!   - dot bf16 (scalar tail): ggml/src/ggml-cpu/vec.cpp:137+
//!
//! DOCUMENTED APPROXIMATIONS (tolerance-absorbed, PLAN.md D-note):
//! 1. bf16/f32 dots accumulate SEQUENTIALLY in f32; the oracle on AVX-512
//!    uses lane-ordered SIMD (bf16: 2x16-lane + reduce_add; f32: vectorized).
//!    Difference ~1e-6 relative — far below the declared 1e-2 parity bound.
//!    The DOMINANT bf16 effect (activation rounding to bf16) IS reproduced.
//! 2. GGML_CPU_FP16_TO_FP32 on x86 is F16C (`_cvtsh_ss`); the golden tool
//!    cross-checks it against the ggml-impl.h magic-number converter for all
//!    65536 patterns (fp16_crosscheck golden) — expected empty.
//!
//! The block/offset loops below deliberately mirror the ggml-cpu/quants.c
//! reference ONE-FOR-ONE (same iteration shape, same pointer advances) so the
//! parity audit is a line-by-line diff; clippy's as_chunks/iterator
//! suggestions are stylistic here and would obscure that mapping.
#![allow(
    clippy::chunks_exact_to_as_chunks,
    clippy::needless_range_loop,
    clippy::explicit_counter_loop
)]

use super::fp16::{f32_to_fp16, fp16_to_f32};
use super::tables_gen::{
    IQ1_S_GRID, IQ2_S_GRID, IQ2_XS_GRID, IQ2_XXS_GRID, IQ3_XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS,
};
use super::QuantType;
use thiserror::Error;

/// block_q8_K (ggml-common.h:407-412): float d + int8 qs[256] + int16 bsums[16] = 292 B.
#[derive(Clone, Copy)]
pub struct Q8KBlock {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

/// block_q8_0 (ggml-common.h:275-278): fp16 d + int8 qs[32] = 34 B.
#[derive(Clone, Copy)]
pub struct Q8_0Block {
    pub d: u16, // fp16 bits
    pub qs: [i8; 32],
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum MatmulError {
    #[error("act length {0} not a multiple of {1} (vec_dot_type block)")]
    BadActLen(usize, usize),
    #[error("weight row length {0} not a multiple of block elems {1}")]
    BadRowLen(usize, usize),
    #[error("unsupported type for matmul: {0}")]
    Unsupported(&'static str),
}

/// nearest_int (ggml-quants.c:630-635): magic-number round-to-nearest.
#[inline]
pub fn nearest_int(f: f32) -> i32 {
    // assert(fabsf(f) <= 4194303.f) in C; our activations are rmsnorm-bounded.
    let val = f + 12582912.0f32;
    let i = val.to_bits();
    ((i & 0x007f_ffff) as i32).wrapping_sub(0x0040_0000)
}

/// ggml_compute_fp32_to_bf16 (ggml-impl.h:726-739): RNE + quiet-NaN, u32 wrap.
#[inline]
pub fn f32_to_bf16_bits(f: f32) -> u16 {
    let i = f.to_bits();
    if (i & 0x7fff_ffff) > 0x7f80_0000 {
        // NaN: force quiet
        return ((i >> 16) | 64) as u16;
    }
    ((i.wrapping_add(0x7fff + ((i >> 16) & 1))) >> 16) as u16
}

/// bf16 bits -> f32 (exact: bf16 is the top 16 bits of f32).
#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// quantize_row_q8_K_ref (ggml-quants.c:2883-2920), bit-exact port.
/// `x.len()` must be a multiple of 256; writes one block per 256 elements.
pub fn quantize_row_q8_k(x: &[f32], out: &mut [Q8KBlock]) -> Result<(), MatmulError> {
    if !x.len().is_multiple_of(256) || x.len() / 256 != out.len() {
        return Err(MatmulError::BadActLen(x.len(), 256));
    }
    for (i, xb) in x.chunks_exact(256).enumerate() {
        let blk = &mut out[i];
        // amax search: `max` tracks the SIGNED value with max |x| (C:2889-2896)
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs = [0; 256];
            blk.bsums = [0; 16];
            continue;
        }
        // -127 (NOT -128) — ggml-quants.c:2903-2905
        let iscale = -127.0f32 / max;
        for (j, &v) in xb.iter().enumerate() {
            let q = nearest_int(iscale * v);
            blk.qs[j] = q.min(127) as i8; // MIN(127, v); negative side never < -127 by bound
        }
        for (j, bs) in blk.bsums.iter_mut().enumerate() {
            let mut sum = 0i32;
            for &q in &blk.qs[j * 16..j * 16 + 16] {
                sum += q as i32;
            }
            *bs = sum as i16;
        }
        blk.d = 1.0f32 / iscale;
    }
    Ok(())
}

/// quantize_row_q8_0_ref (ggml-quants.c:273-296), bit-exact port.
pub fn quantize_row_q8_0(x: &[f32], out: &mut [Q8_0Block]) -> Result<(), MatmulError> {
    if !x.len().is_multiple_of(32) || x.len() / 32 != out.len() {
        return Err(MatmulError::BadActLen(x.len(), 32));
    }
    for (i, xb) in x.chunks_exact(32).enumerate() {
        let blk = &mut out[i];
        let mut amax = 0.0f32;
        for &v in xb {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0f32; // (1 << 7) - 1
        let id = if d != 0.0 { 1.0f32 / d } else { 0.0f32 };
        blk.d = f32_to_fp16(d);
        for (j, &v) in xb.iter().enumerate() {
            // roundf = round half away from zero (Rust f32::round matches)
            blk.qs[j] = (v * id).round() as i8;
        }
    }
    Ok(())
}

/// Quantized activations, per vec_dot_type (ggml-cpu.c:1773-1831).
pub enum ActQ<'a> {
    F32(&'a [f32]),
    Q8K(Vec<Q8KBlock>),
    Q8_0(Vec<Q8_0Block>),
    BF16(Vec<u16>),
}

/// Quantize activations for a weight type (the src1 dispatch, ggml-cpu.c:1792-1831).
pub fn quantize_act(wt: QuantType, x: &[f32]) -> Result<ActQ<'_>, MatmulError> {
    match wt {
        QuantType::F32 => Ok(ActQ::F32(x)),
        QuantType::BF16 => Ok(ActQ::BF16(x.iter().map(|&v| f32_to_bf16_bits(v)).collect())),
        QuantType::Q8_0 => {
            let mut v = vec![Q8_0Block { d: 0, qs: [0; 32] }; x.len() / 32];
            quantize_row_q8_0(x, &mut v)?;
            Ok(ActQ::Q8_0(v))
        }
        _ => {
            // Q2_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS -> Q8_K
            let mut v = vec![
                Q8KBlock {
                    d: 0.0,
                    qs: [0; 256],
                    bsums: [0; 16]
                };
                x.len() / 256
            ];
            quantize_row_q8_k(x, &mut v)?;
            Ok(ActQ::Q8K(v))
        }
    }
}

// ------------------------------------------------------------------ dots
// Each takes one weight ROW (n_cols bytes = n_cols/block_elems * block_bytes)
// and the quantized activation (n_cols elements), returns the f32 dot.
// Float/int operation order mirrors the C references exactly.

fn grid_byte(entry: u64, j: usize) -> i32 {
    (entry >> (8 * j)) as u8 as i32
}

fn grid_byte32(entry: u32, j: usize) -> i32 {
    (entry >> (8 * j)) as u8 as i32
}

fn grid_i8(entry: u64, j: usize) -> i32 {
    (entry >> (8 * j)) as u8 as i8 as i32
}

/// ggml_vec_dot_q2_K_q8_K_generic (quants.c:676-726).
fn dot_q2_k(w: &[u8], y: &[Q8KBlock]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(84).enumerate() {
        let q2 = &wb[16..80]; // qs (u8[64])
        let q8 = &y[i].qs;
        let sc = &wb[0..16]; // scales
        let mut summs = 0i32;
        for j in 0..16 {
            summs += y[i].bsums[j] as i32 * (sc[j] >> 4) as i32;
        }
        let dw = fp16_to_f32(u16::from_le_bytes([wb[80], wb[81]]));
        let dmin = fp16_to_f32(u16::from_le_bytes([wb[82], wb[83]]));
        let dall = y[i].d * dw;
        let dminf = y[i].d * dmin;
        let mut isum = 0i32;
        let mut is = 0usize;
        let mut q8o = 0usize;
        for pass in 0..2 {
            // C: `q2 += 32` per 128-element PASS (ggml-cpu/quants.c:707-722):
            // within a pass, all four j iterations read the SAME 32 bytes
            // (`q2[l]`, l = 0..32) at shifts 0, 2, 4, 6. Advancing q2o per j
            // (as an earlier revision did) runs off the 64-byte qs — the
            // N1 wired smoke (2026-12-21) panicked at q2[64] on the real
            // Q2_K expert weights.
            let q2o = pass * 32;
            let mut shift = 0u32;
            for _j in 0..4 {
                let d = (sc[is] & 0xF) as i32;
                is += 1;
                let mut isuml = 0i32;
                for l in 0..16 {
                    isuml += q8[q8o + l] as i32 * (((q2[q2o + l] >> shift) & 3) as i32);
                }
                isum += d * isuml;
                let d = (sc[is] & 0xF) as i32;
                is += 1;
                let mut isuml = 0i32;
                for l in 16..32 {
                    isuml += q8[q8o + l] as i32 * (((q2[q2o + l] >> shift) & 3) as i32);
                }
                isum += d * isuml;
                shift += 2;
                q8o += 32;
            }
        }
        sumf += dall * isum as f32 - dminf * summs as f32;
    }
    sumf
}

// q5_K/q6_K scale unpack (quants.c:847-852 / 927-932): 12 packed bytes ->
// 8 scale bytes + 8 min bytes via the utmp dance. LE memcpy semantics.
fn unpack_k_scales(scales12: &[u8]) -> ([u8; 8], [u8; 8]) {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    let mut utmp = [0u32; 4];
    utmp[0] = u32::from_le_bytes([scales12[0], scales12[1], scales12[2], scales12[3]]);
    utmp[1] = u32::from_le_bytes([scales12[4], scales12[5], scales12[6], scales12[7]]);
    utmp[2] = u32::from_le_bytes([scales12[8], scales12[9], scales12[10], scales12[11]]);
    // C leaves utmp[3] uninitialized, then assigns it before any read.
    utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
    let uaux = utmp[1] & KMASK1;
    utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
    utmp[2] = uaux;
    utmp[0] &= KMASK1;
    let bytes = [
        utmp[0] as u8,
        (utmp[0] >> 8) as u8,
        (utmp[0] >> 16) as u8,
        (utmp[0] >> 24) as u8,
        utmp[1] as u8,
        (utmp[1] >> 8) as u8,
        (utmp[1] >> 16) as u8,
        (utmp[1] >> 24) as u8,
        utmp[2] as u8,
        (utmp[2] >> 8) as u8,
        (utmp[2] >> 16) as u8,
        (utmp[2] >> 24) as u8,
        utmp[3] as u8,
        (utmp[3] >> 8) as u8,
        (utmp[3] >> 16) as u8,
        (utmp[3] >> 24) as u8,
    ];
    // scales = &utmp[0] (bytes 0..8), mins = &utmp[2] (bytes 8..16)
    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    scales.copy_from_slice(&bytes[0..8]);
    mins.copy_from_slice(&bytes[8..16]);
    (scales, mins)
}

/// ggml_vec_dot_q5_K_q8_K_generic (quants.c:882-959).
fn dot_q5_k(w: &[u8], y: &[Q8KBlock]) -> f32 {
    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(176).enumerate() {
        let q4 = &wb[48..176]; // qs u8[128]
        let hm = &wb[16..48]; // qh u8[32]
        let q8 = &y[i].qs;
        let mut aux32 = [0i32; 8];
        let mut aux8 = [0i8; 256];
        let mut m = 1u8;
        let mut q4o = 0usize;
        let mut ao = 0usize;
        for _j in 0..4 {
            for l in 0..32 {
                aux8[ao + l] = (q4[q4o + l] & 0xF) as i8;
            }
            for l in 0..32 {
                aux8[ao + l] = aux8[ao + l].wrapping_add(if hm[l] & m != 0 { 16 } else { 0 });
            }
            ao += 32;
            m <<= 1;
            for l in 0..32 {
                aux8[ao + l] = (q4[q4o + l] >> 4) as i8;
            }
            for l in 0..32 {
                aux8[ao + l] = aux8[ao + l].wrapping_add(if hm[l] & m != 0 { 16 } else { 0 });
            }
            ao += 32;
            m <<= 1;
            q4o += 32;
        }
        let (scales, mins) = unpack_k_scales(&wb[4..16]);
        let mut sumi = 0i32;
        for j in 0..16 {
            sumi += y[i].bsums[j] as i32 * mins[j / 2] as i32;
        }
        let mut q8o = 0usize;
        let mut is = 0usize;
        let mut aux16 = [0i16; 8];
        let mut ao = 0usize; // C's `a` advances 32 per j (QK_K/32 iterations)
        for _j in 0..8 {
            let scale = scales[is] as i32;
            is += 1;
            for l in 0..8 {
                aux16[l] = (q8[q8o + l] as i32 * aux8[ao + l] as i32) as i16;
            }
            for l in 0..8 {
                aux32[l] += scale.wrapping_mul(aux16[l] as i32);
            }
            q8o += 8;
            for l in 0..8 {
                aux16[l] = (q8[q8o + l] as i32 * aux8[ao + l + 8] as i32) as i16;
            }
            for l in 0..8 {
                aux32[l] += scale.wrapping_mul(aux16[l] as i32);
            }
            q8o += 8;
            for l in 0..8 {
                aux16[l] = (q8[q8o + l] as i32 * aux8[ao + l + 16] as i32) as i16;
            }
            for l in 0..8 {
                aux32[l] += scale.wrapping_mul(aux16[l] as i32);
            }
            q8o += 8;
            for l in 0..8 {
                aux16[l] = (q8[q8o + l] as i32 * aux8[ao + l + 24] as i32) as i16;
            }
            for l in 0..8 {
                aux32[l] += scale.wrapping_mul(aux16[l] as i32);
            }
            q8o += 8;
            ao += 32;
        }
        let dw = fp16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
        let dminw = fp16_to_f32(u16::from_le_bytes([wb[2], wb[3]]));
        let d = dw * y[i].d;
        for l in 0..8 {
            sums[l] += d * aux32[l] as f32;
        }
        let dmin = dminw * y[i].d;
        sumf -= dmin * sumi as f32;
    }
    for l in 0..8 {
        sumf += sums[l];
    }
    sumf
}

/// ggml_vec_dot_q6_K_q8_K_generic (quants.c:962-1015).
fn dot_q6_k(w: &[u8], y: &[Q8KBlock]) -> f32 {
    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(210).enumerate() {
        let q8 = &y[i].qs;
        // BUG FIX (2026-12-21, caught by dot_q6_k_matches_dequantized_reference):
        // this kernel indexed the raw block with `wb[qho + l]` starting at 0,
        // reading the ql[128] bytes @0 as the high-bit array. C: `qh = x[i].qh`
        // points at the qh u8[64] field at block offset 128 (ggml-cpu/quants.c
        // ggml_vec_dot_q6_K_q8_K_generic fill loop; layout ggml-common.h
        // block_q6_K: ql[128] @0, qh[64] @128, scales[16] @192, d @208 — same
        // as dequant.rs q6_k). In-bounds but numerically wrong: every Q6_K dot
        // used ql's low bytes for the (v>>4-ish) high bits. Slice it now.
        let qh = &wb[128..192];
        let mut aux32 = [0i32; 8];
        let mut aux8 = [0i8; 256];
        let mut q4o = 0usize;
        let mut qho = 0usize;
        let mut ao = 0usize; // C's `a` advances 128 per 128-element chunk
        for _j in 0..2 {
            for l in 0..32 {
                // C source: ((qh[l] >> 0) & 3) << 4 — >> 0 is a no-op, dropped.
                aux8[ao + l] =
                    (((wb[q4o + l] & 0xF) | ((qh[qho + l] & 3) << 4)) as i8).wrapping_sub(32);
                aux8[ao + l + 32] = (((wb[q4o + l + 32] & 0xF) | (((qh[qho + l] >> 2) & 3) << 4))
                    as i8)
                    .wrapping_sub(32);
                aux8[ao + l + 64] =
                    (((wb[q4o + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)) as i8).wrapping_sub(32);
                aux8[ao + l + 96] = (((wb[q4o + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4))
                    as i8)
                    .wrapping_sub(32);
            }
            q4o += 64;
            qho += 32;
            ao += 128;
        }
        let mut q8o = 0usize;
        let mut is = 0usize;
        let scales = &wb[192..208];
        let mut aux16 = [0i16; 8];
        let mut ao2 = 0usize; // C's `a` advances 16 per j (QK_K/16 iterations)
        for _j in 0..16 {
            let scale = scales[is] as i8 as i32; // C: int8 sign-extended to int
            is += 1;
            for l in 0..8 {
                aux16[l] = (q8[q8o + l] as i32 * aux8[ao2 + l] as i32) as i16;
            }
            for l in 0..8 {
                aux32[l] += scale.wrapping_mul(aux16[l] as i32);
            }
            q8o += 8;
            for l in 0..8 {
                aux16[l] = (q8[q8o + l] as i32 * aux8[ao2 + l + 8] as i32) as i16;
            }
            for l in 0..8 {
                aux32[l] += scale.wrapping_mul(aux16[l] as i32);
            }
            q8o += 8;
            ao2 += 16;
        }
        let dw = fp16_to_f32(u16::from_le_bytes([wb[208], wb[209]]));
        let d = dw * y[i].d;
        for l in 0..8 {
            sums[l] += d * aux32[l] as f32;
        }
    }
    for l in 0..8 {
        sumf += sums[l];
    }
    sumf
}

/// ggml_vec_dot_iq2_xxs_q8_K_generic (quants.c:1017-1057).
fn dot_iq2_xxs(w: &[u8], y: &[Q8KBlock]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(66).enumerate() {
        let dw = fp16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
        let d = dw * y[i].d;
        let q2 = &wb[2..66]; // u16[32]
        let q8 = &y[i].qs;
        let mut bsum = 0i32;
        let mut q2o = 0usize;
        let mut q8o = 0usize;
        for _ib32 in 0..8 {
            let aux32_0 = u32::from_le_bytes([q2[q2o], q2[q2o + 1], q2[q2o + 2], q2[q2o + 3]]);
            let aux32_1 = u32::from_le_bytes([q2[q2o + 4], q2[q2o + 5], q2[q2o + 6], q2[q2o + 7]]);
            let aux8 = [
                aux32_0 as u8,
                (aux32_0 >> 8) as u8,
                (aux32_0 >> 16) as u8,
                (aux32_0 >> 24) as u8,
            ];
            let ls = 2 * (aux32_1 >> 28) as i32 + 1;
            let mut sumi = 0i32;
            for l in 0..4 {
                let grid = IQ2_XXS_GRID[aux8[l] as usize];
                let signs = KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    sumi += grid_byte(grid, j)
                        * q8[q8o + j] as i32
                        * if signs & KMASK_IQ2XS[j] != 0 { -1 } else { 1 };
                }
                q8o += 8;
            }
            bsum += sumi * ls;
            q2o += 8;
        }
        sumf += d * bsum as f32;
    }
    0.125 * sumf
}

/// ggml_vec_dot_iq2_xs_q8_K_generic (quants.c:1059-1107).
fn dot_iq2_xs(w: &[u8], y: &[Q8KBlock]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(74).enumerate() {
        let dw = fp16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
        let d = dw * y[i].d;
        let q2 = &wb[2..66]; // u16[32]
        let sc = &wb[66..74];
        let q8 = &y[i].qs;
        let mut bsum = 0i32;
        let mut q2o = 0usize;
        let mut q8o = 0usize;
        for ib32 in 0..8 {
            let ls1 = (2 * (sc[ib32] & 0xF) + 1) as i32;
            let ls2 = (2 * (sc[ib32] >> 4) + 1) as i32;
            let mut sumi = 0i32;
            for l in 0..2 {
                let v = u16::from_le_bytes([q2[q2o + 2 * l], q2[q2o + 2 * l + 1]]);
                let grid = IQ2_XS_GRID[(v & 511) as usize];
                let signs = KSIGNS_IQ2XS[(v >> 9) as usize];
                for j in 0..8 {
                    sumi += grid_byte(grid, j)
                        * q8[q8o + j] as i32
                        * if signs & KMASK_IQ2XS[j] != 0 { -1 } else { 1 };
                }
                q8o += 8;
            }
            bsum += sumi * ls1;
            let mut sumi = 0i32;
            for l in 2..4 {
                let v = u16::from_le_bytes([q2[q2o + 2 * l], q2[q2o + 2 * l + 1]]);
                let grid = IQ2_XS_GRID[(v & 511) as usize];
                let signs = KSIGNS_IQ2XS[(v >> 9) as usize];
                for j in 0..8 {
                    sumi += grid_byte(grid, j)
                        * q8[q8o + j] as i32
                        * if signs & KMASK_IQ2XS[j] != 0 { -1 } else { 1 };
                }
                q8o += 8;
            }
            bsum += sumi * ls2;
            q2o += 8;
        }
        sumf += d * bsum as f32;
    }
    0.125 * sumf
}

/// ggml_vec_dot_iq2_s_q8_K_generic (quants.c:1109-1159).
fn dot_iq2_s(w: &[u8], y: &[Q8KBlock]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(82).enumerate() {
        let dw = fp16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
        let d = dw * y[i].d;
        let qs = &wb[2..66];
        let qh = &wb[66..74];
        let scales = &wb[74..82];
        let q8 = &y[i].qs;
        let mut bsum = 0i32;
        let mut qso = 0usize;
        let mut sgo = 0usize; // signs = qs + 32, advancing 4 per ib32
        let mut q8o = 0usize;
        for ib32 in 0..8 {
            let ls1 = 1 + 2 * (scales[ib32] & 0xF) as i32;
            let ls2 = 1 + 2 * (scales[ib32] >> 4) as i32;
            let mut sumi1 = 0i32;
            for l in 0..2 {
                // C: (qh[ib32] << (8-2*l)) & 0x300 (shift binds tighter than &)
                let gidx =
                    qs[qso + l] as usize | ((((qh[ib32] as u32) << (8 - 2 * l)) & 0x300) as usize);
                let grid = IQ2_S_GRID[gidx];
                let sg = qs[32 + sgo + l];
                for j in 0..8 {
                    sumi1 += q8[q8o + j] as i32
                        * grid_byte(grid, j)
                        * if sg & KMASK_IQ2XS[j] != 0 { -1 } else { 1 };
                }
                q8o += 8;
            }
            let mut sumi2 = 0i32;
            for l in 2..4 {
                let gidx =
                    qs[qso + l] as usize | ((((qh[ib32] as u32) << (8 - 2 * l)) & 0x300) as usize);
                let grid = IQ2_S_GRID[gidx];
                let sg = qs[32 + sgo + l];
                for j in 0..8 {
                    sumi2 += q8[q8o + j] as i32
                        * grid_byte(grid, j)
                        * if sg & KMASK_IQ2XS[j] != 0 { -1 } else { 1 };
                }
                q8o += 8;
            }
            bsum += ls1 * sumi1 + ls2 * sumi2;
            qso += 4;
            sgo += 4;
        }
        sumf += d * bsum as f32;
    }
    0.125 * sumf
}

/// ggml_vec_dot_iq3_xxs_q8_K_generic (quants.c:1161-1203).
fn dot_iq3_xxs(w: &[u8], y: &[Q8KBlock]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(98).enumerate() {
        let dw = fp16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
        let d = dw * y[i].d;
        let q3 = &wb[2..98]; // qs u8[96]; gas = qs + 64
        let q8 = &y[i].qs;
        let mut bsum = 0i32;
        let mut q3o = 0usize;
        let mut gaso = 0usize;
        let mut q8o = 0usize;
        for _ib32 in 0..8 {
            let aux32 =
                u32::from_le_bytes([q3[64 + gaso], q3[65 + gaso], q3[66 + gaso], q3[67 + gaso]]);
            gaso += 4;
            let ls = 2 * (aux32 >> 28) as i32 + 1;
            let mut sumi = 0i32;
            for l in 0..4 {
                let grid1 = IQ3_XXS_GRID[q3[q3o + 2 * l] as usize];
                let grid2 = IQ3_XXS_GRID[q3[q3o + 2 * l + 1] as usize];
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                for j in 0..4 {
                    sumi += grid_byte32(grid1, j)
                        * q8[q8o + j] as i32
                        * if signs & KMASK_IQ2XS[j] != 0 { -1 } else { 1 };
                    sumi += grid_byte32(grid2, j)
                        * q8[q8o + j + 4] as i32
                        * if signs & KMASK_IQ2XS[j + 4] != 0 {
                            -1
                        } else {
                            1
                        };
                }
                q8o += 8;
            }
            q3o += 8;
            bsum += sumi * ls;
        }
        sumf += d * bsum as f32;
    }
    0.25 * sumf
}

/// ggml_vec_dot_iq1_s_q8_K_generic (quants.c:1261-1302).
fn dot_iq1_s(w: &[u8], y: &[Q8KBlock]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(50).enumerate() {
        let q8 = &y[i].qs;
        let qs = &wb[2..34];
        let qh = &wb[34..50]; // u16[8]
        let mut sumi = 0i32;
        let mut sumi1 = 0i32;
        let mut qso = 0usize;
        let mut q8o = 0usize;
        for ib in 0..8 {
            let qhv = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]);
            let ls = (2 * ((qhv >> 12) & 7) + 1) as i32;
            let delta = if qhv & 0x8000 != 0 { -1i32 } else { 1i32 };
            let mut lsum = 0i32;
            for _l in 0..4 {
                let gidx = qs[qso + _l] as usize | ((((qhv >> (3 * _l)) & 7) << 8) as usize);
                let grid = IQ1_S_GRID[gidx];
                for j in 0..8 {
                    lsum += q8[q8o + j] as i32 * grid_i8(grid, j);
                }
                q8o += 8;
            }
            sumi += ls * lsum;
            sumi1 += ls * delta * (y[i].bsums[2 * ib] as i32 + y[i].bsums[2 * ib + 1] as i32);
            qso += 4;
        }
        let dw = fp16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
        sumf += dw * y[i].d * (sumi as f32 + 0.125 * sumi1 as f32);
    }
    sumf
}

/// ggml_vec_dot_q8_0_q8_0_generic (quants.c:494-522).
fn dot_q8_0(w: &[u8], y: &[Q8_0Block]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(34).enumerate() {
        let mut sumi = 0i32;
        for j in 0..32 {
            sumi += wb[2 + j] as i8 as i32 * y[i].qs[j] as i32;
        }
        let dw = fp16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
        let da = fp16_to_f32(y[i].d);
        sumf += sumi as f32 * (dw * da);
    }
    sumf
}

/// Dot one weight row against quantized activations.
///
/// `w_row.len()` must be `n_cols / block_elems * block_bytes` for `wt`.
pub fn dot_row(
    wt: QuantType,
    w_row: &[u8],
    n_cols: usize,
    act: &ActQ<'_>,
) -> Result<f32, MatmulError> {
    let be = wt.block_elems();
    if !n_cols.is_multiple_of(be) || w_row.len() != n_cols / be * wt.block_bytes() {
        return Err(MatmulError::BadRowLen(w_row.len(), be));
    }
    let v = match (wt, act) {
        (QuantType::F32, ActQ::F32(x)) => {
            let mut s = 0.0f32;
            for (j, chunk) in w_row.chunks_exact(4).enumerate() {
                let wv =
                    f32::from_bits(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                s += wv * x[j];
            }
            s
        }
        (QuantType::BF16, ActQ::BF16(a)) => {
            let mut s = 0.0f32;
            for (j, chunk) in w_row.chunks_exact(2).enumerate() {
                let wv = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                s += wv * bf16_bits_to_f32(a[j]);
            }
            s
        }
        (QuantType::Q8_0, ActQ::Q8_0(a)) => dot_q8_0(w_row, a),
        (QuantType::Q2_K, ActQ::Q8K(y)) => dot_q2_k(w_row, y),
        (QuantType::Q5_K, ActQ::Q8K(y)) => dot_q5_k(w_row, y),
        (QuantType::Q6_K, ActQ::Q8K(y)) => dot_q6_k(w_row, y),
        (QuantType::IQ2_XXS, ActQ::Q8K(y)) => dot_iq2_xxs(w_row, y),
        (QuantType::IQ2_XS, ActQ::Q8K(y)) => dot_iq2_xs(w_row, y),
        (QuantType::IQ2_S, ActQ::Q8K(y)) => dot_iq2_s(w_row, y),
        (QuantType::IQ3_XXS, ActQ::Q8K(y)) => dot_iq3_xxs(w_row, y),
        (QuantType::IQ1_S, ActQ::Q8K(y)) => dot_iq1_s(w_row, y),
        _ => return Err(MatmulError::Unsupported(wt.name())),
    };
    Ok(v)
}

/// Full matmul: y[r] = dot(W row r, x) for r in 0..n_rows.
/// `w.len()` == n_rows * n_cols / block_elems * block_bytes.
///
/// N2-0: row-parallel across up to 8 threads (owner directive: 8 physical
/// cores). `quantize_act` runs ONCE up front (row-independent); the row loop
/// splits into contiguous ranges with disjoint `&mut` sub-slices of `y`
/// (split_at_mut), and each row's `dot_row` reduction order is unchanged —
/// results are BIT-IDENTICAL to the serial loop for any thread count (the
/// ops::threads determinism contract, extended here to mutable output). Rows
/// below `PAR_MIN_ROWS` stay serial (thread-spawn overhead would dominate).
pub fn matmul(
    wt: QuantType,
    w: &[u8],
    n_rows: usize,
    n_cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), MatmulError> {
    /// Row-count floor for spawning threads (below: serial).
    const PAR_MIN_ROWS: usize = 512;
    /// Thread cap (owner: 8 physical cores; bit-exact for ANY count — this is
    /// a pure throughput knob).
    const PAR_MAX_THREADS: usize = 8;

    let act = quantize_act(wt, x)?;
    let row_bytes = n_cols / wt.block_elems() * wt.block_bytes();
    if w.len() != n_rows * row_bytes || y.len() != n_rows || x.len() != n_cols {
        return Err(MatmulError::BadRowLen(w.len(), row_bytes));
    }
    if n_rows < PAR_MIN_ROWS {
        for r in 0..n_rows {
            y[r] = dot_row(wt, &w[r * row_bytes..(r + 1) * row_bytes], n_cols, &act)?;
        }
        return Ok(());
    }
    let n_threads = PAR_MAX_THREADS.min(n_rows).max(1);
    // Borrow `act` once: `act` owns Vecs (not Copy), so a `move` closure would
    // move it into the first thread. Each closure instead gets a Copy of this
    // shared reference (the scope joins all threads before `act` drops).
    let act_ref = &act;
    std::thread::scope(|s| {
        let per = n_rows.div_ceil(n_threads);
        let mut rest: &mut [f32] = y;
        let mut row0 = 0usize;
        let mut handles = Vec::with_capacity(n_threads);
        for _t in 0..n_threads {
            let take = per.min(rest.len());
            if take == 0 {
                break;
            }
            let (chunk, tail) = rest.split_at_mut(take);
            rest = tail;
            let start = row0;
            row0 += take;
            handles.push(s.spawn(move || {
                for (i, cell) in chunk.iter_mut().enumerate() {
                    let r = start + i;
                    *cell = dot_row(wt, &w[r * row_bytes..(r + 1) * row_bytes], n_cols, act_ref)?;
                }
                Ok::<(), MatmulError>(())
            }));
        }
        // Scope joins every thread before returning; collect the first error.
        // A worker panic is a bug (dot_row is infallible on validated inputs)
        // -> propagate via expect; a dot_row error is a data error -> return it.
        let mut first_err: Option<MatmulError> = None;
        for h in handles {
            if let Err(e) = h.join().expect("matmul worker panicked") {
                first_err.get_or_insert(e);
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_int_matches_magic_semantics() {
        // The magic-number method (f + 12582912.0, bits-trick) rounds via the
        // f32 add's round-to-nearest-EVEN: exact .5 ties go to the even integer.
        // This IS the ggml reference behavior (quantize_row_q8_K/q8_0 rely on
        // it); documented here so parity debugging doesn't "fix" it.
        assert_eq!(nearest_int(0.4), 0);
        assert_eq!(nearest_int(0.5), 0); // tie -> even
        assert_eq!(nearest_int(1.5), 2); // tie -> even
        assert_eq!(nearest_int(2.5), 2); // tie -> even
        assert_eq!(nearest_int(-0.5), 0); // tie -> even
        assert_eq!(nearest_int(-1.5), -2);
        assert_eq!(nearest_int(0.6), 1);
        assert_eq!(nearest_int(-0.6), -1);
        assert_eq!(nearest_int(127.0), 127);
        assert_eq!(nearest_int(-127.4), -127);
    }

    #[test]
    fn bf16_rounding_rne() {
        // 1.0 exact; 1 + 2^-8 (halfway between 1.0 and 1+2^-7) -> RNE to 1.0
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        let halfway = f32::from_bits(1.0f32.to_bits() + (1 << 15)); // 1 + 2^-8
        assert_eq!(f32_to_bf16_bits(halfway), 0x3F80); // ties-to-even -> 1.0
        let above = f32::from_bits(1.0f32.to_bits() + (1 << 15) + 1);
        assert_eq!(f32_to_bf16_bits(above), 0x3F81);
        // NaN forced quiet
        let nan = f32::from_bits(0x7FA00000); // signaling NaN
        assert_eq!(f32_to_bf16_bits(nan) & 0x40, 0x40);
        // roundtrip of representable values
        for b in [0x3F80u16, 0xC000, 0x0000, 0x8000, 0x7F80] {
            assert_eq!(f32_to_bf16_bits(bf16_bits_to_f32(b)), b);
        }
    }

    #[test]
    fn q8k_quantize_all_zero_and_basic() {
        let x = [0.0f32; 256];
        let mut out = [Q8KBlock {
            d: 0.0,
            qs: [0; 256],
            bsums: [0; 16],
        }];
        quantize_row_q8_k(&x, &mut out).unwrap();
        assert_eq!(out[0].d, 0.0);
        assert_eq!(out[0].qs[0], 0);

        let mut x2 = [0.0f32; 256];
        x2[0] = 1.0;
        x2[1] = -1.0;
        let mut out2 = [Q8KBlock {
            d: 0.0,
            qs: [0; 256],
            bsums: [0; 16],
        }];
        quantize_row_q8_k(&x2, &mut out2).unwrap();
        // max = 1.0 (signed, first max-|x| wins), iscale = -127
        // qs[0] = nearest_int(-127*1) = -127; qs[1] = nearest_int(127) = 127
        assert_eq!(out2[0].qs[0], -127);
        assert_eq!(out2[0].qs[1], 127);
        assert_eq!(out2[0].d, 1.0 / -127.0);
        assert_eq!(out2[0].bsums[0], 0); // -127 + 127 + 0...
    }

    #[test]
    fn q8_0_quantize_basic() {
        let mut x = [0.0f32; 32];
        x[0] = 127.0;
        let mut out = [Q8_0Block { d: 0, qs: [0; 32] }];
        quantize_row_q8_0(&x, &mut out).unwrap();
        let d = fp16_to_f32(out[0].d);
        assert!((d - 1.0).abs() < 1e-6); // d = 127/127 = 1
        assert_eq!(out[0].qs[0], 127);
        assert_eq!(out[0].qs[1], 0);
    }

    #[test]
    fn dot_q8_0_hand_case() {
        // weight row: one q8_0 block, d=1.0, qs = [1,2,0,...]; act: d=1.0, qs=[3,4,0,...]
        let mut w = [0u8; 34];
        w[0] = 0x00;
        w[1] = 0x3C; // d = 1.0
        w[2] = 1;
        w[3] = 2;
        let mut act = [0.0f32; 32];
        act[0] = 3.0;
        act[1] = 4.0;
        let mut aq = [Q8_0Block { d: 0, qs: [0; 32] }];
        quantize_row_q8_0(&act, &mut aq).unwrap();
        // act d = 4/127; qs = [round(3*127/4)=95, round(4*127/4)=127, ...]
        let v = dot_q8_0(&w, &aq);
        // expected: sumi = 1*95 + 2*127 = 349; d_w*d_a = 1.0 * (4/127 as fp16)
        let da = fp16_to_f32(aq[0].d);
        let expect = 349.0 * (1.0 * da);
        assert!(
            (v - expect).abs() < 1e-9 * expect.abs().max(1.0),
            "{v} vs {expect}"
        );
    }

    #[test]
    fn dot_f32_and_bf16_smoke() {
        let w = [1.0f32, 2.0, 3.0, 4.0];
        let wb: Vec<u8> = w
            .iter()
            .flat_map(|&f| f32_to_bf16_bits(f).to_le_bytes().to_vec())
            .collect();
        let wf: Vec<u8> = w
            .iter()
            .flat_map(|&f| f.to_bits().to_le_bytes().to_vec())
            .collect();
        let x = [0.5f32, 0.5, 0.5, 0.5];
        let act_f = quantize_act(QuantType::F32, &x).unwrap();
        let act_b = quantize_act(QuantType::BF16, &x).unwrap();
        assert!((dot_row(QuantType::F32, &wf, 4, &act_f).unwrap() - 5.0).abs() < 1e-6);
        assert!((dot_row(QuantType::BF16, &wb, 4, &act_b).unwrap() - 5.0).abs() < 1e-6);
    }

    #[test]
    fn unpack_k_scales_roundtrip_shape() {
        // Structural check: unpacked scales/mins are 6-bit values (<= 63).
        let scales12 = [
            0xABu8, 0xCD, 0xEF, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x11,
        ];
        let (scales, mins) = unpack_k_scales(&scales12);
        for v in scales.iter().chain(mins.iter()) {
            assert!(*v <= 63, "unpacked value {v} exceeds 6 bits");
        }
    }

    fn lcg_fill(buf: &mut [u8], seed: &mut u64) {
        for b in buf.iter_mut() {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (*seed >> 33) as u8;
        }
    }

    /// Cross-check `matmul` (1 row) against the golden dequantizer for `qt`:
    /// y[0] == Σ_j dequant(w)[j] * act_d[j/256] * act_qs[j%256]. All seven
    /// types under test are QK_K super-blocks (256 elems), so the Q8_K
    /// activation layout is uniform (block size 256, verified in dot_row's
    /// dispatch and each kernel's `y[i]` indexing).
    ///
    /// `half_overrides` are (block offset, f32) pairs overwritten as fp16 in
    /// EVERY weight block: they bound the fp16 `d`/`dmin` fields, whose random
    /// bit patterns could decode to inf/NaN and poison the comparison. All
    /// other fields are safe by construction: K-quant scales/mins are 6-bit
    /// (≤63) or int8 after unpack/masking; the IQ grid/sign tables are small
    /// fixed values (iq2xxs ≤ 43, iq3xxs ≤ 62 unsigned, iq1s ±1 signed,
    /// tables_gen.rs) and every sign/ls field is bit-masked (ls ≤ 31, iq1s
    /// ≤ 15), so decoded values stay finite and the kernels' exact i32
    /// accumulations cannot overflow (worst-case bound ≈ 6e7 << i32::MAX,
    /// same argument as the C references in ggml-cpu/quants.c).
    ///
    /// The kernel accumulates exactly in integers per group; the reference
    /// dequantizes to f32 per element — cancellation-free bound on the sum of
    /// absolute term magnitudes, identical to the q2_k test.
    fn check_dot_vs_dequant(qt: QuantType, seed: u64, half_overrides: &[(usize, f32)]) {
        let n_blocks = 2usize;
        let n_cols = n_blocks * qt.block_elems();
        let bb = qt.block_bytes();
        let mut s = seed;
        let mut w = vec![0u8; n_blocks * bb];
        lcg_fill(&mut w, &mut s);
        for blk in w.chunks_exact_mut(bb) {
            for &(off, val) in half_overrides {
                blk[off..off + 2].copy_from_slice(&f32_to_fp16(val).to_le_bytes());
            }
        }
        let x: Vec<f32> = (0..n_cols)
            .map(|i| (((i * 37) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let mut act = vec![
            Q8KBlock {
                d: 0.0,
                qs: [0; 256],
                bsums: [0; 16],
            };
            n_cols / 256
        ];
        quantize_row_q8_k(&x, &mut act).unwrap();

        let mut y = [0.0f32; 1];
        matmul(qt, &w, 1, n_cols, &x, &mut y).unwrap();

        let mut deq = vec![0.0f32; n_cols];
        crate::quant::dequantize_row(qt, &w, &mut deq).unwrap();
        let mut expect = 0.0f32;
        let mut scale = 0.0f32;
        for j in 0..n_cols {
            let t = deq[j] * act[j / 256].d * act[j / 256].qs[j % 256] as f32;
            expect += t;
            scale += t.abs();
        }
        assert!(
            (y[0] - expect).abs() <= 1e-4 * scale.max(1.0),
            "{:?}: got {} expect {expect} (scale {scale})",
            qt,
            y[0]
        );
    }

    #[test]
    fn dot_q5_k_matches_dequantized_reference() {
        // Q5_K block (176 B, dequant.rs layout): d fp16 @0, dmin fp16 @2,
        // scales12 @4, qh[32] @16, qs[128] @48. Only d/dmin need bounding.
        check_dot_vs_dequant(
            QuantType::Q5_K,
            0x0505_0000_0000_00A5,
            &[(0, 0.5), (2, 0.25)],
        );
    }

    #[test]
    fn dot_q6_k_matches_dequantized_reference() {
        // Regression pin (2026-12-21): dot_q6_k indexed the raw block with
        // `wb[qho + l]` from offset 0, reading ql[128] @0 as the qh high-bit
        // array instead of qh u8[64] @128 (C: `qh = x[i].qh`, block layout
        // ggml-common.h block_q6_K / quants.c ggml_vec_dot_q6_K_q8_K_generic).
        // In-bounds but wrong: failing case (seed 0x0606...B6, 2 blocks,
        // d=0.5) gave -7400.54 vs dequant reference -2011.33 (scale 73447);
        // after the fix the cross-check passes within 1e-4*scale.
        // Q6_K block (210 B): ql[128] @0, qh[64] @128, scales i8[16] @192,
        // d fp16 @208. Scales are signed int8 in the reference dequant too —
        // random bytes are in-range by definition; only d needs bounding.
        check_dot_vs_dequant(QuantType::Q6_K, 0x0606_0000_0000_00B6, &[(208, 0.5)]);
    }

    #[test]
    fn dot_iq2_xxs_matches_dequantized_reference() {
        // IQ2_XXS block (66 B): d fp16 @0, qs u16[32] @2. Sign/ls fields are
        // bit-masked extracts (ls = 2*(aux32>>28)+1 ≤ 31); grid table values
        // ≤ 43 (tables_gen.rs) — only d needs bounding.
        check_dot_vs_dequant(QuantType::IQ2_XXS, 0x0202_0000_0000_00C7, &[(0, 0.5)]);
    }

    #[test]
    fn dot_iq2_xs_matches_dequantized_reference() {
        // IQ2_XS block (74 B): d fp16 @0, qs u16[32] @2, scales u8[8] @66.
        // ls1/ls2 from 4-bit nibbles (≤ 31); grid idx v&511, signs v>>9 both
        // in table range by masking. Only d needs bounding.
        check_dot_vs_dequant(QuantType::IQ2_XS, 0x0202_0000_0000_00D8, &[(0, 0.5)]);
    }

    #[test]
    fn dot_iq2_s_matches_dequantized_reference() {
        // IQ2_S block (82 B): d fp16 @0, qs u8[64] @2 (signs at qs+32),
        // qh u8[8] @66, scales u8[8] @74. Grid idx qs | (qh<<shift & 0x300)
        // ≤ 1023 (table has 1024 entries); ls ≤ 31. Only d needs bounding.
        check_dot_vs_dequant(QuantType::IQ2_S, 0x0202_0000_0000_00E9, &[(0, 0.5)]);
    }

    #[test]
    fn dot_iq3_xxs_matches_dequantized_reference() {
        // IQ3_XXS block (98 B): d fp16 @0, qs u8[96] @2 (scales_and_signs =
        // qs+64, last 32 B). Grid entries are unsigned bytes ≤ 62 in C's
        // `(const uint8_t*)` cast (ggml-cpu/quants.c:1181-1182), signs/ls
        // masked (ls ≤ 31). Only d needs bounding.
        check_dot_vs_dequant(QuantType::IQ3_XXS, 0x0303_0000_0000_00FA, &[(0, 0.5)]);
    }

    #[test]
    fn dot_iq1_s_matches_dequantized_reference() {
        // IQ1_S block (50 B): d fp16 @0, qs u8[32] @2, qh u16[8] @34.
        // Grid idx qs | (((qh>>3l)&7)<<8) ≤ 2047 (table has 2048 entries);
        // grid values ±1 signed (C casts to `const int8_t*`, quants.c:1283);
        // ls = 2*((qh>>12)&7)+1 ≤ 15, delta ±1. Only d needs bounding.
        check_dot_vs_dequant(QuantType::IQ1_S, 0x0101_0000_0000_01FB, &[(0, 0.5)]);
    }

    #[test]
    fn dot_q2_k_matches_dequantized_reference() {
        // Regression pin for the OOB bug the N1 wired smoke found (2026-12-21):
        // dot_q2_k advanced `q2o` by 32 per 32-element j-group instead of 32
        // per 128-element PASS (C: ggml-cpu/quants.c:707-722, `q2 += 32` at
        // :721), reading past the 64-byte `qs` — EVERY Q2_K matmul panicked
        // (real model: blk.0.ffn_down_exps, layer 0).
        //
        // Identity: kernel == Σ_j dequant(row)[j] * q8k_act[j] * d_act. The
        // scale/min decomposition (dall*isum - dmin*summs) is algebraically
        // identical to per-element dequant×act (the min term is constant per
        // 16-element group). The kernel accumulates exactly in i32 per group
        // and the reference in f32 per element → tolerance vs the sum of
        // absolute term magnitudes (cancellation-free bound).
        let n_cols = 512usize; // two 256-element blocks
        let mut s = 0x12345678u64;
        let mut w = vec![0u8; n_cols / 256 * 84];
        for b in w.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        // Bound the magnitudes: d = fp16(0.5), dmin = fp16(0.25); the 6-bit
        // scales and qs stay random.
        for blk in w.chunks_exact_mut(84) {
            blk[0..2].copy_from_slice(&f32_to_fp16(0.5).to_le_bytes());
            blk[82..84].copy_from_slice(&f32_to_fp16(0.25).to_le_bytes());
        }
        let x: Vec<f32> = (0..n_cols)
            .map(|i| (((i * 37) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let mut act = vec![
            Q8KBlock {
                d: 0.0,
                qs: [0; 256],
                bsums: [0; 16],
            };
            n_cols / 256
        ];
        quantize_row_q8_k(&x, &mut act).unwrap();

        let mut y = [0.0f32; 1];
        matmul(QuantType::Q2_K, &w, 1, n_cols, &x, &mut y).unwrap();

        let mut deq = vec![0.0f32; n_cols];
        crate::quant::dequantize_row(QuantType::Q2_K, &w, &mut deq).unwrap();
        let mut expect = 0.0f32;
        let mut scale = 0.0f32;
        for j in 0..n_cols {
            let t = deq[j] * act[j / 256].d * act[j / 256].qs[j % 256] as f32;
            expect += t;
            scale += t.abs();
        }
        assert!(
            (y[0] - expect).abs() <= 1e-4 * scale.max(1.0),
            "got {} expect {expect} (scale {scale})",
            y[0]
        );
    }
}
