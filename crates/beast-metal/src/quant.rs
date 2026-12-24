#![allow(clippy::chunks_exact_to_as_chunks)] // ggml-faithful ports; divisibility is validated first
//! CPU reference for the Stage-2 (L33-39 + `output.weight`) quant set.
//!
//! Ground truth (read-only): `crates/beast-native/src/quant/{dequant,matmul,
//! fp16,tables_gen}.rs` — GGUF block layouts and ggml dot kernels. Dense
//! tensors in DEEPSEEK41-SPEC §3.2/§3.3 are F32 / BF16 / Q8_0 / Q5_K / Q6_K
//! (attention + shared experts L27-39, `output.weight` Q6_K [5120,129280]);
//! routed experts L33-39 are IQ2_S (22) and IQ3_XXS (18) — IQ2_XXS (16)
//! is included for completeness (used by other layer ranges).
//!
//! Activation quantization mirrors the oracle: F32 -> none, BF16 -> RNE
//! BF16, Q8_0 weights -> `quantize_row_q8_0`, all K-quants and IQ types
//! -> Q8_K blocks.

use crate::error::MetalError;
use crate::fp16::{bf16_bits_to_f32, f32_to_bf16_bits, f32_to_fp16, fp16_to_f32};

/// Quant types on the Stage-2 path (dense + routed experts).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum QuantType {
    F32 = 0,
    Q8_0 = 8,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ3_XXS = 18,
    IQ2_S = 22,
    BF16 = 30,
}

impl QuantType {
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Q8_0 => "Q8_0",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ2_S => "IQ2_S",
            Self::BF16 => "BF16",
        }
    }
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::BF16 => 2,
            Self::Q8_0 => 34,    // ggml_half d + int8 qs[32]
            Self::Q5_K => 176,   // d + dmin + scales[12] + qh[32] + qs[128]
            Self::Q6_K => 210,   // ql[128] + qh[64] + scales[16] + d
            Self::IQ2_XXS => 66, // d + qs u16[32]
            Self::IQ3_XXS => 98, // d + qs u8[96] (last 32 = scales_and_signs)
            Self::IQ2_S => 82,   // d + qs u8[64] + qh u8[8] + scales u8[8]
        }
    }
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::BF16 => 1,
            Self::Q8_0 => 32,
            _ => 256, // QK_K
        }
    }
}

/// block_q8_K (ggml-common.h:407-412): float d + int8 qs[256] + int16 bsums[16].
#[derive(Clone, Copy, Debug)]
pub struct Q8KBlock {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

/// block_q8_0 (ggml-common.h:275-278): fp16 d + int8 qs[32].
#[derive(Clone, Copy, Default, Debug)]
pub struct Q8_0Block {
    pub d: u16,
    pub qs: [i8; 32],
}

impl Default for Q8KBlock {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0; 256],
            bsums: [0; 16],
        }
    }
}

/// nearest_int (ggml-quants.c:630-635): magic-number round-to-nearest.
#[inline]
pub fn nearest_int(f: f32) -> i32 {
    let val = f + 12582912.0f32;
    let i = val.to_bits();
    ((i & 0x007f_ffff) as i32).wrapping_sub(0x0040_0000)
}

/// quantize_row_q8_K_ref (ggml-quants.c:2883-2920), bit-exact port.
pub fn quantize_row_q8_k(x: &[f32], out: &mut [Q8KBlock]) -> Result<(), MetalError> {
    if !x.len().is_multiple_of(256) || x.len() / 256 != out.len() {
        return Err(MetalError::bad_shape(
            "quantize_row_q8_k: x.len()",
            x.len(),
            out.len() * 256,
        ));
    }
    for (i, xb) in x.chunks_exact(256).enumerate() {
        let blk = &mut out[i];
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
        let iscale = -127.0f32 / max; // -127 (NOT -128)
        for (j, &v) in xb.iter().enumerate() {
            let q = nearest_int(iscale * v);
            blk.qs[j] = q.min(127) as i8;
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
pub fn quantize_row_q8_0(x: &[f32], out: &mut [Q8_0Block]) -> Result<(), MetalError> {
    if !x.len().is_multiple_of(32) || x.len() / 32 != out.len() {
        return Err(MetalError::bad_shape(
            "quantize_row_q8_0: x.len()",
            x.len(),
            out.len() * 32,
        ));
    }
    for (i, xb) in x.chunks_exact(32).enumerate() {
        let blk = &mut out[i];
        let mut amax = 0.0f32;
        for &v in xb {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0f32;
        let id = if d != 0.0 { 1.0f32 / d } else { 0.0f32 };
        blk.d = f32_to_fp16(d);
        for (j, &v) in xb.iter().enumerate() {
            blk.qs[j] = (v * id).round() as i8;
        }
    }
    Ok(())
}

/// Quantized activations for one row, per vec_dot_type.
pub enum ActQ<'a> {
    F32(&'a [f32]),
    Q8K(Vec<Q8KBlock>),
    Q8_0(Vec<Q8_0Block>),
    BF16(Vec<u16>),
}

pub fn quantize_act(wt: QuantType, x: &[f32]) -> Result<ActQ<'_>, MetalError> {
    match wt {
        QuantType::F32 => Ok(ActQ::F32(x)),
        QuantType::BF16 => Ok(ActQ::BF16(x.iter().map(|&v| f32_to_bf16_bits(v)).collect())),
        QuantType::Q8_0 => {
            let mut v = vec![Q8_0Block::default(); x.len() / 32];
            quantize_row_q8_0(x, &mut v)?;
            Ok(ActQ::Q8_0(v))
        }
        _ => {
            let mut v = vec![Q8KBlock::default(); x.len() / 256];
            quantize_row_q8_k(x, &mut v)?;
            Ok(ActQ::Q8K(v))
        }
    }
}

// ---------------------------------------------------------------- dequant

fn half(src: &[u8], off: usize) -> f32 {
    fp16_to_f32(u16::from_le_bytes([src[off], src[off + 1]]))
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize one row of `n_blocks` blocks into `dst` (f32).
/// Ported from beast-native `dequant.rs` for the Stage-2 types.
pub fn dequantize_row(qt: QuantType, src: &[u8], dst: &mut [f32]) -> Result<(), MetalError> {
    let bb = qt.block_bytes();
    let be = qt.block_elems();
    if !src.len().is_multiple_of(bb) {
        return Err(MetalError::invalid(format!(
            "{}: src length {} is not a whole number of {}-byte blocks",
            qt.name(),
            src.len(),
            bb
        )));
    }
    let n_blocks = src.len() / bb;
    if dst.len() != n_blocks * be {
        return Err(MetalError::bad_shape(
            "dequantize_row: dst.len()",
            dst.len(),
            n_blocks * be,
        ));
    }
    match qt {
        QuantType::F32 => {
            for (i, chunk) in src.as_chunks::<4>().0.iter().enumerate() {
                dst[i] =
                    f32::from_bits(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        QuantType::BF16 => {
            for (i, chunk) in src.as_chunks::<2>().0.iter().enumerate() {
                dst[i] = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        QuantType::Q8_0 => {
            for (i, blk) in src.chunks_exact(34).enumerate() {
                let d = half(blk, 0);
                for j in 0..32 {
                    dst[i * 32 + j] = blk[2 + j] as i8 as f32 * d;
                }
            }
        }
        QuantType::Q5_K => {
            let mut o = 0usize;
            for blk in src.chunks_exact(176) {
                let d = half(blk, 0);
                let dmin = half(blk, 2);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                let mut qlo = 0usize;
                for _j in 0..4 {
                    let ql = &qs[qlo..qlo + 32];
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * sc1 as f32;
                    let m1f = dmin * m1 as f32;
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2 as f32;
                    let m2f = dmin * m2 as f32;
                    for l in 0..32 {
                        let v = (ql[l] & 0xF) + u8::from(qh[l] & u1 != 0) * 16;
                        dst[o] = d1 * v as f32 - m1f;
                        o += 1;
                    }
                    for l in 0..32 {
                        let v = (ql[l] >> 4) + u8::from(qh[l] & u2 != 0) * 16;
                        dst[o] = d2 * v as f32 - m2f;
                        o += 1;
                    }
                    qlo += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        QuantType::Q6_K => {
            let mut o = 0usize;
            for blk in src.chunks_exact(210) {
                let d = half(blk, 208);
                let mut ql = &blk[0..128];
                let mut qh = &blk[128..192];
                let mut sc = &blk[192..208];
                for _n in 0..2 {
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8) - 32;
                        let q2 = (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8) - 32;
                        dst[o + l] = d * sc[is] as i8 as f32 * q1 as f32;
                        dst[o + l + 32] = d * sc[is + 2] as i8 as f32 * q2 as f32;
                        dst[o + l + 64] = d * sc[is + 4] as i8 as f32 * q3 as f32;
                        dst[o + l + 96] = d * sc[is + 6] as i8 as f32 * q4 as f32;
                    }
                    o += 128;
                    ql = &ql[64..];
                    qh = &qh[32..];
                    sc = &sc[8..];
                }
            }
        }
        QuantType::IQ2_XXS => iq2_xxs(src, dst),
        QuantType::IQ2_S => iq2_s(src, dst),
        QuantType::IQ3_XXS => iq3_xxs(src, dst),
    }
    Ok(())
}

fn grid_byte(entry: u64, j: usize) -> u8 {
    (entry >> (8 * j)) as u8
}

fn grid_byte32(entry: u32, j: usize) -> u8 {
    (entry >> (8 * j)) as u8
}

fn u32le(src: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

/// ggml-quants.c:2603 — block (66 B): d @0, qs u16[32] @2.
fn iq2_xxs(src: &[u8], dst: &mut [f32]) {
    use crate::quant_tables::{IQ2_XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
    let mut o = 0usize;
    for blk in src.chunks_exact(66) {
        let d = half(blk, 0);
        let qs = &blk[2..66];
        for ib32 in 0..8 {
            let b = &qs[8 * ib32..8 * ib32 + 8];
            let aux32_1 = u32le(b, 4);
            let db = d * (0.5 + (aux32_1 >> 28) as f32) * 0.25;
            for l in 0..4 {
                let grid = IQ2_XXS_GRID[b[l] as usize];
                let signs = KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    dst[o + j] = db
                        * grid_byte(grid, j) as f32
                        * if signs & KMASK_IQ2XS[j] != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                }
                o += 8;
            }
        }
    }
}

/// ggml-quants.c:2658 — block (82 B): d @0, qs u8[64] @2, qh u8[8] @66, scales u8[8] @74.
fn iq2_s(src: &[u8], dst: &mut [f32]) {
    use crate::quant_tables::{IQ2_S_GRID, KMASK_IQ2XS};
    let mut o = 0usize;
    for blk in src.chunks_exact(82) {
        let d = half(blk, 0);
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        for ib32 in 0..8 {
            let db0 = d * (0.5 + (scales[ib32] & 0xF) as f32) * 0.25;
            let db1 = d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25;
            let signs = &qs[32..];
            for l in 0..4 {
                let gidx = qs[4 * ib32 + l] as usize
                    | ((((qh[ib32] as u32) << (8 - 2 * l)) & 0x300) as usize);
                let grid = IQ2_S_GRID[gidx];
                let sg = signs[4 * ib32 + l];
                let db = if l < 2 { db0 } else { db1 };
                for j in 0..8 {
                    dst[o + j] = db
                        * grid_byte(grid, j) as f32
                        * if sg & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                }
                o += 8;
            }
        }
    }
}

/// ggml-quants.c:2690 — block (98 B): d @0, qs u8[96] @2 (scales_and_signs = qs+64).
fn iq3_xxs(src: &[u8], dst: &mut [f32]) {
    use crate::quant_tables::{IQ3_XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
    let mut o = 0usize;
    for blk in src.chunks_exact(98) {
        let d = half(blk, 0);
        let qs = &blk[2..98];
        let ss = &qs[64..96];
        for ib32 in 0..8 {
            let aux32 = u32le(ss, 4 * ib32);
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let g1 = IQ3_XXS_GRID[qs[8 * ib32 + 2 * l] as usize];
                let g2 = IQ3_XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize];
                for j in 0..4 {
                    dst[o + j] = db
                        * grid_byte32(g1, j) as f32
                        * if signs & KMASK_IQ2XS[j] != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                    dst[o + j + 4] = db
                        * grid_byte32(g2, j) as f32
                        * if signs & KMASK_IQ2XS[j + 4] != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                }
                o += 8;
            }
        }
    }
}

// ------------------------------------------------------------------- dots
// Integer-dot ports of ggml-cpu/quants.c, mirroring beast-native matmul.rs.

fn unpack_k_scales(scales12: &[u8]) -> ([u8; 8], [u8; 8]) {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    let mut utmp = [0u32; 4];
    utmp[0] = u32::from_le_bytes([scales12[0], scales12[1], scales12[2], scales12[3]]);
    utmp[1] = u32::from_le_bytes([scales12[4], scales12[5], scales12[6], scales12[7]]);
    utmp[2] = u32::from_le_bytes([scales12[8], scales12[9], scales12[10], scales12[11]]);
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
    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    scales.copy_from_slice(&bytes[0..8]);
    mins.copy_from_slice(&bytes[8..16]);
    (scales, mins)
}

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

fn dot_q5_k(w: &[u8], y: &[Q8KBlock]) -> f32 {
    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(176).enumerate() {
        let q4 = &wb[48..176];
        let hm = &wb[16..48];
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
        let mut aux16 = [0i16; 8];
        let mut ao = 0usize;
        for (is, _j) in (0..8).enumerate() {
            let scale = scales[is] as i32;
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
    for &v in &sums {
        sumf += v;
    }
    sumf
}

fn dot_q6_k(w: &[u8], y: &[Q8KBlock]) -> f32 {
    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(210).enumerate() {
        let q8 = &y[i].qs;
        let qh = &wb[128..192];
        let mut aux32 = [0i32; 8];
        let mut aux8 = [0i8; 256];
        let mut q4o = 0usize;
        let mut qho = 0usize;
        let mut ao = 0usize;
        for _j in 0..2 {
            for l in 0..32 {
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
        let scales = &wb[192..208];
        let mut aux16 = [0i16; 8];
        let mut ao2 = 0usize;
        for (is, _j) in (0..16).enumerate() {
            let scale = scales[is] as i8 as i32;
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
    for &v in &sums {
        sumf += v;
    }
    sumf
}

/// ggml_vec_dot_iq2_xxs_q8_K_generic (quants.c:1017-1057).
fn dot_iq2_xxs(w: &[u8], y: &[Q8KBlock]) -> f32 {
    use crate::quant_tables::{IQ2_XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(66).enumerate() {
        let d = half(wb, 0) * y[i].d;
        let q2 = &wb[2..66];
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
                    sumi += grid_byte(grid, j) as i32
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

/// ggml_vec_dot_iq2_s_q8_K_generic (quants.c:1109-1159).
fn dot_iq2_s(w: &[u8], y: &[Q8KBlock]) -> f32 {
    use crate::quant_tables::{IQ2_S_GRID, KMASK_IQ2XS};
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(82).enumerate() {
        let d = half(wb, 0) * y[i].d;
        let qs = &wb[2..66];
        let qh = &wb[66..74];
        let scales = &wb[74..82];
        let q8 = &y[i].qs;
        let mut bsum = 0i32;
        let mut qso = 0usize;
        let mut sgo = 0usize;
        let mut q8o = 0usize;
        for ib32 in 0..8 {
            let ls1 = 1 + 2 * (scales[ib32] & 0xF) as i32;
            let ls2 = 1 + 2 * (scales[ib32] >> 4) as i32;
            let mut sumi1 = 0i32;
            for l in 0..2 {
                let gidx =
                    qs[qso + l] as usize | ((((qh[ib32] as u32) << (8 - 2 * l)) & 0x300) as usize);
                let grid = IQ2_S_GRID[gidx];
                let sg = qs[32 + sgo + l];
                for j in 0..8 {
                    sumi1 += q8[q8o + j] as i32
                        * grid_byte(grid, j) as i32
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
                        * grid_byte(grid, j) as i32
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
    use crate::quant_tables::{IQ3_XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
    let mut sumf = 0.0f32;
    for (i, wb) in w.chunks_exact(98).enumerate() {
        let d = half(wb, 0) * y[i].d;
        let q3 = &wb[2..98];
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
                    sumi += grid_byte32(grid1, j) as i32
                        * q8[q8o + j] as i32
                        * if signs & KMASK_IQ2XS[j] != 0 { -1 } else { 1 };
                    sumi += grid_byte32(grid2, j) as i32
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

/// Dot one weight row against quantized activations.
pub fn dot_row(
    wt: QuantType,
    w_row: &[u8],
    n_cols: usize,
    act: &ActQ<'_>,
) -> Result<f32, MetalError> {
    let be = wt.block_elems();
    if !n_cols.is_multiple_of(be) || w_row.len() != n_cols / be * wt.block_bytes() {
        return Err(MetalError::bad_shape(
            "dot_row: w_row.len()",
            w_row.len(),
            n_cols / be.max(1) * wt.block_bytes(),
        ));
    }
    let v = match (wt, act) {
        (QuantType::F32, ActQ::F32(x)) => {
            let mut s = 0.0f32;
            for (j, chunk) in w_row.chunks_exact(4).enumerate() {
                s += f32::from_bits(u32::from_le_bytes(chunk.try_into().unwrap())) * x[j];
            }
            s
        }
        (QuantType::BF16, ActQ::BF16(a)) => {
            let mut s = 0.0f32;
            for (j, chunk) in w_row.chunks_exact(2).enumerate() {
                s += bf16_bits_to_f32(u16::from_le_bytes(chunk.try_into().unwrap()))
                    * bf16_bits_to_f32(a[j]);
            }
            s
        }
        (QuantType::Q8_0, ActQ::Q8_0(a)) => dot_q8_0(w_row, a),
        (QuantType::Q5_K, ActQ::Q8K(y)) => dot_q5_k(w_row, y),
        (QuantType::Q6_K, ActQ::Q8K(y)) => dot_q6_k(w_row, y),
        (QuantType::IQ2_XXS, ActQ::Q8K(y)) => dot_iq2_xxs(w_row, y),
        (QuantType::IQ2_S, ActQ::Q8K(y)) => dot_iq2_s(w_row, y),
        (QuantType::IQ3_XXS, ActQ::Q8K(y)) => dot_iq3_xxs(w_row, y),
        _ => {
            return Err(MetalError::invalid(
                "dot_row: activation type does not match weight type",
            ))
        }
    };
    Ok(v)
}

/// CPU GEMM reference: `y[m * n_rows + r] = dot(W row r, x[m * n_cols..])`.
/// Sequential f32 accumulation, row-major, activation quantized once per row.
/// (The GPU kernels use the same per-row activation quantization.)
pub fn gemm_cpu(
    wt: QuantType,
    w: &[u8],
    n_rows: usize,
    n_cols: usize,
    x: &[f32],
    m: usize,
    y: &mut [f32],
) -> Result<(), MetalError> {
    if m == 0 || n_rows == 0 || n_cols == 0 {
        return Err(MetalError::invalid("gemm_cpu: zero dimension"));
    }
    let be = wt.block_elems();
    if !n_cols.is_multiple_of(be) {
        return Err(MetalError::bad_shape("gemm_cpu: n_cols", n_cols, be));
    }
    let row_bytes = n_cols / be * wt.block_bytes();
    if w.len() != n_rows * row_bytes {
        return Err(MetalError::bad_shape(
            "gemm_cpu: w.len()",
            w.len(),
            n_rows * row_bytes,
        ));
    }
    if x.len() != m * n_cols {
        return Err(MetalError::bad_shape(
            "gemm_cpu: x.len()",
            x.len(),
            m * n_cols,
        ));
    }
    if y.len() != m * n_rows {
        return Err(MetalError::bad_shape(
            "gemm_cpu: y.len()",
            y.len(),
            m * n_rows,
        ));
    }
    for mi in 0..m {
        let act = quantize_act(wt, &x[mi * n_cols..(mi + 1) * n_cols])?;
        for r in 0..n_rows {
            y[mi * n_rows + r] = dot_row(wt, &w[r * row_bytes..(r + 1) * row_bytes], n_cols, &act)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_fill(buf: &mut [u8], seed: &mut u64) {
        for b in buf.iter_mut() {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (*seed >> 33) as u8;
        }
    }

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
        let mut y = [0.0f32; 1];
        gemm_cpu(qt, &w, 1, n_cols, &x, 1, &mut y).unwrap();

        let mut deq = vec![0.0f32; n_cols];
        dequantize_row(qt, &w, &mut deq).unwrap();
        // Reference: dequant(w) dot (act_d * act_q) — the identity used by
        // beast-native's check_dot_vs_dequant for the QK_K types. For Q8_0
        // the activation is Q8_0 blocks (d is fp16-decoded, qs are i8).
        let mut expect = 0.0f32;
        let mut scale = 0.0f32;
        match quantize_act(qt, &x).unwrap() {
            ActQ::Q8K(act) => {
                for j in 0..n_cols {
                    let t = deq[j] * act[j / 256].d * act[j / 256].qs[j % 256] as f32;
                    expect += t;
                    scale += t.abs();
                }
            }
            ActQ::Q8_0(act) => {
                for j in 0..n_cols {
                    let t = deq[j] * fp16_to_f32(act[j / 32].d) * act[j / 32].qs[j % 32] as f32;
                    expect += t;
                    scale += t.abs();
                }
            }
            _ => unreachable!(),
        }
        assert!(
            (y[0] - expect).abs() <= 1e-4 * scale.max(1.0),
            "{:?}: got {} expect {expect} (scale {scale})",
            qt,
            y[0]
        );
    }

    #[test]
    fn q6_k_dot_matches_dequant_reference() {
        check_dot_vs_dequant(QuantType::Q6_K, 0x0606_0000_0000_00B6, &[(208, 0.5)]);
    }

    #[test]
    fn q5_k_dot_matches_dequant_reference() {
        check_dot_vs_dequant(
            QuantType::Q5_K,
            0x0505_0000_0000_00A5,
            &[(0, 0.5), (2, 0.25)],
        );
    }

    #[test]
    fn iq2_xxs_dot_matches_dequant_reference() {
        check_dot_vs_dequant(QuantType::IQ2_XXS, 0x0202_0000_0000_00B2, &[(0, 0.5)]);
    }

    #[test]
    fn iq2_s_dot_matches_dequant_reference() {
        check_dot_vs_dequant(QuantType::IQ2_S, 0x0210_0000_0000_00B2, &[(0, 0.5)]);
    }

    #[test]
    fn iq3_xxs_dot_matches_dequant_reference() {
        check_dot_vs_dequant(QuantType::IQ3_XXS, 0x0303_0000_0000_00B3, &[(0, 0.5)]);
    }

    #[test]
    fn q8_0_dot_matches_dequant_reference() {
        check_dot_vs_dequant(QuantType::Q8_0, 0x0808_0000_0000_00A8, &[(0, 0.5)]);
    }

    #[test]
    fn q8_0_hand_case() {
        let mut blk = [0u8; 34];
        blk[1] = 0x3C; // d = 1.0
        blk[2] = 1;
        blk[3] = 0xFF;
        blk[4] = 2;
        let mut dst = [0f32; 32];
        dequantize_row(QuantType::Q8_0, &blk, &mut dst).unwrap();
        assert_eq!((dst[0], dst[1], dst[2]), (1.0, -1.0, 2.0));
    }

    #[test]
    fn gemm_f32_and_bf16_smoke() {
        let w = [1.0f32, 2.0, 3.0, 4.0];
        let wf: Vec<u8> = w.iter().flat_map(|&f| f.to_le_bytes()).collect();
        let wb: Vec<u8> = w
            .iter()
            .flat_map(|&f| f32_to_bf16_bits(f).to_le_bytes())
            .collect();
        let x = [0.5f32, 0.5, 0.5, 0.5];
        let mut y = [0.0f32; 1];
        gemm_cpu(QuantType::F32, &wf, 1, 4, &x, 1, &mut y).unwrap();
        assert!((y[0] - 5.0).abs() < 1e-6);
        gemm_cpu(QuantType::BF16, &wb, 1, 4, &x, 1, &mut y).unwrap();
        assert!((y[0] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn gemm_m2_layout() {
        // W = identity-ish rows: y[m, r] uses x[m] only.
        let w: Vec<u8> = vec![1.0f32, 0.0, 0.0, 1.0]
            .into_iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let x = [1.0f32, 2.0, 10.0, 20.0]; // m=2, n_cols=2
        let mut y = [0.0f32; 4];
        gemm_cpu(QuantType::F32, &w, 2, 2, &x, 2, &mut y).unwrap();
        assert_eq!(y, [1.0, 2.0, 10.0, 20.0]);
    }

    #[test]
    fn quantize_q8k_zero_and_basic() {
        let mut out = [Q8KBlock::default()];
        quantize_row_q8_k(&[0.0; 256], &mut out).unwrap();
        assert_eq!(out[0].d, 0.0);
        let mut x2 = [0.0f32; 256];
        x2[0] = 1.0;
        x2[1] = -1.0;
        quantize_row_q8_k(&x2, &mut out).unwrap();
        assert_eq!(out[0].qs[0], -127);
        assert_eq!(out[0].qs[1], 127);
    }

    #[test]
    fn nearest_int_magic_semantics() {
        assert_eq!(nearest_int(0.5), 0); // tie -> even
        assert_eq!(nearest_int(1.5), 2);
        assert_eq!(nearest_int(-1.5), -2);
        assert_eq!(nearest_int(127.0), 127);
    }
}
