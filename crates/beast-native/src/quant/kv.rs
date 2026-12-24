//! N3-3 Step 1: compressed KV storage — FP8 E4M3 and RoPE-protected
//! FP4 E2M1, with FUSED dequantization inside the attention score/value
//! kernels (no full dequantized KV buffer is ever materialized).
//!
//! ============ LAYOUT ============
//! A stored row is a concatenation of SEGMENTS. Every segment is one
//! contiguous vector whose LAST `n_rot` channels are the RoPE window
//! (`rope_apply` at offset `len - n_rot`: attention.rs:332-339, 1038, 1110,
//! 1614-1615; `rope.rs:127-140` rotates exactly that window and leaves the
//! prefix untouched). Real-model segments: window K row = one segment,
//! dim = n_embd_head (512), rope tail 64; comp row = [comp_latent 512,
//! rope tail 64] + [index_key 128, rope tail 64] (attention.rs:36-37,
//! 1113-1117). The RoPE tail is stored at higher precision than the
//! payload, so RoPE outliers / phase information never suffer 4-bit loss.
//!
//! FP8 (E4M3, per-SEGMENT scale = per-token-head for window K): every
//! channel (payload + RoPE tail) is one E4M3 byte; one f32 scale
//! `max_abs / 240.0` per segment. 512-d row: 512 + 4 = 516 B vs 1024 B fp16
//! (1.98x). FP8 has a 3-bit mantissa, so one scale per segment is enough
//! (relative error <= 2^-4 per element) and keeps the fused dot a single
//! table lookup + one scale multiply per block.
//!
//! FP4 (E2M1, block-scaled): payload prefix = 2 bits/element, packed two
//! per byte, with one f16 scale per 32-element block (max_abs / 6.0, the
//! E2M1 max). RoPE tail = FP8 E4M3 bytes + one f32 scale (same as the FP8
//! segment encoding). 512-d row: 224 B packed + 14*2 B scales + 64 B tail
//! + 4 B = 356 B (2.88x); 640-d comp row: 424 B (3.02x).
//!
//! Quantization happens ONCE at store time (replacing the fp16
//! `f32_to_fp16 -> fp16_to_f32` round trip at attention.rs:1040, 1116, 1558,
//! 1620). Reads dequantize on the fly inside `dot_segment` /
//! `accumulate_segment` — sequential element order, so a key's dot / a
//! value row's accumulation is bit-identical to the serial f32 reference
//! over the DEQUANTIZED values, for any thread partitioning of keys
//! (`ops::threads::parallel_rows` contract).
//!
//! FP16 remains the default and is NOT routed through this module: the
//! state keeps its f32 (already F16-rounded at store) buffers, so the
//! default path is byte-identical to the pre-N3-3 code.
//!
//! Code tables: encode is nearest-neighbour search over the 256 (E4M3) / 16
//! (E2M1) decode values (ties -> even code index); decode is a table
//! lookup. Pure f32 arithmetic, zero unsafe, no new dependencies.

/// KV storage dtype. `Fp16` is the bit-exact default (guardrail #1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvDtype {
    #[default]
    Fp16,
    Fp8,
    Fp4,
}

impl KvDtype {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Fp8 => "fp8",
            Self::Fp4 => "fp4",
        }
    }

    /// Parse a `--kv-dtype` value (also the `BEAST_NATIVE_KV_DTYPE` env).
    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Some(Self::Fp16),
            "fp8" | "e4m3" => Some(Self::Fp8),
            "fp4" | "e2m1" => Some(Self::Fp4),
            _ => None,
        }
    }
}

/// FP4 payload block size (elements per scale).
pub const FP4_BLOCK: usize = 32;

/// Max finite E4M3 value (exp 14, mantissa 7: 1.875 * 2^7; exp 15 is NaN).
pub const FP8_MAX: f32 = 240.0;
/// Max finite E2M1 value (1.1 * 2^2).
pub const FP4_MAX: f32 = 6.0;

/// E4M3 decode table: code -> value. Sign bit 7; exp bits 6..3 (bias 7);
/// mantissa bits 2..0. Exp 15 & mant 7 = NaN (encoded as +NaN here; never
/// produced by `encode_e4m3`, which clamps into the finite range).
pub fn fp8_e4m3_table() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    for c in 0..256u32 {
        let sign = if c & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (c >> 3) & 0xF;
        let mant = c & 0x7;
        let v = match exp {
            0 => (mant as f32) * 0.125 * 2f32.powi(-6), // subnormal: 0.mmm * 2^-6
            1..=14 => (1.0 + mant as f32 / 8.0) * 2f32.powi(exp as i32 - 7),
            _ => f32::NAN, // exp 15: NaN (mant 7) / reserved
        };
        t[c as usize] = sign * v;
    }
    t
}

/// E2M1 decode table: code -> value. Sign bit 3; exp bits 2..1 (bias 1);
/// mantissa bit 0. Values: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
pub fn fp4_e2m1_table() -> [f32; 16] {
    let mut t = [0.0f32; 16];
    for c in 0..16u32 {
        let sign = if c & 0x8 != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (c >> 1) & 0x3;
        let mant = c & 0x1;
        let v = match exp {
            0 => (mant as f32) * 0.5,             // 0 / 0.5
            1 => (1.0 + mant as f32 * 0.5) * 1.0, // 1 / 1.5
            2 => (1.0 + mant as f32 * 0.5) * 2.0, // 2 / 3
            _ => (1.0 + mant as f32 * 0.5) * 4.0, // 4 / 6
        };
        t[c as usize] = sign * v;
    }
    t
}

/// Nearest code in `table` for `v` (table sorted by value ascending for the
/// positive half handled by sign split; ties -> even code index). NaN -> 0.
fn nearest_code(table: &[f32], v: f32) -> usize {
    if !v.is_finite() {
        return if v.is_nan() {
            0
        } else if v > 0.0 {
            table.len() - 1
        } else {
            0
        };
    }
    // Sign split: search the half with matching sign.
    let (lo, hi) = if v >= 0.0 {
        (0usize, table.len() / 2)
    } else {
        (table.len() / 2, table.len())
    };
    let mut best = lo;
    let mut best_err = (table[lo] - v).abs();
    for (i, &tv) in table.iter().enumerate().take(hi).skip(lo + 1) {
        let e = (tv - v).abs();
        if e < best_err || (e == best_err && i % 2 == 0 && best % 2 != 0) {
            best = i;
            best_err = e;
        }
    }
    best
}

/// Encode one f32 into an E4M3 byte (clamped to the finite range).
pub fn encode_e4m3(v: f32) -> u8 {
    if !v.is_finite() {
        return if v > 0.0 { 0x7E } else { 0xFE }; // max finite magnitude
    }
    nearest_code(&fp8_e4m3_table(), v.clamp(-FP8_MAX, FP8_MAX)) as u8
}

/// Encode one f32 into an E2M1 nibble (0..=15, clamped).
pub fn encode_e2m1(v: f32) -> u8 {
    if !v.is_finite() {
        return if v > 0.0 { 7 } else { 15 };
    }
    nearest_code(&fp4_e2m1_table(), v.clamp(-FP4_MAX, FP4_MAX)) as u8
}

fn scale_for(vals: &[f32], max_code: f32) -> f32 {
    let m = vals.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    if m == 0.0 || !m.is_finite() {
        1.0
    } else {
        m / max_code
    }
}

/// Packed length of one segment (dim `dim`, RoPE tail `n_rot`) under `dt`.
/// Fp16 is not packed (the state keeps f32 buffers); returns the f16 byte
/// length for completeness.
pub fn packed_segment_len(dim: usize, n_rot: usize, dt: KvDtype) -> usize {
    debug_assert!(n_rot <= dim);
    match dt {
        KvDtype::Fp16 => dim * 2,
        KvDtype::Fp8 => dim + 4, // bytes + f32 scale
        KvDtype::Fp4 => {
            let prefix = dim - n_rot;
            prefix.div_ceil(2) + prefix.div_ceil(FP4_BLOCK) * 2 + n_rot + 4
        }
    }
}

/// Encode one segment (prefix payload + RoPE tail of `n_rot` channels).
pub fn encode_segment(vals: &[f32], n_rot: usize, dt: KvDtype, out: &mut Vec<u8>) {
    match dt {
        KvDtype::Fp16 => {
            for &v in vals {
                out.extend_from_slice(&crate::quant::f32_to_fp16(v).to_le_bytes());
            }
        }
        KvDtype::Fp8 => {
            let scale = scale_for(vals, FP8_MAX);
            let inv = if scale > 0.0 { 1.0 / scale } else { 1.0 };
            out.reserve(dim_len(vals) + 4);
            for &v in vals {
                out.push(encode_e4m3(v * inv));
            }
            out.extend_from_slice(&scale.to_le_bytes());
        }
        KvDtype::Fp4 => {
            let prefix = vals.len() - n_rot;
            // payload prefix: 2 bits/elem + f16 scale per FP4_BLOCK
            for b in 0..prefix.div_ceil(FP4_BLOCK) {
                let chunk = &vals[b * FP4_BLOCK..(b * FP4_BLOCK + FP4_BLOCK).min(prefix)];
                let scale = scale_for(chunk, FP4_MAX);
                let inv = if scale > 0.0 { 1.0 / scale } else { 1.0 };
                for pair in (0..chunk.len() / 2).map(|k| &chunk[2 * k..2 * k + 2]) {
                    let lo = encode_e2m1(pair[0] * inv);
                    let hi = encode_e2m1(pair[1] * inv);
                    out.push(lo | (hi << 4));
                }
                if chunk.len() % 2 == 1 {
                    out.push(encode_e2m1(chunk[chunk.len() - 1] * inv));
                }
                out.extend_from_slice(&crate::quant::f32_to_fp16(scale).to_le_bytes());
            }
            // RoPE tail: FP8 E4M3 + f32 scale
            let tail = &vals[prefix..];
            let scale = scale_for(tail, FP8_MAX);
            let inv = if scale > 0.0 { 1.0 / scale } else { 1.0 };
            for &v in tail {
                out.push(encode_e4m3(v * inv));
            }
            out.extend_from_slice(&scale.to_le_bytes());
        }
    }
}

fn dim_len(vals: &[f32]) -> usize {
    vals.len()
}

/// Encode a row as concatenated segment encodings. `segments` are
/// `(start, dim)` ranges into `row`; each segment's RoPE tail is `n_rot`.
pub fn encode_row(row: &[f32], segments: &[(usize, usize)], n_rot: usize, dt: KvDtype) -> Vec<u8> {
    let mut out = Vec::with_capacity(packed_row_len(segments, n_rot, dt));
    for &(s, d) in segments {
        encode_segment(&row[s..s + d], n_rot, dt, &mut out);
    }
    out
}

/// Packed length of a row = sum of its segment lengths.
pub fn packed_row_len(segments: &[(usize, usize)], n_rot: usize, dt: KvDtype) -> usize {
    segments
        .iter()
        .map(|&(_, d)| packed_segment_len(d, n_rot, dt))
        .sum()
}

/// Dequantize one packed segment into `out` (must be `dim` long).
pub fn decode_segment(bytes: &[u8], dim: usize, n_rot: usize, dt: KvDtype, out: &mut [f32]) {
    assert_eq!(out.len(), dim);
    match dt {
        KvDtype::Fp16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o =
                    crate::quant::fp16_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]));
            }
        }
        KvDtype::Fp8 => {
            let scale =
                f32::from_le_bytes([bytes[dim], bytes[dim + 1], bytes[dim + 2], bytes[dim + 3]]);
            let table = fp8_e4m3_table();
            for (o, v) in out.iter_mut().enumerate() {
                *v = table[bytes[o] as usize] * scale;
            }
        }
        KvDtype::Fp4 => {
            let prefix = dim - n_rot;
            let mut pos = 0usize;
            for b in 0..prefix.div_ceil(FP4_BLOCK) {
                let chunk_len = FP4_BLOCK.min(prefix - b * FP4_BLOCK);
                let npack = chunk_len.div_ceil(2);
                let sbase = pos + npack;
                let scale =
                    crate::quant::fp16_to_f32(u16::from_le_bytes([bytes[sbase], bytes[sbase + 1]]));
                let table = fp4_e2m1_table();
                for k in 0..chunk_len {
                    let byte = bytes[pos + k / 2];
                    let code = if k % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    out[b * FP4_BLOCK + k] = table[code as usize] * scale;
                }
                pos += npack + 2;
            }
            let tail = &bytes[pos..pos + n_rot];
            let scale = f32::from_le_bytes([
                bytes[pos + n_rot],
                bytes[pos + n_rot + 1],
                bytes[pos + n_rot + 2],
                bytes[pos + n_rot + 3],
            ]);
            let table = fp8_e4m3_table();
            for (o, v) in out[prefix..].iter_mut().enumerate() {
                *v = table[tail[o] as usize] * scale;
            }
        }
    }
}

/// Fused score: `sum_i q[i] * dequant(bytes)[i]` over one packed segment.
/// Sequential accumulation in element order — identical reduction order to
/// the f32 reference over the dequantized row.
pub fn dot_segment(q: &[f32], bytes: &[u8], dim: usize, n_rot: usize, dt: KvDtype) -> f32 {
    assert_eq!(q.len(), dim);
    let mut acc = 0.0f32;
    match dt {
        KvDtype::Fp16 => {
            for (o, &qv) in q.iter().enumerate() {
                acc +=
                    crate::quant::fp16_to_f32(u16::from_le_bytes([bytes[2 * o], bytes[2 * o + 1]]))
                        * qv;
            }
        }
        KvDtype::Fp8 => {
            let scale =
                f32::from_le_bytes([bytes[dim], bytes[dim + 1], bytes[dim + 2], bytes[dim + 3]]);
            let table = fp8_e4m3_table();
            for (o, &qv) in q.iter().enumerate() {
                acc += table[bytes[o] as usize] * scale * qv;
            }
        }
        KvDtype::Fp4 => {
            let prefix = dim - n_rot;
            let mut pos = 0usize;
            for b in 0..prefix.div_ceil(FP4_BLOCK) {
                let chunk_len = FP4_BLOCK.min(prefix - b * FP4_BLOCK);
                let npack = chunk_len.div_ceil(2);
                let sbase = pos + npack;
                let scale =
                    crate::quant::fp16_to_f32(u16::from_le_bytes([bytes[sbase], bytes[sbase + 1]]));
                let table = fp4_e2m1_table();
                for k in 0..chunk_len {
                    let byte = bytes[pos + k / 2];
                    let code = if k % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    acc += table[code as usize] * scale * q[b * FP4_BLOCK + k];
                }
                pos += npack + 2;
            }
            let tail = &bytes[pos..pos + n_rot];
            let scale = f32::from_le_bytes([
                bytes[pos + n_rot],
                bytes[pos + n_rot + 1],
                bytes[pos + n_rot + 2],
                bytes[pos + n_rot + 3],
            ]);
            let table = fp8_e4m3_table();
            for (o, &qv) in q[prefix..].iter().enumerate() {
                acc += table[tail[o] as usize] * scale * qv;
            }
        }
    }
    acc
}

/// Fused value accumulation: `out[i] += p * dequant(bytes)[i]` over one
/// packed segment, element order ascending.
pub fn accumulate_segment(
    out: &mut [f32],
    p: f32,
    bytes: &[u8],
    dim: usize,
    n_rot: usize,
    dt: KvDtype,
) {
    assert_eq!(out.len(), dim);
    match dt {
        KvDtype::Fp16 => {
            for (o, oel) in out.iter_mut().enumerate() {
                *oel += p * crate::quant::fp16_to_f32(u16::from_le_bytes([
                    bytes[2 * o],
                    bytes[2 * o + 1],
                ]));
            }
        }
        KvDtype::Fp8 => {
            let scale =
                f32::from_le_bytes([bytes[dim], bytes[dim + 1], bytes[dim + 2], bytes[dim + 3]]);
            let table = fp8_e4m3_table();
            for (o, oel) in out.iter_mut().enumerate() {
                *oel += p * table[bytes[o] as usize] * scale;
            }
        }
        KvDtype::Fp4 => {
            let prefix = dim - n_rot;
            let mut pos = 0usize;
            for b in 0..prefix.div_ceil(FP4_BLOCK) {
                let chunk_len = FP4_BLOCK.min(prefix - b * FP4_BLOCK);
                let npack = chunk_len.div_ceil(2);
                let sbase = pos + npack;
                let scale =
                    crate::quant::fp16_to_f32(u16::from_le_bytes([bytes[sbase], bytes[sbase + 1]]));
                let table = fp4_e2m1_table();
                for k in 0..chunk_len {
                    let byte = bytes[pos + k / 2];
                    let code = if k % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    out[b * FP4_BLOCK + k] += p * table[code as usize] * scale;
                }
                pos += npack + 2;
            }
            let tail = &bytes[pos..pos + n_rot];
            let scale = f32::from_le_bytes([
                bytes[pos + n_rot],
                bytes[pos + n_rot + 1],
                bytes[pos + n_rot + 2],
                bytes[pos + n_rot + 3],
            ]);
            let table = fp8_e4m3_table();
            for (o, oel) in out[prefix..].iter_mut().enumerate() {
                *oel += p * table[tail[o] as usize] * scale;
            }
        }
    }
}

/// Byte offset of segment `idx` within a packed row.
pub fn packed_segment_offset(
    segments: &[(usize, usize)],
    n_rot: usize,
    dt: KvDtype,
    idx: usize,
) -> usize {
    segments[..idx]
        .iter()
        .map(|&(_, d)| packed_segment_len(d, n_rot, dt))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / 8_388_608.0) - 0.5
            })
            .collect()
    }

    #[test]
    fn tables_are_monotone_and_cover_expected_values() {
        let t4 = fp4_e2m1_table();
        let pos: Vec<f32> = t4[..8].to_vec();
        assert_eq!(pos, [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]);
        assert_eq!(t4[8], -0.0);
        assert_eq!(t4[15], -6.0);
        let t8 = fp8_e4m3_table();
        assert_eq!(t8[0x38], 1.0); // exp 7 mant 0
        assert_eq!(t8[0x77], FP8_MAX); // exp 14, mant 7
        assert_eq!(t8[0xB8], -1.0);
        assert!(t8[0x7F].is_nan());
    }

    #[test]
    fn roundtrip_fp8_error_bounded() {
        let row = lcg(512, 42);
        let mut enc = Vec::new();
        encode_segment(&row, 64, KvDtype::Fp8, &mut enc);
        assert_eq!(enc.len(), packed_segment_len(512, 64, KvDtype::Fp8));
        let mut dec = vec![0.0f32; 512];
        decode_segment(&enc, 512, 64, KvDtype::Fp8, &mut dec);
        for (a, b) in row.iter().zip(dec.iter()) {
            assert!((a - b).abs() <= 0.125 * a.abs() + 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn roundtrip_fp4_error_bounded_and_tail_fp8() {
        let row = lcg(512, 7);
        let mut enc = Vec::new();
        encode_segment(&row, 64, KvDtype::Fp4, &mut enc);
        let mut dec = vec![0.0f32; 512];
        decode_segment(&enc, 512, 64, KvDtype::Fp4, &mut dec);
        // tail (RoPE) must be FP8-quality: <= 12.5% relative
        for (a, b) in row[448..].iter().zip(dec[448..].iter()) {
            assert!((a - b).abs() <= 0.125 * a.abs() + 1e-6, "tail {a} vs {b}");
        }
        // payload: E2M1 has only 4 positive magnitudes per block, so the
        // error is <= half a quantization step (0.5 * block_scale, step 1.0
        // in code units between 0 and 0.5, i.e. scale/2) plus f16-scale
        // rounding; values below half the block scale round to 0.
        for b in 0..448 / FP4_BLOCK {
            let chunk = &row[b * FP4_BLOCK..(b + 1) * FP4_BLOCK];
            let scale = chunk.iter().fold(0.0f32, |a, &v| a.max(v.abs())) / FP4_MAX;
            for (a, d) in chunk
                .iter()
                .zip(dec[b * FP4_BLOCK..(b + 1) * FP4_BLOCK].iter())
            {
                assert!(
                    (a - d).abs() <= 0.5 * scale + 0.51 * a.abs() + 1e-6,
                    "payload {a} vs {d} (block scale {scale})"
                );
            }
        }
    }

    #[test]
    fn fused_dot_matches_decode_then_dot() {
        let row = lcg(512, 99);
        for dt in [KvDtype::Fp8, KvDtype::Fp4] {
            let mut enc = Vec::new();
            encode_segment(&row, 64, dt, &mut enc);
            let mut dec = vec![0.0f32; 512];
            decode_segment(&enc, 512, 64, dt, &mut dec);
            let q = lcg(512, 5);
            let fused = dot_segment(&q, &enc, 512, 64, dt);
            let mut refd = 0.0f32;
            for (a, b) in dec.iter().zip(q.iter()) {
                refd += a * b;
            }
            assert_eq!(fused.to_bits(), refd.to_bits(), "{dt:?} dot mismatch");
        }
    }
}
