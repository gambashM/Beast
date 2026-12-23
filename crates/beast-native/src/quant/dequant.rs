//! Scalar reference dequantizers for every quant type present in
//! DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS (N1: correctness first — NO SIMD).
//!
//! The block/offset loops below deliberately mirror the ggml-quants.c
//! reference ONE-FOR-ONE (same iteration shape, same pointer advances) so
//! the parity audit is a line-by-line diff; clippy's as_chunks/iterator
//! suggestions are stylistic here and would obscure that mapping. Kept
//! deliberate — see the N1 parity contract (PLAN.md).
#![allow(clippy::chunks_exact_to_as_chunks, clippy::needless_range_loop)]
//!
//! Ported line-by-line from the frozen oracle's ggml (beast-m5 @ 9083e4348):
//!   ggml/src/ggml-quants.c:
//!     dequantize_row_q8_0      (line 556)
//!     dequantize_row_q2_K      (line 970)
//!     dequantize_row_q5_K      (line 1741)  + get_scale_min_k4 (line 889)
//!     dequantize_row_q6_K      (line 1949)
//!     dequantize_row_iq2_xxs   (line 2603)
//!     dequantize_row_iq2_xs    (line 2631)
//!     dequantize_row_iq2_s     (line 2658)
//!     dequantize_row_iq3_xxs   (line 2690)
//!     dequantize_row_iq1_s     (line 2765)
//! Block layouts: ggml/src/ggml-common.h:274-466 (static_assert-verified).
//!
//! Bit-exactness contract: `cargo test` verifies every function against goldens
//! captured from the frozen ggml-base.dll (tools/n1-quant-golden), INCLUDING
//! NaN/Inf payloads (compared as raw f32 bit patterns). Float operation order
//! mirrors the C sources exactly (left-associativity preserved; each
//! expression is a single IEEE op — no FMA contraction).

use super::fp16::fp16_to_f32;
use super::tables_gen::{
    IQ1_S_GRID, IQ2_S_GRID, IQ2_XS_GRID, IQ2_XXS_GRID, IQ3_XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS,
};
use super::QuantType;
use thiserror::Error;

/// IQ1S_DELTA (ggml-common.h:1168).
const IQ1S_DELTA: f32 = 0.125;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum QuantError {
    #[error("{q}: src length {src} is not a whole number of {bytes}-byte blocks")]
    BadSrcLen {
        q: &'static str,
        src: usize,
        bytes: usize,
    },
    #[error("{q}: dst length {dst} != {need} expected elements")]
    BadDstLen {
        q: &'static str,
        dst: usize,
        need: usize,
    },
    #[error("unsupported quant type index {0}")]
    UnsupportedType(i64),
}

/// Dequantize one row of `n_blocks` blocks into `dst` (f32).
///
/// `src.len()` must be `n_blocks * qt.block_bytes()`;
/// `dst.len()` must be `n_blocks * qt.block_elems()`.
pub fn dequantize_row(qt: QuantType, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    let bb = qt.block_bytes();
    let be = qt.block_elems();
    if !src.len().is_multiple_of(bb) {
        return Err(QuantError::BadSrcLen {
            q: qt.name(),
            src: src.len(),
            bytes: bb,
        });
    }
    let n_blocks = src.len() / bb;
    if dst.len() != n_blocks * be {
        return Err(QuantError::BadDstLen {
            q: qt.name(),
            dst: dst.len(),
            need: n_blocks * be,
        });
    }
    match qt {
        QuantType::F32 => {
            let (chunks, _rest) = src.as_chunks::<4>();
            for (i, chunk) in chunks.iter().enumerate() {
                dst[i] = f32::from_bits(u32::from_le_bytes(*chunk));
            }
        }
        QuantType::BF16 => {
            let (chunks, _rest) = src.as_chunks::<2>();
            for (i, chunk) in chunks.iter().enumerate() {
                let v = u16::from_le_bytes(*chunk) as u32;
                dst[i] = f32::from_bits(v << 16);
            }
        }
        QuantType::Q8_0 => q8_0(src, dst),
        QuantType::Q2_K => q2_k(src, dst),
        QuantType::Q5_K => q5_k(src, dst),
        QuantType::Q6_K => q6_k(src, dst),
        QuantType::IQ2_XXS => iq2_xxs(src, dst),
        QuantType::IQ2_XS => iq2_xs(src, dst),
        QuantType::IQ2_S => iq2_s(src, dst),
        QuantType::IQ3_XXS => iq3_xxs(src, dst),
        QuantType::IQ1_S => iq1_s(src, dst),
    }
    Ok(())
}

fn half(src: &[u8], off: usize) -> f32 {
    fp16_to_f32(u16::from_le_bytes([src[off], src[off + 1]]))
}

fn u16le(src: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([src[off], src[off + 1]])
}

fn u32le(src: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

/// ggml-quants.c:556 — y[i*32+j] = qs[j] * d  (block: d half @0, qs i8[32] @2)
fn q8_0(src: &[u8], dst: &mut [f32]) {
    for (i, blk) in src.chunks_exact(34).enumerate() {
        let d = half(blk, 0);
        let o = i * 32;
        for j in 0..32 {
            dst[o + j] = blk[2 + j] as i8 as f32 * d;
        }
    }
}

/// ggml-quants.c:970 — block (84 B): scales u8[16] @0, qs u8[64] @16, d @80, dmin @82.
fn q2_k(src: &[u8], dst: &mut [f32]) {
    let mut o = 0usize;
    for blk in src.chunks_exact(84) {
        let d = half(blk, 80);
        let dmin = half(blk, 82);
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let mut is = 0usize;
        // two passes of 128 elements (q advances 32 bytes per pass)
        for pass in 0..2usize {
            let q = &qs[pass * 32..];
            let mut shift = 0u32;
            for _j in 0..4 {
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for l in 0..16 {
                    dst[o] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                    o += 1;
                }
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for l in 0..16 {
                    dst[o] = dl * ((q[16 + l] >> shift) & 3) as f32 - ml;
                    o += 1;
                }
                shift += 2;
            }
        }
    }
}

/// get_scale_min_k4 (ggml-quants.c:889-896).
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

/// ggml-quants.c:1741 — block (176 B): d @0, dmin @2, scales[12] @4, qh[32] @16, qs[128] @48.
fn q5_k(src: &[u8], dst: &mut [f32]) {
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
        // C advances ql by 32 per j iteration (4 iterations over qs[128])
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

/// ggml-quants.c:1949 — block (210 B): ql[128] @0, qh[64] @128, scales i8[16] @192, d @208.
fn q6_k(src: &[u8], dst: &mut [f32]) {
    let mut o = 0usize;
    for blk in src.chunks_exact(210) {
        let d = half(blk, 208);
        let mut ql = &blk[0..128];
        let mut qh = &blk[128..192];
        let mut sc = &blk[192..208];
        // two chunks of 128 elements
        for _n in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                // C source: ((qh[l] >> 0) & 3) << 4 — the >> 0 is a no-op,
                // dropped (clippy identity_op); parens preserved otherwise.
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

/// Grid byte j of a packed grid entry (C casts the entry to `const uint8_t*`;
/// x86/arm64 are little-endian, matching to_le_bytes).
#[inline]
fn grid_byte(entry: u64, j: usize) -> u8 {
    (entry >> (8 * j)) as u8
}

#[inline]
fn grid_byte32(entry: u32, j: usize) -> u8 {
    (entry >> (8 * j)) as u8
}

/// ggml-quants.c:2603 — block (66 B): d @0, qs u16[32] @2.
fn iq2_xxs(src: &[u8], dst: &mut [f32]) {
    let mut o = 0usize;
    for blk in src.chunks_exact(66) {
        let d = half(blk, 0);
        let qs = &blk[2..66];
        for ib32 in 0..8 {
            // C: memcpy(aux32, x[i].qs + 4*ib32, 8) — qs is uint16_t*, so the
            // pointer advance is 4*ib32 ELEMENTS = 8*ib32 BYTES.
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

/// ggml-quants.c:2631 — block (74 B): d @0, qs u16[32] @2, scales u8[8] @66.
fn iq2_xs(src: &[u8], dst: &mut [f32]) {
    let mut o = 0usize;
    for blk in src.chunks_exact(74) {
        let d = half(blk, 0);
        let qs = &blk[2..66];
        let scales = &blk[66..74];
        for ib32 in 0..8 {
            let db0 = d * (0.5 + (scales[ib32] & 0xF) as f32) * 0.25;
            let db1 = d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25;
            for l in 0..4 {
                let v = u16le(qs, 2 * (4 * ib32 + l));
                let grid = IQ2_XS_GRID[(v & 511) as usize];
                let signs = KSIGNS_IQ2XS[(v >> 9) as usize];
                let db = if l < 2 { db0 } else { db1 }; // db[l/2]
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
    let mut o = 0usize;
    for blk in src.chunks_exact(82) {
        let d = half(blk, 0);
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        for ib32 in 0..8 {
            let db0 = d * (0.5 + (scales[ib32] & 0xF) as f32) * 0.25;
            let db1 = d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25;
            // signs = qs + QK_K/8, advancing 4 per ib32
            let signs = &qs[32..];
            for l in 0..4 {
                // C: (qh[ib32] << (8-2*l)) & 0x300 — C promotes u8 to int
                // before shifting; widen in Rust to avoid debug-mode overflow.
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
    let mut o = 0usize;
    for blk in src.chunks_exact(98) {
        let d = half(blk, 0);
        let qs = &blk[2..98];
        let ss = &qs[64..96]; // scales_and_signs: 32 bytes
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

/// ggml-quants.c:2765 — block (50 B): d @0, qs u8[32] @2, qh u16[8] @34.
fn iq1_s(src: &[u8], dst: &mut [f32]) {
    let mut o = 0usize;
    for blk in src.chunks_exact(50) {
        let d = half(blk, 0);
        let qs = &blk[2..34];
        let qh = &blk[34..50];
        for ib in 0..8 {
            let qhv = u16le(qh, 2 * ib);
            let dl = d * (2 * ((qhv >> 12) & 7) + 1) as f32;
            let delta = if qhv & 0x8000 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            for l in 0..4 {
                let gidx = qs[4 * ib + l] as usize | ((((qhv >> (3 * l)) & 7) << 8) as usize);
                let grid = IQ1_S_GRID[gidx];
                let gb = grid.to_le_bytes(); // 8 int8 values
                for j in 0..8 {
                    dst[o + j] = dl * (gb[j] as i8 as f32 + delta);
                }
                o += 8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Hand-computed micro-cases (independent of the goldens) to catch
    // structural porting errors before golden comparison.

    #[test]
    fn q8_0_hand_case() {
        // block: d = 1.0 (0x3C00), qs = [1, -1, 2, ...]
        let mut blk = [0u8; 34];
        blk[0] = 0x00;
        blk[1] = 0x3C; // d = 1.0
        blk[2] = 1; // qs[0] = 1
        blk[3] = 0xFF; // qs[1] = -1
        blk[4] = 2; // qs[2] = 2
        let mut dst = [0f32; 32];
        q8_0(&blk, &mut dst);
        assert_eq!(dst[0], 1.0);
        assert_eq!(dst[1], -1.0);
        assert_eq!(dst[2], 2.0);
        assert_eq!(dst[31], 0.0);
    }

    #[test]
    fn iq1_s_grid_delta_case() {
        // d = 1.0; qh = 0 -> dl = 1*(2*0+1) = 1, delta = +0.125
        // grid entry 0 = iq1s_grid[0]: value bytes -> check y = 1*(g+0.125)
        let mut blk = [0u8; 50];
        blk[0] = 0x00;
        blk[1] = 0x3C; // d = 1.0
                       // qh all zero -> qhv = 0: dl = 1, delta = +0.125
                       // qs = 0 -> gidx 0 -> grid bytes of IQ1_S_GRID[0]
        let gb = IQ1_S_GRID[0].to_le_bytes();
        let mut dst = [0f32; 256];
        iq1_s(&blk, &mut dst);
        for j in 0..8 {
            assert_eq!(dst[j], 1.0 * (gb[j] as i8 as f32 + 0.125), "j={j}");
        }
        // qh bit 15 set -> delta = -0.125; bits 12-14 = 3 -> dl = 1*(2*3+1) = 7
        // qhv is u16 LE at blk[34..36]: 0xB000 = bit15 | (3 << 12)
        blk[34] = 0x00;
        blk[35] = 0xB0; // 0xB000: bit15=1, (0xB000>>12)&7 = 3
        let mut dst2 = [0f32; 256];
        iq1_s(&blk, &mut dst2);
        for j in 0..8 {
            assert_eq!(dst2[j], 7.0 * (gb[j] as i8 as f32 - 0.125), "j={j}");
        }
    }

    #[test]
    fn get_scale_min_k4_cases() {
        // j < 4 branch
        let q = [0xA5u8; 12];
        let (d, m) = get_scale_min_k4(0, &q);
        assert_eq!(d, 0xA5 & 63);
        assert_eq!(m, 0xA5 & 63);
        // j >= 4 branch with mixed nibbles
        let q2 = [
            0x00u8, 0x00, 0x00, 0x00, 0x3C, 0xC3, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        // j=4: d = (q[8] & 0xF) | ((q[0] >> 6) << 4) = 0 | 0 = 0
        //      m = (q[8] >> 4) | ((q[4] >> 6) << 4) = 0 | (0x3C>>6=0) = 0
        let (d, m) = get_scale_min_k4(4, &q2);
        assert_eq!((d, m), (0, 0));
        let q3 = [
            0xC0u8, 0x00, 0x00, 0x00, 0xF0, 0x00, 0x00, 0x00, 0x0F, 0x00, 0x00, 0x00,
        ];
        // j=4: d = (q[8]&0xF)=0xF | ((q[0]>>6)<<4) = (0xC0>>6=3)<<4 = 0x30 -> 0x3F
        //      m = (q[8]>>4)=0 | ((q[4]>>6)<<4) = (0xF0>>6=3)<<4 = 0x30 -> 0x30
        let (d, m) = get_scale_min_k4(4, &q3);
        assert_eq!(d, 0x3F);
        assert_eq!(m, 0x30);
    }

    #[test]
    fn length_checks() {
        let mut dst = [0f32; 256];
        assert!(matches!(
            dequantize_row(QuantType::IQ2_XXS, &[0u8; 10], &mut dst),
            Err(QuantError::BadSrcLen { .. })
        ));
        assert!(matches!(
            dequantize_row(QuantType::IQ2_XXS, &[0u8; 66], &mut dst[..32]),
            Err(QuantError::BadDstLen { .. })
        ));
    }
}
