//! N1 acceptance gate: BIT-EXACT activation quantizers against goldens captured
//! from the FROZEN oracle's generic scalar reference quantizers
//! (`quantize_row_q8_K_ref` / `quantize_row_q8_0_ref`, GGML_API exports of
//! beast-m5 @ 9083e4348 build-m5's ggml-base.dll; see tools/n1-quant-golden).
//!
//! Why this gate exists (2026-12-21): the dot-kernel pins in quant/matmul.rs
//! are SELF-CONSISTENT on activations — they quantize with the crate's OWN
//! `quantize_row_q8_k` on both sides — so a quantizer bug is invisible to them.
//! With this gate (quantizer == C++ bit-exact) plus the kernel pins
//! (kernel == dequant-identity) the full chain closes:
//! kernel(w, quant(x)) == C++ dot(w, x) up to accumulation order only.
//! `vec_dot_*` itself is NOT exported from ggml-base.dll (no GGML_API dot
//! exports in ggml-quants.h), hence the transitive closure.
//!
//! File formats (LE), see tools/n1-quant-golden/main.cpp:
//!   q8_k_quant.bin: 'BNQK' | u32 sizeof(block_q8_K)=292 | u32 n_vecs |
//!                   u32 k_per_vec | n_vecs*k f32 input bits |
//!                   n_vecs*(k/256) * 292 raw struct bytes
//!   q8_0_quant.bin: 'BNQ0' | u32 sizeof(block_q8_0)=34 | u32 n_vecs |
//!                   u32 k_per_vec | n_vecs*k f32 input bits |
//!                   n_vecs*(k/32) * 34 raw struct bytes
//!
//! Comparisons are raw BIT PATTERNS (d included; q8_0's d is fp16 bits).

use beast_native::quant::{quantize_row_q8_0, quantize_row_q8_k, Q8KBlock, Q8_0Block};

fn golden_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

struct QuantIn {
    /// f32 input bits, n_vecs*k
    inputs: Vec<u32>,
    /// raw expected block structs
    blocks: Vec<u8>,
    n_vecs: usize,
    k: usize,
    block_bytes: usize,
}

fn load_quant_golden(name: &str, magic: u32) -> QuantIn {
    let path = golden_dir().join(name);
    let data = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(data.len() > 20, "{name}: truncated");
    assert_eq!(
        u32::from_le_bytes(data[0..4].try_into().unwrap()),
        magic,
        "{name}: magic"
    );
    let block_bytes = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let n_vecs = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let k = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let inputs_end = 16 + n_vecs * k * 4;
    assert!(
        data.len() > inputs_end,
        "{name}: truncated (no block bytes)"
    );
    let mut inputs = Vec::with_capacity(n_vecs * k);
    for i in 0..n_vecs * k {
        let off = 16 + i * 4;
        inputs.push(u32::from_le_bytes(data[off..off + 4].try_into().unwrap()));
    }
    let blocks = data[inputs_end..].to_vec();
    assert!(!blocks.is_empty(), "{name}: no block bytes");
    QuantIn {
        inputs,
        blocks,
        n_vecs,
        k,
        block_bytes,
    }
}

#[test]
fn quantize_row_q8_k_golden_bit_exact() {
    let g = load_quant_golden("q8_k_quant.bin", 0x4B514E42); // 'BNQK'
    assert_eq!(
        g.block_bytes,
        std::mem::size_of::<Q8KBlock>(),
        "Q8KBlock layout vs golden struct size"
    );
    assert_eq!(g.block_bytes, 292);
    let blocks_per_vec = g.k / 256;

    for vi in 0..g.n_vecs {
        let x: Vec<f32> = g.inputs[vi * g.k..(vi + 1) * g.k]
            .iter()
            .map(|&b| f32::from_bits(b))
            .collect();
        let mut got = vec![
            Q8KBlock {
                d: 0.0,
                qs: [0; 256],
                bsums: [0; 16]
            };
            blocks_per_vec
        ];
        quantize_row_q8_k(&x, &mut got).unwrap_or_else(|e| panic!("vec {vi}: {e}"));

        for (bi, blk) in got.iter().enumerate() {
            let off = (vi * blocks_per_vec + bi) * g.block_bytes;
            let wb = &g.blocks[off..off + g.block_bytes];
            // expected: f32 d | i8 qs[256] | i16 bsums[16]
            let want_d = f32::from_bits(u32::from_le_bytes(wb[0..4].try_into().unwrap()));
            let want_qs: Vec<i8> = wb[4..260].iter().map(|&b| b as i8).collect();
            let want_bsums: Vec<i16> = wb[260..292]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| i16::from_le_bytes(*c))
                .collect();
            if blk.d.to_bits() != want_d.to_bits() {
                panic!(
                    "q8_K vec {vi} blk {bi}: d got {:#010x} ({}) want {:#010x} ({})",
                    blk.d.to_bits(),
                    blk.d,
                    want_d.to_bits(),
                    want_d
                );
            }
            if blk.qs.iter().copied().ne(want_qs.iter().copied()) {
                let j = blk
                    .qs
                    .iter()
                    .zip(want_qs.iter())
                    .position(|(a, b)| a != b)
                    .unwrap();
                panic!(
                    "q8_K vec {vi} blk {bi}: qs[{j}] got {} want {}",
                    blk.qs[j], want_qs[j]
                );
            }
            assert_eq!(
                blk.bsums.as_slice(),
                want_bsums.as_slice(),
                "q8_K vec {vi} blk {bi}: bsums"
            );
        }
    }
    eprintln!(
        "[PASS] quantize_row_q8_k: {} vecs x k={} ({} blocks) bit-exact vs quantize_row_q8_K_ref",
        g.n_vecs,
        g.k,
        g.n_vecs * blocks_per_vec
    );
}

#[test]
fn quantize_row_q8_0_golden_bit_exact() {
    let g = load_quant_golden("q8_0_quant.bin", 0x30514E42); // 'BNQ0'
    assert_eq!(
        g.block_bytes,
        std::mem::size_of::<Q8_0Block>(),
        "Q8_0Block layout vs golden struct size"
    );
    assert_eq!(g.block_bytes, 34);
    let blocks_per_vec = g.k / 32;

    for vi in 0..g.n_vecs {
        let x: Vec<f32> = g.inputs[vi * g.k..(vi + 1) * g.k]
            .iter()
            .map(|&b| f32::from_bits(b))
            .collect();
        let mut got = vec![Q8_0Block { d: 0, qs: [0; 32] }; blocks_per_vec];
        quantize_row_q8_0(&x, &mut got).unwrap_or_else(|e| panic!("vec {vi}: {e}"));

        for (bi, blk) in got.iter().enumerate() {
            let off = (vi * blocks_per_vec + bi) * g.block_bytes;
            let wb = &g.blocks[off..off + g.block_bytes];
            // expected: fp16 d | i8 qs[32]
            let want_d = u16::from_le_bytes([wb[0], wb[1]]);
            let want_qs: Vec<i8> = wb[2..34].iter().map(|&b| b as i8).collect();
            if blk.d != want_d {
                panic!(
                    "q8_0 vec {vi} blk {bi}: d got {:#06x} want {:#06x}",
                    blk.d, want_d
                );
            }
            if blk.qs.iter().copied().ne(want_qs.iter().copied()) {
                let j = blk
                    .qs
                    .iter()
                    .zip(want_qs.iter())
                    .position(|(a, b)| a != b)
                    .unwrap();
                panic!(
                    "q8_0 vec {vi} blk {bi}: qs[{j}] got {} want {}",
                    blk.qs[j], want_qs[j]
                );
            }
        }
    }
    eprintln!(
        "[PASS] quantize_row_q8_0: {} vecs x k={} ({} blocks) bit-exact vs quantize_row_q8_0_ref",
        g.n_vecs,
        g.k,
        g.n_vecs * blocks_per_vec
    );
}
