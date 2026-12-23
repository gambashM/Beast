//! N1 acceptance gate: BIT-EXACT dequant + fp16 conversion against goldens
//! captured from the FROZEN oracle's ggml (beast-m5 @ 9083e4348, build-m5).
//!
//! Goldens: crates/beast-native/tests/golden/*.bin, produced by
//! tools/n1-quant-golden (links the frozen ggml-base import lib, read-only;
//! 64 deterministic random blocks per format, fixed seeds — see main.cpp).
//!
//! File formats (LE):
//!   <fmt>.bin: 'BNQ1' | u32 gguf_type | u32 n_blocks | u32 block_bytes |
//!              u32 out_elems | n_blocks*block_bytes | n_blocks*out_elems*u32
//!   fp16_to_f32.bin: 'BNQH' | u32 65536 | u16 patterns | u32 f32 bits
//!   fp32_to_fp16.bin: 'BNQF' | u32 n | u32 input bits | u16 F16C outputs
//!   fp16_crosscheck.bin: 'BNQX' | u32 n_h2f | entries | u32 n_f2h | entries
//!
//! Comparisons are raw f32/u16 BIT PATTERNS (NaN/Inf payloads included).

use beast_native::quant::{dequantize_row, f32_to_fp16, fp16_to_f32, QuantType};

fn golden_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

struct QuantGolden {
    gguf_type: i64,
    blocks: Vec<u8>,
    block_bytes: usize,
    out_elems: usize,
    expected_bits: Vec<u32>,
}

fn load_quant_golden(name: &str) -> QuantGolden {
    let path = golden_dir().join(name);
    let data = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(data.len() > 20, "{name}: truncated");
    assert_eq!(
        u32::from_le_bytes(data[0..4].try_into().unwrap()),
        0x314E5142,
        "{name}: magic"
    );
    let gguf_type = i64::from(u32::from_le_bytes(data[4..8].try_into().unwrap()));
    let n_blocks = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let block_bytes = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let out_elems = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
    let blocks_end = 20 + n_blocks * block_bytes;
    assert!(
        data.len() >= blocks_end + n_blocks * out_elems * 4,
        "{name}: truncated"
    );
    let mut expected_bits = Vec::with_capacity(n_blocks * out_elems);
    for i in 0..n_blocks * out_elems {
        let off = blocks_end + i * 4;
        expected_bits.push(u32::from_le_bytes(data[off..off + 4].try_into().unwrap()));
    }
    QuantGolden {
        gguf_type,
        blocks: data[20..blocks_end].to_vec(),
        block_bytes,
        out_elems,
        expected_bits,
    }
}

#[test]
fn dequant_goldens_bit_exact() {
    // One test per format so a failure names the format. Each runs the FULL
    // golden (64 blocks) through dequantize_row in one call and compares
    // every output element as a raw f32 bit pattern.
    let cases: &[(&str, &str)] = &[
        ("q8_0.bin", "Q8_0"),
        ("q2_k.bin", "Q2_K"),
        ("q5_k.bin", "Q5_K"),
        ("q6_k.bin", "Q6_K"),
        ("iq2_xxs.bin", "IQ2_XXS"),
        ("iq2_xs.bin", "IQ2_XS"),
        ("iq2_s.bin", "IQ2_S"),
        ("iq3_xxs.bin", "IQ3_XXS"),
        ("iq1_s.bin", "IQ1_S"),
    ];
    for (fname, tname) in cases {
        let g = load_quant_golden(fname);
        let qt = QuantType::from_gguf_index(g.gguf_type)
            .unwrap_or_else(|| panic!("{tname}: unsupported gguf type {}", g.gguf_type));
        assert_eq!(qt.name(), *tname, "{fname}: type name mismatch");
        assert_eq!(
            qt.block_bytes(),
            g.block_bytes,
            "{tname}: block_bytes vs golden"
        );
        assert_eq!(
            qt.block_elems(),
            g.out_elems,
            "{tname}: block_elems vs golden"
        );

        let mut dst = vec![0.0f32; g.blocks.len() / g.block_bytes * g.out_elems];
        dequantize_row(qt, &g.blocks, &mut dst).unwrap_or_else(|e| panic!("{tname}: {e}"));
        assert_eq!(dst.len(), g.expected_bits.len(), "{tname}: output length");

        let mut first_bad: Option<usize> = None;
        for (i, (&got, &want)) in dst.iter().zip(g.expected_bits.iter()).enumerate() {
            if got.to_bits() != want {
                first_bad = Some(i);
                break;
            }
        }
        match first_bad {
            None => {
                eprintln!("[PASS] {tname}: {} blocks x {} elems bit-exact", g.blocks.len() / g.block_bytes, g.out_elems);
            }
            Some(i) => panic!(
                "{tname}: MISMATCH at element {i} (block {}, elem {}): got {:#010x} ({}) want {:#010x} ({})",
                i / g.out_elems, i % g.out_elems,
                dst[i].to_bits(), dst[i], g.expected_bits[i],
                f32::from_bits(g.expected_bits[i])
            ),
        }
    }
}

#[test]
fn fp16_to_f32_golden_all_patterns() {
    let path = golden_dir().join("fp16_to_f32.bin");
    let data = std::fs::read(&path).expect("fp16_to_f32.bin");
    assert_eq!(
        u32::from_le_bytes(data[0..4].try_into().unwrap()),
        0x48514E42
    );
    let n = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    assert_eq!(n, 65536);
    assert!(data.len() >= 8 + n * 2 + n * 4);
    let mut bad: Option<(u16, u32, u32)> = None;
    for h in 0..n as u16 {
        let got = fp16_to_f32(h);
        let off = 8 + h as usize * 2;
        let want_bits = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        if got.to_bits() != want_bits {
            bad = Some((h, got.to_bits(), want_bits));
            break;
        }
    }
    match bad {
        None => eprintln!("[PASS] fp16_to_f32: all 65536 patterns bit-exact"),
        Some((h, g, w)) => panic!("fp16_to_f32 mismatch at {h:#06x}: got {g:#010x} want {w:#010x}"),
    }
}

#[test]
fn fp32_to_fp16_golden_f16c() {
    // Golden outputs are F16C (_cvtss_sh) — the frozen x86 DLL's converter.
    let path = golden_dir().join("fp32_to_fp16.bin");
    let data = std::fs::read(&path).expect("fp32_to_fp16.bin");
    assert_eq!(
        u32::from_le_bytes(data[0..4].try_into().unwrap()),
        0x46514E42
    );
    let n = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    assert!(data.len() >= 8 + n * 4 + n * 2);
    let mut bad: Option<(u32, u16, u16)> = None;
    for i in 0..n {
        let in_bits = u32::from_le_bytes(data[8 + i * 4..12 + i * 4].try_into().unwrap());
        let want = u16::from_le_bytes(
            data[8 + n * 4 + i * 2..10 + n * 4 + i * 2]
                .try_into()
                .unwrap(),
        );
        let f = f32::from_bits(in_bits);
        let got = f32_to_fp16(f);
        if got != want {
            bad = Some((in_bits, got, want));
            break;
        }
    }
    match bad {
        None => eprintln!(
            "[PASS] fp32_to_fp16: {n} samples (PRNG + edges, NaN included) bit-exact vs F16C"
        ),
        Some((b, g, w)) => {
            panic!("fp32_to_fp16 mismatch at input {b:#010x}: got {g:#06x} want {w:#06x}")
        }
    }
}

#[test]
fn fp16_crosscheck_diagnostic() {
    // Diagnostic (not a gate): magic-vs-F16C mismatch census. Expected on
    // capture: h2f == 0; f2h entries are NaN-only (magic canonicalizes,
    // F16C keeps payload). If a NON-NaN f2h entry ever appears, the
    // non-NaN path assumption is broken and fp16.rs needs rework.
    let path = golden_dir().join("fp16_crosscheck.bin");
    let data = std::fs::read(&path).expect("fp16_crosscheck.bin");
    assert_eq!(
        u32::from_le_bytes(data[0..4].try_into().unwrap()),
        0x58514E42
    );
    let n_h2f = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    assert_eq!(n_h2f, 0, "fp16->f32 magic-vs-F16C mismatches must be 0");
    let off = 8 + n_h2f * 10;
    let n_f2h = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
    let mut non_nan = 0;
    for i in 0..n_f2h {
        let b = u32::from_le_bytes(data[off + 4 + i * 8..off + 8 + i * 8].try_into().unwrap());
        if (b & 0x7fff_ffff) <= 0x7f80_0000 {
            non_nan += 1;
        }
    }
    assert_eq!(
        non_nan, 0,
        "non-NaN fp32->fp16 magic-vs-F16C mismatches: {non_nan}"
    );
    eprintln!("[PASS] fp16_crosscheck: h2f=0, f2h={n_f2h} (all NaN-payload-only, documented)");
}
