//! N3-2 Step 1 GATE — standalone bit-exactness verification of the Q8_K
//! activation AVX-512 VNNI/VBMI routed-expert kernel pack
//! (native/kernels-cpu/bn_q8k.c via beast_ffi::expert_gemv_q8k and the
//! beast-native quant::q8k_gemv dispatch) against the scalar ground truth
//! quant::matmul.
//!
//! The design is BIT-EXACT by construction (the pack reproduces matmul.rs's
//! exact int32 block partials + exact outer-block f32 fold order, and reuses
//! quantize_row_q8_k verbatim for the activations), so the gate asserts
//! BIT equality of every output (to_bits), not a tolerance. max_rel is
//! reported per format and must be 0.0.
//!
//! Two parity sources:
//!   1. hermetic synthetic slabs (deterministic LCG seeds; bounded fp16 d so
//!      random bytes cannot decode to inf/NaN) — K=5120 (20 blocks, the real
//!      gate/up geometry), K=1536 (6 blocks) and K=2304 (9 blocks, the real
//!      down geometry);
//!   2. REAL model slabs (opt-in, BEAST_NATIVE_MODEL_DIR): actual expert
//!      matrices sampled from the model shards (read-only) at real
//!      geometries — parity confidence on real bytes.
//!
//! Degrades honestly: when the kernel lib / ISA is unavailable, the dispatch
//! must still return the scalar matmul's bit-exact result (the fallback IS
//! matmul), and the beast-ffi entry point must return Unsupported.
//!
//! Copyright (c) the beast-runtime authors; MIT license (see LICENSES.md).

use beast_ffi::{expert_gemv_q8k, have_q8k_vbmi_vnni, KernelFmt};
use beast_native::quant::{expert_matmul_q8k, f32_to_fp16, matmul, quantize_act_soa, QuantType};

/// Deterministic LCG byte fill (same recipe as the matmul/dequant tests).
fn lcg_fill(buf: &mut [u8], seed: &mut u64) {
    for b in buf.iter_mut() {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *b = (*seed >> 33) as u8;
    }
}

/// Deterministic f32 in [-1, 1).
fn prand(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let x = ((*seed >> 40) as f32) / (1u32 << 24) as f32;
    x * 2.0 - 1.0
}

/// Bound the fp16 d/dmin fields of every block so random bytes cannot decode
/// to inf/NaN and poison the comparison (same idea as matmul.rs
/// half_overrides / step3_kernels.rs bound_scales).
fn bound_scales(qt: QuantType, w: &mut [u8]) {
    let bb = qt.block_bytes();
    let d_bits = f32_to_fp16(0.5).to_le_bytes();
    let dmin_bits = f32_to_fp16(0.25).to_le_bytes();
    for blk in w.chunks_exact_mut(bb) {
        if qt == QuantType::Q2_K {
            blk[80..82].copy_from_slice(&d_bits);
            blk[82..84].copy_from_slice(&dmin_bits);
        } else {
            blk[0..2].copy_from_slice(&d_bits);
        }
    }
}

const FORMATS: [(QuantType, KernelFmt); 6] = [
    (QuantType::IQ2_S, KernelFmt::IQ2_S),
    (QuantType::IQ2_XXS, KernelFmt::IQ2_XXS),
    (QuantType::IQ3_XXS, KernelFmt::IQ3_XXS),
    (QuantType::IQ1_S, KernelFmt::IQ1_S),
    (QuantType::IQ2_XS, KernelFmt::IQ2_XS),
    (QuantType::Q2_K, KernelFmt::Q2_K),
];

/// Bit-exact parity check of the dispatch (kernel + fallback) vs scalar
/// matmul. Returns (max_rel, bit_mismatches).
fn check_parity(qt: QuantType, w: &[u8], n_out: usize, n_in: usize, x: &[f32]) -> (f32, usize) {
    let mut yk = vec![f32::NAN; n_out];
    let mut ys = vec![f32::NAN; n_out];
    expert_matmul_q8k(qt, w, n_out, n_in, x, &mut yk).expect("expert_matmul_q8k");
    matmul(qt, w, n_out, n_in, x, &mut ys).expect("matmul");
    let mut max_rel = 0.0f32;
    let mut mismatches = 0usize;
    for r in 0..n_out {
        assert!(
            yk[r].is_finite(),
            "{qt:?} row {r}: kernel output non-finite"
        );
        assert!(
            ys[r].is_finite(),
            "{qt:?} row {r}: scalar output non-finite"
        );
        if yk[r].to_bits() != ys[r].to_bits() {
            mismatches += 1;
            let rel = (yk[r] - ys[r]).abs() / ys[r].abs().max(1e-30);
            max_rel = max_rel.max(rel);
        }
    }
    assert_eq!(
        mismatches, 0,
        "{qt:?}: {mismatches}/{n_out} rows NOT bit-exact vs matmul (max_rel {max_rel:.3e})"
    );
    (max_rel, mismatches)
}

/// One synthetic (format, n_blocks, n_out) bit-exact parity check.
fn check_synth(qt: QuantType, n_blocks: usize, n_out: usize, seed: u64) {
    let n_in = n_blocks * 256;
    let row_bytes = n_blocks * qt.block_bytes();
    let mut s = seed;
    let mut w = vec![0u8; n_out * row_bytes];
    lcg_fill(&mut w, &mut s);
    bound_scales(qt, &mut w);
    let x: Vec<f32> = (0..n_in).map(|_| prand(&mut s)).collect();
    let (max_rel, _) = check_parity(qt, &w, n_out, n_in, &x);
    println!(
        "  {:<8} nblk={n_blocks:>2} n_out={n_out:>4}: BIT-EXACT (max_rel {max_rel:.1e})",
        qt.name()
    );
}

#[test]
fn q8k_gemv_bit_exact_all_formats_synthetic() {
    if !have_q8k_vbmi_vnni() {
        // Degradation: the dispatch must still be bit-exact (it IS the scalar
        // matmul then), and the ffi entry point must report Unsupported.
        let (qt, fmt) = FORMATS[0];
        // 16 rows x 16 blocks (K=4096) — full slab for the shape validation
        let (w, x) = (vec![0u8; 16 * 16 * qt.block_bytes()], vec![0.0f32; 4096]);
        let mut y1 = vec![0.0f32; 16];
        let mut y2 = vec![0.0f32; 16];
        expert_matmul_q8k(qt, &w, 16, 4096, &x, &mut y1).unwrap();
        matmul(qt, &w, 16, 4096, &x, &mut y2).unwrap();
        assert_eq!(y1, y2, "dispatch must equal matmul when kernel unavailable");
        let (d, qs, bs) = quantize_act_soa(&x).unwrap();
        let e = expert_gemv_q8k(fmt, &w, &d, &qs, &bs, &mut y1).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::Unsupported);
        println!("  kernel lib/ISA unavailable: dispatch fallback + Unsupported contract OK");
        return;
    }
    println!("N3-2 Step 1 GATE — synthetic bit-exact parity vs quant::matmul:");
    for (qt, _) in FORMATS {
        // K=5120 (20 blocks — real gate/up geometry), K=1536 (6 blocks),
        // K=2304 (9 blocks — real down geometry). n_out=64 keeps the hermetic
        // case single-threaded; the threaded path is covered below.
        check_synth(qt, 20, 64, 0xA351_0000_0000_0000 + qt as u64);
        check_synth(qt, 6, 64, 0xA351_1000_0000_0000 + qt as u64);
        check_synth(qt, 9, 64, 0xA351_2000_0000_0000 + qt as u64);
    }
}

#[test]
fn q8k_gemv_bit_exact_threaded_path() {
    if !have_q8k_vbmi_vnni() {
        return;
    }
    // n_out=600 > PAR_MIN_ROWS(512) -> the 8-thread row-chunked dispatch.
    // Per-row math is chunking-independent, so results must stay bit-exact
    // vs the scalar matmul (its own 8-thread path) for any thread count.
    println!("N3-2 Step 1 GATE — threaded dispatch (n_out=600) bit-exact:");
    for (qt, _) in FORMATS {
        let n_out = 600;
        let n_in = 5120;
        let row_bytes = 20 * qt.block_bytes();
        let mut s = 0x7777_0000_0000_0000 + qt as u64;
        let mut w = vec![0u8; n_out * row_bytes];
        lcg_fill(&mut w, &mut s);
        bound_scales(qt, &mut w);
        let x: Vec<f32> = (0..n_in).map(|_| prand(&mut s)).collect();
        let (max_rel, _) = check_parity(qt, &w, n_out, n_in, &x);
        println!(
            "  {:<8} n_out=600 K=5120: BIT-EXACT (max_rel {max_rel:.1e})",
            qt.name()
        );
    }
}

// ------------------------------------------------------------- real slabs

/// Opt-in real-byte parity: sample actual expert slabs from the model shards
/// (READ-ONLY) and require bit-exact parity vs matmul. Skipped (printed) when
/// BEAST_NATIVE_MODEL_DIR is unset or the tensor table is missing — the
/// hermetic tests above are the default gate; this adds real-bytes confidence.
///
/// Geometry from docs/native/deepseek41-tensors.json + moe.rs conventions:
/// gate/up [n_embd=5120, n_ff=2304, 384] -> per-expert 2304 rows x 5120 cols
/// (K=5120); down [2304, 5120, 384] -> per-expert 5120 rows x 2304 cols
/// (K=2304). Expert e's matrix starts at e * n_rows * row_bytes.
#[test]
fn q8k_gemv_bit_exact_real_slabs() {
    let Some(dir) = std::env::var_os("BEAST_NATIVE_MODEL_DIR") else {
        println!("SKIP: BEAST_NATIVE_MODEL_DIR unset (hermetic gate covers the default)");
        return;
    };
    if !have_q8k_vbmi_vnni() {
        println!("SKIP: Q8_K kernel lib/ISA unavailable on this host");
        return;
    }
    let model_dir = std::path::PathBuf::from(&dir);
    let table_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/native/deepseek41-tensors.json");
    let table_text = std::fs::read_to_string(&table_path)
        .unwrap_or_else(|e| panic!("tensor table {}: {e}", table_path.display()));
    let table: serde_json::Value = serde_json::from_str(&table_text).expect("tensor table parses");

    // (tensor name, format) — one real tensor per format at a real geometry.
    // Census-verified picks (docs/native/deepseek41-tensors.json):
    //   gate/up [5120, 2304, 384] -> per-expert 2304 rows x 5120 cols (K=5120)
    //   down   [2304, 5120, 384] -> per-expert 5120 rows x 2304 cols (K=2304)
    // NOTE: K=1536 (6 blocks) has NO real tensor (down = K=2304, gate = K=5120);
    // it is covered by the hermetic synthetic gate above. blk.2's gate is IQ1_S
    // (type 19) and its DOWN is IQ2_XXS (16); blk.1 likewise (17 = down).
    // Expert-3 slab d-fields verified all-finite at scan time (read-only).
    let picks: [(&str, QuantType, KernelFmt); 6] = [
        (
            "blk.25.ffn_gate_exps.weight",
            QuantType::IQ2_S,
            KernelFmt::IQ2_S,
        ), // 22, K=5120
        (
            "blk.2.ffn_down_exps.weight",
            QuantType::IQ2_XXS,
            KernelFmt::IQ2_XXS,
        ), // 16, K=2304
        (
            "blk.1.ffn_down_exps.weight",
            QuantType::IQ2_XS,
            KernelFmt::IQ2_XS,
        ), // 17, K=2304
        (
            "blk.0.ffn_gate_exps.weight",
            QuantType::IQ1_S,
            KernelFmt::IQ1_S,
        ), // 19, K=5120
        (
            "blk.20.ffn_down_exps.weight",
            QuantType::IQ3_XXS,
            KernelFmt::IQ3_XXS,
        ), // 18, K=2304
        (
            "blk.0.ffn_down_exps.weight",
            QuantType::Q2_K,
            KernelFmt::Q2_K,
        ), // 10, K=2304
    ];

    println!(
        "N3-2 Step 1 GATE — real-slab bit-exact parity ({}):",
        model_dir.display()
    );
    for (name, qt, fmt) in picks {
        let tensors = table["tensors"].as_array().expect("tensors array");
        let ti = tensors
            .iter()
            .find(|t| t["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("tensor {name} not in table"));
        let shard = ti["shard"].as_str().expect("shard");
        let offset = ti["offset"].as_u64().expect("offset");
        let shape = ti["shape"].as_array().expect("shape");
        // gate/up [in=5120, out=2304, experts]; down [in=2304, out=5120, experts]
        let n_in = shape[0].as_u64().expect("dim0") as usize;
        let n_rows = shape[1].as_u64().expect("dim1") as usize;
        let row_bytes = n_in / 256 * qt.block_bytes();
        assert_eq!(shape[2].as_u64().expect("dim2"), 384);

        // expert 3, rows 0..63 (read-only seek+read)
        let expert = 3usize;
        let n_take = 64usize;
        let start = offset + (expert as u64) * (n_rows as u64) * (row_bytes as u64);
        let len = n_take * row_bytes;
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(model_dir.join(shard))
            .unwrap_or_else(|e| panic!("shard {shard}: {e}"));
        f.seek(SeekFrom::Start(start)).expect("seek");
        let mut slab = vec![0u8; len];
        f.read_exact(&mut slab).expect("read slab");

        let mut s = 0xB341_0000_0000_0000 + qt as u64;
        let x: Vec<f32> = (0..n_in).map(|_| prand(&mut s)).collect();
        let (max_rel, _) = check_parity(qt, &slab, n_take, n_in, &x);
        println!(
            "  {:<8} {} expert {expert} rows 0..{n_take} K={n_in}: BIT-EXACT (max_rel {max_rel:.1e})",
            qt.name(),
            name
        );
        // also exercise the raw ffi entry point once on the real slab
        let (d, qs, bs) = quantize_act_soa(&x).unwrap();
        let mut yk = vec![0.0f32; n_take];
        expert_gemv_q8k(fmt, &slab, &d, &qs, &bs, &mut yk).expect("ffi gemv");
        let mut ys = vec![0.0f32; n_take];
        matmul(qt, &slab, n_take, n_in, &x, &mut ys).expect("matmul");
        assert_eq!(yk, ys, "{qt:?}: ffi entry point != matmul on real slab");
    }
}
