//! N3-2 Step 2 GATE — standalone bit-exactness of dense Q6_K/Q5_K/Q8_0
//! AVX-512 VNNI/VBMI kernels (bn_q8k.c dense entries via
//! beast_ffi::dense_gemv_q8k_act / dense_gemv_q8_0 and quant::dense_gemv)
//! vs scalar quant::matmul. Bit equality (to_bits); max_rel must be 0.0.
use beast_ffi::{dense_gemv_q8_0, dense_gemv_q8k_act, have_q8k_vbmi_vnni};
use beast_native::quant::{
    dense_matmul, f32_to_fp16, matmul, quantize_act_q8_0_soa, quantize_act_soa, QuantType,
};

fn lcg_fill(buf: &mut [u8], seed: &mut u64) {
    for b in buf.iter_mut() {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *b = (*seed >> 33) as u8;
    }
}
fn prand(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32) / (1u32 << 24) as f32 * 2.0 - 1.0
}

/// Bound fp16 d/dmin fields (finite scales) per format layout.
fn bound_scales(qt: QuantType, w: &mut [u8]) {
    let d = f32_to_fp16(0.5).to_le_bytes();
    let dm = f32_to_fp16(0.25).to_le_bytes();
    for blk in w.chunks_exact_mut(qt.block_bytes()) {
        match qt {
            QuantType::Q6_K => blk[208..210].copy_from_slice(&d),
            QuantType::Q5_K => {
                blk[0..2].copy_from_slice(&d);
                blk[2..4].copy_from_slice(&dm);
            }
            QuantType::Q8_0 => blk[0..2].copy_from_slice(&d),
            _ => unreachable!(),
        }
    }
}

fn check(qt: QuantType, w: &[u8], n_out: usize, n_in: usize, x: &[f32], label: &str) {
    let mut yk = vec![f32::NAN; n_out];
    let mut ys = vec![f32::NAN; n_out];
    dense_matmul(qt, w, n_out, n_in, x, &mut yk).expect("dense_matmul");
    matmul(qt, w, n_out, n_in, x, &mut ys).expect("matmul");
    let mut max_rel = 0.0f32;
    let mut mism = 0usize;
    for r in 0..n_out {
        assert!(
            yk[r].is_finite() && ys[r].is_finite(),
            "{label} row {r} non-finite"
        );
        if yk[r].to_bits() != ys[r].to_bits() {
            mism += 1;
            max_rel = max_rel.max((yk[r] - ys[r]).abs() / ys[r].abs().max(1e-30));
        }
    }
    assert_eq!(
        mism, 0,
        "{label}: {mism}/{n_out} NOT bit-exact (max_rel {max_rel:.3e})"
    );
    println!("  {label}: BIT-EXACT (max_rel {max_rel:.1e})");
}

fn synth(qt: QuantType, n_in: usize, n_out: usize, seed: u64, label: &str) {
    let row_bytes = n_in / qt.block_elems() * qt.block_bytes();
    let mut s = seed;
    let mut w = vec![0u8; n_out * row_bytes];
    lcg_fill(&mut w, &mut s);
    bound_scales(qt, &mut w);
    let x: Vec<f32> = (0..n_in).map(|_| prand(&mut s)).collect();
    check(qt, &w, n_out, n_in, &x, label);
}

#[test]
fn dense_bit_exact_synthetic() {
    if !have_q8k_vbmi_vnni() {
        // Fallback contract: dense_matmul == matmul, ffi == Unsupported.
        let w = vec![0u8; 64 * (5120 / 256) * 210];
        let x = vec![0.0f32; 5120];
        let mut a = vec![0.0f32; 64];
        let mut b = vec![0.0f32; 64];
        dense_matmul(QuantType::Q6_K, &w, 64, 5120, &x, &mut a).unwrap();
        matmul(QuantType::Q6_K, &w, 64, 5120, &x, &mut b).unwrap();
        assert_eq!(a, b);
        let (d, qs, bs) = quantize_act_soa(&x).unwrap();
        assert_eq!(
            dense_gemv_q8k_act(14, &w, &d, &qs, &bs, &mut a)
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::Unsupported
        );
        let (d0, qs0) = quantize_act_q8_0_soa(&x).unwrap();
        let w0 = vec![0u8; 64 * (5120 / 32) * 34];
        assert_eq!(
            dense_gemv_q8_0(&w0, &d0, &qs0, &mut a).unwrap_err().kind(),
            std::io::ErrorKind::Unsupported
        );
        println!("  kernel unavailable: fallback + Unsupported contract OK");
        return;
    }
    println!("N3-2 Step 2 GATE — synthetic bit-exact parity:");
    // Q6_K/Q5_K: K=5120 (20 blocks), K=256 (1 block), K=1280 (5 blocks)
    for qt in [QuantType::Q6_K, QuantType::Q5_K] {
        synth(
            qt,
            5120,
            64,
            0xB6D2_0000_0000_0000 + qt as u64,
            &format!("{} K=5120 n_out=64", qt.name()),
        );
        synth(
            qt,
            256,
            64,
            0xB6D2_1000_0000_0000 + qt as u64,
            &format!("{} K=256 n_out=64", qt.name()),
        );
        synth(
            qt,
            1280,
            64,
            0xB6D2_2000_0000_0000 + qt as u64,
            &format!("{} K=1280 n_out=64", qt.name()),
        );
        synth(
            qt,
            4096,
            32,
            0xB6D2_3000_0000_0000 + qt as u64,
            &format!("{} K=4096 n_out=32", qt.name()),
        );
    }
    // Q8_0: K=5120 (160 blocks), K=32 (1), K=1024 (32), K=8192 (256)
    for (n_in, n_out) in [(5120usize, 64usize), (32, 64), (1024, 64), (8192, 32)] {
        synth(
            QuantType::Q8_0,
            n_in,
            n_out,
            0xB8D2_0000_0000_0000 + n_in as u64,
            &format!("Q8_0 K={n_in} n_out={n_out}"),
        );
    }
    // raw FFI entry points on one synthetic slab each
    let mut s = 0xF11_0000_0000_0000u64;
    let mut w = vec![0u8; 32 * (5120 / 256) * 210];
    lcg_fill(&mut w, &mut s);
    bound_scales(QuantType::Q6_K, &mut w);
    let x: Vec<f32> = (0..5120).map(|_| prand(&mut s)).collect();
    let (d, qs, bs) = quantize_act_soa(&x).unwrap();
    let mut yk = vec![0.0f32; 32];
    dense_gemv_q8k_act(14, &w, &d, &qs, &bs, &mut yk).expect("ffi q6k");
    let mut ys = vec![0.0f32; 32];
    matmul(QuantType::Q6_K, &w, 32, 5120, &x, &mut ys).unwrap();
    assert_eq!(yk, ys, "ffi Q6_K != matmul");
    println!("  ffi dense_gemv_q8k_act(14) Q6_K: BIT-EXACT");
    let mut w0 = vec![0u8; 32 * (5120 / 32) * 34];
    lcg_fill(&mut w0, &mut s);
    bound_scales(QuantType::Q8_0, &mut w0);
    let (d0, qs0) = quantize_act_q8_0_soa(&x).unwrap();
    let mut yk0 = vec![0.0f32; 32];
    dense_gemv_q8_0(&w0, &d0, &qs0, &mut yk0).expect("ffi q8_0");
    let mut ys0 = vec![0.0f32; 32];
    matmul(QuantType::Q8_0, &w0, 32, 5120, &x, &mut ys0).unwrap();
    assert_eq!(yk0, ys0, "ffi Q8_0 != matmul");
    println!("  ffi dense_gemv_q8_0 Q8_0: BIT-EXACT");
}

#[test]
fn dense_bit_exact_threaded() {
    if !have_q8k_vbmi_vnni() {
        return;
    }
    println!("N3-2 Step 2 GATE — threaded dispatch (n_out=600):");
    synth(
        QuantType::Q6_K,
        5120,
        600,
        0xB6D2_5000_0000_0000,
        "Q6_K K=5120 n_out=600",
    );
    synth(
        QuantType::Q5_K,
        5120,
        600,
        0xB5D2_5000_0000_0000,
        "Q5_K K=5120 n_out=600",
    );
    synth(
        QuantType::Q8_0,
        5120,
        600,
        0xB8D2_5000_0000_0000,
        "Q8_0 K=5120 n_out=600",
    );
}

#[test]
fn dense_bit_exact_real_slabs() {
    let Some(dir) = std::env::var_os("BEAST_NATIVE_MODEL_DIR") else {
        println!("SKIP: BEAST_NATIVE_MODEL_DIR unset");
        return;
    };
    if !have_q8k_vbmi_vnni() {
        println!("SKIP: kernel lib/ISA unavailable");
        return;
    }
    let model_dir = std::path::PathBuf::from(&dir);
    let table_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/native/deepseek41-tensors.json");
    let table: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&table_path).expect("tensor table"))
            .expect("parses");
    // (name, quant) — K is shape[0] per tensor (in), n_rows = shape[1] (out).
    // Covers: output head Q6_K, Q6_K attn blk.27 (K=5120), Q5_K shexp blk.27,
    // Q8_0 attn blk.0 (K=5120 + non-5120 attn shapes via q_b/output_b below).
    let picks: [(&str, QuantType); 6] = [
        ("output.weight", QuantType::Q6_K),
        ("blk.27.attn_q_a.weight", QuantType::Q6_K),
        ("blk.27.attn_output_b.weight", QuantType::Q6_K),
        ("blk.27.ffn_gate_shexp.weight", QuantType::Q5_K),
        ("blk.0.attn_q_a.weight", QuantType::Q8_0),
        ("blk.0.attn_output_b.weight", QuantType::Q8_0),
    ];
    println!(
        "N3-2 Step 2 GATE — real-slab bit-exact parity ({}):",
        model_dir.display()
    );
    for (name, qt) in picks {
        let tensors = table["tensors"].as_array().expect("tensors");
        let ti = tensors
            .iter()
            .find(|t| t["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("{name} not in table"));
        let shard = ti["shard"].as_str().expect("shard");
        let offset = ti["offset"].as_u64().expect("offset");
        let shape = ti["shape"].as_array().expect("shape");
        let n_in = shape[0].as_u64().expect("dim0") as usize;
        let n_rows = shape[1].as_u64().expect("dim1") as usize;
        let row_bytes = n_in / qt.block_elems() * qt.block_bytes();
        assert_eq!(
            (n_rows * row_bytes) as u64,
            ti["nbytes"].as_u64().expect("nbytes"),
            "{name} geometry"
        );
        let n_take = 64usize.min(n_rows);
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(model_dir.join(shard))
            .unwrap_or_else(|e| panic!("shard {shard}: {e}"));
        f.seek(SeekFrom::Start(offset)).expect("seek");
        let mut slab = vec![0u8; n_take * row_bytes];
        f.read_exact(&mut slab).expect("read slab");
        let mut s = 0xBEA5_0000_0000_0000 + qt as u64 + n_in as u64;
        let x: Vec<f32> = (0..n_in).map(|_| prand(&mut s)).collect();
        check(
            qt,
            &slab,
            n_take,
            n_in,
            &x,
            &format!("{name} ({}) K={n_in} rows 0..{n_take}", qt.name()),
        );
    }
}
