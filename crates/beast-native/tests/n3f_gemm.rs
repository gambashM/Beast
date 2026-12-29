//! Pass 3F: bn_q8k_gemm_dequant (via beast_ffi::gemm_dequant) vs
//! dequantize_row + sequential scalar dot, all 6 kernel formats.
use beast_ffi::KernelFmt;
use beast_native::quant::{dequantize_row, QuantType};

fn fill(seed: &mut u64, n: usize) -> Vec<u8> {
    (0..n)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*seed >> 40) as u8
        })
        .collect()
}

#[test]
fn gemm_dequant_minimal_32x256() {
    let (n_in, n_out) = (256usize, 32usize);
    let qt = QuantType::IQ2_XXS;
    let fmt = KernelFmt::from_quant_index(qt as i32).unwrap();
    let mut seed = 42u64;
    let mut w = fill(&mut seed, n_out * qt.block_bytes());
    for blk in w.chunks_exact_mut(qt.block_bytes()) {
        blk[0..2].copy_from_slice(&beast_native::quant::f32_to_fp16(0.5).to_le_bytes());
    }
    let xs: Vec<Vec<f32>> = vec![(0..n_in).map(|_| prand(&mut seed)).collect()];
    let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
    let mut ys: Vec<Vec<f32>> = vec![vec![0.0; n_out]];
    let mut yrefs: Vec<&mut [f32]> = ys.iter_mut().map(|v| &mut v[..]).collect();
    beast_ffi::gemm_dequant(fmt, &w, &refs, &mut yrefs, n_out, n_in).unwrap();
    let mut deq = vec![0.0f32; n_in];
    for r in 0..n_out {
        dequantize_row(
            qt,
            &w[r * qt.block_bytes()..(r + 1) * qt.block_bytes()],
            &mut deq,
        )
        .unwrap();
        let want: f32 = deq.iter().zip(xs[0].iter()).map(|(a, b)| a * b).sum();
        eprintln!(
            "r={r} got {} want {} diff {}",
            ys[0][r],
            want,
            ys[0][r] - want
        );
    }
}

#[test]
fn gemm_dequant_production_shape_single_call() {
    if !beast_ffi::have_avx512_gemm() {
        return;
    }
    let (n_in, n_out) = (5120usize, 2304usize);
    let qt = QuantType::IQ2_XXS;
    let fmt = KernelFmt::from_quant_index(qt as i32).unwrap();
    let mut seed = 7u64;
    let mut w = fill(&mut seed, n_out * (n_in / 256) * qt.block_bytes());
    for blk in w.chunks_exact_mut(qt.block_bytes()) {
        blk[0..2].copy_from_slice(&beast_native::quant::f32_to_fp16(0.5).to_le_bytes());
    }
    let xs: Vec<Vec<f32>> = (0..4)
        .map(|_| (0..n_in).map(|_| prand(&mut seed)).collect())
        .collect();
    let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
    let mut ys: Vec<Vec<f32>> = vec![vec![0.0; n_out]; 4];
    let mut yrefs: Vec<&mut [f32]> = ys.iter_mut().map(|v| &mut v[..]).collect();
    beast_ffi::gemm_dequant(fmt, &w, &refs, &mut yrefs, n_out, n_in).expect("gemm_dequant");
    assert!(ys.iter().flatten().all(|v| v.is_finite()));
}

#[test]
#[ignore = "micro-bench: run with --ignored --nocapture"]
fn bench_gemm_dequant_raw() {
    let (n_in, n_out) = (5120usize, 2304usize);
    let qt = QuantType::IQ2_XXS;
    let fmt = KernelFmt::from_quant_index(qt as i32).unwrap();
    let mut seed = 7u64;
    let mut w = fill(&mut seed, n_out * (n_in / 256) * qt.block_bytes());
    for blk in w.chunks_exact_mut(qt.block_bytes()) {
        blk[0..2].copy_from_slice(&beast_native::quant::f32_to_fp16(0.5).to_le_bytes());
    }
    for &m in &[4usize, 32] {
        let xs: Vec<Vec<f32>> = (0..m)
            .map(|_| (0..n_in).map(|_| prand(&mut seed)).collect())
            .collect();
        let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let mut ys: Vec<Vec<f32>> = vec![vec![0.0; n_out]; m];
        let mut yrefs: Vec<&mut [f32]> = ys.iter_mut().map(|v| &mut v[..]).collect();
        beast_ffi::gemm_dequant(fmt, &w, &refs, &mut yrefs, n_out, n_in).unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            let mut ys2: Vec<Vec<f32>> = vec![vec![0.0; n_out]; m];
            let mut yr: Vec<&mut [f32]> = ys2.iter_mut().map(|v| &mut v[..]).collect();
            beast_ffi::gemm_dequant(fmt, &w, &refs, &mut yr, n_out, n_in).unwrap();
            std::hint::black_box(&ys2);
        }
        eprintln!(
            "raw gemm IQ2_XXS n_out={n_out} n_in={n_in} m={m}: {:.2} ms/call",
            t0.elapsed().as_secs_f64() * 1e3 / 20.0
        );
    }
}

#[test]
fn gemm_bf16_matches_dequant_scalar_dot() {
    if !beast_ffi::have_avx512_bf16() {
        eprintln!("skip: AVX512_BF16 unavailable");
        return;
    }
    let (n_in, n_out) = (512usize, 256usize);
    for qt in [
        QuantType::IQ2_XXS,
        QuantType::IQ2_S,
        QuantType::IQ3_XXS,
        QuantType::IQ1_S,
        QuantType::IQ2_XS,
        QuantType::Q2_K,
    ] {
        let fmt = KernelFmt::from_quant_index(qt as i32).unwrap();
        let mut seed = 99u64 + qt as u64;
        let mut w = fill(&mut seed, n_out * (n_in / 256) * qt.block_bytes());
        for blk in w.chunks_exact_mut(qt.block_bytes()) {
            if qt == QuantType::Q2_K {
                blk[80..82].copy_from_slice(&beast_native::quant::f32_to_fp16(0.5).to_le_bytes());
                blk[82..84].copy_from_slice(&beast_native::quant::f32_to_fp16(0.25).to_le_bytes());
            } else {
                blk[0..2].copy_from_slice(&beast_native::quant::f32_to_fp16(0.5).to_le_bytes());
            }
        }
        let m = 17usize;
        let xs: Vec<Vec<f32>> = (0..m)
            .map(|_| (0..n_in).map(|_| prand(&mut seed)).collect())
            .collect();
        let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let mut ys: Vec<Vec<f32>> = vec![vec![0.0; n_out]; m];
        let mut yrefs: Vec<&mut [f32]> = ys.iter_mut().map(|v| &mut v[..]).collect();
        beast_ffi::gemm_bf16(fmt, &w, &refs, &mut yrefs, n_out, n_in).expect("gemm_bf16");
        let rb = (n_in / 256) * qt.block_bytes();
        let mut deq = vec![0.0f32; n_in];
        let (mut dot, mut gn, mut wn) = (0.0f64, 0.0f64, 0.0f64);
        for (t, x) in xs.iter().enumerate() {
            for r in 0..n_out {
                dequantize_row(qt, &w[r * rb..(r + 1) * rb], &mut deq).unwrap();
                let mut sv = 0.0f32;
                for (a, b) in deq.iter().zip(x.iter()) {
                    sv += a * b;
                }
                assert!(ys[t][r].is_finite(), "{qt:?} non-finite");
                dot += ys[t][r] as f64 * sv as f64;
                gn += (ys[t][r] as f64).powi(2);
                wn += (sv as f64).powi(2);
            }
        }
        let cos = dot / (gn.sqrt() * wn.sqrt()).max(1e-30);
        eprintln!("{qt:?} bf16 cos {cos}");
        assert!(cos >= 0.9999, "{qt:?} bf16 cos {cos} < 0.9999");
    }
}

#[test]
#[ignore = "micro-bench: run with --ignored --nocapture"]
fn bench_gemm_bf16_raw() {
    let (n_in, n_out) = (5120usize, 2304usize);
    let qt = QuantType::IQ2_XXS;
    let fmt = KernelFmt::from_quant_index(qt as i32).unwrap();
    let mut seed = 7u64;
    let mut w = fill(&mut seed, n_out * (n_in / 256) * qt.block_bytes());
    for blk in w.chunks_exact_mut(qt.block_bytes()) {
        blk[0..2].copy_from_slice(&beast_native::quant::f32_to_fp16(0.5).to_le_bytes());
    }
    for &m in &[4usize, 32] {
        let xs: Vec<Vec<f32>> = (0..m)
            .map(|_| (0..n_in).map(|_| prand(&mut seed)).collect())
            .collect();
        let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let mut ys: Vec<Vec<f32>> = vec![vec![0.0; n_out]; m];
        let mut yrefs: Vec<&mut [f32]> = ys.iter_mut().map(|v| &mut v[..]).collect();
        beast_ffi::gemm_bf16(fmt, &w, &refs, &mut yrefs, n_out, n_in).unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            let mut ys2: Vec<Vec<f32>> = vec![vec![0.0; n_out]; m];
            let mut yr: Vec<&mut [f32]> = ys2.iter_mut().map(|v| &mut v[..]).collect();
            beast_ffi::gemm_bf16(fmt, &w, &refs, &mut yr, n_out, n_in).unwrap();
            std::hint::black_box(&ys2);
        }
        eprintln!(
            "raw gemm_bf16 IQ2_XXS n_out={n_out} n_in={n_in} m={m}: {:.2} ms/call",
            t0.elapsed().as_secs_f64() * 1e3 / 20.0
        );
    }
}

fn prand(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (((*seed >> 40) as f32) / (1u32 << 24) as f32) * 2.0 - 1.0
}

#[test]
fn gemm_dequant_matches_dequant_scalar_dot() {
    if !beast_ffi::have_avx512_gemm() {
        eprintln!("skip: AVX512F GEMM unavailable");
        return;
    }
    let (n_in, n_out) = (512usize, 256usize);
    for qt in [
        QuantType::IQ2_XXS,
        QuantType::IQ2_S,
        QuantType::IQ3_XXS,
        QuantType::IQ1_S,
        QuantType::IQ2_XS,
        QuantType::Q2_K,
    ] {
        let fmt = KernelFmt::from_quant_index(qt as i32).expect("kernel fmt");
        let mut seed = 99u64 + qt as u64;
        let mut w = fill(&mut seed, n_out * (n_in / 256) * qt.block_bytes());
        for blk in w.chunks_exact_mut(qt.block_bytes()) {
            if qt == QuantType::Q2_K {
                blk[80..82].copy_from_slice(&beast_native::quant::f32_to_fp16(0.5).to_le_bytes());
                blk[82..84].copy_from_slice(&beast_native::quant::f32_to_fp16(0.25).to_le_bytes());
            } else {
                blk[0..2].copy_from_slice(&beast_native::quant::f32_to_fp16(0.5).to_le_bytes());
            }
        }
        let m = 4usize;
        let xs: Vec<Vec<f32>> = (0..m)
            .map(|_| (0..n_in).map(|_| prand(&mut seed)).collect())
            .collect();
        let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let mut ys: Vec<Vec<f32>> = vec![vec![0.0; n_out]; m];
        let mut yrefs: Vec<&mut [f32]> = ys.iter_mut().map(|v| &mut v[..]).collect();
        beast_ffi::gemm_dequant(fmt, &w, &refs, &mut yrefs, n_out, n_in).expect("gemm_dequant");
        // Reference: dequantize each row, sequential dot.
        let rb = (n_in / 256) * qt.block_bytes();
        let mut deq = vec![0.0f32; n_in];
        let mut worst = 0.0f32;
        for (t, x) in xs.iter().enumerate() {
            for r in 0..n_out {
                dequantize_row(qt, &w[r * rb..(r + 1) * rb], &mut deq).unwrap();
                let mut s = 0.0f32;
                for (a, b) in deq.iter().zip(x.iter()) {
                    s += a * b;
                }
                worst = worst.max((ys[t][r] - s).abs());
                assert!(
                    (ys[t][r] - s).abs() < 1e-3 * (1.0 + s.abs()),
                    "{qt:?} t={t} r={r}: got {} want {s} (diff {})",
                    ys[t][r],
                    (ys[t][r] - s).abs()
                );
            }
        }
        eprintln!("{qt:?}: worst abs diff {worst}");
    }
}
