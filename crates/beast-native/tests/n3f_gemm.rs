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

/// Direct parity: bn_q8k_gemm_dequant vs production bit-exact m==1
/// bn_q8k_expert_gemv (via quantize_act_soa), all 6 formats, both
/// production shapes, k in {8,9,12,15,16,17,32,33}. GEMM consumes FP32
/// activations, production quantizes to Q8_K first, so tolerance is
/// quantization-level (cos >= 0.9995), not bit-exact.
#[test]
fn gemm_dequant_matches_production_m1() {
    if !beast_ffi::have_avx512_gemm() || !beast_ffi::have_q8k_vbmi_vnni() {
        eprintln!("skip: AVX512 GEMM / VBMI+VNNI unavailable");
        return;
    }
    fn bound_scales(qt: QuantType, w: &mut [u8], d: f32) {
        let bb = qt.block_bytes();
        let d_bits = beast_native::quant::f32_to_fp16(d).to_le_bytes();
        let dmin_bits = beast_native::quant::f32_to_fp16(d / 2.0).to_le_bytes();
        for blk in w.chunks_exact_mut(bb) {
            if qt == QuantType::Q2_K {
                blk[80..82].copy_from_slice(&d_bits);
                blk[82..84].copy_from_slice(&dmin_bits);
            } else {
                blk[0..2].copy_from_slice(&d_bits);
            }
        }
    }
    for (n_out, n_in) in [(2304usize, 5120usize), (5120, 2304)] {
        for qt in [
            QuantType::IQ2_XXS,
            QuantType::IQ2_S,
            QuantType::IQ3_XXS,
            QuantType::IQ2_XS,
            QuantType::IQ1_S,
            QuantType::Q2_K,
        ] {
            let fmt = KernelFmt::from_quant_index(qt as i32).unwrap();
            for &k in &[8usize, 9, 12, 15, 16, 17, 32, 33] {
                let mut seed = 1000u64 + qt as u64 * 1000 + k as u64;
                let mut w = fill(&mut seed, n_out * (n_in / 256) * qt.block_bytes());
                bound_scales(qt, &mut w, 0.5);
                let xs: Vec<Vec<f32>> = (0..k)
                    .map(|_| (0..n_in).map(|_| prand(&mut seed)).collect())
                    .collect();
                let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
                let mut ys: Vec<Vec<f32>> = vec![vec![0.0; n_out]; k];
                let mut yrefs: Vec<&mut [f32]> = ys.iter_mut().map(|v| &mut v[..]).collect();
                beast_ffi::gemm_dequant(fmt, &w, &refs, &mut yrefs, n_out, n_in)
                    .expect("gemm_dequant");
                for (t, x) in xs.iter().enumerate() {
                    let act = beast_native::quant::quantize_act_soa(x).unwrap();
                    let mut want = vec![0.0f32; n_out];
                    beast_ffi::expert_gemv_q8k(fmt, &w, &act.0, &act.1, &act.2, &mut want)
                        .expect("production m==1 gemv");
                    let (mut dot, mut gn, mut wn) = (0.0f64, 0.0f64, 0.0f64);
                    let mut err = 0.0f64;
                    let mut worst = 0.0f32;
                    for (&a, &b) in ys[t].iter().zip(want.iter()) {
                        assert!(a.is_finite());
                        dot += a as f64 * b as f64;
                        gn += (a as f64) * (a as f64);
                        wn += (b as f64) * (b as f64);
                        err += ((a - b) as f64).powi(2);
                        worst = worst.max((a - b).abs());
                    }
                    let cos = dot / (gn.sqrt() * wn.sqrt()).max(1e-30);
                    let rel = err.sqrt() / wn.sqrt().max(1e-30);
                    assert!(
                        cos >= 0.9995,
                        "{qt:?} {n_out}x{n_in} k={k} t={t}: cos {cos} < 0.9995 (rel {rel}, worst_abs {worst})"
                    );
                    assert!(
                        rel < 1e-2,
                        "{qt:?} {n_out}x{n_in} k={k} t={t}: rel_l2 {rel}"
                    );
                }
            }
        }
        eprintln!("shape {n_out}x{n_in}: all formats/k ok");
    }
}

static FLAG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// FFN-level parity: expert_ffn_group (Pass 3F enabled) vs production
/// per-token expert_ffn (m==1 Q8_K path), all 6 formats, production
/// shapes, k in {8,9,12,15,16,17,32,33}. Prints cos/rel per case.
#[test]
fn ffn_group_gemm_matches_expert_ffn() {
    use beast_native::moe::{expert_ffn, expert_ffn_group};
    let _guard = FLAG_LOCK.lock().unwrap();
    beast_ffi::cuda::set_fast_gemm_enabled(true);
    std::env::set_var("BEAST_NATIVE_MOE_KMIN", "8");
    let result = std::panic::catch_unwind(|| {
        fn bound_scales(qt: QuantType, w: &mut [u8], d: f32) {
            let bb = qt.block_bytes();
            let d_bits = beast_native::quant::f32_to_fp16(d).to_le_bytes();
            let dmin_bits = beast_native::quant::f32_to_fp16(d / 2.0).to_le_bytes();
            for blk in w.chunks_exact_mut(bb) {
                if qt == QuantType::Q2_K {
                    blk[80..82].copy_from_slice(&d_bits);
                    blk[82..84].copy_from_slice(&dmin_bits);
                } else {
                    blk[0..2].copy_from_slice(&d_bits);
                }
            }
        }
        let (n_embd, n_ff) = (5120usize, 2304usize);
        for qt in [
            QuantType::IQ2_XXS,
            QuantType::IQ2_S,
            QuantType::IQ3_XXS,
            QuantType::IQ2_XS,
            QuantType::IQ1_S,
            QuantType::Q2_K,
        ] {
            for &k in &[8usize, 9, 12, 15, 16, 17, 32, 33] {
                let mut seed = 777u64 + qt as u64 * 1000 + k as u64;
                let mut gate = fill(&mut seed, n_ff * (n_embd / 256) * qt.block_bytes());
                let mut up = fill(&mut seed, n_ff * (n_embd / 256) * qt.block_bytes());
                let mut down = fill(&mut seed, n_embd * (n_ff / 256) * qt.block_bytes());
                bound_scales(qt, &mut gate, 0.01);
                bound_scales(qt, &mut up, 0.01);
                bound_scales(qt, &mut down, 0.01);
                let xs: Vec<Vec<f32>> = (0..k)
                    .map(|_| (0..n_embd).map(|_| prand(&mut seed)).collect())
                    .collect();
                let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
                let grouped = expert_ffn_group(qt, &gate, qt, &up, qt, &down, &refs, 10.0).unwrap();
                for (t, (got, x)) in grouped.iter().zip(xs.iter()).enumerate() {
                    let want = expert_ffn(qt, &gate, qt, &up, qt, &down, x, 10.0).unwrap();
                    let (mut dot, mut gn, mut wn) = (0.0f64, 0.0f64, 0.0f64);
                    let mut err = 0.0f64;
                    for (&a, &b) in got.iter().zip(want.iter()) {
                        dot += a as f64 * b as f64;
                        gn += (a as f64) * (a as f64);
                        wn += (b as f64) * (b as f64);
                        err += ((a - b) as f64).powi(2);
                    }
                    let cos = dot / (gn.sqrt() * wn.sqrt()).max(1e-30);
                    let rel = err.sqrt() / wn.sqrt().max(1e-30);
                    eprintln!("{qt:?} k={k} t={t}: cos={cos:.6} rel={rel:.6}");
                    assert!(cos >= 0.9995, "{qt:?} k={k} t={t} cos {cos}");
                    assert!(rel < 5e-3, "{qt:?} k={k} t={t} rel {rel}");
                }
            }
        }
    });
    beast_ffi::cuda::set_fast_gemm_enabled(false);
    result.unwrap();
}

/// Mixed-format FFN parity (real census pattern: gate/up one format,
/// down another), production shapes, k in {8, 9, 16, 17, 32, 33}.
#[test]
fn ffn_group_gemm_mixed_formats_matches_expert_ffn() {
    use beast_native::moe::{expert_ffn, expert_ffn_group};
    let _guard = FLAG_LOCK.lock().unwrap();
    beast_ffi::cuda::set_fast_gemm_enabled(true);
    std::env::set_var("BEAST_NATIVE_MOE_KMIN", "8");
    let result = std::panic::catch_unwind(|| {
        fn bound_scales(qt: QuantType, w: &mut [u8], d: f32) {
            let bb = qt.block_bytes();
            let d_bits = beast_native::quant::f32_to_fp16(d).to_le_bytes();
            let dmin_bits = beast_native::quant::f32_to_fp16(d / 2.0).to_le_bytes();
            for blk in w.chunks_exact_mut(bb) {
                if qt == QuantType::Q2_K {
                    blk[80..82].copy_from_slice(&d_bits);
                    blk[82..84].copy_from_slice(&dmin_bits);
                } else {
                    blk[0..2].copy_from_slice(&d_bits);
                }
            }
        }
        let (n_embd, n_ff) = (5120usize, 2304usize);
        let pairs: [(QuantType, QuantType); 4] = [
            (QuantType::IQ2_S, QuantType::IQ2_XXS),
            (QuantType::IQ1_S, QuantType::IQ2_XS),
            (QuantType::IQ2_XXS, QuantType::IQ2_S),
            (QuantType::IQ3_XXS, QuantType::IQ2_S),
        ];
        for (gu, dn) in pairs {
            for &k in &[8usize, 9, 16, 17, 32, 33] {
                let mut seed = 4242u64 + gu as u64 * 7919 + dn as u64 * 104729 + k as u64;
                let mut gate = fill(&mut seed, n_ff * (n_embd / 256) * gu.block_bytes());
                let mut up = fill(&mut seed, n_ff * (n_embd / 256) * gu.block_bytes());
                let mut down = fill(&mut seed, n_embd * (n_ff / 256) * dn.block_bytes());
                bound_scales(gu, &mut gate, 0.01);
                bound_scales(gu, &mut up, 0.01);
                bound_scales(dn, &mut down, 0.01);
                let xs: Vec<Vec<f32>> = (0..k)
                    .map(|_| (0..n_embd).map(|_| prand(&mut seed)).collect())
                    .collect();
                let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
                let grouped = expert_ffn_group(gu, &gate, gu, &up, dn, &down, &refs, 10.0).unwrap();
                for (t, (got, x)) in grouped.iter().zip(xs.iter()).enumerate() {
                    let want = expert_ffn(gu, &gate, gu, &up, dn, &down, x, 10.0).unwrap();
                    let (mut dot, mut gn, mut wn) = (0.0f64, 0.0f64, 0.0f64);
                    let mut err = 0.0f64;
                    for (&a, &b) in got.iter().zip(want.iter()) {
                        dot += a as f64 * b as f64;
                        gn += (a as f64) * (a as f64);
                        wn += (b as f64) * (b as f64);
                        err += ((a - b) as f64).powi(2);
                    }
                    let cos = dot / (gn.sqrt() * wn.sqrt()).max(1e-30);
                    let rel = err.sqrt() / wn.sqrt().max(1e-30);
                    eprintln!("gu={gu:?} dn={dn:?} k={k} t={t}: cos={cos:.6} rel={rel:.6}");
                    assert!(cos >= 0.9995, "gu={gu:?} dn={dn:?} k={k} t={t} cos {cos}");
                    assert!(rel < 5e-3, "gu={gu:?} dn={dn:?} k={k} t={t} rel {rel}");
                }
            }
        }
    });
    beast_ffi::cuda::set_fast_gemm_enabled(false);
    result.unwrap();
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
