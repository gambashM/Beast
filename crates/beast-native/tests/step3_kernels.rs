//! N2-1 Step 3 GATE G-3a — standalone numerical verification of the Zen 4
//! AVX-512 routed-expert kernel pack (`native/kernels-cpu`) against the N1
//! scalar reference (`quant/dequant.rs::dequantize_row` + a sequential f32 dot).
//!
//! Hermetic: no model, no network — synthetic slabs only. For every one of the 6
//! routed-expert formats and both entry points (M=1 GEMV, M=2..8 micro-GEMM):
//!   - dequantized weights are bit-identical by construction (the C kernel
//!     mirrors dequant.rs: same generated grid tables, same magic fp16->f32,
//!     same float op order), so the ONLY difference is the dot's FMA reordering;
//!   - per-row tolerance is cancellation-aware: |kernel - ref| <= 1e-4 * scale,
//!     where scale = sum_k |deq_k * x_k| bounds the fp32 accumulation error
//!     regardless of cancellation (same recipe as quant/matmul.rs's
//!     check_dot_vs_dequant). 1e-4*scale is ~1000x the ~1e-7*scale reordering
//!     noise but far below any real bug (a wrong grid index / sign / scale gives
//!     O(scale) error).
//!   - zero NaN/Inf, cosine >= 0.9999, and top-1 (argmax) agreement are also
//!     required.
//!
//! Degrades honestly: when the kernel lib is unavailable (have_avx512() false),
//! the numerical body is skipped and the Unsupported degradation contract is
//! checked instead.
//!
//! Copyright (c) the beast-runtime authors; MIT license (see LICENSES.md).

use beast_ffi::{expert_gemv, expert_mgemm, have_avx512, KernelFmt};
use beast_native::quant::{
    dequantize_row, expert_matmul, expert_mgemm as dispatch_mgemm, f32_to_fp16, matmul, QuantType,
};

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

/// Bound the fp16 d/dmin fields of every block so random bytes cannot decode to
/// inf/NaN and poison the comparison (same idea as matmul.rs half_overrides).
/// Offsets per format: d @0 for the IQ* formats; q2_k has d @80, dmin @82.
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

/// Reference: dequantize one row + sequential f32 dot with x. Returns
/// (dot, scale) where scale = sum |deq_k * x_k| (cancellation-aware bound).
fn scalar_row_ref(qt: QuantType, w_row: &[u8], x: &[f32]) -> (f32, f32) {
    let n_in = x.len();
    let mut deq = vec![0.0f32; n_in];
    dequantize_row(qt, w_row, &mut deq).expect("dequantize_row");
    let mut dot = 0.0f32;
    let mut scale = 0.0f32;
    for k in 0..n_in {
        let t = deq[k] * x[k];
        dot += t;
        scale += t.abs();
    }
    (dot, scale)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..a.len() {
        dot += (a[i] as f64) * (b[i] as f64);
        na += (a[i] as f64) * (a[i] as f64);
        nb += (b[i] as f64) * (b[i] as f64);
    }
    if na == 0.0 || nb == 0.0 {
        return 1.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

fn argmax(v: &[f32]) -> usize {
    let mut bi = 0;
    let mut bv = v[0];
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i;
        }
    }
    bi
}

/// One (format, n_blocks, n_out) GEMV verification.
fn check_gemv(qt: QuantType, fmt: KernelFmt, n_blocks: usize, n_out: usize, seed: u64) {
    let n_in = n_blocks * 256;
    let bb = qt.block_bytes();
    let row_bytes = n_blocks * bb;
    let mut s = seed;
    let mut w = vec![0u8; n_out * row_bytes];
    lcg_fill(&mut w, &mut s);
    bound_scales(qt, &mut w);
    let x: Vec<f32> = (0..n_in).map(|_| prand(&mut s)).collect();

    let mut y = vec![f32::NAN; n_out];
    expert_gemv(fmt, &w, &x, &mut y).expect("expert_gemv ok");

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for r in 0..n_out {
        let (ref_dot, scale) = scalar_row_ref(qt, &w[r * row_bytes..(r + 1) * row_bytes], &x);
        let got = y[r];
        assert!(got.is_finite(), "{qt:?} gemv row {r}: non-finite {got}");
        let err = (got - ref_dot).abs();
        let tol = 1e-4 * scale.max(1e-3);
        assert!(
            err <= tol,
            "{qt:?} gemv row {r}: |{got} - {ref_dot}| = {err} > tol {tol} (scale {scale})"
        );
        max_abs = max_abs.max(err);
        max_rel = max_rel.max(err / ref_dot.abs().max(1e-3));
    }
    let cos = cosine(&y, &scalar_vec(qt, &w, &x, row_bytes, n_out));
    assert!(cos >= 0.9999, "{qt:?} gemv cosine {cos} < 0.9999");
    // top-1 agreement vs an independently computed reference vector
    let yref = scalar_vec(qt, &w, &x, row_bytes, n_out);
    assert_eq!(
        argmax(&y),
        argmax(&yref),
        "{qt:?} gemv top-1 mismatch ({} vs {})",
        argmax(&y),
        argmax(&yref)
    );
    println!(
        "  GEMV {:<8} nblk={n_blocks} n_out={n_out}: max_abs={max_abs:.3e} max_rel={max_rel:.3e} cos={cos:.6}",
        qt.name()
    );
}

fn scalar_vec(qt: QuantType, w: &[u8], x: &[f32], row_bytes: usize, n_out: usize) -> Vec<f32> {
    (0..n_out)
        .map(|r| scalar_row_ref(qt, &w[r * row_bytes..(r + 1) * row_bytes], x).0)
        .collect()
}

/// One (format, m) micro-GEMM verification.
fn check_mgemm(qt: QuantType, fmt: KernelFmt, n_blocks: usize, n_out: usize, m: usize, seed: u64) {
    let n_in = n_blocks * 256;
    let bb = qt.block_bytes();
    let row_bytes = n_blocks * bb;
    let mut s = seed.wrapping_add(m as u64 * 7919);
    let mut w = vec![0u8; n_out * row_bytes];
    lcg_fill(&mut w, &mut s);
    bound_scales(qt, &mut w);
    let ld_x = n_in;
    let x: Vec<f32> = (0..m * ld_x).map(|_| prand(&mut s)).collect();

    let mut y = vec![f32::NAN; m * n_out];
    expert_mgemm(fmt, &w, &x, ld_x, &mut y, m).expect("expert_mgemm ok");

    let mut yref = vec![0.0f32; m * n_out];
    let mut max_abs = 0.0f32;
    for mm in 0..m {
        let xr: Vec<f32> = x[mm * ld_x..mm * ld_x + n_in].to_vec();
        for r in 0..n_out {
            let (ref_dot, scale) = scalar_row_ref(qt, &w[r * row_bytes..(r + 1) * row_bytes], &xr);
            let got = y[mm * n_out + r];
            assert!(
                got.is_finite(),
                "{qt:?} mgemm m{m} row {r}: non-finite {got}"
            );
            let err = (got - ref_dot).abs();
            let tol = 1e-4 * scale.max(1e-3);
            assert!(
                err <= tol,
                "{qt:?} mgemm m{m} row {r}: |{got} - {ref_dot}| = {err} > tol {tol} (scale {scale})"
            );
            max_abs = max_abs.max(err);
            yref[mm * n_out + r] = ref_dot;
        }
        // top-1 per m row
        let ky: Vec<f32> = y[mm * n_out..(mm + 1) * n_out].to_vec();
        let kr: Vec<f32> = yref[mm * n_out..(mm + 1) * n_out].to_vec();
        assert_eq!(argmax(&ky), argmax(&kr), "{qt:?} mgemm m{m} top-1 mismatch");
    }
    println!(
        "  MGEMM {:<8} m={m} nblk={n_blocks} n_out={n_out}: max_abs={max_abs:.3e}",
        qt.name()
    );
}

#[test]
fn gemv_all_formats_vs_scalar_reference() {
    if !have_avx512() {
        // degradation contract: unsupported, never a panic / wrong result
        let w = [0u8; 66 * 2];
        let x = [0.0f32; 512];
        let mut y = [0.0f32; 2];
        let e = expert_gemv(KernelFmt::IQ2_XXS, &w, &x, &mut y).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::Unsupported);
        println!("  kernel lib unavailable: degradation contract OK");
        return;
    }
    println!("G-3a GEMV (M=1) vs dequant.rs + scalar dot:");
    let fmts = [
        (QuantType::Q2_K, KernelFmt::Q2_K),
        (QuantType::IQ2_XXS, KernelFmt::IQ2_XXS),
        (QuantType::IQ2_XS, KernelFmt::IQ2_XS),
        (QuantType::IQ3_XXS, KernelFmt::IQ3_XXS),
        (QuantType::IQ1_S, KernelFmt::IQ1_S),
        (QuantType::IQ2_S, KernelFmt::IQ2_S),
    ];
    for (qt, fmt) in fmts {
        check_gemv(qt, fmt, 1, 16, 0x5150_0000_0000_0001 + qt as u64);
        check_gemv(qt, fmt, 2, 32, 0x5150_0000_0000_0002 + qt as u64);
        check_gemv(qt, fmt, 20, 64, 0x5150_0000_0000_0003 + qt as u64); // real n_in=5120
    }
}

#[test]
fn mgemm_all_formats_all_m_vs_scalar_reference() {
    if !have_avx512() {
        let w = [0u8; 66 * 2];
        let x = [0.0f32; 512];
        let mut y = [0.0f32; 4];
        let e = expert_mgemm(KernelFmt::IQ2_XXS, &w, &x, 512, &mut y, 2).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::Unsupported);
        println!("  kernel lib unavailable: mgemm degradation contract OK");
        return;
    }
    println!("G-3a MGEMM (M=2..8) vs dequant.rs + scalar dot:");
    let fmts = [
        (QuantType::Q2_K, KernelFmt::Q2_K),
        (QuantType::IQ2_XXS, KernelFmt::IQ2_XXS),
        (QuantType::IQ2_XS, KernelFmt::IQ2_XS),
        (QuantType::IQ3_XXS, KernelFmt::IQ3_XXS),
        (QuantType::IQ1_S, KernelFmt::IQ1_S),
        (QuantType::IQ2_S, KernelFmt::IQ2_S),
    ];
    for (qt, fmt) in fmts {
        for m in [2usize, 3, 4, 5, 6, 7, 8] {
            check_mgemm(qt, fmt, 2, 16, m, 0x4d47_0000_0000_0000 + qt as u64);
        }
    }
}

#[test]
fn kernel_gemv_validation_and_shape_errors() {
    if !have_avx512() {
        return;
    }
    // n_in not a multiple of 256 -> InvalidInput
    let w = [0u8; 66 * 2];
    let x = [0.0f32; 511];
    let mut y = [0.0f32; 2];
    assert!(expert_gemv(KernelFmt::IQ2_XXS, &w, &x, &mut y).is_err());
    // w length mismatch -> InvalidInput
    let x = [0.0f32; 512];
    let mut y = [0.0f32; 2];
    assert!(expert_gemv(KernelFmt::IQ2_XXS, &w, &x, &mut y).is_err()); // w too short for 2 rows
                                                                       // mgemm m out of range -> InvalidInput
    let mut y4 = [0.0f32; 4];
    assert!(expert_mgemm(KernelFmt::IQ2_XXS, &w, &x, 512, &mut y4, 1).is_err());
    assert!(expert_mgemm(KernelFmt::IQ2_XXS, &w, &x, 512, &mut y4, 9).is_err());
}

#[test]
fn kernel_fmt_index_round_trip() {
    for (qt, fmt) in [
        (QuantType::Q2_K, KernelFmt::Q2_K),
        (QuantType::IQ2_XXS, KernelFmt::IQ2_XXS),
        (QuantType::IQ2_XS, KernelFmt::IQ2_XS),
        (QuantType::IQ3_XXS, KernelFmt::IQ3_XXS),
        (QuantType::IQ1_S, KernelFmt::IQ1_S),
        (QuantType::IQ2_S, KernelFmt::IQ2_S),
    ] {
        assert_eq!(fmt.as_i32(), qt as i32);
        assert_eq!(KernelFmt::from_quant_index(qt as i32), Some(fmt));
        assert_eq!(fmt.block_bytes(), qt.block_bytes());
    }
    // non-kernel formats map to None
    assert_eq!(KernelFmt::from_quant_index(0), None); // F32
    assert_eq!(KernelFmt::from_quant_index(8), None); // Q8_0
    assert_eq!(KernelFmt::from_quant_index(13), None); // Q5_K
}

// ------------------------------------------------------- dispatch wrapper
// The beast-native quant/gemv.rs glue (expert_matmul / expert_mgemm) that
// moe::expert_ffn calls. These verify the WRAPPER, not the kernel numerics
// (G-3a above does that): the fallback is a bit-exact pass-through for
// non-kernel formats, and kernel formats produce finite results close to the
// scalar matmul (the kernel consumes fp32 activations; matmul quantizes them
// to Q8_K — a small, G1-gated difference, so a loose cosine bound is used).

/// Build a synthetic slab + activation for a kernel format (bounded scales).
fn synth(qt: QuantType, n_blocks: usize, n_out: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let n_in = n_blocks * 256;
    let row_bytes = n_blocks * qt.block_bytes();
    let mut s = seed;
    let mut w = vec![0u8; n_out * row_bytes];
    lcg_fill(&mut w, &mut s);
    bound_scales(qt, &mut w);
    let x: Vec<f32> = (0..n_in).map(|_| prand(&mut s)).collect();
    (w, x)
}

#[test]
fn dispatch_kernel_formats_finite_and_close_to_matmul() {
    if !have_avx512() {
        return; // kernel off: expert_matmul is the scalar matmul (covered below)
    }
    for qt in [
        QuantType::Q2_K,
        QuantType::IQ2_XXS,
        QuantType::IQ2_XS,
        QuantType::IQ3_XXS,
        QuantType::IQ1_S,
        QuantType::IQ2_S,
    ] {
        let (w, x) = synth(qt, 2, 64, 0x4449_0000_0000_0000 + qt as u64);
        let n_out = 64;
        let n_in = 512;
        let mut yk = vec![0.0f32; n_out];
        expert_matmul(qt, &w, n_out, n_in, &x, &mut yk).expect("expert_matmul");
        let mut ys = vec![0.0f32; n_out];
        matmul(qt, &w, n_out, n_in, &x, &mut ys).expect("matmul");
        assert!(
            yk.iter().all(|v| v.is_finite()),
            "{qt:?}: non-finite kernel output"
        );
        let cos = cosine(&yk, &ys);
        assert!(
            cos >= 0.99,
            "{qt:?}: dispatch cosine {cos} < 0.99 vs scalar matmul"
        );
    }
}

#[test]
fn dispatch_non_kernel_format_is_bit_exact_passthrough() {
    // Q8_0 has no kernel: expert_matmul must equal matmul bit-for-bit (the
    // slow-but-correct fallback guarantee). Bound d so both paths stay finite.
    let qt = QuantType::Q8_0;
    let n_blocks = 2;
    let n_out = 16;
    let n_in = n_blocks * 32; // Q8_0 block_elems = 32
    let row_bytes = n_blocks * qt.block_bytes();
    let mut s = 0x5138_0000_0000_0000u64;
    let mut w = vec![0u8; n_out * row_bytes];
    lcg_fill(&mut w, &mut s);
    for blk in w.chunks_exact_mut(qt.block_bytes()) {
        blk[0..2].copy_from_slice(&f32_to_fp16(0.5).to_le_bytes());
    }
    let x: Vec<f32> = (0..n_in).map(|_| prand(&mut s)).collect();
    let mut y1 = vec![0.0f32; n_out];
    let mut y2 = vec![0.0f32; n_out];
    expert_matmul(qt, &w, n_out, n_in, &x, &mut y1).expect("expert_matmul Q8_0");
    matmul(qt, &w, n_out, n_in, &x, &mut y2).expect("matmul Q8_0");
    assert_eq!(
        y1, y2,
        "Q8_0 (non-kernel) dispatch must be bit-exact vs matmul"
    );
}

#[test]
fn dispatch_mgemm_close_to_rowwise_matmul() {
    if !have_avx512() {
        return;
    }
    let qt = QuantType::IQ2_S;
    let (n_blocks, n_out, m) = (2usize, 32usize, 4usize);
    let n_in = n_blocks * 256;
    let row_bytes = n_blocks * qt.block_bytes();
    let mut s = 0x4d47_0000_0000_0001u64;
    let mut w = vec![0u8; n_out * row_bytes];
    lcg_fill(&mut w, &mut s);
    bound_scales(qt, &mut w);
    let ld_x = n_in;
    let x: Vec<f32> = (0..m * ld_x).map(|_| prand(&mut s)).collect();
    let mut yk = vec![0.0f32; m * n_out];
    dispatch_mgemm(qt, &w, n_out, n_in, &x, ld_x, &mut yk, m).expect("expert_mgemm");
    // reference: m independent scalar matmuls
    let mut ys = vec![0.0f32; m * n_out];
    for mi in 0..m {
        matmul(
            qt,
            &w,
            n_out,
            n_in,
            &x[mi * ld_x..mi * ld_x + n_in],
            &mut ys[mi * n_out..(mi + 1) * n_out],
        )
        .expect("matmul");
    }
    assert!(
        yk.iter().all(|v| v.is_finite()),
        "mgemm dispatch non-finite"
    );
    let cos = cosine(&yk, &ys);
    assert!(
        cos >= 0.99,
        "mgemm dispatch cosine {cos} < 0.99 vs rowwise matmul"
    );
}
