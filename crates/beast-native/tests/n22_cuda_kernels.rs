//! N2-2 Step 1 GATE G-1a — standalone numerical parity of the RTX 2070 sm_75
//! CUDA dense quant-GEMV pack (`native/cuda-sm75`) against the N1 scalar
//! reference `quant/matmul.rs::matmul` (the G1-verified engine compute path).
//!
//! Hermetic: no model, no network — synthetic weights + activations only. For
//! every one of the 5 DENSE formats (Q8_0, Q6_K, Q5_K, BF16, F32):
//!   - the CUDA kernel reproduces matmul.rs's per-format activation
//!     quantization + dot structure; integer paths (Q8_0 sumi, Q5_K/Q6_K
//!     aux8/aux16/aux32) are EXACT, so the ONLY difference is the f32
//!     accumulation reordering between the CUDA parallel reduction and the
//!     scalar sequential dot (~1e-6 relative);
//!   - G1v2 KERNEL-LEVEL GATE (ADR-0005 §1, strict correctness proof vs the
//!     spec-exact scalar reference): zero NaN/Inf, cosine >= 0.999999,
//!     max relative error <= 1e-5, top-1 (argmax) agreement. The current
//!     dp4a-bit-exact pack passes trivially (bit-identical); the Step-2 FAST
//!     (reorder-tolerant) pack must ALSO meet these bounds (its G-1a parity
//!     measured ~1e-7 max_rel / cosine 1.0). A real bug — wrong block offset /
//!     mask / sign / scale — gives O(output) error, far above the reorder
//!     noise; the actual deltas are printed so they are inspectable);
//!   - random weight bytes cannot poison the comparison: the fp16 d/dmin fields
//!     are bounded to finite values per format (Q8_0 d@0, Q5_K d@0+dmin@2,
//!     Q6_K d@208), same recipe as step3_kernels.rs bound_scales.
//!
//! Degrades honestly: when the CUDA lib / sm_75 device is unavailable
//! (cuda_have_device() false), the numerical body is skipped and the
//! Unsupported degradation contract is checked instead.
//!
//! Copyright (c) the beast-runtime authors; MIT license (see LICENSES.md).

use beast_ffi::{cuda_gemv, cuda_have_device, cuda_set_bit_exact, CudaFmt};
use beast_native::quant::{f32_to_fp16, matmul, QuantType};

/// Deterministic LCG byte fill (same recipe as the matmul/dequant/step3 tests).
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
/// inf/NaN and poison the comparison. Offsets: Q8_0 d@0; Q5_K d@0 + dmin@2;
/// Q6_K d@208 (QL[128]@0, QH[64]@128, scales[16]@192, d@208).
fn bound_scales_dense(fmt: CudaFmt, w: &mut [u8]) {
    let d_bits = f32_to_fp16(0.5).to_le_bytes();
    let dmin_bits = f32_to_fp16(0.25).to_le_bytes();
    // (block stride, fp16 d offset, fp16 dmin offset or usize::MAX for none).
    // Index-based (not chunks_exact_mut — clippy flags a constant chunk size).
    let (stride, d_off, dmin_off) = match fmt {
        CudaFmt::Q8_0 => (34usize, 0usize, usize::MAX),
        CudaFmt::Q5_K => (176usize, 0usize, 2usize),
        CudaFmt::Q6_K => (210usize, 208usize, usize::MAX),
        CudaFmt::F32 | CudaFmt::BF16 => return, // no fp16 scale fields
    };
    let mut off = 0usize;
    while off + stride <= w.len() {
        w[off + d_off..off + d_off + 2].copy_from_slice(&d_bits);
        if dmin_off != usize::MAX {
            w[off + dmin_off..off + dmin_off + 2].copy_from_slice(&dmin_bits);
        }
        off += stride;
    }
}

/// Synthetic weight bytes for one format: random finite payload + bounded fp16
/// scales. F32/BF16 carry random finite values directly (no block scales).
fn gen_weights(fmt: CudaFmt, n_out: usize, n_in: usize, seed: &mut u64) -> Vec<u8> {
    match fmt {
        CudaFmt::F32 => {
            let mut w = Vec::with_capacity(n_out * n_in * 4);
            for _ in 0..(n_out * n_in) {
                w.extend_from_slice(&prand(seed).to_le_bytes());
            }
            w
        }
        CudaFmt::BF16 => {
            use beast_native::quant::f32_to_bf16_bits;
            let mut w = Vec::with_capacity(n_out * n_in * 2);
            for _ in 0..(n_out * n_in) {
                w.extend_from_slice(&f32_to_bf16_bits(prand(seed)).to_le_bytes());
            }
            w
        }
        CudaFmt::Q8_0 => {
            let mut w = vec![0u8; n_out * (n_in / 32) * 34];
            lcg_fill(&mut w, seed);
            bound_scales_dense(fmt, &mut w);
            w
        }
        CudaFmt::Q5_K => {
            let mut w = vec![0u8; n_out * (n_in / 256) * 176];
            lcg_fill(&mut w, seed);
            bound_scales_dense(fmt, &mut w);
            w
        }
        CudaFmt::Q6_K => {
            let mut w = vec![0u8; n_out * (n_in / 256) * 210];
            lcg_fill(&mut w, seed);
            bound_scales_dense(fmt, &mut w);
            w
        }
    }
}

/// QuantType for the scalar `matmul` reference (matches the CudaFmt).
fn scalar_qt(fmt: CudaFmt) -> QuantType {
    match fmt {
        CudaFmt::F32 => QuantType::F32,
        CudaFmt::Q8_0 => QuantType::Q8_0,
        CudaFmt::Q5_K => QuantType::Q5_K,
        CudaFmt::Q6_K => QuantType::Q6_K,
        CudaFmt::BF16 => QuantType::BF16,
    }
}

struct Metrics {
    max_abs: f32,
    max_rel: f32,
    cosine: f64,
    top1_agree: bool,
    nan_inf: bool,
}

fn compare(y_ref: &[f32], y_cuda: &[f32]) -> Metrics {
    let mut max_abs = 0.0f32;
    let mut max_abs_ref = 1e-30f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut nan_inf = false;
    for i in 0..y_ref.len() {
        let (a, b) = (y_ref[i], y_cuda[i]);
        if !a.is_finite() || !b.is_finite() {
            nan_inf = true;
        }
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        if a.abs() > max_abs_ref {
            max_abs_ref = a.abs();
        }
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
    }
    let cosine = dot / (na.sqrt() * nb.sqrt());
    let top1_agree = y_ref
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
        .map(|(i, _)| i)
        == y_cuda
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .map(|(i, _)| i);
    Metrics {
        max_abs,
        max_rel: max_abs / max_abs_ref,
        cosine,
        top1_agree,
        nan_inf,
    }
}

/// One format's parity check: scalar matmul vs CUDA gemv on identical inputs.
fn check_format(fmt: CudaFmt, n_out: usize, n_in: usize, seed: u64) -> Metrics {
    let mut seed = seed;
    let w = gen_weights(fmt, n_out, n_in, &mut seed);
    let mut x = vec![0.0f32; n_in];
    for v in x.iter_mut() {
        *v = prand(&mut seed) * 2.0; // rmsnorm-ish bounded activations
    }
    let qt = scalar_qt(fmt);
    let mut y_ref = vec![0.0f32; n_out];
    matmul(qt, &w, n_out, n_in, &x, &mut y_ref).expect("scalar matmul ref");
    let mut y_cuda = vec![0.0f32; n_out];
    cuda_gemv(fmt, &w, &x, &mut y_cuda).expect("cuda gemv");
    compare(&y_ref, &y_cuda)
}

fn assert_parity(fmt: CudaFmt, m: &Metrics) {
    // G1v2 KERNEL-LEVEL GATE (ADR-0005 §1): strict correctness proof vs the
    // spec-exact scalar reference — max_rel <= 1e-5, cosine >= 0.999999,
    // zero NaN/Inf. The dp4a-bit-exact pack passes trivially (bit-identical,
    // max_rel 0 / cosine 1); the Step-2 FAST reorder-tolerant pack must meet
    // the same bounds (its G-1a parity measured ~1e-7 max_rel / cosine 1.0).
    let name = fmt.name();
    assert!(
        !m.nan_inf,
        "{name}: NaN/Inf in CUDA or scalar output (zero required)"
    );
    assert!(
        m.cosine >= 0.999999,
        "{name}: cosine {:.9} < 0.999999 (G1v2 kernel gate)",
        m.cosine
    );
    assert!(
        m.top1_agree,
        "{name}: top-1 (argmax) disagrees between scalar and CUDA"
    );
    // relative error vs the output magnitude: the G1v2 kernel bound is 1e-5.
    // Reorder noise is ~1e-7..1e-6 relative; a real bug is O(output).
    assert!(
        m.max_rel <= 1e-5,
        "{name}: max_rel {:.3e} > 1e-5 (G1v2 kernel gate; max_abs {:.3e})",
        m.max_rel,
        m.max_abs
    );
}

#[test]
fn cuda_gemv_parity_all_formats() {
    if !cuda_have_device() {
        // Degrade honestly: no CUDA lib / no sm_75 device — verify the
        // Unsupported contract instead of the numerical body.
        let w = vec![0u8; 32 * 4];
        let x = vec![0.0f32; 8];
        let mut y = vec![0.0f32; 32];
        let e = cuda_gemv(CudaFmt::F32, &w, &x, &mut y).unwrap_err();
        assert_eq!(
            e.kind(),
            std::io::ErrorKind::Unsupported,
            "no-device path must return Unsupported, got {e:?}"
        );
        eprintln!("SKIP numerical body: no sm_75 device / CUDA lib (degradation contract OK)");
        return;
    }

    // Pin the FAST pack explicitly: this test is the G1v2 KERNEL gate for
    // the fast reorder-tolerant pack (the opt-in `--fast-kernels` mode).
    // The process default is now the bit-exact pack (N3-1 Step 2 owner
    // decision 2026-12-22); the exact pack's bit-identity is pinned
    // separately in gpu.rs via the per-call `gemv_exact` variants. Setting
    // the mode here keeps this gate independent of the process default.
    cuda_set_bit_exact(false);

    // Real dense geometry: n_in = 5120 (n_embd, a multiple of 32 and 256),
    // n_out = 256 (small for speed; enough spread for top-1/cosine).
    const N_OUT: usize = 256;
    const N_IN: usize = 5120;
    let fmts = [
        CudaFmt::F32,
        CudaFmt::BF16,
        CudaFmt::Q8_0,
        CudaFmt::Q5_K,
        CudaFmt::Q6_K,
    ];
    let mut all = Vec::new();
    for (i, &fmt) in fmts.iter().enumerate() {
        let m = check_format(fmt, N_OUT, N_IN, 0xC0DE_2026 + i as u64);
        println!(
            "{:6} n_out={N_OUT} n_in={N_IN}: max_abs={:.3e} max_rel={:.3e} cosine={:.8} top1={} nan_inf={}",
            fmt.name(),
            m.max_abs,
            m.max_rel,
            m.cosine,
            m.top1_agree,
            m.nan_inf
        );
        assert_parity(fmt, &m);
        all.push(m);
    }
    // A second geometry (attn_output_b-like: n_in=8192, n_out=512) to exercise
    // a different block count + the Q6_K output-head shape family.
    let m2 = check_format(CudaFmt::Q6_K, 512, 8192, 0xF00D_BEEF);
    println!(
        "Q6_K  n_out=512 n_in=8192: max_abs={:.3e} max_rel={:.3e} cosine={:.8} top1={} nan_inf={}",
        m2.max_abs, m2.max_rel, m2.cosine, m2.top1_agree, m2.nan_inf
    );
    assert_parity(CudaFmt::Q6_K, &m2);
    let _ = all;
}

#[test]
fn cuda_gemv_geometry_validation() {
    // Geometry errors must be InvalidInput (y untouched), never a panic — on
    // any target (the validation is in the safe wrapper, ahead of the FFI).
    let w = vec![0u8; 16];
    let x = vec![0.0f32; 8];
    let mut y = vec![0.0f32; 4];
    // Q8_0 with n_in=8 is not a multiple of 32 -> InvalidInput
    let e = cuda_gemv(CudaFmt::Q8_0, &w, &x, &mut y).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput);
    // w.len() mismatch -> InvalidInput
    let xf = vec![0.0f32; 32];
    let e2 = cuda_gemv(CudaFmt::Q8_0, &w, &xf, &mut y).unwrap_err();
    assert_eq!(e2.kind(), std::io::ErrorKind::InvalidInput);
}
