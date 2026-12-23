//! N3-1 Step 3 gate — the fused sub-block executor (`DenseStream`) is
//! NUMERICALLY INVISIBLE vs the legacy per-call resident GEMV path:
//!
//!   1. `run`/`enqueue`+`fetch` (shared input, several formats, the
//!      input-sharing dedup) reproduces `DeviceTensor::gemv` BIT-FOR-BIT in
//!      BOTH kernel modes (exact + fast);
//!   2. `enqueue_dev` (the o-proj wo_a -> wo_b device chain) reproduces the
//!      legacy host round-trip (D2H outputs -> H2D input) bit-for-bit;
//!   3. the per-(input, format) quant dedup is CORRECT across interleaved
//!      inputs (a stale act slot would surface as a wrong c output).
//!
//! The fusion contract (same kernels, same activation bytes, one H2D/D2H +
//! sync per sub-block) means any wiring bug — wrong slice order, wrong
//! offsets, a dedup hitting the wrong input — shows up here as a bit delta
//! far above zero, long before the model-level SHA anchor.
//!
//! Degrades honestly: without the CUDA lib / sm_75 device the numerical body
//! is skipped and the Unsupported degradation contract is checked instead.
//!
//! Copyright (c) the beast-runtime authors; MIT license (see LICENSES.md).

use beast_ffi::cuda::{have_device, set_bit_exact, with_dense_stream, CudaFmt, DeviceTensor, Item};
use beast_native::quant::{f32_to_fp16, QuantType};

/// BIT-pattern equality (NaN-safe: the random BF16/F32 weights can produce
/// NaN outputs; == would fail on NaN != NaN while the bits are identical —
/// and bit-equality is the actual fusion contract).
fn assert_bit_eq(what: &str, left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len(), "{what}: length");
    for (i, (a, b)) in left.iter().zip(right.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}: elem {i} ({a:?} vs {b:?})"
        );
    }
}
/// Deterministic LCG byte fill (same recipe as the n22/step3 tests).
fn lcg_fill(buf: &mut [u8], seed: &mut u64) {
    for b in buf.iter_mut() {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1013904223);
        *b = (*seed >> 33) as u8;
    }
}

/// Deterministic f32 in [-1, 1).
fn prand(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1013904223);
    let x = ((*seed >> 40) as f32) / (1u32 << 24) as f32;
    x * 2.0 - 1.0
}

/// Bound the fp16 d/dmin fields of every block so random bytes cannot decode
/// to inf/NaN (same recipe as n22_cuda_kernels.rs::bound_scales_dense).
fn bound_scales(fmt: CudaFmt, w: &mut [u8]) {
    let d_bits = f32_to_fp16(0.5).to_le_bytes();
    let dmin_bits = f32_to_fp16(0.25).to_le_bytes();
    let (stride, d_off, dmin_off) = match fmt {
        CudaFmt::Q8_0 => (34, 0, usize::MAX),
        CudaFmt::Q5_K => (176, 0, 2),
        CudaFmt::Q6_K => (210, 208, usize::MAX),
        _ => return, // F32/BF16 have no fp16 scale fields
    };
    let mut i = d_off;
    while i < w.len() {
        w[i..i + 2].copy_from_slice(&d_bits);
        if dmin_off != usize::MAX {
            w[i + dmin_off..i + dmin_off + 2].copy_from_slice(&dmin_bits);
        }
        i += stride;
    }
}

/// Random Q8_0/BF16/F32 weight bytes for `fmt` at `n_rows x n_cols`.
fn rand_weights(fmt: CudaFmt, n_rows: usize, n_cols: usize, seed: &mut u64) -> Vec<u8> {
    let len = n_rows * fmt.row_bytes(n_cols);
    let mut w = vec![0u8; len];
    lcg_fill(&mut w, seed);
    bound_scales(fmt, &mut w);
    w
}

fn rand_x(n: usize, seed: &mut u64) -> Vec<f32> {
    (0..n).map(|_| prand(seed)).collect()
}

/// Single sequential entry: the kernel MODE is a process-wide global, so the
/// mode-flipping test and the mode-agnostic comparisons must not interleave
/// (cargo runs #[test] fns in parallel threads within one binary).
#[test]
fn fused_stream_gates() {
    fused_subblocks_are_bit_identical_to_legacy_gemv();
    enqueue_dev_chain_matches_host_roundtrip();
    quant_dedup_is_correct_across_interleaved_inputs();
}

fn fused_subblocks_are_bit_identical_to_legacy_gemv() {
    if !have_device() {
        // Degradation contract: no device -> no stream, honest Unsupported.
        assert!(with_dense_stream(|_s| Ok(())).is_err());
        return;
    }

    // Small geometry, block-aligned n_in (Q8_0: 32, Q5_K/Q6_K: 256).
    let (n_in, n_out) = (512usize, 96usize);
    let fmts = [CudaFmt::Q8_0, CudaFmt::BF16, CudaFmt::F32];

    // Run BOTH modes sequentially inside ONE test fn (the mode is a
    // process-wide global; no other test in this binary touches it).
    for exact in [true, false] {
        set_bit_exact(exact);

        let mut seed = 0x5EED_1234_5678_9ABCu64 ^ (exact as u64);
        let x = rand_x(n_in, &mut seed);
        let mut devs: Vec<DeviceTensor> = Vec::new();
        let mut legacy: Vec<Vec<f32>> = Vec::new();
        for fmt in fmts {
            let w = rand_weights(fmt, n_out, n_in, &mut seed);
            let dev = DeviceTensor::upload(fmt, n_out, n_in, &w).expect("upload");
            let mut y = vec![0.0f32; n_out];
            dev.gemv(&x, &mut y).expect("legacy gemv");
            legacy.push(y);
            devs.push(dev);
        }

        // Fused: one sub-block, three items sharing x (the input-sharing
        // fusion: Q8_0 + BF16 + F32 quants deduped per format).
        let mut f0 = vec![0.0f32; n_out];
        let mut f1 = vec![0.0f32; n_out];
        let mut f2 = vec![0.0f32; n_out];
        with_dense_stream(|s| {
            let items = [
                Item { w: &devs[0], x: &x },
                Item { w: &devs[1], x: &x },
                Item { w: &devs[2], x: &x },
            ];
            s.run(&items, &mut [&mut f0, &mut f1, &mut f2])
        })
        .expect("fused run");
        let fused = [f0, f1, f2];

        for (i, fmt) in fmts.iter().enumerate() {
            assert_bit_eq(
                &format!(
                    "fused != legacy gemv ({} mode, fmt {})",
                    if exact { "exact" } else { "fast" },
                    fmt.name()
                ),
                &legacy[i],
                &fused[i],
            );
        }
    }
    set_bit_exact(true); // restore the process default
}

fn enqueue_dev_chain_matches_host_roundtrip() {
    if !have_device() {
        assert!(with_dense_stream(|_s| Ok(())).is_err());
        return;
    }
    set_bit_exact(true);

    // The o-proj shape: two "wo_a-like" halves feeding one "wo_b-like"
    // consumer. Legacy: each half gemvs to host, the consumer gemvs the
    // concatenated host buffer. Fused: the halves write the device region,
    // the consumer reads the region span (no host round-trip).
    let (n_in, half, n_out) = (512usize, 64usize, 256usize);
    let mut seed = 0xC0FF_EE00_1234_5678u64;
    let x1 = rand_x(n_in, &mut seed);
    let x2 = rand_x(n_in, &mut seed);
    let w1 = rand_weights(CudaFmt::Q8_0, half, n_in, &mut seed);
    let w2 = rand_weights(CudaFmt::Q8_0, half, n_in, &mut seed);
    let wb = rand_weights(CudaFmt::Q8_0, n_out, 2 * half, &mut seed);
    let d1 = DeviceTensor::upload(CudaFmt::Q8_0, half, n_in, &w1).expect("upload");
    let d2 = DeviceTensor::upload(CudaFmt::Q8_0, half, n_in, &w2).expect("upload");
    let db = DeviceTensor::upload(CudaFmt::Q8_0, n_out, 2 * half, &wb).expect("upload");

    // Legacy reference (host round-trip).
    let mut h1 = vec![0.0f32; half];
    let mut h2 = vec![0.0f32; half];
    d1.gemv(&x1, &mut h1).expect("legacy h1");
    d2.gemv(&x2, &mut h2).expect("legacy h2");
    let mut concat = vec![0.0f32; 2 * half];
    concat[..half].copy_from_slice(&h1);
    concat[half..].copy_from_slice(&h2);
    let mut legacy_out = vec![0.0f32; n_out];
    db.gemv(&concat, &mut legacy_out).expect("legacy out");

    // Fused: halves into the region, consumer on the device span.
    let mut fused_out = vec![0.0f32; n_out];
    let mut o0 = vec![0.0f32; half];
    let mut o1 = vec![0.0f32; half];
    with_dense_stream(|s| {
        s.enqueue(&Item { w: &d1, x: &x1 })?;
        s.enqueue(&Item { w: &d2, x: &x2 })?;
        s.enqueue_dev(&db, 0, 2 * half)?;
        s.fetch(&mut [&mut o0, &mut o1, &mut fused_out])
    })
    .expect("fused chain");

    // The region's half outputs must equal the legacy host halves too.
    assert_bit_eq("region half 1 != legacy", &o0, &h1);
    assert_bit_eq("region half 2 != legacy", &o1, &h2);
    assert_bit_eq(
        "enqueue_dev chain != host round-trip",
        &legacy_out,
        &fused_out,
    );
}

fn quant_dedup_is_correct_across_interleaved_inputs() {
    if !have_device() {
        assert!(with_dense_stream(|_s| Ok(())).is_err());
        return;
    }
    set_bit_exact(true);

    // a(x1), b(x2), c(x1) — same format, interleaved inputs. A dedup that
    // reuses a stale act slot would give c the x2 quantization.
    let (n_in, n_out) = (512usize, 96usize);
    let mut seed = 0x0DD1_D00D_1234_5678u64;
    let x1 = rand_x(n_in, &mut seed);
    let x2 = rand_x(n_in, &mut seed);
    let wa = rand_weights(CudaFmt::Q8_0, n_out, n_in, &mut seed);
    let wb = rand_weights(CudaFmt::Q8_0, n_out, n_in, &mut seed);
    let da = DeviceTensor::upload(CudaFmt::Q8_0, n_out, n_in, &wa).expect("upload");
    let db = DeviceTensor::upload(CudaFmt::Q8_0, n_out, n_in, &wb).expect("upload");

    let mut la = vec![0.0f32; n_out];
    let mut lb = vec![0.0f32; n_out];
    let mut lc = vec![0.0f32; n_out];
    da.gemv(&x1, &mut la).expect("legacy a");
    db.gemv(&x2, &mut lb).expect("legacy b");
    da.gemv(&x1, &mut lc).expect("legacy c");

    let mut fa = vec![0.0f32; n_out];
    let mut fb = vec![0.0f32; n_out];
    let mut fc = vec![0.0f32; n_out];
    with_dense_stream(|s| {
        s.run(
            &[
                Item { w: &da, x: &x1 },
                Item { w: &db, x: &x2 },
                Item { w: &da, x: &x1 },
            ],
            &mut [&mut fa, &mut fb, &mut fc],
        )
    })
    .expect("fused run");

    assert_bit_eq("a", &la, &fa);
    assert_bit_eq("b", &lb, &fb);
    assert_bit_eq("c (stale act slot would surface here)", &lc, &fc);
    // Sanity: the two inputs really differ (the test would be vacuous
    // otherwise).
    assert_ne!(la, lb);

    // QuantType import keeps the dependency honest (unused-otherwise guard
    // against accidental drift in the reference recipe).
    let _ = QuantType::Q8_0;
}
