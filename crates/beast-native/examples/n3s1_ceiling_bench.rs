//! N3-2 Step 1 STANDALONE ceiling bench — the Q8_K-activation AVX-512
//! VNNI/VBMI routed-expert pack vs the scalar `quant::matmul` control.
//!
//! GATE (owner spec): in-RAM DDR5 streaming with the working set >> the 96 MB
//! 3D V-Cache, interleaved control->candidate trials (>= 6 medians), nonzero
//! finite checksums, pinned 8-core dispatch. Target: >= 44 GB/s (~75% of the
//! 58.75 GB/s measured DDR5 ceiling) on IQ2_S and IQ2_XXS, the two formats
//! carrying 66.2% of routed-expert bytes.
//!
//! Slab default 1 GiB (10.7x L3): at 256 MB the slab is only ~2.7x L3 and
//! measured partial L3 assist (Q2_K trials oscillated 45-70 GB/s, >100% of
//! the ceiling between trials); at 1 GiB the streaming rate is stable at the
//! ceiling (verified 2026-12-23).
//!
//! GB/s counts WEIGHT bytes streamed per second (the activation vector is
//! ~20 KB, reused across every row and re-quantized per call by BOTH paths —
//! matmul quantizes internally, the kernel dispatch quantizes internally via
//! the same ground-truth `quantize_row_q8_k`).
//!
//! The weight slab is LCG-filled with the fp16 `d`/`dmin` fields bounded to
//! finite values (same recipe as the parity tests) so checksums stay finite;
//! every other byte is random — the decode path sees real-shaped data.
//!
//! Determinism note: both paths are row-chunked across up to 8 scoped threads
//! with per-row reduction order unchanged by chunking (the ops::threads
//! contract) — the control and candidate checksums MUST match bit-for-bit
//! (the pack is bit-exact vs matmul); the bench asserts it.
//!
//! Usage: cargo run --release -p beast-native --example n3s1_ceiling_bench
//!        [--mb 256] [--trials 7] [--fmt IQ2_S,IQ2_XXS,...]
//!
//! Copyright (c) the beast-runtime authors; MIT license (see LICENSES.md).

use beast_native::quant::{expert_matmul_q8k, f32_to_fp16, matmul, QuantType};
use std::time::Instant;

/// Measured DDR5 ceiling (PLAN.md: 58.75 GB/s, N2-0 era measurement).
const DDR5_CEILING_GBPS: f64 = 58.75;
/// The owner's ship criterion for IQ2_S + IQ2_XXS.
const TARGET_GBPS: f64 = 44.0;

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
    let x = ((*seed >> 40) as f32) / (1u32 << 24) as f32;
    x * 2.0 - 1.0
}

/// Bound the fp16 d/dmin fields of every block (finite scales; same recipe as
/// the parity tests). Offsets per format: d @0 (IQ*), d @80 + dmin @82 (Q2_K).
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

fn checksum(y: &[f32]) -> f64 {
    let mut s = 0.0f64;
    for &v in y {
        s += (v as f64).abs();
    }
    s
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn run_format(qt: QuantType, slab_mb: usize, trials: usize) {
    // Real gate/up geometry: K=5120 (20 QK_K blocks), 2304 output features per
    // expert; the slab spans many "experts" worth of rows so the working set
    // defeats the 96 MB L3.
    let n_in = 5120usize;
    let row_bytes = (n_in / 256) * qt.block_bytes();
    let n_out = (slab_mb * 1024 * 1024) / row_bytes;
    let w_len = n_out * row_bytes;

    let mut seed = 0xA351_B300_0000_0001u64;
    let mut w = vec![0u8; w_len];
    lcg_fill(&mut w, &mut seed);
    bound_scales(qt, &mut w);
    let mut x = vec![0.0f32; n_in];
    for v in x.iter_mut() {
        *v = prand(&mut seed);
    }
    let mut y = vec![0.0f32; n_out];

    // warmup (page first-touch + clock ramp), discarded — ~0.3 s per path so
    // the clock state is settled and IDENTICAL for control and candidate
    let tw = Instant::now();
    while tw.elapsed().as_secs_f64() < 0.3 {
        matmul(qt, &w, n_out, n_in, &x, &mut y).expect("control warmup");
    }
    let warm_cs = checksum(&y);
    let tw = Instant::now();
    while tw.elapsed().as_secs_f64() < 0.3 {
        expert_matmul_q8k(qt, &w, n_out, n_in, &x, &mut y).expect("kernel warmup");
    }
    let kern_cs = checksum(&y);
    assert!(
        warm_cs > 0.0 && warm_cs.is_finite() && (warm_cs.to_bits() == kern_cs.to_bits()),
        "warmup checksums: control {warm_cs} vs kernel {kern_cs} (must be equal, finite, nonzero)"
    );

    let mut ctrl = Vec::with_capacity(trials);
    let mut cand = Vec::with_capacity(trials);
    let mut cs_pairs: Vec<(f64, f64)> = Vec::with_capacity(trials);
    for _t in 0..trials {
        // interleaved: control then candidate, same slab + activations
        let t0 = Instant::now();
        matmul(qt, &w, n_out, n_in, &x, &mut y).expect("control");
        let dt = t0.elapsed().as_secs_f64();
        ctrl.push(w_len as f64 / dt / 1e9);
        let cs_ctrl = checksum(&y);

        let t0 = Instant::now();
        expert_matmul_q8k(qt, &w, n_out, n_in, &x, &mut y).expect("kernel");
        let dt = t0.elapsed().as_secs_f64();
        cand.push(w_len as f64 / dt / 1e9);
        let cs_cand = checksum(&y);

        assert!(
            cs_ctrl > 0.0 && cs_ctrl.is_finite(),
            "control checksum invalid: {cs_ctrl}"
        );
        assert!(
            cs_cand.to_bits() == cs_ctrl.to_bits(),
            "kernel checksum {cs_cand} != control {cs_ctrl} (pack must be bit-exact)"
        );
        cs_pairs.push((cs_ctrl, cs_cand));
    }
    let cs_cand = cs_pairs[trials - 1].1;

    let mc = median(ctrl.clone());
    let mk = median(cand.clone());
    println!(
        "         trials: ctrl [{}] | kernel [{}]",
        ctrl.iter()
            .map(|v| format!("{v:.1}"))
            .collect::<Vec<_>>()
            .join(" "),
        cand.iter()
            .map(|v| format!("{v:.1}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let pct = mk / DDR5_CEILING_GBPS * 100.0;
    let spread = |v: &Vec<f64>| -> (f64, f64) {
        (
            v.iter().cloned().fold(f64::INFINITY, f64::min),
            v.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        )
    };
    let (c_lo, c_hi) = spread(&ctrl);
    let (k_lo, k_hi) = spread(&cand);
    println!(
        "{:<8} slab={:>4} MiB n_out={n_out:>7} K=5120 | control med {:>7.2} GB/s [{:.2}, {:.2}] | \
         KERNEL med {:>7.2} GB/s [{:.2}, {:.2}] | speedup {:>5.2}x | {:>5.1}% of ceiling | checksum {:.4e}",
        qt.name(),
        slab_mb,
        mc,
        c_lo,
        c_hi,
        mk,
        k_lo,
        k_hi,
        mk / mc,
        pct,
        cs_cand
    );
    if (qt == QuantType::IQ2_S || qt == QuantType::IQ2_XXS) && mk >= TARGET_GBPS {
        println!(
            "         ^ IQ2_S/IQ2_XXS GATE: {:.2} >= {TARGET_GBPS} GB/s PASS",
            mk
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut slab_mb = 1024usize;
    let mut trials = 7usize;
    let mut fmts: Vec<QuantType> = vec![
        QuantType::IQ2_S,
        QuantType::IQ2_XXS,
        QuantType::IQ3_XXS,
        QuantType::IQ1_S,
        QuantType::IQ2_XS,
        QuantType::Q2_K,
    ];
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mb" => {
                slab_mb = args[i + 1].parse().expect("--mb <n>");
                i += 2;
            }
            "--trials" => {
                trials = args[i + 1].parse().expect("--trials <n>");
                i += 2;
            }
            "--fmt" => {
                let list: Vec<&str> = args[i + 1].split(',').collect();
                fmts = list
                    .iter()
                    .map(|s| match *s {
                        "IQ2_S" => QuantType::IQ2_S,
                        "IQ2_XXS" => QuantType::IQ2_XXS,
                        "IQ2_XS" => QuantType::IQ2_XS,
                        "IQ3_XXS" => QuantType::IQ3_XXS,
                        "IQ1_S" => QuantType::IQ1_S,
                        "Q2_K" => QuantType::Q2_K,
                        other => panic!("unknown format {other}"),
                    })
                    .collect();
                i += 2;
            }
            other => panic!("unknown arg {other}"),
        }
    }
    println!(
        "N3-2 Step 1 ceiling bench: slab {slab_mb} MiB, {trials} interleaved \
         control->candidate trials (median), 8-core row-chunked dispatch pinned to \
         physical cores (bn_q8k_pin_self), weight-bytes GB/s."
    );
    println!("ceiling = {DDR5_CEILING_GBPS} GB/s (measured DDR5), target = {TARGET_GBPS} GB/s on IQ2_S+IQ2_XXS.");
    for qt in fmts {
        run_format(qt, slab_mb, trials);
    }
}
