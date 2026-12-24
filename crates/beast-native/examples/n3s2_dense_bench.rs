//! N3-2 Step 2 STANDALONE dense bench — Q6_K/Q5_K/Q8_0 AVX-512 VNNI/VBMI
//! pack (`dense_matmul`) vs scalar `matmul` control, in-RAM streaming.
//!
//! Slab default 1 GiB (10.7x the 96 MB 3D V-Cache; at 256 MiB partial L3
//! assist inflates rates — Step-1 post-mortem). Interleaved
//! control->candidate trials, >=6 medians, nonzero finite checksums, both
//! paths row-chunked across 8 physical-core-pinned threads (kernel dispatch
//! pins via bn_q8k_pin_self; scalar matmul uses its own 8-thread split).
//! K=5120 for all formats (real dense geometry: output head [129280x5120],
//! attn/shexp K=5120 rows). GB/s = weight bytes streamed / second.
//!
//! Ceilings reported against BOTH figures: 58.75 GB/s (PLAN.md ledger,
//! N2-0 era) and ~62 GB/s (Step-1 finding: true 8-thread streaming rate).
//!
//! Usage: cargo run --release -p beast-native --example n3s2_dense_bench
//!        [--mb 1024] [--trials 7] [--fmt Q6_K,Q5_K,Q8_0]
use beast_native::quant::{dense_matmul, f32_to_fp16, matmul, QuantType};
use std::time::Instant;

const CEIL_LEDGER: f64 = 58.75;
const CEIL_REAL: f64 = 62.0;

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
fn checksum(y: &[f32]) -> f64 {
    y.iter().map(|v| v.abs() as f64).sum()
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn run_format(qt: QuantType, slab_mb: usize, trials: usize) {
    let n_in = 5120usize;
    let row_bytes = n_in / qt.block_elems() * qt.block_bytes();
    let n_out = slab_mb * 1024 * 1024 / row_bytes;
    let w_len = n_out * row_bytes;
    let mut seed = 0xB6D2_B300_0000_0001u64;
    let mut w = vec![0u8; w_len];
    lcg_fill(&mut w, &mut seed);
    bound_scales(qt, &mut w);
    let mut x = vec![0.0f32; n_in];
    for v in x.iter_mut() {
        *v = prand(&mut seed);
    }
    let mut y = vec![0.0f32; n_out];

    let tw = Instant::now();
    while tw.elapsed().as_secs_f64() < 0.3 {
        matmul(qt, &w, n_out, n_in, &x, &mut y).expect("ctrl warm");
    }
    let cs_ctrl = checksum(&y);
    let tw = Instant::now();
    while tw.elapsed().as_secs_f64() < 0.3 {
        dense_matmul(qt, &w, n_out, n_in, &x, &mut y).expect("kern warm");
    }
    let cs_kern = checksum(&y);
    assert!(
        cs_ctrl > 0.0 && cs_ctrl.is_finite() && cs_ctrl.to_bits() == cs_kern.to_bits(),
        "warmup checksums ctrl {cs_ctrl} kern {cs_kern} (bit-exact expected)"
    );

    let mut ctrl = Vec::with_capacity(trials);
    let mut cand = Vec::with_capacity(trials);
    let mut last_checksum = 0.0f64;
    for _ in 0..trials {
        let t0 = Instant::now();
        matmul(qt, &w, n_out, n_in, &x, &mut y).expect("ctrl");
        ctrl.push(w_len as f64 / t0.elapsed().as_secs_f64() / 1e9);
        let cc = checksum(&y);
        let t0 = Instant::now();
        dense_matmul(qt, &w, n_out, n_in, &x, &mut y).expect("kern");
        cand.push(w_len as f64 / t0.elapsed().as_secs_f64() / 1e9);
        let ck = checksum(&y);
        assert!(cc > 0.0 && cc.is_finite(), "control checksum invalid {cc}");
        assert_eq!(
            ck.to_bits(),
            cc.to_bits(),
            "kernel checksum != control (bit-exact required)"
        );
        last_checksum = ck;
    }
    let mc = median(ctrl.clone());
    let mk = median(cand.clone());
    let spread = |v: &Vec<f64>| {
        (
            v.iter().cloned().fold(f64::INFINITY, f64::min),
            v.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        )
    };
    let (clo, chi) = spread(&ctrl);
    let (klo, khi) = spread(&cand);
    println!("{:<6} slab={slab_mb:>4}MiB n_out={n_out:>7} K=5120 | control med {:>7.2} GB/s [{:.2},{:.2}] | KERNEL med {:>7.2} GB/s [{:.2},{:.2}] | speedup {:>5.2}x | {:.1}% of 58.75 ledger / {:.1}% of ~62 real | checksum {:.4e}",
        qt.name(), mc, clo, chi, mk, klo, khi, mk / mc, mk / CEIL_LEDGER * 100.0, mk / CEIL_REAL * 100.0, last_checksum);
    println!(
        "         trials ctrl [{}] | kernel [{}]",
        ctrl.iter()
            .map(|v| format!("{v:.1}"))
            .collect::<Vec<_>>()
            .join(" "),
        cand.iter()
            .map(|v| format!("{v:.1}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut slab_mb = 1024usize;
    let mut trials = 7usize;
    let mut fmts = vec![QuantType::Q6_K, QuantType::Q5_K, QuantType::Q8_0];
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mb" => {
                slab_mb = args[i + 1].parse().expect("--mb");
                i += 2;
            }
            "--trials" => {
                trials = args[i + 1].parse().expect("--trials");
                i += 2;
            }
            "--fmt" => {
                fmts = args[i + 1]
                    .split(',')
                    .map(|s| match s {
                        "Q6_K" => QuantType::Q6_K,
                        "Q5_K" => QuantType::Q5_K,
                        "Q8_0" => QuantType::Q8_0,
                        other => panic!("unknown {other}"),
                    })
                    .collect();
                i += 2;
            }
            other => panic!("unknown arg {other}"),
        }
    }
    println!("N3-2 Step 2 dense bench: slab {slab_mb} MiB, {trials} interleaved control->candidate trials (median), weight-bytes GB/s, K=5120.");
    println!(
        "ceilings: {CEIL_LEDGER} GB/s ledger / {CEIL_REAL} GB/s real streaming (Step-1 finding)."
    );
    for qt in fmts {
        run_format(qt, slab_mb, trials);
    }
}
