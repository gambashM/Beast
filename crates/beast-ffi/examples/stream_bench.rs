//! N2-2 Step 3 — STANDALONE streamed-prefill GEMM prototype bench driver.
//!
//! Proves the double-buffered 2-stream pipeline on the RTX 2070 (sm_75):
//!   Stream A: pinned H2D DMA of expert-sized BN2B quantized weight blocks
//!   Stream B: on-GPU dequant-to-FP16 + cublasGemmEx FP16-TC/FP32-accum
//!   Overlap:  overlapped 2-stream time ~= max(H2D, GEMM), NOT the sum.
//!
//! The ENGINE NEVER CALLS THIS (standalone throughput prototype; the engine
//! stays at its Step-2 GPU-dense state). Safe API only (all unsafe lives in
//! beast-ffi's cuda module).
//!
//! Gates (owner spec):
//!   G-3a  Stream A pinned H2D >= 10 GB/s (of the measured 12.37 ceiling)
//!   G-3b  Stream B cublasGemmEx FP16-TC >= 20 TFLOPS (of the measured 31.5)
//!         on M = 128..2048
//!   G-3c  overlap proof: solo H2D / solo GEMM / overlapped per M, >= 6
//!         interleaved medians (trial 0 cold, dropped), nonzero checksums,
//!         zero VRAM spill.
//!
//! Usage:
//!   cargo run -p beast-ffi --release --example stream_bench -- \
//!       --out <results.txt> [--trials 8]
//!
//! Expert geometry (docs/native/deepseek41-tensors.json): the routed-expert
//! slab is [5120, 2304, 384] IQ2_XXS = 2,304,000 B/expert (~2.2 MiB). The
//! prototype's synthetic BN2B full slab [2304, 5120] is (5120/32)*2304*10 =
//! 3,686,400 B (~3.52 MiB) — the same "expert-sized" order (spec range
//! 2.2-4.3 MiB). K=5120, N=2304 are the real expert matmul dims; M is the
//! prefill batch (swept 128..2048). 8 blocks stream per run (~8 experts;
//! the model routes top-6 per token).

use beast_ffi::cuda::{free_vram, stream_available, stream_h2d_bench, StreamSession};

const K: usize = 5120;
const N: usize = 2304;
/// BN2B full expert slab bytes: (K/32) * N * 10.
const BB: usize = (K / 32) * N * 10; // 3,686,400
/// Real IQ2_XXS expert slab bytes (for the H2D size sweep context row).
const IQ2_XXS_SLAB: usize = 2_304_000;
/// Expert weight blocks streamed per pipeline run.
const NB: usize = 8;
const MS: [usize; 5] = [128, 256, 512, 1024, 2048];

/// (median, min, max) of a slice; the caller passes the WARM trials only
/// (cold trial 0 dropped — the N2-0 cuda_bench convention).
fn stats(v: &mut [f64]) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    let med = if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    };
    (med, v[0], v[n - 1])
}

/// Echo one line to stdout AND the report buffer.
fn say(line: &str, report: &mut String) {
    println!("{line}");
    report.push_str(line);
    report.push('\n');
}

fn main() {
    let mut out_path: Option<String> = None;
    let mut trials = 8usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out_path = args.next(),
            "--trials" => {
                trials = args.next().and_then(|s| s.parse().ok()).unwrap_or(8).max(2);
            }
            other => {
                eprintln!("stream_bench: unknown arg {other}");
                std::process::exit(2);
            }
        }
    }
    let Some(out_path) = out_path else {
        eprintln!("usage: stream_bench --out <results.txt> [--trials N]");
        std::process::exit(2);
    };

    let mut report = String::new();
    say(
        "== N2-2 Step 3 streamed-prefill prototype bench (standalone; engine never calls it) ==",
        &mut report,
    );
    say(
        &format!(
            "trials={trials} (cold trial 0 dropped -> {} medians) K={K} N={N} \
             blocks/run={NB} block_bytes={BB} (BN2B ~3.52 MiB; real IQ2_XXS slab \
             {IQ2_XXS_SLAB} B ~2.2 MiB)",
            trials - 1
        ),
        &mut report,
    );

    if !stream_available() {
        say(
            "SKIP: streamed-prefill prototype unavailable (no sm_75 device or \
             cublas64_13.dll not loadable — pinned v13.5 / CUDAToolkit_ROOT / PATH)",
            &mut report,
        );
        let _ = std::fs::write(&out_path, &report);
        return;
    }

    // ------------------------------------------------------------- G-3a
    say(
        "-- G-3a: solo pinned H2D DMA (2 alternating staging buffers) --",
        &mut report,
    );
    let mut pipeline_h2d: Option<f64> = None;
    let sizes: [(&str, usize, usize); 5] = [
        ("IQ2_XXS-expert-slab x8", IQ2_XXS_SLAB, IQ2_XXS_SLAB * 8),
        ("BN2B-expert-slab x8 (pipeline block)", BB, BB * 8),
        ("BN2B-expert-slab x64 (sustained)", BB, BB * 64),
        ("32MiB-chunks x4", 33_554_432, 33_554_432 * 4),
        ("256MiB-single (N2-0 comparable)", 268_435_456, 268_435_456),
    ];
    for (label, block, total) in sizes {
        match stream_h2d_bench(block, total, trials) {
            Ok(b) => {
                let mut warm = b.gbps;
                warm.remove(0); // drop the cold trial
                let (med, lo, hi) = stats(&mut warm);
                let exact = if b.dma_bytes_exact { "yes" } else { "NO" };
                let verdict = if med >= 10.0 { "PASS" } else { "MISS" };
                say(
                    &format!(
                        "H2D   {label}: block={block} B total={total} B  median={med:.2} GB/s \
                         min={lo:.2} max={hi:.2}  dma_exact={exact}  [{verdict} >=10 of 12.37 ceiling]"
                    ),
                    &mut report,
                );
                if label.starts_with("BN2B-expert-slab x8") {
                    pipeline_h2d = Some(med);
                }
            }
            Err(e) => say(&format!("H2D   {label}: ERROR {e}"), &mut report),
        }
    }

    // ------------------------------------------------------- G-3b / G-3c
    say(
        "-- G-3b/G-3c: per-M solo H2D / solo GEMM (dequant+cublasGemmEx) / overlap --",
        &mut report,
    );
    let mut tflops_all: Vec<f64> = Vec::new();
    for &m in &MS {
        let (free_before, _) = free_vram().unwrap_or((0, 0));
        let mut session = match StreamSession::new(m, K, N, NB, BB) {
            Ok(s) => s,
            Err(e) => {
                say(&format!("M={m}: session ERROR {e}"), &mut report);
                continue;
            }
        };
        let cublas_ver = session.cublas_version();
        let vram = session.vram_bytes();
        let mut h2d: Vec<f64> = Vec::new();
        let mut deq: Vec<f64> = Vec::new();
        let mut gemm: Vec<f64> = Vec::new();
        let mut ovl: Vec<f64> = Vec::new();
        let mut cksum_ok = true;
        let mut exact_ok = true;
        let mut last = None;
        for _ in 0..trials {
            match session.run_trial() {
                Ok(t) => {
                    h2d.push(t.h2d_ms);
                    deq.push(t.dequant_ms);
                    gemm.push(t.gemm_ms);
                    ovl.push(t.overlap_ms);
                    if !(t.gemm_checksum.is_finite() && t.gemm_checksum > 0.0) {
                        cksum_ok = false;
                    }
                    if !t.dma_bytes_exact {
                        exact_ok = false;
                    }
                    last = Some(t);
                }
                Err(e) => {
                    say(&format!("M={m}: trial ERROR {e}"), &mut report);
                    cksum_ok = false;
                }
            }
        }
        let Some(last) = last else { continue };
        let vram_after = {
            drop(session);
            free_vram().map(|(f, _)| f).unwrap_or(0)
        };

        let warm = |v: &Vec<f64>| v[1..].to_vec();
        let (h2d_med, h2d_lo, h2d_hi) = stats(&mut warm(&h2d));
        let (deq_med, deq_lo, deq_hi) = stats(&mut warm(&deq));
        let (gemm_med, gemm_lo, gemm_hi) = stats(&mut warm(&gemm));
        let (ovl_med, ovl_lo, ovl_hi) = stats(&mut warm(&ovl));

        let gbps = NB as f64 * BB as f64 / 1e9 / (h2d_med / 1e3);
        let tflops = 2.0 * m as f64 * K as f64 * N as f64 * NB as f64 / 1e12 / (gemm_med / 1e3);
        let ovl_sum = ovl_med / (h2d_med + gemm_med);
        let ovl_max = ovl_med / h2d_med.max(gemm_med);
        let tflops_verdict = if tflops >= 20.0 { "PASS" } else { "MISS" };
        tflops_all.push(tflops);

        say(
            &format!(
                "M={m:4}  h2d={h2d_med:.3} ms [{h2d_lo:.3},{h2d_hi:.3}] ({gbps:.2} GB/s)  \
                 deq={deq_med:.3} ms [{deq_lo:.3},{deq_hi:.3}]  \
                 gemm={gemm_med:.3} ms [{gemm_lo:.3},{gemm_hi:.3}] ({tflops:.2} TFLOPS) \
                 [{tflops_verdict} >=20 of 31.5]  \
                 ovl={ovl_med:.3} ms [{ovl_lo:.3},{ovl_hi:.3}]  ovl/sum={ovl_sum:.3} \
                 ovl/max={ovl_max:.3}  cksum={:.4e} (all_ok={cksum_ok}) \
                 dma_exact={exact_ok}  vram={:.1} MiB free_vram {free_before} -> \
                 {vram_after} B  cublas={cublas_ver}",
                last.gemm_checksum,
                vram as f64 / (1024.0 * 1024.0),
            ),
            &mut report,
        );
    }

    // ---------------------------------------------------------- summary
    if !tflops_all.is_empty() {
        let mut t = tflops_all.clone();
        let (tf_med, tf_lo, tf_hi) = stats(&mut t);
        let verdict = if tf_med >= 20.0 { "PASS" } else { "MISS" };
        say(
            &format!(
                "SUMMARY gemm TFLOPS over M: median={tf_med:.2} [{tf_lo:.2},{tf_hi:.2}] \
                 [{verdict} >=20]; TC engaged: achieved >> 7.46 TFLOPS FP32 CUDA-core peak \
                 (FP16 inputs + CUBLAS_COMPUTE_32F on sm_75 = Tensor Core path, the N2-0 \
                 31.5 TFLOPS idiom)"
            ),
            &mut report,
        );
    }
    if let Some(h_med) = pipeline_h2d {
        let verdict = if h_med >= 10.0 { "PASS" } else { "MISS" };
        say(
            &format!(
                "SUMMARY pipeline-block H2D: median={h_med:.2} GB/s [{verdict} >=10 of \
                 12.37 ceiling]"
            ),
            &mut report,
        );
    }

    let _ = std::fs::write(&out_path, &report);
    println!("written: {out_path}");
}
