//! N3-2 Step 1: kernel-or-scalar dispatch for the routed-expert matmul via
//! the Q8_K-activation AVX-512 VNNI/VBMI pack (`beast_ffi::expert_gemv_q8k`,
//! native/kernels-cpu/bn_q8k.c).
//!
//! ============ STANDALONE GATE PACK — NOT ENGINE-WIRED ============
//! Nothing in the engine calls this module yet; the engine's expert path
//! stays on the scalar `quant::matmul` until the E2E phase after N3-2 Steps
//! 1-3 (the 44 GB/s ceiling gate + parity must hold first). This mirrors the
//! dormant `gemv.rs` convention (which itself was reverted after the N2-1
//! Step-3 fp32-activation G1 miss): a callable dispatch path with honest
//! fallback, wired only once the gate passes.
//!
//! `expert_matmul_q8k` (M=1 GEMV) routes to the kernel when ALL of:
//!   - the quant type is one of the 6 routed-expert kernel formats,
//!   - the kernel lib built AND the CPU has AVX-512 VBMI+VNNI
//!     (`beast_ffi::have_q8k_vbmi_vnni` — STRICTER than `have_avx512`),
//!   - `BEAST_NATIVE_NO_Q8K_KERNEL` is NOT set (the A/B + fallback switch,
//!     mirroring Step 2's `BEAST_NATIVE_NO_DIRECT_IO` and gemv.rs's
//!     `BEAST_NATIVE_NO_AVX512`).
//!
//! Otherwise it falls through to the scalar reference `quant::matmul`
//! (slow-but-correct, MacSeek principle / AGENTS.md).
//!
//! NUMERICS: the pack consumes the Q8_K-quantized activations this module
//! produces with `quantize_row_q8_k` — the scalar ground truth, reused
//! VERBATIM (the activation path cannot drift; this was the N2-1 Step-3
//! fp32-activation failure mode, G1 delta 4.425). The kernel reproduces
//! `matmul.rs`'s per-format block dots exactly (exact int32 partials, the
//! scalar's exact outer-block f32 fold order, no FMA contraction), so
//! outputs are BIT-IDENTICAL to `matmul` (gated by
//! tests/n3s1_q8k_kernels.rs, including real model slabs).
//!
//! PARALLELISM: the C kernel is single-threaded per call; rows are split
//! across up to 8 threads (the `quant::matmul` scoped-thread pattern). Each
//! row's GEMV is independent of the chunking, so results are deterministic
//! for any thread count (same contract as `matmul`/`gemv`).
//!
//! Zero unsafe (this crate keeps `#![forbid(unsafe_code)]`); all FFI unsafe
//! is confined to beast-ffi (ADR-0003 §2). No new dependencies.

use super::{matmul, quantize_row_q8_k, MatmulError, Q8KBlock, QuantType};
use beast_ffi::KernelFmt;
use std::sync::OnceLock;

/// Row-count floor for spawning threads (below: a single kernel call; mirrors
/// `matmul`/`gemv`'s PAR_MIN_ROWS).
const PAR_MIN_ROWS: usize = 512;
/// Thread cap (owner: 8 physical cores).
const PAR_MAX_THREADS: usize = 8;

/// Rust-side CPU feature check (owner spec: "Rust is_x86_feature_detected!").
/// x86-only: the macro is not guaranteed to compile on other targets, and
/// elsewhere the C-side probe already reports false (the lib never builds
/// there — build.rs degrades to the stub).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn rust_cpu_has_q8k_isa() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("avx512vnni")
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn rust_cpu_has_q8k_isa() -> bool {
    false
}

/// True when the Q8_K kernel path should be used: lib built + CPU
/// VBMI+VNNI + `BEAST_NATIVE_NO_Q8K_KERNEL` unset. Resolved once per process
/// (the env switch is process-global, like the other two switches). DOUBLE
/// GATE (owner spec: "Rust is_x86_feature_detected! + the C-side gating
/// convention"): the C-side CPUID probe (project convention — bn_kernels.c's
/// `bn_cpu_have_avx512` pattern, extended with VBMI/VNNI + the XCR0 ZMM-state
/// check) AND the Rust-side feature detection. Either false => scalar path.
fn kernel_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if std::env::var_os("BEAST_NATIVE_NO_Q8K_KERNEL").is_some() {
            return false;
        }
        beast_ffi::have_q8k_vbmi_vnni() && rust_cpu_has_q8k_isa()
    })
}

/// The kernel format for a quant type, or None if it has no kernel.
fn kernel_fmt(qt: QuantType) -> Option<KernelFmt> {
    KernelFmt::from_quant_index(qt as i32)
}

/// Q8_K-quantize `x` (the scalar ground-truth path) into the kernel's
/// structure-of-arrays activation layout: `d[nblk]`, `qs[nblk*256]`,
/// `bsums[nblk*16]`. `x.len()` must be a multiple of 256.
#[allow(clippy::type_complexity)] // (d, qs, bsums) SoA triple — the kernel ABI shape
pub fn quantize_act_soa(x: &[f32]) -> Result<(Vec<f32>, Vec<i8>, Vec<i16>), MatmulError> {
    if !x.len().is_multiple_of(256) {
        return Err(MatmulError::BadActLen(x.len(), 256));
    }
    let nblk = x.len() / 256;
    let mut blocks = vec![
        Q8KBlock {
            d: 0.0,
            qs: [0; 256],
            bsums: [0; 16],
        };
        nblk
    ];
    quantize_row_q8_k(x, &mut blocks)?;
    let mut d = Vec::with_capacity(nblk);
    let mut qs = Vec::with_capacity(nblk * 256);
    let mut bs = Vec::with_capacity(nblk * 16);
    for b in &blocks {
        d.push(b.d);
        qs.extend_from_slice(&b.qs);
        bs.extend_from_slice(&b.bsums);
    }
    Ok((d, qs, bs))
}

/// M=1 GEMV: `y[r] = dot_q8k(w_row_r, x)` for `n_out` rows — BIT-EXACT vs
/// the scalar `matmul` (same activation quantization, same exact int32 block
/// partials, same f32 fold order).
///
/// Kernel when available + enabled + the type has a kernel; else the scalar
/// `matmul`. Shape preconditions match `matmul`'s; on any kernel failure the
/// scalar path recomputes every `y[r]` (so a partial kernel write can never
/// leak through).
pub fn expert_matmul_q8k(
    qt: QuantType,
    w: &[u8],
    n_out: usize,
    n_in: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), MatmulError> {
    if let Some(fmt) = kernel_fmt(qt) {
        if kernel_enabled() {
            let be = qt.block_elems();
            let row_bytes = n_in / be * qt.block_bytes();
            let shapes_ok = n_in.is_multiple_of(be)
                && w.len() == n_out * row_bytes
                && y.len() == n_out
                && x.len() == n_in;
            // kernel unavailable/failed -> fall through to the scalar path
            if shapes_ok && run_kernel_gemv(fmt, w, n_out, n_in, x, y).is_ok() {
                return Ok(());
            }
        }
    }
    matmul(qt, w, n_out, n_in, x, y)
}

/// Pre-quantized activation (SoA triple from `quantize_act_soa`).
pub type ActSoa = (Vec<f32>, Vec<i8>, Vec<i16>);

/// `expert_matmul_q8k` with pre-quantized activation (gate/up share one
/// `quantize_act_soa` call in `moe::expert_ffn`). Err when the kernel is
/// unavailable/disabled/failed — caller falls back to `moe_gemv`.
pub fn expert_matmul_q8k_prequant(
    qt: QuantType,
    w: &[u8],
    n_out: usize,
    n_in: usize,
    act: &ActSoa,
    y: &mut [f32],
) -> Result<(), MatmulError> {
    let Some(fmt) = kernel_fmt(qt) else {
        return Err(MatmulError::Unsupported("prequant: no kernel format"));
    };
    if !kernel_enabled() {
        return Err(MatmulError::Unsupported("prequant: kernel disabled"));
    }
    let row_bytes = n_in / 256 * fmt.block_bytes();
    if !n_in.is_multiple_of(256)
        || w.len() != n_out * row_bytes
        || y.len() != n_out
        || act.0.len() * 256 != n_in
    {
        return Err(MatmulError::Unsupported("prequant: shape mismatch"));
    }
    run_kernel_gemv_prequant(fmt, w, n_out, act, y)
}

/// Row-chunked kernel GEMV across up to 8 threads. Returns Err on any kernel
/// failure (the caller then falls back to scalar, which recomputes all rows).
fn run_kernel_gemv(
    fmt: KernelFmt,
    w: &[u8],
    n_out: usize,
    _n_in: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), MatmulError> {
    let act = quantize_act_soa(x)?;
    run_kernel_gemv_prequant(fmt, w, n_out, &act, y)
}

fn run_kernel_gemv_prequant(
    fmt: KernelFmt,
    w: &[u8],
    n_out: usize,
    act: &ActSoa,
    y: &mut [f32],
) -> Result<(), MatmulError> {
    let (act_d, act_qs, act_bs) = (&act.0, &act.1, &act.2);
    let row_bytes = act_d.len() * fmt.block_bytes();
    if n_out < PAR_MIN_ROWS {
        beast_ffi::expert_gemv_q8k(fmt, w, act_d, act_qs, act_bs, y)
            .map_err(kernel_to_matmul_err)?;
        return Ok(());
    }
    // Persistent rayon workers (no per-GEMV spawn/pin: measured ~0.9 ms
    // of spawn+pin overhead per call on the 7800X3D). Chunks are the
    // same contiguous row ranges as the old scope dispatch, so results
    // stay bit-identical. The calling thread participates. Pool capped
    // at PAR_MAX_THREADS (8 physical cores, not 16 SMT threads).
    rayon::ThreadPoolBuilder::new()
        .num_threads(PAR_MAX_THREADS)
        .build_global()
        .ok();
    let per = n_out.div_ceil(PAR_MAX_THREADS);
    let first_err = std::sync::Mutex::new(None::<MatmulError>);
    use rayon::prelude::*;
    y.par_chunks_mut(per)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            let start = chunk_idx * per;
            if let Err(e) = beast_ffi::expert_gemv_q8k(
                fmt,
                &w[start * row_bytes..(start + chunk.len()) * row_bytes],
                act_d,
                act_qs,
                act_bs,
                chunk,
            ) {
                let mut g = first_err.lock().unwrap();
                if g.is_none() {
                    *g = Some(kernel_to_matmul_err(e));
                }
            }
        });
    match first_err.into_inner().unwrap() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn kernel_to_matmul_err(e: std::io::Error) -> MatmulError {
    MatmulError::Unsupported(match e.kind() {
        std::io::ErrorKind::Unsupported => "Q8_K VNNI/VBMI kernel unavailable",
        _ => "Q8_K VNNI/VBMI kernel call failed",
    })
}
