//! N2-1 Step 3: kernel-or-scalar dispatch for the routed-expert matmul.
//!
//! `expert_matmul` (M=1 GEMV) routes to the Zen 4 AVX-512 fused dequant->FMA
//! kernel (`beast_ffi::expert_gemv`, native/kernels-cpu) when ALL of:
//!   - the quant type is one of the 6 routed-expert kernel formats,
//!   - the kernel lib built AND the CPU has AVX-512 (`beast_ffi::have_avx512`),
//!   - `BEAST_NATIVE_NO_AVX512` is NOT set (the A/B + fallback switch, mirroring
//!     Step 2's `BEAST_NATIVE_NO_DIRECT_IO`).
//!
//! Otherwise it falls through to the scalar reference `quant::matmul`
//! (slow-but-correct, MacSeek principle / AGENTS.md): the engine NEVER fails or
//! produces wrong results because the kernel path is unavailable.
//!
//! NUMERICS: the kernel reproduces `dequant.rs` bit-for-bit on the dequantized
//! weights but accumulates the dot with AVX-512 FMA AND consumes fp32
//! activations directly (the scalar `matmul` instead quantizes activations to
//! Q8_K). The FMA reordering + activation-precision change are the expected
//! shift; the G1 chaos envelope (delta <= 4.0 / overlap >= 0.6 / cosine >=
//! 0.97) is the gate, NOT bit-exactness (unlike Steps 1-2). With
//! `BEAST_NATIVE_NO_AVX512` set, this module is a pure pass-through to
//! `matmul`, so the scalar path stays bit-identical to Step 2.
//!
//! PARALLELISM: the C kernel is single-threaded per call; rows are split across
//! up to 8 threads (the `quant::matmul` scoped-thread pattern, N2-0 chassis #2).
//! Each row's GEMV is independent of the chunking, so results are deterministic
//! for any thread count (same contract as `matmul`).
//!
//! `expert_mgemm` (M=2..8 micro-GEMM, N4 MTP verify) is the callable dispatch
//! path but is DORMANT: the engine's replay2 path is M=1, so the G1/replay2
//! gate exercises `expert_matmul` only. It is provided + numerically verified
//! standalone (G-3a) for N4.
//!
//! Zero unsafe (this crate keeps `#![forbid(unsafe_code)]`); all FFI unsafe is
//! confined to beast-ffi (ADR-0003 §2). No new dependencies.
//!
//! ============ WIRING STATUS (N2-1 Step 3, 2026-12-21) ============
//! `expert_matmul` (M=1) WAS wired into `moe::expert_ffn` and then REVERTED
//! (NOT shipped): the fp32-activation kernel deviates from the frozen oracle's
//! Q8_K activation quantization, which pushed the G1 chaos-envelope
//! score_delta to 4.425 (> 4.0 limit) at replay1 nt=8 — a hard G1 FAIL. The
//! engine's expert compute therefore stays on the scalar Q8_K `matmul`
//! (Step-2 parity: G1 PASS delta 3.177136, replay2 --incr logits SHA256
//! A728EC0B...AEAAC1B22 reproduced). The kernel pack itself is correct and
//! verified standalone (G-3a: bit-identical dequant + FMA dot within 1e-5
//! relative), but it is compute-bound (~13-15 GB/s vs the 44 GB/s DDR ceiling,
//! G-3b) AND not G1-parity as an fp32-activation design.
//!
//! PATH FORWARD (pick one, owner decision):
//!   1. a Q8_K-activation (integer-dot) AVX-512 kernel that reproduces the
//!      oracle's activation path (would restore G1 parity) — a different,
//!      larger kernel than the fused dequant->FMA fp32 design verified here;
//!   2. an owner-approved G1 envelope review accepting fp32 activations.
//!
//! This module is kept as the callable dispatch path (dormant, unwired) so the
//! above can be re-connected once resolved. `expert_mgemm` (M=2..8) is dormant
//! until N4 (MTP verify) regardless.

use super::{matmul, MatmulError, QuantType};
use beast_ffi::KernelFmt;
use std::sync::OnceLock;

/// Row-count floor for spawning threads (below: a single kernel call; mirrors
/// `matmul`'s PAR_MIN_ROWS).
const PAR_MIN_ROWS: usize = 512;
/// Thread cap (owner: 8 physical cores).
const PAR_MAX_THREADS: usize = 8;

/// True when the AVX-512 kernel path should be used: lib built + CPU AVX-512 +
/// `BEAST_NATIVE_NO_AVX512` unset. Resolved once per process (the env switch is
/// process-global, like Step 2's).
fn kernel_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if std::env::var_os("BEAST_NATIVE_NO_AVX512").is_some() {
            return false;
        }
        beast_ffi::have_avx512()
    })
}

/// The kernel format for a quant type, or None if it has no kernel (F32/BF16/
/// Q8_0/Q5_K/Q6_K — shared experts + router stay on the scalar path).
fn kernel_fmt(qt: QuantType) -> Option<KernelFmt> {
    KernelFmt::from_quant_index(qt as i32)
}

/// M=1 GEMV: `y[r] = sum_k dequant(w_row_r)[k] * x[k]` for `n_out` rows.
///
/// Kernel when available + enabled + the type has a kernel; else the scalar
/// `matmul` (bit-identical to Step 2 when the kernel path is off). Shape
/// preconditions match `matmul`'s; on any kernel failure the scalar path
/// recomputes every `y[r]` (so a partial kernel write can never leak through).
pub fn expert_matmul(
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

/// Row-chunked kernel GEMV across up to 8 threads. Returns Err on any kernel
/// failure (the caller then falls back to scalar).
fn run_kernel_gemv(
    fmt: KernelFmt,
    w: &[u8],
    n_out: usize,
    n_in: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), MatmulError> {
    let row_bytes = n_in / 256 * fmt.block_bytes();
    if n_out < PAR_MIN_ROWS {
        beast_ffi::expert_gemv(fmt, w, x, y).map_err(kernel_to_matmul_err)?;
        return Ok(());
    }
    let n_threads = PAR_MAX_THREADS.min(n_out).max(1);
    // Borrow `w`/`x` once (shared); each worker gets a disjoint `&mut` sub-slice
    // of `y` + a disjoint `w` row range (split_at_mut), so no aliasing. The
    // scope joins all workers before returning.
    std::thread::scope(|s| {
        let per = n_out.div_ceil(n_threads);
        let mut rest: &mut [f32] = y;
        let mut row0 = 0usize;
        let mut handles = Vec::with_capacity(n_threads);
        for _t in 0..n_threads {
            let take = per.min(rest.len());
            if take == 0 {
                break;
            }
            let (chunk, tail) = rest.split_at_mut(take);
            rest = tail;
            let start = row0;
            row0 += take;
            let w_chunk = &w[start * row_bytes..(start + take) * row_bytes];
            handles.push(s.spawn(move || {
                beast_ffi::expert_gemv(fmt, w_chunk, x, chunk).map_err(kernel_to_matmul_err)
            }));
        }
        let mut first_err: Option<MatmulError> = None;
        for h in handles {
            // A worker panic is a bug (expert_gemv is infallible on validated
            // inputs) -> propagate via expect; a kernel io error -> fall back.
            if let Err(e) = h.join().expect("kernel gemv worker panicked") {
                first_err.get_or_insert(e);
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })
}

/// M=2..8 micro-GEMM dispatch (N4 MTP verify; DORMANT — not wired into the
/// forward, which is M=1). Kernel when available + enabled + the type has a
/// kernel; else a scalar fallback of `m` independent `matmul` row-blocks.
///
/// `y[m*n_out + r] = sum_k dequant(w_row_r)[k] * x[m*ld_x + k]`.
#[allow(clippy::too_many_arguments)]
pub fn expert_mgemm(
    qt: QuantType,
    w: &[u8],
    n_out: usize,
    n_in: usize,
    x: &[f32],
    ld_x: usize,
    y: &mut [f32],
    m: usize,
) -> Result<(), MatmulError> {
    if let Some(fmt) = kernel_fmt(qt) {
        if kernel_enabled() && (2..=8).contains(&m) {
            let be = qt.block_elems();
            let row_bytes = n_in / be * qt.block_bytes();
            let shapes_ok = n_in.is_multiple_of(be)
                && w.len() == n_out * row_bytes
                && y.len() == m * n_out
                && x.len() >= (m - 1) * ld_x + n_in
                && ld_x >= n_in;
            if shapes_ok && beast_ffi::expert_mgemm(fmt, w, x, ld_x, y, m).is_ok() {
                return Ok(());
            }
        }
    }
    // scalar fallback: m independent row-block matmuls (one per candidate token)
    for mi in 0..m {
        let xr = &x[mi * ld_x..mi * ld_x + n_in];
        let yr = &mut y[mi * n_out..(mi + 1) * n_out];
        matmul(qt, w, n_out, n_in, xr, yr)?;
    }
    Ok(())
}

fn kernel_to_matmul_err(e: std::io::Error) -> MatmulError {
    MatmulError::Unsupported(match e.kind() {
        std::io::ErrorKind::Unsupported => "AVX-512 kernel unavailable",
        _ => "AVX-512 kernel call failed",
    })
}
