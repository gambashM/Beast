//! N3-2 Step 2: kernel-or-scalar dispatch for the DENSE matmul (Q6_K, Q5_K,
//! Q8_0) via the AVX-512 VNNI/VBMI pack (`beast_ffi::dense_gemv_q8k_act` /
//! `dense_gemv_q8_0`, native/kernels-cpu/bn_q8k.c — same TU as Step 1).
//!
//! ============ STANDALONE GATE PACK — NOT ENGINE-WIRED ============
//! Nothing in the engine calls this module yet; the engine's spilled dense
//! path stays on the scalar `quant::matmul` until the E2E phase after Steps
//! 1-3. `quant::gemv` is untouched by this step.
//!
//! `dense_matmul` routes to the kernel when ALL of: the type is Q6_K/Q5_K/
//! Q8_0, the kernel lib built AND the CPU has AVX-512 VBMI+VNNI (double gate
//! as Step 1: C-side `bn_q8k_have_vbmi_vnni` + Rust
//! `is_x86_feature_detected!`), and `BEAST_NATIVE_NO_Q8K_KERNEL` is unset.
//! Otherwise it falls through to the scalar reference `quant::matmul`.
//!
//! NUMERICS: activations are produced with the scalar ground truth —
//! `quantize_row_q8_k` for Q6_K/Q5_K, `quantize_row_q8_0` for Q8_0 — and the
//! pack reproduces `matmul.rs`'s exact per-block integer partials and f32
//! fold order, so outputs are BIT-IDENTICAL to `matmul` (gated by
//! tests/n3s2_dense_kernels.rs). PARALLELISM: row-chunked across up to 8
//! physical-core-pinned threads (same contract as `matmul`/`q8k_gemv`).
//!
//! Zero unsafe (this crate keeps `#![forbid(unsafe_code)]`).
use super::{matmul, quantize_act_soa, quantize_row_q8_0, MatmulError, Q8_0Block, QuantType};
use std::sync::OnceLock;

const PAR_MIN_ROWS: usize = 512;
const PAR_MAX_THREADS: usize = 8;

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

fn kernel_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var_os("BEAST_NATIVE_NO_Q8K_KERNEL").is_some()
            && beast_ffi::have_q8k_vbmi_vnni()
            && rust_cpu_has_q8k_isa()
    })
}

/// Q8_0-quantize `x` into the kernel's SoA layout: `d` fp16 bits + flat `qs`.
pub fn quantize_act_q8_0_soa(x: &[f32]) -> Result<(Vec<u16>, Vec<i8>), MatmulError> {
    if !x.len().is_multiple_of(32) {
        return Err(MatmulError::BadActLen(x.len(), 32));
    }
    let mut blocks = vec![Q8_0Block { d: 0, qs: [0; 32] }; x.len() / 32];
    quantize_row_q8_0(x, &mut blocks)?;
    let mut d = Vec::with_capacity(blocks.len());
    let mut qs = Vec::with_capacity(blocks.len() * 32);
    for b in &blocks {
        d.push(b.d);
        qs.extend_from_slice(&b.qs);
    }
    Ok((d, qs))
}

/// M=1 dense GEMV for Q6_K/Q5_K/Q8_0 — BIT-EXACT vs scalar `matmul`.
pub fn dense_matmul(
    qt: QuantType,
    w: &[u8],
    n_out: usize,
    n_in: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), MatmulError> {
    if matches!(qt, QuantType::Q6_K | QuantType::Q5_K | QuantType::Q8_0) && kernel_enabled() {
        let be = qt.block_elems();
        let shapes_ok = n_in.is_multiple_of(be)
            && x.len() == n_in
            && y.len() == n_out
            && n_out > 0
            && w.len() == n_out * (n_in / be) * qt.block_bytes();
        if shapes_ok && run_kernel(qt, w, n_out, n_in, x, y).is_ok() {
            return Ok(());
        }
    }
    matmul(qt, w, n_out, n_in, x, y)
}

fn run_kernel(
    qt: QuantType,
    w: &[u8],
    n_out: usize,
    n_in: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), MatmulError> {
    match qt {
        QuantType::Q8_0 => {
            let (d, qs) = quantize_act_q8_0_soa(x)?;
            let row_bytes = n_in / 32 * 34;
            if n_out < PAR_MIN_ROWS {
                return beast_ffi::dense_gemv_q8_0(w, &d, &qs, y).map_err(to_matmul_err);
            }
            let (d_ref, qs_ref) = (&d, &qs);
            chunked(n_out, row_bytes, y, w, |t, w_chunk, chunk| {
                beast_ffi::pin_q8k_worker(t);
                beast_ffi::dense_gemv_q8_0(w_chunk, d_ref, qs_ref, chunk).map_err(to_matmul_err)
            })
        }
        QuantType::Q6_K | QuantType::Q5_K => {
            let (d, qs, bs) = quantize_act_soa(x)?;
            let row_bytes = n_in / 256 * qt.block_bytes();
            if n_out < PAR_MIN_ROWS {
                return beast_ffi::dense_gemv_q8k_act(qt as i32, w, &d, &qs, &bs, y)
                    .map_err(to_matmul_err);
            }
            let (d_ref, qs_ref, bs_ref) = (&d, &qs, &bs);
            chunked(n_out, row_bytes, y, w, |t, w_chunk, chunk| {
                beast_ffi::pin_q8k_worker(t);
                beast_ffi::dense_gemv_q8k_act(qt as i32, w_chunk, d_ref, qs_ref, bs_ref, chunk)
                    .map_err(to_matmul_err)
            })
        }
        _ => Err(MatmulError::Unsupported(qt.name())),
    }
}

/// Row-chunked dispatch across up to 8 pinned threads. `work` is called once
/// per chunk with shared (read-only) act borrows captured by the caller.
fn chunked(
    n_out: usize,
    row_bytes: usize,
    y: &mut [f32],
    w: &[u8],
    work: impl Fn(usize, &[u8], &mut [f32]) -> Result<(), MatmulError> + Sync + Send,
) -> Result<(), MatmulError> {
    let n_threads = PAR_MAX_THREADS.min(n_out).max(1);
    let work_ref = &work;
    std::thread::scope(|s| {
        let per = n_out.div_ceil(n_threads);
        let mut rest: &mut [f32] = y;
        let mut row0 = 0usize;
        let mut handles = Vec::with_capacity(n_threads);
        for t in 0..n_threads {
            let take = per.min(rest.len());
            if take == 0 {
                break;
            }
            let (chunk, tail) = rest.split_at_mut(take);
            rest = tail;
            let start = row0;
            row0 += take;
            let w_chunk = &w[start * row_bytes..(start + take) * row_bytes];
            handles.push(s.spawn(move || work_ref(t, w_chunk, chunk)));
        }
        let mut first_err: Option<MatmulError> = None;
        for h in handles {
            if let Err(e) = h.join().expect("dense kernel gemv worker panicked") {
                first_err.get_or_insert(e);
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })
}

fn to_matmul_err(e: std::io::Error) -> MatmulError {
    MatmulError::Unsupported(match e.kind() {
        std::io::ErrorKind::Unsupported => "dense VNNI/VBMI kernel unavailable",
        _ => "dense VNNI/VBMI kernel call failed",
    })
}
