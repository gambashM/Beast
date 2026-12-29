//! N3-2 Step 1: safe wrapper around `native/kernels-cpu/bn_q8k.c` — the
//! Zen 4 AVX-512 VNNI/VBMI routed-expert kernel pack with Q8_K activations
//! (bit-exact vs `quant/matmul.rs`; ADR-0003 §2: this crate is the ONLY
//! unsafe boundary). Public API has NO raw pointers; buffers are
//! caller-owned slices.
//!
//! STANDALONE GATE PACK: nothing in the engine calls this yet (wiring is the
//! E2E phase after N3-2 Steps 1-3). The engine's expert path stays on the
//! scalar `quant::matmul`.
//!
//! Degradation is honest: when the kernel lib was not built (non-Windows
//! target, missing VC toolchain), `have_q8k_vbmi_vnni()` returns false and
//! `expert_gemv_q8k` returns `Unsupported`. The runtime CPUID probe
//! (`bn_q8k_have_vbmi_vnni`) is STRICTER than `have_avx512`: it additionally
//! requires AVX512VBMI + AVX512VNNI (the pack's decode/dot ISA).
//!
//! Numerics: the pack consumes the Q8_K-quantized activations the scalar
//! reference produces (`quantize_row_q8_k` — reused verbatim on the Rust
//! side, so the activation path cannot drift) and reproduces `matmul.rs`'s
//! per-format block dots exactly (exact int32 partials via vpdpbusd/
//! vpdpwssd, the scalar's exact outer-block f32 fold order, no FMA
//! contraction) — outputs are BIT-IDENTICAL to `matmul` (verified by
//! `tests/n3s1_q8k_kernels.rs`).

use super::KernelFmt;
use std::io;

/// True when the Q8_K VNNI/VBMI kernel lib was built AND this CPU+OS can run
/// it (runtime CPUID probe: AVX512F/DQ/BW/VL + VBMI + VNNI + XCR0 ZMM state).
/// False => callers must use the scalar path.
pub fn have_q8k_vbmi_vnni() -> bool {
    imp::have_q8k_vbmi_vnni()
}

/// Pin the CALLING thread to logical processor `worker_index` (mod the active
/// processor count; no-op outside Windows / when the lib is unavailable).
/// The dispatch below calls this once per worker so the 8-core row-chunked
/// GEMV cannot be throttled by SMT-sibling collisions. Does NOT affect
/// results (the row split is fixed by the caller).
pub fn pin_q8k_worker(worker_index: usize) -> bool {
    imp::pin_q8k_worker(worker_index)
}

/// M=1 Q8_K-activation GEMV, bit-exact vs `quant::matmul` for the 6
/// routed-expert formats.
///
/// `w`: quantized row slab (`y.len() * (n_in/256) * fmt.block_bytes()` bytes,
/// rows contiguous). `act_d`/`act_qs`/`act_bsums`: the Q8_K activation of x —
/// `n_act_blocks = n_in/256` blocks: `act_d.len() == n_act_blocks` (f32 scale
/// per 256-element block), `act_qs.len() == n_act_blocks * 256` (i8),
/// `act_bsums.len() == n_act_blocks * 16` (i16; only IQ1_S/Q2_K consume).
/// `y`: `n_out` fp32 outputs (written on success). `n_in` is derived from
/// `act_d.len()` and must be a positive multiple of 256.
///
/// Returns `Unsupported` when the kernel lib/CPU is unavailable;
/// `InvalidInput` on a geometry mismatch (y untouched).
pub fn expert_gemv_q8k(
    fmt: KernelFmt,
    w: &[u8],
    act_d: &[f32],
    act_qs: &[i8],
    act_bsums: &[i16],
    y: &mut [f32],
) -> io::Result<()> {
    imp::expert_gemv_q8k(fmt, w, act_d, act_qs, act_bsums, y)
}

/// Pass 3B TM=4 multi-token GEMV (m in 2..=4). `acts`: m SoA triples;
/// `ys`: m output slices. Bit-identical per token to `expert_gemv_q8k`.
pub fn expert_gemv_q8k_multi(
    fmt: KernelFmt,
    w: &[u8],
    acts: &[(Vec<f32>, Vec<i8>, Vec<i16>)],
    ys: &mut [&mut [f32]],
    n_out: usize,
    n_in: usize,
) -> io::Result<()> {
    imp::expert_gemv_q8k_multi(fmt, w, acts, ys, n_out, n_in)
}

/// Pass 3F relaxed-fold dequant-once vertical AVX-512 FP32 GEMM.
/// `w`: `n_out` rows x `n_in` cols (n_in multiple of 256, n_out multiple
/// of 32). `xs`: `m` FP32 activation rows, token-major. `ys`: `m` output
/// slices of length `n_out`. Relaxed numerics (FMA reorder): callers must
/// meet cos >= 0.9999 / rel_l2 < 1e-3 vs the bit-exact path.
pub fn gemm_dequant(
    fmt: KernelFmt,
    w: &[u8],
    xs: &[&[f32]],
    ys: &mut [&mut [f32]],
    n_out: usize,
    n_in: usize,
) -> io::Result<()> {
    imp::gemm_dequant(fmt, w, xs, ys, n_out, n_in)
}

/// True when this CPU+OS can run the Pass 3F FP32 GEMM (AVX512F + ZMM).
pub fn have_avx512_gemm() -> bool {
    imp::have_avx512_gemm()
}

/// Pass 3F BF16 `dpbf16` GEMM: same inputs as `gemm_dequant` but
/// n_out need not be a multiple of 32. BF16 weights + activations.
pub fn gemm_bf16(
    fmt: KernelFmt,
    w: &[u8],
    xs: &[&[f32]],
    ys: &mut [&mut [f32]],
    n_out: usize,
    n_in: usize,
) -> io::Result<()> {
    imp::gemm_bf16(fmt, w, xs, ys, n_out, n_in)
}

/// True when this CPU+OS can run the Pass 3F BF16 GEMM (AVX512_BF16).
pub fn have_avx512_bf16() -> bool {
    imp::have_avx512_bf16()
}

/// N3-2 Step 2: dense Q6_K/Q5_K GEMV with Q8_K activations (GGUF indices
/// 14/13). `w`/`act_d`/`act_qs`/`act_bsums` as in `expert_gemv_q8k`; the
/// block size derives from `fmt` (Q6_K=210, Q5_K=176). Bit-identical to
/// `quant::matmul` for these formats. STANDALONE — not engine-wired.
pub fn dense_gemv_q8k_act(
    fmt: i32,
    w: &[u8],
    act_d: &[f32],
    act_qs: &[i8],
    act_bsums: &[i16],
    y: &mut [f32],
) -> io::Result<()> {
    imp::dense_gemv_q8k_act(fmt, w, act_d, act_qs, act_bsums, y)
}

/// N3-2 Step 2: dense Q8_0 GEMV with Q8_0 activations. `act_d` holds fp16
/// BITS (n_in/32 entries), `act_qs` the flat i8 bytes. Bit-identical to
/// `quant::matmul`. STANDALONE — not engine-wired.
pub fn dense_gemv_q8_0(w: &[u8], act_d: &[u16], act_qs: &[i8], y: &mut [f32]) -> io::Result<()> {
    imp::dense_gemv_q8_0(w, act_d, act_qs, y)
}

#[cfg(beast_ffi_kernels_q8k)]
mod imp {
    use super::KernelFmt;
    use std::ffi::CStr;
    use std::io;

    extern "C" {
        fn bn_q8k_have_vbmi_vnni() -> i32;
        fn bn_q8k_pin_self(worker_index: std::os::raw::c_int) -> i32;
        fn bn_q8k_last_error() -> *const std::os::raw::c_char;
        fn bn_q8k_expert_gemv(
            fmt: i32,
            w: *const u8,
            w_len: usize,
            act_d: *const f32,
            act_qs: *const i8,
            act_bsums: *const i16,
            y: *mut f32,
            n_out: usize,
            n_in: usize,
        ) -> i32;
        fn bn_q8k_expert_gemv_multi(
            fmt: i32,
            w: *const u8,
            w_len: usize,
            acts_d: *const f32,
            acts_qs: *const i8,
            acts_bsums: *const i16,
            y: *mut f32,
            n_out: usize,
            n_in: usize,
            m: i32,
        ) -> i32;
        fn bn_q8k_gemm_dequant(
            fmt: i32,
            w: *const u8,
            w_len: usize,
            acts: *const f32,
            y: *mut f32,
            n_out: usize,
            n_in: usize,
            m: i32,
        ) -> i32;
        fn bn_q8k_have_avx512f() -> i32;
        fn bn_q8k_gemm_bf16(
            fmt: i32,
            w: *const u8,
            w_len: usize,
            acts: *const f32,
            y: *mut f32,
            n_out: usize,
            n_in: usize,
            m: i32,
        ) -> i32;
        fn bn_q8k_have_avx512_bf16() -> i32;
        fn bn_q8k_dense_gemv(
            fmt: i32,
            w: *const u8,
            w_len: usize,
            act_d: *const f32,
            act_qs: *const i8,
            act_bsums: *const i16,
            y: *mut f32,
            n_out: usize,
            n_in: usize,
        ) -> i32;
        fn bn_q8k_dense_gemv_q8_0(
            w: *const u8,
            w_len: usize,
            act_d: *const u16,
            act_qs: *const i8,
            y: *mut f32,
            n_out: usize,
            n_in: usize,
        ) -> i32;
    }

    fn last_error() -> io::Error {
        // SAFETY: bn_q8k_last_error returns a NUL-terminated thread-local
        // string valid until the next failing call on this thread; we copy it
        // immediately.
        unsafe {
            let p = bn_q8k_last_error();
            if p.is_null() {
                io::Error::other("q8k kernel failed (no message)")
            } else {
                io::Error::other(CStr::from_ptr(p).to_string_lossy().into_owned())
            }
        }
    }

    pub fn have_q8k_vbmi_vnni() -> bool {
        // SAFETY: no args; returns a constant probe result.
        unsafe { bn_q8k_have_vbmi_vnni() != 0 }
    }

    pub fn pin_q8k_worker(worker_index: usize) -> bool {
        // SAFETY: `worker_index` is a plain int (the C side bounds it mod the
        // active processor count); pins the CALLING thread only.
        unsafe { bn_q8k_pin_self(worker_index as i32) != 0 }
    }

    pub fn expert_gemv_q8k(
        fmt: KernelFmt,
        w: &[u8],
        act_d: &[f32],
        act_qs: &[i8],
        act_bsums: &[i16],
        y: &mut [f32],
    ) -> io::Result<()> {
        let nblk = act_d.len();
        if nblk == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "q8k gemv: act_d is empty",
            ));
        }
        let n_in = nblk * 256;
        if act_qs.len() != nblk * 256 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "q8k gemv: act_qs.len() {} != nblk {nblk} * 256",
                    act_qs.len()
                ),
            ));
        }
        if act_bsums.len() != nblk * 16 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "q8k gemv: act_bsums.len() {} != nblk {nblk} * 16",
                    act_bsums.len()
                ),
            ));
        }
        let n_out = y.len();
        if n_out == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "q8k gemv: y is empty",
            ));
        }
        let row_bytes = nblk * fmt.block_bytes();
        if w.len() != n_out * row_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "q8k gemv: w.len() {} != n_out {n_out} * row_bytes {row_bytes}",
                    w.len()
                ),
            ));
        }
        // SAFETY: w/act_d/act_qs/act_bsums/y slices are caller-owned and
        // outlive the call; lengths validated above; fmt is a valid kernel
        // format. The C side re-validates.
        let rc = unsafe {
            bn_q8k_expert_gemv(
                fmt.as_i32(),
                w.as_ptr(),
                w.len(),
                act_d.as_ptr(),
                act_qs.as_ptr(),
                act_bsums.as_ptr(),
                y.as_mut_ptr(),
                n_out,
                n_in,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    /// TM=8 multi-token GEMV: `acts` is m (2..=4) SoA triples, token-major;
    /// `ys` is m output slices of length n_out. Bit-identical per token.
    pub fn expert_gemv_q8k_multi(
        fmt: KernelFmt,
        w: &[u8],
        acts: &[(Vec<f32>, Vec<i8>, Vec<i16>)],
        ys: &mut [&mut [f32]],
        n_out: usize,
        n_in: usize,
    ) -> io::Result<()> {
        if acts.len() < 2 || acts.len() > 8 || ys.len() != acts.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "multi gemv: m must be 2..=8",
            ));
        }
        let nblk = n_in / 256;
        if !n_in.is_multiple_of(256) || n_out == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "multi gemv: bad geometry",
            ));
        }
        let mut all_d: Vec<f32> = Vec::with_capacity(acts.len() * nblk);
        let mut all_qs: Vec<i8> = Vec::with_capacity(acts.len() * nblk * 256);
        let mut all_bs: Vec<i16> = Vec::with_capacity(acts.len() * nblk * 16);
        for (d, qs, bs) in acts {
            if d.len() != nblk || qs.len() != nblk * 256 || bs.len() != nblk * 16 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "multi gemv: act shape mismatch",
                ));
            }
            all_d.extend_from_slice(d);
            all_qs.extend_from_slice(qs);
            all_bs.extend_from_slice(bs);
        }
        if ys.iter().any(|y| y.len() != n_out) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "multi gemv: y shape mismatch",
            ));
        }
        let row_bytes = nblk * fmt.block_bytes();
        if w.len() != n_out * row_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "multi gemv: w shape mismatch",
            ));
        }
        // SAFETY: caller-owned slices outlive the call; lengths validated.
        // The C kernel writes one contiguous [m][n_out] buffer.
        let mut flat = vec![0.0f32; acts.len() * n_out];
        let rc = unsafe {
            bn_q8k_expert_gemv_multi(
                fmt.as_i32(),
                w.as_ptr(),
                w.len(),
                all_d.as_ptr(),
                all_qs.as_ptr(),
                all_bs.as_ptr(),
                flat.as_mut_ptr(),
                n_out,
                n_in,
                acts.len() as i32,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        for (t, y) in ys.iter_mut().enumerate() {
            y.copy_from_slice(&flat[t * n_out..(t + 1) * n_out]);
        }
        Ok(())
    }

    pub fn have_avx512_gemm() -> bool {
        // SAFETY: no args; returns a constant probe result.
        unsafe { bn_q8k_have_avx512f() != 0 }
    }

    pub fn have_avx512_bf16() -> bool {
        // SAFETY: no args; returns a constant probe result.
        unsafe { bn_q8k_have_avx512_bf16() != 0 }
    }

    pub fn gemm_bf16(
        fmt: KernelFmt,
        w: &[u8],
        xs: &[&[f32]],
        ys: &mut [&mut [f32]],
        n_out: usize,
        n_in: usize,
    ) -> io::Result<()> {
        if xs.is_empty() || ys.len() != xs.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gemm_bf16: xs/ys empty or length mismatch",
            ));
        }
        if n_in == 0 || !n_in.is_multiple_of(256) || n_out == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gemm_bf16: n_in must be a multiple of 256",
            ));
        }
        if xs.iter().any(|x| x.len() != n_in) || ys.iter().any(|y| y.len() != n_out) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gemm_bf16: activation/output length mismatch",
            ));
        }
        let row_bytes = (n_in / 256) * fmt.block_bytes();
        if w.len() != n_out * row_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gemm_bf16: w length mismatch",
            ));
        }
        // SAFETY: caller-owned slices outlive the call; lengths validated.
        let flat: Vec<f32> = xs.iter().flat_map(|x| x.iter().copied()).collect();
        let mut flat_out = vec![0.0f32; xs.len() * n_out];
        let rc = unsafe {
            bn_q8k_gemm_bf16(
                fmt.as_i32(),
                w.as_ptr(),
                w.len(),
                flat.as_ptr(),
                flat_out.as_mut_ptr(),
                n_out,
                n_in,
                xs.len() as i32,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        for (t, y) in ys.iter_mut().enumerate() {
            y.copy_from_slice(&flat_out[t * n_out..(t + 1) * n_out]);
        }
        Ok(())
    }

    pub fn gemm_dequant(
        fmt: KernelFmt,
        w: &[u8],
        xs: &[&[f32]],
        ys: &mut [&mut [f32]],
        n_out: usize,
        n_in: usize,
    ) -> io::Result<()> {
        if xs.is_empty() || ys.len() != xs.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gemm_dequant: xs/ys empty or length mismatch",
            ));
        }
        if n_in == 0 || !n_in.is_multiple_of(256) || n_out == 0 || !n_out.is_multiple_of(32) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gemm_dequant: n_in must be a multiple of 256, n_out of 32",
            ));
        }
        if xs.iter().any(|x| x.len() != n_in) || ys.iter().any(|y| y.len() != n_out) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gemm_dequant: activation/output length mismatch",
            ));
        }
        let row_bytes = (n_in / 256) * fmt.block_bytes();
        if w.len() != n_out * row_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gemm_dequant: w length mismatch",
            ));
        }
        // SAFETY: caller-owned slices outlive the call; lengths validated.
        // The C kernel writes one contiguous [m][n_out] buffer.
        let flat: Vec<f32> = xs.iter().flat_map(|x| x.iter().copied()).collect();
        let mut flat_out = vec![0.0f32; xs.len() * n_out];
        let rc = unsafe {
            bn_q8k_gemm_dequant(
                fmt.as_i32(),
                w.as_ptr(),
                w.len(),
                flat.as_ptr(),
                flat_out.as_mut_ptr(),
                n_out,
                n_in,
                xs.len() as i32,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        for (t, y) in ys.iter_mut().enumerate() {
            y.copy_from_slice(&flat_out[t * n_out..(t + 1) * n_out]);
        }
        Ok(())
    }

    fn check_q8k_act(act_d: &[f32], act_qs: &[i8], act_bsums: &[i16]) -> io::Result<usize> {
        let nblk = act_d.len();
        if nblk == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "dense gemv: act_d is empty",
            ));
        }
        if act_qs.len() != nblk * 256 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "dense gemv: act_qs.len() {} != nblk {nblk} * 256",
                    act_qs.len()
                ),
            ));
        }
        if act_bsums.len() != nblk * 16 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "dense gemv: act_bsums.len() {} != nblk {nblk} * 16",
                    act_bsums.len()
                ),
            ));
        }
        Ok(nblk * 256)
    }

    pub fn dense_gemv_q8k_act(
        fmt: i32,
        w: &[u8],
        act_d: &[f32],
        act_qs: &[i8],
        act_bsums: &[i16],
        y: &mut [f32],
    ) -> io::Result<()> {
        let bb = match fmt {
            14 => 210,
            13 => 176,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("dense gemv: fmt {fmt} is not Q6_K/Q5_K"),
                ))
            }
        };
        let n_in = check_q8k_act(act_d, act_qs, act_bsums)?;
        if y.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "dense gemv: y is empty",
            ));
        }
        if w.len() != y.len() * (n_in / 256) * bb {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("dense gemv: w.len() {} mismatch", w.len()),
            ));
        }
        // SAFETY: slices caller-owned and outlive the call; lengths validated; C re-validates.
        let rc = unsafe {
            bn_q8k_dense_gemv(
                fmt,
                w.as_ptr(),
                w.len(),
                act_d.as_ptr(),
                act_qs.as_ptr(),
                act_bsums.as_ptr(),
                y.as_mut_ptr(),
                y.len(),
                n_in,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn dense_gemv_q8_0(
        w: &[u8],
        act_d: &[u16],
        act_qs: &[i8],
        y: &mut [f32],
    ) -> io::Result<()> {
        if act_d.is_empty() || y.is_empty() || act_qs.len() != act_d.len() * 32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "dense q8_0 gemv: bad act/y geometry",
            ));
        }
        let n_in = act_d.len() * 32;
        if w.len() != y.len() * (n_in / 32) * 34 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("dense q8_0 gemv: w.len() {} mismatch", w.len()),
            ));
        }
        // SAFETY: slices caller-owned and outlive the call; lengths validated; C re-validates.
        let rc = unsafe {
            bn_q8k_dense_gemv_q8_0(
                w.as_ptr(),
                w.len(),
                act_d.as_ptr(),
                act_qs.as_ptr(),
                y.as_mut_ptr(),
                y.len(),
                n_in,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }
}

#[cfg(not(beast_ffi_kernels_q8k))]
mod imp {
    use super::KernelFmt;
    use std::io;

    pub fn have_q8k_vbmi_vnni() -> bool {
        false
    }

    pub fn pin_q8k_worker(_worker_index: usize) -> bool {
        false
    }

    pub fn expert_gemv_q8k(
        _fmt: KernelFmt,
        _w: &[u8],
        _act_d: &[f32],
        _act_qs: &[i8],
        _act_bsums: &[i16],
        _y: &mut [f32],
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Q8_K VNNI/VBMI kernel lib not built; use the scalar path",
        ))
    }

    pub fn expert_gemv_q8k_multi(
        _fmt: KernelFmt,
        _w: &[u8],
        _acts: &[(Vec<f32>, Vec<i8>, Vec<i16>)],
        _ys: &mut [&mut [f32]],
        _n_out: usize,
        _n_in: usize,
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Q8_K VNNI/VBMI kernel lib not built; use the scalar path",
        ))
    }

    pub fn have_avx512_gemm() -> bool {
        false
    }

    pub fn have_avx512_bf16() -> bool {
        false
    }

    pub fn gemm_bf16(
        _fmt: KernelFmt,
        _w: &[u8],
        _xs: &[&[f32]],
        _ys: &mut [&mut [f32]],
        _n_out: usize,
        _n_in: usize,
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Pass 3F BF16 GEMM kernel lib not built; use the bit-exact path",
        ))
    }

    pub fn gemm_dequant(
        _fmt: KernelFmt,
        _w: &[u8],
        _xs: &[&[f32]],
        _ys: &mut [&mut [f32]],
        _n_out: usize,
        _n_in: usize,
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Pass 3F GEMM kernel lib not built; use the bit-exact path",
        ))
    }

    pub fn dense_gemv_q8k_act(
        _fmt: i32,
        _w: &[u8],
        _act_d: &[f32],
        _act_qs: &[i8],
        _act_bsums: &[i16],
        _y: &mut [f32],
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Q8_K VNNI/VBMI kernel lib not built; use the scalar path",
        ))
    }

    pub fn dense_gemv_q8_0(
        _w: &[u8],
        _act_d: &[u16],
        _act_qs: &[i8],
        _y: &mut [f32],
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Q8_K VNNI/VBMI kernel lib not built; use the scalar path",
        ))
    }
}
