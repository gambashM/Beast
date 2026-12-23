//! N2-1 Step 3: safe wrapper around `native/kernels-cpu/bn_kernels.c` — the
//! Zen 4 AVX-512 fused dequant->FMA routed-expert kernel pack (ADR-0003 §2:
//! this crate is the ONLY unsafe boundary). Public API has NO raw pointers;
//! buffers are caller-owned slices.
//!
//! Degradation is honest: when the kernel lib was not built (non-Windows target,
//! missing VC toolchain), `have_avx512()` returns false and `expert_gemv` /
//! `expert_mgemm` return `Unsupported` — the engine keeps its scalar
//! dequant+matmul path (slow-but-correct, MacSeek principle). The runtime CPUID
//! probe (`have_avx512`) additionally gates use on a non-AVX-512 host even when
//! the lib built.
//!
//! Numerics: the kernel reproduces `quant/dequant.rs` bit-for-bit on the
//! dequantized weights (same generated grid tables + magic fp16->f32 + float op
//! order) and accumulates the dot with AVX-512 FMA; the FMA reordering vs the
//! scalar dot is the expected, tolerance-absorbed shift (G-3a / G1 envelope).

use std::io;

/// The 6 routed-expert quant formats with a kernel, keyed by their GGUF/ggml
/// type index (the same authoritative indices as beast-native `QuantType`).
/// Variant names mirror the GGUF/ggml type names exactly (contract alignment
/// with the C `BN_FMT_*` and beast-native QuantType), hence the allow.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelFmt {
    Q2_K,
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ1_S,
    IQ2_S,
}

impl KernelFmt {
    /// GGUF/ggml type index (matches the C `BN_FMT_*` and QuantType discriminants).
    pub const fn as_i32(self) -> i32 {
        match self {
            Self::Q2_K => 10,
            Self::IQ2_XXS => 16,
            Self::IQ2_XS => 17,
            Self::IQ3_XXS => 18,
            Self::IQ1_S => 19,
            Self::IQ2_S => 22,
        }
    }

    /// Map a GGUF/ggml type index to a kernel format, or None if no kernel.
    pub const fn from_quant_index(i: i32) -> Option<Self> {
        match i {
            10 => Some(Self::Q2_K),
            16 => Some(Self::IQ2_XXS),
            17 => Some(Self::IQ2_XS),
            18 => Some(Self::IQ3_XXS),
            19 => Some(Self::IQ1_S),
            22 => Some(Self::IQ2_S),
            _ => None,
        }
    }

    /// Bytes per QK_K=256 super-block (mirrors beast-native QuantType::block_bytes).
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q2_K => 84,
            Self::IQ2_XXS => 66,
            Self::IQ2_XS => 74,
            Self::IQ3_XXS => 98,
            Self::IQ1_S => 50,
            Self::IQ2_S => 82,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Q2_K => "Q2_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ1_S => "IQ1_S",
            Self::IQ2_S => "IQ2_S",
        }
    }
}

/// True when the AVX-512 kernel lib was built AND this CPU+OS can run it
/// (runtime CPUID probe). False => the engine must use the scalar path.
pub fn have_avx512() -> bool {
    imp::have_avx512()
}

/// M=1 fused dequant->FMA GEMV: `y[r] = sum_k dequant(w_row_r)[k] * x[k]`.
///
/// `w`: quantized row slab (`y.len() * (x.len()/256) * block_bytes` bytes);
/// `x`: `n_in` fp32 activations; `y`: `n_out` fp32 outputs (written on success).
/// Returns `Unsupported` when the kernel lib is unavailable; `InvalidInput` on a
/// geometry mismatch (y untouched).
pub fn expert_gemv(fmt: KernelFmt, w: &[u8], x: &[f32], y: &mut [f32]) -> io::Result<()> {
    imp::expert_gemv(fmt, w, x, y)
}

/// M=2..8 micro-GEMM (N4 MTP verify; DORMANT until N4 — the engine's replay2
/// path is M=1). `y[m*n_out + r] = sum_k dequant(w_row_r)[k] * x[m*ld_x + k]`.
///
/// `n_out = y.len() / m`; the weight geometry implies `n_in`. `x` holds m rows
/// of at least `ld_x` (only the first `n_in` of each are read).
pub fn expert_mgemm(
    fmt: KernelFmt,
    w: &[u8],
    x: &[f32],
    ld_x: usize,
    y: &mut [f32],
    m: usize,
) -> io::Result<()> {
    imp::expert_mgemm(fmt, w, x, ld_x, y, m)
}

#[cfg(beast_ffi_kernels)]
mod imp {
    use super::KernelFmt;
    use std::ffi::CStr;
    use std::io;

    extern "C" {
        fn bn_cpu_have_avx512() -> i32;
        fn bn_cpu_last_error() -> *const std::os::raw::c_char;
        fn bn_cpu_expert_gemv(
            fmt: i32,
            w: *const u8,
            w_len: usize,
            x: *const f32,
            y: *mut f32,
            n_out: usize,
            n_in: usize,
        ) -> i32;
        fn bn_cpu_expert_mgemm(
            fmt: i32,
            w: *const u8,
            w_len: usize,
            x: *const f32,
            ld_x: usize,
            y: *mut f32,
            m: usize,
            n_out: usize,
            n_in: usize,
        ) -> i32;
    }

    fn last_error() -> io::Error {
        // SAFETY: bn_cpu_last_error returns a NUL-terminated thread-local
        // string valid until the next failing call on this thread; we copy it
        // immediately.
        unsafe {
            let p = bn_cpu_last_error();
            if p.is_null() {
                io::Error::other("kernel failed (no message)")
            } else {
                io::Error::other(CStr::from_ptr(p).to_string_lossy().into_owned())
            }
        }
    }

    pub fn have_avx512() -> bool {
        // SAFETY: no args; returns a constant probe result.
        unsafe { bn_cpu_have_avx512() != 0 }
    }

    pub fn expert_gemv(fmt: KernelFmt, w: &[u8], x: &[f32], y: &mut [f32]) -> io::Result<()> {
        let n_in = x.len();
        let n_out = y.len();
        if n_in == 0 || !n_in.is_multiple_of(256) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("gemv: x.len() {n_in} not a positive multiple of 256"),
            ));
        }
        if n_out == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gemv: y is empty",
            ));
        }
        let row_bytes = (n_in / 256) * fmt.block_bytes();
        if w.len() != n_out * row_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "gemv: w.len() {} != n_out {n_out} * row_bytes {row_bytes}",
                    w.len()
                ),
            ));
        }
        // SAFETY: w/x/y slices are caller-owned and outlive the call; lengths
        // validated above; fmt is a valid kernel format. The C side re-validates.
        let rc = unsafe {
            bn_cpu_expert_gemv(
                fmt.as_i32(),
                w.as_ptr(),
                w.len(),
                x.as_ptr(),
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

    pub fn expert_mgemm(
        fmt: KernelFmt,
        w: &[u8],
        x: &[f32],
        ld_x: usize,
        y: &mut [f32],
        m: usize,
    ) -> io::Result<()> {
        if !(2..=8).contains(&m) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("mgemm: m {m} not in 2..=8"),
            ));
        }
        if !y.len().is_multiple_of(m) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("mgemm: y.len() {} not a multiple of m {m}", y.len()),
            ));
        }
        let n_out = y.len() / m;
        if n_out == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "mgemm: y is empty",
            ));
        }
        let bb = fmt.block_bytes();
        if !w.len().is_multiple_of(n_out) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("mgemm: w.len() {} not a multiple of n_out {n_out}", w.len()),
            ));
        }
        let row_bytes = w.len() / n_out;
        if !row_bytes.is_multiple_of(bb) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("mgemm: row_bytes {row_bytes} not a multiple of block_bytes {bb}"),
            ));
        }
        let n_in = (row_bytes / bb) * 256;
        if n_in == 0 || x.len() < (m - 1) * ld_x + n_in {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "mgemm: x.len() {} too small for m {m} x ld_x {ld_x} + n_in {n_in}",
                    x.len()
                ),
            ));
        }
        if ld_x < n_in {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("mgemm: ld_x {ld_x} < n_in {n_in}"),
            ));
        }
        // SAFETY: slices caller-owned + outlive the call; lengths validated;
        // x[m-1 row .. +n_in] is in bounds by the check above. C re-validates.
        let rc = unsafe {
            bn_cpu_expert_mgemm(
                fmt.as_i32(),
                w.as_ptr(),
                w.len(),
                x.as_ptr(),
                ld_x,
                y.as_mut_ptr(),
                m,
                n_out,
                n_in,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }
}

#[cfg(not(beast_ffi_kernels))]
mod imp {
    use super::KernelFmt;
    use std::io;

    pub fn have_avx512() -> bool {
        false
    }

    pub fn expert_gemv(_fmt: KernelFmt, _w: &[u8], _x: &[f32], _y: &mut [f32]) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "AVX-512 kernel lib not built; use the scalar path",
        ))
    }

    pub fn expert_mgemm(
        _fmt: KernelFmt,
        _w: &[u8],
        _x: &[f32],
        _ld_x: usize,
        _y: &mut [f32],
        _m: usize,
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "AVX-512 kernel lib not built; use the scalar path",
        ))
    }
}
