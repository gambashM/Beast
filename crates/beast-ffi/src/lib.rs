//! beast-ffi — the ONLY unsafe boundary in the workspace (ADR-0003 §2).
//!
//! N2-1 Step 2: a safe wrapper around `native/io-c/beast_io.c` — batched
//! async Direct I/O (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`) with
//! aligned-superset staging for the engine's unaligned expert-slab offsets.
//!
//! Policy:
//! - `unsafe` is confined to this crate. `beast-native` and `beast-check`
//!   keep `#![forbid(unsafe_code)]`; nothing outside here may contain it.
//! - The public API has NO raw pointers: jobs are `(offset, len)` pairs and
//!   caller-owned `Vec<u8>` buffers.
//! - A `DirectIoFile` handle is single-threaded by design (the engine's I/O
//!   is serial): it is `Send` (moving a handle across threads is safe — no
//!   thread affinity) but NOT `Sync` (concurrent use of one handle would
//!   corrupt the staging arena).
//! - Degradation is honest, never silent: when the native lib was not built
//!   (non-Windows target, missing VC toolchain), `available()` returns
//!   false, `open`/`read_batch` return `Unsupported`, and the engine keeps
//!   its sequential buffered-pread path (slow-but-correct fallback).
//!
//! Queue depth: `open(path, max_outstanding)` records the window; every
//! `read_batch` call issues at most that many overlapped reads (the C side
//! clamps to `n_jobs`). The engine sizes the window per handle (expert
//! shards: 64; engram shard: 48 — the owner's QD48 anchor) and bounds the
//! in-flight bytes by batching experts in chunks.

#[cfg(beast_ffi_native)]
mod native_impl;
#[cfg(beast_ffi_native)]
pub use native_impl::{alignment, available, write_direct_file, DirectIoFile};

#[cfg(not(beast_ffi_native))]
mod stub_impl;
#[cfg(not(beast_ffi_native))]
pub use stub_impl::{alignment, available, write_direct_file, DirectIoFile};

// N2-1 Step 3: the Zen 4 AVX-512 routed-expert kernel pack (native/kernels-cpu).
// Self-degrading: `have_avx512()`/`expert_gemv`/`expert_mgemm` fall back to
// honest Unsupported/false when the kernel lib was not built (cfg not set).
mod kernels;
pub use kernels::{expert_gemv, expert_mgemm, have_avx512, KernelFmt};

// N3-2 Step 1: the Zen 4 AVX-512 VNNI/VBMI Q8_K-activation routed-expert pack
// (native/kernels-cpu/bn_q8k.c) — BIT-EXACT vs quant/matmul.rs. STANDALONE
// GATE PACK: nothing in the engine calls it yet (wiring is the E2E phase
// after N3-2 Steps 1-3). Self-degrading + INDEPENDENT of the other libs:
// `have_q8k_vbmi_vnni()`/`expert_gemv_q8k` fall back to honest
// Unsupported/false when the lib was not built (cfg not set) or the CPU
// lacks VBMI+VNNI (a STRICTER probe than have_avx512).
mod kernels_q8k;
pub use kernels_q8k::{
    dense_gemv_q8_0, dense_gemv_q8k_act, expert_gemv_q8k, expert_gemv_q8k_multi, gemm_bf16,
    gemm_dequant, have_avx512_bf16, have_avx512_gemm, have_q8k_vbmi_vnni, pin_q8k_worker,
};

// N2-2 Step 1: the RTX 2070 sm_75 dense quant-GEMV pack (native/cuda-sm75).
// Self-degrading + INDEPENDENT of the io/cpu libs: `have_device()`/`gemv` fall
// back to honest Unsupported/false when the CUDA lib was not built (no pinned
// CUDA v13.5 / no vcvars / non-Windows) or no sm_75 device is present.
// N2-2 Step 2 adds the DEVICE-RESIDENT path: `free_vram`, `DeviceTensor`
// (upload-once VRAM weights + pooled-scratch gemv) and the phase `gpu_stats`.
// The module is pub so dependents can name `beast_ffi::cuda::DeviceTensor`
// directly; the re-exports below remain the Step-1 compat surface.
pub mod cuda;
pub use cuda::{
    bit_exact as cuda_bit_exact, free_vram as cuda_free_vram, gemv as cuda_gemv,
    gemv_exact as cuda_gemv_exact, gpu_stats as cuda_gpu_stats, have_device as cuda_have_device,
    reset_gpu_stats as cuda_reset_gpu_stats, resident_tensor_count as cuda_resident_tensor_count,
    set_bit_exact as cuda_set_bit_exact, CudaFmt, DeviceTensor as CudaDeviceTensor,
    GpuStats as CudaGpuStats,
};

/// Hermetic tests: no model, no network — temp files only. They exercise the
/// native lib where it exists (Windows + built); on the stub they verify the
/// degradation contract.
#[cfg(test)]
mod tests {
    use super::*;
    use std::io;
    use std::io::Write;

    /// Unique temp-file path for a test (no third-party tempdir dep).
    fn temp_path(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "beast_ffi_test_{}_{}_{}.bin",
            name,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        p
    }

    /// Deterministic LCG fill (same recipe as the engram gather tests).
    fn fill(buf: &mut [u8], seed: u64) {
        let mut s = seed;
        for b in buf.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
    }

    #[test]
    fn degradation_contract() {
        if available() {
            assert!(alignment() >= 512);
        } else {
            // stub: open/read_batch must fail with Unsupported, never panic
            let p = temp_path("missing");
            let e = DirectIoFile::open(&p, 4).unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::Unsupported);
        }
    }

    #[cfg(windows)]
    #[test]
    fn native_alignment_is_4096() {
        if !available() {
            return; // toolchain-less Windows: honest degradation, skip
        }
        assert_eq!(alignment(), 4096);
    }

    #[cfg(windows)]
    #[test]
    fn unaligned_batch_reads_are_byte_exact() {
        if !available() {
            return;
        }
        // 16 MiB synthetic "shard"
        let path = temp_path("unaligned");
        const N: usize = 16 * 1024 * 1024;
        let mut data = vec![0u8; N];
        fill(&mut data, 0x1234_5678);
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&data).unwrap();
            f.flush().unwrap();
            f.sync_all().unwrap(); // Direct I/O reads see on-disk state
        }

        let mut dio = DirectIoFile::open(&path, 4).unwrap();
        // Real slab-offset residue classes (offset % 4096 from the model's
        // ffn_gate_exps tensors) x slab-like lengths, incl. sector-crossing.
        let heads = [160u64, 672, 1184, 1696, 2208, 2720, 3232, 3744];
        let lens = [176u64, 4096, 2304000, 8193, 3041280 % (N as u64 - 4096)];
        let mut jobs: Vec<(u64, u64)> = Vec::new();
        let mut bufs: Vec<Vec<u8>> = Vec::new();
        for (hi, &h) in heads.iter().enumerate() {
            for (li, &len) in lens.iter().enumerate() {
                let off = h + hi as u64 * 4096 + li as u64 * 997;
                let off = off & !4095;
                let off = off + h; // keep the residue class, vary the page
                if off + len > N as u64 {
                    continue;
                }
                jobs.push((off, len));
                bufs.push(vec![0u8; len as usize]);
            }
        }
        assert!(jobs.len() > 4, "test needs more jobs than max_outstanding");
        dio.read_batch(&jobs, &mut bufs).unwrap();
        for (i, &(off, len)) in jobs.iter().enumerate() {
            assert_eq!(
                bufs[i],
                &data[off as usize..off as usize + len as usize],
                "job {i} (off {off}, len {len}) mismatch"
            );
        }

        // windowing: n_jobs (32) > max_outstanding (4) — same bytes, smaller file region
        let mut jobs2: Vec<(u64, u64)> = Vec::new();
        let mut bufs2: Vec<Vec<u8>> = Vec::new();
        for j in 0..32u64 {
            let off = 4096 + j * 100_000 + 137; // unaligned, spread
            jobs2.push((off, 50_000));
            bufs2.push(vec![0u8; 50_000]);
        }
        dio.read_batch(&jobs2, &mut bufs2).unwrap();
        for (i, &(off, len)) in jobs2.iter().enumerate() {
            assert_eq!(bufs2[i], &data[off as usize..off as usize + len as usize]);
        }

        // zero-length job is a no-op success
        let mut zbuf = vec![Vec::new()];
        dio.read_batch(&[(4096, 0)], &mut zbuf).unwrap();
        assert!(zbuf[0].is_empty());

        // mismatched buf len -> error, no panic
        let mut bad = vec![vec![0u8; 10]];
        assert!(dio.read_batch(&[(4096, 11)], &mut bad).is_err());
        // length mismatch (jobs.len != bufs.len) -> error
        assert!(dio.read_batch(&[(4096, 4), (8192, 4)], &mut bad).is_err());

        std::fs::remove_file(&path).ok();
    }

    #[cfg(windows)]
    #[test]
    fn batch_equals_sequential_single_reads() {
        if !available() {
            return;
        }
        let path = temp_path("parity");
        const N: usize = 8 * 1024 * 1024;
        let mut data = vec![0u8; N];
        fill(&mut data, 0xDEAD_BEEF);
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&data).unwrap();
            f.sync_all().unwrap();
        }
        let mut dio = DirectIoFile::open(&path, 8).unwrap();
        let mut jobs: Vec<(u64, u64)> = Vec::new();
        for j in 0..16u64 {
            let off = 512 + j * 524_288 + (j * 331) % 4096; // mixed residues
            jobs.push((off, 100_000 + j * 7));
        }
        let mut batched: Vec<Vec<u8>> = jobs.iter().map(|&(_, l)| vec![0u8; l as usize]).collect();
        dio.read_batch(&jobs, &mut batched).unwrap();
        for (i, &(off, len)) in jobs.iter().enumerate() {
            let mut one = vec![0u8; len as usize];
            dio.read_batch(&[(off, len)], std::slice::from_mut(&mut one))
                .unwrap();
            assert_eq!(one, batched[i], "job {i}: batched != single");
        }
        std::fs::remove_file(&path).ok();
    }

    #[cfg(windows)]
    #[test]
    fn error_paths() {
        if !available() {
            return;
        }
        // missing file
        let missing = temp_path("does_not_exist");
        assert!(DirectIoFile::open(&missing, 4).is_err());

        // read beyond EOF fails (not silent)
        let path = temp_path("eof");
        let mut data = vec![7u8; 64 * 1024];
        fill(&mut data, 1);
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&data).unwrap();
            f.sync_all().unwrap();
        }
        let mut dio = DirectIoFile::open(&path, 4).unwrap();
        // starts inside the file, extends past it: the aligned superset
        // cannot fit under EOF -> deterministic error (never a silent short)
        let mut b = vec![vec![0u8; 1024]];
        assert!(dio.read_batch(&[(64 * 1024 - 512, 1024)], &mut b).is_err());
        // fully past EOF
        let mut b2 = vec![vec![0u8; 16]];
        assert!(dio.read_batch(&[(64 * 1024 + 16, 16)], &mut b2).is_err());
        std::fs::remove_file(&path).ok();
    }

    // ------------------------------------------------------- CUDA (Step 2)
    //
    // Device-gated: no sm_75 device / lib -> degradation contract only.

    /// Deterministic f32 fill in a bounded range (rmsnorm-like activations).
    fn fill_f32(buf: &mut [f32], seed: u64) {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        for v in buf.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = ((s >> 40) as f32 / (1u32 << 20) as f32) - 0.5;
        }
    }

    /// Valid-looking Q8_0 weight bytes: nonzero fp16 `d` + varied int8 `qs`.
    fn fake_q8_0_weights(n_out: usize, n_in: usize, seed: u64) -> Vec<u8> {
        let fmt = super::CudaFmt::Q8_0;
        let mut w = vec![0u8; n_out * fmt.row_bytes(n_in)];
        let mut s = seed;
        for blk in w.as_chunks_mut::<34>().0 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // fp16 d: exponent-only pattern -> a small positive power of two
            blk[0] = 0x00;
            blk[1] = 0x38; // fp16 2^-15 (nonzero, exactly representable)
            for q in blk[2..34].iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *q = ((s >> 33) as i8) as u8;
            }
        }
        w
    }

    #[cfg(windows)]
    #[test]
    fn cuda_resident_gemv_matches_host_gemv_and_releases() {
        if !cuda_have_device() {
            // degradation: honest errors, no panic
            assert!(CudaDeviceTensor::upload(CudaFmt::Q8_0, 4, 64, &[0u8; 4 * 68]).is_err());
            return;
        }
        // Q8_0 [n_out=64, n_in=512]: host gemv (per-call upload) vs resident
        // DeviceTensor gemv — same kernel + same activation quantization, so
        // the outputs must be BIT-IDENTICAL.
        let fmt = CudaFmt::Q8_0;
        let n_out = 64usize;
        let n_in = 512usize;
        let w = fake_q8_0_weights(n_out, n_in, 12345);
        let mut x = vec![0.0f32; n_in];
        fill_f32(&mut x, 77);
        let mut y_host = vec![0.0f32; n_out];
        cuda_gemv(fmt, &w, &x, &mut y_host).unwrap();

        let base = cuda_resident_tensor_count();
        let dev = CudaDeviceTensor::upload(fmt, n_out, n_in, &w).unwrap();
        assert_eq!(cuda_resident_tensor_count(), base + 1);
        let mut y_dev = vec![0.0f32; n_out];
        dev.gemv(&x, &mut y_dev).unwrap();
        assert_eq!(y_host, y_dev, "resident gemv != host gemv");

        // row-slice view: rows [16, 48) == host gemv of the same slice
        let view = dev.slice(16, 32).unwrap();
        let mut y_slice = vec![0.0f32; 32];
        view.gemv(&x, &mut y_slice).unwrap();
        assert_eq!(y_slice, y_host[16..48], "slice gemv mismatch");
        // out-of-bounds slice fails
        assert!(dev.slice(60, 8).is_err());
        // geometry validation
        let mut ytmp = vec![0.0f32; n_out];
        assert!(dev.gemv(&x[..n_in - 1], &mut ytmp).is_err());

        // release hook: dropping every handle returns the registry to base
        drop(view);
        drop(dev);
        assert_eq!(cuda_resident_tensor_count(), base, "release hook leaked");

        // clone semantics regression (the replay2 --incr dead-handle bug):
        // a CLONE shares the registry entry; dropping the clone must NOT
        // kill the entry out from under the original.
        let a = CudaDeviceTensor::upload(fmt, n_out, n_in, &w).unwrap();
        let b = a.clone();
        drop(a);
        let mut y2 = vec![0.0f32; n_out];
        b.gemv(&x, &mut y2).expect("clone-survives-original-drop");
        assert_eq!(y2, y_host, "surviving clone gemv mismatch");
        drop(b);
        assert_eq!(cuda_resident_tensor_count(), base, "clone release leaked");

        // free_vram sanity
        let (free, total) = cuda_free_vram().unwrap();
        assert!(free > 0 && total > 0 && free <= total);
    }

    #[cfg(windows)]
    #[test]
    fn cuda_degradation_without_device() {
        if cuda_have_device() {
            return;
        }
        assert!(cuda_free_vram().is_err());
        assert!(CudaDeviceTensor::upload(CudaFmt::F32, 1, 4, &[0u8; 16]).is_err());
        assert_eq!(cuda_resident_tensor_count(), 0);
    }

    // ------------------------------------- N2-2 Step 3: streamed prefill
    //
    // Device + cublas-DLL gated: the STANDALONE double-buffered pipeline
    // prototype (the engine never calls it). Small geometry (M=256, 4
    // blocks) — a smoke gate, not the benchmark (that is
    // examples/stream_bench.rs).

    /// BN2B full expert slab bytes for K=5120, N=2304: (K/32)*N*10.
    const STREAM_BB: usize = (5120 / 32) * 2304 * 10;

    #[cfg(windows)]
    #[test]
    fn stream_prefill_prototype_smoke() {
        if !cuda::stream_available() {
            // degradation: honest errors, no panic
            assert!(cuda::StreamSession::new(128, 5120, 2304, 1, STREAM_BB).is_err());
            assert!(cuda::stream_h2d_bench(STREAM_BB, STREAM_BB * 2, 1).is_err());
            return;
        }
        let mut s = cuda::StreamSession::new(256, 5120, 2304, 4, STREAM_BB)
            .expect("stream session create on sm_75 + cublas");
        assert!(s.vram_bytes() > 0);
        assert!(s.cublas_version() > 0);
        for _ in 0..2 {
            let t = s.run_trial().unwrap();
            assert!(
                t.gemm_checksum.is_finite() && t.gemm_checksum > 0.0,
                "GEMM checksum must be nonzero + finite (got {})",
                t.gemm_checksum
            );
            assert!(t.dma_bytes_exact, "DMA'd staging bytes must be byte-exact");
            assert!(t.h2d_ms > 0.0 && t.dequant_ms > 0.0 && t.gemm_ms > 0.0);
            assert!(t.overlap_ms > 0.0);
            // The strict "pipeline must hide something" overlap assert lives
            // in the #[ignore]d stream_prefill_overlap_timing_bench below:
            // the measured overlap benefit is ~3% (N2-2 Step 3: ovl/max
            // 1.03) at millisecond scale, while this GPU's SM clock swings
            // 1050-1860 MHz — a strict `<` at that margin flakes under
            // suite load / clock jitter (observed 2026-12-22, 2/2 full-suite
            // runs, passes solo). Correctness stays in `cargo test`; the
            // timing claim is bench-only.
            eprintln!(
                "overlap {:.3} ms vs serial {:.3} ms (h2d {:.3} + gemm {:.3}) — bench-only timing claim",
                t.overlap_ms,
                t.h2d_ms + t.gemm_ms,
                t.h2d_ms,
                t.gemm_ms
            );
        }
    }

    /// Bench-only timing claim (N3-1 Step 1/2 flake fix): the strict
    /// "overlapped < serial sum" assertion. Run deliberately with
    /// `cargo test -p beast-ffi -- --ignored` on an idle GPU; never part of
    /// the default suite (clock-swing-fragile at the ~3% overlap margin).
    #[cfg(windows)]
    #[test]
    #[ignore]
    fn stream_prefill_overlap_timing_bench() {
        if !cuda::stream_available() {
            eprintln!("SKIP: no sm_75 device / cublas");
            return;
        }
        let mut s = cuda::StreamSession::new(256, 5120, 2304, 4, STREAM_BB)
            .expect("stream session create on sm_75 + cublas");
        let t = s.run_trial().unwrap();
        assert!(t.overlap_ms > 0.0);
        assert!(
            t.overlap_ms < t.h2d_ms + t.gemm_ms,
            "overlap {} ms >= serial sum {} ms — pipeline not overlapping",
            t.overlap_ms,
            t.h2d_ms + t.gemm_ms
        );
    }
}
