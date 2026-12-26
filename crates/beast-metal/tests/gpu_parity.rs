#![allow(clippy::chunks_exact_to_as_chunks)]

//! GPU parity tests: every kernel vs its in-crate CPU reference.
//! Gate (NOTES_N3_4.md): `max_rel <= 1e-5`, `cosine >= 0.999999`, and
//! exact greedy argmax / top-k index order on the synthetic vocab test.
//! Tests skip (with a message) when no Metal device is available.

use beast_metal::arena::Arena;
use beast_metal::error::MetalError;
use beast_metal::fp16::f32_to_fp16;
use beast_metal::hc::{build_hc_mixes, hc_mixes_from_row, hc_post, hc_pre};
use beast_metal::kernels;
use beast_metal::kernels::{gemm_resident_q8k, quantize_act_q8k};
use beast_metal::ops::{
    argmax, histogram_64, rms_norm_row, rms_norm_weighted, swiglu_clamp, top_k_indices,
};
use beast_metal::parity::assert_parity;
use beast_metal::quant::{gemm_cpu, quantize_row_q8_k, Q8KBlock, QuantType};
use beast_metal::{MetalContext, QuantType as QT};

fn ctx() -> Option<MetalContext> {
    match MetalContext::new() {
        Ok(c) => {
            if let Err(e) = c.warmup() {
                eprintln!("warmup failed, skipping GPU tests: {e}");
                return None;
            }
            Some(c)
        }
        Err(e) => {
            eprintln!("no Metal device, skipping GPU tests: {e}");
            None
        }
    }
}

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next_u64() % 10_000) as f32 / 10_000.0)
    }
    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = self.next_u64() as u8;
        }
    }
}

fn set_half(buf: &mut [u8], off: usize, v: f32) {
    buf[off..off + 2].copy_from_slice(&f32_to_fp16(v).to_le_bytes());
}

fn gemm_ref(wt: QT, w: &[u8], n_rows: usize, n_cols: usize, x: &[f32], m: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n_rows];
    gemm_cpu(wt, w, n_rows, n_cols, x, m, &mut y).unwrap();
    y
}

#[test]
fn gemm_f32_parity() {
    let Some(c) = ctx() else { return };
    let (m, n_rows, n_cols) = (3, 8, 32);
    let mut rng = Lcg(0xF32_0000_0000_0001);
    let w: Vec<f32> = (0..n_rows * n_cols)
        .map(|_| rng.next_f32(-1.0, 1.0))
        .collect();
    let x: Vec<f32> = (0..m * n_cols).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let wb: Vec<u8> = w.iter().flat_map(|&f| f.to_le_bytes()).collect();
    let got = kernels::gemm(&c, QuantType::F32, &wb, n_rows, n_cols, &x, m).unwrap();
    assert_parity(
        &got,
        &gemm_ref(QuantType::F32, &wb, n_rows, n_cols, &x, m),
        "gemm_f32",
    );
}

#[test]
fn gemm_bf16_parity() {
    let Some(c) = ctx() else { return };
    let (m, n_rows, n_cols) = (2, 5, 16);
    let mut rng = Lcg(0xB16_0000_0000_0002);
    let w: Vec<u8> = (0..n_rows * n_cols)
        .flat_map(|_| beast_metal::fp16::f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)).to_le_bytes())
        .collect();
    let x: Vec<f32> = (0..m * n_cols).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let got = kernels::gemm(&c, QuantType::BF16, &w, n_rows, n_cols, &x, m).unwrap();
    assert_parity(
        &got,
        &gemm_ref(QuantType::BF16, &w, n_rows, n_cols, &x, m),
        "gemm_bf16",
    );
}

#[test]
fn gemm_q8_0_parity() {
    let Some(c) = ctx() else { return };
    let (m, n_rows, n_cols) = (2, 4, 64);
    let mut rng = Lcg(0x808_0000_0000_0003);
    let mut w = vec![0u8; n_rows * (n_cols / 32) * 34];
    rng.fill_bytes(&mut w);
    for blk in w.chunks_exact_mut(34) {
        set_half(blk, 0, 0.5);
    }
    let x: Vec<f32> = (0..m * n_cols).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let got = kernels::gemm(&c, QuantType::Q8_0, &w, n_rows, n_cols, &x, m).unwrap();
    assert_parity(
        &got,
        &gemm_ref(QuantType::Q8_0, &w, n_rows, n_cols, &x, m),
        "gemm_q8_0",
    );
}

#[test]
fn gemm_q6_k_parity() {
    let Some(c) = ctx() else { return };
    let (m, n_rows, n_cols) = (2, 3, 512);
    let mut rng = Lcg(0x606_0000_0000_0004);
    let mut w = vec![0u8; n_rows * (n_cols / 256) * 210];
    rng.fill_bytes(&mut w);
    for blk in w.chunks_exact_mut(210) {
        set_half(blk, 208, 0.5);
    }
    let x: Vec<f32> = (0..m * n_cols)
        .map(|_| rng.next_f32(-1.0, 1.0) * 0.5)
        .collect();
    let got = kernels::gemm(&c, QuantType::Q6_K, &w, n_rows, n_cols, &x, m).unwrap();
    assert_parity(
        &got,
        &gemm_ref(QuantType::Q6_K, &w, n_rows, n_cols, &x, m),
        "gemm_q6_k",
    );
}

#[test]
fn gemm_q5_k_parity() {
    let Some(c) = ctx() else { return };
    let (m, n_rows, n_cols) = (2, 3, 512);
    let mut rng = Lcg(0x505_0000_0000_0005);
    let mut w = vec![0u8; n_rows * (n_cols / 256) * 176];
    rng.fill_bytes(&mut w);
    for blk in w.chunks_exact_mut(176) {
        set_half(blk, 0, 0.5);
        set_half(blk, 2, 0.25);
    }
    let x: Vec<f32> = (0..m * n_cols)
        .map(|_| rng.next_f32(-1.0, 1.0) * 0.5)
        .collect();
    let got = kernels::gemm(&c, QuantType::Q5_K, &w, n_rows, n_cols, &x, m).unwrap();
    assert_parity(
        &got,
        &gemm_ref(QuantType::Q5_K, &w, n_rows, n_cols, &x, m),
        "gemm_q5_k",
    );
}

fn iq_gemm_parity(wt: QuantType, seed: u64, bb: usize) {
    let Some(c) = ctx() else { return };
    let (m, n_rows, n_cols) = (2usize, 3usize, 512usize);
    let mut rng = Lcg(seed);
    let mut w = vec![0u8; n_rows * (n_cols / 256) * bb];
    rng.fill_bytes(&mut w);
    for blk in w.chunks_exact_mut(bb) {
        set_half(blk, 0, 0.5);
    }
    let x: Vec<f32> = (0..m * n_cols)
        .map(|_| rng.next_f32(-1.0, 1.0) * 0.5)
        .collect();
    let got = kernels::gemm(&c, wt, &w, n_rows, n_cols, &x, m).unwrap();
    let want = gemm_ref(wt, &w, n_rows, n_cols, &x, m);
    let p = beast_metal::parity::parity(&got, &want);
    eprintln!(
        "{:?}: max_rel {:.3e} max_abs {:.3e} cosine {:.9}",
        wt, p.max_rel, p.max_abs, p.cosine
    );
    assert_parity(&got, &want, wt.name());
}

#[test]
fn gemm_iq2_xxs_parity() {
    iq_gemm_parity(QuantType::IQ2_XXS, 0x0202_0000_0000_00B2, 66);
}

#[test]
fn gemm_iq2_s_parity() {
    iq_gemm_parity(QuantType::IQ2_S, 0x0210_0000_0000_00B2, 82);
}

#[test]
fn gemm_iq3_xxs_parity() {
    iq_gemm_parity(QuantType::IQ3_XXS, 0x0303_0000_0000_00B3, 98);
}

fn resident_gemm_parity(wt: QuantType, n_rows: usize, n_cols: usize, seed: u64) {
    use beast_metal::arena::Arena;
    use beast_metal::kernels::ResidentWeight;
    let Some(c) = ctx() else { return };
    let m = 1usize;
    let bb = wt.block_bytes();
    let be = wt.block_elems();
    let mut rng = Lcg(seed);
    let mut w = vec![0u8; n_rows * (n_cols / be) * bb];
    rng.fill_bytes(&mut w);
    // Scale halves at the block layout offsets used by the IQ/K tests.
    match wt {
        QuantType::Q6_K => {
            for blk in w.chunks_exact_mut(bb) {
                set_half(blk, 208, 0.5);
            }
        }
        QuantType::Q5_K => {
            for blk in w.chunks_exact_mut(bb) {
                set_half(blk, 0, 0.5);
                set_half(blk, 2, 0.25);
            }
        }
        _ => {
            for blk in w.chunks_exact_mut(bb) {
                set_half(blk, 0, 0.5);
            }
        }
    }
    let x: Vec<f32> = (0..m * n_cols)
        .map(|_| rng.next_f32(-1.0, 1.0) * 0.5)
        .collect();
    let rw = ResidentWeight::upload(&c, wt, &w, n_rows, n_cols).unwrap();
    let mut arena = Arena::new(&c, 1 << 20).unwrap();
    let x_slice = arena.alloc(m * n_cols * 4, 16).unwrap();
    let arena_buf = arena.buffer().clone();
    c.buffer_write(
        &arena_buf,
        &beast_metal::context::f32_bytes(&x),
        x_slice.offset,
    )
    .unwrap();
    let y_slice = arena.alloc(m * n_rows * 4, 16).unwrap();
    kernels::gemm_resident(
        &c,
        &rw,
        &arena_buf,
        x_slice.offset,
        m,
        &arena_buf,
        y_slice.offset,
        &mut arena,
    )
    .unwrap();
    let mut bytes = vec![0u8; m * n_rows * 4];
    c.buffer_read(&arena_buf, &mut bytes, y_slice.offset)
        .unwrap();
    let got: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|ch| f32::from_bits(u32::from_le_bytes(*ch)))
        .collect();
    assert_parity(
        &got,
        &gemm_ref(wt, &w, n_rows, n_cols, &x, m),
        &format!("gemm_resident {wt:?} {n_rows}x{n_cols}"),
    );
}

#[test]
fn gemm_resident_real_q6_k_from_shard() {
    // Model-gated: BEAST_MODEL_DIR=/Volumes/Work/Models/DeepSeek-1214-Stage2.
    // Real Q6_K bytes via upload_file vs CPU gemm_cpu on the same bytes.
    use beast_metal::arena::Arena;
    use beast_metal::kernels::ResidentWeight;
    let Ok(dir) = std::env::var("BEAST_MODEL_DIR") else {
        eprintln!("BEAST_MODEL_DIR unset, skipping real-shard Q6_K test");
        return;
    };
    let Some(c) = ctx() else { return };
    let loaded =
        beast_metal::gguf_stage2::load_stage2(std::path::Path::new(&dir), 33, 40, u64::MAX / 2)
            .unwrap();
    let d = loaded.get("blk.33.attn_q_a.weight").unwrap();
    let (rows, cols) = d.matrix_shape().unwrap();
    let w = d.read_bytes().unwrap();
    eprintln!(
        "real Q6_K: rows={rows} cols={cols} bytes={} first_block_d_u16={}",
        w.len(),
        u16::from_le_bytes([w[208], w[209]])
    );
    let mut rng = Lcg(0x6A6A_0000_0000_0001);
    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32(-1.0, 1.0) * 0.027).collect();
    let rw = ResidentWeight::upload_file(
        &c,
        &d.path,
        d.file_offset,
        d.nbytes,
        QuantType::Q6_K,
        rows,
        cols,
    )
    .unwrap();
    let mut arena = Arena::new(&c, 1 << 20).unwrap();
    let x_slice = arena.alloc(cols * 4, 16).unwrap();
    let arena_buf = arena.buffer().clone();
    c.buffer_write(
        &arena_buf,
        &beast_metal::context::f32_bytes(&x),
        x_slice.offset,
    )
    .unwrap();
    let y_slice = arena.alloc(rows * 4, 16).unwrap();
    kernels::gemm_resident(
        &c,
        &rw,
        &arena_buf,
        x_slice.offset,
        1,
        &arena_buf,
        y_slice.offset,
        &mut arena,
    )
    .unwrap();
    let mut bytes = vec![0u8; rows * 4];
    c.buffer_read(&arena_buf, &mut bytes, y_slice.offset)
        .unwrap();
    let got: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|ch| f32::from_bits(u32::from_le_bytes(*ch)))
        .collect();
    let want = gemm_ref(QuantType::Q6_K, &w, rows, cols, &x, 1);
    eprintln!(
        "real Q6_K got[..6]={:?} want[..6]={:?} got_norm={:.4} want_norm={:.4}",
        &got[..6.min(got.len())],
        &want[..6.min(want.len())],
        got.iter().map(|v| v * v).sum::<f32>().sqrt(),
        want.iter().map(|v| v * v).sum::<f32>().sqrt()
    );
    assert_parity(&got, &want, "gemm_resident real blk.33.attn_q_a Q6_K");
}

#[test]
fn upload_file_roundtrip() {
    use beast_metal::kernels::ResidentWeight;
    let Some(c) = ctx() else { return };
    let mut rng = Lcg(0xF1E_0000_0000_0001);
    // Q6_K, 3 rows x 512 cols: 3 * 2 blocks * 210 bytes.
    let payload: Vec<u8> = (0..1260).map(|_| rng.next_u64() as u8).collect();
    let path = std::env::temp_dir().join("beast_upload_file_test.bin");
    let mut file = std::fs::File::create(&path).unwrap();
    std::io::Write::write_all(&mut file, &[0xAAu8; 1000]).unwrap();
    std::io::Write::write_all(&mut file, &payload).unwrap();
    drop(file);
    let rw = ResidentWeight::upload_file(
        &c,
        &path,
        1000,
        payload.len() as u64,
        QuantType::Q6_K,
        3,
        512,
    )
    .unwrap();
    let mut back = vec![0u8; payload.len()];
    c.buffer_read(&rw.buffer, &mut back, 0).unwrap();
    assert_eq!(
        back, payload,
        "upload_file buffer contents differ from file"
    );
    std::fs::remove_file(&path).ok();
}

#[test]
fn gemm_resident_q6_k_parity() {
    resident_gemm_parity(QuantType::Q6_K, 3, 512, 0x606_0000_0000_00A1);
}

#[test]
fn gemm_resident_m1_all_quant_formats() {
    // `resident_gemm_parity` runs at m == 1, i.e. the simdgroup
    // `*_m1` GEMV kernels used by the Stage-2 decode hot path.
    // Cover all six quantized formats so a future edit to one
    // `*_m1` kernel (or its dispatch) cannot silently break m == 1
    // parity while the m == 2 tests still pass.
    for (wt, seed) in [
        (QuantType::Q8_0, 0x808_0000_0000_00A1),
        (QuantType::Q5_K, 0x505_0000_0000_00A1),
        (QuantType::Q6_K, 0x606_0000_0000_00A1),
        (QuantType::IQ2_XXS, 0x0202_0000_0000_00A1),
        (QuantType::IQ2_S, 0x0210_0000_0000_00A1),
        (QuantType::IQ3_XXS, 0x0303_0000_0000_00A1),
    ] {
        resident_gemm_parity(wt, 3, 512, seed);
    }
}

fn quant_gemm_m1_parity(wt: QuantType, seed: u64) {
    // Generic `kernels::gemm` at m == 1 (same `*_m1` kernels, offset 0).
    let Some(c) = ctx() else { return };
    let (m, n_rows, n_cols) = (1usize, 3usize, 512usize);
    let bb = wt.block_bytes();
    let be = wt.block_elems();
    let mut rng = Lcg(seed);
    let mut w = vec![0u8; n_rows * (n_cols / be) * bb];
    rng.fill_bytes(&mut w);
    match wt {
        QuantType::Q6_K => {
            for blk in w.chunks_exact_mut(bb) {
                set_half(blk, 208, 0.5);
            }
        }
        QuantType::Q5_K => {
            for blk in w.chunks_exact_mut(bb) {
                set_half(blk, 0, 0.5);
                set_half(blk, 2, 0.25);
            }
        }
        _ => {
            for blk in w.chunks_exact_mut(bb) {
                set_half(blk, 0, 0.5);
            }
        }
    }
    let x: Vec<f32> = (0..m * n_cols)
        .map(|_| rng.next_f32(-1.0, 1.0) * 0.5)
        .collect();
    let got = kernels::gemm(&c, wt, &w, n_rows, n_cols, &x, m).unwrap();
    assert_parity(
        &got,
        &gemm_ref(wt, &w, n_rows, n_cols, &x, m),
        &format!("gemm m1 {wt:?}"),
    );
}

#[test]
fn gemm_m1_all_quant_formats() {
    for (wt, seed) in [
        (QuantType::Q8_0, 0x808_0000_0000_00B1),
        (QuantType::Q5_K, 0x505_0000_0000_00B1),
        (QuantType::Q6_K, 0x606_0000_0000_00B1),
        (QuantType::IQ2_XXS, 0x0202_0000_0000_00B1),
        (QuantType::IQ2_S, 0x0210_0000_0000_00B1),
        (QuantType::IQ3_XXS, 0x0303_0000_0000_00B1),
    ] {
        quant_gemm_m1_parity(wt, seed);
    }
}

#[test]
fn gemm_resident_q6_k_subnormal_d() {
    // Regression: real UD Q6_K blocks carry subnormal fp16 d scales
    // (e.g. 0x815A). `half_bits_to_float` mapped subnormals onto float
    // subnormal bit patterns (2^-125 too small), so every Q6_K GEMM
    // on real shards returned exactly 0. Normal d (0.5 in the other
    // tests) masked it.
    use beast_metal::arena::Arena;
    use beast_metal::kernels::ResidentWeight;
    let Some(c) = ctx() else { return };
    let (m, n_rows, n_cols) = (2usize, 3usize, 512usize);
    let bb = QuantType::Q6_K.block_bytes();
    let mut rng = Lcg(0x606_0000_0000_00A3);
    let mut w = vec![0u8; n_rows * (n_cols / 256) * bb];
    rng.fill_bytes(&mut w);
    for blk in w.chunks_exact_mut(bb) {
        blk[208..210].copy_from_slice(&0x815A_u16.to_le_bytes());
    }
    let x: Vec<f32> = (0..m * n_cols)
        .map(|_| rng.next_f32(-1.0, 1.0) * 0.5)
        .collect();
    let rw = ResidentWeight::upload(&c, QuantType::Q6_K, &w, n_rows, n_cols).unwrap();
    let mut arena = Arena::new(&c, 1 << 16).unwrap();
    let x_slice = arena.alloc(m * n_cols * 4, 16).unwrap();
    let arena_buf = arena.buffer().clone();
    c.buffer_write(
        &arena_buf,
        &beast_metal::context::f32_bytes(&x),
        x_slice.offset,
    )
    .unwrap();
    let y_slice = arena.alloc(m * n_rows * 4, 16).unwrap();
    kernels::gemm_resident(
        &c,
        &rw,
        &arena_buf,
        x_slice.offset,
        m,
        &arena_buf,
        y_slice.offset,
        &mut arena,
    )
    .unwrap();
    let mut bytes = vec![0u8; m * n_rows * 4];
    c.buffer_read(&arena_buf, &mut bytes, y_slice.offset)
        .unwrap();
    let got: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|ch| f32::from_bits(u32::from_le_bytes(*ch)))
        .collect();
    assert_parity(
        &got,
        &gemm_ref(QuantType::Q6_K, &w, n_rows, n_cols, &x, m),
        "gemm_resident Q6_K subnormal d",
    );
}

#[test]
fn gemm_resident_q6_k_real_wo_a_geometry() {
    // wo_a shape on real shards: rows=8192 (8 groups x 1024), cols=4096.
    resident_gemm_parity(QuantType::Q6_K, 8192, 4096, 0x606_0000_0000_00A2);
}

#[test]
fn gemm_resident_expert_stack_byte_offset() {
    // Regression: 3-D expert stacks share one MTLBuffer and are
    // distinguished only by `byte_offset` (host passes [lo, hi];
    // kernels reconstruct (hi << 32) | lo). Before the fix the kernels
    // swapped lo/hi, so every non-zero offset read out of bounds —
    // standalone tensors (offset 0) and per-expert `gemm` tests passed
    // while real-shard routed experts produced garbage.
    use beast_metal::arena::Arena;
    use beast_metal::kernels::ResidentWeight;
    let Some(c) = ctx() else { return };
    let (m, n_rows, n_cols) = (2usize, 3usize, 512usize);
    let bb = QuantType::IQ2_S.block_bytes();
    let expert_bytes = n_rows * (n_cols / 256) * bb;
    let mut rng = Lcg(0x0514_0000_0000_00E5);
    let mut stack = Vec::with_capacity(3 * expert_bytes);
    for _ in 0..3 {
        let mut expert = vec![0u8; expert_bytes];
        rng.fill_bytes(&mut expert);
        for blk in expert.chunks_exact_mut(bb) {
            set_half(blk, 0, 0.5);
        }
        stack.extend_from_slice(&expert);
    }
    let x: Vec<f32> = (0..m * n_cols)
        .map(|_| rng.next_f32(-1.0, 1.0) * 0.5)
        .collect();
    let base = ResidentWeight::upload(&c, QuantType::IQ2_S, &stack, 3 * n_rows, n_cols).unwrap();
    let mut arena = Arena::new(&c, 1 << 16).unwrap();
    let x_slice = arena.alloc(m * n_cols * 4, 16).unwrap();
    let arena_buf = arena.buffer().clone();
    c.buffer_write(
        &arena_buf,
        &beast_metal::context::f32_bytes(&x),
        x_slice.offset,
    )
    .unwrap();
    for e in 0..3usize {
        let mut w = base.clone();
        w.n_rows = n_rows;
        w.byte_offset = e as u64 * expert_bytes as u64;
        let y_slice = arena.alloc(m * n_rows * 4, 16).unwrap();
        kernels::gemm_resident(
            &c,
            &w,
            &arena_buf,
            x_slice.offset,
            m,
            &arena_buf,
            y_slice.offset,
            &mut arena,
        )
        .unwrap();
        let mut bytes = vec![0u8; m * n_rows * 4];
        c.buffer_read(&arena_buf, &mut bytes, y_slice.offset)
            .unwrap();
        let got: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|ch| f32::from_bits(u32::from_le_bytes(*ch)))
            .collect();
        let want = gemm_ref(
            QuantType::IQ2_S,
            &stack[e * expert_bytes..(e + 1) * expert_bytes],
            n_rows,
            n_cols,
            &x,
            m,
        );
        assert_parity(&got, &want, &format!("gemm_resident expert {e}"));
    }
}

#[test]
fn rope_compressed_gpu_vs_cpu() {
    // Compressed (YaRN) regime: GPU `rope` kernel fed by the host cache
    // builder vs pure-Rust `rope_apply`, short and long positions.
    // Gate: max_rel <= 1e-6, cosine >= 0.999999, zero NaN/Inf.
    use beast_metal::arena::Arena;
    use beast_metal::parity::parity;
    use beast_metal::rope::{rope_apply, rope_cache_compressed};
    let Some(c) = ctx() else { return };
    let (row_len, offset, n_dims) = (512usize, 448usize, 64usize);
    for pos in [0usize, 17, 4096, 65_536] {
        let mut rng = Lcg(0x0090_1000_0000_0000_u64 ^ (pos as u64));
        let row: Vec<f32> = (0..row_len).map(|_| rng.next_f32(-2.5, 2.5)).collect();
        let cache = rope_cache_compressed(pos, n_dims, 160_000.0, 16.0, 32.0, 1.0, 65_536);
        let mut want = row.clone();
        rope_apply(&mut want, offset, n_dims, &cache);
        let mut arena = Arena::new(&c, 1 << 16).unwrap();
        let slice = arena.alloc(row_len * 4, 16).unwrap();
        let arena_buf = arena.buffer().clone();
        c.buffer_write(
            &arena_buf,
            &beast_metal::context::f32_bytes(&row),
            slice.offset,
        )
        .unwrap();
        kernels::rope_into(
            &c,
            &arena_buf,
            slice.offset,
            row_len,
            1,
            offset,
            n_dims,
            &cache,
            false,
            &mut arena,
        )
        .unwrap();
        let mut bytes = vec![0u8; row_len * 4];
        c.buffer_read(&arena_buf, &mut bytes, slice.offset).unwrap();
        let got: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|ch| f32::from_bits(u32::from_le_bytes(*ch)))
            .collect();
        assert!(
            got.iter().all(|v| v.is_finite()),
            "pos {pos}: non-finite GPU output"
        );
        assert!(
            want.iter().all(|v| v.is_finite()),
            "pos {pos}: non-finite CPU output"
        );
        let p = parity(&got, &want);
        assert!(p.max_rel <= 1e-6, "pos {pos}: max_rel {} > 1e-6", p.max_rel);
        assert!(p.cosine >= 0.999999, "pos {pos}: cosine {}", p.cosine);
        // Outside the rotate window the kernel must not touch the row.
        assert_eq!(&got[..offset], &row[..offset], "pos {pos}: prefix modified");
    }
}

#[test]
fn iq_dequant_matches_golden_bit_exact() {
    // CPU dequant vs the frozen-oracle goldens (read-only, sibling crate).
    // File format: 'BNQ1' | u32 gguf_type | u32 n_blocks | u32 block_bytes |
    // u32 out_elems | blocks | n_blocks*out_elems*u32 expected f32 bits.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../beast-native/tests/golden");
    for (fname, qt) in [
        ("iq2_xxs.bin", QuantType::IQ2_XXS),
        ("iq2_s.bin", QuantType::IQ2_S),
        ("iq3_xxs.bin", QuantType::IQ3_XXS),
    ] {
        let data = std::fs::read(dir.join(fname)).unwrap_or_else(|e| panic!("{fname}: {e}"));
        assert_eq!(
            u32::from_le_bytes(data[0..4].try_into().unwrap()),
            0x314E_5142
        );
        let gguf_type = i64::from(u32::from_le_bytes(data[4..8].try_into().unwrap()));
        let n_blocks = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let block_bytes = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let out_elems = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
        assert_eq!(gguf_type, qt as i64, "{fname}: gguf type");
        assert_eq!(block_bytes, qt.block_bytes(), "{fname}: block bytes");
        let blocks = &data[20..20 + n_blocks * block_bytes];
        let exp_bits: Vec<u32> = data[20 + n_blocks * block_bytes..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(exp_bits.len(), n_blocks * out_elems);
        let mut dst = vec![0.0f32; n_blocks * out_elems];
        beast_metal::quant::dequantize_row(qt, blocks, &mut dst).unwrap();
        for (i, (&got, &exp)) in dst.iter().zip(exp_bits.iter()).enumerate() {
            // The goldens contain a NaN-scale block (fp16 0x7d6e); NaN
            // payload/sign propagation differs between debug and release
            // codegen, so accept any NaN when the golden is NaN. All
            // finite/Inf values must remain bit-exact.
            let exp_val = f32::from_bits(exp);
            assert!(
                exp_val.is_nan() && got.is_nan() || got.to_bits() == exp,
                "{fname}: element {i} bit mismatch: got {:#x} ({got}), expected {exp:#x} ({exp_val})",
                got.to_bits()
            );
        }
    }
}

#[test]
fn gemm_q6_k_synthetic_vocab_argmax() {
    // Full 129,280-row Q6_K projection (one 256-wide block per row,
    // 27.1 MiB), mirroring `output.weight`'s format at full vocab width.
    let Some(c) = ctx() else { return };
    let (n_rows, n_cols, m) = (129_280usize, 256usize, 1usize);
    let mut rng = Lcg(0x1292_8000_0000_0006);
    let mut w = vec![0u8; n_rows * 210];
    rng.fill_bytes(&mut w);
    for blk in w.chunks_exact_mut(210) {
        set_half(blk, 208, 0.25);
    }
    let x: Vec<f32> = (0..n_cols).map(|_| rng.next_f32(-1.0, 1.0) * 0.2).collect();
    let got = kernels::gemm(&c, QuantType::Q6_K, &w, n_rows, n_cols, &x, m).unwrap();
    let want = gemm_ref(QuantType::Q6_K, &w, n_rows, n_cols, &x, m);
    assert_parity(&got, &want, "gemm_q6_k vocab 129280");
    assert_eq!(
        argmax(&got),
        argmax(&want),
        "greedy argmax must match exactly"
    );
    let (ids, vals) = kernels::topk(&c, &got, 8).unwrap();
    assert_eq!(ids, top_k_indices(&got, 8), "GPU top-k order vs CPU");
    for (&gi, want_v) in vals.iter().zip(ids.iter().map(|&i| got[i as usize])) {
        assert!((gi - want_v).abs() < 1e-6);
    }
}

#[test]
fn rmsnorm_and_weighted_parity() {
    let Some(c) = ctx() else { return };
    let (rows, n) = (4usize, 5120usize);
    let mut rng = Lcg(0x5120_0000_0000_0007);
    let x: Vec<f32> = (0..rows * n).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let w: Vec<f32> = (0..n).map(|_| rng.next_f32(0.5, 1.5)).collect();
    let got = kernels::rmsnorm(&c, &x, n, 1e-20).unwrap();
    let mut want = vec![0.0f32; x.len()];
    for r in 0..rows {
        rms_norm_row(&x[r * n..(r + 1) * n], 1e-20, &mut want[r * n..(r + 1) * n]);
    }
    assert_parity(&got, &want, "rmsnorm");
    let got = kernels::rmsnorm_weighted(&c, &x, &w, n, 1e-20).unwrap();
    let mut want = vec![0.0f32; x.len()];
    for r in 0..rows {
        rms_norm_weighted(
            &x[r * n..(r + 1) * n],
            &w,
            1e-20,
            &mut want[r * n..(r + 1) * n],
        );
    }
    assert_parity(&got, &want, "rmsnorm_weighted");
}

#[test]
fn swiglu_clamp_parity() {
    let Some(c) = ctx() else { return };
    let mut rng = Lcg(0x5100_0000_0000_0008);
    let gate: Vec<f32> = (0..4096).map(|_| rng.next_f32(-15.0, 15.0)).collect();
    let up: Vec<f32> = (0..4096).map(|_| rng.next_f32(-15.0, 15.0)).collect();
    let got = kernels::swiglu_clamp(&c, &gate, &up, 10.0).unwrap();
    let want: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| swiglu_clamp(g, u, 10.0))
        .collect();
    assert_parity(&got, &want, "swiglu_clamp");
}

#[test]
fn hc_pre_post_parity_hc_1_to_8() {
    let Some(c) = ctx() else { return };
    let (n_embd, nt) = (64usize, 3usize);
    for hc in 1..=8usize {
        let mut rng = Lcg(0x6C0_0000_0000_0000 + hc as u64);
        let x: Vec<f32> = (0..hc * n_embd * nt)
            .map(|_| rng.next_f32(-1.0, 1.0))
            .collect();
        let w: Vec<f32> = (0..hc * nt).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let mut want = vec![0.0f32; n_embd * nt];
        hc_pre(&x, n_embd, hc, nt, &w, &mut want);
        assert_parity(
            &kernels::hc_pre(&c, &x, n_embd, hc, nt, &w).unwrap(),
            &want,
            "hc_pre",
        );
        let x1: Vec<f32> = (0..n_embd * nt).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let post: Vec<f32> = (0..hc * nt).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let mut comb = vec![0.0f32; hc * hc * nt];
        for v in comb.iter_mut() {
            *v = rng.next_f32(-1.0, 1.0);
        }
        let mut want = vec![0.0f32; hc * n_embd * nt];
        hc_post(&x1, &x, &post, &comb, n_embd, hc, nt, &mut want);
        assert_parity(
            &kernels::hc_post(&c, &x1, &x, &post, &comb, n_embd, hc, nt).unwrap(),
            &want,
            "hc_post",
        );
    }
}

#[test]
fn hc_mixes_gpu_hc_fn_then_cpu_affine() {
    // GPU covers the hc_fn GEMM; affine/sinkhorn stay CPU (4x4 tiny).
    // Compare against the full CPU build_hc_mixes (F32 hc_fn).
    let Some(c) = ctx() else { return };
    let (n_embd, hc, nt) = (16usize, 4usize, 2usize);
    let mut rng = Lcg(0x6C4_0000_0000_0009);
    let x: Vec<f32> = (0..hc * n_embd * nt)
        .map(|_| rng.next_f32(-1.0, 1.0))
        .collect();
    let dim = beast_metal::hc::hc_mix_dim(hc);
    let fn_w: Vec<f32> = (0..dim * hc * n_embd)
        .map(|_| rng.next_f32(-0.2, 0.2))
        .collect();
    let fn_bytes: Vec<u8> = fn_w.iter().flat_map(|&f| f.to_le_bytes()).collect();
    let scale = [1.0f32, 1.0, 1.0];
    let base = vec![0.0f32; dim];
    let cpu = build_hc_mixes(
        &x,
        n_embd,
        hc,
        nt,
        QuantType::F32,
        &fn_bytes,
        &scale,
        &base,
        1e-20,
        1e-6,
        20,
    )
    .unwrap();
    // Per-token GPU path.
    let mut pre = vec![0.0f32; hc * nt];
    let mut post = vec![0.0f32; hc * nt];
    let mut comb = vec![0.0f32; hc * hc * nt];
    for t in 0..nt {
        let mut normed = vec![0.0f32; hc * n_embd];
        rms_norm_row(
            &x[t * hc * n_embd..(t + 1) * hc * n_embd],
            1e-20,
            &mut normed,
        );
        let row =
            kernels::gemm(&c, QuantType::F32, &fn_bytes, dim, hc * n_embd, &normed, 1).unwrap();
        let mixes = hc_mixes_from_row(&row, hc, &scale, &base, 1e-6, 20).unwrap();
        for h in 0..hc {
            pre[h * nt + t] = mixes.pre[h];
            post[h * nt + t] = mixes.post[h];
        }
        for dst in 0..hc {
            for src in 0..hc {
                comb[(dst * hc + src) * nt + t] = mixes.comb[dst * hc + src];
            }
        }
    }
    assert_parity(&pre, &cpu.pre, "hc_mixes pre");
    assert_parity(&post, &cpu.post, "hc_mixes post");
    assert_parity(&comb, &cpu.comb, "hc_mixes comb");
}

#[test]
fn topk_and_minmax_and_histogram_parity() {
    let Some(c) = ctx() else { return };
    let mut rng = Lcg(0x1292_8000_0000_0010);
    let mut logits: Vec<f32> = (0..129_280).map(|_| rng.next_f32(-5.0, 5.0)).collect();
    // Injected exact ties for the top value (lowest index must win).
    logits[10] = 9.0;
    logits[999] = 9.0;
    logits[129_279] = 9.0;
    let (ids, vals) = kernels::topk(&c, &logits, 16).unwrap();
    assert_eq!(ids, top_k_indices(&logits, 16));
    assert_eq!(ids[0], 10);
    for (i, &id) in ids.iter().enumerate() {
        assert_eq!(vals[i], logits[id as usize]);
    }
    let (lo, hi) = kernels::logits_minmax(&c, &logits).unwrap();
    let flo = logits.iter().cloned().fold(f32::INFINITY, f32::min);
    let fhi = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    assert_eq!((lo, hi), (flo, fhi));
    let mut want = [0u32; 64];
    histogram_64(&logits, flo, fhi, &mut want);
    assert_eq!(kernels::histogram_64(&c, &logits, flo, fhi).unwrap(), want);
}

#[test]
fn dispatch_split_event_and_memory_guard() {
    use beast_metal::ffi;
    let Some(c) = ctx() else { return };
    // Stage A: gemm_f32 1x2. Stage B: rmsnorm on its own 2-wide row.
    let w = c.make_buffer(&f32_bytes(&[1.0, 2.0])).unwrap();
    let x = c.make_buffer(&f32_bytes(&[3.0, 4.0])).unwrap();
    let y = c.make_buffer_len(4).unwrap();
    let xn = c.make_buffer(&f32_bytes(&[3.0, 4.0])).unwrap();
    let yn = c.make_buffer_len(8).unwrap();
    let pso_g = c.pso("gemm_f32").unwrap();
    let pso_r = c.pso("rmsnorm").unwrap();
    let y2 = y.clone();
    let signaled = c
        .dispatch_split(
            move |enc| {
                ffi::encoder_set_pso(enc, &pso_g);
                ffi::encoder_set_buffer(enc, &w, 0, 0);
                ffi::encoder_set_buffer(enc, &x, 0, 1);
                ffi::encoder_set_buffer(enc, &y2, 0, 2);
                ffi::encoder_set_bytes(enc, &beast_metal::context::u32_bytes(&[1, 1, 2]), 3);
                ffi::encoder_dispatch_threads(enc, (1, 1, 1), (1, 1, 1));
            },
            move |enc| {
                ffi::encoder_set_pso(enc, &pso_r);
                ffi::encoder_set_buffer(enc, &xn, 0, 0);
                ffi::encoder_set_buffer(enc, &yn, 0, 1);
                ffi::encoder_set_bytes(
                    enc,
                    &beast_metal::context::u32_bytes(&[2, (1e-20f32).to_bits()]),
                    2,
                );
                ffi::encoder_dispatch_threads(enc, (1, 1, 1), (1, 1, 1));
            },
        )
        .unwrap();
    assert_eq!(signaled, 1);
    let mut out = [0u8; 4];
    c.buffer_read(&y, &mut out, 0).unwrap();
    assert_eq!(f32::from_bits(u32::from_le_bytes(out)), 11.0);
    let snap = c.memory_snapshot();
    assert!(snap.recommended_max_working_set > 0);
    assert!(snap.phys_footprint.is_some());
    assert!(snap.apple8 || snap.apple9);
    c.check_phys_footprint_budget(u64::MAX).unwrap();
    assert!(c.check_phys_footprint_budget(0).is_err());
    eprintln!(
        "device: {} phys_footprint={:?} metal_allocated={} recommended={} apple9={}",
        c.device_name(),
        snap.phys_footprint,
        snap.metal_allocated,
        snap.recommended_max_working_set,
        snap.apple9
    );
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&f| f.to_le_bytes()).collect()
}

#[test]
fn error_paths() {
    let Some(c) = ctx() else { return };
    assert!(kernels::gemm(&c, QuantType::F32, &[0u8; 4], 1, 2, &[1.0, 2.0], 1).is_err());
    assert!(kernels::topk(&c, &[1.0, 2.0], 17).is_err());
    assert!(kernels::topk(&c, &[1.0, 2.0], 0).is_err());
    let _ = MetalError::invalid("unused");
}

#[test]
fn quantize_q8_k_gpu_vs_cpu() {
    let Some(c) = ctx() else { return };
    let cases: Vec<(Vec<f32>, &str)> = {
        let mut v: Vec<(Vec<f32>, &str)> = Vec::new();
        v.push((vec![0.0f32; 256], "zeros"));
        v.push((vec![1.0f32; 256], "all ones"));
        v.push((vec![-1.0f32; 256], "all minus ones"));
        // Max-|x| tie between index 32 (+1) and index 1 (-1): the CPU
        // scan keeps the FIRST (index 1), so iscale must be +127.
        let mut tie = vec![0.1f32; 256];
        tie[32] = 1.0;
        tie[1] = -1.0;
        v.push((tie, "tie abs, first index wins"));
        // Tie at half/1.5 scales: exercise nearest_int tie-to-even.
        let mut halves = vec![0.0f32; 256];
        for (i, x) in halves.iter_mut().enumerate() {
            *x = match i % 4 {
                0 => 0.5,
                1 => -0.5,
                2 => 1.5,
                _ => -1.5,
            };
        }
        v.push((halves, "half/1.5 ties"));
        // Max only in the last lane group / last element.
        let mut last = vec![0.01f32; 256];
        last[255] = -3.25;
        v.push((last, "max at last element"));
        // Large and tiny magnitudes.
        v.push((
            (0..256)
                .map(|i| if i % 2 == 0 { 1.0e6 } else { -1.0e-6 })
                .collect(),
            "large/tiny",
        ));
        v.push((vec![f32::MIN_POSITIVE / 2.0; 256], "subnormal-ish"));
        v
    };
    for (x, label) in &cases {
        let mut want = [Q8KBlock::default(); 1];
        quantize_row_q8_k(x, &mut want).unwrap();
        let xbuf = c
            .make_buffer(&x.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
            .unwrap();
        let mut arena = Arena::new(&c, 1 << 20).unwrap();
        let act = quantize_act_q8k(&c, &xbuf, 0, 256, 1, &mut arena).unwrap();
        let mut qs = vec![0u8; 256];
        c.buffer_read(arena.buffer(), &mut qs, act.qs_off).unwrap();
        let mut db = [0u8; 4];
        c.buffer_read(arena.buffer(), &mut db, act.d_off).unwrap();
        let d = f32::from_le_bytes(db);
        assert_eq!(
            d.to_bits(),
            want[0].d.to_bits(),
            "quantize_q8_k {label}: d bits"
        );
        for (j, (&q, wq)) in qs.iter().zip(want[0].qs.iter()).enumerate() {
            assert_eq!(q as i8, *wq, "quantize_q8_k {label}: qs[{j}]");
        }
        let mut bb = vec![0u8; 32];
        c.buffer_read(arena.buffer(), &mut bb, act.bsums_off)
            .unwrap();
        for (g, chunk) in bb.chunks_exact(2).enumerate() {
            assert_eq!(
                i16::from_le_bytes([chunk[0], chunk[1]]),
                want[0].bsums[g],
                "quantize_q8_k {label}: bsums[{g}]"
            );
        }
    }
    // Two blocks in one dispatch (n_cols=512): per-block scales differ.
    let mut x = vec![0.0f32; 512];
    for (i, v) in x.iter_mut().enumerate() {
        *v = if i < 256 { 0.25 } else { -4.0 };
    }
    let mut want = [Q8KBlock::default(); 2];
    quantize_row_q8_k(&x, &mut want).unwrap();
    let xbuf = c
        .make_buffer(&x.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
        .unwrap();
    let mut arena = Arena::new(&c, 1 << 20).unwrap();
    let act = quantize_act_q8k(&c, &xbuf, 0, 512, 1, &mut arena).unwrap();
    assert_eq!(act.n_blocks, 2);
    for (b, want_blk) in want.iter().enumerate() {
        let mut db = [0u8; 4];
        c.buffer_read(arena.buffer(), &mut db, act.d_off + b * 4)
            .unwrap();
        assert_eq!(
            f32::from_le_bytes(db).to_bits(),
            want_blk.d.to_bits(),
            "512-wide block {b}: d bits"
        );
    }
}

#[test]
fn gemm_resident_q8k_matches_gemm_resident() {
    let Some(c) = ctx() else { return };
    for wt in [QuantType::Q6_K, QuantType::IQ2_XXS] {
        let (n_rows, n_cols) = (8usize, 512usize);
        let mut rng = Lcg(0x9e37_79b9_7f4a_7c16);
        let mut w = vec![0u8; n_rows * (n_cols / 256) * wt.block_bytes()];
        rng.fill_bytes(&mut w);
        for blk in w.chunks_exact_mut(wt.block_bytes()) {
            set_half(blk, 0, 0.5);
        }
        let rw = kernels::ResidentWeight::upload(&c, wt, &w, n_rows, n_cols).unwrap();
        let x: Vec<f32> = (0..n_cols)
            .map(|i| ((i * 37) % 100) as f32 / 100.0 - 0.5)
            .collect();
        let mut arena = Arena::new(&c, 1 << 20).unwrap();
        let xs = arena.alloc(n_cols * 4, 16).unwrap();
        let ys = arena.alloc(n_rows * 4, 16).unwrap();
        c.buffer_write(
            arena.buffer(),
            &x.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>(),
            xs.offset,
        )
        .unwrap();
        // Pre-quantized path
        let abuf = arena.buffer().clone();
        let act = quantize_act_q8k(&c, &abuf, xs.offset, n_cols, 1, &mut arena).unwrap();
        let yq = arena.alloc(n_rows * 4, 16).unwrap();
        gemm_resident_q8k(&c, &rw, &act, &arena, &arena.buffer().clone(), yq.offset).unwrap();
        let mut qb = vec![0u8; n_rows * 4];
        c.buffer_read(arena.buffer(), &mut qb, yq.offset).unwrap();
        let got: Vec<f32> = qb
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        // Plain gemm_resident (GPU-quantizes internally) must agree.
        let abuf = arena.buffer().clone();
        kernels::gemm_resident(&c, &rw, &abuf, xs.offset, 1, &abuf, ys.offset, &mut arena).unwrap();
        let mut sb = vec![0u8; n_rows * 4];
        c.buffer_read(arena.buffer(), &mut sb, ys.offset).unwrap();
        let want: Vec<f32> = sb
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let max_err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-6,
            "gemm_resident_q8k vs gemm_resident {wt:?}: max_err {max_err}"
        );
        assert_parity(
            &got,
            &gemm_ref(wt, &w, n_rows, n_cols, &x, 1),
            &format!("gemm_resident_q8k {wt:?}"),
        );
    }
}

#[test]
fn axpy_bit_exact_vs_host() {
    let Some(c) = ctx() else { return };
    let n = 512usize;
    let x: Vec<f32> = (0..n)
        .map(|i| ((i * 37) % 100) as f32 / 100.0 - 0.5)
        .collect();
    let y: Vec<f32> = (0..n)
        .map(|i| ((i * 53) % 100) as f32 / 100.0 - 0.5)
        .collect();
    let alpha = 0.37f32;
    let xb = c
        .make_buffer(&x.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
        .unwrap();
    let yb = c
        .make_buffer(&y.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
        .unwrap();
    kernels::axpy_into(&c, &xb, 0, &yb, 0, n, alpha).unwrap();
    let mut out = vec![0u8; n * 4];
    c.buffer_read(&yb, &mut out, 0).unwrap();
    let got: Vec<f32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    // Separate product/add rounding (the kernel uses FP_CONTRACT OFF).
    let want: Vec<f32> = y.iter().zip(&x).map(|(yi, xi)| yi + alpha * xi).collect();
    assert!(
        got.iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "axpy must be bit-exact vs host (no FMA contraction)"
    );
}
