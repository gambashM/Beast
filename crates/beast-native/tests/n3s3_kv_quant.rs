//! N3-3 Step 1 golden tests: FP8 E4M3 + RoPE-protected FP4 KV quantization.
//!
//! Deterministic (fixed LCG seeds only). Ground truth is the fp16 (F16
//! round-trip) path; compressed modes must stay close on the tiny synthetic
//! attention fixture and byte-identical on re-encoding.

use beast_native::attention::{
    build_attention41, AttentionConfig, AttnWeights, Dsv4State, QuantMat, Routing,
};
use beast_native::ops::rope::RopeRegime;
use beast_native::quant::{
    decode_segment, dot_segment, encode_row, encode_segment, packed_row_len, packed_segment_len,
    KvDtype, QuantType,
};

fn lcg(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / 8_388_608.0) - 0.5
        })
        .collect()
}

fn fm(rows: usize, cols: usize, vals: Vec<f32>) -> QuantMat {
    assert_eq!(vals.len(), rows * cols);
    let mut bytes = Vec::with_capacity(rows * cols * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    QuantMat {
        ty: QuantType::F32,
        bytes,
        n_rows: rows,
        n_cols: cols,
        dev: None,
    }
}

fn tiny_cfg() -> AttentionConfig {
    AttentionConfig {
        n_layer: 4,
        n_embd: 8,
        n_head: 2,
        n_embd_head: 8,
        n_rot: 4,
        q_lora_rank: 4,
        o_groups: 2,
        o_lora_rank: 2,
        n_swa: 2,
        norm_rms_eps: 1e-20,
        indexer_n_head: 2,
        indexer_head_size: 8,
        indexer_top_k: 2,
        cand_src: 2,
        cand_block_size: 2,
        cand_topk_blocks: 2,
        rope_plain: RopeRegime::plain(10000.0),
        rope_compressed: RopeRegime::compressed(160000.0, 16.0, 32.0, 1.0, 65536),
        kq_scale: 1.0 / (8.0f32).sqrt(),
        iw_scale: 1.0 / ((8 * 2) as f32).sqrt(),
        cand_pin_value: 1e30,
    }
}

fn tiny_routing() -> Routing {
    Routing::derive(4, &[0, 0, 2, 2], &[2], &[2], 2, 2, 2).unwrap()
}

fn tiny_weights_source(seed: u32) -> AttnWeights {
    AttnWeights {
        wq_a: fm(4, 8, lcg(32, seed + 1)),
        q_a_norm: lcg(4, seed + 2),
        wq_b: fm(16, 4, lcg(64, seed + 3)),
        wkv: fm(8, 8, lcg(64, seed + 4)),
        kv_norm: lcg(8, seed + 5),
        sinks: vec![0.0, 0.25],
        wo_a: fm(4, 8, lcg(32, seed + 6)),
        wo_b: fm(8, 4, lcg(32, seed + 7)),
        comp_wkv: Some(fm(8, 8, lcg(64, seed + 8))),
        comp_wgate: Some(fm(8, 8, lcg(64, seed + 9))),
        comp_norm: Some(lcg(8, seed + 10)),
        idx_k: Some(fm(8, 8, lcg(64, seed + 11))),
        idx_k_norm: Some(lcg(8, seed + 12)),
        idx_qb: Some(fm(16, 4, lcg(64, seed + 13))),
        idx_proj: Some(fm(2, 8, lcg(16, seed + 14))),
    }
}

fn tiny_weights_plain(seed: u32) -> AttnWeights {
    let mut w = tiny_weights_source(seed);
    w.comp_wkv = None;
    w.comp_wgate = None;
    w.comp_norm = None;
    w.idx_k = None;
    w.idx_k_norm = None;
    w.idx_qb = None;
    w.idx_proj = None;
    w
}

// ---- 1. round-trip error bounds, real-model geometry ----

#[test]
fn fp8_roundtrip_error_bound_real_geometry() {
    for seed in [1u32, 42, 99] {
        let row = lcg(512, seed);
        let mut enc = Vec::new();
        encode_segment(&row, 64, KvDtype::Fp8, &mut enc);
        assert_eq!(enc.len(), 516);
        let mut dec = vec![0.0f32; 512];
        decode_segment(&enc, 512, 64, KvDtype::Fp8, &mut dec);
        // E4M3: 3 mantissa bits -> <= 2^-4 relative per element.
        for (a, b) in row.iter().zip(dec.iter()) {
            assert!(
                (a - b).abs() <= 0.0625 * a.abs() + 1e-6,
                "seed {seed}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn fp4_roundtrip_payload_and_rope_tail_bounds() {
    for seed in [1u32, 7, 123] {
        let row = lcg(512, seed);
        let mut enc = Vec::new();
        encode_segment(&row, 64, KvDtype::Fp4, &mut enc);
        let mut dec = vec![0.0f32; 512];
        decode_segment(&enc, 512, 64, KvDtype::Fp4, &mut dec);
        // RoPE tail: FP8 quality (3 mantissa bits).
        for (a, b) in row[448..].iter().zip(dec[448..].iter()) {
            assert!(
                (a - b).abs() <= 0.0625 * a.abs() + 1e-6,
                "seed {seed} tail: {a} vs {b}"
            );
        }
        // Payload: E2M1 (1 mantissa bit) — half a block step + f16 scale.
        for b in 0..448 / 32 {
            let chunk = &row[b * 32..(b + 1) * 32];
            let scale = chunk.iter().fold(0.0f32, |a, &v| a.max(v.abs())) / 6.0;
            for (a, d) in chunk.iter().zip(dec[b * 32..(b + 1) * 32].iter()) {
                assert!(
                    (a - d).abs() <= 0.5 * scale + 0.51 * a.abs() + 1e-6,
                    "seed {seed} payload {a} vs {d}"
                );
            }
        }
    }
}

#[test]
fn encode_is_deterministic() {
    let row = lcg(512, 42);
    let mut a = Vec::new();
    let mut b = Vec::new();
    encode_segment(&row, 64, KvDtype::Fp8, &mut a);
    encode_segment(&row, 64, KvDtype::Fp8, &mut b);
    assert_eq!(a, b);
    let mut a = Vec::new();
    let mut b = Vec::new();
    encode_segment(&row, 64, KvDtype::Fp4, &mut a);
    encode_segment(&row, 64, KvDtype::Fp4, &mut b);
    assert_eq!(a, b);
}

// ---- 2. footprint ratios (real-model geometry, vs fp16 = 2 B/elem) ----

#[test]
fn footprint_ratios_real_geometry() {
    // window-K row 512: fp16 1024 B
    assert_eq!(packed_segment_len(512, 64, KvDtype::Fp8), 516);
    assert_eq!(packed_segment_len(512, 64, KvDtype::Fp4), 320);
    let fp8_ratio = 1024.0 / 516.0;
    let fp4_ratio = 1024.0 / 320.0;
    assert!((1.9..=2.1).contains(&fp8_ratio), "fp8 ratio {fp8_ratio}");
    assert!((3.1..=3.3).contains(&fp4_ratio), "fp4 ratio {fp4_ratio}");
    // comp row 640 = [latent 512 | ik 128]: fp16 1280 B
    let segs = [(0, 512), (512, 128)];
    assert_eq!(packed_row_len(&segs, 64, KvDtype::Fp8), 648);
    assert_eq!(packed_row_len(&segs, 64, KvDtype::Fp4), 424);
    assert!((1.9..=2.1).contains(&(1280.0 / 648.0)));
    assert!((2.9..=3.1).contains(&(1280.0 / 424.0)), "comp fp4 ratio");
}

// ---- 3. RoPE-channel protection: fp4 tail uses FP8, not 4-bit ----

#[test]
fn fp4_rope_tail_matches_fp8_quality_not_fp4() {
    // Craft a row whose tail has large values while payload is small: a
    // shared per-row scale would crush the tail; per-segment scales + FP8
    // tail must keep tail relative error at FP8 level.
    let mut row = vec![0.001f32; 512];
    for (i, v) in row[448..].iter_mut().enumerate() {
        *v = 2.0 + (i as f32) * 0.013;
    }
    let mut enc = Vec::new();
    encode_segment(&row, 64, KvDtype::Fp4, &mut enc);
    let mut dec = vec![0.0f32; 512];
    decode_segment(&enc, 512, 64, KvDtype::Fp4, &mut dec);
    for (a, b) in row[448..].iter().zip(dec[448..].iter()) {
        assert!(
            (a - b).abs() <= 0.0625 * a.abs() + 1e-6,
            "protected tail {a} vs {b}"
        );
    }
}

// ---- 4. deterministic reduction order: threaded vs serial bit-for-bit ----

#[test]
fn packed_scoring_threaded_equals_serial_bitwise() {
    let n_rows = 257usize;
    let mut packed = Vec::new();
    for r in 0..n_rows {
        let row = lcg(512, 1000 + r as u32);
        let mut enc = Vec::new();
        encode_segment(&row, 64, KvDtype::Fp4, &mut enc);
        packed.extend_from_slice(&enc);
    }
    let row_len = packed_segment_len(512, 64, KvDtype::Fp4);
    let q = lcg(512, 77);
    let serial: Vec<f32> = (0..n_rows)
        .map(|r| {
            dot_segment(
                &q,
                &packed[r * row_len..(r + 1) * row_len],
                512,
                64,
                KvDtype::Fp4,
            )
        })
        .collect();
    let par = std::sync::Mutex::new(vec![0.0f32; n_rows]);
    beast_native::ops::threads::parallel_rows(n_rows, 4, &|a, b| {
        let mut guard = par.lock().unwrap();
        for r in a..b {
            guard[r] = dot_segment(
                &q,
                &packed[r * row_len..(r + 1) * row_len],
                512,
                64,
                KvDtype::Fp4,
            );
        }
    });
    let par = par.into_inner().unwrap();
    for (s, p) in serial.iter().zip(par.iter()) {
        assert_eq!(s.to_bits(), p.to_bits(), "threaded vs serial score differs");
    }
}

// ---- 5. attention parity spot check: fp8/fp4 vs fp16 reference ----

fn run_layers(dt: KvDtype, nt: usize) -> Vec<f32> {
    let cfg = tiny_cfg();
    let routing = tiny_routing();
    let cur: Vec<f32> = lcg(cfg.n_embd * nt, 4242);
    let pos: Vec<i32> = (0..nt as i32).collect();
    let mut state = Dsv4State::with_dtype(4, 8, 16, nt, dt, cfg.n_rot);
    let mut outs = Vec::new();
    let layers = [
        (0usize, tiny_weights_plain(100)),
        (1, tiny_weights_plain(110)),
        (2, tiny_weights_source(200)),
        (3, tiny_weights_source(300)),
    ];
    for (il, w) in &layers {
        let mut out = vec![0.0f32; cfg.n_embd * nt];
        build_attention41(&cfg, &routing, *il, &cur, &pos, w, &mut state, &mut out).unwrap();
        outs.extend_from_slice(&out);
    }
    outs
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

#[test]
fn attention_fp8_fp4_close_to_fp16_reference() {
    let nt = 6;
    let ref_out = run_layers(KvDtype::Fp16, nt);
    assert!(
        ref_out.iter().all(|v| v.is_finite()),
        "fp16 reference has NaN/Inf"
    );
    for dt in [KvDtype::Fp8, KvDtype::Fp4] {
        let out = run_layers(dt, nt);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "{dt:?} output has NaN/Inf"
        );
        let c = cosine(&ref_out, &out);
        let max_diff = ref_out
            .iter()
            .zip(out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(c > 0.99, "{dt:?} cosine {c} (max diff {max_diff})");
        // tiny fixture uses unnormalized random weights (head dim 8, so a
        // fp4 block covers only 4 payload elements); the real model
        // normalizes every KV row and uses 32-element blocks.
        let tol = if dt == KvDtype::Fp8 { 0.2 } else { 0.5 };
        assert!(max_diff < tol, "{dt:?} max diff {max_diff}");
    }
}

#[test]
fn fp4_comp_row_segment_roundtrip() {
    // comp row: [latent 512 | ik 128], each with a 64-wide RoPE tail.
    let row = lcg(640, 5);
    let segs = [(0, 512), (512, 128)];
    let enc = encode_row(&row, &segs, 64, KvDtype::Fp4);
    assert_eq!(enc.len(), packed_row_len(&segs, 64, KvDtype::Fp4));
    let mut lat = vec![0.0f32; 512];
    decode_segment(
        &enc[..packed_segment_len(512, 64, KvDtype::Fp4)],
        512,
        64,
        KvDtype::Fp4,
        &mut lat,
    );
    for (a, b) in row[448..512].iter().zip(lat[448..].iter()) {
        assert!(
            (a - b).abs() <= 0.0625 * a.abs() + 1e-6,
            "latent tail {a} vs {b}"
        );
    }
    let ik_off = packed_segment_len(512, 64, KvDtype::Fp4);
    let mut ik = vec![0.0f32; 128];
    decode_segment(&enc[ik_off..], 128, 64, KvDtype::Fp4, &mut ik);
    for (a, b) in row[576..].iter().zip(ik[64..].iter()) {
        assert!(
            (a - b).abs() <= 0.0625 * a.abs() + 1e-6,
            "ik tail {a} vs {b}"
        );
    }
}
