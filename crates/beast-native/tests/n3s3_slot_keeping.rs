//! N3-3 Step 2: hot slot-keeping — pin sink + sliding-window window-K
//! rows in the fp16 resident tier, keep comp rows cold (packed) and
//! prefetched, plus telemetry. Deterministic; fp16 ground truth.

use beast_native::attention::{
    build_attention41, AttentionConfig, AttnWeights, Dsv4State, QuantMat, Routing,
};
use beast_native::ops::rope::RopeRegime;
use beast_native::quant::{packed_segment_len, packed_segment_offset, KvDtype, QuantType};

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

/// Run all 4 layers; returns (outputs, final state).
fn run_layers(dt: KvDtype, nt: usize, slot_keeping: bool, n_swa: usize) -> (Vec<f32>, Dsv4State) {
    let cfg = tiny_cfg();
    let routing = tiny_routing();
    let cur: Vec<f32> = lcg(cfg.n_embd * nt, 4242);
    let pos: Vec<i32> = (0..nt as i32).collect();
    let mut state = Dsv4State::with_dtype_window(4, 8, 16, nt, dt, cfg.n_rot, 1, n_swa);
    state.set_slot_keeping(slot_keeping);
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
    (outs, state)
}

// ---- 1. pin behaviour: sink + recent window pinned, middle evictable ----

#[test]
fn sink_and_recent_window_pinned_middle_not() {
    let (_out, state) = run_layers(KvDtype::Fp8, 6, true, 2);
    // sink: position 0 pinned in every layer
    assert!(
        state.resident_window_row(0, 0).is_some(),
        "sink row 0 pinned"
    );
    assert!(state.resident_window_row(3, 0).is_some());
    // recent window: last n_swa=2 positions (4, 5) pinned
    assert!(
        state.resident_window_row(0, 4).is_some(),
        "recent row 4 pinned"
    );
    assert!(
        state.resident_window_row(0, 5).is_some(),
        "recent row 5 pinned"
    );
    // middle rows are cold (packed only)
    assert!(
        state.resident_window_row(0, 2).is_none(),
        "middle row 2 cold"
    );
    assert!(
        state.resident_window_row(0, 3).is_none(),
        "middle row 3 cold"
    );
    assert!(state.resident_window_row(0, 1).is_none(), "row 1 cold");
    let stats = state.kv_stats();
    assert_eq!(stats.pinned_rows_per_layer, 3, "1 sink + 2 recent");
    // 4 layers stored x 3 pinned rows x dim 8 x 2 B (logical fp16)
    assert_eq!(stats.kv_bytes_vram, 4 * 3 * 8 * 2);
    // cold tier: comp rows stored packed (source layer 2)
    assert!(stats.kv_bytes_ddr5 > 0, "cold comp rows present");
    assert_eq!(stats.cold_rows, 1);
    // resident rows are F16-rounded copies of the packed row's values
    let row = state.resident_window_row(0, 0).unwrap();
    assert_eq!(row.len(), 8);
    assert!(row.iter().all(|v| v.is_finite()));
}

// ---- 2. telemetry counters: hit rate, prefetch loads, attn time ----

#[test]
fn telemetry_counters_populated() {
    let (_out, state) = run_layers(KvDtype::Fp8, 6, true, 2);
    let s = state.kv_stats();
    assert!(s.hits > 0, "resident/prefetched hits counted: {s:?}");
    assert!(s.misses > 0, "cold direct reads counted: {s:?}");
    assert!((0.0..=1.0).contains(&s.kv_hit_rate), "hit rate {s:?}");
    assert!(
        s.prefetch_loads > 0,
        "dense prefetch drained comp rows: {s:?}"
    );
    assert!(s.prefetches_queued >= s.prefetch_loads);
    assert!(s.attn_ms_per_tok > 0.0, "attn timing recorded: {s:?}");
    // Fp16 mode: same counters, cold tier reported in logical fp16 bytes
    let (_o2, st2) = run_layers(KvDtype::Fp16, 6, true, 2);
    let s2 = st2.kv_stats();
    assert_eq!(s2.kv_bytes_ddr5, 3 * 16 * 2, "3 comp rows x dim 16 x 2 B");
    assert!(s2.hits > 0 && s2.misses > 0);
}

// ---- 3. prefetch correctness: staged bytes == direct packed bytes ----

#[test]
fn prefetch_staged_bytes_equal_direct_fetch() {
    let (_out, state) = run_layers(KvDtype::Fp8, 6, true, 2);
    let segs = [(0usize, 8usize), (8, 8)];
    let packed = state.comp_rows_packed(2).expect("packed comp rows");
    let rl = state.comp_packed_row_len();
    // every comp row (3 groups of ratio 2) was prefetched by the dense run
    for j in 0..3 {
        for seg in 0..2 {
            let off = packed_segment_offset(&segs, 4, KvDtype::Fp8, seg);
            let len = packed_segment_len(segs[seg].1, 4, KvDtype::Fp8);
            let direct = &packed[j * rl + off..j * rl + off + len];
            let staged = state
                .comp_staged_segment(2, j, seg)
                .unwrap_or_else(|| panic!("row {j} seg {seg} not staged"));
            assert_eq!(staged, direct, "row {j} seg {seg} staged != direct");
        }
    }
    // queueing an already-staged row again loads nothing new
    let mut st2 = state.clone();
    st2.queue_prefetch(2, &[0, 1, 2]);
    assert_eq!(
        st2.drain_prefetch(),
        0,
        "re-drain of staged rows is a no-op"
    );
    assert_eq!(
        st2.kv_stats().prefetch_loads,
        state.kv_stats().prefetch_loads
    );
}

// ---- 4. pinning does not change numerics (fp16, on vs off) ----

#[test]
fn slot_keeping_on_off_bit_identical_fp16() {
    let (on, _) = run_layers(KvDtype::Fp16, 6, true, 2);
    let (off, _) = run_layers(KvDtype::Fp16, 6, false, 2);
    assert_eq!(on.len(), off.len());
    for (i, (a, b)) in on.iter().zip(off.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "fp16 output {i} differs");
    }
    // compressed modes stay finite with slot-keeping on
    for dt in [KvDtype::Fp8, KvDtype::Fp4] {
        let (out, _) = run_layers(dt, 6, true, 2);
        assert!(out.iter().all(|v| v.is_finite()), "{dt:?} non-finite");
    }
}
