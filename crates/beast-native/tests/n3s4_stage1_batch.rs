//! Chunked Stage-1 prefill parity: `forward_stage1_batch` (nt=33,
//! start_pos 0, start_layer 33) vs 33 sequential `nt=1`
//! `run_forward_at_stage2_capture` calls. Handoff tensors must match
//! exactly (hidden / hc_residual / pre_prev / HCA), and a subsequent
//! nt=1 capture at pos 33 must match after either prefill — proving
//! the batched dense forward leaves the same KV/Engram state as
//! sequential nt=1 prefill. Model-gated: skips when the real shards
//! or tensor table are absent.

use beast_native::engine::{
    forward_stage1_batch, run_forward_at_stage2_capture, Engine, Stage2Payload,
};
use beast_native::wired::WiredBackend;
use std::path::PathBuf;

fn model_dir() -> PathBuf {
    std::env::var("BEAST_NATIVE_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(r"C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS"))
}

fn table_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/native/deepseek41-tensors.json")
}

fn load() -> Option<(Engine, WiredBackend)> {
    let dir = model_dir();
    let tp = table_path();
    if !dir.exists() || !tp.exists() {
        eprintln!("SKIP: model dir or tensor table absent");
        return None;
    }
    let eng = Engine::load(&dir, &tp, false).ok()?;
    let backend = WiredBackend::for_model(&dir, &tp).ok()?;
    Some((eng, backend))
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += x as f64 * y as f64;
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

fn assert_payloads_equal(pos: usize, tag: &str, got: &Stage2Payload, want: &Stage2Payload) {
    assert_eq!(
        max_abs_diff(&got.hidden, &want.hidden),
        0.0,
        "{tag}: hidden not bit-exact"
    );
    assert_eq!(
        max_abs_diff(&got.hc_residual, &want.hc_residual),
        0.0,
        "{tag}: hc_residual not bit-exact"
    );
    assert_eq!(got.pre_prev, want.pre_prev, "{tag}: pre_prev not bit-exact");
    assert_eq!(got.hca.comp_dim, want.hca.comp_dim, "{tag}: comp_dim");
    assert_eq!(
        max_abs_diff(&got.hca.comp_rows, &want.hca.comp_rows),
        0.0,
        "{tag}: hca comp_rows not bit-exact"
    );
    // topk32: dense capture scores over the final n_comp (includes
    // future, -inf-invisible ids); streaming capture is ragged
    // (visible only). Stage-2 filters `id < n_comp`, so compare the
    // visible prefix (ids < pos+1, ratio 1) as sets.
    let visible = |v: &[u32]| {
        let mut s: Vec<u32> = v
            .iter()
            .copied()
            .filter(|&id| (id as usize) < pos + 1)
            .collect();
        s.sort_unstable();
        s.dedup();
        s
    };
    assert_eq!(
        visible(&got.hca.topk32),
        visible(&want.hca.topk32),
        "{tag}: hca topk32 visible set"
    );
    // cand: dense capture picks up to cand_topk_blocks blocks (some
    // future, -inf-tied); streaming capture is ragged (visible only).
    // Stage-2 masks only j < n_comp, so compare blocks intersecting
    // the visible range [0, pos+1).
    let visible_cand = |v: &[u32]| {
        let mut s: Vec<u32> = v
            .iter()
            .copied()
            .filter(|&b| (b as usize) * 8 < pos + 1)
            .collect();
        s.sort_unstable();
        s.dedup();
        s
    };
    assert_eq!(
        visible_cand(&got.hca.cand),
        visible_cand(&want.hca.cand),
        "{tag}: hca cand visible set"
    );
}

fn prompt_tokens() -> Vec<u32> {
    // gate0 prompt, tokenized the same way replay2 does (parse_special,
    // no BOS/EOS). The exact ids matter only for self-consistency
    // between the two paths, not for the oracle.
    let eng = Engine::load(&model_dir(), &table_path(), false).unwrap();
    let tok = eng.tokenizer().unwrap();
    let prompt = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../scripts/native/gate0-prompt.txt"),
    )
    .unwrap();
    // LF prompt (working-tree checkout is CRLF/autocrlf -> 34 tokens).
    let prompt = prompt.replace("\r\n", "\n");
    let prompt = prompt.strip_suffix('\n').unwrap_or(&prompt);
    tok.encode_with(prompt, false, true)
}

#[test]
fn stage1_batch_nt1_matches_capture() {
    let Some((mut eng, mut backend)) = load() else {
        return;
    };
    let tokens = prompt_tokens();
    backend.set_streaming(true);
    let batched = forward_stage1_batch(&mut eng, &mut backend, &tokens[..1], 0, 33)
        .expect("forward_stage1_batch nt=1");
    let (mut eng2, mut backend2) = load().unwrap();
    backend2.set_streaming(true);
    let seq = run_forward_at_stage2_capture(&mut eng2, &tokens[..1], &[0], &mut backend2, 33)
        .expect("sequential capture");
    assert_payloads_equal(0, "nt=1 pos 0", &batched[0], &seq);
}

#[test]
fn stage1_batch_nt2_matches_sequential() {
    let Some((mut eng, mut backend)) = load() else {
        return;
    };
    let tokens = prompt_tokens();
    backend.set_streaming(true);
    let batched = forward_stage1_batch(&mut eng, &mut backend, &tokens[..2], 0, 33)
        .expect("forward_stage1_batch nt=2");
    let (mut eng2, mut backend2) = load().unwrap();
    backend2.set_streaming(true);
    for (pos, &tok) in tokens[..2].iter().enumerate() {
        let seq =
            run_forward_at_stage2_capture(&mut eng2, &[tok], &[pos as i64], &mut backend2, 33)
                .expect("sequential capture");
        assert_payloads_equal(pos, &format!("nt=2 pos {pos}"), &batched[pos], &seq);
    }
}

#[test]
fn stage1_batch_multi_chunk_matches_sequential() {
    let Some((mut eng, mut backend)) = load() else {
        return;
    };
    let one = prompt_tokens();
    assert_eq!(one.len(), 33);
    let tokens: Vec<u32> = one.repeat(4); // 132 tokens
    backend.set_streaming(true);
    // Batched chunks 64 + 64 + 4 (start_pos > 0 chunks, no fallback).
    let mut batched: Vec<Stage2Payload> = Vec::with_capacity(tokens.len());
    for (start, chunk) in [(0usize, 64usize), (64, 64), (128, 4)] {
        let mut part = forward_stage1_batch(
            &mut eng,
            &mut backend,
            &tokens[start..start + chunk],
            start,
            33,
        )
        .expect("forward_stage1_batch chunk");
        assert_eq!(part.len(), chunk, "chunk at {start}");
        batched.append(&mut part);
    }
    let next_after_batch =
        run_forward_at_stage2_capture(&mut eng, &[tokens[0]], &[132], &mut backend, 33)
            .expect("nt=1 capture at pos 132 after multi-chunk batch");

    // Sequential nt=1 reference on a fresh backend.
    let (mut eng2, mut backend2) = load().unwrap();
    backend2.set_streaming(true);
    let mut sequential = Vec::with_capacity(tokens.len());
    for (pos, &tok) in tokens.iter().enumerate() {
        sequential.push(
            run_forward_at_stage2_capture(&mut eng2, &[tok], &[pos as i64], &mut backend2, 33)
                .expect("sequential capture"),
        );
    }
    let next_after_seq =
        run_forward_at_stage2_capture(&mut eng2, &[tokens[0]], &[132], &mut backend2, 33)
            .expect("nt=1 capture at pos 132 after sequential");

    for pos in 0..tokens.len() {
        assert_payloads_equal(
            pos,
            &format!("multi-chunk pos {pos}"),
            &batched[pos],
            &sequential[pos],
        );
    }
    assert_payloads_equal(
        132,
        "multi-chunk pos 132 (next step)",
        &next_after_batch,
        &next_after_seq,
    );
}

#[test]
fn stage1_batch_matches_sequential_handoff() {
    let Some((mut eng, mut backend)) = load() else {
        return;
    };
    let tokens = prompt_tokens();
    assert_eq!(tokens.len(), 33, "gate0 prompt must tokenize to 33");

    // Batched: one dense L0..32 forward for all 33 positions.
    backend.set_streaming(true);
    let batched =
        forward_stage1_batch(&mut eng, &mut backend, &tokens, 0, 33).expect("forward_stage1_batch");
    assert_eq!(batched.len(), 33);
    let next_after_batch =
        run_forward_at_stage2_capture(&mut eng, &[tokens[0]], &[33], &mut backend, 33)
            .expect("nt=1 capture at pos 33 after batch");

    // Sequential: 33 nt=1 captures on a fresh backend.
    let (mut eng2, mut backend2) = load().unwrap();
    backend2.set_streaming(true);
    let mut sequential = Vec::with_capacity(33);
    for (pos, &tok) in tokens.iter().enumerate() {
        sequential.push(
            run_forward_at_stage2_capture(&mut eng2, &[tok], &[pos as i64], &mut backend2, 33)
                .expect("sequential capture"),
        );
    }
    let next_after_seq =
        run_forward_at_stage2_capture(&mut eng2, &[tokens[0]], &[33], &mut backend2, 33)
            .expect("nt=1 capture at pos 33 after sequential");

    for pos in [0usize, 1, 16, 32] {
        assert_payloads_equal(pos, &format!("pos {pos}"), &batched[pos], &sequential[pos]);
        assert_eq!(
            cosine(&batched[pos].hidden, &sequential[pos].hidden),
            1.0,
            "pos {pos}: hidden cosine != 1.0"
        );
    }
    for pos in 0..33 {
        assert_payloads_equal(
            pos,
            &format!("pos {pos} (all)"),
            &batched[pos],
            &sequential[pos],
        );
    }
    assert_payloads_equal(33, "pos 33 (next step)", &next_after_batch, &next_after_seq);
}
