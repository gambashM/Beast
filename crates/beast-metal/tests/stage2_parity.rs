//! End-to-end multi-layer parity: GPU `Stage2Runner` vs pure-Rust
//! `forward_cpu` on the same synthetic 7-layer model, positions 0..4.
//!
//! Thresholds (Part 2 brief): max_rel <= 1e-4, cosine >= 0.99999, exact
//! greedy argmax, no NaN/Inf. The synthetic model is all-F32 so the only
//! numeric deltas are f32 accumulation order (RMSNorm F64 on CPU vs F32
//! on GPU, GEMM dot order, sinkhorn) — same class as the Part 1 kernels.

use beast_metal::parity::{assert_parity, parity};
use beast_metal::quant::QuantType;
use beast_metal::stage2::{
    forward_cpu, synthetic_hidden, HcaStep, Stage2Config, Stage2Runner, Stage2Weights,
};
use beast_metal::{MetalContext, MetalError};

fn synthetic_comp_row(pos: usize, comp_dim: usize) -> Vec<f32> {
    (0..comp_dim)
        .map(|i| (((pos * 31 + i * 17) % 23) as f32 - 11.0) * 0.05)
        .collect()
}

fn check_logits(
    cfg: &Stage2Config,
    out: &beast_metal::stage2::StepOutput,
    cpu_logits: &[f32],
    pos: usize,
) {
    assert!(
        out.full_logits
            .as_ref()
            .unwrap()
            .iter()
            .all(|v| v.is_finite()),
        "pos {pos}: non-finite GPU logit"
    );
    let p = parity(out.full_logits.as_ref().unwrap(), cpu_logits);
    assert!(
        p.max_rel <= 1e-4,
        "pos {pos}: max_rel {} > 1e-4 (max_abs {})",
        p.max_rel,
        p.max_abs
    );
    assert!(p.cosine >= 0.99999, "pos {pos}: cosine {}", p.cosine);
    let cpu_argmax = cpu_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap();
    assert_eq!(out.selected_token, cpu_argmax, "pos {pos}: argmax mismatch");
    let mut idx: Vec<u32> = (0..cfg.vocab as u32).collect();
    idx.sort_by(|&a, &b| {
        cpu_logits[b as usize]
            .total_cmp(&cpu_logits[a as usize])
            .then(a.cmp(&b))
    });
    idx.truncate(8);
    assert_eq!(out.ids, idx, "pos {pos}: top-k ids");
    eprintln!(
        "pos {pos}: max_rel={:.3e} max_abs={:.3e} cosine={:.9} compute={}us",
        p.max_rel, p.max_abs, p.cosine, out.compute_us
    );
}

fn require_gpu() -> Result<MetalContext, MetalError> {
    MetalContext::new()
}

#[test]
fn multi_layer_gpu_vs_cpu_pos_0_to_4() -> Result<(), MetalError> {
    let Ok(ctx) = require_gpu() else {
        return Ok(());
    };
    let cfg = Stage2Config::synthetic();
    let weights = Stage2Weights::synthetic(&cfg, 0xBEE5_1234_5678_9ABC);
    let mut runner = Stage2Runner::new(ctx, cfg, weights.clone())?;

    let mut kv: Vec<Vec<f32>> = (0..cfg.n_layers)
        .map(|_| vec![0.0f32; cfg.max_seq * cfg.head_dim])
        .collect();
    let mut pre_prev: Option<Vec<f32>> = None;
    let mut comp_cache: Vec<f32> = Vec::new();

    for pos in 0..4 {
        let hidden = synthetic_hidden(&cfg, pos);
        let out = runner.step(&hidden, None, pos, 8, true, None)?;
        let (cpu_logits, next_pre) = forward_cpu(
            &cfg,
            &weights,
            &hidden,
            None,
            &mut kv,
            pos,
            pre_prev.as_deref(),
            None,
            &mut comp_cache,
        )?;
        pre_prev = Some(next_pre);

        let gpu_logits = out.full_logits.as_ref().expect("full_logits requested");
        assert!(
            gpu_logits.iter().all(|v| v.is_finite()),
            "pos {pos}: non-finite GPU logit"
        );
        let p = parity(gpu_logits, &cpu_logits);
        assert!(
            p.max_rel <= 1e-4,
            "pos {pos}: max_rel {} > 1e-4 (max_abs {})",
            p.max_rel,
            p.max_abs
        );
        assert!(
            p.cosine >= 0.99999,
            "pos {pos}: cosine {} < 0.99999",
            p.cosine
        );

        let cpu_argmax = cpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        assert_eq!(out.selected_token, cpu_argmax, "pos {pos}: argmax mismatch");
        assert_eq!(runner.kv_len(), pos + 1, "pos {pos}: kv_len");
        // Top-k ids must be the CPU top-k in the same order.
        let mut idx: Vec<u32> = (0..cfg.vocab as u32).collect();
        idx.sort_by(|&a, &b| {
            cpu_logits[b as usize]
                .total_cmp(&cpu_logits[a as usize])
                .then(a.cmp(&b))
        });
        idx.truncate(8);
        assert_eq!(out.ids, idx, "pos {pos}: top-k ids");
        for (j, &id) in out.ids.iter().enumerate() {
            let want = cpu_logits[id as usize];
            let got = out.logits[j];
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                "pos {pos} topk logit {j}: {got} vs {want}"
            );
        }
        assert_parity(
            &out.logits,
            &idx.iter()
                .map(|&i| cpu_logits[i as usize])
                .collect::<Vec<_>>(),
            "pos topk values",
        );
        eprintln!(
            "pos {pos}: max_rel={:.3e} max_abs={:.3e} cosine={:.9} compute={}us topk={}us",
            p.max_rel, p.max_abs, p.cosine, out.compute_us, out.topk_us
        );
    }
    Ok(())
}

#[test]
fn reset_restarts_sequence() -> Result<(), MetalError> {
    let Ok(ctx) = require_gpu() else {
        return Ok(());
    };
    let cfg = Stage2Config::synthetic();
    let mut runner = Stage2Runner::new_synthetic(ctx, cfg, 42)?;
    let hidden = synthetic_hidden(&cfg, 0);
    let first = runner.step(&hidden, None, 0, 4, false, None)?;
    let second = runner.step(&hidden, None, 0, 4, false, None)?;
    assert_eq!(first.ids, second.ids);
    assert_eq!(first.selected_token, second.selected_token);
    assert_eq!(runner.kv_len(), 1);
    Ok(())
}

/// HCA + IQ routed experts, pos 0..4: GPU runner vs `forward_cpu` on the
/// same synthetic HCA model. Each step appends one deterministic Layer-20
/// comp row; L33-35 use `topk32` (all visible rows), the indexer layer
/// computes its own top-k with the candidate-block mask, L37-39 reuse it.
fn hca_iq_parity(wt: QuantType, seed: u64) -> Result<(), MetalError> {
    let Ok(ctx) = require_gpu() else {
        return Ok(());
    };
    let mut cfg = Stage2Config::synthetic_hca();
    // IQ blocks are 256 elems wide: widen experts/hidden for this path.
    cfg.n_embd = 256;
    cfg.n_ff = 256;
    let comp_dim = cfg.head_dim + cfg.indexer_head_dim;
    let weights = Stage2Weights::synthetic_with_expert_quant(&cfg, seed, wt);
    let mut runner = Stage2Runner::new(ctx, cfg, weights.clone())?;
    let mut kv: Vec<Vec<f32>> = (0..cfg.n_layers)
        .map(|_| vec![0.0f32; cfg.max_seq * cfg.head_dim])
        .collect();
    let mut comp_cache: Vec<f32> = Vec::new();
    let mut pre_prev: Option<Vec<f32>> = None;
    for pos in 0..4 {
        let hidden = synthetic_hidden(&cfg, pos);
        let rows = synthetic_comp_row(pos, comp_dim);
        let topk32: Vec<u32> = (0..=pos as u32).collect();
        let cand: Vec<u32> = (0..=pos as u32 / 8).collect();
        let hca = HcaStep {
            rows: &rows,
            comp_dim,
            topk32: &topk32,
            cand: &cand,
        };
        let out = runner.step(&hidden, None, pos, 8, true, Some(&hca))?;
        let (cpu_logits, next_pre) = forward_cpu(
            &cfg,
            &weights,
            &hidden,
            None,
            &mut kv,
            pos,
            pre_prev.as_deref(),
            Some(&hca),
            &mut comp_cache,
        )?;
        pre_prev = Some(next_pre);
        check_logits(&cfg, &out, &cpu_logits, pos);
        assert_eq!(runner.kv_len(), pos + 1);
    }
    // Reconnect reset: pos 0 with the same row reproduces the first token.
    let hidden = synthetic_hidden(&cfg, 0);
    let rows = synthetic_comp_row(0, comp_dim);
    let topk32: Vec<u32> = vec![0];
    let cand: Vec<u32> = vec![0];
    let hca = HcaStep {
        rows: &rows,
        comp_dim,
        topk32: &topk32,
        cand: &cand,
    };
    let again = runner.step(&hidden, None, 0, 8, true, Some(&hca))?;
    assert_eq!(
        again.selected_token,
        out_selected(&weights, &cfg, &hidden, &rows, comp_dim)
    );
    Ok(())
}

/// Explicit first-layer `pre_prev` (the split-forward L32 FFN pre-mix):
/// GPU `step_with_pre_prev` must match `forward_cpu` with the same
/// `pre_prev_in` at pos 0, and must differ from the layer-0 identity
/// collapse used by plain `step`.
#[test]
fn step_with_pre_prev_matches_forward_cpu() -> Result<(), MetalError> {
    let Ok(ctx) = require_gpu() else {
        return Ok(());
    };
    let mut cfg = Stage2Config::synthetic_hca();
    cfg.n_embd = 256;
    cfg.n_ff = 256;
    let comp_dim = cfg.head_dim + cfg.indexer_head_dim;
    let weights =
        Stage2Weights::synthetic_with_expert_quant(&cfg, 0xC0FF_EE00_0000_0002, QuantType::IQ2_S);
    let mut runner = Stage2Runner::new(ctx, cfg, weights.clone())?;
    let hidden = synthetic_hidden(&cfg, 0);
    let rows = synthetic_comp_row(0, comp_dim);
    let topk32: Vec<u32> = vec![0];
    let cand: Vec<u32> = vec![0];
    let hca = HcaStep {
        rows: &rows,
        comp_dim,
        topk32: &topk32,
        cand: &cand,
    };
    // Distinct HC channels: with identical copies, hc_pre is a scalar
    // multiple of the hidden state and RMSNorm cancels the weights, so
    // `pre_prev` would have no observable effect.
    let hc_residual: Vec<f32> = (0..cfg.hc)
        .flat_map(|c| {
            hidden
                .iter()
                .map(|&v| v * (1.0 + 0.37 * c as f32) + 0.11 * c as f32)
                .collect::<Vec<_>>()
        })
        .collect();
    // Recovered L32 FFN pre-mix from the Windows bisect dump.
    let pre_prev: [f32; 4] = [0.6467422, 0.90569234, 0.30016974, 0.87129784];
    let out = runner.step_with_pre_prev(
        &hidden,
        Some(&hc_residual),
        0,
        8,
        true,
        Some(&hca),
        Some(&pre_prev),
    )?;
    let mut kv: Vec<Vec<f32>> = (0..cfg.n_layers)
        .map(|_| vec![0.0f32; cfg.max_seq * cfg.head_dim])
        .collect();
    let mut comp_cache: Vec<f32> = Vec::new();
    let (cpu_logits, _) = forward_cpu(
        &cfg,
        &weights,
        &hidden,
        Some(&hc_residual),
        &mut kv,
        0,
        Some(&pre_prev),
        Some(&hca),
        &mut comp_cache,
    )?;
    check_logits(&cfg, &out, &cpu_logits, 0);
    // The identity fallback (plain `step` at pos 0) must NOT reproduce it.
    let identity = runner.step(&hidden, Some(&hc_residual), 0, 8, true, Some(&hca))?;
    let p = parity(
        identity.full_logits.as_ref().unwrap(),
        out.full_logits.as_ref().unwrap(),
    );
    assert!(
        p.cosine < 0.99999,
        "pre_prev had no effect: cosine {}",
        p.cosine
    );
    Ok(())
}

fn out_selected(
    weights: &Stage2Weights,
    cfg: &Stage2Config,
    hidden: &[f32],
    rows: &[f32],
    comp_dim: usize,
) -> u32 {
    let mut kv: Vec<Vec<f32>> = (0..cfg.n_layers)
        .map(|_| vec![0.0f32; cfg.max_seq * cfg.head_dim])
        .collect();
    let mut comp_cache: Vec<f32> = Vec::new();
    let hca = HcaStep {
        rows,
        comp_dim,
        topk32: &[0],
        cand: &[0],
    };
    let (logits, _) = forward_cpu(
        cfg,
        weights,
        hidden,
        None,
        &mut kv,
        0,
        None,
        Some(&hca),
        &mut comp_cache,
    )
    .unwrap();
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap()
}

#[test]
fn hca_iq2_s_parity() -> Result<(), MetalError> {
    hca_iq_parity(QuantType::IQ2_S, 0xC0FF_EE00_0000_0001)
}

#[test]
fn hca_iq3_xxs_parity() -> Result<(), MetalError> {
    hca_iq_parity(QuantType::IQ3_XXS, 0xC0FF_EE00_0000_0002)
}

#[test]
fn window_iq2_xxs_parity() -> Result<(), MetalError> {
    // Window path (hca=false) with IQ2_XXS routed experts.
    let Ok(ctx) = require_gpu() else {
        return Ok(());
    };
    let mut cfg = Stage2Config::synthetic();
    cfg.n_embd = 256;
    cfg.n_ff = 256;
    let weights =
        Stage2Weights::synthetic_with_expert_quant(&cfg, 0xC0FF_EE00_0000_0003, QuantType::IQ2_XXS);
    let mut runner = Stage2Runner::new(ctx, cfg, weights.clone())?;
    let mut kv: Vec<Vec<f32>> = (0..cfg.n_layers)
        .map(|_| vec![0.0f32; cfg.max_seq * cfg.head_dim])
        .collect();
    let mut comp_cache: Vec<f32> = Vec::new();
    let mut pre_prev: Option<Vec<f32>> = None;
    for pos in 0..4 {
        let hidden = synthetic_hidden(&cfg, pos);
        let out = runner.step(&hidden, None, pos, 8, true, None)?;
        let (cpu_logits, next_pre) = forward_cpu(
            &cfg,
            &weights,
            &hidden,
            None,
            &mut kv,
            pos,
            pre_prev.as_deref(),
            None,
            &mut comp_cache,
        )?;
        pre_prev = Some(next_pre);
        check_logits(&cfg, &out, &cpu_logits, pos);
    }
    Ok(())
}

#[test]
fn out_of_order_pos_rejected() -> Result<(), MetalError> {
    let Ok(ctx) = require_gpu() else {
        return Ok(());
    };
    let cfg = Stage2Config::synthetic();
    let mut runner = Stage2Runner::new_synthetic(ctx, cfg, 7)?;
    let hidden = synthetic_hidden(&cfg, 3);
    assert!(runner.step(&hidden, None, 3, 4, false, None).is_err());
    Ok(())
}
