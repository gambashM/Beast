//! End-to-end multi-layer parity: GPU `Stage2Runner` vs pure-Rust
//! `forward_cpu` on the same synthetic 7-layer model, positions 0..4.
//!
//! Thresholds (Part 2 brief): max_rel <= 1e-4, cosine >= 0.99999, exact
//! greedy argmax, no NaN/Inf. The synthetic model is all-F32 so the only
//! numeric deltas are f32 accumulation order (RMSNorm F64 on CPU vs F32
//! on GPU, GEMM dot order, sinkhorn) — same class as the Part 1 kernels.

use beast_metal::parity::{assert_parity, parity};
use beast_metal::stage2::{
    forward_cpu, synthetic_hidden, Stage2Config, Stage2Runner, Stage2Weights,
};
use beast_metal::{MetalContext, MetalError};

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

    for pos in 0..4 {
        let hidden = synthetic_hidden(&cfg, pos);
        let out = runner.step(&hidden, None, pos, 8, true)?;
        let (cpu_logits, next_pre) = forward_cpu(
            &cfg,
            &weights,
            &hidden,
            None,
            &mut kv,
            pos,
            pre_prev.as_deref(),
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
    let first = runner.step(&hidden, None, 0, 4, false)?;
    let second = runner.step(&hidden, None, 0, 4, false)?;
    assert_eq!(first.ids, second.ids);
    assert_eq!(first.selected_token, second.selected_token);
    assert_eq!(runner.kv_len(), 1);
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
    assert!(runner.step(&hidden, None, 3, 4, false).is_err());
    Ok(())
}
