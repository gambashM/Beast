//! MoE router scoring + top-k weight computation — exact port of the frozen
//! oracle's chain for deepseek41.
//!
//! Sources (beast-m5 @ 9083e4348):
//!   probs = sqrt(softplus(logits)):        llama-graph.cpp:2496-2499
//!   selection = probs + exp_probs_b:       llama-graph.cpp:2507-2511
//!     (router_bias_on_logits = false default, llama-hparams.h:140;
//!      deepseek41 never sets it — bias applies to PROBS, not logits)
//!   top-k selection:                       llama-graph.cpp:2552
//!     ggml_argsort_top_k(selection_probs, n_expert_used) — order UNSPECIFIED
//!     in ggml (port-notes §5.1); beast-native: deterministic tie-break.
//!   weights = UNBIASED probs[sel]:         llama-graph.cpp:2560-2563
//!   deepseek41 sum branch:                 llama-graph.cpp:2586-2588
//!     weights_sum = sum * 1.0 + 1e-20      (HARDCODED in the fork)
//!   w /= weights_sum:                      llama-graph.cpp:2597
//!   w *= expert_weights_scale (1.5):       llama-graph.cpp:2602-2605
//!
//! Aggregation order (expert contributions added in selection-slot order
//! e0+e1+...+e5, llama-graph.cpp:2836-2849) is the engine's responsibility —
//! `MoeSelection` returns slots in the order the engine must accumulate.

use crate::ops::act::softplus;
use crate::ops::topk::top_k_indices;

/// probs = sqrt(softplus(logits)), in place (llama-graph.cpp:2496-2499).
pub fn sqrt_softplus_inplace(logits: &mut [f32]) {
    for v in logits.iter_mut() {
        *v = softplus(*v).sqrt();
    }
}

/// One token's MoE selection + weights.
pub struct MoeSelection {
    /// Selected expert ids, in ACCUMULATION order (slot 0 first — the engine
    /// adds expert contributions in this order to mirror
    /// llama-graph.cpp:2836-2849).
    pub experts: Vec<u32>,
    /// Final weights (normalized + scaled), same order as `experts`.
    pub weights: Vec<f32>,
}

/// Compute top-k selection + normalized/scaled weights for one token.
///
/// `probs`: sqrt(softplus(logits)) for this token (already transformed);
/// `bias`: exp_probs_b (selection bias); `k`: n_expert_used (6);
/// `w_scale`: expert_weights_scale (1.5).
///
/// Exact op order per llama-graph.cpp:2580-2605 + the deepseek41 branch
/// (:2586-2588): w_i = (probs[sel_i] / (sum + 1e-20)) * w_scale — divide
/// first, then multiply.
pub fn moe_select(probs: &[f32], bias: &[f32], k: usize, w_scale: f32) -> MoeSelection {
    assert_eq!(probs.len(), bias.len());
    // selection scores = probs + bias (llama-graph.cpp:2508-2510)
    let selection: Vec<f32> = probs
        .iter()
        .zip(bias.iter())
        .map(|(&p, &b)| p + b)
        .collect();
    let experts = top_k_indices(&selection, k);
    // weights from UNBIASED probs (llama-graph.cpp:2560-2563)
    let mut weights: Vec<f32> = experts.iter().map(|&e| probs[e as usize]).collect();
    let mut sum = 0.0f32;
    for &w in &weights {
        sum += w;
    }
    // deepseek41 branch: sum = sum*1.0 + 1e-20 (llama-graph.cpp:2586-2588)
    let denom = sum * 1.0 + 1e-20;
    for w in weights.iter_mut() {
        *w /= denom; // :2597
    }
    if w_scale != 0.0 && w_scale != 1.0 {
        for w in weights.iter_mut() {
            *w *= w_scale; // :2602-2605
        }
    }
    MoeSelection { experts, weights }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqrt_softplus_matches_formula() {
        let mut x = [0.0f32, 1.0, -1.0, 25.0];
        sqrt_softplus_inplace(&mut x);
        assert!((x[0] - 2.0f32.ln().sqrt()).abs() < 1e-6);
        assert!((x[1] - softplus(1.0).sqrt()).abs() < 1e-6);
        // x > 20 -> linear branch: sqrt(25) = 5
        assert!((x[3] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn selection_uses_probs_plus_bias() {
        // probs [0.5, 0.4, 0.1], bias [0.0, 0.2, 0.0]:
        // selection [0.5, 0.6, 0.1] -> top-2 = expert 1, expert 0
        // weights from UNBIASED probs: 0.4, 0.5 -> sum 0.9 -> /(0.9+1e-20) -> *1.5
        let probs = [0.5f32, 0.4, 0.1];
        let bias = [0.0f32, 0.2, 0.0];
        let sel = moe_select(&probs, &bias, 2, 1.5);
        assert_eq!(sel.experts, vec![1, 0]);
        let w0 = 0.4 / (0.9 + 1e-20) * 1.5;
        let w1 = 0.5 / (0.9 + 1e-20) * 1.5;
        assert!((sel.weights[0] - w0).abs() < 1e-6);
        assert!((sel.weights[1] - w1).abs() < 1e-6);
    }

    #[test]
    fn no_scale_when_one() {
        let probs = [0.6f32, 0.4];
        let bias = [0.0f32, 0.0];
        let sel = moe_select(&probs, &bias, 2, 1.0);
        // sum = 1.0 -> w = [0.6, 0.4] / (1+1e-20), no *1.5
        assert!((sel.weights[0] - 0.6).abs() < 1e-5);
        assert!((sel.weights[1] - 0.4).abs() < 1e-5);
    }

    #[test]
    fn tie_break_index_ascending() {
        // equal selection scores -> lower index first (documented divergence
        // from ggml's unspecified order)
        let probs = [0.5f32, 0.5, 0.5, 0.5];
        let bias = [0.0f32; 4];
        let sel = moe_select(&probs, &bias, 3, 1.0);
        assert_eq!(sel.experts, vec![0, 1, 2]);
        // selected probs sum = 1.5 -> each w = 0.5/1.5 = 1/3; x3 = 1.0
        let s: f32 = sel.weights.iter().sum();
        assert!((s - 1.0).abs() < 1e-4, "sum {s}");
    }
}
