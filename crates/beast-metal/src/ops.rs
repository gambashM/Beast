//! Elementwise / reduction ops — CPU references.
//!
//! Ports of `crates/beast-native/src/ops/{rmsnorm,act,topk}.rs`
//! (ggml CPU reference forms). The GPU kernels preserve these op orders;
//! RMSNorm's CPU reference accumulates squares in F64, which Metal cannot
//! (no `double` in Metal on Apple Silicon — see NOTES_N3_4.md), so the
//! GPU RMSNorm uses sequential F32 accumulation and parity is checked
//! against the F64 reference within the N3-4 tolerance.

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// swiglu_clamp (ggml ops.cpp:3758-3762): `gate=min(g,limit)`,
/// `up=clamp(u,-limit,limit)`, `y = gate/(1+exp(-gate)) * up`
/// (divide-then-multiply, left-associative).
pub fn swiglu_clamp(gate: f32, up: f32, limit: f32) -> f32 {
    let g = gate.min(limit);
    let u = up.clamp(-limit, limit);
    g / (1.0 + (-g).exp()) * u
}

/// One row: squares in F32, accumulate in F64, `mean` rounded to F32,
/// `scale = 1/sqrt(mean + eps)`, `y[i] = x[i] * scale`.
/// (beast-native rmsnorm.rs — ggml ops.cpp:4256-4319.)
pub fn rms_norm_row(x: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    let n = x.len();
    let mut sum = 0.0f64;
    for &v in x {
        sum += (v * v) as f64;
    }
    let mean = (sum / n as f64) as f32;
    let scale = 1.0f32 / (mean + eps).sqrt();
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v * scale;
    }
}

/// Fused RMSNorm + weight multiply: `out = w[i] * (x[i] * scale)`,
/// i.e. rms_norm then mul_weight_row, in that order.
pub fn rms_norm_weighted(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(x.len(), out.len());
    let n = x.len();
    let mut sum = 0.0f64;
    for &v in x {
        sum += (v * v) as f64;
    }
    let mean = (sum / n as f64) as f32;
    let scale = 1.0f32 / (mean + eps).sqrt();
    for ((o, &wi), &xi) in out.iter_mut().zip(w.iter()).zip(x.iter()) {
        *o = wi * (xi * scale);
    }
}

/// Indices of the top-k values: values DESCENDING, ties by INDEX ASCENDING
/// (beast-native ops/topk.rs deterministic order). `k` clamps to len.
pub fn top_k_indices(scores: &[f32], k: usize) -> Vec<u32> {
    let k = k.min(scores.len());
    let mut idx: Vec<u32> = (0..scores.len() as u32).collect();
    idx.sort_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(a.cmp(&b))
    });
    idx.truncate(k);
    idx
}

/// Greedy argmax: lowest index on exact ties.
pub fn argmax(scores: &[f32]) -> Option<u32> {
    if scores.is_empty() {
        return None;
    }
    let mut best = 0u32;
    for (i, &v) in scores.iter().enumerate().skip(1) {
        if v > scores[best as usize] {
            best = i as u32;
        }
    }
    Some(best)
}

/// 64-bin histogram of `values` over `[lo, hi]`. `hi == lo` puts everything
/// in bin 0. Bin = clamp(((v - lo) / (hi - lo) * 64) as usize, 0, 63).
/// This is the CPU reference for the GPU `histogram_64` kernel.
pub fn histogram_64(values: &[f32], lo: f32, hi: f32, out: &mut [u32; 64]) {
    *out = [0; 64];
    if hi == lo {
        out[0] = values.len() as u32;
        return;
    }
    let range = hi - lo;
    for &v in values {
        let mut bin = ((v - lo) / range * 64.0) as usize;
        if bin >= 64 {
            bin = 63;
        }
        out[bin] += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_unit_and_zero() {
        let x = [3.0f32, 4.0];
        let mut y = [0.0f32; 2];
        rms_norm_row(&x, 1e-20, &mut y);
        let expect = 1.0f32 / (12.5f32 + 1e-20).sqrt();
        assert!((y[0] - 3.0 * expect).abs() < 1e-6);
        let mut y0 = [9.0f32; 4];
        rms_norm_row(&[0.0; 4], 1e-20, &mut y0);
        assert_eq!(y0, [0.0; 4]);
    }

    #[test]
    fn rms_norm_weighted_order() {
        let mut y = [0.0f32; 2];
        rms_norm_weighted(&[3.0, 4.0], &[2.0, 0.5], 1e-20, &mut y);
        let expect = 1.0f32 / (12.5f32 + 1e-20).sqrt();
        assert!((y[0] - 2.0 * (3.0 * expect)).abs() < 1e-6);
        assert!((y[1] - 0.5 * (4.0 * expect)).abs() < 1e-6);
    }

    #[test]
    fn swiglu_clamp_bounds() {
        let y = swiglu_clamp(100.0, 50.0, 10.0);
        let expect = 10.0 / (1.0 + (-10.0f32).exp()) * 10.0;
        assert!((y - expect).abs() < 1e-6);
        assert_eq!(swiglu_clamp(5.0, 5.0, 0.0), 0.0);
    }

    #[test]
    fn topk_desc_tie_index_asc() {
        assert_eq!(top_k_indices(&[1.0, 3.0, 2.0, 3.0, 0.5], 3), vec![1, 3, 2]);
        assert_eq!(top_k_indices(&[0.0, 0.0, 0.0], 3), vec![0, 1, 2]);
        assert_eq!(top_k_indices(&[-1.0, -3.0, -2.0], 2), vec![0, 2]);
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), Some(1));
    }

    #[test]
    fn histogram_bins() {
        let mut out = [0u32; 64];
        histogram_64(&[0.0, 0.5, 1.0, 1.5, 2.0], 0.0, 2.0, &mut out);
        // 0->0, 0.5->16, 1.0->32, 1.5->48, 2.0->clamped 63
        assert_eq!(out[0], 1);
        assert_eq!(out[16], 1);
        assert_eq!(out[32], 1);
        assert_eq!(out[48], 1);
        assert_eq!(out[63], 1);
        let mut out2 = [0u32; 64];
        histogram_64(&[7.0, 7.0], 7.0, 7.0, &mut out2);
        assert_eq!(out2[0], 2);
    }
}
