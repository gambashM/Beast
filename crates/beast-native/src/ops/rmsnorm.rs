//! RMSNorm — ggml_compute_forward_rms_norm (ggml-cpu/ops.cpp:4256-4319).
//!
//! Exact precision contract (verified against the frozen source):
//!   sum   += (double)(x[i] * x[i])   // square in F32, accumulate in F64
//!   mean   = (float)(sum / n)        // double division, rounded to F32
//!   scale  = 1.0f / sqrtf(mean + eps)
//!   y[i]   = x[i] * scale
//! build_norm (llama-graph.cpp:2049-2082) = rms_norm THEN a separate
//! weight multiply (+ bias add) — the engine applies the weight via
//! `mul_weight_row` after calling these (order preserved).

/// One row, out-of-place. `x.len()` must equal `out.len()`.
pub fn rms_norm_row(x: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    let n = x.len();
    let mut sum = 0.0f64;
    for &v in x {
        sum += (v * v) as f64; // F32 square, F64 accumulate (ops.cpp:4289-4293)
    }
    let mean = (sum / n as f64) as f32; // ops.cpp:4295
    let scale = 1.0f32 / (mean + eps).sqrt(); // ops.cpp:4296
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v * scale; // ops.cpp:4313-4314
    }
}

/// One row, in-place (x overwritten).
pub fn rms_norm_row_inplace(x: &mut [f32], eps: f32) {
    let mut tmp = vec![0.0f32; x.len()];
    rms_norm_row(x, eps, &mut tmp);
    x.copy_from_slice(&tmp);
}

/// y[i] = w[i] * x[i] (the separate weight multiply of build_norm).
pub fn mul_weight_row(w: &[f32], x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), x.len());
    debug_assert_eq!(w.len(), out.len());
    for ((o, &wi), &xi) in out.iter_mut().zip(w.iter()).zip(x.iter()) {
        *o = wi * xi;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_row_scales_by_rms() {
        // x = [3, 4]: mean sq = 12.5, scale = 1/sqrt(12.5 + eps)
        let x = [3.0f32, 4.0];
        let mut y = [0.0f32; 2];
        rms_norm_row(&x, 1e-20, &mut y);
        let expect = 1.0f32 / (12.5f32 + 1e-20).sqrt();
        assert!((y[0] - 3.0 * expect).abs() < 1e-6);
        assert!((y[1] - 4.0 * expect).abs() < 1e-6);
    }

    #[test]
    fn double_accumulation_matters() {
        // The reference accumulates squares in F64 (ops.cpp:4289-4293). Above
        // 2^24 elements, SEQUENTIAL F32 accumulation stalls/rounds; F64 stays
        // exact. n = 17,000,001 > 2^24 = 16,777,216:
        let n = 17_000_001usize;
        let x = vec![1.0f32; n];
        let mut y = vec![0.0f32; n];
        rms_norm_row(&x, 0.0, &mut y);
        // F64 sum = n exactly -> mean = 1.0 -> scale = 1 -> y = x exactly
        assert_eq!(y[0], 1.0);
        // counterfactual: sequential F32 accumulation of the same values
        // rounds (stalls at 2^24 once past it)
        let mut f32_sum = 0.0f32;
        for _ in 0..n {
            f32_sum += 1.0;
        }
        assert!(
            (f32_sum as f64) != (n as f64),
            "sanity: sequential F32 sum of {n} ones should round (got {f32_sum})"
        );
    }

    #[test]
    fn zero_row_safe() {
        let x = [0.0f32; 4];
        let mut y = [9.0f32; 4];
        rms_norm_row(&x, 1e-20, &mut y);
        assert_eq!(y, [0.0; 4]);
    }

    #[test]
    fn weight_mul() {
        let w = [2.0f32, 0.5];
        let x = [3.0f32, 4.0];
        let mut y = [0.0f32; 2];
        mul_weight_row(&w, &x, &mut y);
        assert_eq!(y, [6.0, 2.0]);
    }
}
