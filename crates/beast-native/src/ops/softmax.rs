//! Softmax with scale + optional additive mask + optional per-head sink —
//! ggml_soft_max (ggml-cpu/ops.cpp:5969-6097) and the sinks variant
//! (ops.cpp:6052-6068).
//!
//! Exact order (ops.cpp):
//!   wp[i] = x[i] * scale            (:6031-6032)
//!   wp[i] += mask[i]                (:6033-6043; slope=1 additive -inf/0 masks)
//!   M     = max_i wp[i]             (with sink: M = max(M, sink), :6056-6058)
//!   y[i]  = expf(wp[i] - M)
//!   S     = sum_i y[i]  (+ expf(sink - M) when sinks, :6063-6065 — denominator only)
//!   inv   = 1/S;  y[i] *= inv       (:6067-6068 reciprocal-multiply, NOT divide)
//!
//! Documented approximation: the oracle's attention uses the flash-attn online
//! path (ops.cpp:9130-9146) — mathematically identical, different fp order
//! (~1e-7 rel), tolerance-absorbed (port-notes §5).

/// In-place softmax of one row. `x` is overwritten with the result.
/// `mask`: same length, additive (0 / -inf). `sink`: Some per-row sink logit
/// (denominator only, participates in the max).
pub fn softmax_row_sinks(x: &mut [f32], scale: f32, mask: Option<&[f32]>, sink: Option<f32>) {
    let n = x.len();
    // wp = x*scale (+mask)
    match mask {
        Some(m) => {
            assert_eq!(m.len(), n);
            for (v, &mi) in x.iter_mut().zip(m.iter()) {
                *v = *v * scale + mi;
            }
        }
        None => {
            for v in x.iter_mut() {
                *v *= scale;
            }
        }
    }
    let mut m = x[0];
    for &v in x.iter() {
        if v > m {
            m = v;
        }
    }
    if let Some(s) = sink {
        if s > m {
            m = s;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    if let Some(s) = sink {
        sum += (s - m).exp();
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_sums_to_one() {
        let mut x = [1.0f32, 2.0, 3.0];
        softmax_row_sinks(&mut x, 1.0, None, None);
        let s: f32 = x.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        // scale 0 -> uniform
        let mut y = [5.0f32, 5.0, 5.0];
        softmax_row_sinks(&mut y, 0.0, None, None);
        assert!((y[0] - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn sink_is_denominator_only() {
        // scores [2, 0], sink = 0: M = 2; y = [e^0, e^-2]/(1 + e^-2 + e^0... wait
        // sink contributes exp(sink - M) = e^-2 to the denominator only.
        let mut x = [2.0f32, 0.0];
        softmax_row_sinks(&mut x, 1.0, None, Some(0.0));
        let e0 = 1.0f32;
        let em2 = (-2.0f32).exp();
        let denom = e0 + em2 + em2; // row: e^(2-2)=1, e^(0-2)=e^-2; sink: e^(0-2)
        assert!((x[0] - e0 / denom).abs() < 1e-6);
        assert!((x[1] - em2 / denom).abs() < 1e-6);
        // numerator sums < 1 because the sink eats mass
        assert!(x[0] + x[1] < 1.0);
    }

    #[test]
    fn sink_above_max_raises_m() {
        // scores [0, 0], sink = 5: M = 5 -> y = e^-5/(2 e^-5 + e^0) each
        let mut x = [0.0f32, 0.0];
        softmax_row_sinks(&mut x, 1.0, None, Some(5.0));
        let e = (-5.0f32).exp();
        let denom = 2.0 * e + 1.0;
        assert!((x[0] - e / denom).abs() < 1e-6);
    }

    #[test]
    fn masked_rows_get_zero() {
        let mut x = [1.0f32, 2.0, 3.0];
        let mask = [0.0f32, f32::NEG_INFINITY, 0.0];
        softmax_row_sinks(&mut x, 1.0, Some(&mask), None);
        assert_eq!(x[1], 0.0);
        let s = x[0] + x[2];
        assert!((s - 1.0).abs() < 1e-6);
    }
}
