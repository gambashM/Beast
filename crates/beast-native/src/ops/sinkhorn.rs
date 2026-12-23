//! HC sinkhorn — deepseek4.cpp:352-387 (build_hc_sinkhorn), exact port.
//!
//! comb layout: [dst, src, tok] flat = comb[(dst*HC + src)*nt + tok]
//! (build_hc_post indexes comb.nb[0] = dst stride, nb[1] = src stride;
//! deepseek4.cpp:482-483).
//!
//! Sequence (deepseek4.cpp:357-386):
//!   1. softmax over dim0 (dst) for each (src, tok)   — ggml_soft_max:
//!      max-subtract, exp, reciprocal-multiply
//!   2. comb += eps                                   (denominator eps)
//!   3. norm_cols: for each (dst, tok): s = sum_src comb[dst,src] + eps;
//!      comb[dst,src] /= s                            (DIVIDE, not reciprocal)
//!   4. (iters-1) x (norm_rows, norm_cols):
//!      norm_rows: for each (src, tok): s = sum_dst comb[dst,src] + eps;
//!      comb[dst,src] /= s
//!
//! iters = hc_sinkhorn_iterations = 20 (metadata) -> step 4 runs 19 times.

pub const HC: usize = 4;

/// In-place sinkhorn over one (src, tok) column-set. `comb` is the flat
/// [HC, HC, nt] block; `nt` tokens. eps = dsv4_hc_eps (~1e-6).
pub fn hc_sinkhorn(comb: &mut [f32], nt: usize, eps: f32, iters: usize) {
    assert_eq!(comb.len(), HC * HC * nt);
    // 1. softmax over dst (dim0) for each (src, tok)
    for src in 0..HC {
        for t in 0..nt {
            let col = [
                comb[src * nt + t],
                comb[(HC + src) * nt + t],
                comb[(2 * HC + src) * nt + t],
                comb[(3 * HC + src) * nt + t],
            ];
            let m = col.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            let mut e = [0.0f32; HC];
            for d in 0..HC {
                e[d] = (col[d] - m).exp();
                sum += e[d];
            }
            let inv = 1.0 / sum;
            for d in 0..HC {
                comb[(d * HC + src) * nt + t] = e[d] * inv;
            }
        }
    }
    // 2. + eps
    for v in comb.iter_mut() {
        *v += eps;
    }
    // 3. norm_cols
    norm_cols(comb, nt, eps);
    // 4. (iters-1) x (norm_rows, norm_cols)
    for _ in 1..iters {
        norm_rows(comb, nt, eps);
        norm_cols(comb, nt, eps);
    }
}

fn norm_cols(comb: &mut [f32], nt: usize, eps: f32) {
    for dst in 0..HC {
        for t in 0..nt {
            let mut s = eps; // C: col_sum = sum + eps (deepseek4.cpp:368-369)
            for src in 0..HC {
                s += comb[(dst * HC + src) * nt + t];
            }
            for src in 0..HC {
                let i = (dst * HC + src) * nt + t;
                comb[i] /= s;
            }
        }
    }
}

fn norm_rows(comb: &mut [f32], nt: usize, eps: f32) {
    for src in 0..HC {
        for t in 0..nt {
            let mut s = eps;
            for dst in 0..HC {
                s += comb[(dst * HC + src) * nt + t];
            }
            for dst in 0..HC {
                let i = (dst * HC + src) * nt + t;
                comb[i] /= s;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_input_stays_uniform() {
        // All-equal comb -> softmax uniform (1/4), eps negligible, norms keep
        // uniform: every entry ~ 1/4 after normalization.
        let nt = 3;
        let mut comb = vec![0.5f32; HC * HC * nt];
        hc_sinkhorn(&mut comb, nt, 1e-6, 20);
        for (i, &v) in comb.iter().enumerate() {
            assert!((v - 0.25).abs() < 1e-3, "entry {i} = {v}");
        }
    }

    #[test]
    fn col_and_row_sums_normalize() {
        // After sinkhorn: for each (dst, tok): sum_src ~= 1 (cols normalized
        // last in the pair sequence... actually the FINAL op is norm_cols, so
        // column sums (over src) = 1; row sums (over dst) ~= 1 up to the
        // alternating normalization — check the invariant the code guarantees:
        // after norm_cols each dst row sums to 1.
        let nt = 2;
        let mut comb = vec![0.0f32; HC * HC * nt];
        // deterministic non-uniform input
        for dst in 0..HC {
            for src in 0..HC {
                for t in 0..nt {
                    comb[(dst * HC + src) * nt + t] =
                        1.0 + (dst * 7 + src * 13 + t * 3) as f32 * 0.1;
                }
            }
        }
        hc_sinkhorn(&mut comb, nt, 1e-6, 20);
        for dst in 0..HC {
            for t in 0..nt {
                let s: f32 = (0..HC).map(|src| comb[(dst * HC + src) * nt + t]).sum();
                assert!((s - 1.0).abs() < 1e-4, "dst {dst} tok {t} col sum {s}");
            }
        }
    }

    #[test]
    fn softmax_max_subtraction_prevents_overflow() {
        // dst-0 column = 1e30 for every src: the softmax max-subtraction
        // (ggml_soft_max) must keep everything finite.
        let nt = 1;
        let mut comb = vec![0.0f32; HC * HC * nt];
        for src in 0..HC {
            comb[src * nt] = 1e30;
        }
        hc_sinkhorn(&mut comb, nt, 1e-6, 20);
        for &v in comb.iter() {
            assert!(v.is_finite() && v >= 0.0, "non-finite {v}");
        }
        // dst row sums = 1 after the final norm_cols
        for d in 0..HC {
            let s: f32 = (0..HC).map(|src| comb[(d * HC + src) * nt]).sum();
            assert!((s - 1.0).abs() < 1e-3, "dst {d} sum {s}");
        }
    }
}
