//! Hyper-connections — generic-HC CPU references.
//!
//! Ports of `crates/beast-native/src/hc.rs` and `ops/sinkhorn.rs`
//! (deepseek4.cpp:305-492). Layouts are identical to beast-native:
//!
//! - Residual: `x[e + h*n_embd + t*hc*n_embd]` (`[n_embd, HC, nt]`)
//! - Collapsed: `y[e + t*n_embd]` (`[n_embd, nt]`)
//! - Mix weights: `[HC, nt]` (`weights[h*nt + t]`)
//! - Comb: `[HC, HC, nt]` (`comb[(dst*HC + src)*nt + t]`, dst-major)
//!
//! beast-native fixes HC=4 (the model). This crate keeps the same math
//! parameterized by `hc` so the GPU `hc_pre`/`hc_post` kernels can be
//! exercised for HC = 1..=8; HC=4 is the production path.

use crate::ops::{rms_norm_row, sigmoid};
use crate::quant::{gemm_cpu, QuantType};

/// `build_hc_pre` (deepseek4.cpp:325-350): `out = Σ_h x_h · w_h`,
/// h=0 seeds the accumulator, then h ascending.
pub fn hc_pre(x: &[f32], n_embd: usize, hc: usize, nt: usize, weights: &[f32], out: &mut [f32]) {
    let hc_dim = hc * n_embd;
    assert_eq!(x.len(), hc_dim * nt, "hc_pre: x len");
    assert_eq!(weights.len(), hc * nt, "hc_pre: weights len");
    assert_eq!(out.len(), n_embd * nt, "hc_pre: out len");
    for t in 0..nt {
        for e in 0..n_embd {
            let mut acc = x[e + t * hc_dim] * weights[t]; // h = 0
            for h in 1..hc {
                acc += x[e + h * n_embd + t * hc_dim] * weights[h * nt + t];
            }
            out[e + t * n_embd] = acc;
        }
    }
}

#[allow(clippy::too_many_arguments)] // one argument per tensor/layout dimension
/// `build_hc_post` (deepseek4.cpp:457-492):
/// `out[dst] = x · post[dst] + Σ_src res[src] · comb[src, dst]`,
/// x·post seeds, src ascending.
pub fn hc_post(
    x: &[f32],
    residual: &[f32],
    post: &[f32],
    comb: &[f32],
    n_embd: usize,
    hc: usize,
    nt: usize,
    out: &mut [f32],
) {
    let hc_dim = hc * n_embd;
    assert_eq!(x.len(), n_embd * nt, "hc_post: x len");
    assert_eq!(residual.len(), hc_dim * nt, "hc_post: residual len");
    assert_eq!(post.len(), hc * nt, "hc_post: post len");
    assert_eq!(comb.len(), hc * hc * nt, "hc_post: comb len");
    assert_eq!(out.len(), hc_dim * nt, "hc_post: out len");
    for dst in 0..hc {
        for t in 0..nt {
            let pd = post[dst * nt + t];
            for e in 0..n_embd {
                let mut cur = x[e + t * n_embd] * pd;
                for src in 0..hc {
                    let c = comb[(dst * hc + src) * nt + t];
                    cur += residual[e + src * n_embd + t * hc_dim] * c;
                }
                out[e + dst * n_embd + t * hc_dim] = cur;
            }
        }
    }
}

/// HC sinkhorn (deepseek4.cpp:352-387): softmax over dst, +eps, then
/// (iters-1) alternating row/col normalizations with +eps denominators.
pub fn hc_sinkhorn(comb: &mut [f32], hc: usize, nt: usize, eps: f32, iters: usize) {
    assert_eq!(comb.len(), hc * hc * nt);
    // 1. softmax over dst for each (src, tok)
    for src in 0..hc {
        for t in 0..nt {
            let mut col = vec![0.0f32; hc];
            for d in 0..hc {
                col[d] = comb[(d * hc + src) * nt + t];
            }
            let m = col.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            let mut e = vec![0.0f32; hc];
            for d in 0..hc {
                e[d] = (col[d] - m).exp();
                sum += e[d];
            }
            let inv = 1.0 / sum;
            for d in 0..hc {
                comb[(d * hc + src) * nt + t] = e[d] * inv;
            }
        }
    }
    // 2. + eps
    for v in comb.iter_mut() {
        *v += eps;
    }
    // 3. norm_cols, 4. (iters-1) x (norm_rows, norm_cols)
    norm_cols(comb, hc, nt, eps);
    for _ in 1..iters {
        norm_rows(comb, hc, nt, eps);
        norm_cols(comb, hc, nt, eps);
    }
}

fn norm_cols(comb: &mut [f32], hc: usize, nt: usize, eps: f32) {
    for dst in 0..hc {
        for t in 0..nt {
            let mut s = eps;
            for src in 0..hc {
                s += comb[(dst * hc + src) * nt + t];
            }
            for src in 0..hc {
                let i = (dst * hc + src) * nt + t;
                comb[i] /= s;
            }
        }
    }
}

fn norm_rows(comb: &mut [f32], hc: usize, nt: usize, eps: f32) {
    for src in 0..hc {
        for t in 0..nt {
            let mut s = eps;
            for dst in 0..hc {
                s += comb[(dst * hc + src) * nt + t];
            }
            for dst in 0..hc {
                let i = (dst * hc + src) * nt + t;
                comb[i] /= s;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct HcMixes {
    pub pre: Vec<f32>,
    pub post: Vec<f32>,
    pub comb: Vec<f32>,
}

/// Mix dimension: `(2 + hc) * hc` = 24 for hc=4 (deepseek4.cpp:409).
pub const fn hc_mix_dim(hc: usize) -> usize {
    (2 + hc) * hc
}

/// One token's mixes row (length `hc_mix_dim(hc)`) -> pre/post/comb.
/// Affine mul-then-add; pre = sigmoid + hc_eps; post = 2*sigmoid;
/// comb = sinkhorn(affine) over [dst, src] (nt=1 slice of the layout).
/// Port of `hc_mixes_from_row` (nt=1) in beast-native hc.rs.
pub fn hc_mixes_from_row(
    row: &[f32],
    hc: usize,
    hc_scale: &[f32],
    hc_base: &[f32],
    hc_eps: f32,
    sinkhorn_iters: usize,
) -> Result<HcMixes, crate::error::MetalError> {
    let dim = hc_mix_dim(hc);
    if row.len() != dim {
        return Err(crate::error::MetalError::bad_shape(
            "hc_mixes_from_row: row",
            row.len(),
            dim,
        ));
    }
    if hc_scale.len() != 3 {
        return Err(crate::error::MetalError::bad_shape(
            "hc_mixes_from_row: hc_scale",
            hc_scale.len(),
            3,
        ));
    }
    if hc_base.len() != dim {
        return Err(crate::error::MetalError::bad_shape(
            "hc_mixes_from_row: hc_base",
            hc_base.len(),
            dim,
        ));
    }
    let mut pre = vec![0.0f32; hc];
    let mut post = vec![0.0f32; hc];
    for h in 0..hc {
        pre[h] = sigmoid(row[h] * hc_scale[0] + hc_base[h]) + hc_eps;
        post[h] = 2.0 * sigmoid(row[hc + h] * hc_scale[1] + hc_base[hc + h]);
    }
    let mut comb = vec![0.0f32; hc * hc];
    for dst in 0..hc {
        for src in 0..hc {
            comb[dst * hc + src] =
                row[2 * hc + dst * hc + src] * hc_scale[2] + hc_base[2 * hc + dst * hc + src];
        }
    }
    hc_sinkhorn(&mut comb, hc, 1, hc_eps, sinkhorn_iters);
    Ok(HcMixes { pre, post, comb })
}

#[allow(clippy::too_many_arguments)] // mirrors build_hc_mixes signature
/// Full `build_hc_mixes` (deepseek4.cpp:400-455) on the CPU:
/// per-token flat RMSNorm -> `hc_fn` GEMM -> affine/sinkhorn.
/// `hc_fn` is a raw-bytes weight of type `wt` with `hc_mix_dim(hc)` rows
/// and `hc*n_embd` columns (row-major, ggml dim0 contiguous).
pub fn build_hc_mixes(
    x: &[f32],
    n_embd: usize,
    hc: usize,
    nt: usize,
    wt: QuantType,
    hc_fn: &[u8],
    hc_scale: &[f32],
    hc_base: &[f32],
    norm_rms_eps: f32,
    hc_eps: f32,
    sinkhorn_iters: usize,
) -> Result<HcMixes, crate::error::MetalError> {
    let hc_dim = hc * n_embd;
    if x.len() != hc_dim * nt {
        return Err(crate::error::MetalError::bad_shape(
            "build_hc_mixes: x",
            x.len(),
            hc_dim * nt,
        ));
    }
    let dim = hc_mix_dim(hc);
    let mut pre_all = vec![0.0f32; hc * nt];
    let mut post_all = vec![0.0f32; hc * nt];
    let mut comb_all = vec![0.0f32; hc * hc * nt];
    for t in 0..nt {
        let mut normed = vec![0.0f32; hc_dim];
        rms_norm_row(&x[t * hc_dim..(t + 1) * hc_dim], norm_rms_eps, &mut normed);
        let mut row = vec![0.0f32; dim];
        gemm_cpu(wt, hc_fn, dim, hc_dim, &normed, 1, &mut row)?;
        let mixes = hc_mixes_from_row(&row, hc, hc_scale, hc_base, hc_eps, sinkhorn_iters)?;
        for h in 0..hc {
            pre_all[h * nt + t] = mixes.pre[h];
            post_all[h * nt + t] = mixes.post[h];
        }
        for dst in 0..hc {
            for src in 0..hc {
                comb_all[(dst * hc + src) * nt + t] = mixes.comb[dst * hc + src];
            }
        }
    }
    Ok(HcMixes {
        pre: pre_all,
        post: post_all,
        comb: comb_all,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc4_pre_post_hand() {
        let (ne, nt, hc) = (1usize, 1usize, 4usize);
        let x = [2.0f32];
        let res: Vec<f32> = (0..hc).map(|h| h as f32).collect();
        let post = vec![0.5f32; hc];
        let mut comb = vec![0.0f32; hc * hc];
        for d in 0..hc {
            comb[d * hc + d] = 0.25;
        }
        let mut out = vec![0.0f32; hc];
        hc_post(&x, &res, &post, &comb, ne, hc, nt, &mut out);
        for (d, &v) in out.iter().enumerate() {
            assert_eq!(v, 1.0 + d as f32 * 0.25);
        }
    }

    #[test]
    fn hc_generic_1_to_8_pre() {
        for hc in 1..=8usize {
            let (ne, nt) = (3usize, 2usize);
            let x: Vec<f32> = (0..hc * ne * nt).map(|i| (i % 17) as f32 - 8.0).collect();
            let w: Vec<f32> = (0..hc * nt).map(|i| (i % 5) as f32 * 0.25).collect();
            let mut out = vec![0.0f32; ne * nt];
            hc_pre(&x, ne, hc, nt, &w, &mut out);
            for t in 0..nt {
                for e in 0..ne {
                    let mut expect = x[e + t * hc * ne] * w[t];
                    for h in 1..hc {
                        expect += x[e + h * ne + t * hc * ne] * w[h * nt + t];
                    }
                    assert_eq!(out[e + t * ne], expect, "hc={hc} e={e} t={t}");
                }
            }
        }
    }

    #[test]
    fn hc_generic_post_ascending() {
        // Distinguisher from beast-native: src accumulation ascending.
        let (ne, nt, hc) = (1usize, 1usize, 4usize);
        let mut res = vec![0.0f32; hc];
        res[0] = 16777216.0; // 2^24
        res[1] = 1.0;
        res[2] = 1.0;
        let mut out = vec![0.0f32; hc];
        hc_post(&[0.0], &res, &[1.0; 4], &[1.0; 16], ne, hc, nt, &mut out);
        for &v in &out {
            assert_eq!(v, 16777216.0);
        }
    }

    #[test]
    fn sinkhorn_hc4_uniform_and_column_sums() {
        let mut comb = vec![0.5f32; 16];
        hc_sinkhorn(&mut comb, 4, 1, 1e-6, 20);
        for (i, &v) in comb.iter().enumerate() {
            assert!((v - 0.25).abs() < 1e-3, "entry {i} = {v}");
        }
        let mut comb2 = vec![0.0f32; 16];
        for dst in 0..4 {
            for src in 0..4 {
                comb2[dst * 4 + src] = 1.0 + (dst * 7 + src * 13) as f32 * 0.1;
            }
        }
        hc_sinkhorn(&mut comb2, 4, 1, 1e-6, 20);
        for dst in 0..4 {
            let s: f32 = (0..4).map(|src| comb2[dst * 4 + src]).sum();
            assert!((s - 1.0).abs() < 1e-4, "dst {dst} sum {s}");
        }
    }

    #[test]
    fn mixes_from_row_zero_comb_uniform() {
        let mixes =
            hc_mixes_from_row(&[0.0f32; 24], 4, &[1.0, 1.0, 1.0], &[0.0; 24], 1e-6, 20).unwrap();
        for &v in &mixes.pre {
            assert!((v - 0.5).abs() < 1e-5); // sigmoid(0) + eps
        }
        for &v in &mixes.comb {
            assert!((v - 0.25).abs() < 1e-3);
        }
    }
}
