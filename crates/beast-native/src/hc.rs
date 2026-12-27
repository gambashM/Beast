//! Hyper-connections (HC) mixing — exact port of the frozen oracle's
//! `build_hc_mixes` / `build_hc_pre` / `build_hc_post` / `build_hc_mean`
//! (beast-m5 @ 9083e4348, `src/models/deepseek4.cpp:305-492`), plus the
//! sinkhorn usage (`build_hc_sinkhorn`, deepseek4.cpp:352-387 — the iteration
//! itself is ported once in `crate::ops::sinkhorn` and reused here) and the
//! per-layer wrap used by deepseek41 (`src/models/deepseek41.cpp:1149,
//! 1162-1180, 1223, 1236`).
//!
//! deepseek41 runs `hc_mult = 4` parallel residual streams ("HC copies"). Each
//! sublayer (attn / ffn) is wrapped, and the sublayer output is folded back
//! with `comb` (src ascending):
//!
//! ```text
//! mixes    = hc_fn · rmsnorm(flat x)   (flat = reshape [hc*embd, nt])
//! pre      = sigmoid(affine) + eps     (the pre-mix that collapses streams)
//! post     = 2 · sigmoid(affine)       (the post-mix scale)
//! comb     = sinkhorn(affine)          (the cross-stream combination matrix)
//! out[dst] = x·post[dst] + Σ_src res[src]·comb[src,dst]
//! ```
//!
//! All functions here are PURE over slices: the forward owns all weight/file
//! I/O and passes data in. No unsafe, no SIMD (crate invariants).
//!
//! ---------------------------------------------------------------------------
//! LAYOUT CONVENTIONS (f32 slices; "row" = contiguous elements)
//!
//! Residual / sublayer activations — ggml column-major `[n_embd, HC, nt]`
//! (deepseek4.cpp:343 view stride nb[1] = n_embd, nb[2] = n_embd*HC):
//!
//! ```text
//! x[(e, h, t)] = x[e + h*n_embd + t*n_embd*HC]
//! ```
//!
//! Collapsed activations (attention/FFN input & output) — `[n_embd, nt]`:
//!
//! ```text
//! y[(e, t)]    = y[e + t*n_embd]
//! ```
//!
//! HC weights (per-layer, all F32 in UD-IQ2_XXS — header-verified census
//! docs/native/deepseek41-tensors.json: blk.{L}.hc_attn_fn.weight shape
//! [20480, 24], hc_attn_scale [3], hc_attn_base [24]; ggml stores dim0
//! contiguous, so `hc_fn` bytes are 24 contiguous rows of `hc_dim` f32, i.e.
//! `fn_bytes[o*hc_dim + k]` = weight (k -> o) — exactly the layout
//! `crate::quant::matmul` expects for `matmul(F32, w, 24, hc_dim, x, y)`):
//!
//! ```text
//! hc_fn:   raw bytes, [HC_MIX_DIM, hc_dim] row-major   (ggml [hc_dim, 24])
//! hc_scale: [3]      — [0] pre scalar, [1] post scalar, [2] comb scalar
//!                      (deepseek4.cpp:420-421, 444: dsv4_view_1d offsets 0/1/2)
//! hc_base:  [24]     — [0..4]   base_pre[h]           (deepseek4.cpp:423)
//!                      [4..8]   base_post[h]          (deepseek4.cpp:424)
//!                      [8..24]  base_comb[dst*HC+src] (deepseek4.cpp:445)
//! ```
//!
//! Outputs of `build_hc_mixes` (the forward only shuffles these between
//! sublayers — deepseek41.cpp:1162-1185 — so their internal layout is this
//! module's choice, chosen token-last/row-major per stream):
//!
//! ```text
//! pre:  [HC, nt]          pre[h*nt + t]
//! post: [HC, nt]          post[h*nt + t]
//! comb: [HC, HC, nt]      comb[(dst*HC + src)*nt + t]
//!       — IDENTICAL layout to `crate::ops::sinkhorn` (sinkhorn.rs:3-5),
//!       so `comb` flows straight from build_hc_mixes -> hc_sinkhorn ->
//!       build_hc_post with no repacking.
//! ```
//!
//! `build_hc_pre` weights use the `pre` layout above; the oracle's own
//! `pre`/`post`/`comb` are strided views into `mixes` (deepseek4.cpp:426,432,
//! 447) — semantically identical elements, different storage.
//!
//! ---------------------------------------------------------------------------
//! C++ -> Rust map (all line refs deepseek4.cpp @ 9083e4348 unless noted):
//!
//!   build_hc_mean   (305-313)  -> hc_mean
//!   dsv4_hc_affine  (315-323)  -> inlined at each affine site below
//!                                (mul THEN add, per element)
//!   build_hc_pre    (325-350)  -> hc_pre          (h ascending, first product
//!                                seeds the accumulator — 342-347)
//!   build_hc_sinkhorn (352-387)-> reused: crate::ops::sinkhorn::hc_sinkhorn
//!   build_hc_mixes  (400-455)  -> build_hc_mixes  (rmsnorm per column 415-416,
//!                                lora_mm 417 = quant::matmul, affine+sigmoid
//!                                420-436, comb affine+reshape+sinkhorn
//!                                444-450)
//!   build_hc_post   (457-492)  -> hc_post         (dst outer 476, x·post_dst
//!                                478, src ascending 480-484)
//!   hc copy for layer-0 attn pre (deepseek41.cpp:1165) -> hc_stream_copy
//!
//! `build_hc_head` (deepseek4.cpp:494-514) is deliberately NOT ported:
//! deepseek41 has no HC head ("no hc_head: collapse with the last FFN's
//! pre-mix", deepseek41.cpp:1235-1236).
//!
//! Fused ops (`ggml_dsv4_hc_pre/post/comb`, deepseek4.cpp:335-339, 439-442,
//! 466-470) are skipped: the digest states fused ≡ unfused (port notes §4),
//! so only the unfused graph is ported.

use crate::ops::act::sigmoid;
use crate::ops::rmsnorm::rms_norm_row;
use crate::ops::sinkhorn::{hc_sinkhorn, HC};
use crate::quant::{dense_matmul, MatmulError, QuantType};
use thiserror::Error;

/// Number of parallel residual streams (hparams.dsv4_hc_mult; GGML_ASSERT
/// hc == 4 at deepseek4.cpp:412). Aliased from the sinkhorn op's constant.
pub const HC_MULT: usize = HC;

/// mixes row count: (2 + hc)*hc = 24 (deepseek4.cpp:409, asserted at :413).
/// Rows [0..hc) pre, [hc..2hc) post, [2hc..24) comb (dst-major, dst*hc+src).
pub const HC_MIX_DIM: usize = (2 + HC_MULT) * HC_MULT;

/// Outputs of `build_hc_mixes` (deepseek4.cpp:400-455). Layouts documented
/// in the module header; `comb` is exactly the `ops::sinkhorn` layout.
#[derive(Debug, Clone)]
pub struct HcMixes {
    /// `[HC, nt]`, `pre[h*nt + t]` — `sigmoid(affine) + hc_eps`
    /// (deepseek4.cpp:426-430).
    pub pre: Vec<f32>,
    /// `[HC, nt]`, `post[h*nt + t]` — `2 · sigmoid(affine)`
    /// (deepseek4.cpp:432-436).
    pub post: Vec<f32>,
    /// `[HC, HC, nt]`, `comb[(dst*HC + src)*nt + t]` — sinkhorn(affine)
    /// (deepseek4.cpp:444-451 + ops/sinkhorn.rs:3-5).
    pub comb: Vec<f32>,
}

#[derive(Debug, Error)]
pub enum HcError {
    #[error("hc: slice length {got} != expected {want} ({what})")]
    BadLen {
        got: usize,
        want: usize,
        what: &'static str,
    },
    #[error("hc: hc_scale length {0} != 3")]
    BadScaleLen(usize),
    #[error("hc mixes matmul: {0}")]
    Matmul(#[from] MatmulError),
    /// N2-2 Step 2: device-resident GEMV failure (CUDA path I/O error).
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

fn check(got: usize, want: usize, what: &'static str) -> Result<(), HcError> {
    if got == want {
        Ok(())
    } else {
        Err(HcError::BadLen { got, want, what })
    }
}

/// `build_hc_mean` (deepseek4.cpp:305-313): mean over the HC residual copies.
///
/// x: `[n_embd, HC, nt]`; out: `[n_embd, nt]`. Accumulation order: stream 0
/// seeds, streams 1..HC added ASCENDING (C++ :308-311), then scaled by
/// `1.0f/hc` (f32 division, :312).
pub fn hc_mean(x: &[f32], n_embd: usize, nt: usize, out: &mut [f32]) {
    let hc_dim = HC * n_embd;
    assert_eq!(
        x.len(),
        hc_dim * nt,
        "hc_mean: x len {} != n_embd*HC*nt {}",
        x.len(),
        hc_dim * nt
    );
    assert_eq!(out.len(), n_embd * nt, "hc_mean: out len");
    let inv = 1.0f32 / HC as f32; // C++ 1.0f/hc (:312)
    for t in 0..nt {
        for e in 0..n_embd {
            let mut acc = x[e + t * hc_dim]; // view s=0 seeds acc (:308)
            for s in 1..HC {
                acc += x[e + s * n_embd + t * hc_dim]; // ascending (:309-311)
            }
            out[e + t * n_embd] = acc * inv; // ggml_scale (:312)
        }
    }
}

/// Layer-0 attention pre-mix: copy HC stream `stream` out of a residual
/// tensor (deepseek41.cpp:1165 — `ggml_cont(ggml_view_2d(inpL, n_embd,
/// n_tokens, inpL->nb[2], 0))` = stream 0 for the identity first-layer mix).
///
/// x: `[n_embd, HC, nt]`; out: `[n_embd, nt]`.
pub fn hc_stream_copy(x: &[f32], n_embd: usize, nt: usize, stream: usize, out: &mut [f32]) {
    assert!(stream < HC, "hc_stream_copy: stream {stream} >= HC");
    let hc_dim = HC * n_embd;
    assert_eq!(x.len(), hc_dim * nt, "hc_stream_copy: x len");
    assert_eq!(out.len(), n_embd * nt, "hc_stream_copy: out len");
    for t in 0..nt {
        for e in 0..n_embd {
            out[e + t * n_embd] = x[e + stream * n_embd + t * hc_dim];
        }
    }
}

/// `build_hc_pre` unfused path (deepseek4.cpp:325-350): collapse the HC
/// streams with the pre-mix weights — `out = Σ_h x_h · w_h`, h ASCENDING,
/// h=0 product seeds the accumulator (:342-347).
///
/// x: `[n_embd, HC, nt]`; weights: `[HC, nt]`, `weights[h*nt + t]` (the
/// `HcMixes::pre` layout); out: `[n_embd, nt]`.
pub fn hc_pre(x: &[f32], n_embd: usize, nt: usize, weights: &[f32], out: &mut [f32]) {
    let hc_dim = HC * n_embd;
    assert_eq!(x.len(), hc_dim * nt, "hc_pre: x len");
    assert_eq!(weights.len(), HC * nt, "hc_pre: weights len");
    assert_eq!(out.len(), n_embd * nt, "hc_pre: out len");
    for t in 0..nt {
        for e in 0..n_embd {
            // C++ builds `cur = xh0*wh0` first, then adds h=1.. (result ? add : cur)
            let mut acc = x[e + t * hc_dim] * weights[t]; // h = 0
            for h in 1..HC {
                acc += x[e + h * n_embd + t * hc_dim] * weights[h * nt + t];
            }
            out[e + t * n_embd] = acc;
        }
    }
}

/// `build_hc_mixes` (deepseek4.cpp:400-455): from a residual tensor, compute
/// the sublayer's pre / post / comb mixes.
///
/// # Arguments
/// - `x`: residual `[n_embd, HC, nt]` (deepseek41.cpp:1162 passes `inpL`).
/// - `n_embd`, `nt`: shapes.
/// - `hc_fn_wt`, `hc_fn`: the `blk.{L}.hc_{attn,ffn}_fn.weight` tensor as raw
///   bytes + quant type. Row-major `[HC_MIX_DIM, hc_dim]` f32-equivalent
///   (ggml `[hc_dim, HC_MIX_DIM]`, dim0 contiguous): row `o` = weights
///   mapping flat dim `k` -> mixes output `o`. Must match
///   `crate::quant::matmul` layout; F32 in the frozen model.
/// - `hc_scale`: `[3]` — per-role affine scales (deepseek4.cpp:420-421, 444).
/// - `hc_base`: `[24]` — `[0..4)` pre, `[4..8)` post, `[8..24)` comb
///   (dst-major: `base_comb[dst*HC + src]`) (deepseek4.cpp:423-424, 445).
/// - `norm_rms_eps`: rmsnorm eps over the flat `[hc_dim, nt]` (metadata
///   `f_norm_rms_eps` = 1e-20; deepseek4.cpp:416).
/// - `hc_eps`, `sinkhorn_iters`: `dsv4_hc_eps`, `dsv4_hc_sinkhorn_iters`
///   (deepseek4.cpp:362, 381, 429).
///
/// Pipeline (citations deepseek4.cpp):
/// 1. flat = reshape x to `[hc_dim, nt]` (:415) — a no-op in this layout;
///    flat_norm = rms_norm over dim0 per token column (:416) ->
///    `ops::rmsnorm::rms_norm_row` (double accumulation preserved there).
/// 2. mixes = lora_mm(hc_fn, flat_norm) (:417) -> `quant::matmul` (F32 path =
///    sequential f32 dot; quantized types handled by the shared op).
/// 3. pre  = sigmoid(mixes_row·scale_pre  + base_pre[h])  + hc_eps (:426-430;
///    affine = mul-then-add :315-323; scale_bias s·x+b, s=1, b=hc_eps).
/// 4. post = 2 · sigmoid(mixes_row·scale_post + base_post[h]) (:432-436).
/// 5. comb = sinkhorn(affine(mixes_comb, scale_comb, base_comb)) (:444-451);
///    the sinkhorn iteration is `ops::sinkhorn::hc_sinkhorn` (deepseek4.cpp:
///    352-387), softmax over dst then (iters-1)×(row,col)-norms with eps in
///    every denominator.
#[allow(clippy::too_many_arguments)] // weight-bundle fn: x + dims + 3 weights + 4 params
pub fn build_hc_mixes(
    x: &[f32],
    n_embd: usize,
    nt: usize,
    hc_fn_wt: QuantType,
    hc_fn: &[u8],
    hc_scale: &[f32],
    hc_base: &[f32],
    norm_rms_eps: f32,
    hc_eps: f32,
    sinkhorn_iters: usize,
) -> Result<HcMixes, HcError> {
    build_hc_mixes_dev(
        x,
        n_embd,
        nt,
        hc_fn_wt,
        hc_fn,
        None,
        hc_scale,
        hc_base,
        norm_rms_eps,
        hc_eps,
        sinkhorn_iters,
    )
}

/// N2-2 Step 2: `build_hc_mixes` with an optional DEVICE-RESIDENT `hc_fn`
/// weight (F32, [HC_MIX_DIM, hc_dim]). When `fn_dev` is Some, the per-token
/// mixes matmul (:417) runs as a resident GEMV instead of the CPU
/// `quant::matmul` — identical activation pipeline (rmsnorm on the host, the
/// kernel quantizes/passes-through per format), differing only by the
/// bounded f32-accumulation reorder. `hc_fn`/`hc_fn_wt` are unused in that
/// case (pass empty/F32).
#[allow(clippy::too_many_arguments)] // weight-bundle fn: x + dims + weights + params
pub fn build_hc_mixes_dev(
    x: &[f32],
    n_embd: usize,
    nt: usize,
    hc_fn_wt: QuantType,
    hc_fn: &[u8],
    fn_dev: Option<&beast_ffi::cuda::DeviceTensor>,
    hc_scale: &[f32],
    hc_base: &[f32],
    norm_rms_eps: f32,
    hc_eps: f32,
    sinkhorn_iters: usize,
) -> Result<HcMixes, HcError> {
    let hc_dim = HC * n_embd;
    check(x.len(), hc_dim * nt, "build_hc_mixes: x")?;
    if hc_scale.len() != 3 {
        return Err(HcError::BadScaleLen(hc_scale.len()));
    }
    check(hc_base.len(), HC_MIX_DIM, "build_hc_mixes: hc_base")?;

    // mixes stored column-major like the oracle's [HC_MIX_DIM, nt] tensor:
    // mixes[o + t*HC_MIX_DIM] (deepseek4.cpp:426/432/447 view rows by o).
    let mut mixes = vec![0.0f32; HC_MIX_DIM * nt];
    // Norm every token column first, then batch the hc_fn GEMVs: one
    // DenseStream sub-block for all nt tokens (resident) instead of
    // nt per-token syncs; per-token CPU fallback unchanged.
    let mut normeds = vec![0.0f32; nt * hc_dim];
    let mut col = vec![0.0f32; hc_dim];
    for t in 0..nt {
        for k in 0..hc_dim {
            col[k] = x[k + t * hc_dim];
        }
        rms_norm_row(
            &col,
            norm_rms_eps,
            &mut normeds[t * hc_dim..(t + 1) * hc_dim],
        );
    }
    match fn_dev {
        Some(dev) if nt > 1 => {
            // Sub-batch: DenseStream input staging caps at 512 KiB
            // (beast-ffi DEV_X_CAP/PIN_X_CAP); 120k floats leaves margin.
            let per_run = (120_000usize / hc_dim).max(1);
            for base in (0..nt).step_by(per_run) {
                let count = per_run.min(nt - base);
                crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || {
                    use beast_ffi::cuda::{with_dense_stream, Item};
                    let items: Vec<Item> = (0..count)
                        .map(|i| {
                            let t = base + i;
                            Item {
                                w: dev,
                                x: &normeds[t * hc_dim..(t + 1) * hc_dim],
                            }
                        })
                        .collect();
                    let mut outs: Vec<&mut [f32]> = mixes
                        [base * HC_MIX_DIM..(base + count) * HC_MIX_DIM]
                        .chunks_mut(HC_MIX_DIM)
                        .collect();
                    with_dense_stream(|s| s.run(&items, &mut outs))
                })?;
            }
        }
        Some(dev) => {
            let mut row = [0.0f32; HC_MIX_DIM];
            crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || {
                dev.gemv(&normeds[..hc_dim], &mut row)
            })?;
            mixes[..HC_MIX_DIM].copy_from_slice(&row);
        }
        None => {
            for t in 0..nt {
                let mut row = [0.0f32; HC_MIX_DIM];
                crate::gpu::time_phase(crate::gpu::PHASE_DENSE_CPU, || {
                    dense_matmul(
                        hc_fn_wt,
                        hc_fn,
                        HC_MIX_DIM,
                        hc_dim,
                        &normeds[t * hc_dim..(t + 1) * hc_dim],
                        &mut row,
                    )
                })?;
                mixes[t * HC_MIX_DIM..(t + 1) * HC_MIX_DIM].copy_from_slice(&row);
            }
        }
    }

    let scale_pre = hc_scale[0]; // :420
    let scale_post = hc_scale[1]; // :421
    let scale_comb = hc_scale[2]; // :444
    let mut pre = vec![0.0f32; HC * nt];
    let mut post = vec![0.0f32; HC * nt];
    for t in 0..nt {
        for h in 0..HC {
            // pre rows = mixes rows [0, hc) (:426)
            let m = mixes[h + t * HC_MIX_DIM];
            let a = m * scale_pre + hc_base[h]; // dsv4_hc_affine: mul, add (:320-321)
                                                // sigmoid (:428) then scale_bias(1.0, hc_eps) = 1.0*v + eps (:429)
            pre[h * nt + t] = sigmoid(a) + hc_eps;

            // post rows = mixes rows [hc, 2hc) (:432)
            let m2 = mixes[HC + h + t * HC_MIX_DIM];
            let a2 = m2 * scale_post + hc_base[HC + h];
            post[h * nt + t] = 2.0 * sigmoid(a2); // sigmoid (:434), scale 2.0 (:435)
        }
    }

    // comb rows = mixes rows [2hc, 2hc+hc*hc), reshaped [hc, hc, nt]
    // (:447-449): (dst, src, t) <- mixes row 2hc + dst*hc + src.
    let mut comb = vec![0.0f32; HC * HC * nt];
    for dst in 0..HC {
        for src in 0..HC {
            let b = hc_base[2 * HC + dst * HC + src];
            for t in 0..nt {
                let m = mixes[2 * HC + dst * HC + src + t * HC_MIX_DIM];
                comb[(dst * HC + src) * nt + t] = m * scale_comb + b;
            }
        }
    }
    hc_sinkhorn(&mut comb, nt, hc_eps, sinkhorn_iters); // :450 -> 352-387

    Ok(HcMixes { pre, post, comb })
}

/// N3-1 Step 3: the per-token PRE-gemv stage of [`build_hc_mixes_dev`] split
/// out for the fused sub-block path: gather token `t`'s column from the
/// `[hc_dim, nt]` layout and rms-norm it — the exact op sequence of the
/// loop body (:415-419: contiguous gather + `rms_norm_row`). nt == 1 only
/// (the fused decode path); `x.len()` must be `hc_dim`.
pub fn hc_normed_col(
    x: &[f32],
    n_embd: usize,
    t: usize,
    norm_rms_eps: f32,
) -> Result<Vec<f32>, HcError> {
    let hc_dim = HC * n_embd;
    check(x.len(), hc_dim, "hc_normed_col: x")?;
    if t != 0 {
        return Err(HcError::BadLen {
            got: t,
            want: 0,
            what: "hc_normed_col: t (nt == 1 path)",
        });
    }
    let mut col = vec![0.0f32; hc_dim];
    for k in 0..hc_dim {
        col[k] = x[k + t * hc_dim];
    }
    let mut normed = vec![0.0f32; hc_dim];
    rms_norm_row(&col, norm_rms_eps, &mut normed); // :416
    Ok(normed)
}

/// N3-1 Step 3: the per-token POST-gemv stage of [`build_hc_mixes_dev`] split
/// out for the fused sub-block path: one token's mixes ROW (`HC_MIX_DIM`
/// f32, the gemv output) -> pre/post/comb — the exact tail of
/// [`build_hc_mixes_dev`] for nt == 1 (affine mul-then-add, sigmoid, the
/// 2.0 post scale, the dst-major comb layout, `hc_sinkhorn` at nt = 1).
/// Bit-identical to running the full function with nt = 1.
pub fn hc_mixes_from_row(
    row: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    hc_eps: f32,
    sinkhorn_iters: usize,
) -> Result<HcMixes, HcError> {
    check(row.len(), HC_MIX_DIM, "hc_mixes_from_row: row")?;
    if hc_scale.len() != 3 {
        return Err(HcError::BadScaleLen(hc_scale.len()));
    }
    check(hc_base.len(), HC_MIX_DIM, "hc_mixes_from_row: hc_base")?;

    let scale_pre = hc_scale[0]; // :420
    let scale_post = hc_scale[1]; // :421
    let scale_comb = hc_scale[2]; // :444
    let mut pre = vec![0.0f32; HC];
    let mut post = vec![0.0f32; HC];
    for h in 0..HC {
        // pre rows = mixes rows [0, hc) (:426); nt == 1 -> mixes[h] = row[h]
        let m = row[h];
        let a = m * scale_pre + hc_base[h]; // dsv4_hc_affine: mul, add (:320-321)
        pre[h] = sigmoid(a) + hc_eps; // sigmoid (:428) + scale_bias(1.0, hc_eps) (:429)
        let m2 = row[HC + h];
        let a2 = m2 * scale_post + hc_base[HC + h];
        post[h] = 2.0 * sigmoid(a2); // sigmoid (:434), scale 2.0 (:435)
    }
    // comb rows = mixes rows [2hc, 2hc+hc*hc), dst-major (:447-449)
    let mut comb = vec![0.0f32; HC * HC];
    for dst in 0..HC {
        for src in 0..HC {
            let b = hc_base[2 * HC + dst * HC + src];
            let m = row[2 * HC + dst * HC + src];
            comb[dst * HC + src] = m * scale_comb + b;
        }
    }
    hc_sinkhorn(&mut comb, 1, hc_eps, sinkhorn_iters); // :450
    Ok(HcMixes { pre, post, comb })
}

/// `build_hc_post` unfused path (deepseek4.cpp:457-492): fold a sublayer
/// output back into the residual streams.
///
/// For each dst (ascending, :476):
/// `out[dst] = x · post[dst] + Σ_src res[src] · comb[src, dst]` — `x·post_dst`
/// seeds the accumulator (:478), then src ASCENDING adds (:480-484).
///
/// x: `[n_embd, nt]` (sublayer output); residual: `[n_embd, HC, nt]`;
/// post: `[HC, nt]` (`HcMixes::post` layout); comb: `[HC, HC, nt]`
/// (`HcMixes::comb` = ops::sinkhorn layout — C++ views comb[dst, src] at
/// :482-483, same semantics); out: `[n_embd, HC, nt]`.
pub fn hc_post(
    x: &[f32],
    residual: &[f32],
    post: &[f32],
    comb: &[f32],
    n_embd: usize,
    nt: usize,
    out: &mut [f32],
) {
    let hc_dim = HC * n_embd;
    assert_eq!(x.len(), n_embd * nt, "hc_post: x len");
    assert_eq!(residual.len(), hc_dim * nt, "hc_post: residual len");
    assert_eq!(post.len(), HC * nt, "hc_post: post len");
    assert_eq!(comb.len(), HC * HC * nt, "hc_post: comb len");
    assert_eq!(out.len(), hc_dim * nt, "hc_post: out len");
    for dst in 0..HC {
        for t in 0..nt {
            let pd = post[dst * nt + t]; // post_dst row view (:477)
            for e in 0..n_embd {
                let mut cur = x[e + t * n_embd] * pd; // :478
                for src in 0..HC {
                    let c = comb[(dst * HC + src) * nt + t]; // comb_src_dst view (:482-483)
                    cur += residual[e + src * n_embd + t * hc_dim] * c; // :484 (ascending)
                }
                out[e + dst * n_embd + t * hc_dim] = cur;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::act::sigmoid;
    use crate::quant::matmul;

    fn f32_le(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    // ------------------------------------------------------------- hc_mean

    #[test]
    fn mean_over_streams_hand_computed() {
        // n_embd=2, nt=2; x(e,h,t) = (e+1) + h  (t-independent).
        // out(e,t) = ((e+1+0)+(e+1+1)+(e+1+2)+(e+1+3)) * 0.25 = e + 2.5
        let (ne, nt) = (2usize, 2usize);
        let x: Vec<f32> = (0..nt)
            .flat_map(|_t| {
                (0..HC).map(move |h| {
                    (0..ne)
                        .map(move |e| (e + 1) as f32 + h as f32)
                        .collect::<Vec<_>>()
                })
            })
            .flatten()
            .collect();
        assert_eq!(x.len(), HC * ne * nt);
        let mut out = vec![0.0f32; ne * nt];
        hc_mean(&x, ne, nt, &mut out);
        for t in 0..nt {
            for e in 0..ne {
                assert_eq!(out[e + t * ne], e as f32 + 2.5, "e {e} t {t}");
            }
        }
    }

    #[test]
    fn mean_accumulates_ascending() {
        // Sequential-ascending distinguisher: 2^24 + 1 + 1 rounds back to
        // 2^24 when added in ascending order (f32 spacing 2 at 2^24), but a
        // tree/pairwise sum gives 2^24 + 2.
        let (ne, nt) = (1usize, 1usize);
        let mut x = vec![0.0f32; HC];
        x[0] = 16777216.0; // 2^24 (stream 0 seeds the accumulator)
        x[1] = 1.0;
        x[2] = 1.0;
        let mut out = vec![0.0f32; ne * nt];
        hc_mean(&x, ne, nt, &mut out);
        // ascending sum = 2^24 (1+1 lost to rounding), scaled by 1/4
        assert_eq!(out[0], 16777216.0 / 4.0);
    }

    // ------------------------------------------------------ hc_stream_copy

    #[test]
    fn stream_copy_picks_stream() {
        let (ne, nt) = (3usize, 2usize);
        let x: Vec<f32> = (0..HC * ne * nt).map(|i| (i % 97) as f32 - 48.0).collect();
        let mut out = vec![0.0f32; ne * nt];
        hc_stream_copy(&x, ne, nt, 2, &mut out);
        for t in 0..nt {
            for e in 0..ne {
                assert_eq!(out[e + t * ne], x[e + 2 * ne + t * HC * ne]);
            }
        }
    }

    // -------------------------------------------------------------- hc_pre

    #[test]
    fn pre_is_weighted_sum_h_ascending() {
        // out(e,t) = Σ_h x(e,h,t) * w(h,t); all-small-exact values.
        let (ne, nt) = (2usize, 3usize);
        let x: Vec<f32> = (0..HC * ne * nt)
            .map(|i| {
                let t = i / (HC * ne);
                let h = (i / ne) % HC;
                let e = i % ne;
                (e * 7 + h * 3 + t) as f32
            })
            .collect();
        let w: Vec<f32> = (0..HC * nt)
            .map(|i| (i % HC + 1) as f32) // w(h, t) = h + 1
            .collect();
        let mut out = vec![0.0f32; ne * nt];
        hc_pre(&x, ne, nt, &w, &mut out);
        for t in 0..nt {
            for e in 0..ne {
                let mut expect = 0.0;
                for h in 0..HC {
                    expect += x[e + h * ne + t * HC * ne] * w[h * nt + t];
                }
                assert_eq!(out[e + t * ne], expect, "e {e} t {t}");
            }
        }
    }

    #[test]
    fn pre_seeds_with_h0_product() {
        // h=0 product SEEDS the accumulator (C++ `result ? add : cur`):
        // 0 * w0 must not swallow a later +2^24 term via 0-seeding order
        // differences. x0=2^24, w0=1, rest tiny: result = 2^24 + 1 + 1.
        let (ne, nt) = (1usize, 1usize);
        let mut x = vec![0.0f32; HC];
        x[0] = 16777216.0;
        x[1] = 1.0;
        x[2] = 1.0;
        let w = vec![1.0f32; HC];
        let mut out = vec![0.0f32; 1];
        hc_pre(&x, ne, nt, &w, &mut out);
        // ascending: ((2^24 + 1) + 1) rounds to 2^24 at f32 (tie-to-even)
        assert_eq!(out[0], 16777216.0);
    }

    // -------------------------------------------------------------- hc_post

    #[test]
    fn post_dst_src_formula_exact() {
        // n_embd=1, nt=1. comb = identity (comb[dst,src] = 1 iff src==dst).
        // out(dst) = x*post[dst] + res[dst]*1.
        let (ne, nt) = (1usize, 1usize);
        let x = [2.0f32];
        let res: Vec<f32> = (0..HC).map(|h| h as f32).collect(); // res[h] = h
        let post = vec![0.5f32; HC];
        let mut comb = vec![0.0f32; HC * HC];
        for d in 0..HC {
            comb[(d * HC + d) * nt] = 0.25; // exact in f32
        }
        let mut out = vec![0.0f32; HC];
        hc_post(&x, &res, &post, &comb, ne, nt, &mut out);
        for d in 0..HC {
            // 2*0.5 + d*0.25 — all exactly representable
            assert_eq!(out[d * ne], 1.0 + d as f32 * 0.25, "dst {d}");
        }
    }

    #[test]
    fn post_accumulates_src_ascending() {
        // Distinguisher for accumulation order: with x·post = 0 and
        // res = [2^24, 1, 1, 0], comb all 1, the ascending-sequential sum is
        // 2^24 (the two +1s round away at 2^24); any re-association that sums
        // the small terms first yields 2^24 + 2.
        let (ne, nt) = (1usize, 1usize);
        let x = [0.0f32];
        let mut res = vec![0.0f32; HC];
        res[0] = 16777216.0;
        res[1] = 1.0;
        res[2] = 1.0;
        let post = vec![1.0f32; HC];
        let comb = vec![1.0f32; HC * HC];
        let mut out = vec![0.0f32; HC];
        hc_post(&x, &res, &post, &comb, ne, nt, &mut out);
        for d in 0..HC {
            assert_eq!(
                out[d * ne],
                16777216.0,
                "dst {d}: src must accumulate ascending/sequential"
            );
        }
    }

    // -------------------------------------------------------- build_hc_mixes

    #[test]
    fn mixes_end_to_end_hand_computed() {
        // n_embd = 1 -> hc_dim = 4. nt = 2. hc_fn rows are one-hot selectors:
        // row o picks flat element (o % 4). Everything hand-checkable.
        let ne = 1usize;
        let nt = 2usize;
        let hc_dim = HC * ne; // 4
        let cols = [[1.0f32, 2.0, 3.0, 4.0], [2.0, 0.0, 1.0, 1.0]];
        // x layout: x[k + t*hc_dim] (column-major [hc_dim, nt])
        let x: Vec<f32> = (0..hc_dim * nt)
            .map(|i| cols[i / hc_dim][i % hc_dim])
            .collect();

        // hc_fn: 24 rows x 4 cols, row o = e_{o%4}
        let mut fn_rows = vec![0.0f32; HC_MIX_DIM * hc_dim];
        for o in 0..HC_MIX_DIM {
            fn_rows[o * hc_dim + o % hc_dim] = 1.0;
        }
        let scale = [2.0f32, 3.0, 0.5];
        let mut base = vec![0.0f32; HC_MIX_DIM];
        for h in 0..HC {
            base[h] = 0.25 * (h + 1) as f32; // pre bias
            base[HC + h] = -0.5; // post bias
        }
        // comb base rows [8..24) stay 0.0 -> comb input all-zero -> uniform

        let eps = 1e-6f32;
        let mixes = build_hc_mixes(
            &x,
            ne,
            nt,
            QuantType::F32,
            &f32_le(&fn_rows),
            &scale,
            &base,
            1e-20,
            eps,
            20,
        )
        .expect("build_hc_mixes");

        // expected rmsnorm columns
        let expect_scale = [
            1.0f32 / (30.0f32 / 4.0 + 1e-20).sqrt(), // col0: (1+4+9+16)/4 = 7.5 -> wrote 30/4
            1.0f32 / (6.0f32 / 4.0 + 1e-20).sqrt(),  // col1: (4+0+1+1)/4 = 1.5
        ];
        let normed = [
            cols[0][0] * expect_scale[0],
            cols[0][1] * expect_scale[0],
            cols[0][2] * expect_scale[0],
            cols[0][3] * expect_scale[0],
            cols[1][0] * expect_scale[1],
            cols[1][1] * expect_scale[1],
            cols[1][2] * expect_scale[1],
            cols[1][3] * expect_scale[1],
        ];

        for t in 0..nt {
            for h in 0..HC {
                // mixes[h, t] = fn row h · normed col t = normed[h % 4, t];
                // `normed` is flattened [k + t*hc_dim].
                let m = normed[h % hc_dim + t * hc_dim];
                // pre = sigmoid(m*2 + base_pre[h]) + eps
                let ep = sigmoid(m * scale[0] + base[h]) + eps;
                assert!(
                    (mixes.pre[h * nt + t] - ep).abs() < 1e-6,
                    "pre h {h} t {t}: {} vs {ep}",
                    mixes.pre[h * nt + t]
                );
                // post = 2*sigmoid(m*3 + base_post[h])
                let eq = 2.0 * sigmoid(m * scale[1] + base[HC + h]);
                assert!(
                    (mixes.post[h * nt + t] - eq).abs() < 1e-6,
                    "post h {h} t {t}: {} vs {eq}",
                    mixes.post[h * nt + t]
                );
            }
        }

        // comb: zero affine -> softmax uniform (1/4) -> +eps -> norms keep it
        // uniform; invariant: every dst row sums to ~1 per token.
        for dst in 0..HC {
            for t in 0..nt {
                let s: f32 = (0..HC)
                    .map(|src| mixes.comb[(dst * HC + src) * nt + t])
                    .sum();
                assert!((s - 1.0).abs() < 1e-4, "comb dst {dst} t {t} sum {s}");
                for src in 0..HC {
                    let v = mixes.comb[(dst * HC + src) * nt + t];
                    assert!((v - 0.25).abs() < 1e-3, "comb {dst},{src},{t} = {v}");
                }
            }
        }
    }

    #[test]
    fn mixes_matmul_rows_not_transposed() {
        // Row o of hc_fn must contract over the FLAT dim (hc_dim), i.e.
        // mixes[o, t] = Σ_k fn[o*hc_dim + k] * flat[k, t] — NOT the transpose.
        // fn row 0 = [1, 2, 0, 0] -> mixes[0] = 3; row 1 = [0, 0, 1, 0] ->
        // mixes[1] = 1; rows 2, 3 zero. (A transposed contraction would give
        // different values.)
        let ne = 1usize;
        let nt = 1usize;
        let hc_dim = HC;
        let x = [1.0f32, 1.0, 1.0, 1.0]; // flat col, all ones
        let mut fn_rows = vec![0.0f32; HC_MIX_DIM * hc_dim];
        fn_rows[0] = 1.0;
        fn_rows[1] = 2.0;
        fn_rows[hc_dim + 2] = 1.0;
        let scale = [1.0f32, 1.0, 1.0];
        let base = vec![0.0f32; HC_MIX_DIM];
        let eps = 0.0f32;
        let m = build_hc_mixes(
            &x,
            ne,
            nt,
            QuantType::F32,
            &f32_le(&fn_rows),
            &scale,
            &base,
            1e-20,
            eps,
            1,
        )
        .expect("ok");
        // rmsnorm of all-ones = ones (eps=1e-20 negligible); scale_pre = 1,
        // base 0: pre[h] = sigmoid(mixes row h).
        assert!(
            (m.pre[0] - sigmoid(3.0)).abs() < 1e-6,
            "pre0 = {}",
            m.pre[0]
        );
        assert!(
            (m.pre[1] - sigmoid(1.0)).abs() < 1e-6,
            "pre1 = {}",
            m.pre[1]
        );
        for (h, &v) in m.pre.iter().enumerate().skip(2) {
            assert!((v - 0.5).abs() < 1e-6, "pre{h} = {v}");
        }
        // post rows (4..8) are all-zero rows -> 2*sigmoid(0) = 1.0
        for (h, &v) in m.post.iter().enumerate() {
            assert!((v - 1.0).abs() < 1e-6, "post{h} = {v}");
        }
    }

    #[test]
    fn mixes_rejects_bad_lengths() {
        let x = vec![0.0f32; 7]; // wrong: n_embd=1, HC=4, nt=1 -> 4
        let fn_rows = vec![0.0f32; HC_MIX_DIM * HC];
        let err = build_hc_mixes(
            &x,
            1,
            1,
            QuantType::F32,
            &f32_le(&fn_rows),
            &[0.0; 3],
            &[0.0; HC_MIX_DIM],
            1e-20,
            1e-6,
            20,
        )
        .unwrap_err();
        assert!(matches!(err, HcError::BadLen { .. }), "{err:?}");

        let x = vec![0.0f32; HC];
        let err = build_hc_mixes(
            &x,
            1,
            1,
            QuantType::F32,
            &f32_le(&fn_rows),
            &[0.0; 2], // bad scale len
            &[0.0; HC_MIX_DIM],
            1e-20,
            1e-6,
            20,
        )
        .unwrap_err();
        assert!(matches!(err, HcError::BadScaleLen(2)), "{err:?}");

        let err = build_hc_mixes(
            &x,
            1,
            1,
            QuantType::F32,
            &f32_le(&fn_rows),
            &[0.0; 3],
            &[0.0; 10], // bad base len (24 expected)
            1e-20,
            1e-6,
            20,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                HcError::BadLen {
                    got: 10,
                    want: 24,
                    ..
                }
            ),
            "{err:?}"
        );
    }

    // ------------------------------------------------ round-trip smoke

    #[test]
    fn mixes_then_post_shapes_consistent() {
        // Synthetic full-layer wrap (deepseek41.cpp:1162-1176): mixes ->
        // hc_post must produce a [n_embd, HC, nt] output; every element finite.
        let (ne, nt) = (3usize, 2usize);
        let hc_dim = HC * ne;
        let x: Vec<f32> = (0..hc_dim * nt)
            .map(|i| ((i * 37) % 11) as f32 - 5.0)
            .collect();
        let mut fn_rows = vec![0.0f32; HC_MIX_DIM * hc_dim];
        for (i, v) in fn_rows.iter_mut().enumerate() {
            *v = ((i * 13) % 7) as f32 * 0.1 - 0.3;
        }
        let scale = [0.7f32, 1.1, 0.9];
        let base: Vec<f32> = (0..HC_MIX_DIM).map(|i| i as f32 * 0.05 - 0.5).collect();
        let m = build_hc_mixes(
            &x,
            ne,
            nt,
            QuantType::F32,
            &f32_le(&fn_rows),
            &scale,
            &base,
            1e-20,
            1e-6,
            20,
        )
        .expect("ok");
        let sub = vec![0.3f32; ne * nt];
        let mut out = vec![0.0f32; hc_dim * nt];
        hc_post(&sub, &x, &m.post, &m.comb, ne, nt, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
        // and hc_pre on the same residual reproduces the collapse semantics
        let mut collapsed = vec![0.0f32; ne * nt];
        hc_pre(&x, ne, nt, &m.pre, &mut collapsed);
        assert!(collapsed.iter().all(|v| v.is_finite()));
    }

    // ------------------------------------ N3-1 Step 3: fused decomposition

    #[test]
    fn normed_col_plus_row_mixes_equal_full_build_nt1() {
        // The fused decode path splits build_hc_mixes_dev into
        // hc_normed_col (pre-gemv) + hc_mixes_from_row (post-gemv); the
        // composition must be BIT-identical to the full function at nt = 1
        // (the CPU matmul stands in for the gemv here — the split points are
        // the gather+norm and the affine+sinkhorn tail).
        let ne = 5usize;
        let hc_dim = HC * ne;
        let mut s = 0x9E3779B97F4A7C15u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1013904223);
            ((s >> 40) as f32 / (1u32 << 24) as f32) - 0.5
        };
        let x: Vec<f32> = (0..hc_dim).map(|_| rnd()).collect();
        let w: Vec<f32> = (0..HC_MIX_DIM * hc_dim).map(|_| rnd() * 0.1).collect();
        let scale = [0.7f32, 1.1, 0.9];
        let base: Vec<f32> = (0..HC_MIX_DIM).map(|_| rnd() * 0.01).collect();
        let (eps, hc_eps, iters) = (1e-20f32, 1e-6f32, 20usize);

        let full = build_hc_mixes(
            &x,
            ne,
            1,
            QuantType::F32,
            &f32_le(&w),
            &scale,
            &base,
            eps,
            hc_eps,
            iters,
        )
        .expect("full");

        let col = hc_normed_col(&x, ne, 0, eps).expect("col");
        let mut row = vec![0.0f32; HC_MIX_DIM];
        matmul(
            QuantType::F32,
            &f32_le(&w),
            HC_MIX_DIM,
            hc_dim,
            &col,
            &mut row,
        )
        .expect("mm");
        let split = hc_mixes_from_row(&row, &scale, &base, hc_eps, iters).expect("split");

        assert_eq!(full.pre, split.pre);
        assert_eq!(full.post, split.post);
        assert_eq!(full.comb, split.comb);
    }

    #[test]
    fn normed_col_gathers_and_rejects_bad_t() {
        let ne = 3usize;
        let hc_dim = HC * ne;
        let x: Vec<f32> = (0..hc_dim).map(|i| i as f32).collect();
        // nt == 1, t == 0: the column is the whole row, rms-normed
        let col = hc_normed_col(&x, ne, 0, 1e-20).expect("col");
        assert_eq!(col.len(), hc_dim);
        let sum2: f64 = x.iter().map(|&v| (v * v) as f64).sum();
        let scale = 1.0f32 / ((sum2 / hc_dim as f64) as f32 + 1e-20).sqrt();
        for (i, &c) in col.iter().enumerate() {
            assert!((c - x[i] * scale).abs() < 1e-6, "elem {i}");
        }
        // t != 0 and wrong lengths are rejected (never a silent misread)
        assert!(hc_normed_col(&x, ne, 1, 1e-20).is_err());
        assert!(hc_normed_col(&x, ne + 1, 0, 1e-20).is_err());
    }
}
