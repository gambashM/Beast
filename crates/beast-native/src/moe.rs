//! Mixture-of-Experts FFN — exact port of the frozen oracle's `build_moe_ffn`
//! chain (beast-m5 @ 9083e4348, `src/llama-graph.cpp:2439-2858` +
//! `src/models/deepseek41.cpp:1190-1221`).
//!
//! deepseek41 MoE per sublayer (input = post-`ffn_norm` `cur`, output = `cur`):
//!   - router logits = F32 matmul(x, ffn_gate_inp)   (deepseek41.cpp:1190 +
//!     prec set_acc F32 deepseek41.cpp:207; weights are F32 → pure F32 dot)
//!   - probs   = sqrt(softplus(logits))              (llama-graph.cpp:2496-2499)
//!   - select  = top-6 of (probs + router_bias)      (llama-graph.cpp:2507-2511;
//!     router_bias_on_logits=false → bias on PROBS; deepseek41.cpp:1194-1205
//!     uses the no-bias overload → gate_inp_b=nullptr, :2477-2480 skipped)
//!   - weights = UNBIASED probs[sel]                 (llama-graph.cpp:2560-2563)
//!   - sum = Σ·1.0 + 1e-20 (HARDCODED deepseek41 branch, llama-graph.cpp:2586-2588);
//!     w /= sum (:2597); w *= 1.5 expert_weights_scale (:2602-2605)
//!   - per expert: gate/up mul_mat_id (separate path, :2660-2681 — deepseek41
//!     passes no gate_up_exps), swiglu_clamp(limit=swiglu_clamp_exp=10, :2689-2704),
//!     down mul_mat_id (:2781); NO expert biases, NO post_exp_norm, NO amax
//!     (llm_arch_mmid_down_bf16(deepseek41)=false, llama-arch.cpp:1662-1672)
//!   - weight applied AFTER down                    (llama-graph.cpp:2820-2822)
//!   - aggregation = sequential adds e0+e1+...+e5 in SELECTION-SLOT order
//!     (llama-graph.cpp:2836-2849 — F32 add order is load-bearing)
//!   - shared expert (shexp): build_ffn PAR (deepseek41.cpp:1213-1217) with
//!     swiglu_clamp_shexp=10 (llama-graph.cpp:2270-2274), NO weight scaling
//!   - y = moe_out + ffn_shexp                      (deepseek41.cpp:1220)
//!
//! norm_w condition: `hparams.expert_weights_norm && n_expert_used > 1`
//! (deepseek41.cpp:1207). For this model expert_weights_norm=true and
//! n_expert_used=6 > 1 → the 1e-20 normalize branch always runs;
//! `ops::moe::moe_select` hardcodes exactly that branch, so `MoeConfig::
//! expert_weights_norm = false` is REJECTED here rather than silently
//! computing different numbers.
//!
//! ============ SHAPE / STRIDE CONVENTIONS ============
//! All weight inputs are raw GGUF tensor DATA bytes (little-endian, no header),
//! ggml layout: dim0 fastest-varying (contiguous).
//!
//! - Router `ffn_gate_inp.weight` F32, ggml dims [n_embd, n_experts]
//!   (deepseek41.cpp:205) → treated as `n_experts` rows × `n_embd` cols,
//!   each row n_embd contiguous F32 (quant::matmul F32 convention).
//! - Router bias `exp_probs_b.bias` F32 [n_experts] (deepseek41.cpp:208).
//! - Routed experts, 3-D [in, out, n_experts] (deepseek41.cpp:212:
//!   {n_embd, n_ff_exp, n_expert}); dim2 (expert) is the OUTERMOST stride:
//!   expert e's matrix starts at byte e · out · (in / block_elems ·
//!   block_bytes), `out` rows × `in` cols, rows contiguous (one matmul row
//!   per output feature). Concretely (n_embd=5120, expert inter n_ff=2304):
//!   gate/up `ffn_{gate,up}_exps.weight` [5120, 2304, 384] → per-expert
//!   2304 rows × 5120 cols (5120 = 20·QK_K or 160·QK8_0 — always whole
//!   blocks for every census type); down `ffn_down_exps.weight` [2304, 5120,
//!   384] → per-expert 5120 rows × 2304 cols (2304 = 9·QK_K). Expert
//!   matmuls go through `crate::quant::matmul` so the oracle's ACTIVATION
//!   quantization (Q8_K for IQ*/Q*_K, Q8_0 for Q8_0 — D11) is reproduced,
//!   not avoided.
//! - Shared expert 2-D: gate/up `ffn_{gate,up}_shexp.weight` [n_embd, n_ff]
//!   → n_ff rows × n_embd cols; down `ffn_down_shexp.weight` [n_ff, n_embd]
//!   → n_embd rows × n_ff cols. Types per layer (census): Q8_0 L0-26,
//!   Q5_K L27-39. NO weight scaling on shared.
//!
//! ============ D5 EXPERT-MAJOR PREFILL CALL PATTERN ============
//! The 63 GB-RAM / 280 GiB-model constraint forbids expert residency: the
//! forward must stream each selected expert's 3 matrices from disk ONCE per
//! layer against its whole token group. Intended pattern (this module
//! supplies the pure compute; the forward owns the I/O):
//!
//! ```text
//! 1. sel[t] = route_group(all token activations)          // router per token
//! 2. groups = group_by_expert(&sel)                       // unique experts
//! 3. slot_out = zeros[n_tokens][k][n_embd]                // F32, per slot
//!    for (e, list) in groups:                             // stream e ONCE:
//!        gate = expert_matrix(gate_exps, gate_type, e, n_ff,  n_embd)
//!        up   = expert_matrix(up_exps,   up_type,   e, n_ff,  n_embd)
//!        down = expert_matrix(down_exps, down_type, e, n_embd, n_ff)
//!        for (t, slot) in list:
//!            out = slot_output(gate, up, down, x[t], sel[t].weights[slot])?
//!            slot_out[t][slot] = out
//! 4. per token t (SEQUENTIAL, slot order):
//!        moe = aggregate_slots(&slot_out[t])              // e0+e1+...+e5
//!        y   = moe + shared_expert_ffn(x[t], clamp_shexp) // no scaling
//! ```
//!
//! NUMERICAL NOTE: slot_out MUST be stored per (token, slot) and added in
//! slot order — accumulating into the token output as experts are streamed
//! would reorder the F32 adds vs llama-graph.cpp:2843-2849 and break
//! bit-reproducibility of the sequential chain.
//!
//! Parallelism: every function here is single-threaded scalar (deterministic);
//! the forward may parallelize across experts/tokens with `ops::threads`
//! because each slot_out[t][slot] cell is written by exactly one expert —
//! but the per-token aggregation (step 4) stays sequential.
//!
//! Uses `crate::quant::matmul` (reference pipeline, D11) + `crate::ops`
//! (act, moe, topk). See docs/research/n1-deepseek41-port-notes.md §4
//! (MoE chain) for citations. Zero unsafe; no new deps.

use crate::ops::act::swiglu_clamp_rows;
use crate::ops::moe::{moe_select, sqrt_softplus_inplace, MoeSelection};
use crate::quant::{
    dense_matmul, expert_matmul_q8k, expert_matmul_q8k_prequant, matmul, quantize_act_soa,
    MatmulError, QuantType,
};

/// N3-2 E2E per-projection dispatch (bit-exact vs `matmul` for every format):
/// routed-expert 6 formats -> Q8_K VNNI/VBMI `expert_matmul_q8k` (env
/// `BEAST_NATIVE_NO_Q8K_KERNEL` + double CPUID/Rust gate inside, scalar
/// fallback on any failure); Q5_K/Q8_0 (shared expert) -> Step-2
/// `dense_matmul`; F32/BF16 -> `matmul`. Routing/selection math untouched.
fn moe_gemv(
    qt: QuantType,
    w: &[u8],
    n_out: usize,
    n_in: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), MatmulError> {
    if beast_ffi::KernelFmt::from_quant_index(qt as i32).is_some() {
        expert_matmul_q8k(qt, w, n_out, n_in, x, y)
    } else {
        dense_matmul(qt, w, n_out, n_in, x, y)
    }
}

/// MoE-layer compute errors.
#[derive(Debug, thiserror::Error)]
pub enum MoeError {
    /// Shape/length invariant violated (weights bytes vs declared geometry).
    #[error("moe shape error: {0}")]
    Shape(String),
    /// Configuration the frozen oracle path does not support (fail loud).
    #[error("moe unsupported: {0}")]
    Unsupported(&'static str),
    /// Underlying quant matmul failure (bad activation/row length, type).
    #[error(transparent)]
    Quant(#[from] MatmulError),
    /// N2-2 Step 2: device-resident GEMV failure (CUDA path I/O error).
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Per-layer MoE constants for deepseek41 (all layers; hparams-driven in C++).
#[derive(Debug, Clone, Copy)]
pub struct MoeConfig {
    /// n_expert — routed experts per layer (384).
    pub n_experts: usize,
    /// n_expert_used — routed experts per token (6; deepseek41.cpp:1206).
    pub n_expert_used: usize,
    /// Expert intermediate size n_ff (2304; deepseek41.cpp:212 n_ff_exp).
    pub n_ff: usize,
    /// expert_weights_norm (metadata). Must be true for deepseek41: the
    /// 1e-20 normalize branch (llama-graph.cpp:2586-2588) is what
    /// `ops::moe::moe_select` implements; false is rejected.
    pub expert_weights_norm: bool,
    /// expert_weights_scale (metadata; 1.5).
    pub expert_weights_scale: f32,
    /// swiglu_clamp_exp[il] (metadata; 10) — routed experts (llama-graph.cpp:2689).
    pub swiglu_clamp_exp: f32,
    /// swiglu_clamp_shexp[il] (metadata; 10) — shared expert (llama-graph.cpp:2270).
    pub swiglu_clamp_shexp: f32,
}

impl MoeConfig {
    /// deepseek41 values from the task contract (census-verified metadata).
    pub const fn deepseek41() -> Self {
        Self {
            n_experts: 384,
            n_expert_used: 6,
            n_ff: 2304,
            expert_weights_norm: true,
            expert_weights_scale: 1.5,
            swiglu_clamp_exp: 10.0,
            swiglu_clamp_shexp: 10.0,
        }
    }
}

/// One layer's MoE weight bundle (raw GGUF tensor data bytes; see the
/// shape/stride conventions in the module header).
pub struct MoeWeights<'a> {
    /// `blk.{L}.ffn_gate_inp.weight` — F32 [n_embd, n_experts] (router).
    pub router_w: &'a [u8],
    /// `blk.{L}.exp_probs_b.bias` — F32 [n_experts] (selection bias only).
    pub router_bias: &'a [f32],
    /// `blk.{L}.ffn_gate_exps.weight` — [n_embd, n_ff, n_experts], quantized.
    pub gate_exp_type: QuantType,
    pub gate_exps: &'a [u8],
    /// `blk.{L}.ffn_up_exps.weight` — [n_embd, n_ff, n_experts], quantized.
    pub up_exp_type: QuantType,
    pub up_exps: &'a [u8],
    /// `blk.{L}.ffn_down_exps.weight` — [n_ff, n_embd, n_experts], quantized.
    pub down_exp_type: QuantType,
    pub down_exps: &'a [u8],
    /// `blk.{L}.ffn_gate_shexp.weight` — [n_embd, n_ff], quantized.
    pub gate_shexp_type: QuantType,
    pub gate_shexp: &'a [u8],
    /// `blk.{L}.ffn_up_shexp.weight` — [n_embd, n_ff], quantized.
    pub up_shexp_type: QuantType,
    pub up_shexp: &'a [u8],
    /// `blk.{L}.ffn_down_shexp.weight` — [n_ff, n_embd], quantized.
    pub down_shexp_type: QuantType,
    pub down_shexp: &'a [u8],
}

/// Rows implied by `bytes.len()` for a matrix with `n_cols` columns of type
/// `wt` (quant::matmul row convention). Validates whole-block columns.
fn quant_rows(bytes: &[u8], wt: QuantType, n_cols: usize) -> Result<usize, MoeError> {
    let be = wt.block_elems();
    if n_cols == 0 || !n_cols.is_multiple_of(be) {
        return Err(MoeError::Shape(format!(
            "n_cols {n_cols} not a multiple of {} block elems {be}",
            wt.name()
        )));
    }
    let row_bytes = n_cols / be * wt.block_bytes();
    if row_bytes == 0 || !bytes.len().is_multiple_of(row_bytes) {
        return Err(MoeError::Shape(format!(
            "weight bytes {} not a multiple of row_bytes {row_bytes}",
            bytes.len()
        )));
    }
    Ok(bytes.len() / row_bytes)
}

/// Byte slice of expert `e`'s [out, in] matrix inside a 3-D [in, out,
/// n_experts] tensor (dim2 = expert is the outermost stride,
/// deepseek41.cpp:212). `n_rows` = out (matmul rows), `n_cols` = in.
///
/// gate/up: n_rows = n_ff, n_cols = n_embd; down: n_rows = n_embd,
/// n_cols = n_ff. Offset = e · n_rows · (n_cols/block_elems·block_bytes).
pub fn expert_matrix(
    all: &[u8],
    wt: QuantType,
    expert: usize,
    n_rows: usize,
    n_cols: usize,
) -> Result<&[u8], MoeError> {
    let be = wt.block_elems();
    if n_cols == 0 || !n_cols.is_multiple_of(be) {
        return Err(MoeError::Shape(format!(
            "expert_matrix: n_cols {n_cols} not a multiple of {} block elems {be}",
            wt.name()
        )));
    }
    let row_bytes = n_cols / be * wt.block_bytes();
    let stride = n_rows
        .checked_mul(row_bytes)
        .ok_or_else(|| MoeError::Shape("expert stride overflow".into()))?;
    let start = expert
        .checked_mul(stride)
        .ok_or_else(|| MoeError::Shape("expert offset overflow".into()))?;
    let end = start
        .checked_add(stride)
        .ok_or_else(|| MoeError::Shape("expert end overflow".into()))?;
    if end > all.len() {
        return Err(MoeError::Shape(format!(
            "expert {expert}: need {end} bytes, tensor has {}",
            all.len()
        )));
    }
    Ok(&all[start..end])
}

/// Router logits = F32 matmul(x, ffn_gate_inp) for one token.
///
/// `router_w`: F32 tensor data [n_embd, n_experts] → n_experts rows ×
/// n_embd cols. Pure sequential F32 dots (oracle prec set_acc F32,
/// deepseek41.cpp:207; llama-graph.cpp:2471 build_lora_mm with F32 weights).
pub fn router_logits(x: &[f32], router_w: &[u8], n_experts: usize) -> Result<Vec<f32>, MoeError> {
    if quant_rows(router_w, QuantType::F32, x.len())? != n_experts {
        return Err(MoeError::Shape(format!(
            "router_w rows {} != n_experts {n_experts} (n_embd={})",
            router_w.len() / (x.len() * 4),
            x.len()
        )));
    }
    let mut logits = vec![0.0f32; n_experts];
    matmul(QuantType::F32, router_w, n_experts, x.len(), x, &mut logits)?;
    Ok(logits)
}

/// Router tail: probs = sqrt(softplus(logits)) → biased top-k selection +
/// normalized/scaled unbiased weights (llama-graph.cpp:2496-2605). Split out
/// of `route_token_router` so the N2-2 Step 2 GPU path can produce `logits`
/// with the resident-VRAM GEMV and reuse the EXACT selection math.
pub fn route_from_logits(
    mut probs: Vec<f32>,
    router_bias: &[f32],
    cfg: &MoeConfig,
) -> Result<MoeSelection, MoeError> {
    if !cfg.expert_weights_norm {
        // deepseek41.cpp:1207 evaluates true for this model; ops::moe::
        // moe_select hardcodes the deepseek41 1e-20 branch (llama-graph.cpp:
        // 2586-2588) and cannot express the unnormalized path. Fail loud.
        return Err(MoeError::Unsupported(
            "expert_weights_norm=false (ops::moe::moe_select implements the deepseek41 1e-20 branch only)",
        ));
    }
    if cfg.n_expert_used == 0 {
        return Err(MoeError::Shape(
            "n_expert_used must be > 0 (llama-graph.cpp:2829)".into(),
        ));
    }
    if router_bias.len() != cfg.n_experts {
        return Err(MoeError::Shape(format!(
            "router_bias len {} != n_experts {}",
            router_bias.len(),
            cfg.n_experts
        )));
    }
    sqrt_softplus_inplace(&mut probs);
    Ok(moe_select(
        &probs,
        router_bias,
        cfg.n_expert_used,
        cfg.expert_weights_scale,
    ))
}

/// Route one token: F32 router matmul → sqrt(softplus) probs → top-k
/// selection (biased) + normalized/scaled weights (unbiased).
///
/// Returns the selection in ACCUMULATION order (slot 0 first —
/// llama-graph.cpp:2836-2849 adds expert views in this order).
pub fn route_token(x: &[f32], w: &MoeWeights, cfg: &MoeConfig) -> Result<MoeSelection, MoeError> {
    route_token_router(x, w.router_w, w.router_bias, cfg)
}

/// Router-only routing (N2-0 sparse-read support): route one token from the
/// router weights + bias DIRECTLY, with NO expert tensors. `layer_ffn` routes
/// first, then reads only the selected experts' slabs. Identical math to
/// `route_token` (which delegates here): logits = build_lora_mm(ffn_gate_inp,
/// cur) (deepseek41.cpp:1190; gate_inp_b=nullptr -> no bias on logits,
/// llama-graph.cpp:2477-2480); probs = sqrt(softplus(logits)) (:2496-2499);
/// selection = probs + exp_probs_b (router_bias_on_logits=false); weights =
/// UNBIASED probs[sel] /(sum·1.0+1e-20) *w_scale.
pub fn route_token_router(
    x: &[f32],
    router_w: &[u8],
    router_bias: &[f32],
    cfg: &MoeConfig,
) -> Result<MoeSelection, MoeError> {
    let logits = router_logits(x, router_w, cfg.n_experts)?;
    route_from_logits(logits, router_bias, cfg)
}

/// Route a whole token group (prefill): one `route_token` per token, in
/// token order (deterministic; routing is per-token independent).
pub fn route_group(
    xs: &[&[f32]],
    w: &MoeWeights,
    cfg: &MoeConfig,
) -> Result<Vec<MoeSelection>, MoeError> {
    xs.iter().map(|&x| route_token(x, w, cfg)).collect()
}

/// Unique-expert work list for expert-major streaming: for each distinct
/// expert id (ascending), the (token, slot) pairs routed to it. Slot order
/// within an expert's list is token-ascending then slot-ascending.
///
/// NOTE: this only groups the COMPUTE; the per-slot outputs must still be
/// stored and aggregated in slot order (see module header, step 3-4).
pub fn group_by_expert(sels: &[MoeSelection]) -> Vec<(usize, Vec<(usize, usize)>)> {
    let mut map: std::collections::BTreeMap<usize, Vec<(usize, usize)>> =
        std::collections::BTreeMap::new();
    for (t, sel) in sels.iter().enumerate() {
        for (slot, &e) in sel.experts.iter().enumerate() {
            map.entry(e as usize).or_default().push((t, slot));
        }
    }
    map.into_iter().collect()
}

/// One expert's UNWEIGHTED FFN for one token:
///
/// ```text
/// gate = gate_w · x        (mul_mat_id, llama-graph.cpp:2662/2671)
/// up   = up_w · x
/// act  = swiglu_clamp(gate, up, clamp_limit)   (:2693, limit=10)
/// out  = down_w · act                          (:2781)
/// ```
///
/// No expert biases (up_exps_b/gate_exps_b/down_exps_b = nullptr for
/// deepseek41, llama-graph.cpp:2416-2437 overload) and no post_exp_norm
/// (:2805-2818 skipped — nullptr). Weighting is applied by the CALLER
/// (AFTER down, :2820-2822) — see `slot_output`.
///
/// Geometry (derived + validated, not assumed):
/// - `gate_w`/`up_w`: n_ff rows × n_embd cols (n_embd = x.len()).
/// - `down_w`: n_embd rows × n_ff cols; derived n_ff must match gate/up.
///
/// Each projection goes through `crate::quant::matmul`, reproducing the
/// oracle's activation quantization per the weight type (D11).
#[allow(clippy::too_many_arguments)] // weight-bundle fn: 3 (type, bytes) pairs + x + clamp
pub fn expert_ffn(
    gate_wt: QuantType,
    gate_w: &[u8],
    up_wt: QuantType,
    up_w: &[u8],
    down_wt: QuantType,
    down_w: &[u8],
    x: &[f32],
    clamp_limit: f32,
) -> Result<Vec<f32>, MoeError> {
    let n_embd = x.len();
    let n_ff = quant_rows(gate_w, gate_wt, n_embd)?;
    if quant_rows(up_w, up_wt, n_embd)? != n_ff {
        return Err(MoeError::Shape(
            "up rows != gate rows (n_ff mismatch)".into(),
        ));
    }
    if quant_rows(down_w, down_wt, n_ff)? != n_embd {
        return Err(MoeError::Shape(
            "down rows != n_embd or down cols != n_ff".into(),
        ));
    }
    // gate/up projections (llama-graph.cpp:2662 up, :2671 gate — separate
    // path; deepseek41 passes neither gate_up_exps nor biases). Both
    // consume the SAME activation x: quantize it once for the kernel
    // path and reuse the SoA triple; fall back to the plain dispatch
    // (which re-quantizes / falls to scalar) when the kernel is
    // unavailable or fails.
    let mut gate_out = vec![0.0f32; n_ff];
    let mut up_out = vec![0.0f32; n_ff];
    if beast_ffi::KernelFmt::from_quant_index(gate_wt as i32).is_some()
        && beast_ffi::KernelFmt::from_quant_index(up_wt as i32).is_some()
    {
        if let Ok(act) = quantize_act_soa(x) {
            if expert_matmul_q8k_prequant(gate_wt, gate_w, n_ff, n_embd, &act, &mut gate_out)
                .is_ok()
                && expert_matmul_q8k_prequant(up_wt, up_w, n_ff, n_embd, &act, &mut up_out).is_ok()
            {
                // both kernel paths landed — skip to swiglu
            } else {
                moe_gemv(gate_wt, gate_w, n_ff, n_embd, x, &mut gate_out)?;
                moe_gemv(up_wt, up_w, n_ff, n_embd, x, &mut up_out)?;
            }
        } else {
            moe_gemv(gate_wt, gate_w, n_ff, n_embd, x, &mut gate_out)?;
            moe_gemv(up_wt, up_w, n_ff, n_embd, x, &mut up_out)?;
        }
    } else {
        moe_gemv(gate_wt, gate_w, n_ff, n_embd, x, &mut gate_out)?;
        moe_gemv(up_wt, up_w, n_ff, n_embd, x, &mut up_out)?;
    }
    // swiglu_clamp(gate, up, limit) (llama-graph.cpp:2689-2704, DEEPSEEK41
    // branch :2692-2693); exact op form in ops::act::swiglu_clamp
    let mut act = vec![0.0f32; n_ff];
    swiglu_clamp_rows(&gate_out, &up_out, clamp_limit, &mut act);
    // down projection (llama-graph.cpp:2781)
    let mut out = vec![0.0f32; n_embd];
    moe_gemv(down_wt, down_w, n_embd, n_ff, &act, &mut out)?;
    Ok(out)
}

/// Pass 3F K_MIN: groups with `k < K_MIN` stay on the bit-exact TM=8 path
/// (zero tile-dequant overhead for small-k experts). Default 28 (crossover
/// bench 2026-12-29, IQ2_XXS 5120x2304, GEMM vs TM=8 via
/// BEAST_NATIVE_EXACT_PREFILL_MOE): k=8 4.6 vs 2.7, k=12 4.6 vs 4.5,
/// k=16 5.8 vs 5.7, k=24 8.5 vs 8.5, k=28 8.1 vs 8.6, k=32 8.8 vs 9.6
/// ms/call - GEMM only wins at k>=28); override with
/// `BEAST_NATIVE_MOE_KMIN`.
fn moe_kmin() -> usize {
    std::env::var("BEAST_NATIVE_MOE_KMIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(28)
        .max(1)
}

/// Pass 3F gate: relaxed-fold dequant-once GEMM only for chunked-prefill
/// groups (`m > 1`, `k >= K_MIN`) when the Pass 3C fast-prefill flag is on
/// (split-mode `replay2 --stage2-addr` sets it for the prefill loop only;
/// local cold gate / bisect / nt==1 decode never see it). Any failure
/// falls back to the bit-exact path. `BEAST_NATIVE_EXACT_PREFILL_MOE=1`
/// forces the bit-exact TM=8 kernel.
fn moe_gemm_enabled(xs_len: usize) -> bool {
    xs_len >= moe_kmin()
        && beast_ffi::cuda::fast_gemm_enabled()
        && std::env::var_os("BEAST_NATIVE_EXACT_PREFILL_MOE").is_none()
        && beast_ffi::have_avx512_gemm()
}

/// Row-chunked Pass 3F projection: dequant-once vertical AVX-512 FP32
/// GEMM per 256-row chunk (rayon over chunks). `xs` are raw FP32
/// activations (no Q8_K prequantization on this path). Err(()) on any
/// geometry/kernel failure -> caller falls back to the bit-exact path.
fn proj_gemm_group(
    w: &[u8],
    wt: QuantType,
    xs: &[&[f32]],
    n_in: usize,
    n_out: usize,
) -> Result<Vec<Vec<f32>>, ()> {
    let fmt = beast_ffi::KernelFmt::from_quant_index(wt as i32).ok_or(())?;
    if !n_out.is_multiple_of(32) || !n_in.is_multiple_of(256) || n_out == 0 {
        return Err(());
    }
    let rb = n_in / 256 * fmt.block_bytes();
    // ~8 balanced chunks, each a whole number of MR=32 tiles (256-row
    // chunks left gate at 9 chunks over 8 threads; 32-row chunks made
    // FFI/flat-copy overhead dominate).
    let per = ((n_out / 8).max(32)).next_multiple_of(32);
    let ranges: Vec<(usize, usize)> = (0..n_out)
        .step_by(per)
        .map(|s| (s, per.min(n_out - s)))
        .collect();
    let bufs: Vec<std::sync::Mutex<Vec<Vec<f32>>>> = ranges
        .iter()
        .map(|&(_, rn)| std::sync::Mutex::new(vec![vec![0.0f32; rn]; xs.len()]))
        .collect();
    use rayon::prelude::*;
    let failed = std::sync::atomic::AtomicBool::new(false);
    // BF16 measured slower than FP32 on Zen 4 (dpbf16 MAC rate ~= FP32
    // FMA rate + conversion overhead): opt-in only.
    let use_bf16 = std::env::var_os("BEAST_NATIVE_MOE_BF16").is_some()
        && beast_ffi::have_avx512_bf16()
        && std::env::var_os("BEAST_NATIVE_MOE_FP32").is_none();
    ranges.par_iter().enumerate().for_each(|(ci, &(rs, rn))| {
        let mut buf = bufs[ci].lock().unwrap();
        let wslab = &w[rs * rb..(rs + rn) * rb];
        let mut ys: Vec<&mut [f32]> = buf.iter_mut().map(|v| &mut v[..]).collect();
        let rc = if use_bf16 {
            beast_ffi::gemm_bf16(fmt, wslab, xs, &mut ys, rn, n_in)
                .or_else(|_| beast_ffi::gemm_dequant(fmt, wslab, xs, &mut ys, rn, n_in))
        } else {
            beast_ffi::gemm_dequant(fmt, wslab, xs, &mut ys, rn, n_in)
        };
        if rc.is_err() {
            failed.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(());
    }
    let mut outs = vec![vec![0.0f32; n_out]; xs.len()];
    for (buf, &(rs, _)) in bufs.into_iter().zip(ranges.iter()) {
        let buf = buf.into_inner().unwrap();
        for (ti, row) in buf.into_iter().enumerate() {
            outs[ti][rs..rs + row.len()].copy_from_slice(&row);
        }
    }
    Ok(outs)
}

/// Expand one activation row to its Q8_K-quantized VALUES (`qs[j] * d[blk]`,
/// the exact dequantized form of the production Q8_K activation). The
/// Pass 3F GEMM dots dequantized weights against these values, so it
/// reproduces the production m==1 integer dots to FMA-reorder only
/// (~1e-6). Feeding raw FP32 activations instead deviates by the full
/// Q8_K quantization error (up to ~8% rel on Q2_K FFN outputs) and flips
/// routers chaotically over 33 layers (live LAN verification, 2026-12-29).
fn quantize_act_values(x: &[f32]) -> Result<Vec<f32>, ()> {
    let (d, qs, _bsums) = crate::quant::quantize_act_soa(x).map_err(|_| ())?;
    if qs.len() != x.len() || d.is_empty() || !x.len().is_multiple_of(256) {
        return Err(());
    }
    let mut out = vec![0.0f32; x.len()];
    for (blk, &scale) in d.iter().enumerate() {
        for j in 0..256 {
            out[blk * 256 + j] = qs[blk * 256 + j] as f32 * scale;
        }
    }
    Ok(out)
}

/// Pass 3F whole-FFN group attempt: gate/up/down via `proj_gemm_group`,
/// swiglu_clamp between. Activations are Q8_K-quantized once (see
/// `quantize_act_values`) so the GEMM matches the m==1 path to FMA
/// reorder. Err(()) -> caller falls back to bit-exact.
#[allow(clippy::too_many_arguments)]
fn expert_ffn_group_gemm(
    gate_wt: QuantType,
    gate_w: &[u8],
    up_wt: QuantType,
    up_w: &[u8],
    down_wt: QuantType,
    down_w: &[u8],
    xs: &[&[f32]],
    n_embd: usize,
    n_ff: usize,
    clamp_limit: f32,
) -> Result<Vec<Vec<f32>>, ()> {
    let qxs: Vec<Vec<f32>> = xs
        .iter()
        .map(|x| quantize_act_values(x))
        .collect::<Result<_, _>>()?;
    let qrefs: Vec<&[f32]> = qxs.iter().map(|v| v.as_slice()).collect();
    let gate_outs = proj_gemm_group(gate_w, gate_wt, &qrefs, n_embd, n_ff)?;
    let up_outs = proj_gemm_group(up_w, up_wt, &qrefs, n_embd, n_ff)?;
    let mut acts2: Vec<Vec<f32>> = Vec::with_capacity(xs.len());
    for (g, u) in gate_outs.iter().zip(up_outs.iter()) {
        let mut act = vec![0.0f32; n_ff];
        swiglu_clamp_rows(g, u, clamp_limit, &mut act);
        acts2.push(act);
    }
    let qacts2: Vec<Vec<f32>> = acts2
        .iter()
        .map(|a| quantize_act_values(a))
        .collect::<Result<_, _>>()?;
    let qrefs2: Vec<&[f32]> = qacts2.iter().map(|v| v.as_slice()).collect();
    proj_gemm_group(down_w, down_wt, &qrefs2, n_ff, n_embd)
}

/// One expert's UNWEIGHTED FFN for a GROUP of tokens (all routed to the
/// same expert): gate/up/down weight rows are streamed ONCE per row-chunk
/// and dotted against every token's activation in that chunk (weight rows
/// stay hot in L2/L3 across tokens), instead of `M` separate full sweeps.
/// Each token's activation is Q8_K-prequantized once and shared by gate+up.
/// Bit-exact vs per-token `expert_ffn` on the kernel path (same per-row
/// kernel calls, same fold order); any kernel/shape failure falls back to
/// the per-token `expert_ffn` loop.
#[allow(clippy::too_many_arguments)] // weight-bundle fn: 3 (type, bytes) pairs + group + clamp
pub fn expert_ffn_group(
    gate_wt: QuantType,
    gate_w: &[u8],
    up_wt: QuantType,
    up_w: &[u8],
    down_wt: QuantType,
    down_w: &[u8],
    xs: &[&[f32]],
    clamp_limit: f32,
) -> Result<Vec<Vec<f32>>, MoeError> {
    if xs.is_empty() {
        return Ok(Vec::new());
    }
    let n_embd = xs[0].len();
    if !xs.iter().all(|x| x.len() == n_embd) {
        return Err(MoeError::Shape(
            "expert_ffn_group: token lengths differ".to_string(),
        ));
    }
    let n_ff = quant_rows(gate_w, gate_wt, n_embd)?;
    if quant_rows(up_w, up_wt, n_embd)? != n_ff || quant_rows(down_w, down_wt, n_ff)? != n_embd {
        return Err(MoeError::Shape(
            "expert_ffn_group: geometry mismatch".to_string(),
        ));
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build_global()
        .ok();
    let kernel_ok = |wt: QuantType| beast_ffi::KernelFmt::from_quant_index(wt as i32).is_some();
    // Pass 3F: relaxed-fold dequant-once GEMM for chunked-prefill groups.
    if moe_gemm_enabled(xs.len()) && kernel_ok(gate_wt) && kernel_ok(up_wt) && kernel_ok(down_wt) {
        if let Ok(outs) = expert_ffn_group_gemm(
            gate_wt,
            gate_w,
            up_wt,
            up_w,
            down_wt,
            down_w,
            xs,
            n_embd,
            n_ff,
            clamp_limit,
        ) {
            return Ok(outs);
        }
        // any kernel failure: fall through to the bit-exact path below
    }
    if !(kernel_ok(gate_wt) && kernel_ok(up_wt) && kernel_ok(down_wt)) {
        return xs
            .iter()
            .map(|x| {
                expert_ffn(
                    gate_wt,
                    gate_w,
                    up_wt,
                    up_w,
                    down_wt,
                    down_w,
                    x,
                    clamp_limit,
                )
            })
            .collect();
    }
    // Pre-quantize every token once for gate/up.
    let t_quant0 = std::time::Instant::now();
    let acts: Vec<crate::quant::ActSoa> = match xs
        .iter()
        .map(|x| crate::quant::quantize_act_soa(x))
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(a) => a,
        Err(_) => {
            return xs
                .iter()
                .map(|x| {
                    expert_ffn(
                        gate_wt,
                        gate_w,
                        up_wt,
                        up_w,
                        down_wt,
                        down_w,
                        x,
                        clamp_limit,
                    )
                })
                .collect();
        }
    };
    // Row-chunked projection: each chunk owns a per-token buffer
    // behind its own Mutex (rayon over chunk indices; tokens inside a
    // chunk sweep the same weight slab once).
    fn proj_group(
        w: &[u8],
        wt: QuantType,
        acts: &[crate::quant::ActSoa],
        n_in: usize,
        n_out: usize,
    ) -> Result<Vec<Vec<f32>>, ()> {
        let fmt = beast_ffi::KernelFmt::from_quant_index(wt as i32).ok_or(())?;
        let rb = n_in / 256 * fmt.block_bytes();
        let per = (n_out / 8).max(1);
        let ranges: Vec<(usize, usize)> = (0..n_out)
            .step_by(per)
            .map(|s| (s, per.min(n_out - s)))
            .collect();
        let bufs: Vec<std::sync::Mutex<Vec<Vec<f32>>>> = ranges
            .iter()
            .map(|&(_, rn)| std::sync::Mutex::new(vec![vec![0.0f32; rn]; acts.len()]))
            .collect();
        use rayon::prelude::*;
        let failed = std::sync::atomic::AtomicBool::new(false);
        // Kill-switch separation: BEAST_NATIVE_EXACT_PREFILL_MOE disables
        // ONLY the Pass 3F GEMM (see moe_gemm_enabled) and falls back to
        // this bit-exact TM=8 kernel. BEAST_NATIVE_NO_MOE_TILE alone
        // forces TM=1 (per-token gemv).
        let use_tile = acts.len() >= 2 && std::env::var_os("BEAST_NATIVE_NO_MOE_TILE").is_none();
        ranges.par_iter().enumerate().for_each(|(ci, &(rs, rn))| {
            let mut buf = bufs[ci].lock().unwrap();
            let wslab = &w[rs * rb..(rs + rn) * rb];
            let mut ti = 0usize;
            while ti < acts.len() {
                let take = if use_tile {
                    (acts.len() - ti).min(8)
                } else {
                    1
                };
                if take >= 2 {
                    let tile_acts: Vec<(Vec<f32>, Vec<i8>, Vec<i16>)> =
                        acts[ti..ti + take].to_vec();
                    let mut tile_outs: Vec<&mut [f32]> =
                        buf[ti..ti + take].iter_mut().map(|v| &mut v[..]).collect();
                    if beast_ffi::expert_gemv_q8k_multi(
                        fmt,
                        wslab,
                        &tile_acts,
                        &mut tile_outs,
                        rn,
                        n_in,
                    )
                    .is_err()
                    {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                } else {
                    let act = &acts[ti];
                    if beast_ffi::expert_gemv_q8k(fmt, wslab, &act.0, &act.1, &act.2, &mut buf[ti])
                        .is_err()
                    {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                ti += take;
            }
        });
        if failed.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(());
        }
        let mut outs = vec![vec![0.0f32; n_out]; acts.len()];
        for (buf, &(rs, _)) in bufs.into_iter().zip(ranges.iter()) {
            let buf = buf.into_inner().unwrap();
            for (ti, row) in buf.into_iter().enumerate() {
                outs[ti][rs..rs + row.len()].copy_from_slice(&row);
            }
        }
        Ok(outs)
    }

    let fallback = || -> Result<Vec<Vec<f32>>, MoeError> {
        xs.iter()
            .map(|x| {
                expert_ffn(
                    gate_wt,
                    gate_w,
                    up_wt,
                    up_w,
                    down_wt,
                    down_w,
                    x,
                    clamp_limit,
                )
            })
            .collect()
    };
    let quant_ns = t_quant0.elapsed().as_nanos() as u64;
    let t_gate = std::time::Instant::now();
    let gate_outs = proj_group(gate_w, gate_wt, &acts, n_embd, n_ff);
    let gate_ns = t_gate.elapsed().as_nanos() as u64;
    let t_up = std::time::Instant::now();
    let up_outs = proj_group(up_w, up_wt, &acts, n_embd, n_ff);
    let up_ns = t_up.elapsed().as_nanos() as u64;
    let (gate_outs, up_outs) = match (gate_outs, up_outs) {
        (Ok(g), Ok(u)) => (g, u),
        _ => return fallback(),
    };
    let t_swiglu = std::time::Instant::now();
    let mut acts2: Vec<Vec<f32>> = Vec::with_capacity(xs.len());
    for (g, u) in gate_outs.iter().zip(up_outs.iter()) {
        let mut act = vec![0.0f32; n_ff];
        swiglu_clamp_rows(g, u, clamp_limit, &mut act);
        acts2.push(act);
    }
    let swiglu_ns = t_swiglu.elapsed().as_nanos() as u64;
    let act_soas: Vec<crate::quant::ActSoa> = match acts2
        .iter()
        .map(|a| crate::quant::quantize_act_soa(a))
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(a) => a,
        Err(_) => return fallback(),
    };
    let t_down = std::time::Instant::now();
    let down_res = proj_group(down_w, down_wt, &act_soas, n_ff, n_embd);
    let down_ns = t_down.elapsed().as_nanos() as u64;
    if std::env::var_os("BEAST_NATIVE_MOE_PROFILE").is_some() {
        eprintln!(
            "moe-profile: fmt={:?} k={} n_in={n_embd} n_ff={n_ff} quant={:.1}us gate={:.1}us up={:.1}us swiglu={:.1}us down={:.1}us",
            gate_wt,
            xs.len(),
            quant_ns as f64 / 1e3,
            gate_ns as f64 / 1e3,
            up_ns as f64 / 1e3,
            swiglu_ns as f64 / 1e3,
            down_ns as f64 / 1e3,
        );
    }
    match down_res {
        Ok(outs) => Ok(outs),
        Err(()) => fallback(),
    }
}

/// One expert's WEIGHTED contribution to one token: `expert_ffn(...)`, then
/// elementwise `*= weight` — the weight is applied AFTER down
/// (llama-graph.cpp:2820-2822, `!weight_before_ffn` branch; weights tensor
/// broadcast over n_embd).
#[allow(clippy::too_many_arguments)] // weight-bundle fn: 3 (type, bytes) pairs + x + clamp + weight
pub fn slot_output(
    gate_wt: QuantType,
    gate_w: &[u8],
    up_wt: QuantType,
    up_w: &[u8],
    down_wt: QuantType,
    down_w: &[u8],
    x: &[f32],
    clamp_limit: f32,
    weight: f32,
) -> Result<Vec<f32>, MoeError> {
    let mut out = expert_ffn(
        gate_wt,
        gate_w,
        up_wt,
        up_w,
        down_wt,
        down_w,
        x,
        clamp_limit,
    )?;
    for v in out.iter_mut() {
        *v *= weight;
    }
    Ok(out)
}

/// Shared-expert FFN (shexp): same projections + swiglu_clamp, but limit =
/// `swiglu_clamp_shexp` (llama-graph.cpp:2270-2274, DEEPSEEK41 branch
/// :2273-2274) and NO weight scaling anywhere (deepseek41.cpp:1213-1217
/// passes no scale; build_ffn PAR = gate/up then down, :2250-2254/:2266+).
/// Weights are Q8_0 (L0-26) / Q5_K (L27-39) per the census.
#[allow(clippy::too_many_arguments)] // weight-bundle fn: 3 (type, bytes) pairs + x + clamp
pub fn shared_expert_ffn(
    gate_wt: QuantType,
    gate_w: &[u8],
    up_wt: QuantType,
    up_w: &[u8],
    down_wt: QuantType,
    down_w: &[u8],
    x: &[f32],
    clamp_limit_shexp: f32,
) -> Result<Vec<f32>, MoeError> {
    expert_ffn(
        gate_wt,
        gate_w,
        up_wt,
        up_w,
        down_wt,
        down_w,
        x,
        clamp_limit_shexp,
    )
}

/// N2-2 Step 2: shared-expert FFN against DEVICE-RESIDENT weights — the
/// exact `shared_expert_ffn` pipeline (gate/up projections → swiglu_clamp →
/// down projection, no scaling) with the three matmuls replaced by resident
/// GEMVs. The kernels reproduce `quant::matmul`'s activation quantization +
/// dot structure per format (Step-1 contract), so this differs from the CPU
/// path ONLY by the bounded f32-accumulation reorder — the same envelope G1
/// measures. Geometry is validated against the device tensors' own
/// (n_rows, n_cols), mirroring `expert_ffn`'s byte-geometry checks.
pub fn shared_expert_ffn_dev(
    gate: &beast_ffi::cuda::DeviceTensor,
    up: &beast_ffi::cuda::DeviceTensor,
    down: &beast_ffi::cuda::DeviceTensor,
    x: &[f32],
    clamp_limit_shexp: f32,
) -> Result<Vec<f32>, MoeError> {
    let n_embd = x.len();
    let n_ff = gate.n_rows();
    if n_ff == 0 || gate.n_cols() != n_embd || up.n_rows() != n_ff || up.n_cols() != n_embd {
        return Err(MoeError::Shape(format!(
            "shexp dev geometry: gate {}x{}, up {}x{}, x {n_embd}",
            gate.n_rows(),
            gate.n_cols(),
            up.n_rows(),
            up.n_cols()
        )));
    }
    if down.n_rows() != n_embd || down.n_cols() != n_ff {
        return Err(MoeError::Shape(format!(
            "shexp dev down geometry: {}x{}, need {n_embd}x{n_ff}",
            down.n_rows(),
            down.n_cols()
        )));
    }
    let mut gate_out = vec![0.0f32; n_ff];
    let mut up_out = vec![0.0f32; n_ff];
    crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || {
        gate.gemv(x, &mut gate_out)
    })?;
    crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || up.gemv(x, &mut up_out))?;
    let mut act = vec![0.0f32; n_ff];
    swiglu_clamp_rows(&gate_out, &up_out, clamp_limit_shexp, &mut act);
    let mut out = vec![0.0f32; n_embd];
    crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || down.gemv(&act, &mut out))?;
    Ok(out)
}

/// Batched shared-expert FFN for `nt > 1` tokens: gate/up run as ONE
/// DenseStream sub-block for all tokens (sub-batched to staging caps),
/// then host swiglu_clamp, then down likewise. Same math/order per
/// token as `shared_expert_ffn_dev` (each token's GEMV is independent);
/// only the H2D/D2H sync pattern changes. Falls back to per-token
/// `shared_expert_ffn_dev` if the stream run fails.
pub fn shared_expert_ffn_dev_batch(
    gate: &beast_ffi::cuda::DeviceTensor,
    up: &beast_ffi::cuda::DeviceTensor,
    down: &beast_ffi::cuda::DeviceTensor,
    xs: &[f32],
    nt: usize,
    n_embd: usize,
    clamp_limit_shexp: f32,
) -> Result<Vec<f32>, MoeError> {
    if nt == 1 {
        return shared_expert_ffn_dev(gate, up, down, &xs[..n_embd], clamp_limit_shexp);
    }
    let n_ff = gate.n_rows();
    if gate.n_cols() != n_embd
        || up.n_rows() != n_ff
        || up.n_cols() != n_embd
        || down.n_rows() != n_embd
        || down.n_cols() != n_ff
    {
        return Err(MoeError::Shape("shexp dev batch geometry mismatch".into()));
    }
    let run_batch = |w: &beast_ffi::cuda::DeviceTensor,
                     inputs: &[f32],
                     out: &mut [f32]|
     -> std::io::Result<()> {
        let n_cols = w.n_cols();
        let n_rows = w.n_rows();
        let per_run = (1_900_000usize / n_cols.max(1))
            .min(4_000_000usize / n_rows.max(1))
            .max(1);
        for base in (0..nt).step_by(per_run) {
            let count = per_run.min(nt - base);
            crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || {
                use beast_ffi::cuda::{with_dense_stream, Item};
                let items: Vec<Item> = (0..count)
                    .map(|i| Item {
                        w,
                        x: &inputs[(base + i) * n_cols..(base + i + 1) * n_cols],
                    })
                    .collect();
                let mut outs: Vec<&mut [f32]> = out[base * n_rows..(base + count) * n_rows]
                    .chunks_mut(n_rows)
                    .collect();
                with_dense_stream(|s| s.run(&items, &mut outs))
            })?;
        }
        Ok(())
    };
    let mut gate_out = vec![0.0f32; nt * n_ff];
    let mut up_out = vec![0.0f32; nt * n_ff];
    if run_batch(gate, xs, &mut gate_out).is_err() || run_batch(up, xs, &mut up_out).is_err() {
        let mut out = vec![0.0f32; nt * n_embd];
        for t in 0..nt {
            out[t * n_embd..(t + 1) * n_embd].copy_from_slice(&shared_expert_ffn_dev(
                gate,
                up,
                down,
                &xs[t * n_embd..(t + 1) * n_embd],
                clamp_limit_shexp,
            )?);
        }
        return Ok(out);
    }
    let mut act = vec![0.0f32; nt * n_ff];
    for t in 0..nt {
        swiglu_clamp_rows(
            &gate_out[t * n_ff..(t + 1) * n_ff],
            &up_out[t * n_ff..(t + 1) * n_ff],
            clamp_limit_shexp,
            &mut act[t * n_ff..(t + 1) * n_ff],
        );
    }
    let mut out = vec![0.0f32; nt * n_embd];
    run_batch(down, &act, &mut out).map_err(MoeError::Io)?;
    Ok(out)
}

/// Sequential expert aggregation: `((slot0 + slot1) + slot2) + ...` —
/// exactly the add chain of llama-graph.cpp:2843-2849 (moe_out starts as
/// view 0, then one ggml_add per slot, in slot order). The F32 addition
/// ORDER is load-bearing: do not reassociate, sort, or accumulate in
/// expert-streaming order.
pub fn aggregate_slots(slots: &[&[f32]]) -> Result<Vec<f32>, MoeError> {
    if slots.is_empty() {
        return Err(MoeError::Shape(
            "no expert slots (llama-graph.cpp:2829 asserts n_expert_used > 0)".into(),
        ));
    }
    let n = slots[0].len();
    if !slots.iter().all(|s| s.len() == n) {
        return Err(MoeError::Shape("slot lengths differ".into()));
    }
    let mut out = slots[0].to_vec(); // moe_out = cur_experts[0] (:2843)
    for s in &slots[1..] {
        for (o, &v) in out.iter_mut().zip(s.iter()) {
            *o += v; // moe_out = add(moe_out, cur_experts[i]) (:2845-2849)
        }
    }
    Ok(out)
}

/// Full MoE FFN for ONE token (decode path / numerical reference):
/// route → per-slot expert outputs (weight after down) → sequential
/// aggregation → shared expert → y = moe + shared.
///
/// `x` = post-`ffn_norm` activation [n_embd] (deepseek41.cpp:1187-1188);
/// the HC pre/post (deepseek41.cpp:1180/1223) belongs to the forward, not
/// this module. Returns y [n_embd] to be added to the residual by the
/// forward (deepseek41.cpp:1220-1223).
///
/// For PREFILL, use the expert-major streaming pattern in the module header
/// with `route_group` / `group_by_expert` / `expert_matrix` / `slot_output`
/// / `aggregate_slots` / `shared_expert_ffn` — numerically identical, but
/// streams each expert's matrices once.
pub fn moe_ffn_token(x: &[f32], w: &MoeWeights, cfg: &MoeConfig) -> Result<Vec<f32>, MoeError> {
    let n_embd = x.len();
    let sel = route_token(x, w, cfg)?;
    // per-slot expert outputs (weight applied AFTER down, :2820-2822);
    // stored per (token, slot) so aggregation stays in slot order
    let mut slot_out: Vec<Vec<f32>> = Vec::with_capacity(cfg.n_expert_used);
    for (slot, &e) in sel.experts.iter().enumerate() {
        let gate = expert_matrix(w.gate_exps, w.gate_exp_type, e as usize, cfg.n_ff, n_embd)?;
        let up = expert_matrix(w.up_exps, w.up_exp_type, e as usize, cfg.n_ff, n_embd)?;
        let down = expert_matrix(w.down_exps, w.down_exp_type, e as usize, n_embd, cfg.n_ff)?;
        slot_out.push(slot_output(
            w.gate_exp_type,
            gate,
            w.up_exp_type,
            up,
            w.down_exp_type,
            down,
            x,
            cfg.swiglu_clamp_exp,
            sel.weights[slot],
        )?);
    }
    // sequential e0+e1+...+e5 (:2836-2849)
    let moe_out = aggregate_slots(
        &slot_out
            .iter()
            .map(|v| v.as_slice())
            .collect::<Vec<&[f32]>>(),
    )?;
    // shared expert, NO weight scaling (deepseek41.cpp:1213-1217)
    let shexp = shared_expert_ffn(
        w.gate_shexp_type,
        w.gate_shexp,
        w.up_shexp_type,
        w.up_shexp,
        w.down_shexp_type,
        w.down_shexp,
        x,
        cfg.swiglu_clamp_shexp,
    )?;
    // y = moe_out + ffn_shexp (deepseek41.cpp:1220)
    let mut y = moe_out;
    for (o, &v) in y.iter_mut().zip(shexp.iter()) {
        *o += v;
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::act::swiglu_clamp;
    use crate::quant::matmul;

    // ---------------------------------------------------------- helpers

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect()
    }

    /// Deterministic pseudo-random f32 in [-1, 1) (LCG; no deps, stable
    /// across runs/platforms).
    fn prand(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x = ((*seed >> 40) as f32) / (1u32 << 24) as f32; // [0, 1)
        x * 2.0 - 1.0
    }

    fn rand_f32(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n).map(|_| prand(seed)).collect()
    }

    /// Hand-built Q8_0 block: d (fp16 bits) + 32 int8 quants (34 bytes).
    fn q80_block(d_bits: u16, qs: &[i8; 32]) -> [u8; 34] {
        let mut b = [0u8; 34];
        b[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for (i, &q) in qs.iter().enumerate() {
            b[2 + i] = q as u8;
        }
        b
    }

    /// Tiny synthetic layer: n_embd=64, n_ff=32, n_experts=8, k=2, all F32
    /// weights. Router [8, 64], experts [64, 32, 8], shared [64, 32]/[32, 64].
    struct Tiny {
        cfg: MoeConfig,
        router_w: Vec<u8>,
        router_bias: Vec<f32>,
        gate_exps: Vec<u8>, // [n_embd, n_ff, n_experts] = 8 experts × 32×64 F32
        up_exps: Vec<u8>,
        down_exps: Vec<u8>, // 8 experts × 64×32 F32
        gate_shexp: Vec<u8>,
        up_shexp: Vec<u8>,
        down_shexp: Vec<u8>,
    }

    fn tiny(seed: &mut u64) -> Tiny {
        let (n_embd, n_ff, n_exp) = (64usize, 32usize, 8usize);
        let mut gate_exps = Vec::new();
        let mut up_exps = Vec::new();
        let mut down_exps = Vec::new();
        // 3-D layout: expert-major contiguous, each expert [out rows × in cols]
        for _e in 0..n_exp {
            gate_exps.extend(f32_bytes(&rand_f32(n_ff * n_embd, seed)));
            up_exps.extend(f32_bytes(&rand_f32(n_ff * n_embd, seed)));
            down_exps.extend(f32_bytes(&rand_f32(n_embd * n_ff, seed)));
        }
        Tiny {
            cfg: MoeConfig {
                n_experts: n_exp,
                n_expert_used: 2,
                n_ff,
                ..MoeConfig::deepseek41()
            },
            router_w: f32_bytes(&rand_f32(n_exp * n_embd, seed)),
            router_bias: rand_f32(n_exp, seed),
            gate_exps,
            up_exps,
            down_exps,
            gate_shexp: f32_bytes(&rand_f32(n_ff * n_embd, seed)),
            up_shexp: f32_bytes(&rand_f32(n_ff * n_embd, seed)),
            down_shexp: f32_bytes(&rand_f32(n_embd * n_ff, seed)),
        }
    }

    fn weights(t: &Tiny) -> MoeWeights<'_> {
        MoeWeights {
            router_w: &t.router_w,
            router_bias: &t.router_bias,
            gate_exp_type: QuantType::F32,
            gate_exps: &t.gate_exps,
            up_exp_type: QuantType::F32,
            up_exps: &t.up_exps,
            down_exp_type: QuantType::F32,
            down_exps: &t.down_exps,
            gate_shexp_type: QuantType::F32,
            gate_shexp: &t.gate_shexp,
            up_shexp_type: QuantType::F32,
            up_shexp: &t.up_shexp,
            down_shexp_type: QuantType::F32,
            down_shexp: &t.down_shexp,
        }
    }

    // ---------------------------------------------------------- router

    #[test]
    fn router_logits_f32_exact() {
        // logits[r] = dot(W row r, x), sequential f32 — compare against a
        // hand loop in the same order (the F32 path must be pure F32).
        let n_embd = 512;
        let n_exp = 12;
        let mut seed = 42u64;
        let w = rand_f32(n_exp * n_embd, &mut seed);
        let x = rand_f32(n_embd, &mut seed);
        let logits = router_logits(&x, &f32_bytes(&w), n_exp).unwrap();
        for r in 0..n_exp {
            let mut s = 0.0f32;
            for c in 0..n_embd {
                s += w[r * n_embd + c] * x[c];
            }
            assert_eq!(logits[r], s, "row {r} not bit-exact sequential F32");
        }
    }

    #[test]
    fn router_rejects_wrong_shape() {
        let w = f32_bytes(&[0.0f32; 5 * 7]); // 5 rows
        assert!(router_logits(&[0.0f32; 7], &w, 6).is_err()); // claims 6
        assert!(router_logits(&[0.0f32; 7], &w, 5).is_ok());
    }

    #[test]
    fn route_gating_sqrt_softplus_and_unbiased_weights() {
        // probs = sqrt(softplus(logits)); bias flips selection; weights come
        // from UNBIASED probs (llama-graph.cpp:2507-2511, 2560-2563).
        let mut seed = 7u64;
        let t = tiny(&mut seed);
        let w = weights(&t);
        let x = rand_f32(64, &mut seed);
        let sel = route_token(&x, &w, &t.cfg).unwrap();
        // manual reference
        let logits = router_logits(&x, &t.router_w, t.cfg.n_experts).unwrap();
        let probs: Vec<f32> = logits
            .iter()
            .map(|&l| crate::ops::act::softplus(l).sqrt())
            .collect();
        let biased: Vec<f32> = probs
            .iter()
            .zip(&t.router_bias)
            .map(|(&p, &b)| p + b)
            .collect();
        // selection = top-2 of biased, deterministic tie-break
        let mut order: Vec<usize> = (0..biased.len()).collect();
        order.sort_by(|&a, &b| biased[b].total_cmp(&biased[a]).then(a.cmp(&b)));
        let expect_experts = vec![order[0] as u32, order[1] as u32];
        assert_eq!(sel.experts, expect_experts);
        // weights: unbiased probs, /(sum+1e-20), *1.5 — exact op order
        let s = probs[order[0]] + probs[order[1]];
        let d = s * 1.0 + 1e-20;
        let w0 = probs[order[0]] / d * 1.5;
        let w1 = probs[order[1]] / d * 1.5;
        assert_eq!(sel.weights[0], w0);
        assert_eq!(sel.weights[1], w1);
        // and the bias actually mattered somewhere OR not — either way the
        // unbiased-weight property holds: verify a biased expert is NOT
        // over-weighted (weights track probs, not probs+bias)
        assert!(sel.weights.iter().all(|&v| v.is_finite()));
    }

    #[test]
    fn route_norm_is_divide_then_scale_with_hardcoded_1e20() {
        // Pin the exact F32 expression: w = (p / (sum*1.0 + 1e-20)) * 1.5,
        // NOT (p * 1.5) / sum, NOT sum + eps where eps is a parameter.
        let probs = [0.3f32, 0.2, 0.5];
        let bias = [0.0f32; 3];
        let sel = crate::ops::moe::moe_select(&probs, &bias, 3, 1.5);
        // k=3 selects all; slot order = score desc -> experts [2, 0, 1]
        assert_eq!(sel.experts, vec![2, 0, 1]);
        let sum = 0.3 + 0.2 + 0.5;
        let d = sum * 1.0 + 1e-20; // llama-graph.cpp:2588
        for (i, &e) in sel.experts.iter().enumerate() {
            let expect = probs[e as usize] / d * 1.5; // :2597 then :2602-2605
            assert_eq!(sel.weights[i], expect, "weight {i}");
        }
        // 1e-20 is representable-no-op in F32 but the EXPRESSION and the
        // divide-then-scale ORDER are pinned here; a "cleanup" to
        // (p * 1.5) / sum or p / sum changes the bits for some inputs.
    }

    #[test]
    fn route_rejects_unsupported_norm_flag() {
        let mut seed = 7u64;
        let mut t = tiny(&mut seed);
        t.cfg.expert_weights_norm = false;
        let mut seed2 = 3u64;
        let x = rand_f32(64, &mut seed2);
        assert!(matches!(
            route_token(&x, &weights(&t), &t.cfg),
            Err(MoeError::Unsupported(_))
        ));
    }

    #[test]
    fn route_top6_on_384_experts() {
        // Synthetic 384-expert router: selection order must be
        // non-increasing in BIASED score (deterministic tie-break), exactly
        // 6 distinct experts, weights sum ≈ 1.5 (normalized × scale).
        let (n_embd, n_exp) = (512usize, 384usize);
        let mut seed = 1234u64;
        let router_w = f32_bytes(&rand_f32(n_exp * n_embd, &mut seed));
        let router_bias: Vec<f32> = rand_f32(n_exp, &mut seed);
        let x = rand_f32(n_embd, &mut seed);
        let cfg = MoeConfig::deepseek41();
        let w = MoeWeights {
            router_w: &router_w,
            router_bias: &router_bias,
            gate_exp_type: QuantType::F32,
            gate_exps: &[],
            up_exp_type: QuantType::F32,
            up_exps: &[],
            down_exp_type: QuantType::F32,
            down_exps: &[],
            gate_shexp_type: QuantType::F32,
            gate_shexp: &[],
            up_shexp_type: QuantType::F32,
            up_shexp: &[],
            down_shexp_type: QuantType::F32,
            down_shexp: &[],
        };
        let sel = route_token(&x, &w, &cfg).unwrap();
        assert_eq!(sel.experts.len(), 6);
        let mut uniq = sel.experts.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq.len(), 6, "top-k must select distinct experts");
        let logits = router_logits(&x, &router_w, n_exp).unwrap();
        let probs: Vec<f32> = logits
            .iter()
            .map(|&l| crate::ops::act::softplus(l).sqrt())
            .collect();
        let biased: Vec<f32> = probs
            .iter()
            .zip(&router_bias)
            .map(|(&p, &b)| p + b)
            .collect();
        for i in 1..6 {
            assert!(
                biased[sel.experts[i - 1] as usize] >= biased[sel.experts[i] as usize],
                "slot {} breaks biased-score descent",
                i
            );
        }
        let s: f32 = sel.weights.iter().sum();
        assert!((s - 1.5).abs() < 1e-5, "weights sum {s} != 1.5");
    }

    // ------------------------------------------------------ expert matrix

    #[test]
    fn expert_matrix_offsets_and_stride() {
        // 2 experts, F32, matrix [3 rows, 4 cols] → 48 B each, expert 1 at 48.
        let mut all = Vec::new();
        for e in 0u8..2 {
            for r in 0u32..3 {
                for c in 0u32..4 {
                    let v = e as f32 * 100.0 + r as f32 * 10.0 + c as f32;
                    all.extend(f32_bytes(&[v]));
                }
            }
        }
        let e0 = expert_matrix(&all, QuantType::F32, 0, 3, 4).unwrap();
        let e1 = expert_matrix(&all, QuantType::F32, 1, 3, 4).unwrap();
        assert_eq!(e0.len(), 48);
        assert_eq!(e1.len(), 48);
        let v00 = f32::from_le_bytes([e0[0], e0[1], e0[2], e0[3]]);
        let v10 = f32::from_le_bytes([e1[0], e1[1], e1[2], e1[3]]);
        assert_eq!(v00, 0.0);
        assert_eq!(v10, 100.0);
        // out-of-bounds expert errors
        assert!(expert_matrix(&all, QuantType::F32, 2, 3, 4).is_err());
        // non-whole-block columns error (Q8_0 needs n_cols % 32 == 0)
        assert!(expert_matrix(&all, QuantType::Q8_0, 0, 3, 4).is_err());
    }

    // ---------------------------------------------------------- expert ffn

    #[test]
    fn expert_ffn_group_matches_per_token() {
        // Q8_0 weights, 3 tokens: group path must equal per-token
        // expert_ffn exactly.
        let (n_embd, n_ff) = (64usize, 32usize);
        let mk = |seed: &mut u64, rows: usize, cols: usize| -> Vec<u8> {
            let nblk = cols / 32;
            let mut v = Vec::new();
            for _ in 0..rows * nblk {
                let qs: [i8; 32] = std::array::from_fn(|_| (prand(seed) * 8.0) as i8);
                v.extend(q80_block(0x3C00, &qs));
            }
            v
        };
        let mut seed = 99u64;
        let gate = mk(&mut seed, n_ff, n_embd);
        let up = mk(&mut seed, n_ff, n_embd);
        let down = mk(&mut seed, n_embd, n_ff);
        let xs: Vec<Vec<f32>> = (0..3).map(|_| rand_f32(n_embd, &mut seed)).collect();
        let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let grouped = expert_ffn_group(
            QuantType::Q8_0,
            &gate,
            QuantType::Q8_0,
            &up,
            QuantType::Q8_0,
            &down,
            &refs,
            10.0,
        )
        .unwrap();
        for (got, x) in grouped.iter().zip(xs.iter()) {
            let want = expert_ffn(
                QuantType::Q8_0,
                &gate,
                QuantType::Q8_0,
                &up,
                QuantType::Q8_0,
                &down,
                x,
                10.0,
            )
            .unwrap();
            assert_eq!(got, &want);
        }
    }

    #[test]
    #[ignore = "micro-bench: run with --ignored --nocapture"]
    fn bench_expert_ffn_group_iq2_xxs() {
        let _flag_guard = GEMM_FLAG_LOCK.lock().unwrap();
        // Pass 3F: exercise the dequant-once GEMM (k>=K_MIN); k=1 stays
        // on the bit-exact path by construction. Restore flag on exit.
        beast_ffi::cuda::set_fast_gemm_enabled(true);
        let (n_embd, n_ff) = (5120usize, 2304usize);
        let qt = QuantType::IQ2_XXS;
        let mut seed = 12345u64;
        let mut fill = |n: usize| -> Vec<u8> {
            let mut v = vec![0u8; n];
            for b in v.iter_mut() {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (seed >> 40) as u8;
            }
            for blk in v.chunks_exact_mut(qt.block_bytes()) {
                blk[0..2].copy_from_slice(&crate::quant::f32_to_fp16(0.5).to_le_bytes());
            }
            v
        };
        let gate = fill(n_ff * (n_embd / 256) * qt.block_bytes());
        let up = fill(n_ff * (n_embd / 256) * qt.block_bytes());
        let down = fill(n_embd * (n_ff / 256) * qt.block_bytes());
        for &k in &[1usize, 4, 8, 32] {
            let xs: Vec<Vec<f32>> = (0..k).map(|_| rand_f32(n_embd, &mut seed)).collect();
            let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
            // warm
            let _ = expert_ffn_group(qt, &gate, qt, &up, qt, &down, &refs, 10.0).unwrap();
            let t0 = std::time::Instant::now();
            let reps = if k == 1 { 20 } else { 5 };
            for _ in 0..reps {
                let _ = expert_ffn_group(qt, &gate, qt, &up, qt, &down, &refs, 10.0).unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            let gb = (gate.len() + up.len() + down.len()) as f64 / 1e9;
            eprintln!(
                "bench IQ2_XXS k={k} (K_MIN={}): {ms:.1} ms/call ({:.1} ms/tok, {:.1} GB/s weights)",
                moe_kmin(),
                ms / k as f64,
                gb * 1e3 / ms
            );
        }
        beast_ffi::cuda::set_fast_gemm_enabled(false);
    }

    #[test]
    #[ignore = "micro-bench: run with --ignored --nocapture"]
    fn bench_kmin_crossover_iq2_xxs() {
        // GEMM (K_MIN=8, fast flag on) vs bit-exact TM=8
        // (BEAST_NATIVE_EXACT_PREFILL_MOE=1 disables only Pass 3F).
        let _flag_guard = GEMM_FLAG_LOCK.lock().unwrap();
        beast_ffi::cuda::set_fast_gemm_enabled(true);
        let (n_embd, n_ff) = (5120usize, 2304usize);
        let qt = QuantType::IQ2_XXS;
        let mut seed = 12345u64;
        let mut fill = |n: usize| -> Vec<u8> {
            let mut v = vec![0u8; n];
            for b in v.iter_mut() {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (seed >> 40) as u8;
            }
            for blk in v.chunks_exact_mut(qt.block_bytes()) {
                blk[0..2].copy_from_slice(&crate::quant::f32_to_fp16(0.5).to_le_bytes());
            }
            v
        };
        let gate = fill(n_ff * (n_embd / 256) * qt.block_bytes());
        let up = fill(n_ff * (n_embd / 256) * qt.block_bytes());
        let down = fill(n_embd * (n_ff / 256) * qt.block_bytes());
        std::env::set_var("BEAST_NATIVE_MOE_KMIN", "8");
        for &k in &[8usize, 12, 16, 24, 28, 32] {
            let xs: Vec<Vec<f32>> = (0..k).map(|_| rand_f32(n_embd, &mut seed)).collect();
            let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
            for arm in ["GEMM", "TM8"] {
                if arm == "TM8" {
                    std::env::set_var("BEAST_NATIVE_EXACT_PREFILL_MOE", "1");
                } else {
                    std::env::remove_var("BEAST_NATIVE_EXACT_PREFILL_MOE");
                }
                let _ = expert_ffn_group(qt, &gate, qt, &up, qt, &down, &refs, 10.0).unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..5 {
                    let _ = expert_ffn_group(qt, &gate, qt, &up, qt, &down, &refs, 10.0).unwrap();
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
                eprintln!("crossover k={k} {arm}: {ms:.1} ms/call");
            }
        }
        std::env::remove_var("BEAST_NATIVE_MOE_KMIN");
        std::env::remove_var("BEAST_NATIVE_EXACT_PREFILL_MOE");
        beast_ffi::cuda::set_fast_gemm_enabled(false);
    }

    #[test]
    #[ignore = "micro-bench: run with --ignored --nocapture"]
    fn bench_kmin_sweep_iq2_xxs() {
        let _flag_guard = GEMM_FLAG_LOCK.lock().unwrap();
        beast_ffi::cuda::set_fast_gemm_enabled(true);
        let (n_embd, n_ff) = (5120usize, 2304usize);
        let qt = QuantType::IQ2_XXS;
        let mut seed = 12345u64;
        let mut fill = |n: usize| -> Vec<u8> {
            let mut v = vec![0u8; n];
            for b in v.iter_mut() {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (seed >> 40) as u8;
            }
            for blk in v.chunks_exact_mut(qt.block_bytes()) {
                blk[0..2].copy_from_slice(&crate::quant::f32_to_fp16(0.5).to_le_bytes());
            }
            v
        };
        let gate = fill(n_ff * (n_embd / 256) * qt.block_bytes());
        let up = fill(n_ff * (n_embd / 256) * qt.block_bytes());
        let down = fill(n_embd * (n_ff / 256) * qt.block_bytes());
        for &kmin in &[4usize, 6, 8] {
            std::env::set_var("BEAST_NATIVE_MOE_KMIN", kmin.to_string());
            for &k in &[4usize, 6, 8, 32] {
                let xs: Vec<Vec<f32>> = (0..k).map(|_| rand_f32(n_embd, &mut seed)).collect();
                let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
                let _ = expert_ffn_group(qt, &gate, qt, &up, qt, &down, &refs, 10.0).unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..5 {
                    let _ = expert_ffn_group(qt, &gate, qt, &up, qt, &down, &refs, 10.0).unwrap();
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
                eprintln!("kmin-sweep K_MIN={kmin} k={k}: {ms:.1} ms/call");
            }
        }
        std::env::remove_var("BEAST_NATIVE_MOE_KMIN");
        beast_ffi::cuda::set_fast_gemm_enabled(false);
    }

    /// Pass 3F GEMM vs production m==1 `expert_ffn`: all 6 kernel
    /// formats x k in {1,4,8,17,33} at production shape (5120 x 2304).
    /// The GEMM consumes Q8_K-quantized activation values, so it must
    /// match the m==1 path to FMA-reorder only: cos>=0.9999 /
    /// rel_l2<5e-3 / finite. k<K_MIN must stay bit-exact.
    #[test]
    fn expert_ffn_group_gemm_relaxed_accuracy() {
        let _flag_guard = GEMM_FLAG_LOCK.lock().unwrap();
        beast_ffi::cuda::set_fast_gemm_enabled(true);
        let result = std::panic::catch_unwind(|| {
            fn bound_scales(qt: QuantType, w: &mut [u8]) {
                let bb = qt.block_bytes();
                let d_bits = crate::quant::f32_to_fp16(0.01).to_le_bytes();
                let dmin_bits = crate::quant::f32_to_fp16(0.005).to_le_bytes();
                for blk in w.chunks_exact_mut(bb) {
                    if qt == QuantType::Q2_K {
                        blk[80..82].copy_from_slice(&d_bits);
                        blk[82..84].copy_from_slice(&dmin_bits);
                    } else {
                        blk[0..2].copy_from_slice(&d_bits);
                    }
                }
            }
            fn fill(seed: &mut u64, n: usize) -> Vec<u8> {
                (0..n)
                    .map(|_| {
                        *seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (*seed >> 40) as u8
                    })
                    .collect()
            }
            let (n_embd, n_ff) = (5120usize, 2304usize);
            for qt in [
                QuantType::IQ2_S,
                QuantType::IQ2_XXS,
                QuantType::IQ3_XXS,
                QuantType::IQ1_S,
                QuantType::IQ2_XS,
                QuantType::Q2_K,
            ] {
                for &k in &[1usize, 4, 8, 17, 33] {
                    let mut seed = 4242u64 + k as u64 * 100 + qt as u64;
                    let mut gate = fill(&mut seed, n_ff * (n_embd / 256) * qt.block_bytes());
                    let mut up = fill(&mut seed, n_ff * (n_embd / 256) * qt.block_bytes());
                    let mut down = fill(&mut seed, n_embd * (n_ff / 256) * qt.block_bytes());
                    bound_scales(qt, &mut gate);
                    bound_scales(qt, &mut up);
                    bound_scales(qt, &mut down);
                    let xs: Vec<Vec<f32>> = (0..k).map(|_| rand_f32(n_embd, &mut seed)).collect();
                    let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
                    let grouped =
                        expert_ffn_group(qt, &gate, qt, &up, qt, &down, &refs, 10.0).unwrap();
                    for (got, x) in grouped.iter().zip(xs.iter()) {
                        assert!(got.iter().all(|v| v.is_finite()), "{qt:?} k={k} non-finite");
                        if k < moe_kmin() {
                            let want = expert_ffn(qt, &gate, qt, &up, qt, &down, x, 10.0).unwrap();
                            assert_eq!(got, &want, "{qt:?} k={k} must be bit-exact");
                        } else {
                            // GEMM consumes Q8_K-quantized activation
                            // values, so it must match the production
                            // m==1 Q8_K path to FMA-reorder only.
                            let want = expert_ffn(qt, &gate, qt, &up, qt, &down, x, 10.0).unwrap();
                            let (mut dot, mut gn, mut wn) = (0.0f64, 0.0f64, 0.0f64);
                            let mut err = 0.0f64;
                            for (&a, &b) in got.iter().zip(want.iter()) {
                                dot += a as f64 * b as f64;
                                gn += (a as f64) * (a as f64);
                                wn += (b as f64) * (b as f64);
                                err += ((a - b) as f64).powi(2);
                            }
                            let cos = dot / (gn.sqrt() * wn.sqrt()).max(1e-30);
                            let rel = err.sqrt() / wn.sqrt().max(1e-30);
                            assert!(cos >= 0.9999, "{qt:?} k={k} cos {cos} < 0.9999");
                            assert!(rel < 5e-3, "{qt:?} k={k} rel_l2 {rel} >= 5e-3");
                        }
                    }
                }
            }
        });
        beast_ffi::cuda::set_fast_gemm_enabled(false);
        result.unwrap();
    }

    /// Serializes tests that toggle the process-wide fast-prefill flag.
    static GEMM_FLAG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn expert_ffn_group_all_formats_bit_exact() {
        let _flag_guard = GEMM_FLAG_LOCK.lock().unwrap();
        // TM=4 tiled multi-token path vs per-token expert_ffn, all six
        // kernel formats, k = 2, 3, 4, 8, 17 (tile + remainder paths).
        fn bound_scales(qt: QuantType, w: &mut [u8]) {
            let bb = qt.block_bytes();
            let d_bits = crate::quant::f32_to_fp16(0.5).to_le_bytes();
            let dmin_bits = crate::quant::f32_to_fp16(0.25).to_le_bytes();
            for blk in w.chunks_exact_mut(bb) {
                if qt == QuantType::Q2_K {
                    blk[80..82].copy_from_slice(&d_bits);
                    blk[82..84].copy_from_slice(&dmin_bits);
                } else {
                    blk[0..2].copy_from_slice(&d_bits);
                }
            }
        }
        fn fill(seed: &mut u64, n: usize) -> Vec<u8> {
            (0..n)
                .map(|_| {
                    *seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (*seed >> 40) as u8
                })
                .collect()
        }
        let (n_embd, n_ff) = (512usize, 256usize);
        for qt in [
            QuantType::IQ2_S,
            QuantType::IQ2_XXS,
            QuantType::IQ3_XXS,
            QuantType::IQ1_S,
            QuantType::IQ2_XS,
            QuantType::Q2_K,
        ] {
            for &k in &[1usize, 2, 4, 8, 17, 33] {
                let mut seed = 4242u64 + k as u64 * 100 + qt as u64;
                let mut gate = fill(&mut seed, n_ff * (n_embd / 256) * qt.block_bytes());
                let mut up = fill(&mut seed, n_ff * (n_embd / 256) * qt.block_bytes());
                let mut down = fill(&mut seed, n_embd * (n_ff / 256) * qt.block_bytes());
                bound_scales(qt, &mut gate);
                bound_scales(qt, &mut up);
                bound_scales(qt, &mut down);
                let xs: Vec<Vec<f32>> = (0..k).map(|_| rand_f32(n_embd, &mut seed)).collect();
                let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
                let grouped = expert_ffn_group(qt, &gate, qt, &up, qt, &down, &refs, 10.0).unwrap();
                for (got, x) in grouped.iter().zip(xs.iter()) {
                    let want = expert_ffn(qt, &gate, qt, &up, qt, &down, x, 10.0).unwrap();
                    assert_eq!(got, &want, "{qt:?} k={k}");
                }
            }
        }
    }

    #[test]
    fn expert_ffn_f32_matches_manual_reference() {
        // n_embd=64, n_ff=32, F32 weights; reference = naive sequential loops.
        let mut seed = 5u64;
        let (n_embd, n_ff) = (64usize, 32usize);
        let gate = rand_f32(n_ff * n_embd, &mut seed);
        let up = rand_f32(n_ff * n_embd, &mut seed);
        let down = rand_f32(n_embd * n_ff, &mut seed);
        let x = rand_f32(n_embd, &mut seed);
        let out = expert_ffn(
            QuantType::F32,
            &f32_bytes(&gate),
            QuantType::F32,
            &f32_bytes(&up),
            QuantType::F32,
            &f32_bytes(&down),
            &x,
            10.0,
        )
        .unwrap();
        // manual: gate/up dots -> swiglu_clamp (formula re-derived, not
        // reused) -> down dot
        let mut act = vec![0.0f32; n_ff];
        for r in 0..n_ff {
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for c in 0..n_embd {
                g += gate[r * n_embd + c] * x[c];
                u += up[r * n_embd + c] * x[c];
            }
            let limit = 10.0f32;
            let gg = g.min(limit);
            let uu = u.clamp(-limit, limit);
            act[r] = gg / (1.0 + (-gg).exp()) * uu;
        }
        for r in 0..n_embd {
            let mut s = 0.0f32;
            for c in 0..n_ff {
                s += down[r * n_ff + c] * act[c];
            }
            assert!((out[r] - s).abs() < 1e-4, "out[{r}] {} vs {s}", out[r]);
        }
    }

    #[test]
    fn expert_ffn_swiglu_clamp_limit_10() {
        // Identity-ish construction, n_embd = n_ff = 256, F32:
        // gate = I → gate_out = x; up = -I → up_out = -x; down = I → out = act.
        // x = +100 → gate clamps to 10; up_out = -100 clamps to -10.
        let n = 256usize;
        let ident: Vec<f32> = (0..n * n)
            .map(|i| if i / n == i % n { 1.0 } else { 0.0 })
            .collect();
        let neg_ident: Vec<f32> = ident.iter().map(|&v| -v).collect();
        let x = vec![100.0f32; n];
        let out = expert_ffn(
            QuantType::F32,
            &f32_bytes(&ident),
            QuantType::F32,
            &f32_bytes(&neg_ident),
            QuantType::F32,
            &f32_bytes(&ident),
            &x,
            10.0,
        )
        .unwrap();
        let expect = 10.0 / (1.0 + (-10.0f32).exp()) * -10.0; // explicit form
        for (i, &v) in out.iter().enumerate() {
            assert!((v - expect).abs() < 1e-6, "row {i}: {v} vs {expect}");
        }
        // sanity: the limit actually binds (unclamped value would differ)
        let unclamped = swiglu_clamp(100.0, -100.0, 1e9);
        assert!((unclamped - expect).abs() > 1.0);
    }

    #[test]
    fn expert_ffn_q80_plumbing_and_orientation() {
        // Q8_0 weights, NON-SQUARE (n_embd=64, n_ff=32) so a transposed
        // gate/up or down orientation would fail length validation.
        // Hand-built blocks (d = 1.0 fp16 = 0x3C00) with small integer
        // quants; compared bit-exactly against the same composition through
        // crate::quant::matmul (the dots themselves are tested in matmul.rs).
        let (n_embd, n_ff) = (64usize, 32usize);
        let mk = |seed: &mut u64, rows: usize, cols: usize| -> Vec<u8> {
            let nblk = cols / 32;
            let mut v = Vec::new();
            for _r in 0..rows {
                for _b in 0..nblk {
                    let qs: [i8; 32] = std::array::from_fn(|_| (prand(seed) * 8.0) as i8);
                    v.extend(q80_block(0x3C00, &qs));
                }
            }
            v
        };
        let mut seed = 11u64;
        let gate = mk(&mut seed, n_ff, n_embd);
        let up = mk(&mut seed, n_ff, n_embd);
        let down = mk(&mut seed, n_embd, n_ff);
        let x = rand_f32(n_embd, &mut seed);
        let out = expert_ffn(
            QuantType::Q8_0,
            &gate,
            QuantType::Q8_0,
            &up,
            QuantType::Q8_0,
            &down,
            &x,
            10.0,
        )
        .unwrap();
        // reference composition via quant::matmul directly
        let mut g = vec![0.0f32; n_ff];
        let mut u = vec![0.0f32; n_ff];
        matmul(QuantType::Q8_0, &gate, n_ff, n_embd, &x, &mut g).unwrap();
        matmul(QuantType::Q8_0, &up, n_ff, n_embd, &x, &mut u).unwrap();
        let act: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(&a, &b)| swiglu_clamp(a, b, 10.0))
            .collect();
        let mut d = vec![0.0f32; n_embd];
        matmul(QuantType::Q8_0, &down, n_embd, n_ff, &act, &mut d).unwrap();
        assert_eq!(out, d, "expert_ffn must equal the direct composition");
    }

    #[test]
    fn expert_ffn_rejects_shape_mismatch() {
        let mut seed = 3u64;
        let (n_embd, n_ff) = (64usize, 32usize);
        let gate = f32_bytes(&rand_f32(n_ff * n_embd, &mut seed));
        let up_wrong = f32_bytes(&rand_f32((n_ff - 1) * n_embd, &mut seed));
        let down = f32_bytes(&rand_f32(n_embd * n_ff, &mut seed));
        let x = rand_f32(n_embd, &mut seed);
        assert!(expert_ffn(
            QuantType::F32,
            &gate,
            QuantType::F32,
            &up_wrong,
            QuantType::F32,
            &down,
            &x,
            10.0
        )
        .is_err());
    }

    #[test]
    fn weight_applied_after_down() {
        // slot_output == expert_ffn then *= w (elementwise, AFTER down —
        // llama-graph.cpp:2820-2822). Bit-exact against the same composition.
        let mut seed = 21u64;
        let (n_embd, n_ff) = (64usize, 32usize);
        let gate = rand_f32(n_ff * n_embd, &mut seed);
        let up = rand_f32(n_ff * n_embd, &mut seed);
        let down = rand_f32(n_embd * n_ff, &mut seed);
        let x = rand_f32(n_embd, &mut seed);
        let wgt = 0.37f32;
        let out = slot_output(
            QuantType::F32,
            &f32_bytes(&gate),
            QuantType::F32,
            &f32_bytes(&up),
            QuantType::F32,
            &f32_bytes(&down),
            &x,
            10.0,
            wgt,
        )
        .unwrap();
        let plain = expert_ffn(
            QuantType::F32,
            &f32_bytes(&gate),
            QuantType::F32,
            &f32_bytes(&up),
            QuantType::F32,
            &f32_bytes(&down),
            &x,
            10.0,
        )
        .unwrap();
        let expect: Vec<f32> = plain.iter().map(|&v| v * wgt).collect();
        assert_eq!(out, expect);
    }

    // ---------------------------------------------------------- aggregation

    #[test]
    fn aggregate_slots_is_sequential_left_fold() {
        // ((s0 + s1) + s2) bit-exactly, per llama-graph.cpp:2843-2849.
        let s0 = [1.0f32, 2.5, -3.0];
        let s1 = [0.5f32, -1.25, 4.0];
        let s2 = [10.0f32, 0.125, -0.5];
        let out = aggregate_slots(&[&s0, &s1, &s2]).unwrap();
        let expect = [
            (s0[0] + s1[0]) + s2[0],
            (s0[1] + s1[1]) + s2[1],
            (s0[2] + s1[2]) + s2[2],
        ];
        assert_eq!(out, expect);
        let empty: Vec<&[f32]> = Vec::new();
        assert!(aggregate_slots(&empty).is_err());
        assert!(aggregate_slots(&[&s0, &[1.0f32; 2][..]]).is_err());
    }

    #[test]
    fn aggregation_order_is_numerically_load_bearing() {
        // Demonstrate F32 non-associativity so nobody "optimizes" the
        // sequential chain: with u = 2^-23 (ulp of 1.0) and v = 0.7·u,
        //   (1 + v) + v  == 1 + 2u      (each add rounds 0.7 ulp up to 1)
        //   1  + (v + v) == 1 + 1u      (2v = 1.4 ulp rounds DOWN to 1)
        let u = f32::from_bits(0x3400_0000); // 2^-23
        let v = 0.7f32 * u;
        let slots = [1.0f32, v, v];
        let seq = aggregate_slots(&[&[slots[0]], &[slots[1]], &[slots[2]]]).unwrap();
        let left_fold = (slots[0] + slots[1]) + slots[2];
        let regrouped = slots[0] + (slots[1] + slots[2]);
        assert_eq!(seq[0], left_fold);
        assert_ne!(seq[0], regrouped, "order must be observable in F32");
    }

    // ---------------------------------------------------------- shared + y

    #[test]
    fn shared_expert_has_no_scaling_and_y_is_moe_plus_shared() {
        let mut seed = 77u64;
        let t = tiny(&mut seed);
        let w = weights(&t);
        let x = rand_f32(64, &mut seed);
        // shared == plain expert_ffn with the shexp limit, no *1.5 anywhere
        let sh = shared_expert_ffn(
            QuantType::F32,
            &t.gate_shexp,
            QuantType::F32,
            &t.up_shexp,
            QuantType::F32,
            &t.down_shexp,
            &x,
            t.cfg.swiglu_clamp_shexp,
        )
        .unwrap();
        let sh2 = expert_ffn(
            QuantType::F32,
            &t.gate_shexp,
            QuantType::F32,
            &t.up_shexp,
            QuantType::F32,
            &t.down_shexp,
            &x,
            10.0,
        )
        .unwrap();
        assert_eq!(sh, sh2);

        // full token path vs manual composition
        let y = moe_ffn_token(&x, &w, &t.cfg).unwrap();
        let sel = route_token(&x, &w, &t.cfg).unwrap();
        let mut slot_out = Vec::new();
        for (slot, &e) in sel.experts.iter().enumerate() {
            let g =
                expert_matrix(&t.gate_exps, QuantType::F32, e as usize, t.cfg.n_ff, 64).unwrap();
            let u = expert_matrix(&t.up_exps, QuantType::F32, e as usize, t.cfg.n_ff, 64).unwrap();
            let d =
                expert_matrix(&t.down_exps, QuantType::F32, e as usize, 64, t.cfg.n_ff).unwrap();
            slot_out.push(
                slot_output(
                    QuantType::F32,
                    g,
                    QuantType::F32,
                    u,
                    QuantType::F32,
                    d,
                    &x,
                    10.0,
                    sel.weights[slot],
                )
                .unwrap(),
            );
        }
        let refs: Vec<&[f32]> = slot_out.iter().map(|v| v.as_slice()).collect();
        let moe = aggregate_slots(&refs).unwrap();
        let expect: Vec<f32> = moe.iter().zip(&sh).map(|(&a, &b)| a + b).collect();
        assert_eq!(y, expect, "y = moe + shared must be bit-exact");
    }

    #[test]
    #[allow(clippy::needless_range_loop, clippy::useless_vec)] // naive reference matmuls verify expert_ffn/slot_output byte-for-byte
    fn moe_ffn_token_end_to_end_small() {
        // Independent naive reference for the whole token path (F32 weights):
        // manual router dots, manual selection by sort, manual expert loops.
        let mut seed = 4242u64;
        let t = tiny(&mut seed);
        let w = weights(&t);
        let x = rand_f32(64, &mut seed);
        let y = moe_ffn_token(&x, &w, &t.cfg).unwrap();

        // manual router
        let n_exp = t.cfg.n_experts;
        let mut probs = vec![0.0f32; n_exp];
        for r in 0..n_exp {
            let mut s = 0.0f32;
            for c in 0..64 {
                s += f32::from_le_bytes([
                    t.router_w[(r * 64 + c) * 4],
                    t.router_w[(r * 64 + c) * 4 + 1],
                    t.router_w[(r * 64 + c) * 4 + 2],
                    t.router_w[(r * 64 + c) * 4 + 3],
                ]) * x[c];
            }
            probs[r] = crate::ops::act::softplus(s).sqrt();
        }
        // manual top-2 by biased score
        let mut order: Vec<usize> = (0..n_exp).collect();
        order.sort_by(|&a, &b| {
            (probs[a] + t.router_bias[a])
                .total_cmp(&(probs[b] + t.router_bias[b]))
                .reverse()
                .then(a.cmp(&b))
        });
        let sel_ids = [order[0], order[1]];
        let sum = probs[sel_ids[0]] + probs[sel_ids[1]];
        let d = sum * 1.0 + 1e-20;
        let ws = [probs[sel_ids[0]] / d * 1.5, probs[sel_ids[1]] / d * 1.5];

        let mut y_ref = vec![0.0f32; 64];
        for (slot, &e) in sel_ids.iter().enumerate() {
            let g = &t.gate_exps[e * 32 * 64 * 4..(e + 1) * 32 * 64 * 4];
            let u = &t.up_exps[e * 32 * 64 * 4..(e + 1) * 32 * 64 * 4];
            let dn = &t.down_exps[e * 64 * 32 * 4..(e + 1) * 64 * 32 * 4];
            let mut act = vec![0.0f32; 32];
            #[allow(clippy::needless_range_loop)] // naive reference matmul: 2-D index math
            for r in 0..32 {
                let mut gv = 0.0f32;
                let mut uv = 0.0f32;
                for c in 0..64 {
                    let gb = (r * 64 + c) * 4;
                    gv += f32::from_le_bytes([g[gb], g[gb + 1], g[gb + 2], g[gb + 3]]) * x[c];
                    uv += f32::from_le_bytes([u[gb], u[gb + 1], u[gb + 2], u[gb + 3]]) * x[c];
                }
                act[r] = swiglu_clamp(gv, uv, 10.0);
            }
            for r in 0..64 {
                let mut s = 0.0f32;
                for c in 0..32 {
                    let db = (r * 32 + c) * 4;
                    s += f32::from_le_bytes([dn[db], dn[db + 1], dn[db + 2], dn[db + 3]]) * act[c];
                }
                y_ref[r] += s * ws[slot]; // sequential slot add (slot 0, then 1)
            }
        }
        // shared
        for r in 0..64 {
            let mut act = vec![0.0f32; 32];
            for rr in 0..32 {
                let mut gv = 0.0f32;
                let mut uv = 0.0f32;
                for c in 0..64 {
                    let gb = (rr * 64 + c) * 4;
                    gv += f32::from_le_bytes([
                        t.gate_shexp[gb],
                        t.gate_shexp[gb + 1],
                        t.gate_shexp[gb + 2],
                        t.gate_shexp[gb + 3],
                    ]) * x[c];
                    uv += f32::from_le_bytes([
                        t.up_shexp[gb],
                        t.up_shexp[gb + 1],
                        t.up_shexp[gb + 2],
                        t.up_shexp[gb + 3],
                    ]) * x[c];
                }
                act[rr] = swiglu_clamp(gv, uv, 10.0);
            }
            let mut s = 0.0f32;
            for c in 0..32 {
                let db = (r * 32 + c) * 4;
                s += f32::from_le_bytes([
                    t.down_shexp[db],
                    t.down_shexp[db + 1],
                    t.down_shexp[db + 2],
                    t.down_shexp[db + 3],
                ]) * act[c];
            }
            y_ref[r] += s; // y = moe + shared (deepseek41.cpp:1220)
        }
        for r in 0..64 {
            assert!(
                (y[r] - y_ref[r]).abs() < 1e-4,
                "row {r}: {} vs {}",
                y[r],
                y_ref[r]
            );
        }
    }

    #[test]
    fn group_by_expert_collects_slots() {
        let sel = |ids: &[u32]| MoeSelection {
            experts: ids.to_vec(),
            weights: vec![0.0; ids.len()],
        };
        let sels = vec![sel(&[3, 1]), sel(&[3, 0])];
        let g = group_by_expert(&sels);
        assert_eq!(
            g,
            vec![
                (0, vec![(1, 1)]),
                (1, vec![(0, 1)]),
                (3, vec![(0, 0), (1, 0)])
            ]
        );
    }
}
