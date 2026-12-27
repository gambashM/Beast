//! Stage-2 end-to-end forward: `start_layer..end_layer` → `output_norm`
//! → `output.weight` → exact SRAM Top-K, on the M4 Pro GPU.
//!
//! Op order per layer (engine.rs `run_forward_at_inner`, deepseek41.cpp):
//! attn HC mixes → hc_pre(pre_prev) → attn_norm → attention (Q LoRA,
//! RoPE'd Q/K, window KV append, softmax-with-sinks, inverse RoPE,
//! wo_a/wo_b) → hc_post(attn mix) → FFN HC mixes → hc_pre(attn pre!)
//! → ffn_norm → router + shared + routed MoE → hc_post(ffn mix).
//! Final head: hc_pre(last FFN pre) → output_norm → output.weight.
//!
//! HCA support (Part 3): real L33–39 are compress-ratio-1 layers whose
//! attention reads layer-20 compressed KV rows and indexer top-k
//! selections. The transport carries one comp row per token (plus the
//! layer-32 `topk32` and layer-20 candidate-block list); the runner
//! appends rows into an HCA cache reset at `pos == 0`, L33–35 attend
//! with `topk32`, the indexer layer computes its own top-k from the
//! comp indexer tail, and later layers reuse it. The window path
//! (`hca: false`) is retained for the Part-2 synthetic model. Routed
//! experts load as IQ2_S/IQ3_XXS 3-D tensors (per-expert slices) and run
//! through the IQ GEMM kernels. RoPE in both paths uses the plain cache
//! (the real compressed regime is a documented deviation in NOTES).

use crate::arena::Arena;
use crate::context::{f32_bytes, Batch, MetalContext};
use crate::error::MetalError;
use crate::fp16::f32_to_fp16;
use crate::gguf_stage2::LoadedStage2;
use crate::hc::{build_hc_mixes, hc_mix_dim, hc_mixes_from_row, hc_post, hc_pre};
use crate::kernels::{
    attn_decode_batch_dispatch, attn_decode_dispatch, attn_decode_hca_batch_dispatch,
    attn_decode_hca_dispatch, axpy_into_dispatch, axpy_rows_dispatch, gather_rows_dispatch,
    gemm_resident, gemm_resident_dispatch, gemm_resident_q8k, hc_post_into, hc_post_into_dispatch,
    hc_pre_into, hc_pre_into_dispatch, kv_append_dispatch, quantize_act_q8k, rmsnorm_into_dispatch,
    rmsnorm_weighted_into, rmsnorm_weighted_into_dispatch, rope_batch_dispatch, rope_into,
    rope_into_dispatch, scatter_block_dispatch, swiglu_into_dispatch, transpose_residual_dispatch,
    wo_gather_dispatch, QuantizedAct, ResidentWeight,
};
use crate::ops::{argmax, rms_norm_weighted, swiglu_clamp, top_k_indices};
use crate::quant::{dequantize_row, gemm_cpu, QuantType};
use crate::rope::{f16_round, rope_apply, rope_apply_back, RopeRegime};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stage2Config {
    pub n_layers: usize, // layers executed (7 for 33..40)
    pub n_embd: usize,
    pub n_head: usize,
    pub head_dim: usize, // n_embd_head; kv_dim == head_dim (MLA, K == V)
    pub n_rot: usize,
    pub q_lora_rank: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub n_swa: usize,
    pub hc: usize,
    pub n_experts: usize,
    pub n_expert_used: usize,
    pub n_ff: usize,
    pub vocab: usize,
    pub max_seq: usize,
    pub eps: f32, // norm_rms_eps (1e-20 for the real model)
    pub hc_eps: f32,
    pub sinkhorn_iters: usize,
    pub expert_weights_scale: f32,
    pub swiglu_limit: f32,
    pub rope_freq_base: f32,
    /// Compressed (YaRN) RoPE regime, used when `hca` (ratio > 0).
    /// Real values: scaling factor 16 (freq_scale 1/16), betas 32/1,
    /// n_ctx_orig 65536 -> corr_dims [15, 25] at n_rot 64.
    pub rope_scaling_factor: f32,
    pub rope_beta_fast: f32,
    pub rope_beta_slow: f32,
    pub rope_orig_ctx: i32,
    /// HCA (ratio-1) attention: consume Layer-20 compressed rows + indexer
    /// selections instead of the window-only path. Real L33-39: true.
    pub hca: bool,
    pub indexer_n_head: usize,   // 32 real
    pub indexer_head_dim: usize, // 128 real
    pub indexer_top_k: usize,    // 512 real
    /// Index (within the executed layer stack) of the layer that computes
    /// its own indexer top-k (L36 = index 3 for a 33..40 stack).
    pub indexer_layer: usize,
}

impl Stage2Config {
    /// Small deterministic model for parity / loopback tests.
    pub fn synthetic() -> Self {
        Self {
            n_layers: 7,
            n_embd: 64,
            n_head: 4,
            head_dim: 32,
            n_rot: 8,
            q_lora_rank: 16,
            o_groups: 2,
            o_lora_rank: 8,
            n_swa: 4,
            hc: 4,
            n_experts: 8,
            n_expert_used: 2,
            n_ff: 32,
            vocab: 256,
            max_seq: 8,
            eps: 1e-20,
            hc_eps: 1e-6,
            sinkhorn_iters: 20,
            expert_weights_scale: 1.5,
            swiglu_limit: 10.0,
            rope_freq_base: 10_000.0,
            rope_scaling_factor: 1.0,
            rope_beta_fast: 0.0,
            rope_beta_slow: 0.0,
            rope_orig_ctx: 0,
            hca: false,
            indexer_n_head: 4,
            indexer_head_dim: 8,
            indexer_top_k: 8,
            indexer_layer: 3,
        }
    }

    /// Small HCA variant of `synthetic()`: same geometry, but ratio-1
    /// attention driven by Layer-20 comp rows and the L36-style indexer
    /// at layer index 3. Used by the HCA parity / loopback tests.
    pub fn synthetic_hca() -> Self {
        let mut cfg = Self::synthetic();
        cfg.hca = true;
        // Compressed YaRN regime (real L33-39 values).
        cfg.rope_freq_base = 160_000.0;
        cfg.rope_scaling_factor = 16.0;
        cfg.rope_beta_fast = 32.0;
        cfg.rope_beta_slow = 1.0;
        cfg.rope_orig_ctx = 65_536;
        cfg
    }

    /// Real DeepSeek-V4.1 geometry (loader.rs:784-824). All L33-39 are
    /// compress_ratio=1 (HCA): attention consumes Layer-20 comp rows,
    /// L33-35 use layer-32 top-k, L36 computes its own indexer top-k,
    /// L37-39 reuse L36's.
    pub fn real() -> Self {
        Self {
            n_layers: 7,
            n_embd: 5120,
            n_head: 64,
            head_dim: 512,
            n_rot: 64,
            q_lora_rank: 1280,
            o_groups: 8,
            o_lora_rank: 1024,
            n_swa: 128,
            hc: 4,
            n_experts: 384,
            n_expert_used: 6,
            n_ff: 2304,
            vocab: 129_280,
            max_seq: 1024,
            eps: 1e-20,
            hc_eps: 1e-6,
            sinkhorn_iters: 20,
            expert_weights_scale: 1.5,
            swiglu_limit: 10.0,
            rope_freq_base: 160_000.0,
            rope_scaling_factor: 16.0,
            rope_beta_fast: 32.0,
            rope_beta_slow: 1.0,
            rope_orig_ctx: 65_536,
            hca: true,
            indexer_n_head: 32,
            indexer_head_dim: 128,
            indexer_top_k: 512,
            indexer_layer: 3, // L36
        }
    }

    pub fn validate(&self) -> Result<(), MetalError> {
        if self.n_layers == 0 || self.n_embd == 0 || self.n_head == 0 || self.head_dim == 0 {
            return Err(MetalError::invalid("stage2 config: zero dimension"));
        }
        if !self.n_rot.is_multiple_of(2) || self.n_rot > self.head_dim {
            return Err(MetalError::invalid("stage2 config: bad n_rot"));
        }
        if !self.n_head.is_multiple_of(self.o_groups) || self.o_groups == 0 {
            return Err(MetalError::invalid(
                "stage2 config: n_head not divisible by o_groups",
            ));
        }
        if self.n_expert_used == 0 || self.n_expert_used > self.n_experts {
            return Err(MetalError::invalid("stage2 config: bad n_expert_used"));
        }
        if self.max_seq == 0 || self.max_seq > 1024 {
            return Err(MetalError::invalid(
                "stage2 config: max_seq must be 1..=1024",
            ));
        }
        // `indexer_layer >= n_layers` is allowed: a partial stack that
        // ends before the indexer layer (e.g. 33..34) never takes the
        // `li == indexer_layer` branch and consumes external `topk32`
        // for every layer, exactly as L33-35 do in the full stack.
        if self.hca
            && (self.indexer_n_head == 0
                || self.indexer_head_dim == 0
                || self.indexer_top_k == 0
                || self.indexer_head_dim < self.n_rot)
        {
            return Err(MetalError::invalid("stage2 config: bad indexer geometry"));
        }
        Ok(())
    }
}

/// One weight matrix in `kernels::gemm` orientation (rows = output).
#[derive(Debug, Clone)]
pub struct Tensor {
    pub wt: QuantType,
    pub bytes: Vec<u8>,
    pub n_rows: usize,
    pub n_cols: usize,
}

impl Tensor {
    #[allow(dead_code)]
    fn dequant(&self) -> Result<Vec<f32>, MetalError> {
        let mut out = vec![0.0f32; self.n_rows * self.n_cols];
        if self.wt == QuantType::F32 {
            if self.bytes.len() != out.len() * 4 {
                return Err(MetalError::bad_shape(
                    "Tensor::dequant F32",
                    self.bytes.len(),
                    out.len() * 4,
                ));
            }
            out.copy_from_slice(
                &self
                    .bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_bits(u32::from_le_bytes(*c)))
                    .collect::<Vec<f32>>(),
            );
            return Ok(out);
        }
        let row_bytes = self.n_cols / self.wt.block_elems() * self.wt.block_bytes();
        for r in 0..self.n_rows {
            dequantize_row(
                self.wt,
                &self.bytes[r * row_bytes..(r + 1) * row_bytes],
                &mut out[r * self.n_cols..(r + 1) * self.n_cols],
            )?;
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
pub struct Expert {
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
}

#[derive(Debug, Clone)]
pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub q_a: Tensor,
    pub q_a_norm: Vec<f32>,
    pub q_b: Tensor,
    pub attn_kv: Tensor,
    pub kv_a_norm: Vec<f32>,
    pub sinks: Vec<f32>,
    pub wo_a: Tensor,
    pub wo_b: Tensor,
    pub ffn_norm: Vec<f32>,
    pub router: Tensor,
    pub router_bias: Vec<f32>,
    pub gate_shexp: Tensor,
    pub up_shexp: Tensor,
    pub down_shexp: Tensor,
    pub experts: Vec<Expert>,
    pub hc_attn_fn: Tensor,
    pub hc_attn_scale: Vec<f32>,
    pub hc_attn_base: Vec<f32>,
    pub hc_ffn_fn: Tensor,
    pub hc_ffn_scale: Vec<f32>,
    pub hc_ffn_base: Vec<f32>,
    /// Indexer weights, present only on the indexer layer (L36 real;
    /// `idx_qb: [nih*ihd, q_lora_rank]`, `idx_proj: [nih, n_embd]`, BF16
    /// in the real file). `None` on all other layers.
    pub idx_qb: Option<Tensor>,
    pub idx_proj: Option<Tensor>,
}

#[derive(Debug, Clone)]
pub struct Stage2Weights {
    pub layers: Vec<LayerWeights>,
    pub output_norm: Vec<f32>,
    pub output: Tensor,
}

impl Stage2Weights {
    fn weight_bytes(&self) -> usize {
        let layer_bytes = |l: &LayerWeights| {
            l.q_a.bytes.len()
                + l.q_b.bytes.len()
                + l.attn_kv.bytes.len()
                + l.wo_a.bytes.len()
                + l.wo_b.bytes.len()
                + l.router.bytes.len()
                + l.gate_shexp.bytes.len()
                + l.up_shexp.bytes.len()
                + l.down_shexp.bytes.len()
                + l.experts
                    .iter()
                    .map(|e| e.gate.bytes.len() + e.up.bytes.len() + e.down.bytes.len())
                    .sum::<usize>()
                + l.hc_attn_fn.bytes.len()
                + l.hc_ffn_fn.bytes.len()
        };
        self.layers.iter().map(layer_bytes).sum::<usize>() + self.output.bytes.len()
    }

    pub fn synthetic(cfg: &Stage2Config, seed: u64) -> Self {
        Self::synthetic_impl(cfg, seed, None)
    }

    /// Synthetic model whose routed experts use a quantized format
    /// (IQ2_S / IQ3_XXS / IQ2_XXS) instead of F32 — exercises the IQ
    /// GEMM path end-to-end through `forward_cpu` and the GPU runner.
    pub fn synthetic_with_expert_quant(cfg: &Stage2Config, seed: u64, wt: QuantType) -> Self {
        Self::synthetic_impl(cfg, seed, Some(wt))
    }

    fn synthetic_impl(cfg: &Stage2Config, seed: u64, expert_wt: Option<QuantType>) -> Self {
        let mut rng = Lcg(seed);
        let mat = |rng: &mut Lcg, rows: usize, cols: usize, scale: f32| Tensor {
            wt: QuantType::F32,
            bytes: (0..rows * cols)
                .flat_map(|_| rng.next_f32(-scale, scale).to_le_bytes())
                .collect(),
            n_rows: rows,
            n_cols: cols,
        };
        // Quantized expert matrix: random block bytes with a sane fp16 d
        // (offset 0 of every 256-elem block, as in the gpu_parity IQ tests).
        let qmat = |rng: &mut Lcg, rows: usize, cols: usize, wt: QuantType| -> Tensor {
            let bb = wt.block_bytes();
            let mut bytes = vec![0u8; rows * (cols / 256) * bb];
            for b in bytes.iter_mut() {
                *b = rng.next_u64() as u8;
            }
            for blk in bytes.chunks_exact_mut(bb) {
                blk[0..2].copy_from_slice(&f32_to_fp16(0.5).to_le_bytes());
            }
            Tensor {
                wt,
                bytes,
                n_rows: rows,
                n_cols: cols,
            }
        };
        let vec1 = |rng: &mut Lcg, len: usize| -> Vec<f32> {
            (0..len).map(|_| 1.0 + rng.next_f32(-0.1, 0.1)).collect()
        };
        let layers = (0..cfg.n_layers)
            .enumerate()
            .map(|(li, _)| LayerWeights {
                attn_norm: vec1(&mut rng, cfg.n_embd),
                q_a: mat(&mut rng, cfg.q_lora_rank, cfg.n_embd, 0.15),
                q_a_norm: vec1(&mut rng, cfg.q_lora_rank),
                q_b: mat(&mut rng, cfg.n_head * cfg.head_dim, cfg.q_lora_rank, 0.15),
                attn_kv: mat(&mut rng, cfg.head_dim, cfg.n_embd, 0.15),
                kv_a_norm: vec1(&mut rng, cfg.head_dim),
                sinks: vec![0.0; cfg.n_head],
                wo_a: mat(
                    &mut rng,
                    cfg.o_groups * cfg.o_lora_rank,
                    (cfg.n_head / cfg.o_groups) * cfg.head_dim,
                    0.15,
                ),
                wo_b: mat(&mut rng, cfg.n_embd, cfg.o_groups * cfg.o_lora_rank, 0.15),
                ffn_norm: vec1(&mut rng, cfg.n_embd),
                router: mat(&mut rng, cfg.n_experts, cfg.n_embd, 0.1),
                router_bias: vec![0.0; cfg.n_experts],
                gate_shexp: mat(&mut rng, cfg.n_ff, cfg.n_embd, 0.15),
                up_shexp: mat(&mut rng, cfg.n_ff, cfg.n_embd, 0.15),
                down_shexp: mat(&mut rng, cfg.n_embd, cfg.n_ff, 0.15),
                experts: (0..cfg.n_experts)
                    .map(|_| match expert_wt {
                        Some(wt) => Expert {
                            gate: qmat(&mut rng, cfg.n_ff, cfg.n_embd, wt),
                            up: qmat(&mut rng, cfg.n_ff, cfg.n_embd, wt),
                            down: qmat(&mut rng, cfg.n_embd, cfg.n_ff, wt),
                        },
                        None => Expert {
                            gate: mat(&mut rng, cfg.n_ff, cfg.n_embd, 0.15),
                            up: mat(&mut rng, cfg.n_ff, cfg.n_embd, 0.15),
                            down: mat(&mut rng, cfg.n_embd, cfg.n_ff, 0.15),
                        },
                    })
                    .collect(),
                hc_attn_fn: mat(&mut rng, hc_mix_dim(cfg.hc), cfg.hc * cfg.n_embd, 0.05),
                hc_attn_scale: vec![1.0, 1.0, 1.0],
                hc_attn_base: (0..hc_mix_dim(cfg.hc))
                    .map(|_| rng.next_f32(-0.1, 0.1))
                    .collect(),
                hc_ffn_fn: mat(&mut rng, hc_mix_dim(cfg.hc), cfg.hc * cfg.n_embd, 0.05),
                hc_ffn_scale: vec![1.0, 1.0, 1.0],
                hc_ffn_base: (0..hc_mix_dim(cfg.hc))
                    .map(|_| rng.next_f32(-0.1, 0.1))
                    .collect(),
                idx_qb: if cfg.hca && li == cfg.indexer_layer {
                    Some(mat(
                        &mut rng,
                        cfg.indexer_n_head * cfg.indexer_head_dim,
                        cfg.q_lora_rank,
                        0.15,
                    ))
                } else {
                    None
                },
                idx_proj: if cfg.hca && li == cfg.indexer_layer {
                    Some(mat(&mut rng, cfg.indexer_n_head, cfg.n_embd, 0.15))
                } else {
                    None
                },
            })
            .collect();
        Self {
            layers,
            output_norm: vec1(&mut rng, cfg.n_embd),
            output: mat(&mut rng, cfg.vocab, cfg.n_embd, 0.1),
        }
    }
}

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next_u64() % 10_000) as f32 / 10_000.0)
    }
}

/// Deterministic per-position hidden input for tests / loopback clients.
pub fn synthetic_hidden(cfg: &Stage2Config, pos: usize) -> Vec<f32> {
    let mut rng = Lcg(0x000A_11CE_0000_0000 + pos as u64);
    (0..cfg.n_embd)
        .map(|_| rng.next_f32(-1.0, 1.0) * 0.5)
        .collect()
}

// ======================================================================
// Routing (CPU, shared by the GPU runner's host-side selection and the
// CPU reference). Ports moe.rs route_from_logits + ops/moe.rs moe_select.
// ======================================================================

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        ((1.0f64 + x.exp() as f64).ln()) as f32
    }
}

pub fn route_from_logits(
    logits: &[f32],
    bias: &[f32],
    n_used: usize,
    w_scale: f32,
) -> (Vec<u32>, Vec<f32>) {
    debug_assert_eq!(logits.len(), bias.len());
    let probs: Vec<f32> = logits.iter().map(|&v| softplus(v).sqrt()).collect();
    let selection: Vec<f32> = probs
        .iter()
        .zip(bias.iter())
        .map(|(&p, &b)| p + b)
        .collect();
    let experts = top_k_indices(&selection, n_used);
    let mut weights: Vec<f32> = experts.iter().map(|&e| probs[e as usize]).collect();
    let sum: f32 = weights.iter().sum();
    let denom = sum * 1.0 + 1e-20;
    for w in weights.iter_mut() {
        *w /= denom;
    }
    if w_scale != 0.0 && w_scale != 1.0 {
        for w in weights.iter_mut() {
            *w *= w_scale;
        }
    }
    (experts, weights)
}

fn cpu_gemm(t: &Tensor, x: &[f32], y: &mut [f32]) -> Result<(), MetalError> {
    gemm_cpu(t.wt, &t.bytes, t.n_rows, t.n_cols, x, 1, y)
}

/// In-place weighted RMSNorm via a scratch buffer (avoids aliasing).
fn rmsnorm_w_inplace(v: &mut [f32], w: &[f32], eps: f32) {
    let mut tmp = vec![0.0f32; v.len()];
    rms_norm_weighted(v, w, eps, &mut tmp);
    v.copy_from_slice(&tmp);
}

fn cpu_swiglu_down(
    gate: &Tensor,
    up: &Tensor,
    down: &Tensor,
    x: &[f32],
    limit: f32,
    out: &mut [f32],
) -> Result<(), MetalError> {
    let mut g = vec![0.0f32; gate.n_rows];
    let mut u = vec![0.0f32; up.n_rows];
    cpu_gemm(gate, x, &mut g)?;
    cpu_gemm(up, x, &mut u)?;
    let mut act = vec![0.0f32; gate.n_rows];
    for ((a, &gv), &uv) in act.iter_mut().zip(g.iter()).zip(u.iter()) {
        *a = swiglu_clamp(gv, uv, limit);
    }
    cpu_gemm(down, &act, out)
}

#[allow(clippy::too_many_arguments)]
fn attend_head_cpu(
    qh: &[f32],
    kv: &[f32],
    n_keys: usize,
    head_dim: usize,
    kq_scale: f32,
    n_swa: usize,
    pos: usize,
    sink: f32,
    out: &mut [f32],
) {
    let mut x = vec![0.0f32; n_keys];
    for u in 0..n_keys {
        let k = &kv[u * head_dim..(u + 1) * head_dim];
        let mut d = 0.0f32;
        for (a, b) in k.iter().zip(qh.iter()) {
            d += a * b;
        }
        let mut wp = d * kq_scale;
        if pos - u >= n_swa {
            wp = f32::NEG_INFINITY;
        }
        x[u] = wp;
    }
    let mut m = x[0];
    for &v in &x {
        if v > m {
            m = v;
        }
    }
    if sink > m {
        m = sink;
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    sum += (sink - m).exp();
    let inv = 1.0 / sum;
    for o in out.iter_mut() {
        *o = 0.0;
    }
    for (u, &p) in x.iter().enumerate() {
        for (o, &kv) in out.iter_mut().zip(&kv[u * head_dim..(u + 1) * head_dim]) {
            *o += p * inv * kv;
        }
    }
}

/// Layer-20 HCA state for one decode step (ratio 1: `rows` is one
/// `[comp_dim]` row per token, appended into `comp_cache` by
/// `forward_cpu` / the GPU runner; the cache is reset at `pos == 0`).
pub struct HcaStep<'a> {
    pub rows: &'a [f32],
    pub comp_dim: usize,
    /// Layer-32 indexer selections consumed by layers before the
    /// indexer layer (L33-35 real).
    pub topk32: &'a [u32],
    /// Layer-20 candidate block ids masking the indexer layer's scores.
    pub cand: &'a [u32],
}

/// Combined window + compressed-latent attention for one head: window
/// keys first (mask `pos - u >= n_swa`), then comp latent rows visible
/// only when `sel[j] != 0` and `j < n_vis`. Mirrors
/// `build_attention41_step`'s `attend_head` over the concatenated key
/// set; K == V.
#[allow(clippy::too_many_arguments)]
fn attend_head_hca_cpu(
    qh: &[f32],
    win_kv: &[f32],
    n_win: usize,
    comp: &[f32],
    n_comp: usize,
    sel: &[u32],
    head_dim: usize,
    kq_scale: f32,
    n_swa: usize,
    pos: usize,
    n_vis: usize,
    sink: f32,
    out: &mut [f32],
) {
    let n_keys = n_win + n_comp;
    let mut x = vec![0.0f32; n_keys];
    for u in 0..n_win {
        let k = &win_kv[u * head_dim..(u + 1) * head_dim];
        let mut d = 0.0f32;
        for (a, b) in k.iter().zip(qh.iter()) {
            d += a * b;
        }
        x[u] = if pos - u >= n_swa {
            f32::NEG_INFINITY
        } else {
            d * kq_scale
        };
    }
    for j in 0..n_comp {
        let k = &comp[j * head_dim..(j + 1) * head_dim];
        let mut d = 0.0f32;
        for (a, b) in k.iter().zip(qh.iter()) {
            d += a * b;
        }
        x[n_win + j] = if sel.get(j).copied().unwrap_or(0) != 0 && j < n_vis {
            d * kq_scale
        } else {
            f32::NEG_INFINITY
        };
    }
    let mut m = x[0];
    for &v in &x {
        if v > m {
            m = v;
        }
    }
    if sink > m {
        m = sink;
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    sum += (sink - m).exp();
    let inv = 1.0 / sum;
    for o in out.iter_mut() {
        *o = 0.0;
    }
    for (u, &p) in x.iter().enumerate().take(n_win) {
        for (o, &kv) in out
            .iter_mut()
            .zip(&win_kv[u * head_dim..(u + 1) * head_dim])
        {
            *o += p * inv * kv;
        }
    }
    for (j, &p) in x.iter().skip(n_win).enumerate() {
        for (o, &kv) in out.iter_mut().zip(&comp[j * head_dim..(j + 1) * head_dim]) {
            *o += p * inv * kv;
        }
    }
}

/// RoPE regime for a config: compressed YaRN when `hca` (ratio > 0),
/// plain otherwise (deepseek41.cpp:598-605). One cache builder feeds
/// both the GPU `rope` kernel and the `forward_cpu` reference.
fn rope_cache_cfg(cfg: &Stage2Config, pos: usize) -> Vec<f32> {
    let regime = if cfg.hca {
        RopeRegime::compressed(
            cfg.rope_freq_base,
            cfg.rope_scaling_factor,
            cfg.rope_beta_fast,
            cfg.rope_beta_slow,
            cfg.rope_orig_ctx,
        )
    } else {
        RopeRegime::plain(cfg.rope_freq_base)
    };
    regime.cache(pos as i32, cfg.n_rot)
}

/// Indexer top-k for the indexer layer (L36 real): `iq = RoPE(idx_qb·qr)`,
/// `iw = idx_proj·cur / sqrt(nih*ihd)`, score comp indexer tails with
/// `Σ_h relu(dot) * iw[h]`, visibility `j < n_vis`, candidate-block
/// mask (`cand`), then deterministic top-k. Mirrors `indexer_score_row`
/// + `apply_cand_mask` in beast-native attention.rs.
#[allow(clippy::too_many_arguments)]
fn indexer_topk_cpu(
    layer: &LayerWeights,
    qr: &[f32],
    cur: &[f32],
    comp_cache: &[f32],
    comp_dim: usize,
    cfg: &Stage2Config,
    pos: usize,
    cand: &[u32],
) -> Result<Vec<u32>, MetalError> {
    let (nih, ihd, hd) = (cfg.indexer_n_head, cfg.indexer_head_dim, cfg.head_dim);
    let idx_qb = layer
        .idx_qb
        .as_ref()
        .ok_or_else(|| MetalError::invalid("indexer layer: missing idx_qb"))?;
    let idx_proj = layer
        .idx_proj
        .as_ref()
        .ok_or_else(|| MetalError::invalid("indexer layer: missing idx_proj"))?;
    let n_comp = comp_cache.len() / comp_dim;
    let mut iq = vec![0.0f32; nih * ihd];
    cpu_gemm(idx_qb, qr, &mut iq)?;
    let cache = rope_cache_cfg(cfg, pos);
    for h in 0..nih {
        rope_apply(
            &mut iq[h * ihd..(h + 1) * ihd],
            ihd - cfg.n_rot,
            cfg.n_rot,
            &cache,
        );
    }
    let mut iw = vec![0.0f32; nih];
    cpu_gemm(idx_proj, cur, &mut iw)?;
    let scale = 1.0 / ((nih * ihd) as f32).sqrt();
    for v in iw.iter_mut() {
        *v *= scale;
    }
    let n_vis = pos + 1;
    let mut scores = vec![f32::NEG_INFINITY; n_comp];
    for j in 0..n_comp {
        if j >= n_vis {
            continue;
        }
        let krow = &comp_cache[j * comp_dim + hd..(j + 1) * comp_dim];
        let mut s = 0.0f32;
        for h in 0..nih {
            let mut d = 0.0f32;
            for (a, b) in krow.iter().zip(&iq[h * ihd..(h + 1) * ihd]) {
                d += a * b;
            }
            s += d.max(0.0) * iw[h];
        }
        scores[j] = s;
    }
    if !cand.is_empty() {
        for (j, s) in scores.iter_mut().enumerate().take(n_comp) {
            if !cand.contains(&(j as u32 / crate::transport::HCA_CAND_BLOCK_SIZE as u32)) {
                *s = f32::NEG_INFINITY;
            }
        }
    }
    let k = cfg.indexer_top_k.min(n_comp);
    Ok(top_k_indices(&scores, k))
}

/// Pure-Rust forward over the same stack, for parity checking. `kv` holds
/// one `[max_seq * head_dim]` window-K store per layer. Returns
/// `(logits, next_pre_prev)` (the last FFN pre-mix, for chaining).
#[allow(clippy::too_many_arguments)]
pub fn forward_cpu(
    cfg: &Stage2Config,
    weights: &Stage2Weights,
    hidden: &[f32],
    hc_residual: Option<&[f32]>,
    kv: &mut [Vec<f32>],
    pos: usize,
    pre_prev_in: Option<&[f32]>,
    hca: Option<&HcaStep<'_>>,
    comp_cache: &mut Vec<f32>,
) -> Result<(Vec<f32>, Vec<f32>), MetalError> {
    cfg.validate()?;
    if hidden.len() != cfg.n_embd {
        return Err(MetalError::bad_shape(
            "forward_cpu hidden",
            hidden.len(),
            cfg.n_embd,
        ));
    }
    if pos >= cfg.max_seq {
        return Err(MetalError::invalid("forward_cpu: pos >= max_seq"));
    }
    let (n, hc, hd) = (cfg.n_embd, cfg.hc, cfg.head_dim);
    let mut inp: Vec<f32> = match hc_residual {
        Some(r) => {
            if r.len() != hc * n {
                return Err(MetalError::bad_shape(
                    "forward_cpu hc_residual",
                    r.len(),
                    hc * n,
                ));
            }
            r.to_vec()
        }
        None => (0..hc).flat_map(|_| hidden.iter().copied()).collect(),
    };
    let mut pre_prev: Vec<f32> = pre_prev_in.unwrap_or(&vec![0.0; hc]).to_vec();
    let kq_scale = 1.0 / (hd as f32).sqrt();
    if cfg.hca {
        let step =
            hca.ok_or_else(|| MetalError::invalid("forward_cpu: HCA config needs HcaStep"))?;
        if step.comp_dim != hd + cfg.indexer_head_dim
            || !step.rows.len().is_multiple_of(step.comp_dim)
        {
            return Err(MetalError::invalid(
                "forward_cpu: HCA step comp_dim/rows mismatch",
            ));
        }
        comp_cache.extend_from_slice(step.rows);
    }
    let mut topk36: Option<Vec<u32>> = None;
    for (li, layer) in weights.layers.iter().enumerate() {
        let attn_mix = build_hc_mixes(
            &inp,
            n,
            hc,
            1,
            QuantType::F32,
            &layer.hc_attn_fn.bytes,
            &layer.hc_attn_scale,
            &layer.hc_attn_base,
            cfg.eps,
            cfg.hc_eps,
            cfg.sinkhorn_iters,
        )?;
        let mut cur = vec![0.0f32; n];
        if pre_prev_in.is_some() || pos > 0 || cfg.n_layers > 0 && false {
            hc_pre(&inp, n, hc, 1, &pre_prev, &mut cur);
        } else if pre_prev_in.is_none()
            && kv.iter().all(|k| k.iter().all(|&v| v == 0.0))
            && pos == 0
        {
            // First layer of a fresh sequence: identity copy-0 (engine :1164).
            cur.copy_from_slice(&inp[..n]);
        } else {
            hc_pre(&inp, n, hc, 1, &pre_prev, &mut cur);
        }
        rmsnorm_w_inplace(&mut cur, &layer.attn_norm, cfg.eps);
        // Q LoRA
        let mut qr_raw = vec![0.0f32; cfg.q_lora_rank];
        cpu_gemm(&layer.q_a, &cur, &mut qr_raw)?;
        rmsnorm_w_inplace(&mut qr_raw, &layer.q_a_norm, cfg.eps);
        // Q + RoPE
        let mut q = vec![0.0f32; cfg.n_head * hd];
        cpu_gemm(&layer.q_b, &qr_raw, &mut q)?;
        let cache = rope_cache_cfg(cfg, pos);
        for h in 0..cfg.n_head {
            rope_apply(
                &mut q[h * hd..(h + 1) * hd],
                hd - cfg.n_rot,
                cfg.n_rot,
                &cache,
            );
        }
        // KV row (F16-rounded at store)
        let mut kv_row = vec![0.0f32; hd];
        cpu_gemm(&layer.attn_kv, &cur, &mut kv_row)?;
        rmsnorm_w_inplace(&mut kv_row, &layer.kv_a_norm, cfg.eps);
        rope_apply(&mut kv_row, hd - cfg.n_rot, cfg.n_rot, &cache);
        for v in kv_row.iter_mut() {
            *v = f16_round(*v);
        }
        let kv_layer = &mut kv[li];
        kv_layer[pos * hd..(pos + 1) * hd].copy_from_slice(&kv_row);
        let mut attn = vec![0.0f32; cfg.n_head * hd];
        if cfg.hca {
            let step = hca.expect("validated above");
            let comp_dim = step.comp_dim;
            let n_comp = comp_cache.len() / comp_dim;
            // Selection for this layer: topk32 before the indexer layer,
            // own indexer top-k on it, reuse afterwards.
            if li == cfg.indexer_layer {
                topk36 = Some(indexer_topk_cpu(
                    layer, &qr_raw, &cur, comp_cache, comp_dim, cfg, pos, step.cand,
                )?);
            }
            let sel_ids: &[u32] = if li < cfg.indexer_layer {
                step.topk32
            } else if li == cfg.indexer_layer {
                topk36.as_deref().expect("just computed")
            } else {
                topk36
                    .as_deref()
                    .expect("indexer layer precedes this layer")
            };
            let mut sel = vec![0u32; n_comp];
            for &id in sel_ids {
                if (id as usize) < n_comp {
                    sel[id as usize] = 1;
                }
            }
            let mut comp_latent = vec![0.0f32; n_comp * hd];
            for j in 0..n_comp {
                comp_latent[j * hd..(j + 1) * hd]
                    .copy_from_slice(&comp_cache[j * comp_dim..j * comp_dim + hd]);
            }
            let kv_snapshot: Vec<f32> = kv_layer[..(pos + 1) * hd].to_vec();
            for h in 0..cfg.n_head {
                attend_head_hca_cpu(
                    &q[h * hd..(h + 1) * hd],
                    &kv_snapshot,
                    pos + 1,
                    &comp_latent,
                    n_comp,
                    &sel,
                    hd,
                    kq_scale,
                    cfg.n_swa,
                    pos,
                    pos + 1,
                    layer.sinks[h],
                    &mut attn[h * hd..(h + 1) * hd],
                );
            }
        } else {
            // Attention (window only, K == V)
            let kv_snapshot: Vec<f32> = kv_layer[..(pos + 1) * hd].to_vec();
            for h in 0..cfg.n_head {
                attend_head_cpu(
                    &q[h * hd..(h + 1) * hd],
                    &kv_snapshot,
                    pos + 1,
                    hd,
                    kq_scale,
                    cfg.n_swa,
                    pos,
                    layer.sinks[h],
                    &mut attn[h * hd..(h + 1) * hd],
                );
            }
        }
        for h in 0..cfg.n_head {
            rope_apply_back(
                &mut attn[h * hd..(h + 1) * hd],
                hd - cfg.n_rot,
                cfg.n_rot,
                &cache,
            );
        }
        // wo_a per group, then wo_b
        let hpg = cfg.n_head / cfg.o_groups;
        let mut oa2d = vec![0.0f32; cfg.o_groups * cfg.o_lora_rank];
        for g in 0..cfg.o_groups {
            let mut x_g = vec![0.0f32; hpg * hd];
            for hh in 0..hpg {
                let src = (g * hpg + hh) * hd;
                x_g[hh * hd..(hh + 1) * hd].copy_from_slice(&attn[src..src + hd]);
            }
            // wo_a is a single matrix; compute full then take group's rows:
            let mut full = vec![0.0f32; cfg.o_groups * cfg.o_lora_rank];
            cpu_gemm(&layer.wo_a, &x_g, &mut full)?;
            oa2d[g * cfg.o_lora_rank..(g + 1) * cfg.o_lora_rank]
                .copy_from_slice(&full[g * cfg.o_lora_rank..(g + 1) * cfg.o_lora_rank]);
        }
        let mut attn_out = vec![0.0f32; n];
        cpu_gemm(&layer.wo_b, &oa2d, &mut attn_out)?;
        let mut inp2 = vec![0.0f32; hc * n];
        hc_post(
            &attn_out,
            &inp,
            &attn_mix.post,
            &attn_mix.comb,
            n,
            hc,
            1,
            &mut inp2,
        );
        let ffn_mix = build_hc_mixes(
            &inp2,
            n,
            hc,
            1,
            QuantType::F32,
            &layer.hc_ffn_fn.bytes,
            &layer.hc_ffn_scale,
            &layer.hc_ffn_base,
            cfg.eps,
            cfg.hc_eps,
            cfg.sinkhorn_iters,
        )?;
        pre_prev = ffn_mix.pre.clone();
        let mut ffn_cur = vec![0.0f32; n];
        hc_pre(&inp2, n, hc, 1, &attn_mix.pre, &mut ffn_cur); // attn pre, engine :1180
        rmsnorm_w_inplace(&mut ffn_cur, &layer.ffn_norm, cfg.eps);
        // Router
        let mut router_logits = vec![0.0f32; cfg.n_experts];
        cpu_gemm(&layer.router, &ffn_cur, &mut router_logits)?;
        let (experts, ew) = route_from_logits(
            &router_logits,
            &layer.router_bias,
            cfg.n_expert_used,
            cfg.expert_weights_scale,
        );
        let mut moe_out = vec![0.0f32; n];
        for (&e, &w) in experts.iter().zip(ew.iter()) {
            let exp = &layer.experts[e as usize];
            let mut down = vec![0.0f32; n];
            cpu_swiglu_down(
                &exp.gate,
                &exp.up,
                &exp.down,
                &ffn_cur,
                cfg.swiglu_limit,
                &mut down,
            )?;
            for (o, &d) in moe_out.iter_mut().zip(down.iter()) {
                *o += w * d;
            }
        }
        let mut shared = vec![0.0f32; n];
        cpu_swiglu_down(
            &layer.gate_shexp,
            &layer.up_shexp,
            &layer.down_shexp,
            &ffn_cur,
            cfg.swiglu_limit,
            &mut shared,
        )?;
        for (o, &s) in moe_out.iter_mut().zip(shared.iter()) {
            *o += s;
        }
        let mut inp3 = vec![0.0f32; hc * n];
        hc_post(
            &moe_out,
            &inp2,
            &ffn_mix.post,
            &ffn_mix.comb,
            n,
            hc,
            1,
            &mut inp3,
        );
        inp = inp3;
    }
    // Output head
    let mut cur = vec![0.0f32; n];
    hc_pre(&inp, n, hc, 1, &pre_prev, &mut cur);
    rmsnorm_w_inplace(&mut cur, &weights.output_norm, cfg.eps);
    let mut logits = vec![0.0f32; cfg.vocab];
    cpu_gemm(&weights.output, &cur, &mut logits)?;
    Ok((logits, pre_prev))
}

// ======================================================================
// GPU runner
// ======================================================================

type Mixes3 = (Vec<f32>, Vec<f32>, Vec<f32>);

#[derive(Clone)]
struct ResidentLayer {
    attn_norm: crate::ffi::Buffer,
    q_a: ResidentWeight,
    q_a_norm: crate::ffi::Buffer,
    q_b: ResidentWeight,
    attn_kv: ResidentWeight,
    kv_a_norm: crate::ffi::Buffer,
    sinks: crate::ffi::Buffer,
    wo_a: ResidentWeight,
    wo_b: ResidentWeight,
    ffn_norm: crate::ffi::Buffer,
    router: ResidentWeight,
    router_bias: Vec<f32>,
    gate_shexp: ResidentWeight,
    up_shexp: ResidentWeight,
    down_shexp: ResidentWeight,
    experts: Vec<(ResidentWeight, ResidentWeight, ResidentWeight)>,
    hc_attn_fn: ResidentWeight,
    hc_attn_scale: Vec<f32>,
    hc_attn_base: Vec<f32>,
    hc_ffn_fn: ResidentWeight,
    hc_ffn_scale: Vec<f32>,
    hc_ffn_base: Vec<f32>,
    idx_qb: Option<ResidentWeight>,
    idx_proj: Option<ResidentWeight>,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct StepTiming {
    /// Attention sublayer (Q/KV projections, attn decode, RoPE, wo_a/wo_b).
    pub attn_us: u64,
    /// Subset of `attn_us`: the causal attention decode dispatch
    /// (`attn_decode_batch` / `attn_decode_hca_batch`) only. Populated
    /// by `step_batch_impl`; 0 on the single-token `step_impl` path.
    pub attn_decode_us: u64,
    pub router_us: u64,
    /// Routed-expert GEMMs + SwiGLU (the IQ stacks).
    pub routed_us: u64,
    pub shared_us: u64,
    /// HC mixes / hc_pre / hc_post + the head collapse/norm.
    pub hc_us: u64,
    /// Output-weight GEMM + logits readback (excludes `topk_us`).
    pub head_us: u64,
}

impl StepTiming {
    pub fn total_us(&self) -> u64 {
        self.attn_us + self.router_us + self.routed_us + self.shared_us + self.hc_us + self.head_us
    }
}

/// GPU intermediates captured by `step_traced` for the `--bisect` diff
/// against a `BMTBIS1` reference dump (see `bisect.rs`). Semantics match
/// the native trace dumps in `beast-native/src/engine.rs`:
/// `l33_attn` = wo_b output, `l33_ffn` = moe+shared pre-hc_post,
/// `l33_router_sel` = expert ids (as f32) then weights,
/// `layer_outs` = post-FFN hc_post residual per absolute layer,
/// `final_cur` = head hc_pre output pre-norm, `final_last` = post
/// output_norm.
#[derive(Debug, Default)]
pub struct BisectTrace {
    pub l33_attn: Option<Vec<f32>>,
    pub l33_ffn: Option<Vec<f32>>,
    pub l33_router_sel: Option<Vec<f32>>,
    pub layer_outs: Vec<(usize, Vec<f32>)>,
    pub final_cur: Vec<f32>,
    pub final_last: Vec<f32>,
}

#[derive(Debug)]
pub struct StepOutput {
    pub selected_token: u32,
    pub ids: Vec<u32>,
    pub logits: Vec<f32>,
    pub logprobs: Vec<f32>,
    pub full_logits: Option<Vec<f32>>,
    pub compute_us: u64,
    pub topk_us: u64,
    pub timing: StepTiming,
}

pub struct Stage2Runner {
    ctx: MetalContext,
    cfg: Stage2Config,
    /// Absolute layer index of `resident[0]` (33 for the real stack;
    /// 0 for synthetic models).
    start_layer: usize,
    /// Total Stage-2 weight bytes (descriptors / synthetic model).
    weight_bytes: usize,
    resident: Vec<ResidentLayer>,
    output_norm: crate::ffi::Buffer,
    output: ResidentWeight,
    kv_caches: Vec<crate::ffi::Buffer>,
    arena: Arena,
    next_pos: usize,
    /// Last FFN pre-mix of the previous step; feeds layer 0's hc_pre on
    /// subsequent positions (layer-0 identity copy-0 applies only at pos 0
    /// of a fresh sequence).
    pre_prev: Option<Vec<f32>>,
    /// HCA compressed rows `[n_comp, comp_dim]` appended from Stage-1
    /// (ratio 1); reset at `pos == 0`.
    hca_comp: Vec<f32>,
    /// Keeps weight + KV buffers pinned resident (see
    /// `MetalContext::pin_resident_buffers`); must outlive the runner.
    residency_set: Option<crate::ffi::ResidencySet>,
    /// `(arena offset, n_comp)` of the last incremental `comp_latent`
    /// staging. The arena is rewound each step but contents persist, and
    /// the allocation order before `comp_latent` is fixed, so only the
    /// newest row needs writing when the offset matches.
    comp_latent_cache: Option<(usize, usize)>,
}

/// Maximum chunk size for `step_batch`.
pub const MAX_BATCH_NT: usize = 256;

/// Arena capacity sized for a full `MAX_BATCH_NT` chunk: persistent
/// per-token scratch for all `nt` tokens, a full `[nt, vocab]` logits
/// block, the staged `comp_latent`, and one layer's transient
/// quantized/gathered activations. The arena buffer itself is pinned
/// in the residency set, so this also bounds batch scratch memory.
fn batch_arena_capacity(cfg: &Stage2Config) -> usize {
    const NT: usize = MAX_BATCH_NT;
    let per_token = 2 * cfg.hc * cfg.n_embd
        + 3 * cfg.n_embd
        + cfg.n_head * cfg.head_dim
        + cfg.o_groups * cfg.o_lora_rank
        + cfg.q_lora_rank
        + cfg.head_dim
        + 3 * cfg.n_ff
        + cfg.n_embd
        + cfg.n_experts
        + cfg.hc * (cfg.hc + 2);
    per_token * NT * 4
        + NT * cfg.vocab * 4
        + cfg.max_seq * cfg.head_dim * 4
        + NT * (cfg.n_embd * 8 + cfg.n_ff * 8)
        + 16 * 1024 * 1024
}

/// Best-effort residency pin over every resident weight + KV buffer
/// (expert-stack views deduplicated inside `pin_resident_buffers`).
/// A device without `MTLResidencySet` support falls back to the previous
/// unpinned behaviour with a warning instead of failing the runner.
fn pin_residency(
    ctx: &crate::MetalContext,
    resident: &[ResidentLayer],
    output_norm: &crate::ffi::Buffer,
    output: &ResidentWeight,
    kv_caches: &[crate::ffi::Buffer],
    arena: &crate::arena::Arena,
) -> Option<crate::ffi::ResidencySet> {
    fn push_w(buffers: &mut Vec<crate::ffi::Buffer>, w: &ResidentWeight) {
        buffers.push(w.buffer.clone());
    }
    if std::env::var_os("BEAST_DISABLE_RESIDENCY").is_some() {
        eprintln!("stage2: BEAST_DISABLE_RESIDENCY set, skipping residency pin");
        return None;
    }
    let mut buffers: Vec<crate::ffi::Buffer> = Vec::new();
    for l in resident {
        buffers.push(l.attn_norm.clone());
        push_w(&mut buffers, &l.q_a);
        buffers.push(l.q_a_norm.clone());
        push_w(&mut buffers, &l.q_b);
        push_w(&mut buffers, &l.attn_kv);
        buffers.push(l.kv_a_norm.clone());
        buffers.push(l.sinks.clone());
        push_w(&mut buffers, &l.wo_a);
        push_w(&mut buffers, &l.wo_b);
        buffers.push(l.ffn_norm.clone());
        push_w(&mut buffers, &l.router);
        push_w(&mut buffers, &l.gate_shexp);
        push_w(&mut buffers, &l.up_shexp);
        push_w(&mut buffers, &l.down_shexp);
        for (gate, up, down) in &l.experts {
            push_w(&mut buffers, gate);
            push_w(&mut buffers, up);
            push_w(&mut buffers, down);
        }
        push_w(&mut buffers, &l.hc_attn_fn);
        push_w(&mut buffers, &l.hc_ffn_fn);
        if let Some(w) = &l.idx_qb {
            push_w(&mut buffers, w);
        }
        if let Some(w) = &l.idx_proj {
            push_w(&mut buffers, w);
        }
    }
    buffers.push(output_norm.clone());
    push_w(&mut buffers, output);
    buffers.extend(kv_caches.iter().cloned());
    // The arena is touched by the first dispatch of every step; pinning
    // it stops idle-gap fault-in from landing in the first hc phase.
    buffers.push(arena.buffer().clone());
    match ctx.pin_resident_buffers(&buffers) {
        Ok(set) => set,
        Err(e) => {
            eprintln!("stage2: residency set unavailable, continuing unpinned: {e}");
            None
        }
    }
}

impl Stage2Runner {
    pub fn new(
        ctx: MetalContext,
        cfg: Stage2Config,
        weights: Stage2Weights,
    ) -> Result<Self, MetalError> {
        cfg.validate()?;
        if weights.layers.len() != cfg.n_layers {
            return Err(MetalError::invalid("runner: layer count != cfg.n_layers"));
        }
        let snap = ctx.memory_snapshot();
        let weight_bytes = weights.weight_bytes();
        eprintln!(
            "stage2: device={} weights={weight_bytes} bytes kv={} bytes phys_footprint={:?} metal_allocated={} recommended={}",
            ctx.device_name(),
            cfg.n_layers * cfg.max_seq * cfg.head_dim * 4,
            snap.phys_footprint,
            snap.metal_allocated,
            snap.recommended_max_working_set
        );
        ctx.check_phys_footprint_budget(snap.recommended_max_working_set.saturating_mul(9) / 10)?;
        let upload = |wt: QuantType, b: &[u8], rows: usize, cols: usize| {
            ResidentWeight::upload(&ctx, wt, b, rows, cols)
        };
        let f32buf = |v: &[f32]| -> Result<crate::ffi::Buffer, MetalError> {
            ctx.make_buffer(&f32_bytes(v))
        };
        let resident: Vec<ResidentLayer> = weights
            .layers
            .iter()
            .map(|l| -> Result<ResidentLayer, MetalError> {
                Ok(ResidentLayer {
                    attn_norm: f32buf(&l.attn_norm)?,
                    q_a: upload(l.q_a.wt, &l.q_a.bytes, l.q_a.n_rows, l.q_a.n_cols)?,
                    q_a_norm: f32buf(&l.q_a_norm)?,
                    q_b: upload(l.q_b.wt, &l.q_b.bytes, l.q_b.n_rows, l.q_b.n_cols)?,
                    attn_kv: upload(
                        l.attn_kv.wt,
                        &l.attn_kv.bytes,
                        l.attn_kv.n_rows,
                        l.attn_kv.n_cols,
                    )?,
                    kv_a_norm: f32buf(&l.kv_a_norm)?,
                    sinks: f32buf(&l.sinks)?,
                    wo_a: upload(l.wo_a.wt, &l.wo_a.bytes, l.wo_a.n_rows, l.wo_a.n_cols)?,
                    wo_b: upload(l.wo_b.wt, &l.wo_b.bytes, l.wo_b.n_rows, l.wo_b.n_cols)?,
                    ffn_norm: f32buf(&l.ffn_norm)?,
                    router: upload(
                        l.router.wt,
                        &l.router.bytes,
                        l.router.n_rows,
                        l.router.n_cols,
                    )?,
                    router_bias: l.router_bias.clone(),
                    gate_shexp: upload(
                        l.gate_shexp.wt,
                        &l.gate_shexp.bytes,
                        l.gate_shexp.n_rows,
                        l.gate_shexp.n_cols,
                    )?,
                    up_shexp: upload(
                        l.up_shexp.wt,
                        &l.up_shexp.bytes,
                        l.up_shexp.n_rows,
                        l.up_shexp.n_cols,
                    )?,
                    down_shexp: upload(
                        l.down_shexp.wt,
                        &l.down_shexp.bytes,
                        l.down_shexp.n_rows,
                        l.down_shexp.n_cols,
                    )?,
                    experts: l
                        .experts
                        .iter()
                        .map(|e| -> Result<_, MetalError> {
                            Ok((
                                upload(e.gate.wt, &e.gate.bytes, e.gate.n_rows, e.gate.n_cols)?,
                                upload(e.up.wt, &e.up.bytes, e.up.n_rows, e.up.n_cols)?,
                                upload(e.down.wt, &e.down.bytes, e.down.n_rows, e.down.n_cols)?,
                            ))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                    hc_attn_fn: upload(
                        l.hc_attn_fn.wt,
                        &l.hc_attn_fn.bytes,
                        l.hc_attn_fn.n_rows,
                        l.hc_attn_fn.n_cols,
                    )?,
                    hc_attn_scale: l.hc_attn_scale.clone(),
                    hc_attn_base: l.hc_attn_base.clone(),
                    hc_ffn_fn: upload(
                        l.hc_ffn_fn.wt,
                        &l.hc_ffn_fn.bytes,
                        l.hc_ffn_fn.n_rows,
                        l.hc_ffn_fn.n_cols,
                    )?,
                    hc_ffn_scale: l.hc_ffn_scale.clone(),
                    hc_ffn_base: l.hc_ffn_base.clone(),
                    idx_qb: match &l.idx_qb {
                        Some(t) => Some(upload(t.wt, &t.bytes, t.n_rows, t.n_cols)?),
                        None => None,
                    },
                    idx_proj: match &l.idx_proj {
                        Some(t) => Some(upload(t.wt, &t.bytes, t.n_rows, t.n_cols)?),
                        None => None,
                    },
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let kv_caches = (0..cfg.n_layers)
            .map(|_| ctx.make_buffer_len(cfg.max_seq * cfg.head_dim * 4))
            .collect::<Result<Vec<_>, _>>()?;
        let arena_capacity = batch_arena_capacity(&cfg);
        let arena = Arena::new(&ctx, arena_capacity)?;
        let output_norm_buf = f32buf(&weights.output_norm)?;
        let output_w = upload(
            weights.output.wt,
            &weights.output.bytes,
            weights.output.n_rows,
            weights.output.n_cols,
        )?;
        let residency_set = pin_residency(
            &ctx,
            &resident,
            &output_norm_buf,
            &output_w,
            &kv_caches,
            &arena,
        );
        Ok(Self {
            ctx,
            cfg,
            start_layer: 0,
            weight_bytes,
            resident,
            output_norm: output_norm_buf,
            output: output_w,
            kv_caches,
            arena,
            next_pos: 0,
            pre_prev: None,
            hca_comp: Vec::new(),
            comp_latent_cache: None,
            residency_set,
        })
    }

    pub fn new_synthetic(
        ctx: MetalContext,
        cfg: Stage2Config,
        seed: u64,
    ) -> Result<Self, MetalError> {
        let weights = Stage2Weights::synthetic(&cfg, seed);
        Self::new(ctx, cfg, weights)
    }

    /// Build the runner from a GGUF inventory (`LoadedStage2`, consumed
    /// by value). Every weight is uploaded exactly once, directly from
    /// its shard file into its final page-aligned `MTLBuffer`; 3-D
    /// expert tensors become one shared buffer with per-expert
    /// `byte_offset` views. No host `Vec` copy of the weights is ever
    /// materialized, so the post-load `MemoryGuard` check below runs
    /// with only the GPU buffers (plus kilobyte-scale norm vectors)
    /// alive.
    pub fn new_from_loaded(
        ctx: MetalContext,
        loaded: LoadedStage2,
        cfg: Stage2Config,
    ) -> Result<Self, MetalError> {
        cfg.validate()?;
        let weight_bytes = loaded.buffered_bytes as usize;
        let need = |name: &str| -> Result<&crate::gguf_stage2::LoadedTensor, MetalError> {
            loaded
                .get(name)
                .ok_or_else(|| MetalError::invalid(format!("from_loaded: missing {name}")))
        };
        let wt_of = |ty: u32| -> Result<QuantType, MetalError> {
            Ok(match ty {
                0 => QuantType::F32,
                8 => QuantType::Q8_0,
                13 => QuantType::Q5_K,
                14 => QuantType::Q6_K,
                16 => QuantType::IQ2_XXS,
                18 => QuantType::IQ3_XXS,
                22 => QuantType::IQ2_S,
                30 => QuantType::BF16,
                other => {
                    return Err(MetalError::invalid(format!(
                        "GGUF type {other} is not executable by this crate"
                    )));
                }
            })
        };
        let upload = |name: &str, rows: usize, cols: usize| -> Result<ResidentWeight, MetalError> {
            let d = need(name)?;
            let (r, c) = d
                .matrix_shape()
                .ok_or_else(|| MetalError::invalid(format!("{name}: not a matrix")))?;
            if (r, c) != (rows, cols) {
                return Err(MetalError::invalid(format!(
                    "{name}: shape {r}x{c} != {rows}x{cols}"
                )));
            }
            ResidentWeight::upload_file(
                &ctx,
                &d.path,
                d.file_offset,
                d.nbytes,
                wt_of(d.ty)?,
                rows,
                cols,
            )
        };
        let f32buf = |name: &str, len: usize| -> Result<crate::ffi::Buffer, MetalError> {
            let v = loaded.f32(name)?;
            if v.len() != len {
                return Err(MetalError::invalid(format!(
                    "{name}: len {} != {len}",
                    v.len()
                )));
            }
            ctx.make_buffer(&f32_bytes(&v))
        };
        let f32vec = |name: &str, len: usize| -> Result<Vec<f32>, MetalError> {
            let v = loaded.f32(name)?;
            if v.len() != len {
                return Err(MetalError::invalid(format!(
                    "{name}: len {} != {len}",
                    v.len()
                )));
            }
            Ok(v)
        };
        // 3-D expert tensor -> one buffer, n_experts offset views.
        let expert_stack =
            |name: &str, rows: usize, cols: usize| -> Result<Vec<ResidentWeight>, MetalError> {
                let d = need(name)?;
                if d.shape.len() != 3
                    || d.shape[0] as usize != cols
                    || d.shape[1] as usize != rows
                    || d.shape[2] as usize != cfg.n_experts
                {
                    return Err(MetalError::invalid(format!(
                        "{name}: expert shape {:?} != [cols={cols}, rows={rows}, experts={}]",
                        d.shape, cfg.n_experts
                    )));
                }
                ResidentWeight::upload_expert_stack(
                    &ctx,
                    &d.path,
                    d.file_offset,
                    d.nbytes,
                    wt_of(d.ty)?,
                    rows,
                    cols,
                    cfg.n_experts,
                )
            };
        let mut resident: Vec<ResidentLayer> = Vec::with_capacity(cfg.n_layers);
        for li in 0..cfg.n_layers {
            let il = loaded.start_layer as usize + li;
            let lw = |suffix: &str| format!("blk.{il}.{suffix}");
            let gates = expert_stack(&lw("ffn_gate_exps.weight"), cfg.n_ff, cfg.n_embd)?;
            let ups = expert_stack(&lw("ffn_up_exps.weight"), cfg.n_ff, cfg.n_embd)?;
            let downs = expert_stack(&lw("ffn_down_exps.weight"), cfg.n_embd, cfg.n_ff)?;
            resident.push(ResidentLayer {
                attn_norm: f32buf(&lw("attn_norm.weight"), cfg.n_embd)?,
                q_a: upload(&lw("attn_q_a.weight"), cfg.q_lora_rank, cfg.n_embd)?,
                q_a_norm: f32buf(&lw("attn_q_a_norm.weight"), cfg.q_lora_rank)?,
                q_b: upload(
                    &lw("attn_q_b.weight"),
                    cfg.n_head * cfg.head_dim,
                    cfg.q_lora_rank,
                )?,
                attn_kv: upload(&lw("attn_kv.weight"), cfg.head_dim, cfg.n_embd)?,
                kv_a_norm: f32buf(&lw("attn_kv_a_norm.weight"), cfg.head_dim)?,
                sinks: f32buf(&lw("attn_sinks.weight"), cfg.n_head)?,
                wo_a: upload(
                    &lw("attn_output_a.weight"),
                    cfg.o_groups * cfg.o_lora_rank,
                    (cfg.n_head / cfg.o_groups) * cfg.head_dim,
                )?,
                wo_b: upload(
                    &lw("attn_output_b.weight"),
                    cfg.n_embd,
                    cfg.o_groups * cfg.o_lora_rank,
                )?,
                ffn_norm: f32buf(&lw("ffn_norm.weight"), cfg.n_embd)?,
                router: upload(&lw("ffn_gate_inp.weight"), cfg.n_experts, cfg.n_embd)?,
                router_bias: f32vec(&lw("exp_probs_b.bias"), cfg.n_experts)?,
                gate_shexp: upload(&lw("ffn_gate_shexp.weight"), cfg.n_ff, cfg.n_embd)?,
                up_shexp: upload(&lw("ffn_up_shexp.weight"), cfg.n_ff, cfg.n_embd)?,
                down_shexp: upload(&lw("ffn_down_shexp.weight"), cfg.n_embd, cfg.n_ff)?,
                experts: gates
                    .into_iter()
                    .zip(ups)
                    .zip(downs)
                    .map(|((g, u), d)| (g, u, d))
                    .collect(),
                hc_attn_fn: upload(
                    &lw("hc_attn_fn.weight"),
                    hc_mix_dim(cfg.hc),
                    cfg.hc * cfg.n_embd,
                )?,
                hc_attn_scale: f32vec(&lw("hc_attn_scale.weight"), 3)?,
                hc_attn_base: f32vec(&lw("hc_attn_base.weight"), hc_mix_dim(cfg.hc))?,
                hc_ffn_fn: upload(
                    &lw("hc_ffn_fn.weight"),
                    hc_mix_dim(cfg.hc),
                    cfg.hc * cfg.n_embd,
                )?,
                hc_ffn_scale: f32vec(&lw("hc_ffn_scale.weight"), 3)?,
                hc_ffn_base: f32vec(&lw("hc_ffn_base.weight"), hc_mix_dim(cfg.hc))?,
                idx_qb: if cfg.hca && li == cfg.indexer_layer {
                    Some(upload(
                        &lw("indexer.attn_q_b.weight"),
                        cfg.indexer_n_head * cfg.indexer_head_dim,
                        cfg.q_lora_rank,
                    )?)
                } else {
                    None
                },
                idx_proj: if cfg.hca && li == cfg.indexer_layer {
                    Some(upload(
                        &lw("indexer.proj.weight"),
                        cfg.indexer_n_head,
                        cfg.n_embd,
                    )?)
                } else {
                    None
                },
            });
        }
        let kv_caches = (0..cfg.n_layers)
            .map(|_| ctx.make_buffer_len(cfg.max_seq * cfg.head_dim * 4))
            .collect::<Result<Vec<_>, _>>()?;
        let arena_capacity = batch_arena_capacity(&cfg);
        let arena = Arena::new(&ctx, arena_capacity)?;
        let output_norm_buf = f32buf("output_norm.weight", cfg.n_embd)?;
        let output_w = upload("output.weight", cfg.vocab, cfg.n_embd)?;
        let residency_set = pin_residency(
            &ctx,
            &resident,
            &output_norm_buf,
            &output_w,
            &kv_caches,
            &arena,
        );
        // `loaded` (descriptors only) is dropped here; the guard below
        // measures the single-copy steady state.
        let snap = ctx.memory_snapshot();
        eprintln!(
            "stage2: device={} weights={weight_bytes} bytes kv={} bytes phys_footprint={:?} metal_allocated={} recommended={}",
            ctx.device_name(),
            cfg.n_layers * cfg.max_seq * cfg.head_dim * 4,
            snap.phys_footprint,
            snap.metal_allocated,
            snap.recommended_max_working_set
        );
        ctx.check_phys_footprint_budget(snap.recommended_max_working_set.saturating_mul(9) / 10)?;
        Ok(Self {
            ctx,
            cfg,
            start_layer: loaded.start_layer as usize,
            weight_bytes,
            resident,
            output_norm: output_norm_buf,
            output: output_w,
            kv_caches,
            arena,
            next_pos: 0,
            pre_prev: None,
            hca_comp: Vec::new(),
            comp_latent_cache: None,
            residency_set,
        })
    }

    pub fn config(&self) -> &Stage2Config {
        &self.cfg
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    pub fn kv_len(&self) -> usize {
        self.next_pos
    }

    /// Committed size of the residency set pinning weights + KV, or
    /// `None` when the device could not provide one.
    pub fn residency_allocated_size(&self) -> Option<u64> {
        self.residency_set
            .as_ref()
            .map(crate::ffi::residency_set_allocated_size)
    }

    pub fn reset(&mut self) {
        let zeros = vec![0u8; self.cfg.max_seq * self.cfg.head_dim * 4];
        for kv in &self.kv_caches {
            self.ctx.buffer_write(kv, &zeros, 0).expect("kv reset");
        }
        self.next_pos = 0;
        self.pre_prev = None;
        self.hca_comp.clear();
        self.comp_latent_cache = None;
    }

    /// gemm_resident from an arena f32 slice, converting the activation to
    /// BF16 bytes in a scratch arena slice when the weight is BF16 (the
    /// real indexer path). Quant weights already read the slice back.
    fn gemm_resident_from_f32(
        &mut self,
        w: &ResidentWeight,
        x_off: usize,
        y_off: usize,
        n_cols: usize,
    ) -> Result<(), MetalError> {
        if w.wt == QuantType::BF16 {
            let arena_buf = self.arena.buffer().clone();
            let xv = self.read_f32(&arena_buf, x_off, n_cols)?;
            let xb: Vec<u8> = xv
                .iter()
                .flat_map(|&v| crate::fp16::f32_to_bf16_bits(v).to_le_bytes())
                .collect();
            let scratch = self.arena.alloc(xb.len(), 16)?;
            self.ctx.buffer_write(&arena_buf, &xb, scratch.offset)?;
            gemm_resident(
                &self.ctx,
                w,
                &arena_buf,
                scratch.offset,
                1,
                &arena_buf,
                y_off,
                &mut self.arena,
            )
        } else {
            gemm_resident(
                &self.ctx,
                w,
                &self.arena.buffer().clone(),
                x_off,
                1,
                &self.arena.buffer().clone(),
                y_off,
                &mut self.arena,
            )
        }
    }

    fn read_f32(
        &self,
        buf: &crate::ffi::Buffer,
        off: usize,
        len: usize,
    ) -> Result<Vec<f32>, MetalError> {
        let mut bytes = vec![0u8; len * 4];
        self.ctx.buffer_read(buf, &mut bytes, off)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from_le_bytes(*c)))
            .collect())
    }

    fn write_f32(&self, buf: &crate::ffi::Buffer, off: usize, v: &[f32]) -> Result<(), MetalError> {
        self.ctx.buffer_write(buf, &f32_bytes(v), off)
    }

    fn arena_alloc(&mut self, floats: usize) -> Result<crate::arena::ArenaSlice, MetalError> {
        self.arena.alloc(floats * 4, 16)
    }

    /// True when `w` consumes a Q8_K-family activation (GPU-quantizable).
    fn needs_q8k(w: &ResidentWeight) -> bool {
        matches!(
            w.wt,
            QuantType::Q5_K
                | QuantType::Q6_K
                | QuantType::IQ2_XXS
                | QuantType::IQ3_XXS
                | QuantType::IQ2_S
        )
    }

    /// GEMM from `cur` into `y_off` on `batch`, reusing a pre-quantized
    /// activation when one is supplied and the weight is Q8_K-family;
    /// otherwise quantizes (GPU) or dispatches directly.
    #[allow(clippy::too_many_arguments)]
    fn gemm_from_cur_batch(
        ctx: &MetalContext,
        batch: &Batch,
        w: &ResidentWeight,
        arena_buf: &crate::ffi::Buffer,
        cur_off: usize,
        y_off: usize,
        cur_q: Option<&QuantizedAct>,
        arena: &mut Arena,
        m: usize,
    ) -> Result<(), MetalError> {
        if let Some(act) = cur_q {
            if Self::needs_q8k(w) {
                debug_assert_eq!(act.m, m);
                return gemm_resident_q8k(batch, w, act, arena, arena_buf, y_off);
            }
        }
        gemm_resident_dispatch(
            ctx, batch, w, arena_buf, cur_off, m, arena_buf, y_off, arena,
        )
    }

    /// Encode `rmsnorm(inp) -> hc_fn GEMM` into `batch`, then commit,
    /// read the mixes row, and finish affine/sinkhorn on the host.
    /// The caller may encode a producer kernel (e.g. `hc_post`) into
    /// the same batch first; `inp_slice` must be its output. Takes the
    /// runner's fields directly: `batch` borrows `&ctx`, so a `&mut
    /// self` receiver would conflict with the caller's batch.
    #[allow(clippy::too_many_arguments)]
    fn hc_mixes_tail(
        ctx: &MetalContext,
        arena: &mut Arena,
        cfg: Stage2Config,
        batch: Batch,
        inp_slice: crate::arena::ArenaSlice,
        fn_w: &ResidentWeight,
        scale: &[f32],
        base: &[f32],
    ) -> Result<Mixes3, MetalError> {
        let (hc, n_embd, eps, hc_eps, sinkhorn_iters) =
            (cfg.hc, cfg.n_embd, cfg.eps, cfg.hc_eps, cfg.sinkhorn_iters);
        let arena_buf = arena.buffer().clone();
        let normed = arena.alloc(hc * n_embd * 4, 16)?;
        let row = arena.alloc(hc_mix_dim(hc) * 4, 16)?;
        rmsnorm_into_dispatch(
            &batch,
            &arena_buf,
            inp_slice.offset,
            &arena_buf,
            normed.offset,
            hc * n_embd,
            1,
            eps,
        )?;
        gemm_resident_dispatch(
            ctx,
            &batch,
            fn_w,
            &arena_buf,
            normed.offset,
            1,
            &arena_buf,
            row.offset,
            arena,
        )?;
        batch.commit()?;
        let mut bytes = vec![0u8; hc_mix_dim(hc) * 4];
        ctx.buffer_read(&arena_buf, &mut bytes, row.offset)?;
        let row_host: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from_le_bytes(*c)))
            .collect();
        let mixes = hc_mixes_from_row(&row_host, hc, scale, base, hc_eps, sinkhorn_iters)?;
        Ok((mixes.pre, mixes.post, mixes.comb))
    }

    /// HC mixes for one token via GPU hc_fn GEMM + CPU affine/sinkhorn.
    fn hc_mixes_gpu(
        &mut self,
        inp_slice: crate::arena::ArenaSlice,
        fn_w: &ResidentWeight,
        scale: &[f32],
        base: &[f32],
    ) -> Result<Mixes3, MetalError> {
        let batch = Batch::begin(&self.ctx)?;
        Self::hc_mixes_tail(
            &self.ctx,
            &mut self.arena,
            self.cfg,
            batch,
            inp_slice,
            fn_w,
            scale,
            base,
        )
    }

    /// `hc_post` fused with the following layer's FFN mixes: one batch
    /// encodes `hc_post -> rmsnorm -> hc_fn GEMM`, one commit, one
    /// host read. `post`/`comb` must already be staged in the arena.
    #[allow(clippy::too_many_arguments)]
    fn hc_post_then_mixes(
        &mut self,
        x_slice: crate::arena::ArenaSlice,
        residual: crate::arena::ArenaSlice,
        post: crate::arena::ArenaSlice,
        comb: crate::arena::ArenaSlice,
        out: crate::arena::ArenaSlice,
        fn_w: &ResidentWeight,
        scale: &[f32],
        base: &[f32],
    ) -> Result<Mixes3, MetalError> {
        let arena_buf = self.arena.buffer().clone();
        let (n_embd, hc) = (self.cfg.n_embd, self.cfg.hc);
        let batch = Batch::begin(&self.ctx)?;
        hc_post_into_dispatch(
            &batch,
            &arena_buf,
            x_slice.offset,
            &arena_buf,
            residual.offset,
            &arena_buf,
            post.offset,
            &arena_buf,
            comb.offset,
            &arena_buf,
            out.offset,
            n_embd,
            hc,
            1,
        )?;
        Self::hc_mixes_tail(
            &self.ctx,
            &mut self.arena,
            self.cfg,
            batch,
            out,
            fn_w,
            scale,
            base,
        )
    }

    /// Batch HC mixes: `rmsnorm(inp) -> hc_fn GEMM` over all `nt`
    /// tokens in one batch, then affine/sinkhorn per token on the host.
    /// `inp_slice` holds `[n_embd, hc, nt]`; its rows are contiguous
    /// `[nt * hc, n_embd]` segments, so the rmsnorm `rows` form applies
    /// directly and the normed buffer is already `[nt, hc * n_embd]`
    /// for the `m = nt` GEMM. Returns `(pre, post, comb)` in the
    /// `[hc, nt]` / `[(dst * hc + src), nt]` kernel layouts.
    #[allow(clippy::too_many_arguments)]
    fn hc_mixes_batch_tail(
        ctx: &MetalContext,
        arena: &mut Arena,
        cfg: Stage2Config,
        batch: Batch,
        inp_slice: crate::arena::ArenaSlice,
        fn_w: &ResidentWeight,
        scale: &[f32],
        base: &[f32],
        nt: usize,
    ) -> Result<Mixes3, MetalError> {
        let (hc, n_embd, eps, hc_eps, sinkhorn_iters) =
            (cfg.hc, cfg.n_embd, cfg.eps, cfg.hc_eps, cfg.sinkhorn_iters);
        let arena_buf = arena.buffer().clone();
        let normed = arena.alloc(nt * hc * n_embd * 4, 16)?;
        let row = arena.alloc(nt * hc_mix_dim(hc) * 4, 16)?;
        // One RMS over the whole `[hc, n_embd]` vector per token: the
        // arena layout `[n_embd, hc, nt]` keeps each token's vector
        // contiguous (length `hc * n_embd`), so rows = nt.
        rmsnorm_into_dispatch(
            &batch,
            &arena_buf,
            inp_slice.offset,
            &arena_buf,
            normed.offset,
            hc * n_embd,
            nt,
            eps,
        )?;
        gemm_resident_dispatch(
            ctx,
            &batch,
            fn_w,
            &arena_buf,
            normed.offset,
            nt,
            &arena_buf,
            row.offset,
            arena,
        )?;
        batch.commit()?;
        let mut bytes = vec![0u8; nt * hc_mix_dim(hc) * 4];
        ctx.buffer_read(&arena_buf, &mut bytes, row.offset)?;
        let rows_host: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from_le_bytes(*c)))
            .collect();
        let mut pre = vec![0.0f32; hc * nt];
        let mut post = vec![0.0f32; hc * nt];
        let mut comb = vec![0.0f32; hc * hc * nt];
        for t in 0..nt {
            let mixes = hc_mixes_from_row(
                &rows_host[t * hc_mix_dim(hc)..(t + 1) * hc_mix_dim(hc)],
                hc,
                scale,
                base,
                hc_eps,
                sinkhorn_iters,
            )?;
            for h in 0..hc {
                pre[h * nt + t] = mixes.pre[h];
                post[h * nt + t] = mixes.post[h];
            }
            for dst in 0..hc {
                for src in 0..hc {
                    comb[(dst * hc + src) * nt + t] = mixes.comb[dst * hc + src];
                }
            }
        }
        Ok((pre, post, comb))
    }

    /// Batch `hc_post` fused with the following FFN mixes (see
    /// `hc_post_then_mixes`); `nt`-token form.
    #[allow(clippy::too_many_arguments)]
    fn hc_post_then_mixes_batch(
        &mut self,
        x_slice: crate::arena::ArenaSlice,
        residual: crate::arena::ArenaSlice,
        post: crate::arena::ArenaSlice,
        comb: crate::arena::ArenaSlice,
        out: crate::arena::ArenaSlice,
        fn_w: &ResidentWeight,
        scale: &[f32],
        base: &[f32],
        nt: usize,
    ) -> Result<Mixes3, MetalError> {
        let arena_buf = self.arena.buffer().clone();
        let (n_embd, hc) = (self.cfg.n_embd, self.cfg.hc);
        let batch = Batch::begin(&self.ctx)?;
        hc_post_into_dispatch(
            &batch,
            &arena_buf,
            x_slice.offset,
            &arena_buf,
            residual.offset,
            &arena_buf,
            post.offset,
            &arena_buf,
            comb.offset,
            &arena_buf,
            out.offset,
            n_embd,
            hc,
            nt,
        )?;
        Self::hc_mixes_batch_tail(
            &self.ctx,
            &mut self.arena,
            self.cfg,
            batch,
            out,
            fn_w,
            scale,
            base,
            nt,
        )
    }

    /// `gemm_resident` from an arena f32 slice for `nt` rows, converting
    /// to BF16 bytes when the weight is BF16 (real indexer path).
    fn gemm_resident_from_f32_batch(
        &mut self,
        w: &ResidentWeight,
        x_off: usize,
        y_off: usize,
        n_cols: usize,
        nt: usize,
    ) -> Result<(), MetalError> {
        if w.wt == QuantType::BF16 {
            let arena_buf = self.arena.buffer().clone();
            let xv = self.read_f32(&arena_buf, x_off, nt * n_cols)?;
            let xb: Vec<u8> = xv
                .iter()
                .flat_map(|&v| crate::fp16::f32_to_bf16_bits(v).to_le_bytes())
                .collect();
            let scratch = self.arena.alloc(xb.len(), 16)?;
            self.ctx.buffer_write(&arena_buf, &xb, scratch.offset)?;
            gemm_resident(
                &self.ctx,
                w,
                &arena_buf,
                scratch.offset,
                nt,
                &arena_buf,
                y_off,
                &mut self.arena,
            )
        } else {
            gemm_resident(
                &self.ctx,
                w,
                &self.arena.buffer().clone(),
                x_off,
                nt,
                &self.arena.buffer().clone(),
                y_off,
                &mut self.arena,
            )
        }
    }

    /// Build a `StepOutput` from one token's full logits via the GPU
    /// top-k (same construction as the tail of `step_impl`).
    fn step_output_from_logits(
        &self,
        logits: &[f32],
        k: usize,
        compute_us: u64,
        topk_us: u64,
        timing: StepTiming,
    ) -> Result<StepOutput, MetalError> {
        let t_topk = Instant::now();
        let (ids, values) = crate::kernels::topk(&self.ctx, logits, k)?;
        let topk_us = topk_us.max(t_topk.elapsed().as_micros() as u64);
        let selected_token = ids
            .first()
            .copied()
            .unwrap_or_else(|| argmax(logits).unwrap_or(0));
        let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|&v| (v - m).exp()).sum();
        let lse = m + sum.ln();
        let logprobs: Vec<f32> = ids.iter().map(|&i| logits[i as usize] - lse).collect();
        Ok(StepOutput {
            selected_token,
            ids,
            logits: values,
            logprobs,
            full_logits: Some(logits.to_vec()),
            compute_us,
            topk_us,
            timing,
        })
    }

    /// One decode step. `pos` must equal `kv_len()` (or 0 to reset first).
    /// HCA configs require `hca` (one Layer-20 comp row per token at
    /// ratio 1); window configs require `hca == None`.
    pub fn step(
        &mut self,
        hidden: &[f32],
        hc_residual: Option<&[f32]>,
        pos: usize,
        k: usize,
        full_logits: bool,
        hca: Option<&HcaStep<'_>>,
    ) -> Result<StepOutput, MetalError> {
        self.step_with_pre_prev(hidden, hc_residual, pos, k, full_logits, hca, None)
    }

    /// `step` with an explicit first-layer `pre_prev` (the previous
    /// layer's FFN pre-mix, deepseek41.cpp:1044). In a split forward the
    /// first Stage-2 layer (L33) must collapse with the Stage-1 layer-32
    /// FFN pre-mix, NOT the layer-0 identity copy: `pre_prev_in`, when
    /// supplied, is used for layer 0 only; layers 1.. chain the runner's
    /// own previous-layer FFN pre-mixes as before. When `None`, the
    /// legacy behavior applies (chained `self.pre_prev`, identity copy
    /// at pos 0) — correct only for a stack starting at layer 0.
    #[allow(clippy::too_many_arguments)] // step signature + pre_prev_in
    pub fn step_with_pre_prev(
        &mut self,
        hidden: &[f32],
        hc_residual: Option<&[f32]>,
        pos: usize,
        k: usize,
        full_logits: bool,
        hca: Option<&HcaStep<'_>>,
        pre_prev_in: Option<&[f32]>,
    ) -> Result<StepOutput, MetalError> {
        self.step_impl(
            hidden,
            hc_residual,
            pos,
            k,
            full_logits,
            hca,
            None,
            pre_prev_in,
        )
    }

    /// `step` plus capture of the `--bisect` intermediates (see
    /// `BisectTrace`). Numerically identical to `step` except the head
    /// collapse/norm runs as two `dispatch_sync` calls instead of the
    /// MTLEvent split, so `final_cur` (pre-norm) can be read back.
    pub fn step_traced(
        &mut self,
        hidden: &[f32],
        hc_residual: Option<&[f32]>,
        pos: usize,
        k: usize,
        full_logits: bool,
        hca: Option<&HcaStep<'_>>,
    ) -> Result<(StepOutput, BisectTrace), MetalError> {
        self.step_traced_with_pre_prev(hidden, hc_residual, pos, k, full_logits, hca, None)
    }

    /// `step_traced` with an explicit first-layer `pre_prev` (see
    /// `step_with_pre_prev`).
    #[allow(clippy::too_many_arguments)] // step signature + pre_prev_in
    pub fn step_traced_with_pre_prev(
        &mut self,
        hidden: &[f32],
        hc_residual: Option<&[f32]>,
        pos: usize,
        k: usize,
        full_logits: bool,
        hca: Option<&HcaStep<'_>>,
        pre_prev_in: Option<&[f32]>,
    ) -> Result<(StepOutput, BisectTrace), MetalError> {
        let mut trace = BisectTrace::default();
        let out = self.step_impl(
            hidden,
            hc_residual,
            pos,
            k,
            full_logits,
            hca,
            Some(&mut trace),
            pre_prev_in,
        )?;
        Ok((out, trace))
    }

    /// Chunked prefill: `nt` consecutive tokens starting at
    /// `pos == kv_len()`, in one batched forward.
    ///
    /// Layouts: `hidden` is token-major `[nt, n_embd]`;
    /// `hc_residual` (when supplied) is token-major
    /// `[nt, hc, n_embd]`; `pre_prev_in` is `[hc, nt]`
    /// (`weights[h * nt + t]`, the `hc_pre` kernel layout) holding
    /// one first-layer pre-mix per token; `hca.rows` is `[nt,
    /// comp_dim]` and `hca.topk32` is the *union* over the batch
    /// (per-token visibility `j < pos + 1` is enforced by the
    /// attention kernel / indexer scoring).
    ///
    /// `return_all_logits == true` computes the LM head for every
    /// token (`outputs[b].full_logits` is `Some`); `false` runs the
    /// head only for token `nt - 1` (earlier outputs have empty
    /// `ids`/`logits`/`logprobs` and `full_logits == None`).
    ///
    /// `nt == 1` delegates to `step_with_pre_prev` untouched.
    /// `nt > 1` without `pre_prev_in` falls back to `nt` sequential
    /// `step_impl` calls: layer 0's pre for token `b` is token
    /// `b - 1`'s last-layer FFN pre-mix, which only exists after
    /// token `b - 1` has run, so a layer-batched forward cannot
    /// know it ahead of time. With `pre_prev_in` covering all `nt`
    /// tokens the batched path runs: dense projections as `m = nt`
    /// GEMMs, causal attention in one command buffer per phase,
    /// routed experts grouped by `expert_id`, and `nt`-token
    /// `hc_pre`/`hc_post`/mixes. `self.pre_prev` ends as the last
    /// token's last-layer FFN pre-mix and `kv_len` advances by `nt`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch(
        &mut self,
        hidden: &[f32],
        hc_residual: Option<&[f32]>,
        pos: usize,
        nt: usize,
        k: usize,
        return_all_logits: bool,
        hca: Option<&HcaStep<'_>>,
        pre_prev_in: Option<&[f32]>,
    ) -> Result<Vec<StepOutput>, MetalError> {
        let cfg = self.cfg;
        if nt == 0 || nt > MAX_BATCH_NT {
            return Err(MetalError::invalid(format!(
                "step_batch: nt {nt} out of range 1..={MAX_BATCH_NT}"
            )));
        }
        if nt == 1 {
            return Ok(vec![self.step_with_pre_prev(
                hidden,
                hc_residual,
                pos,
                k,
                return_all_logits,
                hca,
                pre_prev_in,
            )?]);
        }
        if pre_prev_in.is_none() {
            // Sequential fallback (see the doc comment): each token
            // chains its layer-0 pre from the previous token through
            // `self.pre_prev`, exactly as `step` does.
            let comp_dim = if cfg.hca {
                hca.ok_or_else(|| MetalError::invalid("step_batch: HCA config needs HcaStep"))?
                    .comp_dim
            } else {
                0
            };
            let mut outputs = Vec::with_capacity(nt);
            for b in 0..nt {
                let hidden_b = &hidden[b * cfg.n_embd..(b + 1) * cfg.n_embd];
                let resid_b =
                    hc_residual.map(|r| &r[b * cfg.hc * cfg.n_embd..(b + 1) * cfg.hc * cfg.n_embd]);
                let hca_b = hca.map(|step| HcaStep {
                    rows: &step.rows[b * comp_dim..(b + 1) * comp_dim],
                    comp_dim: step.comp_dim,
                    topk32: step.topk32,
                    cand: step.cand,
                });
                let mut out = self.step_impl(
                    hidden_b,
                    resid_b,
                    pos + b,
                    k,
                    return_all_logits || b + 1 == nt,
                    hca_b.as_ref(),
                    None,
                    None,
                )?;
                if !return_all_logits && b + 1 < nt {
                    out.ids.clear();
                    out.logits.clear();
                    out.logprobs.clear();
                    out.full_logits = None;
                }
                outputs.push(out);
            }
            return Ok(outputs);
        }
        self.step_batch_impl(
            hidden,
            hc_residual,
            pos,
            nt,
            k,
            return_all_logits,
            hca,
            pre_prev_in,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_batch_impl(
        &mut self,
        hidden: &[f32],
        hc_residual: Option<&[f32]>,
        pos: usize,
        nt: usize,
        k: usize,
        return_all_logits: bool,
        hca: Option<&HcaStep<'_>>,
        pre_prev_in: Option<&[f32]>,
    ) -> Result<Vec<StepOutput>, MetalError> {
        let t0 = Instant::now();
        let mut timing = StepTiming::default();
        macro_rules! add_us {
            ($field:ident, $start:ident) => {
                timing.$field += $start.elapsed().as_micros() as u64;
            };
        }
        let cfg = self.cfg;
        let pre_prev_in = pre_prev_in.ok_or_else(|| {
            MetalError::invalid("step_batch_impl: pre_prev_in required for nt > 1")
        })?;
        if pre_prev_in.len() != nt * cfg.hc {
            return Err(MetalError::bad_shape(
                "step_batch pre_prev_in",
                pre_prev_in.len(),
                nt * cfg.hc,
            ));
        }
        if hidden.len() != nt * cfg.n_embd {
            return Err(MetalError::bad_shape(
                "step_batch hidden",
                hidden.len(),
                nt * cfg.n_embd,
            ));
        }
        if let Some(r) = hc_residual {
            if r.len() != nt * cfg.hc * cfg.n_embd {
                return Err(MetalError::bad_shape(
                    "step_batch hc_residual",
                    r.len(),
                    nt * cfg.hc * cfg.n_embd,
                ));
            }
        }
        if k == 0 || k > 16 {
            return Err(MetalError::invalid("step_batch: k must be 1..=16"));
        }
        if pos == 0 && self.next_pos != 0 {
            self.reset();
        }
        if pos != self.next_pos {
            return Err(MetalError::invalid(format!(
                "step_batch: pos {pos} != kv_len {}",
                self.next_pos
            )));
        }
        if pos + nt > cfg.max_seq {
            return Err(MetalError::invalid("step_batch: pos + nt > max_seq"));
        }
        self.arena.rewind();
        let arena_buf = self.arena.buffer().clone();
        // HCA comp rows: append the whole chunk first; per-token
        // visibility is enforced by the batch attention kernel.
        let mut comp_latent = None;
        let mut comp_dim = 0usize;
        let mut n_comp_total = 0usize;
        if cfg.hca {
            let step =
                hca.ok_or_else(|| MetalError::invalid("step_batch: HCA config needs HcaStep"))?;
            if step.comp_dim != cfg.head_dim + cfg.indexer_head_dim
                || step.rows.len() != nt * step.comp_dim
            {
                return Err(MetalError::invalid(
                    "step_batch: HCA step comp_dim/rows mismatch",
                ));
            }
            comp_dim = step.comp_dim;
            self.hca_comp.extend_from_slice(step.rows);
            n_comp_total = self.hca_comp.len() / comp_dim;
            let slice = self.arena.alloc(n_comp_total * cfg.head_dim * 4, 16)?;
            let latent: Vec<f32> = (0..n_comp_total)
                .flat_map(|j| self.hca_comp[j * comp_dim..j * comp_dim + cfg.head_dim].to_vec())
                .collect();
            self.write_f32(&arena_buf, slice.offset, &latent)?;
            self.comp_latent_cache = Some((slice.offset, n_comp_total));
            comp_latent = Some(slice);
        }
        // Residual source (token-major) for the transpose below,
        // allocated before the persistent batch slices.
        let resid_src = match hc_residual {
            Some(r) => {
                let s = self.arena_alloc(nt * cfg.hc * cfg.n_embd)?;
                self.write_f32(&arena_buf, s.offset, r)?;
                Some(s)
            }
            None => None,
        };
        // Persistent batch scratch (all `nt`-row forms). `comp_latent`
        // and `resid_src` were allocated above, before these slices.
        let inp = self.arena_alloc(nt * cfg.hc * cfg.n_embd)?;
        let inp2 = self.arena_alloc(nt * cfg.hc * cfg.n_embd)?;
        let cur = self.arena_alloc(nt * cfg.n_embd)?;
        let attn_out = self.arena_alloc(nt * cfg.n_embd)?;
        let gate = self.arena_alloc(nt * cfg.n_ff)?;
        let up = self.arena_alloc(nt * cfg.n_ff)?;
        let act = self.arena_alloc(nt * cfg.n_ff)?;
        // `down` doubles as the moe_out accumulator (shared down,
        // then routed `axpy_rows` additions).
        let down = self.arena_alloc(nt * cfg.n_embd)?;
        let attn_raw = self.arena_alloc(nt * cfg.n_head * cfg.head_dim)?;
        let oa2d = self.arena_alloc(nt * cfg.o_groups * cfg.o_lora_rank)?;
        let qr = self.arena_alloc(nt * cfg.q_lora_rank)?;
        let kv_row = self.arena_alloc(nt * cfg.head_dim)?;
        let router_logits = self.arena_alloc(nt * cfg.n_experts)?;
        let pre_s = self.arena_alloc(cfg.hc * nt)?;
        let post_s = self.arena_alloc(cfg.hc * nt)?;
        let comb_s = self.arena_alloc(cfg.hc * cfg.hc * nt)?;
        if let Some(s) = resid_src {
            transpose_residual_dispatch(
                &self.ctx, &arena_buf, s.offset, &arena_buf, inp.offset, cfg.n_embd, cfg.hc, nt,
            )?;
        } else {
            // [n_embd, hc, nt] directly from token-major hidden:
            // element (e, h, t) lives at e + h * n_embd + t * hc * n_embd.
            let residual: Vec<f32> = (0..nt)
                .flat_map(|t| {
                    (0..cfg.hc).flat_map(move |_| {
                        hidden[t * cfg.n_embd..(t + 1) * cfg.n_embd].iter().copied()
                    })
                })
                .collect();
            self.write_f32(&arena_buf, inp.offset, &residual)?;
        }
        let base = self.arena.used();
        let router_biases: Vec<Vec<f32>> = self
            .resident
            .iter()
            .map(|l| l.router_bias.clone())
            .collect();
        let kq_scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let mut caches_all: Vec<f32> = Vec::with_capacity(nt * cfg.n_rot);
        for b in 0..nt {
            caches_all.extend_from_slice(&rope_cache_cfg(&cfg, pos + b));
        }
        let mut pre_prev_all: Vec<f32> = pre_prev_in.to_vec();
        let mut last_ffn_pre_all: Vec<f32> = Vec::new();
        let mut indexer_topk: Option<Vec<Vec<u32>>> = None;

        for li in 0..self.resident.len() {
            if li > 0 {
                self.arena.rewind_to(base);
            }
            let layer = self.resident[li].clone();
            let kv_cache = self.kv_caches[li].clone();
            let hc_phase = Instant::now();
            let (attn_pre, attn_post, attn_comb) = Self::hc_mixes_batch_tail(
                &self.ctx,
                &mut self.arena,
                cfg,
                Batch::begin(&self.ctx)?,
                inp,
                &layer.hc_attn_fn,
                &layer.hc_attn_scale,
                &layer.hc_attn_base,
                nt,
            )?;
            self.write_f32(&arena_buf, post_s.offset, &attn_post)?;
            self.write_f32(&arena_buf, comb_s.offset, &attn_comb)?;
            self.write_f32(&arena_buf, pre_s.offset, &pre_prev_all)?;
            add_us!(hc_us, hc_phase);
            let attn_phase = Instant::now();
            let attn_batch = Batch::begin(&self.ctx)?;
            hc_pre_into_dispatch(
                &attn_batch,
                &arena_buf,
                inp.offset,
                &arena_buf,
                pre_s.offset,
                &arena_buf,
                cur.offset,
                cfg.n_embd,
                cfg.hc,
                nt,
            )?;
            rmsnorm_weighted_into_dispatch(
                &attn_batch,
                &arena_buf,
                cur.offset,
                &layer.attn_norm,
                0,
                &arena_buf,
                cur.offset,
                cfg.n_embd,
                nt,
                cfg.eps,
            )?;
            gemm_resident_dispatch(
                &self.ctx,
                &attn_batch,
                &layer.q_a,
                &arena_buf,
                cur.offset,
                nt,
                &arena_buf,
                qr.offset,
                &mut self.arena,
            )?;
            rmsnorm_weighted_into_dispatch(
                &attn_batch,
                &arena_buf,
                qr.offset,
                &layer.q_a_norm,
                0,
                &arena_buf,
                qr.offset,
                cfg.q_lora_rank,
                nt,
                cfg.eps,
            )?;
            gemm_resident_dispatch(
                &self.ctx,
                &attn_batch,
                &layer.q_b,
                &arena_buf,
                qr.offset,
                nt,
                &arena_buf,
                attn_raw.offset,
                &mut self.arena,
            )?;
            rope_batch_dispatch(
                &self.ctx,
                &attn_batch,
                &arena_buf,
                attn_raw.offset,
                cfg.head_dim,
                cfg.n_head,
                cfg.head_dim - cfg.n_rot,
                cfg.n_rot,
                &caches_all,
                false,
                &mut self.arena,
            )?;
            gemm_resident_dispatch(
                &self.ctx,
                &attn_batch,
                &layer.attn_kv,
                &arena_buf,
                cur.offset,
                nt,
                &arena_buf,
                kv_row.offset,
                &mut self.arena,
            )?;
            rmsnorm_weighted_into_dispatch(
                &attn_batch,
                &arena_buf,
                kv_row.offset,
                &layer.kv_a_norm,
                0,
                &arena_buf,
                kv_row.offset,
                cfg.head_dim,
                nt,
                cfg.eps,
            )?;
            rope_batch_dispatch(
                &self.ctx,
                &attn_batch,
                &arena_buf,
                kv_row.offset,
                cfg.head_dim,
                1,
                cfg.head_dim - cfg.n_rot,
                cfg.n_rot,
                &caches_all,
                false,
                &mut self.arena,
            )?;
            for b in 0..nt {
                kv_append_dispatch(
                    &attn_batch,
                    &arena_buf,
                    kv_row.offset + b * cfg.head_dim * 4,
                    &kv_cache,
                    0,
                    pos + b,
                    cfg.head_dim,
                    true,
                )?;
            }
            attn_batch.commit()?;
            if cfg.hca {
                let comp_slice = comp_latent.expect("HCA comp staged");
                let step = hca.expect("validated above");
                if li == cfg.indexer_layer {
                    let (idx_qb, idx_proj) = match (&layer.idx_qb, &layer.idx_proj) {
                        (Some(a), Some(b)) => (a, b),
                        _ => {
                            return Err(MetalError::invalid(
                                "step_batch: indexer layer missing resident idx weights",
                            ))
                        }
                    };
                    let iq = self.arena_alloc(nt * cfg.indexer_n_head * cfg.indexer_head_dim)?;
                    self.gemm_resident_from_f32_batch(
                        idx_qb,
                        qr.offset,
                        iq.offset,
                        cfg.q_lora_rank,
                        nt,
                    )?;
                    rope_batch_dispatch(
                        &self.ctx,
                        &self.ctx,
                        &arena_buf,
                        iq.offset,
                        cfg.indexer_head_dim,
                        cfg.indexer_n_head,
                        cfg.indexer_head_dim - cfg.n_rot,
                        cfg.n_rot,
                        &caches_all,
                        false,
                        &mut self.arena,
                    )?;
                    let iw = self.arena_alloc(nt * cfg.indexer_n_head)?;
                    self.gemm_resident_from_f32_batch(
                        idx_proj, cur.offset, iw.offset, cfg.n_embd, nt,
                    )?;
                    let mut iw_host =
                        self.read_f32(&arena_buf, iw.offset, nt * cfg.indexer_n_head)?;
                    let scale = 1.0 / ((cfg.indexer_n_head * cfg.indexer_head_dim) as f32).sqrt();
                    for v in iw_host.iter_mut() {
                        *v *= scale;
                    }
                    let iq_host = self.read_f32(
                        &arena_buf,
                        iq.offset,
                        nt * cfg.indexer_n_head * cfg.indexer_head_dim,
                    )?;
                    let mut per_token: Vec<Vec<u32>> = Vec::with_capacity(nt);
                    for b in 0..nt {
                        let visible = (pos + b + 1).min(n_comp_total);
                        let mut scores = vec![f32::NEG_INFINITY; n_comp_total];
                        let iq_b = &iq_host[b * cfg.indexer_n_head * cfg.indexer_head_dim
                            ..(b + 1) * cfg.indexer_n_head * cfg.indexer_head_dim];
                        for j in 0..visible {
                            let krow =
                                &self.hca_comp[j * comp_dim + cfg.head_dim..(j + 1) * comp_dim];
                            let mut s = 0.0f32;
                            for h in 0..cfg.indexer_n_head {
                                let mut d = 0.0f32;
                                for (a, bb) in krow.iter().zip(
                                    &iq_b[h * cfg.indexer_head_dim..(h + 1) * cfg.indexer_head_dim],
                                ) {
                                    d += a * bb;
                                }
                                s += d.max(0.0) * iw_host[b * cfg.indexer_n_head + h];
                            }
                            scores[j] = s;
                        }
                        if !step.cand.is_empty() {
                            for (j, s) in scores.iter_mut().enumerate().take(n_comp_total) {
                                if !step.cand.contains(
                                    &(j as u32 / crate::transport::HCA_CAND_BLOCK_SIZE as u32),
                                ) {
                                    *s = f32::NEG_INFINITY;
                                }
                            }
                        }
                        let tk = top_k_indices(&scores, cfg.indexer_top_k.min(n_comp_total));
                        per_token.push(tk);
                    }
                    indexer_topk = Some(per_token);
                }
                let sel_ids_union: &[u32] = if li < cfg.indexer_layer {
                    step.topk32
                } else {
                    &[]
                };
                let mut sel = vec![0u32; nt * n_comp_total];
                for b in 0..nt {
                    if li < cfg.indexer_layer {
                        for &id in sel_ids_union {
                            if (id as usize) < n_comp_total {
                                sel[b * n_comp_total + id as usize] = 1;
                            }
                        }
                    } else {
                        let topk_b = &indexer_topk
                            .as_ref()
                            .expect("indexer layer precedes this layer")[b];
                        for &id in topk_b {
                            if (id as usize) < n_comp_total {
                                sel[b * n_comp_total + id as usize] = 1;
                            }
                        }
                    }
                }
                let sel_slice = self.arena.alloc(nt * n_comp_total * 4, 16)?;
                self.ctx.buffer_write(
                    &arena_buf,
                    &crate::context::u32_bytes(&sel),
                    sel_slice.offset,
                )?;
                let dec_t0 = Instant::now();
                let dec_batch = Batch::begin(&self.ctx)?;
                attn_decode_hca_batch_dispatch(
                    &dec_batch,
                    &arena_buf,
                    attn_raw.offset,
                    &kv_cache,
                    0,
                    &arena_buf,
                    comp_slice.offset,
                    &arena_buf,
                    sel_slice.offset,
                    &layer.sinks,
                    0,
                    &arena_buf,
                    attn_raw.offset,
                    cfg.n_head,
                    cfg.head_dim,
                    nt,
                    pos,
                    cfg.n_swa,
                    kq_scale,
                    n_comp_total,
                )?;
                dec_batch.commit()?;
                timing.attn_decode_us += dec_t0.elapsed().as_micros() as u64;
            } else {
                let dec_t0 = Instant::now();
                let dec_batch = Batch::begin(&self.ctx)?;
                attn_decode_batch_dispatch(
                    &dec_batch,
                    &arena_buf,
                    attn_raw.offset,
                    &kv_cache,
                    0,
                    &layer.sinks,
                    0,
                    &arena_buf,
                    attn_raw.offset,
                    cfg.n_head,
                    cfg.head_dim,
                    nt,
                    pos,
                    cfg.n_swa,
                    kq_scale,
                )?;
                dec_batch.commit()?;
                timing.attn_decode_us += dec_t0.elapsed().as_micros() as u64;
            }
            let hpg = cfg.n_head / cfg.o_groups;
            let oa_g = self.arena_alloc(nt * hpg * cfg.head_dim)?;
            let oa_g_out = self.arena_alloc(nt * cfg.o_lora_rank)?;
            let wo_batch = Batch::begin(&self.ctx)?;
            rope_batch_dispatch(
                &self.ctx,
                &wo_batch,
                &arena_buf,
                attn_raw.offset,
                cfg.head_dim,
                cfg.n_head,
                cfg.head_dim - cfg.n_rot,
                cfg.n_rot,
                &caches_all,
                true,
                &mut self.arena,
            )?;
            for g in 0..cfg.o_groups {
                wo_gather_dispatch(
                    &wo_batch,
                    &arena_buf,
                    attn_raw.offset,
                    &arena_buf,
                    oa_g.offset,
                    cfg.n_head,
                    cfg.head_dim,
                    nt,
                    hpg,
                    g,
                )?;
                let mut wo_a_g = layer.wo_a.clone();
                wo_a_g.n_rows = cfg.o_lora_rank;
                wo_a_g.byte_offset +=
                    g as u64 * cfg.o_lora_rank as u64 * layer.wo_a.row_bytes() as u64;
                gemm_resident_dispatch(
                    &self.ctx,
                    &wo_batch,
                    &wo_a_g,
                    &arena_buf,
                    oa_g.offset,
                    nt,
                    &arena_buf,
                    oa_g_out.offset,
                    &mut self.arena,
                )?;
                scatter_block_dispatch(
                    &wo_batch,
                    &arena_buf,
                    oa_g_out.offset,
                    &arena_buf,
                    oa2d.offset,
                    cfg.o_lora_rank,
                    nt,
                    cfg.o_groups * cfg.o_lora_rank,
                    g * cfg.o_lora_rank,
                )?;
            }
            gemm_resident_dispatch(
                &self.ctx,
                &wo_batch,
                &layer.wo_b,
                &arena_buf,
                oa2d.offset,
                nt,
                &arena_buf,
                attn_out.offset,
                &mut self.arena,
            )?;
            wo_batch.commit()?;
            add_us!(attn_us, attn_phase);
            let hc_phase = Instant::now();
            let (ffn_pre, ffn_post, ffn_comb) = self.hc_post_then_mixes_batch(
                attn_out,
                inp,
                post_s,
                comb_s,
                inp2,
                &layer.hc_ffn_fn,
                &layer.hc_ffn_scale,
                &layer.hc_ffn_base,
                nt,
            )?;
            self.write_f32(&arena_buf, pre_s.offset, &attn_pre)?;
            let ffn_batch = Batch::begin(&self.ctx)?;
            hc_pre_into_dispatch(
                &ffn_batch,
                &arena_buf,
                inp2.offset,
                &arena_buf,
                pre_s.offset,
                &arena_buf,
                cur.offset,
                cfg.n_embd,
                cfg.hc,
                nt,
            )?;
            rmsnorm_weighted_into_dispatch(
                &ffn_batch,
                &arena_buf,
                cur.offset,
                &layer.ffn_norm,
                0,
                &arena_buf,
                cur.offset,
                cfg.n_embd,
                nt,
                cfg.eps,
            )?;
            ffn_batch.commit()?;
            add_us!(hc_us, hc_phase);
            let router_phase = Instant::now();
            let router_batch = Batch::begin(&self.ctx)?;
            gemm_resident_dispatch(
                &self.ctx,
                &router_batch,
                &layer.router,
                &arena_buf,
                cur.offset,
                nt,
                &arena_buf,
                router_logits.offset,
                &mut self.arena,
            )?;
            router_batch.commit()?;
            let logits_host =
                self.read_f32(&arena_buf, router_logits.offset, nt * cfg.n_experts)?;
            let mut routed_sel: Vec<(Vec<u32>, Vec<f32>)> = Vec::with_capacity(nt);
            for b in 0..nt {
                let sel = route_from_logits(
                    &logits_host[b * cfg.n_experts..(b + 1) * cfg.n_experts],
                    &router_biases[li],
                    cfg.n_expert_used,
                    cfg.expert_weights_scale,
                );
                routed_sel.push(sel);
            }
            add_us!(router_us, router_phase);
            let shared_phase = Instant::now();
            let any_q8k = Self::needs_q8k(&layer.gate_shexp)
                || Self::needs_q8k(&layer.up_shexp)
                || routed_sel.iter().any(|(experts, _)| {
                    experts.iter().any(|&e| {
                        let (g, u, _) = &layer.experts[e as usize];
                        Self::needs_q8k(g) || Self::needs_q8k(u)
                    })
                });
            let shared_batch = Batch::begin(&self.ctx)?;
            let cur_q = if any_q8k {
                Some(quantize_act_q8k(
                    &shared_batch,
                    &arena_buf,
                    cur.offset,
                    cfg.n_embd,
                    nt,
                    &mut self.arena,
                )?)
            } else {
                None
            };
            Self::gemm_from_cur_batch(
                &self.ctx,
                &shared_batch,
                &layer.gate_shexp,
                &arena_buf,
                cur.offset,
                gate.offset,
                cur_q.as_ref(),
                &mut self.arena,
                nt,
            )?;
            Self::gemm_from_cur_batch(
                &self.ctx,
                &shared_batch,
                &layer.up_shexp,
                &arena_buf,
                cur.offset,
                up.offset,
                cur_q.as_ref(),
                &mut self.arena,
                nt,
            )?;
            swiglu_into_dispatch(
                &shared_batch,
                &arena_buf,
                gate.offset,
                &arena_buf,
                up.offset,
                &arena_buf,
                act.offset,
                nt * cfg.n_ff,
                cfg.swiglu_limit,
            )?;
            gemm_resident_dispatch(
                &self.ctx,
                &shared_batch,
                &layer.down_shexp,
                &arena_buf,
                act.offset,
                nt,
                &arena_buf,
                down.offset,
                &mut self.arena,
            )?;
            shared_batch.commit()?;
            add_us!(shared_us, shared_phase);
            let routed_phase = Instant::now();
            // Routed experts grouped by expert_id: each unique
            // expert runs one `m = subgroup` gate/up/down over its
            // tokens' gathered `cur` rows, then `axpy_rows` adds
            // each token's weighted contribution back into `down`.
            let mut groups: std::collections::BTreeMap<u32, Vec<(usize, f32)>> =
                std::collections::BTreeMap::new();
            for (b, (experts, ew)) in routed_sel.iter().enumerate() {
                for (&e, &w) in experts.iter().zip(ew.iter()) {
                    groups.entry(e).or_default().push((b, w));
                }
            }
            let cur_sub = self.arena_alloc(nt * cfg.n_embd)?;
            let gate_sub = self.arena_alloc(nt * cfg.n_ff)?;
            let up_sub = self.arena_alloc(nt * cfg.n_ff)?;
            let act_sub = self.arena_alloc(nt * cfg.n_ff)?;
            let down_sub = self.arena_alloc(nt * cfg.n_embd)?;
            // One idx/alpha staging slice per group: kernels run only
            // at commit, so reusing one slice across groups would let
            // host writes race earlier encoded kernels.
            let group_slices: Vec<(crate::arena::ArenaSlice, crate::arena::ArenaSlice)> = (0
                ..groups.len())
                .map(|_| Ok((self.arena.alloc(nt * 4, 16)?, self.arena.alloc(nt * 4, 16)?)))
                .collect::<Result<_, MetalError>>()?;
            let routed_batch = Batch::begin(&self.ctx)?;
            for ((&e, members), (dst_slice, alpha_slice)) in groups.iter().zip(group_slices.iter())
            {
                let m = members.len();
                let idx_bytes: Vec<u8> = members
                    .iter()
                    .flat_map(|&(b, _)| (b as u32).to_le_bytes().into_iter())
                    .collect();
                self.ctx
                    .buffer_write(&arena_buf, &idx_bytes, dst_slice.offset)?;
                gather_rows_dispatch(
                    &routed_batch,
                    &arena_buf,
                    cur.offset,
                    &arena_buf,
                    dst_slice.offset,
                    &arena_buf,
                    cur_sub.offset,
                    cfg.n_embd,
                    m,
                )?;
                let sub_q = if Self::needs_q8k(&layer.experts[e as usize].0)
                    || Self::needs_q8k(&layer.experts[e as usize].1)
                {
                    Some(quantize_act_q8k(
                        &routed_batch,
                        &arena_buf,
                        cur_sub.offset,
                        cfg.n_embd,
                        m,
                        &mut self.arena,
                    )?)
                } else {
                    None
                };
                let (g_w, u_w, d_w) = &layer.experts[e as usize];
                Self::gemm_from_cur_batch(
                    &self.ctx,
                    &routed_batch,
                    g_w,
                    &arena_buf,
                    cur_sub.offset,
                    gate_sub.offset,
                    sub_q.as_ref(),
                    &mut self.arena,
                    m,
                )?;
                Self::gemm_from_cur_batch(
                    &self.ctx,
                    &routed_batch,
                    u_w,
                    &arena_buf,
                    cur_sub.offset,
                    up_sub.offset,
                    sub_q.as_ref(),
                    &mut self.arena,
                    m,
                )?;
                swiglu_into_dispatch(
                    &routed_batch,
                    &arena_buf,
                    gate_sub.offset,
                    &arena_buf,
                    up_sub.offset,
                    &arena_buf,
                    act_sub.offset,
                    m * cfg.n_ff,
                    cfg.swiglu_limit,
                )?;
                gemm_resident_dispatch(
                    &self.ctx,
                    &routed_batch,
                    d_w,
                    &arena_buf,
                    act_sub.offset,
                    m,
                    &arena_buf,
                    down_sub.offset,
                    &mut self.arena,
                )?;
                let alpha_bytes: Vec<u8> =
                    members.iter().flat_map(|&(_, w)| w.to_le_bytes()).collect();
                self.ctx
                    .buffer_write(&arena_buf, &alpha_bytes, alpha_slice.offset)?;
                axpy_rows_dispatch(
                    &routed_batch,
                    &arena_buf,
                    down_sub.offset,
                    &arena_buf,
                    down.offset,
                    &arena_buf,
                    alpha_slice.offset,
                    &arena_buf,
                    dst_slice.offset,
                    cfg.n_embd,
                    m,
                )?;
            }
            routed_batch.commit()?;
            add_us!(routed_us, routed_phase);
            let hc_phase = Instant::now();
            self.write_f32(&arena_buf, post_s.offset, &ffn_post)?;
            self.write_f32(&arena_buf, comb_s.offset, &ffn_comb)?;
            if li + 1 != self.resident.len() {
                hc_post_into_dispatch(
                    &self.ctx,
                    &arena_buf,
                    down.offset,
                    &arena_buf,
                    inp2.offset,
                    &arena_buf,
                    post_s.offset,
                    &arena_buf,
                    comb_s.offset,
                    &arena_buf,
                    inp.offset,
                    cfg.n_embd,
                    cfg.hc,
                    nt,
                )?;
            }
            add_us!(hc_us, hc_phase);
            pre_prev_all = ffn_pre.clone();
            last_ffn_pre_all = ffn_pre;
        }
        let hc_phase = Instant::now();
        self.write_f32(&arena_buf, pre_s.offset, &last_ffn_pre_all)?;
        let head_batch = Batch::begin(&self.ctx)?;
        hc_post_into_dispatch(
            &head_batch,
            &arena_buf,
            down.offset,
            &arena_buf,
            inp2.offset,
            &arena_buf,
            post_s.offset,
            &arena_buf,
            comb_s.offset,
            &arena_buf,
            inp.offset,
            cfg.n_embd,
            cfg.hc,
            nt,
        )?;
        hc_pre_into_dispatch(
            &head_batch,
            &arena_buf,
            inp.offset,
            &arena_buf,
            pre_s.offset,
            &arena_buf,
            cur.offset,
            cfg.n_embd,
            cfg.hc,
            nt,
        )?;
        rmsnorm_weighted_into_dispatch(
            &head_batch,
            &arena_buf,
            cur.offset,
            &self.output_norm,
            0,
            &arena_buf,
            cur.offset,
            cfg.n_embd,
            nt,
            cfg.eps,
        )?;
        head_batch.commit()?;
        add_us!(hc_us, hc_phase);
        let head_phase = Instant::now();
        let compute_us = t0.elapsed().as_micros() as u64;
        let mut outputs: Vec<StepOutput> = Vec::with_capacity(nt);
        if return_all_logits {
            let logits_slice = self.arena_alloc(nt * cfg.vocab)?;
            gemm_resident(
                &self.ctx,
                &self.output,
                &arena_buf,
                cur.offset,
                nt,
                &arena_buf,
                logits_slice.offset,
                &mut self.arena,
            )?;
            let all_logits = self.read_f32(&arena_buf, logits_slice.offset, nt * cfg.vocab)?;
            add_us!(head_us, head_phase);
            for b in 0..nt {
                outputs.push(self.step_output_from_logits(
                    &all_logits[b * cfg.vocab..(b + 1) * cfg.vocab],
                    k,
                    compute_us,
                    0,
                    timing,
                )?);
            }
        } else {
            let logits_slice = self.arena_alloc(cfg.vocab)?;
            gemm_resident(
                &self.ctx,
                &self.output,
                &arena_buf,
                cur.offset + (nt - 1) * cfg.n_embd * 4,
                1,
                &arena_buf,
                logits_slice.offset,
                &mut self.arena,
            )?;
            let last_logits = self.read_f32(&arena_buf, logits_slice.offset, cfg.vocab)?;
            add_us!(head_us, head_phase);
            for _ in 0..nt - 1 {
                outputs.push(StepOutput {
                    selected_token: 0,
                    ids: Vec::new(),
                    logits: Vec::new(),
                    logprobs: Vec::new(),
                    full_logits: None,
                    compute_us: 0,
                    topk_us: 0,
                    timing: StepTiming::default(),
                });
            }
            outputs.push(self.step_output_from_logits(&last_logits, k, compute_us, 0, timing)?);
        }
        self.pre_prev = Some(
            (0..cfg.hc)
                .map(|h| last_ffn_pre_all[h * nt + nt - 1])
                .collect(),
        );
        self.next_pos += nt;
        Ok(outputs)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_impl(
        &mut self,
        hidden: &[f32],
        hc_residual: Option<&[f32]>,
        pos: usize,
        k: usize,
        full_logits: bool,
        hca: Option<&HcaStep<'_>>,
        mut trace: Option<&mut BisectTrace>,
        pre_prev_in: Option<&[f32]>,
    ) -> Result<StepOutput, MetalError> {
        let t0 = Instant::now();
        let mut timing = StepTiming::default();
        macro_rules! add_us {
            ($field:ident, $start:ident) => {
                timing.$field += $start.elapsed().as_micros() as u64;
            };
        }
        let cfg = self.cfg;
        if let Some(p) = pre_prev_in {
            if p.len() != cfg.hc {
                return Err(MetalError::bad_shape("step pre_prev_in", p.len(), cfg.hc));
            }
        }
        if hidden.len() != cfg.n_embd {
            return Err(MetalError::bad_shape(
                "step hidden",
                hidden.len(),
                cfg.n_embd,
            ));
        }
        if pos == 0 && self.next_pos != 0 {
            self.reset();
        }
        if pos != self.next_pos {
            return Err(MetalError::invalid(format!(
                "step: pos {pos} != kv_len {}",
                self.next_pos
            )));
        }
        if k == 0 || k > 16 {
            return Err(MetalError::invalid("step: k must be 1..=16"));
        }
        self.arena.rewind();
        let arena_buf = self.arena.buffer().clone();
        // Scratch slices (allocated before any gemm_resident act buffers).
        let inp = self.arena_alloc(cfg.hc * cfg.n_embd)?;
        let inp2 = self.arena_alloc(cfg.hc * cfg.n_embd)?;
        let cur = self.arena_alloc(cfg.n_embd)?;
        let attn_out = self.arena_alloc(cfg.n_embd)?;
        let ffn_out = self.arena_alloc(cfg.n_embd)?;
        let attn_raw = self.arena_alloc(cfg.n_head * cfg.head_dim)?;
        let oa2d = self.arena_alloc(cfg.o_groups * cfg.o_lora_rank)?;
        let qr = self.arena_alloc(cfg.q_lora_rank)?;
        let kv_row = self.arena_alloc(cfg.head_dim)?;
        let gate = self.arena_alloc(cfg.n_ff)?;
        let up = self.arena_alloc(cfg.n_ff)?;
        let act = self.arena_alloc(cfg.n_ff)?;
        let down = self.arena_alloc(cfg.n_embd)?;
        let router_logits = self.arena_alloc(cfg.n_experts)?;
        let pre_s = self.arena_alloc(cfg.hc)?;
        let post_s = self.arena_alloc(cfg.hc)?;
        let comb_s = self.arena_alloc(cfg.hc * cfg.hc)?;

        let residual: Vec<f32> = match hc_residual {
            Some(r) => {
                if r.len() != cfg.hc * cfg.n_embd {
                    return Err(MetalError::bad_shape(
                        "step hc_residual",
                        r.len(),
                        cfg.hc * cfg.n_embd,
                    ));
                }
                r.to_vec()
            }
            None => (0..cfg.hc).flat_map(|_| hidden.iter().copied()).collect(),
        };
        self.write_f32(&arena_buf, inp.offset, &residual)?;

        let router_biases: Vec<Vec<f32>> = self
            .resident
            .iter()
            .map(|l| l.router_bias.clone())
            .collect();
        let mut pre_prev: Option<Vec<f32>> = self.pre_prev.clone();
        let mut last_ffn_pre: Vec<f32> = Vec::new();
        let cache = rope_cache_cfg(&cfg, pos);
        let kq_scale = 1.0 / (cfg.head_dim as f32).sqrt();
        // HCA: append this step's Layer-20 comp rows into the cache
        // (reset already happened via pos==0 above). Latent part is
        // staged once into an arena slice for the HCA attention kernel.
        let mut comp_latent = None;
        let mut comp_dim = 0usize;
        if cfg.hca {
            let step = hca.ok_or_else(|| MetalError::invalid("step: HCA config needs HcaStep"))?;
            if step.comp_dim != cfg.head_dim + cfg.indexer_head_dim
                || !step.rows.len().is_multiple_of(step.comp_dim)
            {
                return Err(MetalError::invalid("step: HCA step comp_dim/rows mismatch"));
            }
            comp_dim = step.comp_dim;
            self.hca_comp.extend_from_slice(step.rows);
            let n_comp = self.hca_comp.len() / comp_dim;
            let slice = self.arena.alloc(n_comp * cfg.head_dim * 4, 16)?;
            // The arena is rewound each step but contents persist and
            // the pre-`comp_latent` allocation order is fixed, so when
            // the offset matches the previous step only the newest
            // row's latent part needs (re)writing.
            let incremental = matches!(
                self.comp_latent_cache,
                Some((off, prev)) if off == slice.offset && n_comp == prev + 1
            );
            if incremental {
                let j = n_comp - 1;
                self.write_f32(
                    &arena_buf,
                    slice.offset + j * cfg.head_dim * 4,
                    &self.hca_comp[j * comp_dim..j * comp_dim + cfg.head_dim],
                )?;
            } else {
                let latent: Vec<f32> = (0..n_comp)
                    .flat_map(|j| self.hca_comp[j * comp_dim..j * comp_dim + cfg.head_dim].to_vec())
                    .collect();
                self.write_f32(&arena_buf, slice.offset, &latent)?;
            }
            self.comp_latent_cache = Some((slice.offset, n_comp));
            comp_latent = Some((slice, n_comp));
        }
        let mut topk36: Option<Vec<u32>> = None;

        for li in 0..self.resident.len() {
            // Clone resident layer + KV buffer so &mut self calls below
            // do not fight an outstanding immutable borrow.
            let layer = self.resident[li].clone();
            let kv_cache = self.kv_caches[li].clone();
            let hc_phase = Instant::now();
            // attn mixes + pre-collapse
            let (pre, post, comb) = self.hc_mixes_gpu(
                inp,
                &layer.hc_attn_fn,
                &layer.hc_attn_scale,
                &layer.hc_attn_base,
            )?;
            self.write_f32(&arena_buf, post_s.offset, &post)?;
            self.write_f32(&arena_buf, comb_s.offset, &comb)?;
            // First layer: an explicit `pre_prev_in` (Stage-1's last FFN
            // pre-mix, e.g. L32's for L33) wins over the chained state;
            // otherwise chain `pre_prev`, identity-copy at pos 0 (layer 0
            // of a fresh sequence), zero-weight fallback after that.
            let first_pre: Option<&[f32]> = if li == 0 {
                // Explicit pre_prev_in wins; otherwise chain the runner's
                // previous-step FFN pre-mix (self.pre_prev, seeded into
                // `pre_prev` above) — NOT the zero-weight fallback.
                pre_prev_in.or(pre_prev.as_deref())
            } else {
                pre_prev.as_deref()
            };
            // Stage `pre_s` (or the identity copy) now; `hc_pre` +
            // `attn_norm` are encoded into the attn batch below so the
            // pre-collapse costs no extra commit.
            let need_hc_pre = match first_pre {
                Some(p) => {
                    self.write_f32(&arena_buf, pre_s.offset, p)?;
                    true
                }
                None if pos == 0 => {
                    // First layer, fresh sequence: identity copy-0 (engine :1164).
                    self.write_f32(&arena_buf, cur.offset, &residual[..cfg.n_embd])?;
                    false
                }
                None => {
                    // No chained pre-mix available (fresh runner at pos > 0):
                    // fall back to the zero-weight collapse used by the CPU
                    // reference when pre_prev_in is absent.
                    self.write_f32(&arena_buf, pre_s.offset, &vec![0.0f32; cfg.hc])?;
                    true
                }
            };
            add_us!(hc_us, hc_phase);
            let attn_phase = Instant::now();
            // hc_pre + attn_norm + Q LoRA + KV row: one batched command
            // buffer (pure GPU chain; no host value is needed until the
            // HCA indexer scoring below, which runs after this commit).
            let attn_batch = Batch::begin(&self.ctx)?;
            if need_hc_pre {
                hc_pre_into_dispatch(
                    &attn_batch,
                    &arena_buf,
                    inp.offset,
                    &arena_buf,
                    pre_s.offset,
                    &arena_buf,
                    cur.offset,
                    cfg.n_embd,
                    cfg.hc,
                    1,
                )?;
            }
            rmsnorm_weighted_into_dispatch(
                &attn_batch,
                &arena_buf,
                cur.offset,
                &layer.attn_norm,
                0,
                &arena_buf,
                cur.offset,
                cfg.n_embd,
                1,
                cfg.eps,
            )?;
            gemm_resident_dispatch(
                &self.ctx,
                &attn_batch,
                &layer.q_a,
                &arena_buf,
                cur.offset,
                1,
                &arena_buf,
                qr.offset,
                &mut self.arena,
            )?;
            rmsnorm_weighted_into_dispatch(
                &attn_batch,
                &arena_buf,
                qr.offset,
                &layer.q_a_norm,
                0,
                &arena_buf,
                qr.offset,
                cfg.q_lora_rank,
                1,
                cfg.eps,
            )?;
            gemm_resident_dispatch(
                &self.ctx,
                &attn_batch,
                &layer.q_b,
                &arena_buf,
                qr.offset,
                1,
                &arena_buf,
                attn_raw.offset,
                &mut self.arena,
            )?;
            rope_into_dispatch(
                &self.ctx,
                &attn_batch,
                &arena_buf,
                attn_raw.offset,
                cfg.head_dim,
                cfg.n_head,
                cfg.head_dim - cfg.n_rot,
                cfg.n_rot,
                &cache,
                false,
                &mut self.arena,
            )?;
            // KV row
            gemm_resident_dispatch(
                &self.ctx,
                &attn_batch,
                &layer.attn_kv,
                &arena_buf,
                cur.offset,
                1,
                &arena_buf,
                kv_row.offset,
                &mut self.arena,
            )?;
            rmsnorm_weighted_into_dispatch(
                &attn_batch,
                &arena_buf,
                kv_row.offset,
                &layer.kv_a_norm,
                0,
                &arena_buf,
                kv_row.offset,
                cfg.head_dim,
                1,
                cfg.eps,
            )?;
            rope_into_dispatch(
                &self.ctx,
                &attn_batch,
                &arena_buf,
                kv_row.offset,
                cfg.head_dim,
                1,
                cfg.head_dim - cfg.n_rot,
                cfg.n_rot,
                &cache,
                false,
                &mut self.arena,
            )?;
            kv_append_dispatch(
                &attn_batch,
                &arena_buf,
                kv_row.offset,
                &kv_cache,
                0,
                pos,
                cfg.head_dim,
                true,
            )?;
            attn_batch.commit()?;
            // Attention + inverse RoPE
            if cfg.hca {
                let (comp_slice, n_comp) = comp_latent.expect("HCA comp staged");
                let step = hca.expect("validated above");
                if li == cfg.indexer_layer {
                    // Indexer: iq = RoPE(idx_qb·qr), iw = idx_proj·cur.
                    let (idx_qb, idx_proj) = match (&layer.idx_qb, &layer.idx_proj) {
                        (Some(a), Some(b)) => (a, b),
                        _ => {
                            return Err(MetalError::invalid(
                                "step: indexer layer missing resident idx weights",
                            ))
                        }
                    };
                    let iq = self.arena_alloc(cfg.indexer_n_head * cfg.indexer_head_dim)?;
                    self.gemm_resident_from_f32(idx_qb, qr.offset, iq.offset, cfg.q_lora_rank)?;
                    rope_into(
                        &self.ctx,
                        &arena_buf,
                        iq.offset,
                        cfg.indexer_head_dim,
                        cfg.indexer_n_head,
                        cfg.indexer_head_dim - cfg.n_rot,
                        cfg.n_rot,
                        &cache,
                        false,
                        &mut self.arena,
                    )?;
                    let iw = self.arena_alloc(cfg.indexer_n_head)?;
                    self.gemm_resident_from_f32(idx_proj, cur.offset, iw.offset, cfg.n_embd)?;
                    let mut iw_host = self.read_f32(&arena_buf, iw.offset, cfg.indexer_n_head)?;
                    let scale = 1.0 / ((cfg.indexer_n_head * cfg.indexer_head_dim) as f32).sqrt();
                    for v in iw_host.iter_mut() {
                        *v *= scale;
                    }
                    let iq_host = self.read_f32(
                        &arena_buf,
                        iq.offset,
                        cfg.indexer_n_head * cfg.indexer_head_dim,
                    )?;
                    let mut scores = vec![f32::NEG_INFINITY; n_comp];
                    for j in 0..(pos + 1).min(n_comp) {
                        let krow = &self.hca_comp[j * comp_dim + cfg.head_dim..(j + 1) * comp_dim];
                        let mut s = 0.0f32;
                        for h in 0..cfg.indexer_n_head {
                            let mut d = 0.0f32;
                            for (a, b) in krow.iter().zip(
                                &iq_host[h * cfg.indexer_head_dim..(h + 1) * cfg.indexer_head_dim],
                            ) {
                                d += a * b;
                            }
                            s += d.max(0.0) * iw_host[h];
                        }
                        scores[j] = s;
                    }
                    if !step.cand.is_empty() {
                        for (j, s) in scores.iter_mut().enumerate().take(n_comp) {
                            if !step.cand.contains(
                                &(j as u32 / crate::transport::HCA_CAND_BLOCK_SIZE as u32),
                            ) {
                                *s = f32::NEG_INFINITY;
                            }
                        }
                    }
                    topk36 = Some(top_k_indices(&scores, cfg.indexer_top_k.min(n_comp)));
                }
                let sel_ids: &[u32] = if li < cfg.indexer_layer {
                    step.topk32
                } else {
                    topk36
                        .as_deref()
                        .expect("indexer layer precedes this layer")
                };
                let mut sel = vec![0u32; n_comp];
                for &id in sel_ids {
                    if (id as usize) < n_comp {
                        sel[id as usize] = 1;
                    }
                }
                let sel_slice = self.arena_alloc(sel.len())?;
                self.ctx.buffer_write(
                    &arena_buf,
                    &crate::context::u32_bytes(&sel),
                    sel_slice.offset,
                )?;
                let dec_batch = Batch::begin(&self.ctx)?;
                attn_decode_hca_dispatch(
                    &dec_batch,
                    &arena_buf,
                    attn_raw.offset,
                    &kv_cache,
                    0,
                    &arena_buf,
                    comp_slice.offset,
                    &arena_buf,
                    sel_slice.offset,
                    &layer.sinks,
                    0,
                    &arena_buf,
                    attn_raw.offset,
                    cfg.n_head,
                    cfg.head_dim,
                    pos + 1,
                    n_comp,
                    pos,
                    cfg.n_swa,
                    kq_scale,
                )?;
                dec_batch.commit()?;
            } else {
                let dec_batch = Batch::begin(&self.ctx)?;
                attn_decode_dispatch(
                    &dec_batch,
                    &arena_buf,
                    attn_raw.offset,
                    &kv_cache,
                    0,
                    &layer.sinks,
                    0,
                    &arena_buf,
                    attn_raw.offset,
                    cfg.n_head,
                    cfg.head_dim,
                    pos + 1,
                    cfg.n_swa,
                    kq_scale,
                )?;
                dec_batch.commit()?;
            }
            let wo_batch = Batch::begin(&self.ctx)?;
            rope_into_dispatch(
                &self.ctx,
                &wo_batch,
                &arena_buf,
                attn_raw.offset,
                cfg.head_dim,
                cfg.n_head,
                cfg.head_dim - cfg.n_rot,
                cfg.n_rot,
                &cache,
                true,
                &mut self.arena,
            )?;
            // wo_a per group: dispatch only this group's output rows via
            // a sliced `ResidentWeight` view (byte_offset advanced by
            // g*o_lora_rank rows) writing directly into oa2d - no full
            // 8192-row GEMM per group, no host readback/copy.
            let hpg = cfg.n_head / cfg.o_groups;
            for g in 0..cfg.o_groups {
                let mut wo_a_g = layer.wo_a.clone();
                wo_a_g.n_rows = cfg.o_lora_rank;
                wo_a_g.byte_offset +=
                    g as u64 * cfg.o_lora_rank as u64 * layer.wo_a.row_bytes() as u64;
                gemm_resident_dispatch(
                    &self.ctx,
                    &wo_batch,
                    &wo_a_g,
                    &arena_buf,
                    attn_raw.offset + g * hpg * cfg.head_dim * 4,
                    1,
                    &arena_buf,
                    oa2d.offset + g * cfg.o_lora_rank * 4,
                    &mut self.arena,
                )?;
            }
            gemm_resident_dispatch(
                &self.ctx,
                &wo_batch,
                &layer.wo_b,
                &arena_buf,
                oa2d.offset,
                1,
                &arena_buf,
                attn_out.offset,
                &mut self.arena,
            )?;
            wo_batch.commit()?;
            if li == 0 {
                if let Some(tr) = trace.as_mut() {
                    tr.l33_attn = Some(self.read_f32(&arena_buf, attn_out.offset, cfg.n_embd)?);
                }
            }
            add_us!(attn_us, attn_phase);
            let hc_phase = Instant::now();
            // hc_post (attn mix) fused with the FFN mixes: one batch,
            // one commit. Pre-collapse uses the ATTN pre (engine :1180).
            let (ffn_pre, ffn_post, ffn_comb) = self.hc_post_then_mixes(
                attn_out,
                inp,
                post_s,
                comb_s,
                inp2,
                &layer.hc_ffn_fn,
                &layer.hc_ffn_scale,
                &layer.hc_ffn_base,
            )?;
            self.write_f32(&arena_buf, pre_s.offset, &pre)?;
            let ffn_batch = Batch::begin(&self.ctx)?;
            hc_pre_into_dispatch(
                &ffn_batch,
                &arena_buf,
                inp2.offset,
                &arena_buf,
                pre_s.offset,
                &arena_buf,
                cur.offset,
                cfg.n_embd,
                cfg.hc,
                1,
            )?;
            rmsnorm_weighted_into_dispatch(
                &ffn_batch,
                &arena_buf,
                cur.offset,
                &layer.ffn_norm,
                0,
                &arena_buf,
                cur.offset,
                cfg.n_embd,
                1,
                cfg.eps,
            )?;
            ffn_batch.commit()?;
            add_us!(hc_us, hc_phase);
            let router_phase = Instant::now();
            // Router: one batched GEMM, then the host read that
            // selects the routed experts (genuine sync point).
            let router_batch = Batch::begin(&self.ctx)?;
            gemm_resident_dispatch(
                &self.ctx,
                &router_batch,
                &layer.router,
                &arena_buf,
                cur.offset,
                1,
                &arena_buf,
                router_logits.offset,
                &mut self.arena,
            )?;
            router_batch.commit()?;
            let logits_host = self.read_f32(&arena_buf, router_logits.offset, cfg.n_experts)?;
            let (experts, ew) = route_from_logits(
                &logits_host,
                &router_biases[li],
                cfg.n_expert_used,
                cfg.expert_weights_scale,
            );
            if li == 0 {
                if let Some(tr) = trace.as_mut() {
                    let mut sel = Vec::with_capacity(experts.len() * 2);
                    sel.extend(experts.iter().map(|&e| e as f32));
                    sel.extend(ew.iter().copied());
                    tr.l33_router_sel = Some(sel);
                }
            }
            add_us!(router_us, router_phase);
            // Pre-quantize `cur` ONCE on GPU for every Q8_K-family
            // gate/up below (shared + all routed experts share this
            // input vector); each GEMM reuses the quantized buffers.
            let any_q8k = Self::needs_q8k(&layer.gate_shexp)
                || Self::needs_q8k(&layer.up_shexp)
                || experts.iter().any(|&e| {
                    let (g, u, _) = &layer.experts[e as usize];
                    Self::needs_q8k(g) || Self::needs_q8k(u)
                });
            let shared_phase = Instant::now();
            // Shared expert: quantize `cur` once (inside this batch),
            // gate+up from the pre-quantization, then swiglu + down
            // (down quantizes `act` on GPU). `cur_q` stays valid for
            // the routed batch below.
            let shared_batch = Batch::begin(&self.ctx)?;
            let cur_q = if any_q8k {
                Some(quantize_act_q8k(
                    &shared_batch,
                    &arena_buf,
                    cur.offset,
                    cfg.n_embd,
                    1,
                    &mut self.arena,
                )?)
            } else {
                None
            };
            Self::gemm_from_cur_batch(
                &self.ctx,
                &shared_batch,
                &layer.gate_shexp,
                &arena_buf,
                cur.offset,
                gate.offset,
                cur_q.as_ref(),
                &mut self.arena,
                1,
            )?;
            Self::gemm_from_cur_batch(
                &self.ctx,
                &shared_batch,
                &layer.up_shexp,
                &arena_buf,
                cur.offset,
                up.offset,
                cur_q.as_ref(),
                &mut self.arena,
                1,
            )?;
            swiglu_into_dispatch(
                &shared_batch,
                &arena_buf,
                gate.offset,
                &arena_buf,
                up.offset,
                &arena_buf,
                act.offset,
                cfg.n_ff,
                cfg.swiglu_limit,
            )?;
            gemm_resident_dispatch(
                &self.ctx,
                &shared_batch,
                &layer.down_shexp,
                &arena_buf,
                act.offset,
                1,
                &arena_buf,
                down.offset,
                &mut self.arena,
            )?;
            shared_batch.commit()?;
            let moe_out = self.read_f32(&arena_buf, down.offset, cfg.n_embd)?;
            add_us!(shared_us, shared_phase);
            let routed_phase = Instant::now();
            // Routed experts in slot order, all in ONE command buffer:
            // gate+up from the shared pre-quantization, swiglu, down
            // (GPU-quantized `act`), then `ffn_out += w * down` via
            // axpy. One commit + one readback for the whole group.
            self.write_f32(&arena_buf, ffn_out.offset, &moe_out)?;
            let routed_batch = Batch::begin(&self.ctx)?;
            for (&e, &w) in experts.iter().zip(ew.iter()) {
                let (g, u, d) = &layer.experts[e as usize];
                Self::gemm_from_cur_batch(
                    &self.ctx,
                    &routed_batch,
                    g,
                    &arena_buf,
                    cur.offset,
                    gate.offset,
                    cur_q.as_ref(),
                    &mut self.arena,
                    1,
                )?;
                Self::gemm_from_cur_batch(
                    &self.ctx,
                    &routed_batch,
                    u,
                    &arena_buf,
                    cur.offset,
                    up.offset,
                    cur_q.as_ref(),
                    &mut self.arena,
                    1,
                )?;
                swiglu_into_dispatch(
                    &routed_batch,
                    &arena_buf,
                    gate.offset,
                    &arena_buf,
                    up.offset,
                    &arena_buf,
                    act.offset,
                    cfg.n_ff,
                    cfg.swiglu_limit,
                )?;
                gemm_resident_dispatch(
                    &self.ctx,
                    &routed_batch,
                    d,
                    &arena_buf,
                    act.offset,
                    1,
                    &arena_buf,
                    down.offset,
                    &mut self.arena,
                )?;
                axpy_into_dispatch(
                    &routed_batch,
                    &arena_buf,
                    down.offset,
                    &arena_buf,
                    ffn_out.offset,
                    cfg.n_embd,
                    w,
                )?;
            }
            routed_batch.commit()?;
            add_us!(routed_us, routed_phase);
            if li == 0 {
                if let Some(tr) = trace.as_mut() {
                    tr.l33_ffn = Some(self.read_f32(&arena_buf, ffn_out.offset, cfg.n_embd)?);
                }
            }
            let hc_phase = Instant::now();
            // hc_post (ffn mix). On the last layer of an untraced step
            // it is deferred into the head batch below (one commit for
            // hc_post + hc_pre + output_norm); traced steps keep the
            // sync call so layer_outs can be read back.
            self.write_f32(&arena_buf, post_s.offset, &ffn_post)?;
            self.write_f32(&arena_buf, comb_s.offset, &ffn_comb)?;
            if !(li + 1 == self.resident.len() && trace.is_none()) {
                hc_post_into(
                    &self.ctx,
                    &arena_buf,
                    ffn_out.offset,
                    &arena_buf,
                    inp2.offset,
                    &arena_buf,
                    post_s.offset,
                    &arena_buf,
                    comb_s.offset,
                    &arena_buf,
                    inp.offset,
                    cfg.n_embd,
                    cfg.hc,
                    1,
                )?;
            }
            add_us!(hc_us, hc_phase);
            if let Some(tr) = trace.as_mut() {
                let out = self.read_f32(&arena_buf, inp.offset, cfg.hc * cfg.n_embd)?;
                tr.layer_outs.push((self.start_layer + li, out));
            }
            pre_prev = Some(ffn_pre.clone());
            last_ffn_pre = ffn_pre;
        }

        // Output head: hc_pre (stage A) then output_norm (stage B) on two
        // command buffers joined by an MTLEvent kick/end split. Traced
        // steps run the same two kernels as dispatch_sync calls so the
        // pre-norm `final_cur` can be read back between them.
        let hc_phase = Instant::now();
        self.write_f32(&arena_buf, pre_s.offset, &last_ffn_pre)?;
        if trace.is_some() {
            hc_pre_into(
                &self.ctx,
                &arena_buf,
                inp.offset,
                &arena_buf,
                pre_s.offset,
                &arena_buf,
                cur.offset,
                cfg.n_embd,
                cfg.hc,
                1,
            )?;
            if let Some(tr) = trace.as_mut() {
                tr.final_cur = self.read_f32(&arena_buf, cur.offset, cfg.n_embd)?;
            }
            rmsnorm_weighted_into(
                &self.ctx,
                &arena_buf,
                cur.offset,
                &self.output_norm,
                0,
                &arena_buf,
                cur.offset,
                cfg.n_embd,
                1,
                cfg.eps,
            )?;
            if let Some(tr) = trace.as_mut() {
                tr.final_last = self.read_f32(&arena_buf, cur.offset, cfg.n_embd)?;
            }
        } else {
            // Single batch: deferred final hc_post, then hc_pre +
            // output_norm (sequential in one command buffer).
            let head_batch = Batch::begin(&self.ctx)?;
            hc_post_into_dispatch(
                &head_batch,
                &arena_buf,
                ffn_out.offset,
                &arena_buf,
                inp2.offset,
                &arena_buf,
                post_s.offset,
                &arena_buf,
                comb_s.offset,
                &arena_buf,
                inp.offset,
                cfg.n_embd,
                cfg.hc,
                1,
            )?;
            hc_pre_into_dispatch(
                &head_batch,
                &arena_buf,
                inp.offset,
                &arena_buf,
                pre_s.offset,
                &arena_buf,
                cur.offset,
                cfg.n_embd,
                cfg.hc,
                1,
            )?;
            rmsnorm_weighted_into_dispatch(
                &head_batch,
                &arena_buf,
                cur.offset,
                &self.output_norm,
                0,
                &arena_buf,
                cur.offset,
                cfg.n_embd,
                1,
                cfg.eps,
            )?;
            head_batch.commit()?;
        }
        add_us!(hc_us, hc_phase);
        let head_phase = Instant::now();
        // output.weight GEMM (quantized act carved from the arena)
        let logits_slice = self.arena_alloc(cfg.vocab)?;
        gemm_resident(
            &self.ctx,
            &self.output,
            &arena_buf,
            cur.offset,
            1,
            &arena_buf,
            logits_slice.offset,
            &mut self.arena,
        )?;
        let logits = self.read_f32(&arena_buf, logits_slice.offset, cfg.vocab)?;
        add_us!(head_us, head_phase);
        let t_topk = Instant::now();
        let (ids, values) = crate::kernels::topk(&self.ctx, &logits, k)?;
        let topk_us = t_topk.elapsed().as_micros() as u64;
        let compute_us = t0.elapsed().as_micros() as u64;
        let selected_token = ids
            .first()
            .copied()
            .unwrap_or_else(|| argmax(&logits).unwrap_or(0));
        // Logprobs: log-softmax over full logits.
        let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|&v| (v - m).exp()).sum();
        let lse = m + sum.ln();
        let logprobs: Vec<f32> = ids.iter().map(|&i| logits[i as usize] - lse).collect();
        let _ = values;
        self.pre_prev = Some(last_ffn_pre);
        self.next_pos += 1;
        Ok(StepOutput {
            selected_token,
            ids,
            logits: values.clone(),
            logprobs,
            full_logits: full_logits.then_some(logits),
            compute_us,
            topk_us,
            timing,
        })
    }
}
