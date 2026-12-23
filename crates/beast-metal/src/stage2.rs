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
//! Scope note (see NOTES_N3_4.md): real L33–39 are compress-ratio-1
//! (HCA) layers whose attention reads layer-20 compressed KV rows and
//! indexer top-k selections produced by Stage-1 layers. Those states are
//! not transportable in the current framing, so the runner executes the
//! window path (own-layer KV, plain RoPE) with the exact beast-native
//! math; the synthetic model uses the same window path on both sides, so
//! GPU-vs-CPU parity is an exact-math comparison. Routed experts in the
//! real file are IQ2_S/IQ3_XXS 3-D tensors; `from_loaded` rejects them
//! (dense attn/shared/output are Q6_K/Q5_K and run through `kernels`).

use crate::arena::Arena;
use crate::context::{f32_bytes, MetalContext};
use crate::error::MetalError;
use crate::gguf_stage2::LoadedStage2;
use crate::hc::{build_hc_mixes, hc_mix_dim, hc_mixes_from_row, hc_post, hc_pre};
use crate::kernels::{
    attn_decode, gemm_resident, hc_post_into, hc_pre_into, kv_append, rmsnorm_into,
    rmsnorm_weighted_into, rope_into, swiglu_into, ResidentWeight,
};
use crate::ops::{argmax, rms_norm_weighted, swiglu_clamp, top_k_indices};
use crate::quant::{dequantize_row, gemm_cpu, QuantType};
use crate::rope::{f16_round, rope_apply, rope_apply_back, rope_cache_plain};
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
        }
    }

    /// Real DeepSeek-V4.1 geometry (loader.rs:784-824). Attention uses the
    /// window path; see module scope note.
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

    fn from_loaded(loaded: &LoadedStage2, cfg: &Stage2Config) -> Result<Self, MetalError> {
        cfg.validate()?;
        let need = |name: &str| -> Result<&crate::gguf_stage2::LoadedTensor, MetalError> {
            loaded
                .get(name)
                .ok_or_else(|| MetalError::invalid(format!("from_loaded: missing {name}")))
        };
        let tensor = |name: &str, rows: usize, cols: usize| -> Result<Tensor, MetalError> {
            let t = need(name)?;
            let (r, c) = t
                .matrix_shape()
                .ok_or_else(|| MetalError::invalid(format!("{name}: not a matrix")))?;
            if (r, c) != (rows, cols) {
                return Err(MetalError::invalid(format!(
                    "{name}: shape {r}x{c} != {rows}x{cols}"
                )));
            }
            let wt = match t.ty {
                0 => QuantType::F32,
                8 => QuantType::Q8_0,
                13 => QuantType::Q5_K,
                14 => QuantType::Q6_K,
                30 => QuantType::BF16,
                other => {
                    return Err(MetalError::invalid(format!(
                        "{name}: GGUF type {other} ({}) is not executable by this crate",
                        t.type_name().unwrap_or("?")
                    )));
                }
            };
            let bytes = t
                .bytes
                .clone()
                .ok_or_else(|| MetalError::invalid(format!("{name}: not buffered")))?;
            Ok(Tensor {
                wt,
                bytes,
                n_rows: rows,
                n_cols: cols,
            })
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

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for li in 0..cfg.n_layers {
            let il = loaded.start_layer as usize + li;
            let lw = |suffix: &str| format!("blk.{il}.{suffix}");
            // Routed experts are IQ2_S/IQ3_XXS 3-D tensors: reject loudly.
            if need(&lw("ffn_gate_exps.weight")).is_ok() {
                return Err(MetalError::invalid(format!(
                    "blk.{il}: routed experts are IQ2_S/IQ3_XXS 3-D tensors (not executable by this crate); \
                     dense attn/shared/output only — use --synthetic for end-to-end runs"
                )));
            }
            layers.push(LayerWeights {
                attn_norm: f32vec(&lw("attn_norm.weight"), cfg.n_embd)?,
                q_a: tensor(&lw("attn_q_a.weight"), cfg.q_lora_rank, cfg.n_embd)?,
                q_a_norm: f32vec(&lw("attn_q_a_norm.weight"), cfg.q_lora_rank)?,
                q_b: tensor(
                    &lw("attn_q_b.weight"),
                    cfg.n_head * cfg.head_dim,
                    cfg.q_lora_rank,
                )?,
                attn_kv: tensor(&lw("attn_kv.weight"), cfg.head_dim, cfg.n_embd)?,
                kv_a_norm: f32vec(&lw("attn_kv_a_norm.weight"), cfg.head_dim)?,
                sinks: f32vec(&lw("attn_sinks.weight"), cfg.n_head)?,
                wo_a: tensor(
                    &lw("attn_output_a.weight"),
                    cfg.o_groups * cfg.o_lora_rank,
                    (cfg.n_head / cfg.o_groups) * cfg.head_dim,
                )?,
                wo_b: tensor(
                    &lw("attn_output_b.weight"),
                    cfg.n_embd,
                    cfg.o_groups * cfg.o_lora_rank,
                )?,
                ffn_norm: f32vec(&lw("ffn_norm.weight"), cfg.n_embd)?,
                router: tensor(&lw("ffn_gate_inp.weight"), cfg.n_experts, cfg.n_embd)?,
                router_bias: f32vec(&lw("exp_probs_b.bias"), cfg.n_experts)?,
                gate_shexp: tensor(&lw("ffn_gate_shexp.weight"), cfg.n_ff, cfg.n_embd)?,
                up_shexp: tensor(&lw("ffn_up_shexp.weight"), cfg.n_ff, cfg.n_embd)?,
                down_shexp: tensor(&lw("ffn_down_shexp.weight"), cfg.n_embd, cfg.n_ff)?,
                experts: Vec::new(),
                hc_attn_fn: tensor(
                    &lw("hc_attn_fn.weight"),
                    hc_mix_dim(cfg.hc),
                    cfg.hc * cfg.n_embd,
                )?,
                hc_attn_scale: f32vec(&lw("hc_attn_scale.weight"), 3)?,
                hc_attn_base: f32vec(&lw("hc_attn_base.weight"), hc_mix_dim(cfg.hc))?,
                hc_ffn_fn: tensor(
                    &lw("hc_ffn_fn.weight"),
                    hc_mix_dim(cfg.hc),
                    cfg.hc * cfg.n_embd,
                )?,
                hc_ffn_scale: f32vec(&lw("hc_ffn_scale.weight"), 3)?,
                hc_ffn_base: f32vec(&lw("hc_ffn_base.weight"), hc_mix_dim(cfg.hc))?,
            });
        }
        Ok(Self {
            layers,
            output_norm: f32vec("output_norm.weight", cfg.n_embd)?,
            output: tensor("output.weight", cfg.vocab, cfg.n_embd)?,
        })
    }

    pub fn synthetic(cfg: &Stage2Config, seed: u64) -> Self {
        let mut rng = Lcg(seed);
        let mat = |rng: &mut Lcg, rows: usize, cols: usize, scale: f32| Tensor {
            wt: QuantType::F32,
            bytes: (0..rows * cols)
                .flat_map(|_| rng.next_f32(-scale, scale).to_le_bytes())
                .collect(),
            n_rows: rows,
            n_cols: cols,
        };
        let vec1 = |rng: &mut Lcg, len: usize| -> Vec<f32> {
            (0..len).map(|_| 1.0 + rng.next_f32(-0.1, 0.1)).collect()
        };
        let layers = (0..cfg.n_layers)
            .map(|_| LayerWeights {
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
                    .map(|_| Expert {
                        gate: mat(&mut rng, cfg.n_ff, cfg.n_embd, 0.15),
                        up: mat(&mut rng, cfg.n_ff, cfg.n_embd, 0.15),
                        down: mat(&mut rng, cfg.n_embd, cfg.n_ff, 0.15),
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
    for layer in &weights.layers {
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
        let cache = rope_cache_plain(pos, cfg.n_rot, cfg.rope_freq_base);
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
        let kv_layer = &mut kv[weights
            .layers
            .iter()
            .position(|l| std::ptr::eq(l, layer))
            .unwrap_or(0)];
        kv_layer[pos * hd..(pos + 1) * hd].copy_from_slice(&kv_row);
        // Attention (window only, K == V)
        let mut attn = vec![0.0f32; cfg.n_head * hd];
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
}

pub struct Stage2Runner {
    ctx: MetalContext,
    cfg: Stage2Config,
    weights: Stage2Weights,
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
        let weight_bytes = weights.weight_bytes() as u64;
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
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let kv_caches = (0..cfg.n_layers)
            .map(|_| ctx.make_buffer_len(cfg.max_seq * cfg.head_dim * 4))
            .collect::<Result<Vec<_>, _>>()?;
        let arena_capacity = if cfg.n_embd > 512 {
            64 * 1024 * 1024
        } else {
            4 * 1024 * 1024
        };
        let arena = Arena::new(&ctx, arena_capacity)?;
        let output_norm_buf = f32buf(&weights.output_norm)?;
        let output_w = upload(
            weights.output.wt,
            &weights.output.bytes,
            weights.output.n_rows,
            weights.output.n_cols,
        )?;
        Ok(Self {
            ctx,
            cfg,
            weights,
            resident,
            output_norm: output_norm_buf,
            output: output_w,
            kv_caches,
            arena,
            next_pos: 0,
            pre_prev: None,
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

    pub fn new_from_loaded(
        ctx: MetalContext,
        loaded: &LoadedStage2,
        cfg: Stage2Config,
    ) -> Result<Self, MetalError> {
        let weights = Stage2Weights::from_loaded(loaded, &cfg)?;
        Self::new(ctx, cfg, weights)
    }

    pub fn config(&self) -> &Stage2Config {
        &self.cfg
    }

    pub fn weight_bytes(&self) -> usize {
        self.weights.weight_bytes()
    }

    pub fn kv_len(&self) -> usize {
        self.next_pos
    }

    pub fn reset(&mut self) {
        let zeros = vec![0u8; self.cfg.max_seq * self.cfg.head_dim * 4];
        for kv in &self.kv_caches {
            self.ctx.buffer_write(kv, &zeros, 0).expect("kv reset");
        }
        self.next_pos = 0;
        self.pre_prev = None;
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

    /// HC mixes for one token via GPU hc_fn GEMM + CPU affine/sinkhorn.
    fn hc_mixes_gpu(
        &mut self,
        inp_slice: crate::arena::ArenaSlice,
        fn_w: &ResidentWeight,
        scale: &[f32],
        base: &[f32],
    ) -> Result<Mixes3, MetalError> {
        let (hc, n_embd, eps, hc_eps, sinkhorn_iters) = (
            self.cfg.hc,
            self.cfg.n_embd,
            self.cfg.eps,
            self.cfg.hc_eps,
            self.cfg.sinkhorn_iters,
        );
        let arena_buf = self.arena.buffer().clone();
        let normed = self.arena_alloc(hc * n_embd)?;
        rmsnorm_into(
            &self.ctx,
            &arena_buf,
            inp_slice.offset,
            &arena_buf,
            normed.offset,
            hc * n_embd,
            1,
            eps,
        )?;
        let row = self.arena_alloc(hc_mix_dim(hc))?;
        gemm_resident(
            &self.ctx,
            fn_w,
            &arena_buf,
            normed.offset,
            1,
            &arena_buf,
            row.offset,
            &mut self.arena,
        )?;
        let row_host = self.read_f32(&arena_buf, row.offset, hc_mix_dim(hc))?;
        let mixes = hc_mixes_from_row(&row_host, hc, scale, base, hc_eps, sinkhorn_iters)?;
        Ok((mixes.pre, mixes.post, mixes.comb))
    }

    /// One decode step. `pos` must equal `kv_len()` (or 0 to reset first).
    pub fn step(
        &mut self,
        hidden: &[f32],
        hc_residual: Option<&[f32]>,
        pos: usize,
        k: usize,
        full_logits: bool,
    ) -> Result<StepOutput, MetalError> {
        let t0 = Instant::now();
        let cfg = self.cfg;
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
        let oa2d_tmp = self.arena_alloc(cfg.o_groups * cfg.o_lora_rank)?;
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
            .weights
            .layers
            .iter()
            .map(|l| l.router_bias.clone())
            .collect();
        let mut pre_prev: Option<Vec<f32>> = self.pre_prev.clone();
        let mut last_ffn_pre: Vec<f32> = Vec::new();
        let cache = rope_cache_plain(pos, cfg.n_rot, cfg.rope_freq_base);
        let kq_scale = 1.0 / (cfg.head_dim as f32).sqrt();

        for li in 0..self.resident.len() {
            // Clone resident layer + KV buffer so &mut self calls below
            // do not fight an outstanding immutable borrow.
            let layer = self.resident[li].clone();
            let kv_cache = self.kv_caches[li].clone();
            // attn mixes + pre-collapse
            let (pre, post, comb) = self.hc_mixes_gpu(
                inp,
                &layer.hc_attn_fn,
                &layer.hc_attn_scale,
                &layer.hc_attn_base,
            )?;
            self.write_f32(&arena_buf, post_s.offset, &post)?;
            self.write_f32(&arena_buf, comb_s.offset, &comb)?;
            match &pre_prev {
                Some(p) => {
                    self.write_f32(&arena_buf, pre_s.offset, p)?;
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
                }
                None if pos == 0 => {
                    // First layer, fresh sequence: identity copy-0 (engine :1164).
                    self.write_f32(&arena_buf, cur.offset, &residual[..cfg.n_embd])?;
                }
                None => {
                    // No chained pre-mix available (fresh runner at pos > 0):
                    // fall back to the zero-weight collapse used by the CPU
                    // reference when pre_prev_in is absent.
                    self.write_f32(&arena_buf, pre_s.offset, &vec![0.0f32; cfg.hc])?;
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
                }
            }
            // attn_norm (in place)
            rmsnorm_weighted_into(
                &self.ctx,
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
            // Q LoRA
            gemm_resident(
                &self.ctx,
                &layer.q_a,
                &arena_buf,
                cur.offset,
                1,
                &arena_buf,
                qr.offset,
                &mut self.arena,
            )?;
            rmsnorm_weighted_into(
                &self.ctx,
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
            gemm_resident(
                &self.ctx,
                &layer.q_b,
                &arena_buf,
                qr.offset,
                1,
                &arena_buf,
                attn_raw.offset,
                &mut self.arena,
            )?;
            rope_into(
                &self.ctx,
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
            gemm_resident(
                &self.ctx,
                &layer.attn_kv,
                &arena_buf,
                cur.offset,
                1,
                &arena_buf,
                kv_row.offset,
                &mut self.arena,
            )?;
            rmsnorm_weighted_into(
                &self.ctx,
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
            rope_into(
                &self.ctx,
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
            let mut kv_host = self.read_f32(&arena_buf, kv_row.offset, cfg.head_dim)?;
            for v in kv_host.iter_mut() {
                *v = f16_round(*v);
            }
            self.write_f32(&arena_buf, kv_row.offset, &kv_host)?;
            kv_append(
                &self.ctx,
                &arena_buf,
                kv_row.offset,
                &kv_cache,
                0,
                pos,
                cfg.head_dim,
            )?;
            // Attention + inverse RoPE
            attn_decode(
                &self.ctx,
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
            rope_into(
                &self.ctx,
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
            // wo_a per group: the kernel computes ALL rows from one group's
            // input, so copy only this group's rows out of the tmp buffer.
            let hpg = cfg.n_head / cfg.o_groups;
            let mut oa2d_host = vec![0.0f32; cfg.o_groups * cfg.o_lora_rank];
            for g in 0..cfg.o_groups {
                gemm_resident(
                    &self.ctx,
                    &layer.wo_a,
                    &arena_buf,
                    attn_raw.offset + g * hpg * cfg.head_dim * 4,
                    1,
                    &arena_buf,
                    oa2d_tmp.offset,
                    &mut self.arena,
                )?;
                let full =
                    self.read_f32(&arena_buf, oa2d_tmp.offset, cfg.o_groups * cfg.o_lora_rank)?;
                oa2d_host[g * cfg.o_lora_rank..(g + 1) * cfg.o_lora_rank]
                    .copy_from_slice(&full[g * cfg.o_lora_rank..(g + 1) * cfg.o_lora_rank]);
            }
            self.write_f32(&arena_buf, oa2d.offset, &oa2d_host)?;
            gemm_resident(
                &self.ctx,
                &layer.wo_b,
                &arena_buf,
                oa2d.offset,
                1,
                &arena_buf,
                attn_out.offset,
                &mut self.arena,
            )?;
            // hc_post (attn mix)
            hc_post_into(
                &self.ctx,
                &arena_buf,
                attn_out.offset,
                &arena_buf,
                inp.offset,
                &arena_buf,
                post_s.offset,
                &arena_buf,
                comb_s.offset,
                &arena_buf,
                inp2.offset,
                cfg.n_embd,
                cfg.hc,
                1,
            )?;
            // FFN mixes; pre-collapse uses the ATTN pre (engine :1180)
            let (ffn_pre, ffn_post, ffn_comb) = self.hc_mixes_gpu(
                inp2,
                &layer.hc_ffn_fn,
                &layer.hc_ffn_scale,
                &layer.hc_ffn_base,
            )?;
            self.write_f32(&arena_buf, pre_s.offset, &pre)?;
            hc_pre_into(
                &self.ctx,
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
            rmsnorm_weighted_into(
                &self.ctx,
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
            // Router
            gemm_resident(
                &self.ctx,
                &layer.router,
                &arena_buf,
                cur.offset,
                1,
                &arena_buf,
                router_logits.offset,
                &mut self.arena,
            )?;
            let logits_host = self.read_f32(&arena_buf, router_logits.offset, cfg.n_experts)?;
            let (experts, ew) = route_from_logits(
                &logits_host,
                &router_biases[li],
                cfg.n_expert_used,
                cfg.expert_weights_scale,
            );
            // Shared expert
            gemm_resident(
                &self.ctx,
                &layer.gate_shexp,
                &arena_buf,
                cur.offset,
                1,
                &arena_buf,
                gate.offset,
                &mut self.arena,
            )?;
            gemm_resident(
                &self.ctx,
                &layer.up_shexp,
                &arena_buf,
                cur.offset,
                1,
                &arena_buf,
                up.offset,
                &mut self.arena,
            )?;
            swiglu_into(
                &self.ctx,
                &arena_buf,
                gate.offset,
                &arena_buf,
                up.offset,
                &arena_buf,
                act.offset,
                cfg.n_ff,
                cfg.swiglu_limit,
            )?;
            gemm_resident(
                &self.ctx,
                &layer.down_shexp,
                &arena_buf,
                act.offset,
                1,
                &arena_buf,
                down.offset,
                &mut self.arena,
            )?;
            let mut moe_out = self.read_f32(&arena_buf, down.offset, cfg.n_embd)?;
            // Routed experts, slot order accumulation
            for (&e, &w) in experts.iter().zip(ew.iter()) {
                let (g, u, d) = &layer.experts[e as usize];
                gemm_resident(
                    &self.ctx,
                    g,
                    &arena_buf,
                    cur.offset,
                    1,
                    &arena_buf,
                    gate.offset,
                    &mut self.arena,
                )?;
                gemm_resident(
                    &self.ctx,
                    u,
                    &arena_buf,
                    cur.offset,
                    1,
                    &arena_buf,
                    up.offset,
                    &mut self.arena,
                )?;
                swiglu_into(
                    &self.ctx,
                    &arena_buf,
                    gate.offset,
                    &arena_buf,
                    up.offset,
                    &arena_buf,
                    act.offset,
                    cfg.n_ff,
                    cfg.swiglu_limit,
                )?;
                gemm_resident(
                    &self.ctx,
                    d,
                    &arena_buf,
                    act.offset,
                    1,
                    &arena_buf,
                    down.offset,
                    &mut self.arena,
                )?;
                let down_host = self.read_f32(&arena_buf, down.offset, cfg.n_embd)?;
                for (o, &v) in moe_out.iter_mut().zip(down_host.iter()) {
                    *o += w * v;
                }
            }
            self.write_f32(&arena_buf, ffn_out.offset, &moe_out)?;
            // hc_post (ffn mix)
            self.write_f32(&arena_buf, post_s.offset, &ffn_post)?;
            self.write_f32(&arena_buf, comb_s.offset, &ffn_comb)?;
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
            pre_prev = Some(ffn_pre.clone());
            last_ffn_pre = ffn_pre;
        }

        // Output head: hc_pre (stage A) then output_norm (stage B) on two
        // command buffers joined by an MTLEvent kick/end split.
        self.write_f32(&arena_buf, pre_s.offset, &last_ffn_pre)?;
        let split_signaled = self.hc_pre_then_norm_split(inp, pre_s, cur, &last_ffn_pre)?;
        let _ = split_signaled;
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
        })
    }

    /// Encode `hc_pre` on command buffer A and `rmsnorm_weighted` on
    /// command buffer B, joined by `MTLEvent` kick/end (`dispatch_split`).
    fn hc_pre_then_norm_split(
        &self,
        inp: crate::arena::ArenaSlice,
        pre: crate::arena::ArenaSlice,
        cur: crate::arena::ArenaSlice,
        _last_ffn_pre: &[f32],
    ) -> Result<u64, MetalError> {
        let cfg = self.cfg;
        let arena = self.arena.buffer().clone();
        let arena2 = arena.clone();
        let pso_pre = self.ctx.pso("hc_pre")?;
        let pso_norm = self.ctx.pso("rmsnorm_weighted")?;
        let out_norm = self.output_norm.clone();
        self.ctx.dispatch_split(
            move |enc| {
                crate::ffi::encoder_set_pso(enc, &pso_pre);
                crate::ffi::encoder_set_buffer(enc, &arena, inp.offset, 0);
                crate::ffi::encoder_set_buffer(enc, &arena, pre.offset, 1);
                crate::ffi::encoder_set_buffer(enc, &arena, cur.offset, 2);
                crate::ffi::encoder_set_bytes(
                    enc,
                    &crate::context::u32_bytes(&[cfg.n_embd as u32, cfg.hc as u32, 1]),
                    3,
                );
                crate::ffi::encoder_dispatch_threads(
                    enc,
                    (crate::context::round_up(cfg.n_embd, 128), 1, 1),
                    (128, 1, 1),
                );
            },
            move |enc| {
                crate::ffi::encoder_set_pso(enc, &pso_norm);
                crate::ffi::encoder_set_buffer(enc, &arena2, cur.offset, 0);
                crate::ffi::encoder_set_buffer(enc, &out_norm, 0, 1);
                crate::ffi::encoder_set_buffer(enc, &arena2, cur.offset, 2);
                crate::ffi::encoder_set_bytes(
                    enc,
                    &crate::context::u32_bytes(&[cfg.n_embd as u32, cfg.eps.to_bits(), 1]),
                    3,
                );
                crate::ffi::encoder_dispatch_threads(
                    enc,
                    (crate::context::round_up(cfg.n_embd, 128), 1, 1),
                    (128, 1, 1),
                );
            },
        )
    }
}
