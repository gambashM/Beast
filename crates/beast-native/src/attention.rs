// The doc comments below use aligned technical reference tables (shape/weight
// columns); clippy::doc_overindented_list_items is a markdown-formatting lint
// that flags the aligned continuation lines. The docs are accurate and the
// alignment is intentional for readability, so it is allowed HERE only — every
// code lint stays enforced crate-wide.
#![allow(clippy::doc_overindented_list_items)]

//! DSV4 attention — exact port of the frozen oracle's `build_attention41`
//! (beast-m5 @ 9083e4348, `src/models/deepseek41.cpp:577-947`) plus the
//! per-layer routing derivation (deepseek41.cpp:44-82) and the dense
//! cross-layer KV state it reads/writes.
//!
//! ============ SCOPE / DENSE-RECOMPUTE ASSUMPTIONS ============
//! N1 (docs/native/ENGINE-DESIGN.md §1) recomputes the whole sequence every
//! forward: ONE sequence, n_stream = 1, positions `pos[t] == t` (contiguous
//! from 0 — enforced). No persist planes / snapshots / ring / pruning: the
//! dense path (deepseek41.cpp:898-924) with all rows computed up front
//! reproduces the incremental state machine (port-notes §3/§5). The gather
//! path (deepseek41.cpp:836-897) is mathematically identical to the dense
//! path (same keys+mask, sorted order) and is NOT implemented.
//!
//! ============ SHAPE CONVENTIONS ============
//! All activations are flat f32 slices, token-major: token `t`'s vector for a
//! `D`-wide tensor lives at `[t*D .. (t+1)*D]` (ggml dim0 = features,
//! contiguous). Matrices are `quant::matmul` convention: `n_rows` output
//! features × `n_cols` input features, each weight row `n_cols` elements
//! contiguous, quantized-block layout per `QuantType` — i.e. the raw GGUF
//! bytes of a tensor declared `{in, out}` reinterpreted as `out` rows ×
//! `in` cols (GGUF stores dim0 fastest, so column `o` is contiguous).
//!
//! Per-layer tensors (nt = n_tokens):
//! - `cur` / `out`:  [nt][n_embd]                (attn_norm'd input / attn output)
//! - `qr`:           [nt][q_lora_rank]           (deepseek41.cpp:613)
//! - `q`:            [nt][n_head*n_embd_head]    (:616, roped @offset n_embd_head-n_rot)
//! - window K:       [nt][n_embd_head]           (:620-621, roped; F16-rounded in state)
//! - comp row:       [n_groups][n_embd_head + indexer_head_size] (640 for the real
//!                   model) = [comp_latent 512 roped | index_key 128 roped] (:649-668)
//! - `iq`:           [nt][indexer_n_head*indexer_head_size] (:711, roped @offset ieh-n_rot)
//! - `iw`:           [nt][indexer_n_head]        (:715, scaled by 1/sqrt(ieh*nih))
//! - top-k ids:      [nt][k_sel] row indices into the source's comp rows (:790)
//! - cand block ids: [nt][k_b]   level-1 selection at cand_src (:755-764)
//!
//! Weight bytes: raw GGUF tensor data (little-endian, no header). Norms and
//! sinks are plain f32 slices. `attn_norm` is NOT part of `AttnWeights`: the
//! caller applies it before calling `build_attention41` (deepseek41.cpp:1168-1171).
//!
//! ============ F16 KV (OWNER GUARDRAIL #1, D4) ============
//! Window K AND comp rows are stored F16 (`-ctk f16`): every stored value is
//! passed through `quant::fp16::f32_to_fp16 → fp16_to_f32` at STORE time
//! (mirrors cpy_k, deepseek41.cpp:823/668), so every attention/comp dot
//! product reads F16-rounded values. Hadamard `k_rot` (deepseek41.cpp:816-820,
//! 902-913) is OFF with `-ctk f16` (llama-kv-cache.cpp:303-320) — no rotation
//! anywhere in this module.
//!
//! ============ PARITY NOTES ============
//! - top-k tie order: deterministic value-desc / index-asc (`ops::topk`),
//!   documented ggml deviation (port-notes §5.1). Mask-only use in the dense
//!   path makes order irrelevant for attention; selection-set divergence on
//!   exact ties is measure-zero.
//! - reduction order (indexer head sum, attention weighted sum) is sequential
//!   scalar vs the oracle's SIMD lanes: ~1e-6 residuals, tolerance-absorbed
//!   (port-notes §5.3).
//! - rmsnorm eps = hparams norm_rms_eps (1e-20), F64 square accumulation
//!   (`ops::rmsnorm`, verified).
//!
//! Zero unsafe (crate forbid); scalar only; no new dependencies.

use thiserror::Error;

use crate::loader::Deepseek41Hparams;
use crate::ops::rmsnorm::{mul_weight_row, rms_norm_row};
use crate::ops::rope::{rope_apply, rope_apply_back, RopeRegime};
use crate::ops::softmax::softmax_row_sinks;
use crate::ops::topk::top_k_indices;
use crate::quant::{dense_matmul, f32_to_fp16, fp16_to_f32, KvDtype, MatmulError, QuantType};

/// Attention-layer errors.
#[derive(Debug, Error)]
pub enum AttentionError {
    /// Geometry/shape invariant violated.
    #[error("attention shape error: {0}")]
    Shape(String),
    /// Cross-layer state invariant violated (missing source rows/top-k/etc).
    #[error("attention state error: {0}")]
    State(String),
    /// A configuration this port does not implement (fail loud, never silent).
    #[error("attention unsupported: {0}")]
    Unsupported(&'static str),
    /// Underlying quant matmul failure.
    #[error(transparent)]
    Quant(#[from] MatmulError),
    /// N2-2 Step 2: device-resident GEMV failure (CUDA path I/O error).
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

// ======================================================================
// 1. Per-layer routing (deepseek41.cpp:44-82)
// ======================================================================

/// Per-layer DSV4 routing tables (ENGINE-DESIGN.md §2).
#[derive(Debug, Clone)]
pub struct Routing {
    /// compress ratio per layer (0 = window-only, 1 = HCA, 2 = CSA).
    pub ratio: Vec<u32>,
    /// comp-KV source layer per layer; -1 = window-only.
    pub kv_src: Vec<i32>,
    /// indexer (top-k) source layer per layer; -1 = window-only.
    pub topk_src: Vec<i32>,
}

impl Routing {
    /// Derive `kv_src`/`topk_src` by the "last source at or below il" carry
    /// (deepseek41.cpp:46-66) and validate the candidate-selection rules
    /// (deepseek41.cpp:68-82). `ratios` may be longer than `n_layer` (the
    /// GGUF array has 43 entries for 40 layers); only the first `n_layer`
    /// are used.
    pub fn derive(
        n_layer: usize,
        ratios: &[u32],
        kv_source_layers: &[u32],
        indexer_source_layers: &[u32],
        cand_src: i32,
        cand_topk_blocks: usize,
        cand_block_size: usize,
    ) -> Result<Self, AttentionError> {
        if ratios.len() < n_layer {
            return Err(AttentionError::Shape(format!(
                "compress_ratios len {} < n_layer {n_layer}",
                ratios.len()
            )));
        }
        // out-of-range sources (deepseek41.cpp:38-43)
        for &il in kv_source_layers.iter().chain(indexer_source_layers.iter()) {
            if il as usize >= n_layer {
                return Err(AttentionError::Shape(
                    "kv/index source layer out of range".into(),
                ));
            }
        }
        let mut kv_src = vec![-1i32; n_layer];
        let mut topk_src = vec![-1i32; n_layer];
        let mut last_kv = -1i32;
        let mut last_idx = -1i32;
        for il in 0..n_layer {
            let ratio = ratios[il];
            let is_kv = kv_source_layers.contains(&(il as u32));
            let is_idx = indexer_source_layers.contains(&(il as u32));
            // source layer with ratio 0 (deepseek41.cpp:52-54)
            if (is_kv || is_idx) && ratio == 0 {
                return Err(AttentionError::Shape(format!(
                    "source layer {il} has compress ratio 0"
                )));
            }
            if is_kv {
                last_kv = il as i32;
            }
            if is_idx {
                last_idx = il as i32;
            }
            if ratio == 0 {
                continue; // window-only layers keep -1/-1 (deepseek41.cpp:57-59)
            }
            // ratio without a matching kv/index source (deepseek41.cpp:60-63)
            if ratio > 2
                || last_kv < 0
                || last_idx < last_kv
                || ratios[last_kv as usize] != ratio
                || ratios[last_idx as usize] != ratio
            {
                return Err(AttentionError::Shape(format!(
                    "layer {il}: ratio {ratio} without a matching kv/index source"
                )));
            }
            kv_src[il] = last_kv;
            topk_src[il] = last_idx;
        }

        // candidate selection validation (deepseek41.cpp:68-82)
        if cand_src >= 0 {
            let cs = cand_src as usize;
            if cs >= n_layer
                || topk_src[cs] != cs as i32
                || cand_block_size == 0
                || cand_topk_blocks == 0
            {
                return Err(AttentionError::Shape(
                    "invalid candidate selection (source must be an index source, \
                     block size and top-k blocks > 0)"
                        .into(),
                ));
            }
            for il in cs + 1..n_layer {
                if topk_src[il] == il as i32 && ratios[il] != ratios[cs] {
                    return Err(AttentionError::Shape(
                        "candidate consumers must share the source's compress ratio".into(),
                    ));
                }
            }
        }

        Ok(Self {
            ratio: ratios[..n_layer].to_vec(),
            kv_src,
            topk_src,
        })
    }

    /// Convenience: derive from loaded hparams.
    pub fn from_hparams(h: &Deepseek41Hparams) -> Result<Self, AttentionError> {
        Self::derive(
            h.n_layer,
            &h.compress_ratios,
            &h.kv_source_layers,
            &h.indexer_source_layers,
            h.indexer_cand_src,
            h.indexer_cand_topk_blocks,
            h.indexer_cand_block_size,
        )
    }
}

// ======================================================================
// 2. Attention shape config + rope regimes
// ======================================================================

/// Shape/constant bundle for `build_attention41` (deepseek41.cpp:587-605).
/// All fields pub so tests can build a tiny synthetic config.
#[derive(Debug, Clone)]
pub struct AttentionConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    /// attention head count (64; MQA: n_head_kv == 1).
    pub n_head: usize,
    /// key_length == value_length (512).
    pub n_embd_head: usize,
    /// rope.dimension_count (64), even, <= n_embd_head.
    pub n_rot: usize,
    pub q_lora_rank: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    /// sliding window (128); mask-only limit.
    pub n_swa: usize,
    pub norm_rms_eps: f32,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    /// level-1 candidate-block source layer (-1 disables), 20 for this model.
    pub cand_src: i32,
    pub cand_block_size: usize,
    pub cand_topk_blocks: usize,
    /// rope regime for ratio == 0 layers (deepseek41.cpp:599-605).
    pub rope_plain: RopeRegime,
    /// rope regime for ratio > 0 layers (compressed YaRN).
    pub rope_compressed: RopeRegime,
    /// kq_scale = 1/sqrtf(n_embd_head) (deepseek41.cpp:595).
    pub kq_scale: f32,
    /// indexer weight scale = 1/sqrtf(ieh*nih) (deepseek41.cpp:715).
    pub iw_scale: f32,
    /// cand pin value: +1e30 on the newest block (deepseek41.cpp:405).
    pub cand_pin_value: f32,
}

impl AttentionConfig {
    /// Build from hparams; validates the structural assumptions this port
    /// encodes (MQA, group divisibility, rope dims).
    pub fn from_hparams(h: &Deepseek41Hparams) -> Result<Self, AttentionError> {
        if h.n_head_kv != 1 {
            return Err(AttentionError::Unsupported("MQA-only: n_head_kv != 1"));
        }
        if h.n_rot == 0 || !h.n_rot.is_multiple_of(2) || h.n_rot > h.n_embd_head {
            return Err(AttentionError::Shape(format!(
                "n_rot {} invalid for n_embd_head {}",
                h.n_rot, h.n_embd_head
            )));
        }
        if h.o_groups == 0 || !h.n_head.is_multiple_of(h.o_groups) {
            return Err(AttentionError::Shape(
                "n_head not divisible by o_groups".into(),
            ));
        }
        if !h.indexer_head_size.is_multiple_of(2) || h.indexer_head_size < h.n_rot {
            return Err(AttentionError::Shape(
                "indexer_head_size must be even and >= n_rot".into(),
            ));
        }
        if !h.n_embd_head.is_multiple_of(2) {
            return Err(AttentionError::Shape("n_embd_head must be even".into()));
        }
        Ok(Self {
            n_layer: h.n_layer,
            n_embd: h.n_embd,
            n_head: h.n_head,
            n_embd_head: h.n_embd_head,
            n_rot: h.n_rot,
            q_lora_rank: h.q_lora_rank,
            o_groups: h.o_groups,
            o_lora_rank: h.o_lora_rank,
            n_swa: h.n_swa,
            norm_rms_eps: h.norm_rms_eps,
            indexer_n_head: h.indexer_n_head,
            indexer_head_size: h.indexer_head_size,
            indexer_top_k: h.indexer_top_k,
            cand_src: h.indexer_cand_src,
            cand_block_size: h.indexer_cand_block_size,
            cand_topk_blocks: h.indexer_cand_topk_blocks,
            // deepseek41.cpp:598-605: ratio==0 -> plain base; ratio>0 -> compressed YaRN
            rope_plain: RopeRegime::plain(h.rope_freq_base),
            rope_compressed: RopeRegime::compressed(
                h.compress_rope_freq_base,
                h.rope_scaling_factor,
                h.rope_beta_fast,
                h.rope_beta_slow,
                h.rope_orig_ctx as i32,
            ),
            kq_scale: 1.0 / (h.n_embd_head as f32).sqrt(),
            iw_scale: 1.0 / ((h.indexer_head_size * h.indexer_n_head) as f32).sqrt(),
            cand_pin_value: 1e30,
        })
    }

    /// Per-layer rope regime (deepseek41.cpp:598-605).
    pub fn regime(&self, ratio: u32) -> RopeRegime {
        if ratio == 0 {
            self.rope_plain
        } else {
            self.rope_compressed
        }
    }

    /// rope offset for 512-d q/kv/comp-latent rows: n_embd_head - n_rot (448).
    pub fn q_rope_offset(&self) -> usize {
        self.n_embd_head - self.n_rot
    }

    /// rope offset for index-key rows: indexer_head_size - n_rot (64).
    pub fn ik_rope_offset(&self) -> usize {
        self.indexer_head_size - self.n_rot
    }

    /// comp row width: n_embd_head + indexer_head_size (640).
    pub fn comp_row_dim(&self) -> usize {
        self.n_embd_head + self.indexer_head_size
    }
}

// ======================================================================
// 3. Weights
// ======================================================================

/// One quantized weight matrix in `quant::matmul` convention: `n_rows`
/// output features × `n_cols` input features, rows contiguous, GGUF block
/// layout. `bytes.len()` must be `n_rows * n_cols / block_elems * block_bytes`.
#[derive(Debug, Clone)]
pub struct QuantMat {
    pub ty: QuantType,
    pub bytes: Vec<u8>,
    pub n_rows: usize,
    pub n_cols: usize,
    /// N2-2 Step 2: device-resident weight (VRAM). When Some, `matmul_rows`
    /// runs the resident CUDA GEMV instead of the CPU `quant::matmul` — the
    /// `bytes` field is then EMPTY (the weight never round-trips the host).
    /// Geometry (`n_rows`, `n_cols`) still describes the FULL matrix; row
    /// slices index into the device tensor.
    pub dev: Option<beast_ffi::cuda::DeviceTensor>,
}

impl QuantMat {
    fn row_bytes(&self) -> usize {
        self.n_cols / self.ty.block_elems() * self.ty.block_bytes()
    }

    /// `y[0..nrows] = W[row0..row0+nrows] · x` (quantized-activation pipeline,
    /// D11 — the oracle quantizes src1 per column vector, reproduced by
    /// `quant::matmul`). N2-2 Step 2: when this matrix is DEVICE-RESIDENT
    /// (`dev` set), the row slice runs as a resident CUDA GEMV instead — the
    /// kernel reproduces the same activation quantization + dot structure per
    /// format (Step-1 contract); only the f32 accumulation is reordered.
    fn matmul_rows(
        &self,
        x: &[f32],
        y: &mut [f32],
        row0: usize,
        nrows: usize,
    ) -> Result<(), AttentionError> {
        if let Some(dev) = &self.dev {
            let view = dev.slice(row0, nrows)?;
            crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || view.gemv(x, y))?;
            return Ok(());
        }
        let rb = self.row_bytes();
        let start = row0 * rb;
        let end = start
            .checked_add(nrows * rb)
            .ok_or_else(|| AttentionError::Shape("wo_a row slice overflow".into()))?;
        let slice = self.bytes.get(start..end).ok_or_else(|| {
            AttentionError::Shape(format!(
                "weight rows [{row0}, {}) exceed {} bytes",
                row0 + nrows,
                self.bytes.len()
            ))
        })?;
        // N3-2 Step 2: spilled CPU dense -> AVX-512 dense_matmul for
        // Q6_K/Q5_K/Q8_0 (bit-exact vs matmul; env/feature fallback inside);
        // GPU-resident branch above is untouched.
        crate::gpu::time_phase(crate::gpu::PHASE_DENSE_CPU, || {
            dense_matmul(self.ty, slice, nrows, self.n_cols, x, y)
        })?;
        Ok(())
    }

    /// Batched `matmul_rows` for `nt` token inputs: when the matrix is
    /// device-resident, all `nt` GEMVs run as ONE DenseStream sub-block
    /// (one H2D stage + one D2H + one sync, instead of `nt` per-token
    /// syncs). Otherwise falls back to per-token `matmul_rows`.
    /// `xs`/`ys` are token-major slices of length `n_cols` / `nrows`.
    fn matmul_rows_batch(
        &self,
        xs: &[f32],
        ys: &mut [f32],
        nt: usize,
        n_cols: usize,
        row0: usize,
        nrows: usize,
    ) -> Result<(), AttentionError> {
        if nt <= 1 {
            return self.matmul_rows(&xs[..n_cols], &mut ys[..nrows], row0, nrows);
        }
        let Some(dev) = &self.dev else {
            for t in 0..nt {
                self.matmul_rows(
                    &xs[t * n_cols..(t + 1) * n_cols],
                    &mut ys[t * nrows..(t + 1) * nrows],
                    row0,
                    nrows,
                )?;
            }
            return Ok(());
        };
        let view = dev.slice(row0, nrows)?;
        // DenseStream staging caps: inputs 8 MiB (DEV_X_CAP/PIN_X_CAP)
        // and outputs 4M floats (DEV_Y_CAP_F32). Sub-batch so one run
        // fits both (leaving margin below the caps).
        let per_run = (1_900_000usize / n_cols.max(1))
            .min(4_000_000usize / nrows.max(1))
            .max(1);
        for base in (0..nt).step_by(per_run) {
            let count = per_run.min(nt - base);
            crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || {
                use beast_ffi::cuda::{with_dense_stream, Item};
                let items: Vec<Item> = (0..count)
                    .map(|i| {
                        let t = base + i;
                        Item {
                            w: &view,
                            x: &xs[t * n_cols..(t + 1) * n_cols],
                        }
                    })
                    .collect();
                let mut outs: Vec<&mut [f32]> = ys[base * nrows..(base + count) * nrows]
                    .chunks_mut(nrows)
                    .collect();
                with_dense_stream(|s| s.run(&items, &mut outs))
            })?;
        }
        Ok(())
    }
}

/// Per-layer attention weight bundle. Fields mirror the C++ tensor set
/// (deepseek41.cpp:169-198); presence rules match: comp weights exist only at
/// kv-source layers (`dsv41_kv_src[il] == il`, :186-194, `wgate` only for
/// ratio > 1), indexer q_b/proj only at indexer-source layers (:195-198).
///
/// GGUF name per field (Agent C loads by these):
/// - `wq_a`      `blk.N.attn_q_a.weight`      {q_lora_rank rows, n_embd cols}
/// - `q_a_norm`  `blk.N.attn_q_a_norm.weight` [q_lora_rank]
/// - `wq_b`      `blk.N.attn_q_b.weight`      {n_head*n_embd_head, q_lora_rank}
/// - `wkv`       `blk.N.attn_kv.weight`       {n_embd_head, n_embd}
/// - `kv_norm`   `blk.N.attn_kv_a_norm.weight` [n_embd_head]
/// - `sinks`     `blk.N.attn_sinks.weight`    [n_head]
/// - `wo_a`      `blk.N.attn_output_a.weight` GGUF {4096, 8192} reshaped; here
///               viewed as `o_groups*o_lora_rank` rows (n = r + o_lora_rank*g)
///               × `(n_head/o_groups)*n_embd_head` cols (contraction dim
///               contiguous, matching the GGUF dim0-fastest layout). Group g
///               uses rows [g*o_lora_rank, (g+1)*o_lora_rank).
/// - `wo_b`      `blk.N.attn_output_b.weight` {n_embd rows, o_groups*o_lora_rank cols}
/// - `comp_wkv`    `blk.N.attn_compressor_kv.weight`   {n_embd_head, n_embd}
/// - `comp_wgate`  `blk.N.attn_compressor_gate.weight` {n_embd_head, n_embd}
/// - `comp_norm`   `blk.N.attn_compressor_norm.weight` [n_embd_head]
/// - `idx_k`       `blk.N.indexer.attn_k.weight`       {ieh, n_embd_head}
/// - `idx_k_norm`  `blk.N.indexer.k_norm.weight`       [ieh]
/// - `idx_qb`      `blk.N.indexer.attn_q_b.weight`     {nih*ieh, q_lora_rank}
/// - `idx_proj`    `blk.N.indexer.proj.weight`         [nih, n_embd]
#[derive(Debug, Clone)]
pub struct AttnWeights {
    pub wq_a: QuantMat,
    pub q_a_norm: Vec<f32>,
    pub wq_b: QuantMat,
    pub wkv: QuantMat,
    pub kv_norm: Vec<f32>,
    pub sinks: Vec<f32>,
    pub wo_a: QuantMat,
    pub wo_b: QuantMat,
    /// kv-source layers only (deepseek41.cpp:187).
    pub comp_wkv: Option<QuantMat>,
    /// kv-source layers with ratio > 1 only (deepseek41.cpp:189-191).
    pub comp_wgate: Option<QuantMat>,
    /// kv-source layers only (deepseek41.cpp:188).
    pub comp_norm: Option<Vec<f32>>,
    /// kv-source layers only (deepseek41.cpp:192).
    pub idx_k: Option<QuantMat>,
    /// kv-source layers only (deepseek41.cpp:193).
    pub idx_k_norm: Option<Vec<f32>>,
    /// indexer-source layers only (deepseek41.cpp:196).
    pub idx_qb: Option<QuantMat>,
    /// indexer-source layers only (deepseek41.cpp:197).
    pub idx_proj: Option<QuantMat>,
}

// ======================================================================
// 4. Dense cross-layer KV state
// ======================================================================

/// Dense per-forward state accumulated during the layer loop (ENGINE-DESIGN
/// §3). Created fresh per forward (dense recompute): `Dsv4State::new(
/// n_layer, window_k_dim, comp_row_dim, nt)`. All stored floats are
/// F16-rounded at store time (guardrail #1): window K rows and comp rows.
#[derive(Debug, Clone)]
pub struct Dsv4State {
    /// Committed total positions (rows stored so far). During a chunked
    /// forward this is the chunk's `start_pos`; `pending_tokens` holds
    /// the chunk size until `commit_chunk` runs after all layers.
    n_tokens: usize,
    /// Chunk size in flight (0 when idle / chunk-0 dense state).
    pending_tokens: usize,
    comp_row_dim: usize,
    /// window K row width (n_embd_head).
    window_k_dim: usize,
    /// per layer: [nt][n_embd_head] F16-rounded roped window K (None until
    /// the layer runs).
    window_k: Vec<Option<Vec<f32>>>,
    /// per SOURCE layer (indexed by kv_src): [n_groups][comp_row_dim]
    /// F16-rounded rows; row g covers positions [g*ratio, (g+1)*ratio).
    comp_rows: Vec<Option<Vec<f32>>>,
    /// per indexer-source layer (indexed by topk_src): [nt][k_sel] comp-row
    /// ids (None until the source runs).
    topk: Vec<Option<Vec<u32>>>,
    /// N3-3 Step 1: KV storage dtype. `Fp16` (default) keeps the f32
    /// (F16-rounded at store) buffers above — byte-identical to the
    /// pre-N3-3 path. `Fp8`/`Fp4` pack rows into `*_packed` instead and
    /// attention/indexer reads dequantize fused, per row, inside the
    /// dot/accumulate loops (`quant::kv`).
    dtype: KvDtype,
    /// RoPE tail width (n_rot) — the protected segment suffix of every
    /// stored row (0 when dtype == Fp16; packed storage is never built).
    n_rot: usize,
    /// Packed window K: per layer, concatenated `encode_segment` rows of
    /// width `window_k_dim` (rope tail `n_rot`).
    window_k_packed: Vec<Option<Vec<u8>>>,
    /// Packed comp rows: per source layer, concatenated `encode_row` rows
    /// of segments [(0, window_k_dim), (window_k_dim, comp_row_dim - window_k_dim)].
    comp_rows_packed: Vec<Option<Vec<u8>>>,
    // ---- N3-3 Step 2: hot slot-keeping ----
    /// Slot-keeping master switch (default on). Off = Step-1 storage
    /// behaviour only (no resident copies, no prefetch staging).
    slot_keeping: bool,
    /// Pinned sink window-K rows: per layer, `n_sink` F16-rounded f32 rows
    /// (position < n_sink). Built only for compressed dtypes (Fp16 already
    /// keeps every window row in `window_k`); never evicted.
    resident_sink: Vec<Option<Vec<Vec<f32>>>>,
    /// Pinned sliding-window window-K rows: per layer, `(pos, F16-rounded
    /// row)` ring capped at `n_swa` entries (streaming) or the last `n_swa`
    /// rows of the dense batch. Oldest non-sink rows evict as the window
    /// slides. Compressed dtypes only.
    resident_recent: Vec<Vec<(usize, Vec<f32>)>>,
    /// First `n_sink` window-K positions are pinned resident. The sink
    /// logit itself is a per-head scalar in `softmax_row_sinks`
    /// (ops/softmax.rs:42-54, denominator-only); the codebase has no
    /// token-indexed sink list, so the pinned "sink tokens" are the
    /// first `n_sink` positions (classic attention-sink convention).
    n_sink: usize,
    /// Sliding-window width (`cfg.n_swa`, 128 real model): window-K rows
    /// within `n_swa` positions of the current query are pinned resident.
    n_swa: usize,
    /// Cold comp rows staged by `drain_prefetch`: `(src, row) -> packed
    /// row bytes`. Attention reads staged rows from here (hit) instead of
    /// the packed buffer (miss). Compressed dtypes only.
    cold_stage: std::collections::BTreeMap<(usize, usize), Vec<u8>>,
    /// Prefetch queue: `(src, row)` ids awaiting drain, in queue order.
    prefetch_pending: std::collections::VecDeque<(usize, usize)>,
    /// Rows already staged or prefetched (dedup for queue/drain).
    prefetched: std::collections::HashSet<(usize, usize)>,
    /// Slot-keeping counters (see `KvStats`).
    kv_hits: u64,
    kv_misses: u64,
    kv_prefetch_loads: u64,
    kv_prefetches_queued: u64,
    kv_evictions: u64,
    /// Attention key-scoring time (all three build paths), ns + queries.
    attn_ns: u64,
    attn_queries: u64,
    /// k_sel per indexer-source layer = min(n_comp, indexer_top_k).
    topk_k: Vec<usize>,
    /// level-1 candidate block ids at cand_src: [nt][k_b].
    cand_sel: Option<Vec<u32>>,
    cand_k: usize,
    // ---- N2-1 streaming (incremental append) state ----
    // Dense recompute never READS these fields (its outputs are pure
    // functions of the tokens); they exist so `build_attention41_step` can
    // continue a dense prefill token by token with BIT-IDENTICAL results.
    /// Per-layer compressor scratch at kv-source layers: `(s_kv, s_sc)`,
    /// each flat `[n_tokens][n_embd_head]` raw F32 (unrounded — the dense
    /// path keeps them as local scratch). CAPTURED by `build_attention41`
    /// so that after a dense prefill, a streaming step can pool a comp
    /// group whose earlier tokens predate the step (ratio > 1 boundaries).
    comp_scratch: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    /// Per indexer-source layer, streaming top-k rows: row `t` is the
    /// variable-width id list `min(n_comp(t), indexer_top_k)` — the width
    /// GROWS as comp rows complete (dense's single `topk_k` cannot express
    /// that). Only the streaming path reads/writes these.
    topk_rows: Vec<Option<Vec<Vec<u32>>>>,
    /// Streaming level-1 candidate rows at cand_src: row `t` = block ids
    /// (width `min(n_blk(t), cand_topk_blocks)`; also variable).
    cand_rows: Option<Vec<Vec<u32>>>,
}

/// N3-3 Step 2 slot-keeping telemetry (see `Dsv4State::kv_stats`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct KvStats {
    /// Pinned resident tier, logical fp16 bytes (not measured VRAM).
    pub kv_bytes_vram: usize,
    /// Cold tier bytes (packed comp rows; logical fp16 in Fp16 mode).
    pub kv_bytes_ddr5: usize,
    /// Resident/prefetched key reads / all key reads (0..=1).
    pub kv_hit_rate: f64,
    /// Attention key-scoring ms per query token.
    pub attn_ms_per_tok: f64,
    pub hits: u64,
    pub misses: u64,
    pub prefetch_loads: u64,
    pub prefetches_queued: u64,
    /// Recent-ring evictions (non-sink rows sliding out of the window).
    pub evictions: u64,
    /// Pinned window-K rows per layer (sinks + recent window).
    pub pinned_rows_per_layer: usize,
    /// Number of layers/sources with stored comp rows.
    pub cold_rows: usize,
    pub dtype: KvDtype,
}

impl KvStats {
    /// Additive merge (WiredBackend accumulates across forwards).
    pub fn add(&mut self, o: &KvStats) {
        self.kv_bytes_vram = self.kv_bytes_vram.max(o.kv_bytes_vram);
        self.kv_bytes_ddr5 = self.kv_bytes_ddr5.max(o.kv_bytes_ddr5);
        self.hits += o.hits;
        self.misses += o.misses;
        self.prefetch_loads += o.prefetch_loads;
        self.prefetches_queued += o.prefetches_queued;
        self.evictions += o.evictions;
        self.pinned_rows_per_layer = self.pinned_rows_per_layer.max(o.pinned_rows_per_layer);
        self.cold_rows = self.cold_rows.max(o.cold_rows);
        self.dtype = o.dtype;
        let denom = self.hits + self.misses;
        self.kv_hit_rate = if denom == 0 {
            0.0
        } else {
            self.hits as f64 / denom as f64
        };
        // attn_ms_per_tok is a per-state ratio; accumulation keeps the
        // latest state's value (parity dumps read the final forward's).
        self.attn_ms_per_tok = o.attn_ms_per_tok;
    }
}

/// N3-3 Step 3: serializable image of a `Dsv4State` (all buffers the
/// attention kernels read, plus the compressor scratch a streaming step
/// needs to pool an incomplete trailing group). Excludes the volatile
/// slot-keeping bookkeeping (prefetch queue / staging / counters) — those
/// are rebuilt deterministically on restore; the resident-tier ROWS
/// themselves are included because they are F16-rounded copies that cannot
/// be re-derived from packed bytes (see `kv_snapshot`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SnapshotFields {
    pub n_tokens: usize,
    pub n_layer: usize,
    pub window_k_dim: usize,
    pub comp_row_dim: usize,
    pub n_rot: usize,
    pub n_sink: usize,
    pub n_swa: usize,
    pub slot_keeping: bool,
    pub dtype: KvDtype,
    pub window_k: Vec<Option<Vec<f32>>>,
    pub comp_rows: Vec<Option<Vec<f32>>>,
    pub topk: Vec<Option<Vec<u32>>>,
    pub topk_k: Vec<usize>,
    pub cand_sel: Option<Vec<u32>>,
    pub cand_k: usize,
    pub comp_scratch: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    pub window_k_packed: Vec<Option<Vec<u8>>>,
    pub comp_rows_packed: Vec<Option<Vec<u8>>>,
    pub resident_sink: Vec<Option<Vec<Vec<f32>>>>,
    pub resident_recent: Vec<Vec<(usize, Vec<f32>)>>,
}

impl Dsv4State {
    /// N3-3 Step 3: export the serializable image of this state.
    pub(crate) fn snapshot_fields(&self) -> SnapshotFields {
        SnapshotFields {
            n_tokens: self.n_tokens,
            n_layer: self.window_k.len(),
            window_k_dim: self.window_k_dim,
            comp_row_dim: self.comp_row_dim,
            n_rot: self.n_rot,
            n_sink: self.n_sink,
            n_swa: self.n_swa,
            slot_keeping: self.slot_keeping,
            dtype: self.dtype,
            window_k: self.window_k.clone(),
            comp_rows: self.comp_rows.clone(),
            topk: self.topk.clone(),
            topk_k: self.topk_k.clone(),
            cand_sel: self.cand_sel.clone(),
            cand_k: self.cand_k,
            comp_scratch: self.comp_scratch.clone(),
            window_k_packed: self.window_k_packed.clone(),
            comp_rows_packed: self.comp_rows_packed.clone(),
            resident_sink: self.resident_sink.clone(),
            resident_recent: self.resident_recent.clone(),
        }
    }

    /// N3-3 Step 3: install a snapshot image, replacing every data buffer.
    /// Prefetch/staging/counter state resets to fresh (deterministic rebuild
    /// on the next attention read); resident rows come from the image.
    pub(crate) fn install_snapshot(&mut self, f: SnapshotFields) {
        debug_assert_eq!(f.n_layer, self.window_k.len());
        self.n_tokens = f.n_tokens;
        self.window_k_dim = f.window_k_dim;
        self.comp_row_dim = f.comp_row_dim;
        self.n_rot = f.n_rot;
        self.n_sink = f.n_sink;
        self.n_swa = f.n_swa;
        self.slot_keeping = f.slot_keeping;
        self.dtype = f.dtype;
        self.window_k = f.window_k;
        self.comp_rows = f.comp_rows;
        self.topk = f.topk;
        self.topk_k = f.topk_k;
        self.cand_sel = f.cand_sel;
        self.cand_k = f.cand_k;
        self.comp_scratch = f.comp_scratch;
        self.window_k_packed = f.window_k_packed;
        self.comp_rows_packed = f.comp_rows_packed;
        self.resident_sink = f.resident_sink;
        self.resident_recent = f.resident_recent;
        self.cold_stage.clear();
        self.prefetch_pending.clear();
        self.prefetched.clear();
        self.kv_hits = 0;
        self.kv_misses = 0;
        self.kv_prefetch_loads = 0;
        self.kv_prefetches_queued = 0;
        self.kv_evictions = 0;
        self.attn_ns = 0;
        self.attn_queries = 0;
    }

    /// N3-3 Step 3 (warm restore): drop the LAST token's window-K rows,
    /// compressor-scratch rows, and any comp row a group completed on
    /// that token (`n_tokens % ratio == 0` per source, via `ratios`), so
    /// the streaming step at `n_tokens - 1` re-pushes/re-pools them from
    /// its own `cur` bit-identically. Requires `n_tokens >= 1`; top-k /
    /// cand are untouched (the step recomputes its own rows).
    pub(crate) fn drop_last_token(&mut self, ratios: &[u32]) {
        assert!(self.n_tokens >= 1, "drop_last_token on empty state");
        let last = self.n_tokens - 1;
        if self.dtype == KvDtype::Fp16 {
            for slot in self.window_k.iter_mut().flatten() {
                slot.truncate(last * self.window_k_dim);
            }
        } else {
            let rl = self.window_packed_row_len();
            for slot in self.window_k_packed.iter_mut().flatten() {
                slot.truncate(last * rl);
            }
        }
        // A comp group completed by the last token (n_tokens % ratio == 0)
        // must be dropped too: the replay step re-pools it from the
        // truncated scratch and asserts group order against comp_n_rows.
        for (src, slot) in self.comp_rows.iter_mut().enumerate() {
            if let Some(v) = slot {
                if ratios
                    .get(src)
                    .is_some_and(|&r| r > 0 && self.n_tokens.is_multiple_of(r as usize))
                {
                    v.truncate(v.len().saturating_sub(self.comp_row_dim));
                }
            }
        }
        let packed_rl = self.comp_packed_row_len();
        for (src, slot) in self.comp_rows_packed.iter_mut().enumerate() {
            if let Some(v) = slot {
                if ratios
                    .get(src)
                    .is_some_and(|&r| r > 0 && self.n_tokens.is_multiple_of(r as usize))
                {
                    v.truncate(v.len().saturating_sub(packed_rl));
                }
            }
        }
        for slot in self.comp_scratch.iter_mut().flatten() {
            slot.0.truncate(last * self.window_k_dim);
            slot.1.truncate(last * self.window_k_dim);
        }
        for ring in self.resident_recent.iter_mut() {
            ring.retain(|(p, _)| *p != last);
        }
        self.n_tokens = last;
    }

    #[cfg(test)]
    pub(crate) fn seed_window_k_for_test(&mut self, il: usize, rows: &[f32]) {
        self.set_window_k(il, rows);
    }

    #[cfg(test)]
    pub(crate) fn seed_comp_row_for_test(&mut self, src: usize, g: usize, row: &[f32]) {
        self.set_comp_row(src, g, row);
    }

    pub fn new(n_layer: usize, window_k_dim: usize, comp_row_dim: usize, n_tokens: usize) -> Self {
        Self::with_dtype(
            n_layer,
            window_k_dim,
            comp_row_dim,
            n_tokens,
            KvDtype::Fp16,
            0,
        )
    }

    /// N3-3 Step 1: dtype-aware constructor. `dtype == Fp16` is identical
    /// to `new`; compressed dtypes pack every stored row at store time.
    /// N3-3 Step 2: slot-keeping on with sink-only pinning (`n_swa = 0`);
    /// wired uses `with_dtype_window` with the real `cfg.n_swa`.
    pub fn with_dtype(
        n_layer: usize,
        window_k_dim: usize,
        comp_row_dim: usize,
        n_tokens: usize,
        dtype: KvDtype,
        n_rot: usize,
    ) -> Self {
        Self::with_dtype_window(
            n_layer,
            window_k_dim,
            comp_row_dim,
            n_tokens,
            dtype,
            n_rot,
            1,
            0,
        )
    }

    /// N3-3 Step 2: dtype + slot-keeping window constructor. `n_sink`
    /// first positions and the most recent `n_swa` window-K positions are
    /// pinned in the resident (fp16) tier; all other KV stays in the cold
    /// tier (packed `fp8`/`fp4`, or the fp16 buffer for `Fp16`).
    #[allow(clippy::too_many_arguments)] // constructor mirrors with_dtype + window
    pub fn with_dtype_window(
        n_layer: usize,
        window_k_dim: usize,
        comp_row_dim: usize,
        n_tokens: usize,
        dtype: KvDtype,
        n_rot: usize,
        n_sink: usize,
        n_swa: usize,
    ) -> Self {
        debug_assert!(dtype == KvDtype::Fp16 || n_rot > 0);
        Self {
            n_tokens,
            pending_tokens: 0,
            comp_row_dim,
            window_k_dim,
            window_k: (0..n_layer).map(|_| None).collect(),
            comp_rows: (0..n_layer).map(|_| None).collect(),
            topk: (0..n_layer).map(|_| None).collect(),
            topk_k: vec![0; n_layer],
            cand_sel: None,
            cand_k: 0,
            comp_scratch: (0..n_layer).map(|_| None).collect(),
            topk_rows: (0..n_layer).map(|_| None).collect(),
            cand_rows: None,
            dtype,
            n_rot,
            window_k_packed: (0..n_layer).map(|_| None).collect(),
            comp_rows_packed: (0..n_layer).map(|_| None).collect(),
            slot_keeping: true,
            resident_sink: (0..n_layer).map(|_| None).collect(),
            resident_recent: vec![Vec::new(); n_layer],
            n_sink,
            n_swa,
            cold_stage: std::collections::BTreeMap::new(),
            prefetch_pending: std::collections::VecDeque::new(),
            prefetched: std::collections::HashSet::new(),
            kv_hits: 0,
            kv_misses: 0,
            kv_prefetch_loads: 0,
            kv_prefetches_queued: 0,
            kv_evictions: 0,
            attn_ns: 0,
            attn_queries: 0,
        }
    }

    /// N3-3 Step 2: enable/disable slot-keeping (resident copies +
    /// prefetch staging). Numerics are unaffected either way in Fp16;
    /// compressed modes read sink/recent rows from the fp16 resident
    /// tier only when enabled.
    pub fn set_slot_keeping(&mut self, on: bool) {
        self.slot_keeping = on;
    }

    pub fn slot_keeping(&self) -> bool {
        self.slot_keeping
    }

    pub fn n_sink(&self) -> usize {
        self.n_sink
    }

    pub fn slot_n_swa(&self) -> usize {
        self.n_swa
    }

    /// Pinned window-K positions for a sequence of `nt` rows: the first
    /// `n_sink` positions plus the last `n_swa` positions (no double
    /// count). The hot set is exactly these positions.
    fn pinned_positions(nt: usize, n_sink: usize, n_swa: usize) -> usize {
        let sink = n_sink.min(nt);
        let recent = n_swa.min(nt.saturating_sub(sink));
        sink + recent
    }

    /// Resident (pinned) window-K row `(il, u)`, if kept in the fp16
    /// resident tier (compressed dtypes only; Fp16 reads `window_k`).
    pub fn resident_window_row(&self, il: usize, u: usize) -> Option<&[f32]> {
        if !self.slot_keeping || self.dtype == KvDtype::Fp16 {
            return None;
        }
        if u < self.n_sink {
            let rows = self.resident_sink.get(il)?.as_ref()?;
            return rows.get(u).map(|v| v.as_slice());
        }
        self.resident_recent
            .get(il)?
            .iter()
            .find(|(p, _)| *p == u)
            .map(|(_, v)| v.as_slice())
    }

    /// Queue cold comp rows `(src, j)` for prefetch (slab
    /// `queue_prefetch` shape: enqueue only, no data movement).
    /// Already-staged rows are dropped; duplicates are deduped.
    pub fn queue_prefetch(&mut self, src: usize, rows: &[u32]) {
        if !self.slot_keeping {
            return;
        }
        for &j in rows {
            let key = (src, j as usize);
            if !self.prefetched.contains(&key) && !self.prefetch_pending.contains(&key) {
                self.prefetch_pending.push_back(key);
                self.kv_prefetches_queued += 1;
            }
        }
    }

    /// Queue every comp row `0..n_rows` of source `src` (dense schedule:
    /// ahead of the whole attention section).
    pub fn queue_prefetch_all(&mut self, src: usize, n_rows: usize) {
        let rows: Vec<u32> = (0..n_rows as u32).collect();
        self.queue_prefetch(src, &rows);
    }

    /// Drain the prefetch queue (slab `drain_prefetch` shape): stage each
    /// pending packed comp row's bytes for the next attention read.
    /// Returns the number newly staged. In Fp16 mode rows are marked
    /// prefetched (the f32 buffer is already in RAM) without staging.
    pub fn drain_prefetch(&mut self) -> usize {
        if !self.slot_keeping || self.prefetch_pending.is_empty() {
            return 0;
        }
        let pending: Vec<(usize, usize)> = self.prefetch_pending.drain(..).collect();
        let mut staged = 0usize;
        for (src, j) in pending {
            if self.prefetched.contains(&(src, j)) {
                continue;
            }
            if self.dtype != KvDtype::Fp16 {
                // Stage a copy of the packed row bytes; attention reads
                // staged bytes first (hit) — same bytes as a direct fetch.
                let row = self.comp_packed_row(src, j).to_vec();
                self.cold_stage.insert((src, j), row);
            } else if self.comp_n_rows(src) <= j {
                continue; // row not stored yet: leave unmarked, retry later
            }
            self.prefetched.insert((src, j));
            self.kv_prefetch_loads += 1;
            staged += 1;
        }
        staged
    }

    /// Queue + drain cold comp rows ahead of an attention read.
    pub fn prefetch_comp_rows(&mut self, src: usize, rows: &[u32]) -> usize {
        self.queue_prefetch(src, rows);
        self.drain_prefetch()
    }

    /// Staged (prefetched) packed segment bytes of comp row `j`, segment
    /// `seg`, if drained; else `None` (caller falls back to direct fetch).
    pub fn comp_staged_segment(&self, src: usize, j: usize, seg: usize) -> Option<&[u8]> {
        let row = self.cold_stage.get(&(src, j))?;
        let segs = [
            (0, self.window_k_dim),
            (self.window_k_dim, self.comp_row_dim - self.window_k_dim),
        ];
        let off = crate::quant::packed_segment_offset(&segs, self.n_rot, self.dtype, seg);
        let len = crate::quant::packed_segment_len(segs[seg].1, self.n_rot, self.dtype);
        Some(&row[off..off + len])
    }

    /// Pure count of one query's key reads for `kv_hit_rate`: window
    /// keys hit when served from the fp16 resident tier, cold comp
    /// keys hit when staged by prefetch, else misses (direct
    /// packed/f32 read). Callers accumulate after their buffer borrows
    /// end (see `add_key_counts`).
    fn key_read_counts(&self, il: usize, rd: usize, n_win: usize, n_comp: usize) -> (u64, u64) {
        if !self.slot_keeping {
            return (0, 0);
        }
        let mut hits = 0u64;
        let mut misses = 0u64;
        for u in 0..n_win {
            if self.resident_window_row(il, u).is_some() {
                hits += 1;
            } else {
                misses += 1;
            }
        }
        for j in 0..n_comp {
            let hit = if self.dtype != KvDtype::Fp16 {
                self.cold_stage.contains_key(&(rd, j))
            } else {
                self.prefetched.contains(&(rd, j))
            };
            if hit {
                hits += 1;
            } else {
                misses += 1;
            }
        }
        (hits, misses)
    }

    fn add_key_counts(&mut self, hits: u64, misses: u64) {
        self.kv_hits += hits;
        self.kv_misses += misses;
    }

    /// Record attention key-scoring time (`ns` over `queries` queries).
    fn note_attn(&mut self, ns: u64, queries: u64) {
        self.attn_ns = self.attn_ns.saturating_add(ns);
        self.attn_queries = self.attn_queries.saturating_add(queries);
    }

    /// N3-3 Step 2 telemetry snapshot. Definitions:
    /// - `kv_bytes_vram`: pinned resident tier, logical fp16 bytes
    ///   (pinned window-K rows x window_k_dim x 2, summed over layers
    ///   with stored window K). This system has no separate VRAM KV
    ///   tier (KV is CPU-resident; CUDA is dense GEMV only), so this
    ///   is the pinned resident pool's byte count — NOT measured VRAM.
    /// - `kv_bytes_ddr5`: cold tier bytes — packed comp-row buffers
    ///   (compressed dtypes) or logical fp16 comp-row bytes (Fp16).
    /// - `kv_hit_rate`: resident/prefetched key reads / all key reads.
    /// - `attn_ms_per_tok`: attention key-scoring ns / queries.
    pub fn kv_stats(&self) -> KvStats {
        let layers_stored = match self.dtype {
            KvDtype::Fp16 => self.window_k.iter().filter(|o| o.is_some()).count(),
            _ => self.window_k_packed.iter().filter(|o| o.is_some()).count(),
        };
        let pinned = Self::pinned_positions(self.n_tokens, self.n_sink, self.n_swa);
        let kv_bytes_vram = layers_stored * pinned * self.window_k_dim * 2;
        let kv_bytes_ddr5: usize = match self.dtype {
            KvDtype::Fp16 => self
                .comp_rows
                .iter()
                .filter_map(|o| o.as_ref())
                .map(|v| v.len() * 2)
                .sum(),
            _ => self
                .comp_rows_packed
                .iter()
                .filter_map(|o| o.as_ref())
                .map(Vec::len)
                .sum(),
        };
        let denom = self.kv_hits + self.kv_misses;
        KvStats {
            kv_bytes_vram,
            kv_bytes_ddr5,
            kv_hit_rate: if denom == 0 {
                0.0
            } else {
                self.kv_hits as f64 / denom as f64
            },
            attn_ms_per_tok: if self.attn_queries == 0 {
                0.0
            } else {
                self.attn_ns as f64 / self.attn_queries as f64 / 1e6
            },
            hits: self.kv_hits,
            misses: self.kv_misses,
            prefetch_loads: self.kv_prefetch_loads,
            prefetches_queued: self.kv_prefetches_queued,
            evictions: self.kv_evictions,
            pinned_rows_per_layer: pinned,
            cold_rows: match self.dtype {
                KvDtype::Fp16 => self.comp_rows.iter().filter(|o| o.is_some()).count(),
                _ => self.comp_rows_packed.iter().filter(|o| o.is_some()).count(),
            },
            dtype: self.dtype,
        }
    }

    /// Pin one window-K row into the resident tier (compressed dtypes
    /// only; Fp16's `window_k` is already fp16). Sink rows go to the
    /// never-evicted sink set; other rows enter the recent ring.
    fn pin_window_row(&mut self, il: usize, pos: usize, row: &[f32]) {
        if !self.slot_keeping || self.dtype == KvDtype::Fp16 {
            return;
        }
        let rounded: Vec<f32> = row.iter().map(|&v| f16_round(v)).collect();
        if pos < self.n_sink {
            let slot = self.resident_sink[il].get_or_insert_with(Vec::new);
            if pos >= slot.len() {
                slot.resize(pos + 1, Vec::new());
            }
            slot[pos] = rounded;
        } else if self.n_swa > 0 {
            let ring = &mut self.resident_recent[il];
            if let Some(entry) = ring.iter_mut().find(|(p, _)| *p == pos) {
                entry.1 = rounded;
            } else {
                ring.push((pos, rounded));
            }
            // Evict rows that have slid out of the recent window.
            let keep_from = (pos + 1).saturating_sub(self.n_swa);
            let before = ring.len();
            ring.retain(|(p, _)| *p >= keep_from);
            self.kv_evictions += (before - ring.len()) as u64;
        }
    }

    /// N3-3 Step 1: the storage dtype of this state.
    pub fn kv_dtype(&self) -> KvDtype {
        self.dtype
    }

    /// Packed byte length of one window-K row (dtype-aware; fp16 = 2*dim).
    pub fn window_packed_row_len(&self) -> usize {
        crate::quant::packed_segment_len(self.window_k_dim, self.n_rot, self.dtype)
    }

    /// Packed byte length of one comp row (two segments: latent + index key).
    pub fn comp_packed_row_len(&self) -> usize {
        crate::quant::packed_row_len(
            &[
                (0, self.window_k_dim),
                (self.window_k_dim, self.comp_row_dim - self.window_k_dim),
            ],
            self.n_rot,
            self.dtype,
        )
    }

    /// Packed window-K bytes of layer `il` (compressed dtypes only).
    pub fn window_k_packed(&self, il: usize) -> Option<&[u8]> {
        self.window_k_packed.get(il)?.as_deref()
    }

    /// Packed comp-row bytes of source layer `src` (compressed dtypes only).
    pub fn comp_rows_packed(&self, src: usize) -> Option<&[u8]> {
        self.comp_rows_packed.get(src)?.as_deref()
    }

    /// Packed byte slice of window-K row `u` of layer `il` (compressed only).
    fn window_packed_row(&self, il: usize, u: usize) -> &[u8] {
        let bytes = self
            .window_k_packed(il)
            .expect("window K packed rows missing");
        let rl = self.window_packed_row_len();
        &bytes[u * rl..(u + 1) * rl]
    }

    /// Packed byte slice of comp row `j` of source `src` (compressed only).
    fn comp_packed_row(&self, src: usize, j: usize) -> &[u8] {
        let bytes = self
            .comp_rows_packed(src)
            .expect("comp rows packed missing");
        let rl = self.comp_packed_row_len();
        &bytes[j * rl..(j + 1) * rl]
    }

    /// Packed byte slice of segment `seg` (0 = latent, 1 = index key) of
    /// comp row `j` of source `src`.
    fn comp_packed_segment(&self, src: usize, j: usize, seg: usize) -> &[u8] {
        let row = self.comp_packed_row(src, j);
        let segs = [
            (0, self.window_k_dim),
            (self.window_k_dim, self.comp_row_dim - self.window_k_dim),
        ];
        let off = crate::quant::packed_segment_offset(&segs, self.n_rot, self.dtype, seg);
        let len = crate::quant::packed_segment_len(segs[seg].1, self.n_rot, self.dtype);
        &row[off..off + len]
    }

    /// Streaming: commit the step whose position was `n_tokens` (the caller
    /// advances `n_tokens` AFTER all layers processed that position — during
    /// a step, `n_tokens` stays at the step's position so every layer's
    /// append-invariant check `rows == n_tokens` holds).
    pub fn commit_step(&mut self) {
        self.n_tokens += 1;
    }

    /// Chunked prefill: mark `nt` rows as in flight at `n_tokens`
    /// (the chunk's start_pos). Append methods below extend the
    /// history rows; `commit_chunk` advances `n_tokens` once all
    /// layers of the chunk have run.
    pub fn begin_chunk(&mut self, nt: usize) {
        assert_eq!(self.pending_tokens, 0, "chunk already in flight");
        self.pending_tokens = nt;
    }

    pub fn commit_chunk(&mut self) {
        if self.pending_tokens > 0 {
            self.n_tokens += self.pending_tokens;
            self.pending_tokens = 0;
        }
    }

    pub fn pending_tokens(&self) -> usize {
        self.pending_tokens
    }

    /// Streaming: append one roped window-K row for layer `il` at position
    /// `n_tokens`. Fp16: F16-round at store (guardrail #1). Compressed:
    /// quantize once into the packed buffer (never re-rounded on read).
    /// Invariant: the layer's window K holds exactly `n_tokens` rows
    /// before the push.
    fn push_window_k_row(&mut self, il: usize, row: &[f32]) {
        assert_eq!(row.len(), self.window_k_dim);
        if self.dtype == KvDtype::Fp16 {
            let slot = self.window_k[il].get_or_insert_with(Vec::new);
            assert_eq!(
                slot.len(),
                self.n_tokens * self.window_k_dim,
                "streaming window K row count != n_tokens at layer {il}"
            );
            for &v in row {
                slot.push(f16_round(v));
            }
        } else {
            let (n_tokens, rl, n_rot, dtype) = (
                self.n_tokens,
                self.window_packed_row_len(),
                self.n_rot,
                self.dtype,
            );
            let slot = self.window_k_packed[il].get_or_insert_with(Vec::new);
            assert_eq!(
                slot.len(),
                n_tokens * rl,
                "streaming window K packed row count != n_tokens at layer {il}"
            );
            crate::quant::encode_segment(row, n_rot, dtype, slot);
        }
        // N3-3 Step 2: the just-appended row (position n_tokens) enters
        // the resident tier when pinned (sink, or recent window).
        if self.slot_keeping && self.dtype != KvDtype::Fp16 {
            let pos = self.n_tokens;
            if pos < self.n_sink || self.n_swa > 0 {
                self.pin_window_row(il, pos, row);
            }
        }
    }

    /// Dense capture (called by `build_attention41` at kv-source layers):
    /// store ALL `n_tokens` raw s_kv/s_sc rows so a following streaming step
    /// can pool an incomplete trailing group. Dense outputs are unaffected
    /// (the dense path reads its own local scratch).
    fn set_comp_scratch(&mut self, src: usize, s_kv: &[f32], s_sc: &[f32]) {
        assert_eq!(s_kv.len(), self.n_tokens * self.window_k_dim);
        assert_eq!(s_sc.len(), self.n_tokens * self.window_k_dim);
        let slot = self.comp_scratch[src].get_or_insert_with(|| (Vec::new(), Vec::new()));
        slot.0.clear();
        slot.0.extend_from_slice(s_kv);
        slot.1.clear();
        slot.1.extend_from_slice(s_sc);
    }

    /// Chunked prefill: append the chunk's raw s_kv/s_sc rows to the
    /// full-history scratch at source `src` (pooling reads global rows,
    /// including groups straddling the chunk boundary).
    pub fn append_comp_scratch(&mut self, src: usize, s_kv: &[f32], s_sc: &[f32]) {
        assert_eq!(s_kv.len(), s_sc.len());
        assert_eq!(s_kv.len() % self.window_k_dim, 0);
        let nt = s_kv.len() / self.window_k_dim;
        assert_eq!(
            self.pending_tokens, nt,
            "append_comp_scratch without begin_chunk"
        );
        let slot = self.comp_scratch[src].get_or_insert_with(|| (Vec::new(), Vec::new()));
        assert_eq!(
            slot.0.len(),
            self.n_tokens * self.window_k_dim,
            "comp scratch append desync"
        );
        slot.0.extend_from_slice(s_kv);
        slot.1.extend_from_slice(s_sc);
    }

    /// Streaming: append one token's raw s_kv/s_sc rows (width `n_embd_head`)
    /// at position `n_tokens`.
    fn push_comp_scratch(&mut self, src: usize, s_kv_row: &[f32], s_sc_row: &[f32]) {
        assert_eq!(s_kv_row.len(), self.window_k_dim);
        assert_eq!(s_sc_row.len(), self.window_k_dim);
        let slot = self.comp_scratch[src].get_or_insert_with(|| (Vec::new(), Vec::new()));
        assert_eq!(
            slot.0.len(),
            self.n_tokens * self.window_k_dim,
            "streaming comp scratch row count != n_tokens at source {src}"
        );
        slot.0.extend_from_slice(s_kv_row);
        slot.1.extend_from_slice(s_sc_row);
    }

    /// Streaming: the captured scratch rows of source layer `src`.
    fn comp_scratch_rows(&self, src: usize) -> Option<&(Vec<f32>, Vec<f32>)> {
        self.comp_scratch.get(src)?.as_ref()
    }

    /// Streaming: append one top-k row (variable width) at indexer-source
    /// layer `src`, position `n_tokens`. Rows before the first streaming step
    /// were consumed by the dense prefill (flat `topk`) and are never read
    /// through the streaming path (a consumer always reads row `pos`, pushed
    /// by its source in the SAME step) — they are padded with empty rows so
    /// the positional indexing stays exact.
    fn push_topk_row(&mut self, src: usize, ids: &[u32]) {
        let slot = self.topk_rows[src].get_or_insert_with(Vec::new);
        assert!(
            slot.len() <= self.n_tokens,
            "streaming top-k row overrun at source {src}"
        );
        while slot.len() < self.n_tokens {
            slot.push(Vec::new());
        }
        slot.push(ids.to_vec());
    }

    /// Streaming: the top-k row of position `t` at indexer-source layer
    /// `src` (width = min(n_comp at that step, indexer_top_k)).
    pub fn topk_row(&self, src: usize, t: usize) -> Option<&[u32]> {
        self.topk_rows
            .get(src)?
            .as_ref()?
            .get(t)
            .map(|v| v.as_slice())
    }

    /// Streaming: append one level-1 candidate row (variable width) at
    /// position `n_tokens` (pre-step rows padded empty — see push_topk_row).
    fn push_cand_row(&mut self, ids: &[u32]) {
        let slot = self.cand_rows.get_or_insert_with(Vec::new);
        assert!(slot.len() <= self.n_tokens, "streaming cand row overrun");
        while slot.len() < self.n_tokens {
            slot.push(Vec::new());
        }
        slot.push(ids.to_vec());
    }

    /// Streaming: the level-1 candidate row of position `t`.
    pub fn cand_row(&self, t: usize) -> Option<&[u32]> {
        self.cand_rows.as_ref()?.get(t).map(|v| v.as_slice())
    }

    pub fn n_tokens(&self) -> usize {
        self.n_tokens
    }

    /// Window K of layer `il`: [nt][n_embd_head], F16-rounded.
    pub fn window_k(&self, il: usize) -> Option<&[f32]> {
        self.window_k.get(il)?.as_deref()
    }

    fn set_window_k(&mut self, il: usize, rows: &[f32]) {
        assert_eq!(rows.len(), self.n_tokens * self.window_k_dim);
        if self.dtype == KvDtype::Fp16 {
            self.window_k[il] = Some(rows.iter().map(|&v| f16_round(v)).collect());
        } else {
            let mut buf = Vec::with_capacity(self.n_tokens * self.window_packed_row_len());
            for t in 0..self.n_tokens {
                crate::quant::encode_segment(
                    &rows[t * self.window_k_dim..(t + 1) * self.window_k_dim],
                    self.n_rot,
                    self.dtype,
                    &mut buf,
                );
            }
            self.window_k_packed[il] = Some(buf);
        }
        // N3-3 Step 2: dense resident pinning — sink rows + last n_swa
        // rows (fp16 copies; Fp16's window_k already holds them).
        if self.slot_keeping && self.dtype != KvDtype::Fp16 {
            let nt = self.n_tokens;
            let recent_from = nt.saturating_sub(self.n_swa);
            for t in 0..nt {
                if t < self.n_sink || t >= recent_from {
                    self.pin_window_row(
                        il,
                        t,
                        &rows[t * self.window_k_dim..(t + 1) * self.window_k_dim],
                    );
                }
            }
        }
    }

    /// Chunked prefill: append `rows` (the chunk's window-K rows, global
    /// positions `n_tokens .. n_tokens + rows.len()/dim`) to layer `il`'s
    /// history. Fp16 appends F16-rounded rows; compressed encodes new
    /// rows and pins them per the resident-tier rule.
    pub fn append_window_k(&mut self, il: usize, rows: &[f32]) {
        let start = self.n_tokens;
        assert_eq!(rows.len() % self.window_k_dim, 0);
        let nt = rows.len() / self.window_k_dim;
        assert_eq!(
            self.pending_tokens, nt,
            "append_window_k without begin_chunk"
        );
        if self.dtype == KvDtype::Fp16 {
            let slot = self.window_k[il].get_or_insert_with(Vec::new);
            assert_eq!(
                slot.len(),
                start * self.window_k_dim,
                "window K append desync"
            );
            for &v in rows {
                slot.push(f16_round(v));
            }
        } else {
            let rl = self.window_packed_row_len();
            let slot = self.window_k_packed[il].get_or_insert_with(Vec::new);
            assert_eq!(slot.len(), start * rl, "packed window K append desync");
            for t in 0..nt {
                crate::quant::encode_segment(
                    &rows[t * self.window_k_dim..(t + 1) * self.window_k_dim],
                    self.n_rot,
                    self.dtype,
                    slot,
                );
            }
        }
        if self.slot_keeping && self.dtype != KvDtype::Fp16 {
            let total = start + nt;
            let recent_from = total.saturating_sub(self.n_swa);
            for t in start..total {
                if t < self.n_sink || t >= recent_from {
                    self.pin_window_row(
                        il,
                        t,
                        &rows[(t - start) * self.window_k_dim..(t - start + 1) * self.window_k_dim],
                    );
                }
            }
        }
    }

    /// Comp rows of source layer `src`: [n_rows][comp_row_dim].
    pub fn comp_rows(&self, src: usize) -> Option<&[f32]> {
        self.comp_rows.get(src)?.as_deref()
    }

    /// Number of completed comp rows at source layer `src`.
    pub fn comp_n_rows(&self, src: usize) -> usize {
        if self.dtype == KvDtype::Fp16 {
            match self.comp_rows.get(src).and_then(|o| o.as_ref()) {
                Some(v) => v.len() / self.comp_row_dim,
                None => 0,
            }
        } else {
            match self.comp_rows_packed.get(src).and_then(|o| o.as_ref()) {
                Some(v) => v.len() / self.comp_packed_row_len(),
                None => 0,
            }
        }
    }

    /// Store one comp row (row `g`, `comp_row_dim` wide) — Fp16: F16-round
    /// at store; compressed: quantize once (two segments: latent + index
    /// key, each with its RoPE tail protected). Rows must be written in
    /// group order 0, 1, 2, ... (dense forward property).
    fn set_comp_row(&mut self, src: usize, g: usize, row: &[f32]) {
        assert_eq!(row.len(), self.comp_row_dim);
        if self.dtype == KvDtype::Fp16 {
            let slot = self.comp_rows[src].get_or_insert_with(Vec::new);
            let need = (g + 1) * self.comp_row_dim;
            if slot.len() < need {
                slot.resize(need, 0.0);
            }
            for (dst, &v) in slot[g * self.comp_row_dim..need].iter_mut().zip(row.iter()) {
                *dst = f16_round(v);
            }
        } else {
            let rl = self.comp_packed_row_len();
            let need = (g + 1) * rl;
            let slot = self.comp_rows_packed[src].get_or_insert_with(Vec::new);
            if slot.len() < need {
                slot.resize(need, 0);
            }
            let segs = [
                (0, self.window_k_dim),
                (self.window_k_dim, self.comp_row_dim - self.window_k_dim),
            ];
            let enc = crate::quant::encode_row(row, &segs, self.n_rot, self.dtype);
            slot[g * rl..need].copy_from_slice(&enc);
        }
    }

    pub fn set_topk(&mut self, src: usize, ids: &[u32], k: usize) {
        // Chunked: ids cover the in-flight chunk (`pending_tokens`), not
        // the committed history. Chunk-local flat storage (consumers read
        // local rows); per-position rows live in `topk_rows`.
        assert!(
            ids.len() == self.n_tokens * k || ids.len() == self.pending_tokens * k,
            "set_topk len {} != n_tokens/pending * k",
            ids.len()
        );
        self.topk[src] = Some(ids.to_vec());
        self.topk_k[src] = k;
    }

    /// Chunked prefill: extend the per-position top-k rows (`topk_row`)
    /// with the chunk's flat `[nt][k]` rows at global positions
    /// `start_pos .. start_pos + nt`, padding any gap with empty rows.
    pub fn extend_topk_rows(&mut self, src: usize, start_pos: usize, ids: &[u32], k: usize) {
        if k == 0 || ids.is_empty() {
            return;
        }
        let slot = self.topk_rows[src].get_or_insert_with(Vec::new);
        while slot.len() < start_pos {
            slot.push(Vec::new());
        }
        for t in 0..ids.len() / k {
            slot.push(ids[t * k..(t + 1) * k].to_vec());
        }
    }

    /// Chunked prefill: extend per-position candidate rows (`cand_row`)
    /// with the chunk's flat `[nt][k]` rows at global `start_pos..`.
    pub fn extend_cand_rows(&mut self, start_pos: usize, ids: &[u32], k: usize) {
        if k == 0 || ids.is_empty() {
            return;
        }
        let slot = self.cand_rows.get_or_insert_with(Vec::new);
        while slot.len() < start_pos {
            slot.push(Vec::new());
        }
        for t in 0..ids.len() / k {
            slot.push(ids[t * k..(t + 1) * k].to_vec());
        }
    }

    /// Top-k comp-row ids of indexer-source layer `src`: [nt][k].
    pub fn topk(&self, src: usize) -> Option<&[u32]> {
        self.topk.get(src)?.as_deref()
    }

    pub fn topk_k(&self, src: usize) -> usize {
        self.topk_k.get(src).copied().unwrap_or(0)
    }

    pub fn set_cand_sel(&mut self, ids: &[u32], k: usize) {
        assert!(
            ids.len() == self.n_tokens * k || ids.len() == self.pending_tokens * k,
            "set_cand_sel len {} != n_tokens/pending * k",
            ids.len()
        );
        self.cand_sel = Some(ids.to_vec());
        self.cand_k = k;
    }

    /// Level-1 candidate block ids at cand_src: [nt][k_b].
    pub fn cand_sel(&self) -> Option<&[u32]> {
        self.cand_sel.as_deref()
    }

    pub fn cand_k(&self) -> usize {
        self.cand_k
    }
}

// ======================================================================
// 5. build_attention41 (deepseek41.cpp:577-947)
// ======================================================================

/// F16 KV rounding (guardrail #1): the `-ctk f16` store/load round trip.
#[inline]
fn f16_round(v: f32) -> f32 {
    fp16_to_f32(f32_to_fp16(v))
}

/// Window (causal + SWA) mask row for query `t` over the nt window keys
/// (llama-hparams.h:587-591: mask iff p1 - p0 >= n_swa; causality via the
/// cache in the oracle, explicit here). `out.len()` must be nt.
fn window_mask_row(pos: &[i32], t: usize, n_swa: usize, out: &mut [f32]) {
    assert_eq!(out.len(), pos.len());
    for (u, m) in out.iter_mut().enumerate() {
        let masked = u > t || (pos[t] - pos[u]) as i64 >= n_swa as i64;
        *m = if masked { f32::NEG_INFINITY } else { 0.0 };
    }
}

/// One group's compressor pooling (deepseek41.cpp:652-659): for each channel
/// c, `out[c] = Σ_j softmax_j(s_sc) * s_kv[j][c]` — per-channel softmax over
/// the `ratio` rows of the group (soft_max, scale 1, no mask), then the
/// weighted row sum. Ratio 1: score is 0-filled (:635) → softmax = [1.0] →
/// identity pooling.
fn pool_group(
    s_kv: &[f32],
    s_sc: &[f32],
    stride: usize,
    tok0: usize,
    ratio: usize,
    out: &mut [f32],
) {
    let mut s = vec![0.0f32; ratio];
    for c in 0..out.len() {
        for j in 0..ratio {
            s[j] = s_sc[(tok0 + j) * stride + c];
        }
        softmax_row_sinks(&mut s, 1.0, None, None);
        let mut acc = 0.0f32;
        for j in 0..ratio {
            acc += s_kv[(tok0 + j) * stride + c] * s[j];
        }
        out[c] = acc;
    }
}

/// Indexer score row for one query (deepseek41.cpp:744-751):
/// `out[j] = Σ_h relu(dot(ik_j, iq_h)) * iw_h + mask_j`, mask_j = 0 for
/// visible rows (j < n_vis), -inf otherwise (dsv4_set_kq_mask,
/// llama-graph.cpp:1028-1034). `ik` holds the n_comp index-key rows
/// (comp_row_dim stride, first n_embd_head skipped), `iq` is
/// [indexer_n_head][indexer_head_size].
#[allow(clippy::too_many_arguments)] // per-row indexer score: iq/iw/ik + dims + out
fn indexer_score_row(
    iq: &[f32],
    iw: &[f32],
    ik: &[f32],
    comp_row_dim: usize,
    n_embd_head: usize,
    n_comp: usize,
    n_vis: usize,
    out: &mut [f32],
) {
    let ieh = comp_row_dim - n_embd_head;
    assert_eq!(iq.len(), iw.len() * ieh);
    assert_eq!(out.len(), n_comp);
    for j in 0..n_comp {
        if j >= n_vis {
            // Invisible rows are -inf by contract; skip the dots.
            out[j] = f32::NEG_INFINITY;
            continue;
        }
        let krow = &ik[j * comp_row_dim + n_embd_head..];
        let mut s = 0.0f32;
        for h in 0..iw.len() {
            let qh = &iq[h * ieh..(h + 1) * ieh];
            let mut d = 0.0f32;
            for (a, b) in krow.iter().zip(qh.iter()) {
                d += a * b;
            }
            s += d.max(0.0) * iw[h]; // relu then weight (:748)
        }
        out[j] = s;
    }
}

/// Level-1 candidate block selection at cand_src (deepseek41.cpp:755-764):
/// pad the score row to `n_blk*bs` with -inf (:758-760), pool-1d MAX kernel
/// bs (:761), add the pin (+pin_value on the block holding the newest
/// visible row, deepseek41.cpp:395-408), keep top `min(cand_topk_blocks,
/// n_blk)` blocks (:764).
#[allow(clippy::needless_range_loop)] // block-wise max-pool: natural index math over blocks
fn select_cand_blocks(
    score: &[f32],
    n_comp: usize,
    bs: usize,
    n_vis: usize,
    pin_value: f32,
    topk_blocks: usize,
) -> Vec<u32> {
    let n_blk = n_comp.div_ceil(bs);
    if n_blk == 0 {
        return Vec::new();
    }
    let mut bmax = vec![f32::NEG_INFINITY; n_blk];
    for b in 0..n_blk {
        let mut m = f32::NEG_INFINITY;
        for j in (b * bs)..((b + 1) * bs).min(n_comp) {
            if score[j] > m {
                m = score[j];
            }
        }
        // padded slots are -inf (already the init value)
        bmax[b] = m;
    }
    // pin the newest block (nv-1)/bs when any row is visible (:402-406)
    if n_vis > 0 {
        let pb = (n_vis - 1) / bs;
        if pb < n_blk {
            bmax[pb] += pin_value;
        }
    }
    top_k_indices(&bmax, topk_blocks.min(n_blk))
}

/// Level-2 candidate mask (deepseek41.cpp:765-787): -inf on rows whose block
/// is NOT in `selected`, 0 inside. Added to the consumer's own score row.
fn apply_cand_mask(score: &mut [f32], bs: usize, selected: &[u32]) {
    let mut sel = vec![false; score.len().div_ceil(bs)];
    for &b in selected {
        if (b as usize) < sel.len() {
            sel[b as usize] = true;
        }
    }
    for (j, s) in score.iter_mut().enumerate() {
        if !sel[j / bs] {
            *s = f32::NEG_INFINITY;
        }
    }
}

/// One head's dense attention over the key sequence (deepseek41.cpp:898-924,
/// using the build_attn_mha sinks path, llama-graph.cpp:3399-3409):
/// `x[u] = dot(qh, key_u)`; softmax with kq_scale + additive mask +
/// denominator-only per-head sink (ops.cpp:6052-6068, 9130-9146); then the
/// weighted sum over the (K == V) key rows. `key(u)` selects the window row
/// or the comp row for global key index u.
#[allow(clippy::needless_range_loop)] // u indexes both mask and key(u)
fn attend_head<'a, F>(
    qh: &[f32],
    n_keys: usize,
    key: F,
    kq_scale: f32,
    mask: &[f32],
    sink: f32,
    out: &mut [f32],
) where
    F: Fn(usize) -> &'a [f32],
{
    // Skip -inf-masked keys entirely: exp(-inf - M) == 0 and p == 0
    // contributes exactly 0.0 to both the softmax denominator and the
    // weighted sum, so compacting to the visible keys only is bit-exact
    // (finite entries keep their order). Masked keys were ~half the
    // work (causality) plus most comp keys (top-k).
    let mut x = vec![0.0f32; n_keys];
    let mut ci = 0usize;
    for u in 0..n_keys {
        if mask[u] == f32::NEG_INFINITY {
            continue;
        }
        let k = key(u);
        assert_eq!(k.len(), qh.len());
        let mut d = 0.0f32;
        for (a, b) in k.iter().zip(qh.iter()) {
            d += a * b;
        }
        x[ci] = d;
        ci += 1;
    }
    if ci == 0 {
        for o in out.iter_mut() {
            *o = 0.0;
        }
        return;
    }
    // wp = x*scale + 0 (visible keys only; mask is 0 for all of them);
    // M = max(max x, sink); p = exp(x-M)/Σ; sink eats denominator only.
    softmax_row_sinks(&mut x[..ci], kq_scale, None, Some(sink));
    for o in out.iter_mut() {
        *o = 0.0;
    }
    let mut ci = 0usize;
    for u in 0..n_keys {
        if mask[u] == f32::NEG_INFINITY {
            continue;
        }
        let k = key(u);
        let p = x[ci];
        ci += 1;
        for (o, &kv) in out.iter_mut().zip(k.iter()) {
            *o += p * kv;
        }
    }
}

/// N3-3 Step 1: packed (fp8/fp4) one-head attention — SAME math/order as
/// `attend_head`, but the key row is dequantized FUSED inside the dot and
/// value-accumulate loops over the stored bytes (`quant::kv::dot_segment` /
/// `accumulate_segment`); no dequantized KV buffer is materialized.
/// `key(u)` returns the packed segment bytes of key `u` (window-K row, or
/// the comp-latent segment of comp row `u - window_n`).
/// N3-3 Step 2: `resident(u)` returns an fp16 resident-tier copy of a
/// pinned window-K row (sink / sliding-window recent); pinned rows are
/// dotted/accumulated directly from that copy, cold rows stay fused
/// over packed bytes (prefetched/staged rows arrive via `key`).
#[allow(clippy::too_many_arguments)] // packed key closure + dims + dtype + mask/sink
#[allow(clippy::needless_range_loop)] // u indexes both mask and key(u)
fn attend_head_packed<'a, F, R>(
    qh: &[f32],
    n_keys: usize,
    key: F,
    resident: R,
    dim: usize,
    n_rot: usize,
    dt: KvDtype,
    kq_scale: f32,
    mask: &[f32],
    sink: f32,
    out: &mut [f32],
) where
    F: Fn(usize) -> &'a [u8],
    R: Fn(usize) -> Option<&'a [f32]>,
{
    // Skip -inf-masked keys (bit-exact: exp(-inf-M)==0, p==0 adds 0.0).
    let mut x = vec![0.0f32; n_keys];
    let mut ci = 0usize;
    for u in 0..n_keys {
        if mask[u] == f32::NEG_INFINITY {
            continue;
        }
        x[ci] = match resident(u) {
            Some(r) => {
                let mut d = 0.0f32;
                for (a, b) in r.iter().zip(qh.iter()) {
                    d += a * b;
                }
                d
            }
            None => crate::quant::dot_segment(qh, key(u), dim, n_rot, dt),
        };
        ci += 1;
    }
    if ci == 0 {
        for o in out.iter_mut() {
            *o = 0.0;
        }
        return;
    }
    softmax_row_sinks(&mut x[..ci], kq_scale, None, Some(sink));
    for o in out.iter_mut() {
        *o = 0.0;
    }
    let mut ci = 0usize;
    for u in 0..n_keys {
        if mask[u] == f32::NEG_INFINITY {
            continue;
        }
        let p = x[ci];
        ci += 1;
        match resident(u) {
            Some(r) => {
                for (o, &kv) in out.iter_mut().zip(r.iter()) {
                    *o += p * kv;
                }
            }
            None => crate::quant::accumulate_segment(out, p, key(u), dim, n_rot, dt),
        }
    }
}

/// N3-3 Step 1: packed indexer score row — fused dequant of each comp
/// row's index-key segment (segment 1) inside the head dot loops; same
/// relu/weight/mask order as `indexer_score_row`.
#[allow(clippy::too_many_arguments)] // packed indexer row: iq/iw + state + dims
fn indexer_score_row_packed(
    iq: &[f32],
    iw: &[f32],
    state: &Dsv4State,
    rd: usize,
    ieh: usize,
    n_rot: usize,
    n_comp: usize,
    n_vis: usize,
    out: &mut [f32],
) {
    assert_eq!(iw.len() * ieh, iq.len());
    assert_eq!(out.len(), n_comp);
    let dt = state.kv_dtype();
    for (j, oj) in out.iter_mut().enumerate() {
        let kbytes = state.comp_packed_segment(rd, j, 1);
        let mut s = 0.0f32;
        for h in 0..iw.len() {
            let qh = &iq[h * ieh..(h + 1) * ieh];
            let d = crate::quant::dot_segment(qh, kbytes, ieh, n_rot, dt);
            s += d.max(0.0) * iw[h];
        }
        *oj = if j < n_vis { s } else { f32::NEG_INFINITY };
    }
}

/// `build_attention41` — the per-layer port. Pure over its inputs plus
/// `state` (which it both reads cross-layer and appends to). Writes the
/// attention output for layer `il` into `out`.
///
/// Call order: Agent C's forward runs layers 0..n_layer-1 in order with one
/// shared `Dsv4State`; sources (2, 8, 14, 20) append their comp rows and
/// (2, 8, 14, 20, 24, 28, 32, 36) their top-k before their consumers read
/// them. `cur` must already be attn_norm'd (deepseek41.cpp:1168-1171).
/// `pos[t]` must equal `t` (dense single-sequence recompute; enforced).
#[allow(clippy::too_many_arguments)]
pub fn build_attention41(
    cfg: &AttentionConfig,
    routing: &Routing,
    il: usize,
    cur: &[f32],
    pos: &[i32],
    w: &AttnWeights,
    state: &mut Dsv4State,
    out: &mut [f32],
) -> Result<(), AttentionError> {
    let n_embd = cfg.n_embd;
    let neh = cfg.n_embd_head;
    let n_rot = cfg.n_rot;
    let ieh = cfg.indexer_head_size;
    let nih = cfg.indexer_n_head;
    let qlr = cfg.q_lora_rank;
    let comp_dim = cfg.comp_row_dim();

    // ---- validation (shape/state invariants) ----
    if il >= cfg.n_layer || il >= routing.kv_src.len() {
        return Err(AttentionError::Shape(format!("layer {il} out of range")));
    }
    let nt = pos.len();
    if nt == 0 {
        return Err(AttentionError::Shape("empty token batch".into()));
    }
    if cur.len() != nt * n_embd || out.len() != nt * n_embd {
        return Err(AttentionError::Shape(format!(
            "cur/out length {} != {nt}*{n_embd}",
            cur.len()
        )));
    }
    // Dense single-sequence recompute: positions are contiguous
    // `start_pos .. start_pos + nt` (chunked prefill: any start_pos).
    // Chunk 0: state was created with n_tokens == nt. Later chunks:
    // state holds the committed history (n_tokens == start_pos) and
    // `pending_tokens == nt` until commit_chunk after all layers.
    if pos[0] < 0 {
        return Err(AttentionError::State(format!("pos[0] = {} < 0", pos[0])));
    }
    for (t, &p) in pos.iter().enumerate() {
        if p != pos[0] + t as i32 {
            return Err(AttentionError::State(format!(
                "pos[{t}] = {p} != start_pos + {t} ({}): positions must be contiguous",
                pos[0] + t as i32
            )));
        }
    }
    let start_pos = pos[0] as usize;
    let chunked = start_pos > 0;
    if chunked {
        if state.n_tokens() != start_pos || state.pending_tokens() != nt {
            return Err(AttentionError::State(format!(
                "chunked state: n_tokens {} / pending {} != start_pos {start_pos} / nt {nt}",
                state.n_tokens(),
                state.pending_tokens()
            )));
        }
    } else if state.n_tokens() != nt {
        return Err(AttentionError::State(format!(
            "state has {} tokens, batch has {nt}",
            state.n_tokens()
        )));
    }
    let ratio = routing.ratio[il];
    let kv_src = routing.kv_src[il];
    let topk_src = routing.topk_src[il];
    let is_kv_src = kv_src == il as i32;
    let is_topk_src = topk_src == il as i32;
    if ratio != 0 {
        if kv_src < 0 {
            return Err(AttentionError::Shape(format!(
                "layer {il}: ratio {ratio} with kv_src -1"
            )));
        }
        if is_kv_src {
            if w.comp_wkv.is_none()
                || w.comp_norm.is_none()
                || w.idx_k.is_none()
                || w.idx_k_norm.is_none()
            {
                return Err(AttentionError::Shape(format!(
                    "layer {il}: kv-source layer missing compressor/index-k weights"
                )));
            }
            if ratio > 1 && w.comp_wgate.is_none() {
                return Err(AttentionError::Shape(format!(
                    "layer {il}: ratio {ratio} source missing attn_comp_wgate"
                )));
            }
        }
        if is_topk_src && (w.idx_qb.is_none() || w.idx_proj.is_none()) {
            return Err(AttentionError::Shape(format!(
                "layer {il}: indexer-source layer missing indexer_attn_q_b/indexer_proj"
            )));
        }
    }
    if w.wq_a.n_cols != n_embd
        || w.wq_b.n_rows != cfg.n_head * neh
        || w.wkv.n_rows != neh
        || w.sinks.len() != cfg.n_head
        || w.q_a_norm.len() != qlr
        || w.kv_norm.len() != neh
        || w.wo_b.n_rows != n_embd
    {
        return Err(AttentionError::Shape(format!(
            "layer {il}: AttnWeights geometry mismatch"
        )));
    }
    let hpg = cfg.n_head / cfg.o_groups;
    if w.wo_a.n_rows != cfg.o_groups * cfg.o_lora_rank
        || w.wo_a.n_cols != hpg * neh
        || w.wo_b.n_cols != cfg.o_groups * cfg.o_lora_rank
    {
        return Err(AttentionError::Shape(format!(
            "layer {il}: wo_a/wo_b geometry mismatch (wo_a [{}x{}], wo_b cols {})",
            w.wo_a.n_rows, w.wo_a.n_cols, w.wo_b.n_cols
        )));
    }

    let regime = cfg.regime(ratio);
    let eps = cfg.norm_rms_eps;
    let q_off = cfg.q_rope_offset();
    let ik_off = cfg.ik_rope_offset();

    // ---- qr = rmsnorm(wq_a·cur) (deepseek41.cpp:613) ----
    // Batched projection (one DenseStream sub-block for all nt tokens
    // when resident), then per-token host norm (unchanged math/order).
    let mut qr = vec![0.0f32; nt * qlr];
    {
        let mut tmp = vec![0.0f32; nt * qlr];
        w.wq_a
            .matmul_rows_batch(cur, &mut tmp, nt, n_embd, 0, qlr)?;
        {
            use rayon::prelude::*;
            tmp.par_chunks(qlr)
                .zip(qr.par_chunks_mut(qlr))
                .for_each(|(src, dst)| {
                    let mut nrm = vec![0.0f32; qlr];
                    rms_norm_row(src, eps, &mut nrm);
                    mul_weight_row(&w.q_a_norm, &nrm, dst);
                });
        }
    }

    // ---- q = rope(wq_b·qr) (deepseek41.cpp:616-617) ----
    // q is [n_embd_head, n_head] per token in the oracle: rope_ext rotates
    // dim0 ([q_off, q_off+n_rot)) of EACH head column independently.
    let mut q = vec![0.0f32; nt * cfg.n_head * neh];
    {
        let mut tmp = vec![0.0f32; nt * cfg.n_head * neh];
        w.wq_b
            .matmul_rows_batch(&qr, &mut tmp, nt, qlr, 0, cfg.n_head * neh)?;
        {
            use rayon::prelude::*;
            tmp.par_chunks_mut(cfg.n_head * neh)
                .zip(q.par_chunks_mut(cfg.n_head * neh))
                .enumerate()
                .for_each(|(t, (src, dst))| {
                    let cache = regime.cache(pos[t], n_rot);
                    for h in 0..cfg.n_head {
                        rope_apply(&mut src[h * neh..(h + 1) * neh], q_off, n_rot, &cache);
                    }
                    dst.copy_from_slice(src);
                });
        }
    }

    // ---- kv = rope(rmsnorm(wkv·cur)), F16-stored (deepseek41.cpp:620-623) ----
    // cpy_k stores the cache in F16 (-ctk f16, guardrail #1): round at store.
    {
        let mut wk = vec![0.0f32; nt * neh];
        let mut tmp = vec![0.0f32; nt * neh];
        w.wkv.matmul_rows_batch(cur, &mut tmp, nt, n_embd, 0, neh)?;
        {
            use rayon::prelude::*;
            tmp.par_chunks_mut(neh)
                .zip(wk.par_chunks_mut(neh))
                .enumerate()
                .for_each(|(t, (src, dst))| {
                    let mut nrm = vec![0.0f32; neh];
                    rms_norm_row(src, eps, &mut nrm);
                    mul_weight_row(&w.kv_norm, &nrm, src);
                    let cache = regime.cache(pos[t], n_rot);
                    rope_apply(src, q_off, n_rot, &cache);
                    dst.copy_from_slice(src);
                });
        }
        if chunked {
            state.append_window_k(il, &wk);
        } else {
            state.set_window_k(il, &wk);
        }
    }

    // ---- comp rows at kv-source layers (deepseek41.cpp:630-680) ----
    // Dense single-ubatch equivalence: the pool reads THIS layer's own
    // compressor scratch rows (state_kv/state_score from cur, :634-635) —
    // V4.1 is non-overlap (llama-kv-cache-dsv4.cpp:1400), so each group g
    // pools exactly the ratio rows at positions [g*ratio, (g+1)*ratio)
    // (read idxs, llama-kv-cache-dsv4.cpp:561-564); the persist/restore/
    // snapshot planes are cross-ubatch mechanics dense recompute reproduces.
    if ratio != 0 && is_kv_src {
        let comp_wkv = w.comp_wkv.as_ref().unwrap();
        let comp_norm = w.comp_norm.as_ref().unwrap();
        let idx_k = w.idx_k.as_ref().unwrap();
        let idx_k_norm = w.idx_k_norm.as_ref().unwrap();

        // state_kv / state_score per token (:634-635; ratio==1 → score 0-fill)
        let mut s_kv = vec![0.0f32; nt * neh];
        let mut s_sc = vec![0.0f32; nt * neh];
        comp_wkv.matmul_rows_batch(cur, &mut s_kv, nt, n_embd, 0, neh)?;
        if ratio > 1 {
            let gate = w.comp_wgate.as_ref().unwrap();
            gate.matmul_rows_batch(cur, &mut s_sc, nt, n_embd, 0, neh)?;
        } // else: zeros (:635)
          // N2-1 streaming capture: keep the raw s_kv/s_sc rows in the state so
          // a following incremental step (build_attention41_step) can pool a
          // comp group whose earlier tokens predate the step (ratio > 1
          // boundary). The dense path reads only its LOCAL scratch below, so
          // this write cannot change any dense output.
        if chunked {
            state.append_comp_scratch(kv_src as usize, &s_kv, &s_sc);
        } else {
            state.set_comp_scratch(kv_src as usize, &s_kv, &s_sc);
        }

        // One row per group completed by this chunk (global group ids;
        // a group straddling the chunk boundary pools from the full
        // history scratch appended above). write_pos = g*ratio.
        let total_pos = start_pos + nt;
        let g_first = if start_pos.is_multiple_of(ratio as usize) {
            start_pos / ratio as usize
        } else {
            start_pos / ratio as usize + 1
        };
        let n_groups_total = total_pos / ratio as usize;
        // Pool from the full-history scratch (chunked) or this chunk's
        // local scratch (chunk 0, identical bits).
        let (pool_kv, pool_sc): (&[f32], &[f32]) = if chunked {
            let (a, b) = state.comp_scratch_rows(kv_src as usize).unwrap();
            (a.as_slice(), b.as_slice())
        } else {
            (s_kv.as_slice(), s_sc.as_slice())
        };
        let mut pooled = vec![0.0f32; neh];
        let mut latent = vec![0.0f32; neh];
        let mut ik = vec![0.0f32; ieh];
        let mut row = vec![0.0f32; comp_dim];
        let mut nrm = vec![0.0f32; neh.max(ieh)];
        let mut new_rows: Vec<(usize, Vec<f32>)> = Vec::new();
        for g in g_first..n_groups_total {
            let tok0 = g * ratio as usize;
            // v/s → per-channel softmax → Σ v·p (:652-658)
            pool_group(pool_kv, pool_sc, neh, tok0, ratio as usize, &mut pooled);
            // rmsnorm (comp_norm) → comp latent (:659)
            rms_norm_row(&pooled, eps, &mut latent);
            mul_weight_row(comp_norm, &latent, &mut nrm[..neh]);
            latent.copy_from_slice(&nrm[..neh]);
            // index K from the RoPE-free latent (:662-663)
            idx_k.matmul_rows(&latent, &mut ik, 0, ieh)?;
            let n_ik = &mut nrm[..ieh];
            rms_norm_row(&ik, eps, n_ik);
            mul_weight_row(idx_k_norm, n_ik, &mut ik);
            // rope both at write_pos (:664-665)
            let write_pos = (g * ratio as usize) as i32;
            let cache = regime.cache(write_pos, n_rot);
            rope_apply(&mut ik, ik_off, n_rot, &cache);
            rope_apply(&mut latent, q_off, n_rot, &cache);
            // row = [comp_latent | index_key] (:667), F16 store (:668, cpy_k)
            row[..neh].copy_from_slice(&latent);
            row[neh..].copy_from_slice(&ik);
            new_rows.push((g, row.clone()));
        }
        for (g, row) in new_rows {
            state.set_comp_row(kv_src as usize, g, &row);
        }
    }

    // ---- indexer + top-k at indexer-source layers (deepseek41.cpp:700-812) ----
    // Scores the comp rows of rd = kv_src[il] (get_comp_read_layer, single
    // device); rd == il for 2/8/14/20, rd == 20 for consumers 24/28/32/36.
    let r = ratio as usize;
    let rd = if ratio != 0 { kv_src as usize } else { 0 };
    let n_comp = if ratio != 0 { state.comp_n_rows(rd) } else { 0 };
    if ratio != 0 && is_topk_src && n_comp > 0 {
        let idx_qb = w.idx_qb.as_ref().unwrap();
        let idx_proj = w.idx_proj.as_ref().unwrap();
        // Fp16 reads f32 rows; packed dtypes dequantize fused per row.
        let rows = if state.kv_dtype() == KvDtype::Fp16 {
            Some(state.comp_rows(rd).unwrap()) // n_comp > 0 checked above
        } else {
            None
        };

        // iq/iw per query (:711-716) — batched projections, host rope/scale.
        let mut iq = vec![0.0f32; nt * nih * ieh];
        let mut iw = vec![0.0f32; nt * nih];
        idx_qb.matmul_rows_batch(&qr, &mut iq, nt, qlr, 0, nih * ieh)?;
        idx_proj.matmul_rows_batch(cur, &mut iw, nt, n_embd, 0, nih)?;
        {
            use rayon::prelude::*;
            iq.par_chunks_mut(nih * ieh)
                .zip(iw.par_chunks_mut(nih))
                .enumerate()
                .for_each(|(t, (iq_t, iw_t))| {
                    let cache = regime.cache(pos[t], n_rot);
                    for h in 0..nih {
                        rope_apply(&mut iq_t[h * ieh..(h + 1) * ieh], ik_off, n_rot, &cache);
                    }
                    for v in iw_t.iter_mut() {
                        *v *= cfg.iw_scale;
                    }
                });
        }

        let pick_blk = cfg.cand_src == il as i32;
        let use_blk =
            cfg.cand_src >= 0 && (cfg.cand_src as usize) < il && state.cand_sel().is_some();

        let k_sel = cfg.indexer_top_k.min(n_comp); // :790
        let bs = cfg.cand_block_size;
        let n_blk = n_comp.div_ceil(bs);
        let cand_kb = if pick_blk {
            n_blk.min(cfg.cand_topk_blocks)
        } else {
            0
        };
        // Per-query scoring is independent: parallelize over t with a
        // local score row per query (same dots, same top-k order).
        let cand_sel_snapshot: Option<&[u32]> = state.cand_sel();
        let cand_kb_snap = state.cand_k();
        let mut ids_flat = vec![0u32; nt * k_sel];
        let mut cand_flat = if pick_blk {
            Some(vec![0u32; nt * cand_kb])
        } else {
            None
        };
        {
            use rayon::prelude::*;
            let cand_flat_ref = cand_flat.as_mut();
            let cand_chunks: Vec<&mut [u32]> = match cand_flat_ref {
                Some(v) if cand_kb > 0 => v.chunks_mut(cand_kb).collect(),
                _ => Vec::new(),
            };
            // Score in parallel over t; ids via par_chunks_mut on
            // ids_flat, cand chunks behind a Mutex (indexed by t).
            let cand_chunks = std::sync::Mutex::new(cand_chunks);
            ids_flat
                .par_chunks_mut(k_sel)
                .enumerate()
                .for_each(|(t, ids_out)| {
                    let n_vis = ((pos[t] as usize) + 1) / r;
                    let mut score = vec![0.0f32; n_comp];
                    match rows {
                        Some(rows) => indexer_score_row(
                            &iq[t * nih * ieh..],
                            &iw[t * nih..],
                            rows,
                            comp_dim,
                            neh,
                            n_comp,
                            n_vis,
                            &mut score,
                        ),
                        None => indexer_score_row_packed(
                            &iq[t * nih * ieh..],
                            &iw[t * nih..],
                            state,
                            rd,
                            ieh,
                            n_rot,
                            n_comp,
                            n_vis,
                            &mut score,
                        ),
                    }
                    if pick_blk {
                        let sel = select_cand_blocks(
                            &score,
                            n_comp,
                            bs,
                            n_vis,
                            cfg.cand_pin_value,
                            cfg.cand_topk_blocks,
                        );
                        let k = sel.len();
                        let mut guard = cand_chunks.lock().unwrap();
                        guard[t][..k].copy_from_slice(&sel);
                    } else if use_blk {
                        let sel =
                            &cand_sel_snapshot.unwrap()[t * cand_kb_snap..(t + 1) * cand_kb_snap];
                        apply_cand_mask(&mut score, bs, sel);
                    }
                    let ids = top_k_indices(&score, k_sel);
                    ids_out[..ids.len()].copy_from_slice(&ids);
                });
            drop(cand_chunks);
        }
        let cand_flat = cand_flat;
        state.set_topk(il, &ids_flat, k_sel);
        state.extend_topk_rows(il, start_pos, &ids_flat, k_sel);
        if let Some(c) = cand_flat {
            state.set_cand_sel(&c, cand_kb);
            state.extend_cand_rows(start_pos, &c, cand_kb);
        }
    }

    // ---- attention: window ∪ comp rows, dense (:688-930) ----
    // k_rot is null with -ctk f16 (:816-820 skipped; llama-kv-cache.cpp:303-320)
    // N3-3 Step 2: prefetch cold comp rows ahead of the attention read
    // (queue all visible comp rows of rd, drain into the staging tier).
    if ratio != 0 && n_comp > 0 {
        state.queue_prefetch_all(rd, n_comp);
        state.drain_prefetch();
    }
    let mut attn = vec![0.0f32; nt * cfg.n_head * neh];
    let attn_t0 = std::time::Instant::now();
    {
        // N3-3 Step 1: compressed dtypes read packed bytes fused; fp16
        // keeps the f32 (F16-rounded) slices below, bit-identical.
        let packed = state.kv_dtype() != KvDtype::Fp16;
        let wk = if packed {
            None
        } else {
            Some(state.window_k(il).unwrap()) // stored F16-rounded above
        };
        let use_comp = ratio != 0 && n_comp > 0;
        let comp = if packed || !use_comp {
            None
        } else {
            Some(state.comp_rows(rd).unwrap())
        };
        let k_sel = if use_comp {
            state.topk_k(topk_src as usize)
        } else {
            0
        };
        if use_comp && state.topk(topk_src as usize).is_none() {
            return Err(AttentionError::State(format!(
                "layer {il}: top-k source {topk_src} produced no top-k (layer order violated)"
            )));
        }
        let top_ids = if use_comp {
            state.topk(topk_src as usize).unwrap()
        } else {
            &[]
        };
        // dense path reads the same rows the top-k source selected: its read
        // layer must be this layer's read layer (guaranteed by derive routing)
        debug_assert!(!use_comp || (topk_src as usize) < cfg.n_layer);

        let total_pos = start_pos + nt;
        let n_keys = total_pos + if use_comp { n_comp } else { 0 };
        // Key-read accounting is t-independent; count once, scale by nt.
        // (Accumulated after the loop: top_ids borrows state immutably.)
        let (kr_h, kr_m) =
            state.key_read_counts(il, rd, total_pos, if use_comp { n_comp } else { 0 });

        if packed {
            let mut mask_row = vec![0.0f32; n_keys];
            let mut sel_flag = vec![false; n_comp];
            for t in 0..nt {
                for (u, m) in mask_row[..total_pos].iter_mut().enumerate() {
                    *m = if u > start_pos + t || (t + start_pos - u) >= cfg.n_swa {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    };
                }
                if use_comp {
                    let n_vis = ((pos[t] as usize) + 1) / r;
                    for f in sel_flag.iter_mut() {
                        *f = false;
                    }
                    for &id in &top_ids[t * k_sel..(t + 1) * k_sel] {
                        let j = id as usize;
                        if j < n_comp {
                            sel_flag[j] = true;
                        }
                    }
                    for (j, m) in mask_row[total_pos..].iter_mut().enumerate() {
                        *m = if sel_flag[j] && j < n_vis {
                            0.0
                        } else {
                            f32::NEG_INFINITY
                        };
                    }
                }
                let key = |u: usize| -> &[u8] {
                    if u < total_pos {
                        state.window_packed_row(il, u)
                    } else if let Some(seg) = state.comp_staged_segment(rd, u - total_pos, 0) {
                        seg
                    } else {
                        state.comp_packed_segment(rd, u - total_pos, 0)
                    }
                };
                let resident = |u: usize| state.resident_window_row(il, u);
                #[allow(clippy::needless_borrows_for_generic_args)]
                for h in 0..cfg.n_head {
                    attend_head_packed(
                        &q[t * cfg.n_head * neh + h * neh..t * cfg.n_head * neh + (h + 1) * neh],
                        n_keys,
                        &key,
                        &resident,
                        neh,
                        n_rot,
                        state.kv_dtype(),
                        cfg.kq_scale,
                        &mask_row,
                        w.sinks[h],
                        &mut attn
                            [t * cfg.n_head * neh + h * neh..t * cfg.n_head * neh + (h + 1) * neh],
                    );
                }
            }
        } else {
            // Fp16 path: ONE rayon dispatch per layer over token chunks
            // (heads serial within a token) instead of a rayon dispatch
            // per token. Same per-(t,h) math/order as before.
            use rayon::prelude::*;
            let wk = wk.unwrap();
            let comp = comp.unwrap_or(&[]);
            attn.par_chunks_mut(cfg.n_head * neh)
                .enumerate()
                .for_each(|(t, token_out)| {
                    let mut mask_row = vec![0.0f32; n_keys];
                    for (u, m) in mask_row[..total_pos].iter_mut().enumerate() {
                        *m = if u > start_pos + t || (start_pos + t - u) >= cfg.n_swa {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        };
                    }
                    if use_comp {
                        let n_vis = ((pos[t] as usize) + 1) / r;
                        let mut sel_flag = vec![false; n_comp];
                        for &id in &top_ids[t * k_sel..(t + 1) * k_sel] {
                            let j = id as usize;
                            if j < n_comp {
                                sel_flag[j] = true;
                            }
                        }
                        for (j, m) in mask_row[total_pos..].iter_mut().enumerate() {
                            *m = if sel_flag[j] && j < n_vis {
                                0.0
                            } else {
                                f32::NEG_INFINITY
                            };
                        }
                    }
                    for h in 0..cfg.n_head {
                        let key = |u: usize| -> &[f32] {
                            if u < total_pos {
                                &wk[u * neh..(u + 1) * neh]
                            } else {
                                let j = u - total_pos;
                                // Comp LATENT half only (deepseek41.cpp:900-901).
                                &comp[j * comp_dim..j * comp_dim + neh]
                            }
                        };
                        #[allow(clippy::needless_borrows_for_generic_args)]
                        attend_head(
                            &q[t * cfg.n_head * neh + h * neh
                                ..t * cfg.n_head * neh + (h + 1) * neh],
                            n_keys,
                            &key,
                            cfg.kq_scale,
                            &mask_row,
                            w.sinks[h],
                            &mut token_out[h * neh..(h + 1) * neh],
                        );
                    }
                });
        }
        state.add_key_counts(kr_h * nt as u64, kr_m * nt as u64);
    }
    crate::gpu::phase_add(
        crate::gpu::PHASE_ATTN_COMPUTE,
        attn_t0.elapsed().as_nanos() as u64,
    );
    state.note_attn(attn_t0.elapsed().as_nanos() as u64, nt as u64);

    // ---- inverse rope (:932-936): per-head, like the forward ----
    {
        {
            use rayon::prelude::*;
            attn.par_chunks_mut(cfg.n_head * neh)
                .enumerate()
                .for_each(|(t, token)| {
                    let cache = regime.cache(pos[t], n_rot);
                    for h in 0..cfg.n_head {
                        rope_apply_back(&mut token[h * neh..(h + 1) * neh], q_off, n_rot, &cache);
                    }
                });
        }
    }

    // ---- wo_a / wo_b output projection (:938-944) ----
    // Group g owns heads [g*hpg, (g+1)*hpg); its wo_a rows are
    // [g*o_lora_rank, (g+1)*o_lora_rank) of the (o_groups*o_lora_rank) ×
    // (hpg*neh) view (n = r + o_lora_rank*g, deepseek41.cpp:176/941).
    {
        // N2-2 Step-2 diagnostic (env-gated, diagnostics only — no parity
        // gate reads these): dump the wo_a group inputs/outputs so a GPU/CPU
        // divergence can be replayed offline against quant::matmul.
        let dbg = std::env::var_os("BEAST_NATIVE_TRACE")
            .filter(|_| std::env::var_os("BEAST_NATIVE_DBG_ATTN").is_some())
            .map(std::path::PathBuf::from);
        let hpg = cfg.n_head / cfg.o_groups;
        let group_dim = hpg * neh;
        // Batched wo_a: gather all nt group inputs, then ONE DenseStream
        // sub-block per group (resident) instead of nt syncs per group.
        // x_all layout: [t][g][group_dim] (per-token, per-group inputs).
        let mut x_all = vec![0.0f32; nt * cfg.o_groups * group_dim];
        let mut oa_all = vec![0.0f32; nt * cfg.o_groups * cfg.o_lora_rank];
        for t in 0..nt {
            for g in 0..cfg.o_groups {
                for hh in 0..hpg {
                    let src = (g * hpg + hh) * neh;
                    let base = t * cfg.o_groups * group_dim + g * group_dim + hh * neh;
                    x_all[base..base + neh].copy_from_slice(
                        &attn[t * cfg.n_head * neh + src..t * cfg.n_head * neh + src + neh],
                    );
                }
            }
        }
        if let Some(dir) = &dbg {
            for t in 0..nt {
                for g in 0..cfg.o_groups {
                    let _ = std::fs::write(
                        dir.join(format!("l{il:02}_dbg_xg_t{t}_g{g}.f32bin")),
                        f32_le_bytes(
                            &x_all[t * cfg.o_groups * group_dim + g * group_dim
                                ..t * cfg.o_groups * group_dim + (g + 1) * group_dim],
                        ),
                    );
                }
            }
        }
        for g in 0..cfg.o_groups {
            // Per-group output slice is strided by token (oa_all[t*groups*olr
            // + g*olr]); batch via a scratch buffer then scatter. The
            // batch input is the strided per-group x_all slice, gathered
            // into a contiguous per-group buffer first.
            let mut x_g_all = vec![0.0f32; nt * group_dim];
            for t in 0..nt {
                x_g_all[t * group_dim..(t + 1) * group_dim].copy_from_slice(
                    &x_all[t * cfg.o_groups * group_dim + g * group_dim
                        ..t * cfg.o_groups * group_dim + (g + 1) * group_dim],
                );
            }
            let mut oa_g = vec![0.0f32; nt * cfg.o_lora_rank];
            w.wo_a.matmul_rows_batch(
                &x_g_all,
                &mut oa_g,
                nt,
                group_dim,
                g * cfg.o_lora_rank,
                cfg.o_lora_rank,
            )?;
            for t in 0..nt {
                oa_all[t * cfg.o_groups * cfg.o_lora_rank + g * cfg.o_lora_rank
                    ..t * cfg.o_groups * cfg.o_lora_rank + (g + 1) * cfg.o_lora_rank]
                    .copy_from_slice(&oa_g[t * cfg.o_lora_rank..(t + 1) * cfg.o_lora_rank]);
            }
            if let Some(dir) = &dbg {
                for t in 0..nt {
                    let _ = std::fs::write(
                        dir.join(format!("l{il:02}_dbg_oa2d_t{t}_g{g}.f32bin")),
                        f32_le_bytes(
                            &oa_all[t * cfg.o_groups * cfg.o_lora_rank + g * cfg.o_lora_rank
                                ..t * cfg.o_groups * cfg.o_lora_rank + (g + 1) * cfg.o_lora_rank],
                        ),
                    );
                }
            }
        }
        w.wo_b
            .matmul_rows_batch(&oa_all, out, nt, cfg.o_groups * cfg.o_lora_rank, 0, n_embd)?;
    }

    Ok(())
}

/// N2-2 Step-2 diagnostic helper: f32 slice -> little-endian bytes (the
/// `BEAST_NATIVE_TRACE` dump encoding). Diagnostics only.
fn f32_le_bytes(xs: &[f32]) -> Vec<u8> {
    let mut v = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

// ======================================================================
// 6. build_attention41_step — N2-1 incremental APPEND-only decode step
// ======================================================================

/// One APPEND-only decode step of `build_attention41` (N2-1 Step 1): process
/// the SINGLE token at position `pos` (== `state.n_tokens()`), appending its
/// window-K row, comp row (at a ratio boundary), comp-scratch row, top-k row
/// and cand row, and compute ITS attention over the cached keys.
///
/// ============ BIT-EXACTNESS CONTRACT (vs dense recompute) ============
/// The output for this token is BIT-IDENTICAL to the last position's output
/// of a dense `build_attention41` run over `pos + 1` tokens. Why this holds
/// (op-order argument, per cited lines of `build_attention41` above):
/// - Every per-token projection (qr/q/window-K/comp scratch/iq/iw) is a pure
///   function of that token's own `cur` (verified: the dense t-loops carry
///   no cross-token state) — same inputs, same `quant::matmul`/norm/rope
///   calls, same order.
/// - Comp pooling reads the group's raw s_kv/s_sc rows (:652-658) from the
///   state's captured scratch — the same F32 bits the dense run's local
///   scratch holds for those tokens; `pool_group` is called identically.
/// - Attention (:701-734, :1077-1166): `attend_head` is INDEPENDENT per
///   (query, head): `x[u] = dot(qh, key_u)` per key, then `softmax_row_sinks`
///   over the x row, then the weighted sum accumulating in u order. At
///   position `pos` the dense last position sees EXACTLY the same key set in
///   the same order — window rows 0..=pos (F16-rounded, position-pure) then
///   comp rows 0..n_comp (n_comp = floor((pos+1)/ratio) is a function of the
///   position alone) — and the same mask (window mask is a pure function of
///   (t, u, pos); the comp mask from the top-k row). Same x vector, same
///   mask, same sink → bit-identical softmax and weighted sum.
/// - Top-k width caveat: dense's final run scores row `pos` over
///   `n_comp_final >= n_comp(pos)` rows and may append -inf (invisible) ids;
///   those ids stay -inf in the consumer mask (`sel && j < n_vis`, :1127-1133),
///   so the selected-VISIBLE set — the only thing attention reads — is
///   identical. The streaming path stores ragged per-step widths instead;
///   consumers read the row they were given.
/// - Inverse rope + wo_a/wo_b (:1168-1210) are per-token.
///
/// `cur`/`out` are `[n_embd]` (single token, token-major nt=1). `pos` must
/// equal `state.n_tokens()`; the caller commits the step (`commit_step`)
/// AFTER all layers ran for this position.
#[allow(clippy::too_many_arguments)]
pub fn build_attention41_step(
    cfg: &AttentionConfig,
    routing: &Routing,
    il: usize,
    cur: &[f32],
    pos: i32,
    w: &AttnWeights,
    state: &mut Dsv4State,
    out: &mut [f32],
) -> Result<(), AttentionError> {
    let n_embd = cfg.n_embd;
    let neh = cfg.n_embd_head;
    let n_rot = cfg.n_rot;
    let ieh = cfg.indexer_head_size;
    let nih = cfg.indexer_n_head;
    let qlr = cfg.q_lora_rank;
    let comp_dim = cfg.comp_row_dim();

    // ---- validation (mirrors build_attention41, nt = 1) ----
    if il >= cfg.n_layer || il >= routing.kv_src.len() {
        return Err(AttentionError::Shape(format!("layer {il} out of range")));
    }
    if cur.len() != n_embd || out.len() != n_embd {
        return Err(AttentionError::Shape(format!(
            "step cur/out length {} != {n_embd}",
            cur.len()
        )));
    }
    if pos < 0 {
        return Err(AttentionError::State(format!(
            "step pos {pos} < 0: append-only decode requires pos >= 0"
        )));
    }
    if state.n_tokens() != pos as usize {
        return Err(AttentionError::State(format!(
            "step pos {pos} != state.n_tokens {} (steps must run in order, \
             one commit_step per position)",
            state.n_tokens()
        )));
    }
    let ratio = routing.ratio[il];
    let kv_src = routing.kv_src[il];
    let topk_src = routing.topk_src[il];
    let is_kv_src = kv_src == il as i32;
    let is_topk_src = topk_src == il as i32;
    if ratio != 0 {
        if kv_src < 0 {
            return Err(AttentionError::Shape(format!(
                "layer {il}: ratio {ratio} with kv_src -1"
            )));
        }
        if is_kv_src {
            if w.comp_wkv.is_none()
                || w.comp_norm.is_none()
                || w.idx_k.is_none()
                || w.idx_k_norm.is_none()
            {
                return Err(AttentionError::Shape(format!(
                    "layer {il}: kv-source layer missing compressor/index-k weights"
                )));
            }
            if ratio > 1 && w.comp_wgate.is_none() {
                return Err(AttentionError::Shape(format!(
                    "layer {il}: ratio {ratio} source missing attn_comp_wgate"
                )));
            }
        }
        if is_topk_src && (w.idx_qb.is_none() || w.idx_proj.is_none()) {
            return Err(AttentionError::Shape(format!(
                "layer {il}: indexer-source layer missing indexer_attn_q_b/indexer_proj"
            )));
        }
    }
    if w.wq_a.n_cols != n_embd
        || w.wq_b.n_rows != cfg.n_head * neh
        || w.wkv.n_rows != neh
        || w.sinks.len() != cfg.n_head
        || w.q_a_norm.len() != qlr
        || w.kv_norm.len() != neh
        || w.wo_b.n_rows != n_embd
    {
        return Err(AttentionError::Shape(format!(
            "layer {il}: AttnWeights geometry mismatch"
        )));
    }
    let hpg = cfg.n_head / cfg.o_groups;
    if w.wo_a.n_rows != cfg.o_groups * cfg.o_lora_rank
        || w.wo_a.n_cols != hpg * neh
        || w.wo_b.n_cols != cfg.o_groups * cfg.o_lora_rank
    {
        return Err(AttentionError::Shape(format!(
            "layer {il}: wo_a/wo_b geometry mismatch"
        )));
    }

    let regime = cfg.regime(ratio);
    let eps = cfg.norm_rms_eps;
    let q_off = cfg.q_rope_offset();
    let ik_off = cfg.ik_rope_offset();
    let cache = regime.cache(pos, n_rot);

    // ---- qr = rmsnorm(wq_a·cur) (dense :853-864, t = 0) ----
    let mut qr = vec![0.0f32; qlr];
    let mut tmp = vec![0.0f32; qlr];
    let mut nrm = vec![0.0f32; qlr];
    w.wq_a.matmul_rows(cur, &mut tmp, 0, qlr)?;
    rms_norm_row(&tmp, eps, &mut nrm);
    mul_weight_row(&w.q_a_norm, &nrm, &mut qr);

    // ---- q = rope(wq_b·qr) (dense :866-881) ----
    let mut q = vec![0.0f32; cfg.n_head * neh];
    w.wq_b.matmul_rows(&qr, &mut q, 0, cfg.n_head * neh)?;
    for h in 0..cfg.n_head {
        rope_apply(&mut q[h * neh..(h + 1) * neh], q_off, n_rot, &cache);
    }

    // ---- window-K row, F16-stored (dense :883-901) ----
    {
        let mut wk = vec![0.0f32; neh];
        let mut nrm2 = vec![0.0f32; neh];
        w.wkv.matmul_rows(cur, &mut wk, 0, neh)?;
        rms_norm_row(&wk, eps, &mut nrm2);
        mul_weight_row(&w.kv_norm, &nrm2, &mut wk);
        rope_apply(&mut wk, q_off, n_rot, &cache);
        state.push_window_k_row(il, &wk);
    }

    // ---- comp rows at kv-source layers (dense :903-971) ----
    // The group's earlier tokens' raw s_kv/s_sc rows live in the state's
    // captured scratch (dense prefill capture + prior step pushes).
    if ratio != 0 && is_kv_src {
        let comp_wkv = w.comp_wkv.as_ref().unwrap();
        let comp_norm = w.comp_norm.as_ref().unwrap();
        let idx_k = w.idx_k.as_ref().unwrap();
        let idx_k_norm = w.idx_k_norm.as_ref().unwrap();

        let mut s_kv = vec![0.0f32; neh];
        let mut s_sc = vec![0.0f32; neh];
        comp_wkv.matmul_rows(cur, &mut s_kv, 0, neh)?;
        if ratio > 1 {
            let gate = w.comp_wgate.as_ref().unwrap();
            gate.matmul_rows(cur, &mut s_sc, 0, neh)?;
        } // else: zeros (:635)
        state.push_comp_scratch(kv_src as usize, &s_kv, &s_sc);

        // one row per completed group; fires at (pos+1) % ratio == 0
        // (dense :937-939)
        if (pos as usize + 1).is_multiple_of(ratio as usize) {
            let g = (pos as usize + 1) / ratio as usize - 1;
            // group-order invariant (dense set_comp_row contract)
            assert_eq!(
                g,
                state.comp_n_rows(kv_src as usize),
                "streaming comp group order violated at source {kv_src}"
            );
            let (sc_kv, sc_sc) = state
                .comp_scratch_rows(kv_src as usize)
                .expect("scratch captured by dense prefill / prior steps");
            let tok0 = g * ratio as usize;
            let mut pooled = vec![0.0f32; neh];
            let mut latent = vec![0.0f32; neh];
            let mut ik = vec![0.0f32; ieh];
            let mut row = vec![0.0f32; comp_dim];
            let mut nrm_c = vec![0.0f32; neh.max(ieh)];
            // v/s → per-channel softmax → Σ v·p (:652-658)
            pool_group(sc_kv, sc_sc, neh, tok0, ratio as usize, &mut pooled);
            // rmsnorm (comp_norm) → comp latent (:659)
            rms_norm_row(&pooled, eps, &mut latent);
            mul_weight_row(comp_norm, &latent, &mut nrm_c[..neh]);
            latent.copy_from_slice(&nrm_c[..neh]);
            // index K from the RoPE-free latent (:662-663)
            idx_k.matmul_rows(&latent, &mut ik, 0, ieh)?;
            let n_ik = &mut nrm_c[..ieh];
            rms_norm_row(&ik, eps, n_ik);
            mul_weight_row(idx_k_norm, n_ik, &mut ik);
            // rope both at write_pos (:664-665)
            let write_pos = tok0 as i32;
            let gcache = regime.cache(write_pos, n_rot);
            rope_apply(&mut ik, ik_off, n_rot, &gcache);
            rope_apply(&mut latent, q_off, n_rot, &gcache);
            // row = [comp_latent | index_key] (:667), F16 store (:668)
            row[..neh].copy_from_slice(&latent);
            row[neh..].copy_from_slice(&ik);

            state.set_comp_row(kv_src as usize, g, &row);
        }
    }

    // ---- indexer + top-k at indexer-source layers (dense :973-1075) ----
    let r = ratio as usize;
    let rd = if ratio != 0 { kv_src as usize } else { 0 };
    let n_comp = if ratio != 0 { state.comp_n_rows(rd) } else { 0 };
    if ratio != 0 && is_topk_src && n_comp > 0 {
        let idx_qb = w.idx_qb.as_ref().unwrap();
        let idx_proj = w.idx_proj.as_ref().unwrap();
        let rows = if state.kv_dtype() == KvDtype::Fp16 {
            Some(state.comp_rows(rd).unwrap()) // n_comp > 0 checked above
        } else {
            None
        };

        // iq/iw for this query (:984-1014)
        let mut iq = vec![0.0f32; nih * ieh];
        idx_qb.matmul_rows(&qr, &mut iq, 0, nih * ieh)?;
        for h in 0..nih {
            rope_apply(&mut iq[h * ieh..(h + 1) * ieh], ik_off, n_rot, &cache);
        }
        let mut iw = vec![0.0f32; nih];
        idx_proj.matmul_rows(cur, &mut iw, 0, nih)?;
        for v in iw.iter_mut() {
            *v *= cfg.iw_scale; // 1/sqrtf(ieh*nih) (:715)
        }

        let pick_blk = cfg.cand_src == il as i32;
        let use_blk = cfg.cand_src >= 0
            && (cfg.cand_src as usize) < il
            && state.cand_row(pos as usize).is_some();

        let k_sel = cfg.indexer_top_k.min(n_comp); // :790
        let bs = cfg.cand_block_size;
        let n_vis = ((pos as usize) + 1) / r; // (pos+1)/ratio (:521)
        let mut score = vec![0.0f32; n_comp];
        match rows {
            Some(rows) => {
                indexer_score_row(&iq, &iw, rows, comp_dim, neh, n_comp, n_vis, &mut score)
            }
            None => {
                indexer_score_row_packed(&iq, &iw, state, rd, ieh, n_rot, n_comp, n_vis, &mut score)
            }
        }

        if pick_blk {
            // level-1: pick the candidate blocks (:755-764)
            let sel = select_cand_blocks(
                &score,
                n_comp,
                bs,
                n_vis,
                cfg.cand_pin_value,
                cfg.cand_topk_blocks,
            );
            state.push_cand_row(&sel);
        } else if use_blk {
            // level-2: own scores restricted to the source's blocks (:765-787)
            let row_ids = state.cand_row(pos as usize).unwrap();
            apply_cand_mask(&mut score, bs, row_ids);
        }

        let ids = top_k_indices(&score, k_sel);
        state.push_topk_row(il, &ids);
    }

    // ---- attention: window ∪ comp rows, ONE query (dense :1077-1166) ----
    // N3-3 Step 2: prefetch this query's top-k cold comp rows ahead of
    // the attention read (queue top-k ids, drain into staging).
    if ratio != 0 && n_comp > 0 {
        if let Some(ids) = state.topk_row(topk_src as usize, pos as usize) {
            let ids = ids.to_vec();
            state.queue_prefetch(rd, &ids);
        }
        state.drain_prefetch();
    }
    let mut attn = vec![0.0f32; cfg.n_head * neh];
    let attn_t0 = std::time::Instant::now();
    crate::gpu::time_phase(
        crate::gpu::PHASE_ATTN_GLUE,
        || -> Result<(), AttentionError> {
            let (kr_hits, kr_misses);
            {
                let packed = state.kv_dtype() != KvDtype::Fp16;
                let wk = if packed {
                    None
                } else {
                    let wk = state.window_k(il).unwrap(); // includes the row pushed above
                    assert_eq!(
                        wk.len(),
                        (pos as usize + 1) * neh,
                        "streaming window K row count at attention"
                    );
                    Some(wk)
                };
                let use_comp = ratio != 0 && n_comp > 0;
                let comp = if packed || !use_comp {
                    None
                } else {
                    Some(state.comp_rows(rd).unwrap())
                };
                let top_ids: &[u32] = if use_comp {
                    state
                        .topk_row(topk_src as usize, pos as usize)
                        .ok_or_else(|| {
                            AttentionError::State(format!(
                        "layer {il}: streaming top-k row {pos} missing at source {topk_src} \
                         (layer order violated)"
                    ))
                        })?
                } else {
                    &[]
                };

                let n_win = pos as usize + 1;
                let n_keys = n_win + if use_comp { n_comp } else { 0 };
                let mut mask_row = vec![0.0f32; n_keys];
                // window mask: same function as the dense path (causal + SWA); for a
                // single query at pos the causal term (u > t) is vacuous.
                let posv: Vec<i32> = (0..=pos).collect();
                window_mask_row(&posv, pos as usize, cfg.n_swa, &mut mask_row[..n_win]);
                if use_comp {
                    // sel_mask = -inf everywhere, 0 at top-k ids, + visibility
                    // (dense :1113-1133)
                    let n_vis = ((pos as usize) + 1) / r;
                    let mut sel_flag = vec![false; n_comp];
                    for &id in top_ids {
                        let j = id as usize;
                        if j < n_comp {
                            sel_flag[j] = true;
                        }
                    }
                    for (j, m) in mask_row[n_win..].iter_mut().enumerate() {
                        *m = if sel_flag[j] && j < n_vis {
                            0.0
                        } else {
                            f32::NEG_INFINITY
                        };
                    }
                }
                // N3-3 Step 2: key-read hit/miss accounting (once per query;
                // accumulated after the attention block, wk/comp borrow state).
                (kr_hits, kr_misses) =
                    state.key_read_counts(il, rd, n_win, if use_comp { n_comp } else { 0 });
                if packed {
                    let key = |u: usize| -> &[u8] {
                        if u < n_win {
                            state.window_packed_row(il, u)
                        } else if let Some(seg) = state.comp_staged_segment(rd, u - n_win, 0) {
                            seg
                        } else {
                            state.comp_packed_segment(rd, u - n_win, 0)
                        }
                    };
                    let resident = |u: usize| state.resident_window_row(il, u);
                    // Heads are independent (disjoint `attn` chunks,
                    // shared read-only q/key/mask) — parallelize over
                    // the 64 heads on the persistent rayon pool.
                    use rayon::prelude::*;
                    attn.par_chunks_mut(neh).enumerate().for_each(|(h, out)| {
                        #[allow(clippy::needless_borrows_for_generic_args)]
                        attend_head_packed(
                            &q[h * neh..(h + 1) * neh],
                            n_keys,
                            &key,
                            &resident,
                            neh,
                            n_rot,
                            state.kv_dtype(),
                            cfg.kq_scale,
                            &mask_row,
                            w.sinks[h],
                            out,
                        );
                    });
                } else {
                    let wk = wk.unwrap();
                    let comp = comp.unwrap_or(&[]);
                    let key = |u: usize| -> &[f32] {
                        if u < n_win {
                            &wk[u * neh..(u + 1) * neh]
                        } else {
                            let j = u - n_win;
                            // comp LATENT half (dense :1135-1151)
                            &comp[j * comp_dim..j * comp_dim + neh]
                        }
                    };
                    use rayon::prelude::*;
                    attn.par_chunks_mut(neh).enumerate().for_each(|(h, out)| {
                        #[allow(clippy::needless_borrows_for_generic_args)]
                        attend_head(
                            &q[h * neh..(h + 1) * neh],
                            n_keys,
                            &key,
                            cfg.kq_scale,
                            &mask_row,
                            w.sinks[h],
                            out,
                        );
                    });
                }
                state.add_key_counts(kr_hits, kr_misses);
            }
            Ok(())
        },
    )?;
    state.note_attn(attn_t0.elapsed().as_nanos() as u64, 1);

    // ---- inverse rope (:1168-1181) ----
    {
        for h in 0..cfg.n_head {
            rope_apply_back(&mut attn[h * neh..(h + 1) * neh], q_off, n_rot, &cache);
        }
    }

    // ---- wo_a / wo_b output projection (:1183-1210), single token ----
    {
        let group_dim = hpg * neh;
        let mut x_g = vec![0.0f32; group_dim];
        let mut oa2d = vec![0.0f32; cfg.o_groups * cfg.o_lora_rank];
        for g in 0..cfg.o_groups {
            for hh in 0..hpg {
                let src = (g * hpg + hh) * neh;
                x_g[hh * neh..(hh + 1) * neh].copy_from_slice(&attn[src..src + neh]);
            }
            w.wo_a.matmul_rows(
                &x_g,
                &mut oa2d[g * cfg.o_lora_rank..(g + 1) * cfg.o_lora_rank],
                g * cfg.o_lora_rank,
                cfg.o_lora_rank,
            )?;
        }
        w.wo_b.matmul_rows(&oa2d, out, 0, n_embd)?;
    }

    Ok(())
}

// ======================================================================
// 6b. build_attention41_step_fused — N3-1 Step 3 fused decode step
// ======================================================================

/// The device handle a fused step requires (loud error — a CPU QuantMat
/// inside a fused sub-block is a wiring bug, never a silent per-call
/// degradation mid-region).
fn require_dev<'a>(
    m: &'a QuantMat,
    il: usize,
    what: &str,
) -> Result<&'a beast_ffi::cuda::DeviceTensor, AttentionError> {
    m.dev.as_ref().ok_or_else(|| {
        AttentionError::Shape(format!(
            "layer {il}: fused step requires device-resident {what}"
        ))
    })
}

/// N3-1 Step 3: the FUSED version of [`build_attention41_step`] — the SAME
/// math (BIT-identical: same CUDA kernels, same activation bytes, every
/// elementwise op stays on the CPU — no new device kernels, so the DEFAULT
/// path is bit-invisible and the A728EC0B... anchor holds), grouped into
/// CONTIGUOUS sub-blocks on the global `DenseStream` instead of per-call
/// synchronous GEMVs:
///
///   A+  : [hc_attn?(col1), wq_a(cur), wkv(cur), comp_wkv?(cur),
///          comp_wgate?(cur), idx_proj?(cur)] -> ONE H2D + launches + ONE
///          D2H + ONE sync (the `cur` inputs share one staging + one quant
///          per format — the input-sharing fusion)
///   A2  : [wq_b(qr), idx_qb?(qr)]            -> ONE H2D + ONE D2H + ONE sync
///   B   : [wo_a x o_groups (x_g), wo_b (the wo_a outputs still in the
///          device region — no host round-trip)] -> ONE H2D + ONE D2H + sync
///
/// The legacy step interleaves host elementwise ops between per-call
/// synchronous GEMVs (the ~220 us/call d2h-sync dominated the dense stack);
/// here the host ops run BETWEEN sub-blocks. The GEMVs inside a sub-block
/// are independent (disjoint outputs, read-only inputs), so reordering them
/// against the legacy call order is numerically invisible; the host math is
/// the identical code on the identical inputs.
///
/// `hc_attn` is the engine's DEFERRED HC-attn mixes gemv (resident weight +
/// rms-normed column), already enqueued into the region by the engine before
/// this call; its output (the mixes ROW) is fetched here together with the
/// A+ sub-block and returned as `Some(row)`. `None` => projections only.
///
/// Fusion readiness (EVERY projection this step uses is device-resident) is
/// the caller's responsibility (wired.rs's `attention_step_fusion_ready`);
/// a non-resident member is a loud Shape error, never a silent degradation.
/// `idx_k` is EXEMPT (it fires only at comp-group boundaries — a rare single
/// legacy call, resident or not).
#[allow(clippy::too_many_arguments)]
pub fn build_attention41_step_fused(
    cfg: &AttentionConfig,
    routing: &Routing,
    il: usize,
    cur: &[f32],
    pos: i32,
    w: &AttnWeights,
    state: &mut Dsv4State,
    out: &mut [f32],
    hc_attn: Option<(beast_ffi::cuda::DeviceTensor, Vec<f32>)>,
) -> Result<Option<Vec<f32>>, AttentionError> {
    use beast_ffi::cuda::{with_dense_stream, Item};

    let n_embd = cfg.n_embd;
    let neh = cfg.n_embd_head;
    let n_rot = cfg.n_rot;
    let ieh = cfg.indexer_head_size;
    let nih = cfg.indexer_n_head;
    let qlr = cfg.q_lora_rank;
    let comp_dim = cfg.comp_row_dim();

    // ---- validation (mirrors build_attention41_step) ----
    if il >= cfg.n_layer || il >= routing.kv_src.len() {
        return Err(AttentionError::Shape(format!("layer {il} out of range")));
    }
    if cur.len() != n_embd || out.len() != n_embd {
        return Err(AttentionError::Shape(format!(
            "fused step cur/out length {} != {n_embd}",
            cur.len()
        )));
    }
    if pos < 0 {
        return Err(AttentionError::State(format!(
            "fused step pos {pos} < 0: append-only decode requires pos >= 0"
        )));
    }
    if state.n_tokens() != pos as usize {
        return Err(AttentionError::State(format!(
            "fused step pos {pos} != state.n_tokens {} (steps must run in order, \
             one commit_step per position)",
            state.n_tokens()
        )));
    }
    let ratio = routing.ratio[il];
    let kv_src = routing.kv_src[il];
    let topk_src = routing.topk_src[il];
    let is_kv_src = kv_src == il as i32;
    let is_topk_src = topk_src == il as i32;
    if ratio != 0 {
        if kv_src < 0 {
            return Err(AttentionError::Shape(format!(
                "layer {il}: ratio {ratio} with kv_src -1"
            )));
        }
        if is_kv_src {
            if w.comp_wkv.is_none()
                || w.comp_norm.is_none()
                || w.idx_k.is_none()
                || w.idx_k_norm.is_none()
            {
                return Err(AttentionError::Shape(format!(
                    "layer {il}: kv-source layer missing compressor/index-k weights"
                )));
            }
            if ratio > 1 && w.comp_wgate.is_none() {
                return Err(AttentionError::Shape(format!(
                    "layer {il}: ratio {ratio} source missing attn_comp_wgate"
                )));
            }
        }
        if is_topk_src && (w.idx_qb.is_none() || w.idx_proj.is_none()) {
            return Err(AttentionError::Shape(format!(
                "layer {il}: indexer-source layer missing indexer_attn_q_b/indexer_proj"
            )));
        }
    }
    if w.wq_a.n_cols != n_embd
        || w.wq_b.n_rows != cfg.n_head * neh
        || w.wkv.n_rows != neh
        || w.sinks.len() != cfg.n_head
        || w.q_a_norm.len() != qlr
        || w.kv_norm.len() != neh
        || w.wo_b.n_rows != n_embd
    {
        return Err(AttentionError::Shape(format!(
            "layer {il}: AttnWeights geometry mismatch"
        )));
    }
    let hpg = cfg.n_head / cfg.o_groups;
    if w.wo_a.n_rows != cfg.o_groups * cfg.o_lora_rank
        || w.wo_a.n_cols != hpg * neh
        || w.wo_b.n_cols != cfg.o_groups * cfg.o_lora_rank
    {
        return Err(AttentionError::Shape(format!(
            "layer {il}: wo_a/wo_b geometry mismatch"
        )));
    }
    // Fusion readiness: loud, never silent (the caller pre-checks via
    // attention_step_fusion_ready; this is the second line of defense).
    require_dev(&w.wq_a, il, "attn_q_a")?;
    require_dev(&w.wq_b, il, "attn_q_b")?;
    require_dev(&w.wkv, il, "attn_kv")?;
    require_dev(&w.wo_a, il, "attn_output_a")?;
    require_dev(&w.wo_b, il, "attn_output_b")?;
    if let Some(m) = &w.comp_wkv {
        require_dev(m, il, "attn_compressor_kv")?;
    }
    if let Some(m) = &w.comp_wgate {
        require_dev(m, il, "attn_compressor_gate")?;
    }
    if let Some(m) = &w.idx_qb {
        require_dev(m, il, "indexer.attn_q_b")?;
    }
    if let Some(m) = &w.idx_proj {
        require_dev(m, il, "indexer.proj")?;
    }

    let regime = cfg.regime(ratio);
    let eps = cfg.norm_rms_eps;
    let q_off = cfg.q_rope_offset();
    let ik_off = cfg.ik_rope_offset();
    let cache = regime.cache(pos, n_rot);
    let r = ratio as usize;
    let rd = if ratio != 0 { kv_src as usize } else { 0 };
    // NOTE: `n_comp` (the indexer's visible comp-row count) is computed AFTER
    // the comp block below — the legacy step reads it post-push (a group
    // boundary pushes a new row first). The fused sub-blocks must NOT gate
    // their items on it: idx_proj/idx_qb run unconditionally at indexer
    // sources (their outputs are simply unused when n_comp == 0 — bit-safe,
    // and n_comp == 0 only precedes the group's first comp row).

    // ---- Sub-block A+: deferred HC-attn + every `cur`-input projection ----
    // (idx_proj/idx_qb run UNGATED at indexer sources — see the n_comp note
    // above: their outputs are unused when n_comp == 0, and gating them on a
    // pre-comp n_comp would desync from the legacy post-comp read.)
    let mut tmp = vec![0.0f32; qlr];
    let mut wk = vec![0.0f32; neh];
    let mut s_kv = vec![0.0f32; neh];
    let mut s_sc = vec![0.0f32; neh];
    let mut iw = vec![0.0f32; nih];
    let mut hc_row = vec![0.0f32; crate::hc::HC_MIX_DIM];
    let absorbed_hc = hc_attn.is_some();
    let (hc_dev, hc_col) = match &hc_attn {
        Some((d, c)) => (Some(d), Some(c.as_slice())),
        None => (None, None),
    };
    {
        let wq_a = require_dev(&w.wq_a, il, "attn_q_a")?;
        let wkv = require_dev(&w.wkv, il, "attn_kv")?;
        let comp_wkv = w
            .comp_wkv
            .as_ref()
            .map(|m| require_dev(m, il, "attn_compressor_kv"))
            .transpose()?;
        let comp_wgate = w
            .comp_wgate
            .as_ref()
            .map(|m| require_dev(m, il, "attn_compressor_gate"))
            .transpose()?;
        let idx_proj = w
            .idx_proj
            .as_ref()
            .map(|m| require_dev(m, il, "indexer.proj"))
            .transpose()?;
        let mut items: Vec<Item> = Vec::new();
        if let (Some(d), Some(c)) = (hc_dev, hc_col) {
            items.push(Item { w: d, x: c });
        }
        items.push(Item { w: wq_a, x: cur });
        items.push(Item { w: wkv, x: cur });
        if ratio != 0 && is_kv_src {
            if let Some(d) = comp_wkv {
                items.push(Item { w: d, x: cur });
            }
            if ratio > 1 {
                if let Some(d) = comp_wgate {
                    items.push(Item { w: d, x: cur });
                }
            }
        }
        if ratio != 0 && is_topk_src {
            if let Some(d) = idx_proj {
                items.push(Item { w: d, x: cur });
            }
        }
        let mut ys: Vec<&mut [f32]> = Vec::new();
        if hc_dev.is_some() {
            ys.push(&mut hc_row);
        }
        ys.push(&mut tmp);
        ys.push(&mut wk);
        if ratio != 0 && is_kv_src {
            ys.push(&mut s_kv);
            if ratio > 1 {
                ys.push(&mut s_sc);
            }
        }
        if ratio != 0 && is_topk_src {
            ys.push(&mut iw);
        }
        crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || {
            with_dense_stream(|s| s.run(&items, &mut ys))
        })?;
    }

    // ---- qr = rmsnorm(wq_a·cur) (dense :853-864; host elementwise) ----
    let qr = crate::gpu::time_phase(crate::gpu::PHASE_ATTN_GLUE, || {
        let mut qr = vec![0.0f32; qlr];
        let mut nrm = vec![0.0f32; qlr];
        rms_norm_row(&tmp, eps, &mut nrm);
        mul_weight_row(&w.q_a_norm, &nrm, &mut qr);
        // ---- window-K row, F16-stored (dense :883-901; host) ----
        let mut nrm2 = vec![0.0f32; neh];
        rms_norm_row(&wk, eps, &mut nrm2);
        mul_weight_row(&w.kv_norm, &nrm2, &mut wk);
        rope_apply(&mut wk, q_off, n_rot, &cache);
        state.push_window_k_row(il, &wk);
        qr
    });

    // ---- comp rows at kv-source layers (dense :903-971; host + the rare
    // group-boundary idx_k single legacy gemv) ----
    crate::gpu::time_phase(
        crate::gpu::PHASE_ATTN_GLUE,
        || -> Result<(), AttentionError> {
            if ratio != 0 && is_kv_src {
                let comp_norm = w.comp_norm.as_ref().unwrap();
                let idx_k = w.idx_k.as_ref().unwrap();
                let idx_k_norm = w.idx_k_norm.as_ref().unwrap();

                state.push_comp_scratch(kv_src as usize, &s_kv, &s_sc);

                if (pos as usize + 1).is_multiple_of(ratio as usize) {
                    let g = (pos as usize + 1) / ratio as usize - 1;
                    assert_eq!(
                        g,
                        state.comp_n_rows(kv_src as usize),
                        "streaming comp group order violated at source {kv_src}"
                    );
                    let (sc_kv, sc_sc) = state
                        .comp_scratch_rows(kv_src as usize)
                        .expect("scratch captured by dense prefill / prior steps");
                    let tok0 = g * ratio as usize;
                    let mut pooled = vec![0.0f32; neh];
                    let mut latent = vec![0.0f32; neh];
                    let mut ik = vec![0.0f32; ieh];
                    let mut row = vec![0.0f32; comp_dim];
                    let mut nrm_c = vec![0.0f32; neh.max(ieh)];
                    pool_group(sc_kv, sc_sc, neh, tok0, ratio as usize, &mut pooled);
                    rms_norm_row(&pooled, eps, &mut latent);
                    mul_weight_row(comp_norm, &latent, &mut nrm_c[..neh]);
                    latent.copy_from_slice(&nrm_c[..neh]);
                    idx_k.matmul_rows(&latent, &mut ik, 0, ieh)?;
                    let n_ik = &mut nrm_c[..ieh];
                    rms_norm_row(&ik, eps, n_ik);
                    mul_weight_row(idx_k_norm, n_ik, &mut ik);
                    let write_pos = tok0 as i32;
                    let gcache = regime.cache(write_pos, n_rot);
                    rope_apply(&mut ik, ik_off, n_rot, &gcache);
                    rope_apply(&mut latent, q_off, n_rot, &gcache);
                    row[..neh].copy_from_slice(&latent);
                    row[neh..].copy_from_slice(&ik);

                    state.set_comp_row(kv_src as usize, g, &row);
                }
            }
            Ok(())
        },
    )?;

    // ---- Sub-block A2: wq_b(qr) [+ idx_qb(qr) at indexer sources] ----
    let mut q = vec![0.0f32; cfg.n_head * neh];
    let mut iq = vec![0.0f32; nih * ieh];
    {
        let wq_b = require_dev(&w.wq_b, il, "attn_q_b")?;
        let idx_qb = w
            .idx_qb
            .as_ref()
            .map(|m| require_dev(m, il, "indexer.attn_q_b"))
            .transpose()?;
        let score_idx = ratio != 0 && is_topk_src;
        let mut items: Vec<Item> = vec![Item { w: wq_b, x: &qr }];
        if score_idx {
            items.push(Item {
                w: idx_qb.ok_or_else(|| {
                    AttentionError::Shape(format!(
                        "layer {il}: fused step: indexer source missing idx_qb dev handle"
                    ))
                })?,
                x: &qr,
            });
        }
        let mut ys: Vec<&mut [f32]> = vec![&mut q];
        if score_idx {
            ys.push(&mut iq);
        }
        crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || {
            with_dense_stream(|s| s.run(&items, &mut ys))
        })?;
    }

    // ---- rope q (host) ----
    crate::gpu::time_phase(crate::gpu::PHASE_ATTN_GLUE, || {
        for h in 0..cfg.n_head {
            rope_apply(&mut q[h * neh..(h + 1) * neh], q_off, n_rot, &cache);
        }
    });

    // ---- indexer + top-k at indexer-source layers (dense :973-1075; host).
    // n_comp is read AFTER the comp block (the legacy position — a group
    // boundary pushes a new row first). ----
    let n_comp = if ratio != 0 { state.comp_n_rows(rd) } else { 0 };
    crate::gpu::time_phase(crate::gpu::PHASE_ATTN_GLUE, || {
        if ratio != 0 && is_topk_src && n_comp > 0 {
            let rows = if state.kv_dtype() == KvDtype::Fp16 {
                Some(state.comp_rows(rd).unwrap()) // n_comp > 0 checked above
            } else {
                None
            };

            for h in 0..nih {
                rope_apply(&mut iq[h * ieh..(h + 1) * ieh], ik_off, n_rot, &cache);
            }
            for v in iw.iter_mut() {
                *v *= cfg.iw_scale; // 1/sqrtf(ieh*nih) (:715)
            }

            let pick_blk = cfg.cand_src == il as i32;
            let use_blk = cfg.cand_src >= 0
                && (cfg.cand_src as usize) < il
                && state.cand_row(pos as usize).is_some();

            let k_sel = cfg.indexer_top_k.min(n_comp); // :790
            let bs = cfg.cand_block_size;
            let n_vis = ((pos as usize) + 1) / r; // (pos+1)/ratio (:521)
            let mut score = vec![0.0f32; n_comp];
            match rows {
                Some(rows) => {
                    indexer_score_row(&iq, &iw, rows, comp_dim, neh, n_comp, n_vis, &mut score)
                }
                None => indexer_score_row_packed(
                    &iq, &iw, state, rd, ieh, n_rot, n_comp, n_vis, &mut score,
                ),
            }

            if pick_blk {
                let sel = select_cand_blocks(
                    &score,
                    n_comp,
                    bs,
                    n_vis,
                    cfg.cand_pin_value,
                    cfg.cand_topk_blocks,
                );
                state.push_cand_row(&sel);
            } else if use_blk {
                let row_ids = state.cand_row(pos as usize).unwrap();
                apply_cand_mask(&mut score, bs, row_ids);
            }

            let ids = top_k_indices(&score, k_sel);
            state.push_topk_row(il, &ids);
        }
    });

    // ---- attention: window ∪ comp rows, ONE query (dense :1077-1166; host) ----
    // N3-3 Step 2: prefetch this query's top-k cold comp rows ahead of
    // the attention read (same schedule as build_attention41_step).
    if ratio != 0 && n_comp > 0 {
        if let Some(ids) = state.topk_row(topk_src as usize, pos as usize) {
            let ids = ids.to_vec();
            state.queue_prefetch(rd, &ids);
        }
        state.drain_prefetch();
    }
    let mut attn = vec![0.0f32; cfg.n_head * neh];
    let attn_t0 = std::time::Instant::now();
    crate::gpu::time_phase(
        crate::gpu::PHASE_ATTN_GLUE,
        || -> Result<(), AttentionError> {
            let (kr_hits, kr_misses);
            {
                let packed = state.kv_dtype() != KvDtype::Fp16;
                let wk_rows = if packed {
                    None
                } else {
                    let wk_rows = state.window_k(il).unwrap(); // includes the row pushed above
                    assert_eq!(
                        wk_rows.len(),
                        (pos as usize + 1) * neh,
                        "streaming window K row count at attention"
                    );
                    Some(wk_rows)
                };
                let use_comp = ratio != 0 && n_comp > 0;
                let comp = if packed || !use_comp {
                    None
                } else {
                    Some(state.comp_rows(rd).unwrap())
                };
                let top_ids: &[u32] = if use_comp {
                    state
                        .topk_row(topk_src as usize, pos as usize)
                        .ok_or_else(|| {
                            AttentionError::State(format!(
                        "layer {il}: streaming top-k row {pos} missing at source {topk_src} \
                         (layer order violated)"
                    ))
                        })?
                } else {
                    &[]
                };

                let n_win = pos as usize + 1;
                let n_keys = n_win + if use_comp { n_comp } else { 0 };
                let mut mask_row = vec![0.0f32; n_keys];
                let posv: Vec<i32> = (0..=pos).collect();
                window_mask_row(&posv, pos as usize, cfg.n_swa, &mut mask_row[..n_win]);
                if use_comp {
                    let n_vis = ((pos as usize) + 1) / r;
                    let mut sel_flag = vec![false; n_comp];
                    for &id in top_ids {
                        let j = id as usize;
                        if j < n_comp {
                            sel_flag[j] = true;
                        }
                    }
                    for (j, m) in mask_row[n_win..].iter_mut().enumerate() {
                        *m = if sel_flag[j] && j < n_vis {
                            0.0
                        } else {
                            f32::NEG_INFINITY
                        };
                    }
                }
                // N3-3 Step 2: key-read hit/miss accounting (once per query;
                // accumulated after the attention block, wk/comp borrow state).
                (kr_hits, kr_misses) =
                    state.key_read_counts(il, rd, n_win, if use_comp { n_comp } else { 0 });
                if packed {
                    let key = |u: usize| -> &[u8] {
                        if u < n_win {
                            state.window_packed_row(il, u)
                        } else if let Some(seg) = state.comp_staged_segment(rd, u - n_win, 0) {
                            seg
                        } else {
                            state.comp_packed_segment(rd, u - n_win, 0)
                        }
                    };
                    let resident = |u: usize| state.resident_window_row(il, u);
                    // Heads are independent (disjoint `attn` chunks,
                    // shared read-only q/key/mask) — parallelize over
                    // the 64 heads on the persistent rayon pool.
                    use rayon::prelude::*;
                    attn.par_chunks_mut(neh).enumerate().for_each(|(h, out)| {
                        #[allow(clippy::needless_borrows_for_generic_args)]
                        attend_head_packed(
                            &q[h * neh..(h + 1) * neh],
                            n_keys,
                            &key,
                            &resident,
                            neh,
                            n_rot,
                            state.kv_dtype(),
                            cfg.kq_scale,
                            &mask_row,
                            w.sinks[h],
                            out,
                        );
                    });
                } else {
                    let wk_rows = wk_rows.unwrap();
                    let comp = comp.unwrap_or(&[]);
                    let key = |u: usize| -> &[f32] {
                        if u < n_win {
                            &wk_rows[u * neh..(u + 1) * neh]
                        } else {
                            let j = u - n_win;
                            &comp[j * comp_dim..j * comp_dim + neh]
                        }
                    };
                    use rayon::prelude::*;
                    attn.par_chunks_mut(neh).enumerate().for_each(|(h, out)| {
                        #[allow(clippy::needless_borrows_for_generic_args)]
                        attend_head(
                            &q[h * neh..(h + 1) * neh],
                            n_keys,
                            &key,
                            cfg.kq_scale,
                            &mask_row,
                            w.sinks[h],
                            out,
                        );
                    });
                }
                state.add_key_counts(kr_hits, kr_misses);
            }
            Ok(())
        },
    )?;
    state.note_attn(attn_t0.elapsed().as_nanos() as u64, 1);

    // ---- inverse rope (:1168-1181; host) ----
    crate::gpu::time_phase(crate::gpu::PHASE_ATTN_GLUE, || {
        for h in 0..cfg.n_head {
            rope_apply_back(&mut attn[h * neh..(h + 1) * neh], q_off, n_rot, &cache);
        }
    });

    // ---- Sub-block B: wo_a groups + wo_b, the wo_a outputs staying in the
    // device region (no host round-trip) (:1183-1210) ----
    let group_dim = hpg * neh;
    let mut x_all = vec![0.0f32; cfg.n_head * neh];
    crate::gpu::time_phase(crate::gpu::PHASE_ATTN_GLUE, || {
        for g in 0..cfg.o_groups {
            for hh in 0..hpg {
                let src = (g * hpg + hh) * neh;
                let dst = g * group_dim + hh * neh;
                x_all[dst..dst + neh].copy_from_slice(&attn[src..src + neh]);
            }
        }
    });
    {
        let wo_a = require_dev(&w.wo_a, il, "attn_output_a")?;
        let wo_b = require_dev(&w.wo_b, il, "attn_output_b")?;
        let olr = cfg.o_lora_rank;
        let wo_a_slices: Vec<beast_ffi::cuda::DeviceTensor> = (0..cfg.o_groups)
            .map(|g| wo_a.slice(g * olr, olr))
            .collect::<Result<_, _>>()?;
        let items: Vec<Item> = (0..cfg.o_groups)
            .map(|g| Item {
                w: &wo_a_slices[g],
                x: &x_all[g * group_dim..(g + 1) * group_dim],
            })
            .collect();
        let olr_total = cfg.o_groups * olr;
        let mut oa2d = vec![0.0f32; olr_total];
        // fetch delivers every pending item in FIFO order: the o_groups
        // wo_a outputs (discarded — they live only to feed wo_b) + out.
        let mut ys: Vec<&mut [f32]> = oa2d.chunks_mut(olr).collect();
        ys.push(out);
        crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || {
            with_dense_stream(|s| {
                for it in &items {
                    s.enqueue(it)?;
                }
                // wo_b reads the wo_a outputs still in the region (device span)
                s.enqueue_dev(wo_b, 0, olr_total)?;
                s.fetch(&mut ys)
            })
        })?;
    }

    Ok(if absorbed_hc { Some(hc_row) } else { None })
} // ======================================================================
  // Tests — synthetic data only (no model files). Every math path above has
  // a hand-computed cross-check against the cited C++ semantics.
  // ======================================================================
#[cfg(test)]
#[allow(clippy::needless_range_loop, clippy::chunks_exact_to_as_chunks)] // naive reference matmul/attention loops use natural 2-D index math
mod tests {
    use super::*;

    // ---- helpers ----

    /// Deterministic pseudo-random values in [-0.5, 0.5).
    fn lcg(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / 8_388_608.0) - 0.5
            })
            .collect()
    }

    /// F32 QuantMat from row-major (n_rows × n_cols) values.
    fn fm(rows: usize, cols: usize, vals: Vec<f32>) -> QuantMat {
        assert_eq!(vals.len(), rows * cols);
        let mut bytes = Vec::with_capacity(rows * cols * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        QuantMat {
            ty: QuantType::F32,
            bytes,
            n_rows: rows,
            n_cols: cols,
            dev: None,
        }
    }

    #[test]
    fn matmul_rows_batch_matches_per_token() {
        // wo_a geometry in the tiny config: 4 rows x 8 cols, 2 groups.
        let m = fm(4, 8, lcg(32, 77));
        let xs = lcg(3 * 8, 88);
        let mut ys_batch = vec![0.0f32; 3 * 2];
        m.matmul_rows_batch(&xs, &mut ys_batch, 3, 8, 0, 2).unwrap();
        for t in 0..3 {
            let mut y = vec![0.0f32; 2];
            m.matmul_rows(&xs[t * 8..(t + 1) * 8], &mut y, 0, 2)
                .unwrap();
            assert_eq!(
                &ys_batch[t * 2..(t + 1) * 2],
                &y[..],
                "batch token {t} != per-token"
            );
        }
        // Second group (row0 = 2).
        let mut ys_batch = vec![0.0f32; 3 * 2];
        m.matmul_rows_batch(&xs, &mut ys_batch, 3, 8, 2, 2).unwrap();
        for t in 0..3 {
            let mut y = vec![0.0f32; 2];
            m.matmul_rows(&xs[t * 8..(t + 1) * 8], &mut y, 2, 2)
                .unwrap();
            assert_eq!(&ys_batch[t * 2..(t + 1) * 2], &y[..]);
        }
    }

    /// Row `r` of an F32 QuantMat as owned f32 values (test-side only).
    fn row_of(m: &QuantMat, r: usize) -> Vec<f32> {
        assert_eq!(m.ty, QuantType::F32);
        let base = r * m.n_cols * 4;
        m.bytes[base..base + m.n_cols * 4]
            .chunks_exact(4)
            .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
            .collect()
    }

    /// y = w * x, out-of-place (test-side convenience).
    fn weighted(w: &[f32], x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        mul_weight_row(w, x, &mut out);
        out
    }

    /// Tiny 4-layer config (n_embd=8, 2 heads, head 8, rope 4, indexer 2×8).
    fn tiny_cfg() -> AttentionConfig {
        AttentionConfig {
            n_layer: 4,
            n_embd: 8,
            n_head: 2,
            n_embd_head: 8,
            n_rot: 4,
            q_lora_rank: 4,
            o_groups: 2,
            o_lora_rank: 2,
            n_swa: 2,
            norm_rms_eps: 1e-20,
            indexer_n_head: 2,
            indexer_head_size: 8,
            indexer_top_k: 2,
            cand_src: 2,
            cand_block_size: 2,
            cand_topk_blocks: 2,
            rope_plain: RopeRegime::plain(10000.0),
            rope_compressed: RopeRegime::compressed(160000.0, 16.0, 32.0, 1.0, 65536),
            kq_scale: 1.0 / (8.0f32).sqrt(),
            iw_scale: 1.0 / ((8 * 2) as f32).sqrt(),
            cand_pin_value: 1e30,
        }
    }

    /// Tiny routing: layers 0-1 window-only, 2-3 CSA sources (ratio 2).
    fn tiny_routing() -> Routing {
        Routing::derive(4, &[0, 0, 2, 2], &[2], &[2], 2, 2, 2).unwrap()
    }

    fn tiny_state(nt: usize) -> Dsv4State {
        Dsv4State::new(4, 8, 16, nt)
    }

    /// Full weight bundle for a tiny source layer (comp + indexer present).
    fn tiny_weights_source(seed: u32) -> AttnWeights {
        AttnWeights {
            wq_a: fm(4, 8, lcg(32, seed + 1)),
            q_a_norm: lcg(4, seed + 2),
            wq_b: fm(16, 4, lcg(64, seed + 3)),
            wkv: fm(8, 8, lcg(64, seed + 4)),
            kv_norm: lcg(8, seed + 5),
            sinks: vec![0.0, 0.25],
            wo_a: fm(4, 8, lcg(32, seed + 6)),
            wo_b: fm(8, 4, lcg(32, seed + 7)),
            comp_wkv: Some(fm(8, 8, lcg(64, seed + 8))),
            comp_wgate: Some(fm(8, 8, lcg(64, seed + 9))),
            comp_norm: Some(lcg(8, seed + 10)),
            idx_k: Some(fm(8, 8, lcg(64, seed + 11))),
            idx_k_norm: Some(lcg(8, seed + 12)),
            idx_qb: Some(fm(16, 4, lcg(64, seed + 13))),
            idx_proj: Some(fm(2, 8, lcg(16, seed + 14))),
        }
    }

    /// Window-only weight bundle (no comp/indexer).
    fn tiny_weights_plain(seed: u32) -> AttnWeights {
        let mut w = tiny_weights_source(seed);
        w.comp_wkv = None;
        w.comp_wgate = None;
        w.comp_norm = None;
        w.idx_k = None;
        w.idx_k_norm = None;
        w.idx_qb = None;
        w.idx_proj = None;
        w
    }

    // ---- 1. routing tables vs ENGINE-DESIGN.md §2 ----

    #[test]
    fn routing_matches_design_doc_table() {
        // Real model metadata (deepseek41-tensors.json): 43 ratio entries,
        // 40 used: L0-1 = 0, L2-19 = 2, L20-39 = 1.
        let mut ratios = vec![0u32, 0];
        ratios.extend(std::iter::repeat_n(2, 18)); // L2..19
        ratios.extend(std::iter::repeat_n(1, 20)); // L20..39
        ratios.extend(std::iter::repeat_n(1, 3)); // unused tail to len 43
        assert_eq!(ratios.len(), 43);
        let r = Routing::derive(
            40,
            &ratios,
            &[2, 8, 14, 20],
            &[2, 8, 14, 20, 24, 28, 32, 36],
            20,
            2048,
            8,
        )
        .unwrap();

        // ENGINE-DESIGN.md §2 table, layer by layer
        let expect: &[(usize, i32, i32)] = &[
            (0, -1, -1),
            (1, -1, -1),
            (2, 2, 2),
            (7, 2, 2),
            (8, 8, 8),
            (13, 8, 8),
            (14, 14, 14),
            (19, 14, 14),
            (20, 20, 20),
            (23, 20, 20),
            (24, 20, 24),
            (27, 20, 24),
            (28, 20, 28),
            (31, 20, 28),
            (32, 20, 32),
            (35, 20, 32),
            (36, 20, 36),
            (39, 20, 36),
        ];
        for &(il, kv, tk) in expect {
            assert_eq!(r.kv_src[il], kv, "kv_src[{il}]");
            assert_eq!(r.topk_src[il], tk, "topk_src[{il}]");
        }
        // full sweep (boundaries between the ranges above)
        for il in 0..40 {
            let (kv, tk) = match il {
                0..=1 => (-1, -1),
                2..=7 => (2, 2),
                8..=13 => (8, 8),
                14..=19 => (14, 14),
                20..=23 => (20, 20),
                24..=27 => (20, 24),
                28..=31 => (20, 28),
                32..=35 => (20, 32),
                _ => (20, 36),
            };
            assert_eq!((r.kv_src[il], r.topk_src[il]), (kv, tk), "layer {il}");
            let ratio = if il < 2 {
                0
            } else if il < 20 {
                2
            } else {
                1
            };
            assert_eq!(r.ratio[il], ratio);
        }
    }

    #[test]
    fn routing_validation_mirrors_cpp() {
        // source layer with ratio 0 (deepseek41.cpp:52-54)
        let e = Routing::derive(4, &[0, 0, 2, 2], &[0], &[2], -1, 0, 0);
        assert!(e.is_err());
        // out-of-range source (deepseek41.cpp:38-43)
        let e = Routing::derive(4, &[0, 0, 2, 2], &[9], &[2], -1, 0, 0);
        assert!(e.is_err());
        // ratio 3 without a matching source (deepseek41.cpp:60-63)
        let e = Routing::derive(2, &[2, 3], &[], &[2], -1, 0, 0);
        assert!(e.is_err());
        // ratio 2 with a kv source but no indexer source at/above it
        // (last_idx < last_kv, deepseek41.cpp:60-61)
        let e = Routing::derive(3, &[0, 2, 2], &[1], &[], -1, 0, 0);
        assert!(e.is_err());
        // cand source must be an indexer source (deepseek41.cpp:72-76)
        let e = Routing::derive(4, &[0, 0, 2, 2], &[2], &[2], 3, 2, 2);
        assert!(e.is_err());
        // cand consumers must share the source's ratio (deepseek41.cpp:77-81)
        let r = Routing::derive(5, &[0, 0, 2, 2, 1], &[2, 4], &[2, 4], 2, 2, 2);
        assert!(r.is_err());
        // valid variant passes
        let r = Routing::derive(5, &[0, 0, 2, 2, 2], &[2, 4], &[2, 4], 2, 2, 2);
        assert!(r.is_ok());
        // cand block size / top-k must be > 0
        let e = Routing::derive(4, &[0, 0, 2, 2], &[2], &[2], 2, 0, 2);
        assert!(e.is_err());
    }

    // ---- 2. F16 rounding (guardrail #1) ----

    #[test]
    fn f16_round_is_the_ctk_round_trip() {
        assert_eq!(f16_round(1.0), 1.0);
        // not fp16-representable: rounds
        let v = 1.0f32 + 1e-3;
        assert_ne!(f16_round(v), v);
        assert_eq!(f16_round(v), fp16_to_f32(f32_to_fp16(v)));
        // idempotent (store-once semantics == round-before-every-read)
        assert_eq!(f16_round(f16_round(v)), f16_round(v));
    }

    // ---- 3. window mask (causal + SWA) ----

    #[test]
    fn window_mask_causal_and_swa() {
        let pos = [0i32, 1, 2, 3];
        let mut m = [0.0f32; 4];
        window_mask_row(&pos, 3, 2, &mut m);
        // t=3: u=0 (3-0=3 >= 2) and u=1 (2 >= 2) masked; u=2,3 visible
        assert_eq!(m, [f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0, 0.0]);
        window_mask_row(&pos, 1, 2, &mut m);
        // t=1: future keys masked, past within window visible
        assert_eq!(m, [0.0, 0.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
        window_mask_row(&pos, 0, 128, &mut m);
        assert_eq!(
            m,
            [0.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY]
        );
    }

    // ---- 4. compressor pooling ----

    #[test]
    fn pool_ratio1_is_identity() {
        // ratio 1: score 0-fill (:635) → softmax [1.0] → comp = the row itself
        let s_kv = [9.0f32, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0];
        let s_sc = [100.0f32, -100.0, 42.0, 0.0, -7.0, 7.0, 0.0, 0.0];
        let mut out = [0.0f32; 4];
        // stride 4, tok0 = 1 → pools row [5, 4, 3, 2]
        pool_group(&s_kv, &s_sc, 4, 1, 1, &mut out);
        assert_eq!(out, [5.0, 4.0, 3.0, 2.0]);
    }

    #[test]
    fn pool_ratio2_per_channel_softmax_mix() {
        // 2 rows × 2 channels; row scores [0, ln 3] per row → p = [0.25, 0.75]
        // (row-major [row][channel] layout)
        let ln3 = (3.0f32).ln();
        let s_kv = [10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];
        let s_sc = [0.0f32, 0.0, ln3, ln3, 0.0, 0.0];
        let mut out = [0.0f32; 2];
        pool_group(&s_kv, &s_sc, 2, 0, 2, &mut out);
        // c0: 0.25*10 + 0.75*30 = 25; c1: 0.25*20 + 0.75*40 = 35
        assert!((out[0] - 25.0).abs() < 1e-4, "{}", out[0]);
        assert!((out[1] - 35.0).abs() < 1e-4, "{}", out[1]);
        // tok0 offset: reads rows [1, 3) at stride 2 → scores [ln3, 0] →
        // p = [0.75, 0.25]; c0: 0.75*30 + 0.25*50 = 35; c1: 0.75*40 + 0.25*60
        let mut out2 = [0.0f32; 2];
        pool_group(&s_kv, &s_sc, 2, 1, 2, &mut out2);
        assert!((out2[0] - 35.0).abs() < 1e-4, "{}", out2[0]);
        assert!((out2[1] - (0.75 * 40.0 + 0.25 * 60.0)).abs() < 1e-4);
    }

    // ---- 5. indexer score row ----

    #[test]
    fn indexer_scores_relu_weighted_plus_visibility() {
        // ieh = 2, neh prefix skipped, nih = 2
        let neh = 4;
        let ieh = 2;
        let comp_dim = neh + ieh;
        let iq = [1.0f32, 2.0, 0.0, -1.0]; // h0 = [1,2], h1 = [0,-1]
        let iw = [0.5f32, 2.0];
        // rows: [garbage×4 | ik]
        let rows = [
            7.0f32, 7.0, 7.0, 7.0, 1.0, 1.0, // row0 ik = [1,1]
            8.0, 8.0, 8.0, 8.0, -1.0, -1.0, // row1 ik = [-1,-1]
            9.0, 9.0, 9.0, 9.0, 5.0, 5.0, // row2 (invisible here)
        ];
        let mut out = [0.0f32; 3];
        indexer_score_row(&iq, &iw, &rows, comp_dim, neh, 3, 2, &mut out);
        // row0: relu(1*1+2*1)=3 ·0.5 = 1.5; relu(0-1)=0 → 1.5
        assert!((out[0] - 1.5).abs() < 1e-6, "{}", out[0]);
        // row1: relu(-3)=0; relu(0*(-1)+(-1)(-1))=1 ·2 = 2.0
        assert!((out[1] - 2.0).abs() < 1e-6, "{}", out[1]);
        // row2 invisible (n_vis = 2): -inf regardless of score
        assert_eq!(out[2], f32::NEG_INFINITY);
    }

    // ---- 6. level-1 candidate blocks ----

    #[test]
    fn cand_blocks_pad_pool_pin_topk() {
        // n_comp = 5, bs = 2 → n_blk = 3 (last block padded with -inf)
        let score = [1.0f32, 2.0, 3.0, 4.0, 9.0];
        // block maxes: [2, 4, 9]; n_vis = 3 → pin block (3-1)/2 = 1 → 4 + 1e30
        let sel = select_cand_blocks(&score, 5, 2, 3, 1e30, 2);
        // top-2 of [2, 1e30+4, 9] → blocks 1, 2
        assert_eq!(sel, vec![1, 2]);
        // topk_blocks >= n_blk keeps everything, pin first
        let sel = select_cand_blocks(&score, 5, 2, 3, 1e30, 8);
        assert_eq!(sel, vec![1, 2, 0]);
        // no visible rows: no pin; padded -inf blocks still selectable (order)
        let sel = select_cand_blocks(&score, 5, 2, 0, 1e30, 8);
        assert_eq!(sel, vec![2, 1, 0]);
        // all-invisible score row: every block -inf; the finite pin on a -inf
        // block stays -inf (deepseek41.cpp:331 comment) → plain index order
        let score_neg = [f32::NEG_INFINITY; 5];
        let sel = select_cand_blocks(&score_neg, 5, 2, 3, 1e30, 2);
        assert_eq!(sel, vec![0, 1]);
    }

    #[test]
    fn cand_mask_keeps_only_selected_blocks() {
        let mut score = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        apply_cand_mask(&mut score, 2, &[1]); // block 1 = rows 2,3
        assert_eq!(
            score,
            [
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                3.0,
                4.0,
                f32::NEG_INFINITY
            ]
        );
    }

    // ---- 7. attention head: sinks are denominator-only ----

    #[test]
    fn attend_head_sink_eats_denominator_mass() {
        // qh = [1, 0]; keys k0 = [1, 0], k1 = [0, 1]; scale 1; sink 0
        let qh = [1.0f32, 0.0];
        let keys = [1.0f32, 0.0, 0.0, 1.0];
        let mask = [0.0f32, 0.0];
        let mut out = [0.0f32; 2];
        attend_head(
            &qh,
            2,
            |u| &keys[u * 2..u * 2 + 2],
            1.0,
            &mask,
            0.0,
            &mut out,
        );
        // x = [1, 0]; M = max(1, sink 0) = 1; y = [1, e^-1];
        // S = y0 + y1 + exp(sink - M) = 1 + e^-1 + e^-1
        let e = (-1.0f32).exp();
        let denom = 1.0 + e + e;
        assert!((out[0] - 1.0 / denom).abs() < 1e-6, "{}", out[0]);
        assert!((out[1] - e / denom).abs() < 1e-6, "{}", out[1]);
        // numerator mass < 1: the sink took some
        assert!(out[0] + out[1] < 1.0);
        // fully masked row → zero output (sink alone in denominator)
        let mask2 = [f32::NEG_INFINITY, f32::NEG_INFINITY];
        let mut out2 = [7.0f32; 2];
        attend_head(
            &qh,
            2,
            |u| &keys[u * 2..u * 2 + 2],
            1.0,
            &mask2,
            0.0,
            &mut out2,
        );
        assert_eq!(out2, [0.0, 0.0]);
    }

    // ---- 9. N2-1: incremental step == dense last position, BITWISE ----

    #[test]
    fn wo_a_batch_gather_matches_per_token() {
        // Simulate the wo_a gather+batch+scatter for tiny geometry:
        // n_head=2, neh=8, o_groups=2, hpg=1, o_lora_rank=2.
        let attn: Vec<f32> = lcg(3 * 2 * 8, 55);
        let m = fm(4, 8, lcg(32, 66));
        let nt = 3usize;
        let (hpg, neh, olr) = (1usize, 8usize, 2usize);
        let group_dim = hpg * neh;
        // Reference: per-token, per-group.
        let mut ref_oa = vec![0.0f32; nt * 2 * olr];
        for t in 0..nt {
            for g in 0..2usize {
                let mut x_g = vec![0.0f32; group_dim];
                for hh in 0..hpg {
                    let src = (g * hpg + hh) * neh;
                    x_g[hh * neh..(hh + 1) * neh]
                        .copy_from_slice(&attn[t * 2 * neh + src..t * 2 * neh + src + neh]);
                }
                m.matmul_rows(
                    &x_g,
                    &mut ref_oa[t * 2 * olr + g * olr..t * 2 * olr + (g + 1) * olr],
                    g * olr,
                    olr,
                )
                .unwrap();
            }
        }
        // Batched gather+batch+scatter (mirror of build_attention41).
        let mut x_all = vec![0.0f32; nt * 2 * group_dim];
        let mut oa_all = vec![0.0f32; nt * 2 * olr];
        for t in 0..nt {
            for g in 0..2usize {
                for hh in 0..hpg {
                    let src = (g * hpg + hh) * neh;
                    x_all[t * 2 * group_dim + g * group_dim + hh * neh
                        ..t * 2 * group_dim + g * group_dim + (hh + 1) * neh]
                        .copy_from_slice(&attn[t * 2 * neh + src..t * 2 * neh + src + neh]);
                }
            }
        }
        for g in 0..2usize {
            let mut x_g_all = vec![0.0f32; nt * group_dim];
            for t in 0..nt {
                x_g_all[t * group_dim..(t + 1) * group_dim].copy_from_slice(
                    &x_all[t * 2 * group_dim + g * group_dim
                        ..t * 2 * group_dim + (g + 1) * group_dim],
                );
            }
            let mut oa_g = vec![0.0f32; nt * olr];
            m.matmul_rows_batch(&x_g_all, &mut oa_g, nt, group_dim, g * olr, olr)
                .unwrap();
            for t in 0..nt {
                oa_all[t * 2 * olr + g * olr..t * 2 * olr + (g + 1) * olr]
                    .copy_from_slice(&oa_g[t * olr..(t + 1) * olr]);
            }
        }
        assert_eq!(oa_all, ref_oa);
    }

    #[test]
    fn incremental_steps_match_dense_bitwise() {
        // tiny_cfg: n_swa = 2 (SWA mask exercised), ratios [0,0,2,2], source
        // 2 (kv+indexer+cand). Prefill 3 tokens (ODD → an incomplete ratio-2
        // group at the prefill boundary), then steps 3, 4, 5: step 3 hits a
        // ratio boundary and pools group [2,3] ACROSS the prefill/step split
        // (token 2's raw s_kv row comes from the prefill scratch capture);
        // step 4 is not a boundary; step 5 pools [4,5] within the steps.
        let cfg = tiny_cfg();
        let routing = tiny_routing();
        let nt_pre = 3;
        let nt_full = 6;
        let cur_full: Vec<f32> = lcg(cfg.n_embd * nt_full, 4242);
        let w0 = tiny_weights_plain(100);
        let w1 = tiny_weights_plain(110);
        let w2 = tiny_weights_source(200);
        let w3 = tiny_weights_source(300);
        let layers = [(0usize, &w0), (1, &w1), (2, &w2), (3, &w3)];

        // ---- dense: full 6-token run per layer (the reference) ----
        let mut dense_state = tiny_state(nt_full);
        let mut dense_out: Vec<Vec<f32>> = Vec::new();
        {
            let pos: Vec<i32> = (0..nt_full as i32).collect();
            for (il, w) in &layers {
                let mut out = vec![0.0f32; cfg.n_embd * nt_full];
                build_attention41(
                    &cfg,
                    &routing,
                    *il,
                    &cur_full,
                    &pos,
                    w,
                    &mut dense_state,
                    &mut out,
                )
                .expect("dense");
                dense_out.push(out);
            }
        }

        // ---- incremental: dense prefill (3) + append-only steps ----
        let mut incr_state = tiny_state(nt_pre);
        {
            let pos: Vec<i32> = (0..nt_pre as i32).collect();
            for (il, w) in &layers {
                let mut out = vec![0.0f32; cfg.n_embd * nt_pre];
                build_attention41(
                    &cfg,
                    &routing,
                    *il,
                    &cur_full[..cfg.n_embd * nt_pre],
                    &pos,
                    w,
                    &mut incr_state,
                    &mut out,
                )
                .expect("prefill");
            }
        }
        // the prefill must have captured the raw compressor scratch so the
        // first step can pool the incomplete trailing group
        assert!(incr_state.comp_scratch_rows(2).is_some());

        for p in nt_pre..nt_full {
            for (il, w) in &layers {
                let mut out = vec![0.0f32; cfg.n_embd];
                build_attention41_step(
                    &cfg,
                    &routing,
                    *il,
                    &cur_full[p * cfg.n_embd..(p + 1) * cfg.n_embd],
                    p as i32,
                    w,
                    &mut incr_state,
                    &mut out,
                )
                .unwrap_or_else(|e| panic!("step layer {il} pos {p}: {e}"));
                // BIT-EXACT vs the dense run's position-p row
                assert_eq!(
                    out,
                    dense_out[*il][p * cfg.n_embd..(p + 1) * cfg.n_embd],
                    "layer {il} pos {p}: incremental != dense (bitwise)"
                );
            }
            incr_state.commit_step();
        }

        // ---- state parity: window K + comp rows identical to dense ----
        for il in 0..cfg.n_layer {
            assert_eq!(
                incr_state.window_k(il).unwrap(),
                dense_state.window_k(il).unwrap(),
                "window_k layer {il}"
            );
        }
        assert_eq!(
            incr_state.comp_rows(2).unwrap(),
            dense_state.comp_rows(2).unwrap(),
            "comp rows source 2"
        );
        assert_eq!(incr_state.comp_n_rows(2), nt_full / 2);
    }

    #[test]
    fn incremental_step_rejects_out_of_order_pos() {
        let cfg = tiny_cfg();
        let routing = tiny_routing();
        let w = tiny_weights_plain(100);
        let mut state = tiny_state(3);
        let cur = lcg(8, 7);
        let mut out = vec![0.0f32; 8];
        // pos != state.n_tokens() fails loud (no silent corruption)
        let e = build_attention41_step(&cfg, &routing, 0, &cur, 5, &w, &mut state, &mut out)
            .unwrap_err();
        assert!(matches!(e, AttentionError::State(_)), "{e:?}");
        let e = build_attention41_step(&cfg, &routing, 0, &cur, -1, &w, &mut state, &mut out)
            .unwrap_err();
        assert!(matches!(e, AttentionError::State(_)), "{e:?}");
    }

    // ---- 8. integration: window K exact recompute (F16 + rope wiring) ----

    #[test]
    fn layer0_window_k_matches_hand_recompute() {
        let cfg = tiny_cfg();
        let routing = tiny_routing();
        let nt = 4;
        let cur = lcg(nt * 8, 77);
        let pos: Vec<i32> = (0..nt as i32).collect();
        let w = tiny_weights_plain(100);
        let mut state = tiny_state(nt);
        let mut out = vec![0.0f32; nt * 8];
        build_attention41(&cfg, &routing, 0, &cur, &pos, &w, &mut state, &mut out)
            .expect("layer 0 ok");

        // hand recompute: kv = wkv·x → rmsnorm → ×kv_norm → rope@offset4 → f16
        let wkv = w.wkv.clone();
        let regime = cfg.regime(0);
        let mut rounded_any = false;
        for t in 0..nt {
            let x = &cur[t * 8..(t + 1) * 8];
            let mut a = [0.0f32; 8];
            for r in 0..8 {
                let wr = row_of(&wkv, r);
                let mut s = 0.0f32;
                for (wv, &xv) in wr.iter().zip(x.iter()) {
                    s += wv * xv;
                }
                a[r] = s;
            }
            let mut nrm = [0.0f32; 8];
            rms_norm_row(&a, cfg.norm_rms_eps, &mut nrm);
            let mut nrm = weighted(&w.kv_norm, &nrm);
            let cache = regime.cache(t as i32, 4);
            rope_apply(&mut nrm, 4, 4, &cache);
            let stored = &state.window_k(0).unwrap()[t * 8..(t + 1) * 8];
            for (s, &v) in stored.iter().zip(nrm.iter()) {
                let expect = f16_round(v);
                assert!((s - expect).abs() < 1e-7, "t{t}: {s} vs {expect}");
                if *s != v {
                    rounded_any = true;
                }
            }
        }
        assert!(rounded_any, "F16 rounding must actually change values");
        assert!(out.iter().all(|v| v.is_finite()), "layer 0 output finite");
    }

    // ---- 9. integration: source layer builds comp rows + top-k + cand ----

    #[test]
    fn source_layer_comp_rows_topk_cand() {
        let cfg = tiny_cfg();
        let routing = tiny_routing();
        let nt = 4;
        let cur = lcg(nt * 8, 200);
        let pos: Vec<i32> = (0..nt as i32).collect();
        let w = tiny_weights_source(300);
        let mut state = tiny_state(nt);
        let mut out = vec![0.0f32; nt * 8];
        // layer 2: ratio 2, kv_src = topk_src = cand_src = 2
        build_attention41(&cfg, &routing, 2, &cur, &pos, &w, &mut state, &mut out)
            .expect("layer 2 ok");

        // comp rows: 4 tokens / ratio 2 → 2 completed groups
        assert_eq!(state.comp_n_rows(2), 2);
        // top-k: k = min(n_comp=2, indexer_top_k=2) = 2
        assert_eq!(state.topk_k(2), 2);
        let ids = state.topk(2).unwrap();
        for t in 0..nt {
            for &id in &ids[t * 2..(t + 1) * 2] {
                assert!((id as usize) < 2, "id {id} < n_comp");
            }
        }
        // cand blocks: n_blk = ceil(2/2) = 1 → k = min(2, 1) = 1 per token
        assert_eq!(state.cand_k(), 1);
        assert_eq!(state.cand_sel().unwrap(), &[0, 0, 0, 0]); // [nt][k=1]
        assert!(out.iter().all(|v| v.is_finite()), "layer 2 output finite");

        // hand-recompute comp row 0 (group = tokens 0,1; write_pos = 0 →
        // rope identity at pos 0)
        let x0 = &cur[0..8];
        let x1 = &cur[8..16];
        let dot = |m: &QuantMat, r: usize, x: &[f32]| -> f32 {
            let wr = row_of(m, r);
            let mut s = 0.0f32;
            for (wv, &xv) in wr.iter().zip(x.iter()) {
                s += wv * xv;
            }
            s
        };
        let ckv = w.comp_wkv.as_ref().unwrap().clone();
        let cgate = w.comp_wgate.as_ref().unwrap().clone();
        let mut v = [[0.0f32; 8]; 2];
        let mut s = [[0.0f32; 8]; 2];
        for c in 0..8 {
            v[0][c] = dot(&ckv, c, x0);
            v[1][c] = dot(&ckv, c, x1);
            s[0][c] = dot(&cgate, c, x0);
            s[1][c] = dot(&cgate, c, x1);
        }
        // per-channel softmax over the 2 rows, weighted sum
        let mut pooled = [0.0f32; 8];
        for c in 0..8 {
            let m = s[0][c].max(s[1][c]);
            let e0 = (s[0][c] - m).exp();
            let e1 = (s[1][c] - m).exp();
            let p0 = e0 / (e0 + e1);
            let p1 = e1 / (e0 + e1);
            pooled[c] = v[0][c] * p0 + v[1][c] * p1;
        }
        // rmsnorm × comp_norm
        let mut latent = [0.0f32; 8];
        rms_norm_row(&pooled, cfg.norm_rms_eps, &mut latent);
        let latent = weighted(w.comp_norm.as_ref().unwrap(), &latent);
        // index key: idx_k·latent → rmsnorm × k_norm (pos 0 → identity rope)
        let ikw = w.idx_k.as_ref().unwrap().clone();
        let mut ikr = [0.0f32; 8];
        for c in 0..8 {
            ikr[c] = dot(&ikw, c, &latent);
        }
        let mut ikn = [0.0f32; 8];
        rms_norm_row(&ikr, cfg.norm_rms_eps, &mut ikn);
        let ikn = weighted(w.idx_k_norm.as_ref().unwrap(), &ikn);
        // stored row (F16-rounded): [latent | ik]
        let stored = &state.comp_rows(2).unwrap()[0..16];
        for c in 0..8 {
            assert!(
                (stored[c] - f16_round(latent[c])).abs() < 1e-6,
                "latent[{c}]: {} vs {}",
                stored[c],
                latent[c]
            );
            assert!((stored[8 + c] - f16_round(ikn[c])).abs() < 1e-6, "ik[{c}]");
        }
    }

    // ---- 10. integration: full chain hand math, token 1 (rope + derope
    //           at pos 1, window mask, sinks, wo groups) ----

    #[test]
    fn two_token_chain_hand_math_token1() {
        let cfg = tiny_cfg();
        let routing = tiny_routing();
        let nt = 2;
        let cur = lcg(nt * 8, 400);
        let pos = [0i32, 1];
        let w = tiny_weights_plain(500);
        let mut state = tiny_state(nt);
        let mut out = vec![0.0f32; nt * 8];
        build_attention41(&cfg, &routing, 0, &cur, &pos, &w, &mut state, &mut out)
            .expect("layer 0 ok");

        // --- plain-f32 reimplementation of the whole chain for token 1 ---
        let dot = |m: &QuantMat, r: usize, x: &[f32]| -> f32 {
            let wr = row_of(m, r);
            let mut s = 0.0f32;
            for (wv, &xv) in wr.iter().zip(x.iter()) {
                s += wv * xv;
            }
            s
        };
        // classic rope at pos p, plain regime: theta_j = p · 10000^(-2j/n_rot),
        // mscale = 1, ext = 0 → pairs (4+2j, 5+2j) rotate by (cos, sin).
        let rope_row = |row: &mut [f32], p: i32| {
            for j in 0..2 {
                let theta = (p as f32) * 10000.0f32.powf(-2.0 * j as f32 / 4.0);
                let (c, s) = (theta.cos(), theta.sin());
                let x0 = row[4 + 2 * j];
                let x1 = row[5 + 2 * j];
                row[4 + 2 * j] = x0 * c - x1 * s;
                row[5 + 2 * j] = x0 * s + x1 * c;
            }
        };

        // window K for both tokens (F16-rounded)
        let mut wk = [[0.0f32; 8]; 2];
        for t in 0..2 {
            let x = &cur[t * 8..(t + 1) * 8];
            let mut a = [0.0f32; 8];
            for r in 0..8 {
                a[r] = dot(&w.wkv, r, x);
            }
            let mut nrm = [0.0f32; 8];
            rms_norm_row(&a, cfg.norm_rms_eps, &mut nrm);
            let mut nrm = weighted(&w.kv_norm, &nrm);
            rope_row(&mut nrm, t as i32);
            for c in 0..8 {
                wk[t][c] = f16_round(nrm[c]);
            }
        }

        // queries for both tokens (rope at own pos)
        let mut q = [[0.0f32; 16]; 2];
        for t in 0..2 {
            let x = &cur[t * 8..(t + 1) * 8];
            let mut aq = [0.0f32; 4];
            for r in 0..4 {
                aq[r] = dot(&w.wq_a, r, x);
            }
            let mut qr = [0.0f32; 4];
            rms_norm_row(&aq, cfg.norm_rms_eps, &mut qr);
            let qr = weighted(&w.q_a_norm, &qr);
            for r in 0..16 {
                q[t][r] = dot(&w.wq_b, r, &qr);
            }
            // rope per head (each head's 8-d column, window [4, 8))
            for h in 0..2 {
                rope_row(&mut q[t][h * 8..(h + 1) * 8], t as i32);
            }
        }

        // attention for token 1: keys = wk[0], wk[1] (both visible: causal +
        // window 2), per-head sinks
        let mut attn = [0.0f32; 16];
        for h in 0..2 {
            let qh = [
                q[1][h * 8],
                q[1][h * 8 + 1],
                q[1][h * 8 + 2],
                q[1][h * 8 + 3],
                q[1][h * 8 + 4],
                q[1][h * 8 + 5],
                q[1][h * 8 + 6],
                q[1][h * 8 + 7],
            ];
            let mut x = [0.0f32; 2];
            for u in 0..2 {
                let mut d = 0.0;
                for c in 0..8 {
                    d += qh[c] * wk[u][c];
                }
                x[u] = d;
            }
            // softmax with scale + sink (denominator only)
            for v in x.iter_mut() {
                *v *= cfg.kq_scale;
            }
            let sink = w.sinks[h];
            let m = x[0].max(x[1]).max(sink);
            let y0 = (x[0] - m).exp();
            let y1 = (x[1] - m).exp();
            let denom = y0 + y1 + (sink - m).exp();
            let p0 = y0 / denom;
            let p1 = y1 / denom;
            for c in 0..8 {
                attn[h * 8 + c] = p0 * wk[0][c] + p1 * wk[1][c];
            }
        }

        // inverse rope at pos 1 (sin negated)
        for j in 0..2 {
            let theta = 1.0f32 * 10000.0f32.powf(-2.0 * j as f32 / 4.0);
            let (c, s) = (theta.cos(), -theta.sin());
            for h in 0..2 {
                let x0 = attn[h * 8 + 4 + 2 * j];
                let x1 = attn[h * 8 + 5 + 2 * j];
                attn[h * 8 + 4 + 2 * j] = x0 * c - x1 * s;
                attn[h * 8 + 5 + 2 * j] = x0 * s + x1 * c;
            }
        }

        // wo: group g owns head g (hpg = 1, group_dim = 8); wo_a rows for
        // group g are [g*2, g*2+2) of the 4×8 view (n = r + o_lora_rank*g)
        let mut oa2d = [0.0f32; 4];
        for g in 0..2 {
            for rr in 0..2 {
                let wr = row_of(&w.wo_a, g * 2 + rr);
                let mut s = 0.0f32;
                for (wv, &xv) in wr.iter().zip(attn[g * 8..(g + 1) * 8].iter()) {
                    s += wv * xv;
                }
                oa2d[g * 2 + rr] = s;
            }
        }
        let mut expect = [0.0f32; 8];
        for r in 0..8 {
            let wr = row_of(&w.wo_b, r);
            let mut s = 0.0f32;
            for (wv, &ov) in wr.iter().zip(oa2d.iter()) {
                s += wv * ov;
            }
            expect[r] = s;
        }

        for r in 0..8 {
            assert!(
                (out[8 + r] - expect[r]).abs() < 1e-5,
                "token1 out[{r}]: {} vs {}",
                out[8 + r],
                expect[r]
            );
        }
    }

    // ---- 11. state/routing guard rails ----

    #[test]
    fn rejects_wrong_positions_and_lengths() {
        let cfg = tiny_cfg();
        let routing = tiny_routing();
        let w = tiny_weights_plain(600);
        let mut state = tiny_state(2);
        let cur = lcg(16, 1);
        let mut out = vec![0.0f32; 16];
        // non-contiguous / non-zero-based positions rejected
        let bad_pos = [1i32, 2];
        let e = build_attention41(&cfg, &routing, 0, &cur, &bad_pos, &w, &mut state, &mut out);
        assert!(matches!(e, Err(AttentionError::State(_))));
        // wrong token count for the state
        let e = build_attention41(
            &cfg,
            &routing,
            0,
            &cur,
            &[0, 1],
            &w,
            &mut tiny_state(3),
            &mut out,
        );
        assert!(matches!(e, Err(AttentionError::State(_))));
        // layer out of range
        let e = build_attention41(&cfg, &routing, 9, &cur, &[0, 1], &w, &mut state, &mut out);
        assert!(matches!(e, Err(AttentionError::Shape(_))));
    }

    #[test]
    fn missing_topk_source_state_errors() {
        // layer 3 (consumer of 2's rows) with EMPTY top-k state must fail
        // loudly, not silently attend window-only.
        let cfg = tiny_cfg();
        let routing = tiny_routing();
        let w = tiny_weights_source(700);
        let nt = 4;
        let cur = lcg(nt * 8, 2);
        let pos: Vec<i32> = (0..nt as i32).collect();
        let mut out = vec![0.0f32; nt * 8];
        // hand-place comp rows for source 2 but NO top-k (violates layer order)
        let mut state = tiny_state(nt);
        for g in 0..2 {
            let row = lcg(16, 800 + g as u32);
            state.set_comp_row(2, g, &row);
        }
        let e = build_attention41(&cfg, &routing, 3, &cur, &pos, &w, &mut state, &mut out);
        assert!(matches!(e, Err(AttentionError::State(_))), "{e:?}");
    }

    #[test]
    fn comp_attention_key_is_the_latent_half() {
        // Pin for deepseek41.cpp:900-901 + :667: the dense attention key of a
        // comp row is the LATENT half (ggml_view_4d offset 0, width
        // n_embd_head); the ik tail feeds only the indexer score. The tiny cfg
        // (ieh == neh == 8) cannot distinguish the halves — pin with ieh=16.
        let nt = 4;
        let cfg = AttentionConfig {
            indexer_head_size: 16,
            iw_scale: 1.0 / ((16 * 2) as f32).sqrt(),
            ..tiny_cfg()
        };
        let routing = tiny_routing();
        let mut w = tiny_weights_source(900);
        w.idx_k = Some(fm(16, 8, lcg(128, 911)));
        w.idx_k_norm = Some(lcg(16, 913));
        w.idx_qb = Some(fm(32, 4, lcg(128, 912)));

        let cur = lcg(nt * 8, 300);
        let pos: Vec<i32> = (0..nt as i32).collect();

        // pristine: source layer 2 builds comp rows + top-k, then consumer 3
        let mut state_a = Dsv4State::new(4, 8, 24, nt);
        let mut out = vec![0.0f32; nt * 8];
        build_attention41(&cfg, &routing, 2, &cur, &pos, &w, &mut state_a, &mut out).unwrap();
        assert_eq!(state_a.comp_n_rows(2), 2);
        let mut out_pristine = vec![0.0f32; nt * 8];
        build_attention41(
            &cfg,
            &routing,
            3,
            &cur,
            &pos,
            &w,
            &mut state_a,
            &mut out_pristine,
        )
        .unwrap();
        assert!(out_pristine.iter().all(|v| v.is_finite()));

        // mutate ONLY the ik tail (neh..comp_dim) of every comp row: layer 3
        // is not an indexer source (topk_src[3] = 2), so its attention must be
        // bit-identical — the tail is never read by the attention dot.
        let mut state_b = state_a.clone();
        for g in 0..2 {
            let mut row = state_b.comp_rows(2).unwrap()[g * 24..(g + 1) * 24].to_vec();
            for v in row.iter_mut().skip(8) {
                *v += 100.0;
            }
            state_b.set_comp_row(2, g, &row);
        }
        let mut out_b = vec![0.0f32; nt * 8];
        build_attention41(&cfg, &routing, 3, &cur, &pos, &w, &mut state_b, &mut out_b).unwrap();
        assert_eq!(out_pristine, out_b, "ik tail must not affect attention");

        // mutate ONLY the latent half: the output MUST change — the latent IS
        // the attention key (and value, K == V).
        let mut state_c = state_a.clone();
        for g in 0..2 {
            let mut row = state_c.comp_rows(2).unwrap()[g * 24..(g + 1) * 24].to_vec();
            for v in row.iter_mut().take(8) {
                *v += 1000.0;
            }
            state_c.set_comp_row(2, g, &row);
        }
        let mut out_c = vec![0.0f32; nt * 8];
        build_attention41(&cfg, &routing, 3, &cur, &pos, &w, &mut state_c, &mut out_c).unwrap();
        assert_ne!(out_pristine, out_c, "latent half must be the attention key");
    }

    // ---- N3-3 Step 3: real-prefill snapshot round-trip (nt=8) ----
    #[test]
    fn snapshot_roundtrip_after_real_prefill_all_dtypes() {
        let cfg = tiny_cfg();
        let routing = tiny_routing();
        let nt = 8usize;
        let cur = lcg(8 * nt, 1234);
        let pos: Vec<i32> = (0..nt as i32).collect();
        let tokens: Vec<u32> = (5..5 + nt as u32).collect();
        let weights = [
            tiny_weights_plain(100),
            tiny_weights_plain(200),
            tiny_weights_source(300),
            tiny_weights_plain(400),
        ];
        for dt in [KvDtype::Fp16, KvDtype::Fp8, KvDtype::Fp4] {
            let mut state = Dsv4State::with_dtype_window(4, 8, 16, nt, dt, 4, 1, 2);
            for (il, w) in weights.iter().enumerate() {
                let mut out = vec![0.0f32; 8 * nt];
                build_attention41(&cfg, &routing, il, &cur, &pos, w, &mut state, &mut out)
                    .unwrap_or_else(|e| panic!("prefill layer {il} {dt:?}: {e}"));
                assert!(out.iter().all(|v| v.is_finite()));
            }
            let dir = std::env::temp_dir().join(format!(
                "beast-snap-prefill-{}-{}",
                dt.name(),
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            let bin = crate::kv_snapshot::save(&state, &dir, &tokens, 0xBEEF).unwrap();
            assert!(bin.exists());
            let mut got = Dsv4State::with_dtype_window(4, 8, 16, nt, dt, 4, 1, 2);
            assert_eq!(
                crate::kv_snapshot::load(
                    &mut got,
                    &dir,
                    &tokens,
                    0xBEEF,
                    crate::kv_snapshot::ExpectedGeometry {
                        n_layer: 4,
                        window_k_dim: 8,
                        comp_row_dim: 16,
                        n_rot: 4,
                        n_sink: 1,
                        n_swa: 2,
                        dtype: dt,
                    }
                ),
                crate::kv_snapshot::LoadOutcome::Hit
            );
            assert_eq!(
                got.snapshot_fields(),
                state.snapshot_fields(),
                "{dt:?}: restored state differs from prefill state"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
