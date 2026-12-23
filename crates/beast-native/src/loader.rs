//! N1 model loader: tensor table (header-verified JSON contract) + GGUF shard
//! validation + deepseek41 hparams/tokenizer extraction + pread tensor reads.
//!
//! Design (ADR-0003 §2, owner N1 deliverable 2):
//! - The tensor table is `docs/native/deepseek41-tensors.json` (Gate-0
//!   header-only scan; 1043 tensors / 279.83 GiB; names, types, shapes,
//!   nbytes, shard, absolute offsets). The loader NEVER re-derives tensor
//!   locations from shard data — it validates the JSON against the live shard
//!   headers via `beast_check::gguf_manifest::scan_headers` (read-only) and
//!   fails closed on any mismatch.
//! - Hparams + tokenizer come from the REAL GGUF KV section of shard 1
//!   (`crate::gguf::read_meta`), with the same validation the frozen oracle's
//!   loader performs (deepseek41.cpp:23-128, deepseek4.cpp:12-72).
//! - Tensor bytes: plain pread per tensor (N1 correctness-first; Direct-I/O
//!   pinned rings are an N3 concern, ADR-0003).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::gguf::{read_meta, GgufError, GgufMeta};
use crate::quant::QuantType;

#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("gguf: {0}")]
    Gguf(#[from] GgufError),
    #[error("quant: {0}")]
    Quant(#[from] crate::quant::QuantError),
    #[error("matmul: {0}")]
    Matmul(#[from] crate::quant::MatmulError),
    #[error("table: {0}")]
    Table(String),
    #[error("validation: {0}")]
    Validation(String),
    #[error("tensor '{name}': quant type index {ty} not supported by beast-native N1")]
    UnsupportedQuant { name: String, ty: i64 },
}

/// One tensor from the header-verified JSON table.
#[derive(Debug, Clone, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF type index as a string in the JSON (scan artifact); parsed here.
    #[serde(rename = "type")]
    pub ty_str: String,
    pub shape: Vec<u64>,
    pub nbytes: u64,
    pub shard: String,
    pub offset: u64,
}

impl TensorInfo {
    pub fn quant(&self) -> Result<QuantType, LoadError> {
        let ty: i64 = self.ty_str.parse().map_err(|e| {
            LoadError::Table(format!(
                "tensor {}: bad type {:?}: {e}",
                self.name, self.ty_str
            ))
        })?;
        QuantType::from_gguf_index(ty).ok_or_else(|| LoadError::UnsupportedQuant {
            name: self.name.clone(),
            ty,
        })
    }
}

/// The full tensor table artifact.
#[derive(Debug, Clone, Deserialize)]
pub struct TensorTable {
    pub shards: Vec<String>,
    pub n_tensors: usize,
    pub total_tensor_bytes: u64,
    pub tensors: Vec<TensorInfo>,
}

impl TensorTable {
    pub fn load(path: &Path) -> Result<Self, LoadError> {
        let t: TensorTable = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        if t.tensors.len() != t.n_tensors {
            return Err(LoadError::Table(format!(
                "n_tensors {} != tensors.len() {}",
                t.n_tensors,
                t.tensors.len()
            )));
        }
        let sum: u64 = t.tensors.iter().map(|x| x.nbytes).sum();
        if sum != t.total_tensor_bytes {
            return Err(LoadError::Table(format!(
                "total_tensor_bytes {sum} != sum(nbytes) {sum}"
            )));
        }
        // every tensor's quant type must be one N1 supports
        for ti in &t.tensors {
            ti.quant()?;
        }
        Ok(t)
    }

    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Cross-check the JSON table against the LIVE shard headers using the
    /// frozen harness scanner (read-only; reads a few MB of headers, never
    /// tensor data). Fails closed on any name/nbytes mismatch.
    ///
    /// Scoped to the table's OWN shard list: the model dir may contain other
    /// GGUFs that are NOT part of this table (verified 2026-12-20: the
    /// `dspark-*` drafter file carries 78 extra tensors — a whole-directory
    /// scan finds 1121 vs the table's 1043).
    pub fn validate_against_shards(&self, model_dir: &Path) -> Result<(), LoadError> {
        let mut scanned_total = 0usize;
        for shard_name in &self.shards {
            let path = model_dir.join(shard_name);
            let scanned = beast_check::gguf_manifest::scan_headers(&path).map_err(LoadError::Io)?;
            scanned_total += scanned.len();
            let mine: Vec<&TensorInfo> = self
                .tensors
                .iter()
                .filter(|t| &t.shard == shard_name)
                .collect();
            if scanned.len() != mine.len() {
                return Err(LoadError::Validation(format!(
                    "shard {shard_name}: scan found {} tensors, table has {}",
                    scanned.len(),
                    mine.len()
                )));
            }
            for (s, t) in scanned.iter().zip(mine.iter()) {
                // name + nbytes + OFFSET must all match. The offset check was
                // added 2026-12-20 after the table generator double-counted the
                // data-section base (every offset high by a per-shard constant);
                // name+nbytes alone let it slip through to the engine smoke test.
                if s.name != t.name || s.nbytes != t.nbytes || s.offset != t.offset {
                    return Err(LoadError::Validation(format!(
                        "shard {shard_name} tensor mismatch: scan=({}, {}, {}) table=({}, {}, {}) [name, nbytes, offset]",
                        s.name, s.nbytes, s.offset, t.name, t.nbytes, t.offset
                    )));
                }
            }
        }
        if scanned_total != self.tensors.len() {
            return Err(LoadError::Validation(format!(
                "scanned total {scanned_total} != table {}",
                self.tensors.len()
            )));
        }
        Ok(())
    }
}

/// deepseek41 hyperparameters (the subset the engine needs), extracted from
/// shard-1 GGUF metadata with oracle-loader parity checks.
#[derive(Debug, Clone)]
pub struct Deepseek41Hparams {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_embd_out: usize, // hc_dim = hc_mult * n_embd
    pub ple_head_dim: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_embd_head: usize, // key_length == value_length == 512
    pub n_rot: usize,       // rope.dimension_count == 64
    pub q_lora_rank: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub n_swa: usize,
    pub norm_rms_eps: f32,
    pub context_length: usize,
    pub compress_ratios: Vec<u32>,
    pub compress_rope_freq_base: f32,
    pub kv_source_layers: Vec<u32>,
    pub indexer_source_layers: Vec<u32>,
    pub indexer_top_k: usize,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_cand_src: i32,
    pub indexer_cand_topk_blocks: usize,
    pub indexer_cand_block_size: usize,
    pub rope_freq_base: f32,
    pub rope_scaling_factor: f32,
    pub rope_orig_ctx: usize,
    pub rope_beta_fast: f32,
    pub rope_beta_slow: f32,
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_sinkhorn_iters: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub n_ff_exp: usize,
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32,
    pub expert_gating_func: i32,
    pub ple_layers: Vec<u32>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,
    pub ple_layer_multipliers: Vec<u64>,
    pub engram_pad_id: u32,
    pub engram_token_map: Vec<u32>,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
    // tokenizer inputs
    pub tok_model: String,
    pub tok_pre: String,
    pub tok_tokens: Vec<String>,
    pub tok_merges: Vec<String>,
    pub tok_scores: Vec<f64>,
    pub tok_token_types: Vec<u32>,
    pub bos_id: u32,
    pub eos_id: u32,
    pub padding_id: u32,
    pub add_bos: bool,
    pub add_eos: bool,
}

impl Deepseek41Hparams {
    /// Extract + validate from shard-1 metadata. Validation mirrors the frozen
    /// oracle loader (deepseek41.cpp:23-128 + deepseek4.cpp:12-72); every
    /// check that can throw there throws here.
    pub fn from_meta(meta: &GgufMeta) -> Result<Self, LoadError> {
        let n_layer = meta.require_u32("deepseek41.block_count")? as usize;
        let n_embd = meta.require_u32("deepseek41.embedding_length")? as usize;
        let n_embd_out = meta.require_u32("deepseek41.embedding_length_out")? as usize;
        let ple_head_dim =
            meta.require_u32("deepseek41.embedding_length_per_layer_input")? as usize;
        let n_head = meta.require_u32("deepseek41.attention.head_count")? as usize;
        let n_head_kv = meta.require_u32("deepseek41.attention.head_count_kv")? as usize;
        let n_embd_head = meta.require_u32("deepseek41.attention.key_length")? as usize;
        let value_len = meta.require_u32("deepseek41.attention.value_length")? as usize;
        if n_embd_head != value_len {
            return Err(LoadError::Validation(format!(
                "key_length {n_embd_head} != value_length {value_len} (K==V latent assumed)"
            )));
        }
        let n_rot = meta.require_u32("deepseek41.rope.dimension_count")? as usize;
        if n_rot > n_embd_head {
            return Err(LoadError::Validation("rope dim > head dim".into()));
        }
        let q_lora_rank = meta.require_u32("deepseek41.attention.q_lora_rank")? as usize;
        let o_groups = meta.require_u32("deepseek41.attention.output_group_count")? as usize;
        let o_lora_rank = meta.require_u32("deepseek41.attention.output_lora_rank")? as usize;
        let n_swa = meta.require_u32("deepseek41.attention.sliding_window")? as usize;
        let norm_rms_eps = meta.require_f64("deepseek41.attention.layer_norm_rms_epsilon")? as f32;
        let context_length = meta.require_u32("deepseek41.context_length")? as usize;

        let compress_ratios: Vec<u32> =
            meta.require_u32_arr("deepseek41.attention.compress_ratios")?;
        if compress_ratios.len() < n_layer {
            return Err(LoadError::Validation(format!(
                "compress_ratios len {} < block_count {n_layer}",
                compress_ratios.len()
            )));
        }
        let compress_rope_freq_base =
            meta.require_f64("deepseek41.attention.compress_rope_freq_base")? as f32;
        let kv_source_layers: Vec<u32> =
            meta.require_u32_arr("deepseek41.attention.kv_source_layers")?;
        let indexer_source_layers: Vec<u32> =
            meta.require_u32_arr("deepseek41.attention.indexer.source_layers")?;
        let indexer_top_k = meta.require_u32("deepseek41.attention.indexer.top_k")? as usize;
        if indexer_top_k == 0 {
            return Err(LoadError::Validation(
                "DeepSeek-V4.1 indexer top_k must be > 0".into(),
            ));
        }
        let indexer_n_head = meta.require_u32("deepseek41.attention.indexer.head_count")? as usize;
        let indexer_head_size =
            meta.require_u32("deepseek41.attention.indexer.key_length")? as usize;
        let indexer_cand_src = meta
            .opt_i64("deepseek41.attention.indexer.candidate_source_layer")
            .map(|v| v as i32)
            .unwrap_or(-1);
        let indexer_cand_topk_blocks = meta
            .opt_u32("deepseek41.attention.indexer.candidate_top_k_blocks")
            .unwrap_or(0) as usize;
        let indexer_cand_block_size = meta
            .opt_u32("deepseek41.attention.indexer.candidate_block_size")
            .unwrap_or(0) as usize;

        // kv/index source consistency (deepseek41.cpp:31-66)
        for &il in kv_source_layers.iter().chain(indexer_source_layers.iter()) {
            if il as usize >= n_layer {
                return Err(LoadError::Validation("source layer out of range".into()));
            }
        }
        let mut last_kv = -1i32;
        let mut last_idx = -1i32;
        for il in 0..n_layer {
            let ratio = compress_ratios[il];
            let is_kv = kv_source_layers.contains(&(il as u32));
            let is_idx = indexer_source_layers.contains(&(il as u32));
            if (is_kv || is_idx) && ratio == 0 {
                return Err(LoadError::Validation(format!(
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
                continue;
            }
            if ratio > 2
                || last_kv < 0
                || last_idx < last_kv
                || compress_ratios[last_kv as usize] != ratio
                || compress_ratios[last_idx as usize] != ratio
            {
                return Err(LoadError::Validation(format!(
                    "layer {il}: ratio {ratio} without a matching kv/index source"
                )));
            }
        }
        if indexer_cand_src >= 0
            && (indexer_cand_src as usize >= n_layer
                || indexer_cand_block_size == 0
                || indexer_cand_topk_blocks == 0)
        {
            return Err(LoadError::Validation("invalid candidate selection".into()));
        }

        let rope_freq_base = meta.opt_f64("deepseek41.rope.freq_base").unwrap_or(10000.0) as f32;
        let rope_scaling_factor = meta
            .opt_f64("deepseek41.rope.scaling.factor")
            .unwrap_or(1.0) as f32;
        let rope_orig_ctx = meta
            .opt_u32("deepseek41.rope.scaling.original_context_length")
            .unwrap_or(context_length as u32) as usize;
        let rope_beta_fast = meta
            .opt_f64("deepseek41.rope.scaling.yarn_beta_fast")
            .unwrap_or(32.0) as f32;
        let rope_beta_slow = meta
            .opt_f64("deepseek41.rope.scaling.yarn_beta_slow")
            .unwrap_or(1.0) as f32;

        let hc_mult = meta.require_u32("deepseek41.hyper_connection.count")? as usize;
        if hc_mult != 4 {
            return Err(LoadError::Validation(format!(
                "hyper_connection.count {hc_mult} != 4 (build_hc_mixes asserts hc==4)"
            )));
        }
        let hc_eps = meta.require_f64("deepseek41.hyper_connection.epsilon")? as f32;
        let hc_sinkhorn_iters =
            meta.require_u32("deepseek41.hyper_connection.sinkhorn_iterations")? as usize;

        let n_expert = meta.require_u32("deepseek41.expert_count")? as usize;
        let n_expert_used = meta.require_u32("deepseek41.expert_used_count")? as usize;
        let n_expert_shared = meta.require_u32("deepseek41.expert_shared_count")? as usize;
        let n_ff_exp = meta.require_u32("deepseek41.expert_feed_forward_length")? as usize;
        let expert_weights_norm = meta.require_bool("deepseek41.expert_weights_norm")?;
        let expert_weights_scale = meta.require_f64("deepseek41.expert_weights_scale")? as f32;
        let expert_gating_func = meta.require_i64("deepseek41.expert_gating_func")? as i32;
        // deepseek4.cpp:56-59: loader REQUIRES sqrt-softplus gating
        if expert_gating_func != 4 {
            return Err(LoadError::Validation(format!(
                "expert_gating_func {expert_gating_func} != 4 (SQRT_SOFTPLUS required)"
            )));
        }

        let ple_layers: Vec<u32> = meta.require_u32_arr("deepseek41.ple.layers")?;
        let ple_ngram_size = meta.require_u32("deepseek41.ple.ngram_size")? as usize;
        let ple_heads_per_ngram = meta.require_u32("deepseek41.ple.heads_per_ngram")? as usize;
        let ple_head_offsets: Vec<u32> = meta.require_u32_arr("deepseek41.ple.head_offsets")?;
        let ple_head_vocab_sizes: Vec<u32> =
            meta.require_u32_arr("deepseek41.ple.head_vocab_sizes")?;
        let ple_layer_multipliers: Vec<u64> = meta
            .require_arr("deepseek41.ple.layer_multipliers")?
            .iter()
            .map(|v| v.as_u64())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| LoadError::Validation("ple.layer_multipliers".into()))?;
        // ple consistency (deepseek41.cpp:100-123)
        let n_e = ple_layers.len();
        let n_cols = if ple_ngram_size >= 2 {
            (ple_ngram_size - 1) * ple_heads_per_ngram
        } else {
            0
        };
        if n_cols == 0
            || ple_head_dim == 0
            || ple_layer_multipliers.len() != n_e * ple_ngram_size
            || ple_head_vocab_sizes.len() != n_e * n_cols
            || ple_head_offsets.len() != n_e * n_cols
        {
            return Err(LoadError::Validation("ple metadata inconsistent".into()));
        }
        for e in 0..n_e {
            if ple_layers[e] as usize >= n_layer || (e > 0 && ple_layers[e] <= ple_layers[e - 1]) {
                return Err(LoadError::Validation("ple layers out of order".into()));
            }
        }
        for c in 0..n_e * n_cols {
            if ple_head_vocab_sizes[c] < 2
                || ple_head_offsets[c] as u64 + ple_head_vocab_sizes[c] as u64 > i32::MAX as u64
            {
                return Err(LoadError::Validation("ple head range out of bounds".into()));
            }
        }

        let engram_pad_id = meta.require_u32("deepseek41.engram.pad_token_id")?;
        let engram_token_map: Vec<u32> = meta.require_u32_arr("deepseek41.engram.token_map")?;
        if engram_pad_id as usize >= engram_token_map.len() {
            return Err(LoadError::Validation("engram pad id out of range".into()));
        }

        let swiglu_clamp_exp: Vec<f32> = meta
            .require_f64_arr("deepseek41.swiglu_clamp_exp")?
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let swiglu_clamp_shexp: Vec<f32> = meta
            .require_f64_arr("deepseek41.swiglu_clamp_shexp")?
            .into_iter()
            .map(|v| v as f32)
            .collect();
        if swiglu_clamp_exp.len() < n_layer || swiglu_clamp_shexp.len() < n_layer {
            return Err(LoadError::Validation("swiglu clamp arrays short".into()));
        }

        // tokenizer (llama-vocab.cpp:2877-2934 required/optional keys)
        let tok_model = meta.require_str("tokenizer.ggml.model")?;
        if tok_model != "gpt2" {
            return Err(LoadError::Validation(format!(
                "tokenizer model {tok_model} != gpt2 (N1 supports BPE only)"
            )));
        }
        let tok_pre = meta.opt_str("tokenizer.ggml.pre").unwrap_or_default();
        if tok_pre != "joyai-llm" {
            return Err(LoadError::Validation(format!(
                "tokenizer pre {tok_pre:?} != joyai-llm (N1 scope)"
            )));
        }
        let tok_tokens = meta.require_str_arr("tokenizer.ggml.tokens")?;
        let tok_merges = meta.require_str_arr("tokenizer.ggml.merges")?;
        let n_vocab = tok_tokens.len();
        if n_vocab != engram_token_map.len() {
            return Err(LoadError::Validation(format!(
                "vocab {n_vocab} != token_map {}",
                engram_token_map.len()
            )));
        }
        let tok_scores: Vec<f64> = meta
            .get("tokenizer.ggml.scores")
            .map(|v| {
                v.as_arr()
                    .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
                    .unwrap_or_default()
            })
            .unwrap_or_default();
        if !tok_scores.is_empty() && tok_scores.len() < n_vocab {
            return Err(LoadError::Validation("scores shorter than vocab".into()));
        }
        let tok_token_types: Vec<u32> = meta
            .get("tokenizer.ggml.token_type")
            .map(|v| {
                v.as_arr()
                    .map(|a| a.iter().filter_map(|x| x.as_u32()).collect())
                    .unwrap_or_default()
            })
            .unwrap_or_default();
        if !tok_token_types.is_empty() && tok_token_types.len() < n_vocab {
            return Err(LoadError::Validation(
                "token_type shorter than vocab".into(),
            ));
        }
        let bos_id = meta.opt_u32("tokenizer.ggml.bos_token_id").unwrap_or(11);
        let eos_id = meta.opt_u32("tokenizer.ggml.eos_token_id").unwrap_or(11);
        let padding_id = meta.opt_u32("tokenizer.ggml.padding_token_id").unwrap_or(0);
        let add_bos = meta
            .opt_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(false);
        let add_eos = meta
            .opt_bool("tokenizer.ggml.add_eos_token")
            .unwrap_or(false);

        Ok(Self {
            n_layer,
            n_embd,
            n_embd_out,
            ple_head_dim,
            n_vocab,
            n_head,
            n_head_kv,
            n_embd_head,
            n_rot,
            q_lora_rank,
            o_groups,
            o_lora_rank,
            n_swa,
            norm_rms_eps,
            context_length,
            compress_ratios,
            compress_rope_freq_base,
            kv_source_layers,
            indexer_source_layers,
            indexer_top_k,
            indexer_n_head,
            indexer_head_size,
            indexer_cand_src,
            indexer_cand_topk_blocks,
            indexer_cand_block_size,
            rope_freq_base,
            rope_scaling_factor,
            rope_orig_ctx,
            rope_beta_fast,
            rope_beta_slow,
            hc_mult,
            hc_eps,
            hc_sinkhorn_iters,
            n_expert,
            n_expert_used,
            n_expert_shared,
            n_ff_exp,
            expert_weights_norm,
            expert_weights_scale,
            expert_gating_func,
            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_head_offsets,
            ple_head_vocab_sizes,
            ple_layer_multipliers,
            engram_pad_id,
            engram_token_map,
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
            tok_model,
            tok_pre,
            tok_tokens,
            tok_merges,
            tok_scores,
            tok_token_types,
            bos_id,
            eos_id,
            padding_id,
            add_bos,
            add_eos,
        })
    }

    /// ple n-heads per engram layer ((ngram-1) * heads_per_ngram).
    pub fn ple_n_cols(&self) -> usize {
        (self.ple_ngram_size - 1) * self.ple_heads_per_ngram
    }
    /// Which engram module (0-based) a layer belongs to, or -1 (deepseek41.cpp:231-240).
    pub fn engram_index(&self, il: usize) -> i32 {
        if self.ple_layers.is_empty() {
            return -1;
        }
        let mut e = 0i32;
        for j in 0..il {
            if self.ple_layers.contains(&(j as u32)) {
                e += 1;
            }
        }
        if self.ple_layers.contains(&(il as u32)) {
            e
        } else {
            -1
        }
    }
}

/// Open-model handle: table + hparams + lazy shard readers.
pub struct Model {
    pub table: TensorTable,
    pub hparams: Deepseek41Hparams,
    model_dir: PathBuf,
    shards: HashMap<String, File>,
    /// N2-1 Step 2: lazy per-shard Direct I/O handles (beast-ffi). The
    /// buffered `shards` path above stays the fallback for dense/shared/
    /// router/output reads (page cache) and for every read when the native
    /// lib is unavailable. Engine I/O is single-threaded, so these handles
    /// are only ever touched through `&mut self`.
    direct_io: BTreeMap<String, beast_ffi::DirectIoFile>,
}

impl Model {
    /// N2-1 Step 2: the Direct I/O handle for `shard`, opened lazily on
    /// first use. `max_outstanding` 64 sizes the staging arena / caps the
    /// per-batch window (callers bound the in-flight bytes by batching
    /// experts in chunks). Err only when the native lib is unavailable or
    /// the file cannot be opened — callers fall back to buffered pread.
    pub fn direct_io_file(&mut self, shard: &str) -> std::io::Result<&mut beast_ffi::DirectIoFile> {
        if !self.direct_io.contains_key(shard) {
            let path = self.model_dir.join(shard);
            let f = beast_ffi::DirectIoFile::open(&path, 64)?;
            self.direct_io.insert(shard.to_string(), f);
        }
        Ok(self.direct_io.get_mut(shard).expect("just inserted"))
    }
    /// Load from a model directory (shards) + tensor-table JSON path.
    /// `validate` runs the live shard-header cross-check (reads a few MB).
    pub fn load(model_dir: &Path, table_path: &Path, validate: bool) -> Result<Self, LoadError> {
        let table = TensorTable::load(table_path)?;
        if validate {
            table.validate_against_shards(model_dir)?;
        }
        // shard 1 = metadata shard (the scan artifact lists it first; find the
        // GGUF whose KV section exists — by convention the *-00001-* file)
        let mut shards: Vec<PathBuf> = std::fs::read_dir(model_dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|x| x == "gguf").unwrap_or(false))
            .collect();
        shards.sort();
        if shards.is_empty() {
            return Err(LoadError::Table(format!(
                "no .gguf shards under {}",
                model_dir.display()
            )));
        }
        let meta_path = &shards[0];
        let meta = read_meta(meta_path)?;
        let hparams = Deepseek41Hparams::from_meta(&meta)?;
        Ok(Self {
            table,
            hparams,
            model_dir: model_dir.to_path_buf(),
            shards: HashMap::new(),
            direct_io: BTreeMap::new(),
        })
    }

    /// Hermetic test constructor (N2-1 Step 2): table + dir + hparams only —
    /// no GGUF shard scan / meta parse. Lets engine tests exercise the
    /// Direct I/O read paths against a synthetic temp-file "shard".
    #[cfg(test)]
    pub(crate) fn for_test(
        model_dir: PathBuf,
        table: TensorTable,
        hparams: Deepseek41Hparams,
    ) -> Self {
        Self {
            table,
            hparams,
            model_dir,
            shards: HashMap::new(),
            direct_io: BTreeMap::new(),
        }
    }

    fn shard_file(&mut self, name: &str) -> Result<&mut File, LoadError> {
        if !self.shards.contains_key(name) {
            let path = self.model_dir.join(name);
            let f = File::open(&path)?;
            self.shards.insert(name.to_string(), f);
        }
        Ok(self.shards.get_mut(name).expect("just inserted"))
    }

    /// Read one tensor's bytes into `buf` (must be exactly nbytes). Plain
    /// pread; N1 correctness-first (Direct-I/O rings are N3).
    pub fn read_tensor(&mut self, info: &TensorInfo, buf: &mut [u8]) -> Result<(), LoadError> {
        if buf.len() != info.nbytes as usize {
            return Err(LoadError::Table(format!(
                "tensor {}: buf {} != nbytes {}",
                info.name,
                buf.len(),
                info.nbytes
            )));
        }
        let f = self.shard_file(&info.shard)?;
        f.seek(std::io::SeekFrom::Start(info.offset))?;
        f.read_exact(buf)?;
        Ok(())
    }

    /// Read a whole tensor into a Vec (convenience; big tensors are read via
    /// read_tensor into caller-owned buffers in the engine).
    pub fn read_tensor_vec(&mut self, info: &TensorInfo) -> Result<Vec<u8>, LoadError> {
        let mut v = vec![0u8; info.nbytes as usize];
        self.read_tensor(info, &mut v)?;
        Ok(v)
    }

    /// Raw positional read (pread) at an arbitrary byte `offset` within the
    /// named shard — NOT tensor-based. Needed by the engram D1 gather: the
    /// ~126 GiB `per_layer_tok_embd.weight` table is sparse-accessed (48 rows
    /// per token via the engram hash), so whole-tensor `read_tensor` is
    /// unusable; the engine gathers individual rows by page. Mirrors
    /// `read_tensor`'s seek+read_exact but takes an explicit (shard, offset).
    /// Used by `engram_inject::gather_engram_rows` via a `read(offset, buf)`
    /// closure (the forward supplies the shard name from the tensor table).
    pub fn pread(&mut self, shard: &str, offset: u64, buf: &mut [u8]) -> Result<(), LoadError> {
        let f = self.shard_file(shard)?;
        f.seek(std::io::SeekFrom::Start(offset))?;
        f.read_exact(buf)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo_root() -> PathBuf {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        manifest
            .parent()
            .and_then(|p| p.parent())
            .expect("crates/beast-native has a repo root")
            .to_path_buf()
    }

    #[test]
    fn tensor_table_loads_and_covers_model() {
        // Hermetic: the table JSON is a committed artifact (265 KB).
        let path = repo_root().join("docs/native/deepseek41-tensors.json");
        let t = TensorTable::load(&path).expect("table loads");
        assert_eq!(t.tensors.len(), 1043);
        assert!((t.total_tensor_bytes as f64 / (1024.0 * 1024.0 * 1024.0) - 279.83).abs() < 0.01);
        // spot checks against the Gate-0 spec (DEEPSEEK41-SPEC.md §3)
        let eng = t.get("per_layer_token_embd.weight").unwrap();
        assert_eq!(eng.nbytes, 135_172_021_600);
        assert_eq!(eng.quant().unwrap(), QuantType::Q5_K);
        let out = t.get("output.weight").unwrap();
        assert_eq!(out.quant().unwrap(), QuantType::Q6_K);
        let te = t.get("token_embd.weight").unwrap();
        assert_eq!(te.quant().unwrap(), QuantType::Q8_0);
        // expert shapes
        let g = t.get("blk.0.ffn_gate_exps.weight").unwrap();
        assert_eq!(g.shape, vec![5120, 2304, 384]);
        assert_eq!(g.quant().unwrap(), QuantType::IQ1_S);
        let g39 = t.get("blk.39.ffn_gate_exps.weight").unwrap();
        assert_eq!(g39.quant().unwrap(), QuantType::IQ2_S);
        let d0 = t.get("blk.0.ffn_down_exps.weight").unwrap();
        assert_eq!(d0.quant().unwrap(), QuantType::Q2_K);
        // no unsupported types anywhere (load() already checked all)
        assert!(t.tensors.iter().all(|x| x.quant().is_ok()));
    }

    #[test]
    #[ignore = "needs the real model shards (C:\\Beast\\models); run manually: cargo test -p beast-native -- --ignored"]
    fn validate_against_real_shards() {
        let dir = Path::new(r"C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS");
        if !dir.exists() {
            eprintln!("SKIP: {dir:?} not present");
            return;
        }
        let path = repo_root().join("docs/native/deepseek41-tensors.json");
        let t = TensorTable::load(&path).unwrap();
        t.validate_against_shards(dir)
            .expect("table matches live shard headers");
        eprintln!("PASS: 1043 tensors match live shard headers");
    }

    #[test]
    #[ignore = "needs the real model shards (C:\\Beast\\models); run manually: cargo test -p beast-native -- --ignored"]
    fn hparams_from_real_shard1() {
        let dir = Path::new(r"C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS");
        if !dir.exists() {
            eprintln!("SKIP: {dir:?} not present");
            return;
        }
        let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension().map(|x| x == "gguf").unwrap_or(false)
                    && p.file_name()
                        .map(|n| n.to_string_lossy().contains("-of-"))
                        .unwrap_or(false)
            })
            .collect();
        shards.sort();
        let meta = crate::gguf::read_meta(&shards[0]).unwrap();
        let hp = Deepseek41Hparams::from_meta(&meta).expect("real shard-1 hparams validate");
        // values pinned by the Gate-0 audit (DEEPSEEK41-SPEC.md §2)
        assert_eq!(hp.n_layer, 40);
        assert_eq!(hp.n_embd, 5120);
        assert_eq!(hp.n_embd_out, 20480);
        assert_eq!(hp.n_vocab, 129280);
        assert_eq!(hp.n_head, 64);
        assert_eq!(hp.n_head_kv, 1);
        assert_eq!(hp.n_embd_head, 512);
        assert_eq!(hp.n_rot, 64);
        assert_eq!(hp.q_lora_rank, 1280);
        assert_eq!(hp.o_groups, 8);
        assert_eq!(hp.o_lora_rank, 1024);
        assert_eq!(hp.n_swa, 128);
        assert_eq!(hp.context_length, 1048576);
        assert_eq!(
            hp.compress_ratios
                .iter()
                .take(40)
                .filter(|&&r| r == 0)
                .count(),
            2
        ); // layers 0,1
        assert_eq!(hp.compress_ratios[2], 2);
        assert_eq!(hp.compress_ratios[20], 1);
        assert_eq!(hp.compress_ratios.len(), 43); // 43-entry array, trailing zeros unused
        assert_eq!(hp.kv_source_layers, vec![2, 8, 14, 20]);
        assert_eq!(hp.indexer_source_layers, vec![2, 8, 14, 20, 24, 28, 32, 36]);
        assert_eq!(hp.indexer_top_k, 512);
        assert_eq!(hp.indexer_n_head, 32);
        assert_eq!(hp.indexer_head_size, 128);
        assert_eq!(hp.indexer_cand_src, 20);
        assert_eq!(hp.indexer_cand_topk_blocks, 2048);
        assert_eq!(hp.indexer_cand_block_size, 8);
        assert_eq!(hp.hc_mult, 4);
        assert_eq!(hp.hc_sinkhorn_iters, 20);
        assert_eq!(hp.n_expert, 384);
        assert_eq!(hp.n_expert_used, 6);
        assert_eq!(hp.n_expert_shared, 1);
        assert_eq!(hp.n_ff_exp, 2304);
        assert!(hp.expert_weights_norm);
        assert!((hp.expert_weights_scale - 1.5).abs() < 1e-6);
        assert_eq!(hp.expert_gating_func, 4);
        assert_eq!(hp.ple_layers, vec![1, 14]);
        assert_eq!(hp.ple_ngram_size, 4);
        assert_eq!(hp.ple_heads_per_ngram, 8);
        assert_eq!(hp.ple_head_offsets.len(), 48);
        assert_eq!(hp.ple_head_vocab_sizes.len(), 48);
        assert_eq!(hp.ple_layer_multipliers.len(), 8);
        assert_eq!(hp.engram_pad_id, 2);
        assert_eq!(hp.engram_token_map.len(), 129280);
        assert_eq!(hp.swiglu_clamp_exp.len(), 40);
        assert!(hp.swiglu_clamp_exp.iter().all(|&v| (v - 10.0).abs() < 1e-6));
        assert!(hp
            .swiglu_clamp_shexp
            .iter()
            .all(|&v| (v - 10.0).abs() < 1e-6));
        assert_eq!(hp.tok_model, "gpt2");
        assert_eq!(hp.tok_pre, "joyai-llm");
        assert_eq!(hp.tok_tokens.len(), 129280);
        assert_eq!(hp.tok_merges.len(), 127741);
        assert_eq!(hp.bos_id, 0);
        assert_eq!(hp.eos_id, 1);
        assert_eq!(hp.padding_id, 1);
        assert!(!hp.add_bos);
        assert!(!hp.add_eos);
        // engram_index parity with deepseek41.cpp:231-240: module index for
        // PLE layers (1->0, 14->1), -1 for every other layer.
        assert_eq!(hp.engram_index(0), -1);
        assert_eq!(hp.engram_index(1), 0);
        assert_eq!(hp.engram_index(13), -1);
        assert_eq!(hp.engram_index(14), 1);
        assert_eq!(hp.engram_index(39), -1);
        assert_eq!(hp.ple_n_cols(), 24);
        eprintln!("PASS: real shard-1 hparams validate + match Gate-0 audit values");
    }
}
