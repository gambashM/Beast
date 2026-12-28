//! `wired` — the `SublayerBackend` adapter wiring `crate::attention` (Agent A)
//! and the engram-inject path (Agent B) into `engine::run_forward`.
//!
//! This is the integration seam described in `engine.rs` ("AGENT SEAMS"): it
//! owns the per-forward `Dsv4State`, loads each layer's attention weights into
//! `AttnWeights`, converts positions, calls `build_attention41`, and for the
//! PLE layers runs the D1 engram gather + `engram_inject::engram_inject`.
//!
//! ===========================================================================
//! GAP 1 — tensor shapes for `QuantMat.n_rows/n_cols` (WeightSource exposes
//! none). SOLUTION: derive from `AttentionConfig` dims, per the `AttnWeights`
//! doc comment (attention.rs:396-415), using the GGUF orientation rule
//! "raw GGUF bytes of a tensor declared {in, out} reinterpreted as
//! out rows × in cols" (attention.rs:26-29). Cross-checked against the
//! header-verified table (docs/native/deepseek41-tensors.json):
//!
//! | GGUF name                  | table shape | QuantMat rows×cols      | derived            |
//! |----------------------------|-------------|-------------------------|--------------------|
//! | attn_q_a.weight            | [5120,1280] | qlr × n_embd            | 1280 × 5120    ✓ |
//! | attn_q_b.weight            | [1280,32768]| n_head*neh × qlr        | 32768 × 1280   ✓ |
//! | attn_kv.weight             | [5120,512]  | neh × n_embd            | 512 × 5120     ✓ |
//! | attn_output_a.weight       | [4096,8192] | og*olr × hpg*neh        | 8192 × 4096    ✓ |
//! | attn_output_b.weight       | [8192,5120] | n_embd × og*olr         | 5120 × 8192    ✓ |
//! | indexer.attn_k.weight      | [512,128]   | ieh × neh               | 128 × 512      ✓ |
//! | indexer.attn_q_b.weight    | [1280,4096] | nih*ieh × qlr           | 4096 × 1280    ✓ |
//! | indexer.proj.weight        | [5120,32]   | nih × n_embd            | 32 × 512       ✓ |
//! | engram_kv.weight           | [6144,25600]| (hc+1)*n_embd × rows_dim| 25600 × 6144   ✓ |
//!
//! (`qlr`=q_lora_rank, `neh`=n_embd_head, `og`/`olr`=o_groups/o_lora_rank,
//! `hpg`=n_head/o_groups, `ieh`/`nih`=indexer head size/heads, `rows_dim`=
//! ple_head_dim*ple_n_cols.) Every `QuantMat` is additionally length-checked
//! against `n_rows * n_cols/block_elems * block_bytes` in `quant_mat` (fail
//! loud, before any matmul), and `build_attention41` re-validates the
//! geometry against `AttentionConfig` (attention.rs:825-846).
//!
//! GAP 2 — offset pread for the ~126 GiB engram table. SOLUTION: option (b) —
//! `WiredBackend::for_model` loads its OWN `Model` handle (loader.rs `pread`,
//! offset-based) dedicated to the engram table's sparse D1 reads; the
//! `&mut dyn WeightSource` that `run_forward` passes is left untouched. WHY:
//! option (a) (extending `WeightSource` + Engine impl + mock defaults) would
//! edit engine.rs's trait; (b) keeps engine.rs and all existing mocks
//! untouched. Cost: a second `Model::load` at startup (shard-1 meta is
//! re-parsed — `Engine::tokenizer` already re-parses it a second time, so the
//! pattern is pre-existing). The table's shard/offset/shape are resolved from
//! the SAME tensor table JSON (per_layer_token_embd.weight: Q5_K
//! [256, 768_022_850], shard 6, offset 192 — tensors.json:11427-11437) with
//! an nbytes cross-check.
//!
//! ===========================================================================
//! ENGRAM `keep`: the oracle builds `keep[i] = is_embd ? 0.0 : 1.0` per token
//! (deepseek41.cpp:385-393, frozen @ 9083e4348); N1 is text-only (every token
//! is a text token, `ubatch->token` set, not mixed), so keep is all-1.0 and
//! `gate *= 1.0` is exact in F32 — we pass `keep = None`, bit-identical.
//! (DEEPSEEK41-SPEC.md:280: "text-only runs never hit this".)
//!
//! ENGRAM row ids: `EngramHash` is rebuilt from `Deepseek41Hparams` (the same
//! shard-1 metadata `EngramHash::from_meta` reads; loader.rs:375-419 already
//! validated the array geometry). `prev` is the trailing `n_gram-1` token
//! window per position, DEAD-filled at sequence start (engram.rs contract:
//! negative-source-position entries are never read).
//!
//! LAYOUTS (parity-critical):
//! - attention: `cur`/`out` token-major `[n_embd*nt]`, `(t,e)` at
//!   `t*n_embd + e` (== build_attention41's `[nt][n_embd]`).
//! - engram: `inp`/out `[n_embd*hc*nt]`, `(e,h,t)` at `e + h*n_embd +
//!   t*n_embd*hc` (hc.rs convention == run_forward's `inp`).
//! - `pos` arrives `&[i64]`; `build_attention41` takes `&[i32]` — converted.
//! - F16 KV rounding happens INSIDE build_attention41 (guardrail #1) — the
//!   adapter never re-rounds.
//!
//! Weights are read per layer per forward through the `WeightSource` (lazy
//! pread; OS page cache handles reuse — engine.rs memory model). No caching
//! in the adapter for N1.
//!
//! Zero unsafe (crate forbid), scalar only, no new dependencies.

use std::io;
use std::path::Path;
use std::sync::OnceLock;

use crate::attention::{
    build_attention41, build_attention41_step, build_attention41_step_fused, AttentionConfig,
    AttnWeights, Dsv4State, QuantMat, Routing,
};
use crate::engine::{EngineError, SublayerBackend, WeightSource};
use crate::engram::{EngramHash, DEAD};
use crate::engram_inject::{
    engram_inject, gather_engram_rows, gather_engram_rows_batched, EngramInjectCfg, EngramTableSpec,
};
use crate::loader::{Deepseek41Hparams, Model};
use crate::quant::QuantType;

/// The engram table tensor (docs/native/deepseek41-tensors.json:11427-11437:
/// Q5_K [256, 768_022_850], 176 B/row, shard 6, offset 192).
const ENGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// Layer weight name helper ("blk.{il}.{suffix}"; engine.rs's `lw` is private).
fn lname(il: usize, suffix: &str) -> String {
    format!("blk.{il}.{suffix}")
}

fn shape_err(msg: String) -> EngineError {
    EngineError::Shape(msg)
}

// ---------------------------------------------------------------------------
// Weight loading (gap 1: shapes derived from AttentionConfig dims)
// ---------------------------------------------------------------------------

/// One 1-D f32 weight with a length check.
fn f32_vec(w: &mut dyn WeightSource, name: &str, len: usize) -> Result<Vec<f32>, EngineError> {
    let v = w.read_f32(name)?;
    if v.len() != len {
        return Err(shape_err(format!("{name}: len {} != {len}", v.len())));
    }
    Ok(v)
}

/// N2-2 Step 2: quantized matrix load with per-tensor GPU dispatch — when
/// the tensor is resident (`GpuDense::get` hits AND the derived geometry
/// matches the resident handle), the CPU byte read is SKIPPED and the
/// `QuantMat` carries the device handle (matmul_rows then runs the resident
/// CUDA GEMV). `BEAST_NATIVE_NO_GPU_DENSE_ATTN` set => attention projections
/// stay CPU even when resident (Stage-2 isolation A/B). Any geometry mismatch
/// falls through to the CPU path (never a silent wrong-shape GEMV).
///
/// `BEAST_NATIVE_GPU_ATTN_SKIP=<comma-separated substrings>`: per-projection
/// escape hatch (parity-bisection tooling) — a tensor whose name contains any
/// listed substring stays on the CPU path.
fn attn_skip_list() -> &'static Vec<String> {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("BEAST_NATIVE_GPU_ATTN_SKIP")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

fn quant_mat_gpu(
    w: &mut dyn WeightSource,
    name: &str,
    n_rows: usize,
    n_cols: usize,
) -> Result<QuantMat, EngineError> {
    let attn_off = crate::gpu::attn_disabled_by_env()
        || attn_skip_list().iter().any(|s| name.contains(s.as_str()));
    if !attn_off {
        if let Some(dev) = w.gpu_dense().and_then(|g| g.get(name)).cloned() {
            if dev.n_rows() == n_rows && dev.n_cols() == n_cols {
                return Ok(QuantMat {
                    // unused on the device path (the kernel knows its format)
                    ty: QuantType::F32,
                    bytes: Vec::new(),
                    n_rows,
                    n_cols,
                    dev: Some(dev),
                });
            }
        }
    }
    let ty = w.quant_of(name)?;
    let bytes = w.read_bytes(name)?;
    let be = ty.block_elems();
    let bb = ty.block_bytes();
    if !n_cols.is_multiple_of(be) {
        return Err(shape_err(format!(
            "{name}: n_cols {n_cols} not a multiple of {} block elems ({})",
            be,
            ty.name()
        )));
    }
    let expect = n_rows
        .checked_mul(n_cols / be)
        .and_then(|v| v.checked_mul(bb))
        .ok_or_else(|| shape_err(format!("{name}: quant byte-count overflow")))?;
    if bytes.len() != expect {
        return Err(shape_err(format!(
            "{name}: {} bytes != {n_rows}x{n_cols} ({}) = {expect}",
            bytes.len(),
            ty.name()
        )));
    }
    Ok(QuantMat {
        ty,
        bytes,
        n_rows,
        n_cols,
        dev: None,
    })
}

/// Load layer `il`'s attention weights into `AttnWeights`. Presence rules
/// mirror the C++ (deepseek41.cpp:169-198, per the AttnWeights doc): comp
/// weights only at kv-source layers (`wgate` only for ratio > 1), indexer
/// q_b/proj only at indexer-source layers.
fn load_attn_weights(
    w: &mut dyn WeightSource,
    cfg: &AttentionConfig,
    routing: &Routing,
    il: usize,
) -> Result<AttnWeights, EngineError> {
    let n_embd = cfg.n_embd;
    let neh = cfg.n_embd_head;
    let qlr = cfg.q_lora_rank;
    let hpg = cfg.n_head / cfg.o_groups;
    let ieh = cfg.indexer_head_size;
    let nih = cfg.indexer_n_head;
    if il >= routing.ratio.len() || il >= routing.kv_src.len() || il >= routing.topk_src.len() {
        return Err(shape_err(format!("wired: layer {il} out of routing range")));
    }
    let ratio = routing.ratio[il];
    let is_kv = ratio != 0 && routing.kv_src[il] == il as i32;
    let is_topk = ratio != 0 && routing.topk_src[il] == il as i32;

    let mut aw = AttnWeights {
        wq_a: quant_mat_gpu(w, &lname(il, "attn_q_a.weight"), qlr, n_embd)?,
        q_a_norm: f32_vec(w, &lname(il, "attn_q_a_norm.weight"), qlr)?,
        wq_b: quant_mat_gpu(w, &lname(il, "attn_q_b.weight"), cfg.n_head * neh, qlr)?,
        wkv: quant_mat_gpu(w, &lname(il, "attn_kv.weight"), neh, n_embd)?,
        kv_norm: f32_vec(w, &lname(il, "attn_kv_a_norm.weight"), neh)?,
        sinks: f32_vec(w, &lname(il, "attn_sinks.weight"), cfg.n_head)?,
        wo_a: quant_mat_gpu(
            w,
            &lname(il, "attn_output_a.weight"),
            cfg.o_groups * cfg.o_lora_rank,
            hpg * neh,
        )?,
        wo_b: quant_mat_gpu(
            w,
            &lname(il, "attn_output_b.weight"),
            n_embd,
            cfg.o_groups * cfg.o_lora_rank,
        )?,
        comp_wkv: None,
        comp_wgate: None,
        comp_norm: None,
        idx_k: None,
        idx_k_norm: None,
        idx_qb: None,
        idx_proj: None,
    };
    if is_kv {
        aw.comp_wkv = Some(quant_mat_gpu(
            w,
            &lname(il, "attn_compressor_kv.weight"),
            neh,
            n_embd,
        )?);
        if ratio > 1 {
            aw.comp_wgate = Some(quant_mat_gpu(
                w,
                &lname(il, "attn_compressor_gate.weight"),
                neh,
                n_embd,
            )?);
        }
        aw.comp_norm = Some(f32_vec(w, &lname(il, "attn_compressor_norm.weight"), neh)?);
        aw.idx_k = Some(quant_mat_gpu(
            w,
            &lname(il, "indexer.attn_k.weight"),
            ieh,
            neh,
        )?);
        aw.idx_k_norm = Some(f32_vec(w, &lname(il, "indexer.k_norm.weight"), ieh)?);
    }
    if is_topk {
        aw.idx_qb = Some(quant_mat_gpu(
            w,
            &lname(il, "indexer.attn_q_b.weight"),
            nih * ieh,
            qlr,
        )?);
        aw.idx_proj = Some(quant_mat_gpu(
            w,
            &lname(il, "indexer.proj.weight"),
            nih,
            n_embd,
        )?);
    }
    Ok(aw)
}

// ---------------------------------------------------------------------------
// Engram hash from hparams (same metadata as EngramHash::from_meta)
// ---------------------------------------------------------------------------

/// Build `EngramHash` from `Deepseek41Hparams` — the ple/engram fields ARE
/// the shard-1 metadata keys `EngramHash::from_meta` reads (engram.rs:77-127;
/// loader.rs:375-419 validated the geometry at load), so this is the same
/// object with a different source. Field mapping mirrors from_meta exactly.
fn engram_hash_from_hp(hp: &Deepseek41Hparams) -> Result<EngramHash, EngineError> {
    let n_gram = hp.ple_ngram_size;
    let n_head = hp.ple_heads_per_ngram;
    if n_gram < 2 {
        return Err(shape_err(format!("wired: ple_ngram_size {n_gram} < 2")));
    }
    let n_cols = (n_gram - 1) * n_head;
    let n_modules = hp.ple_layers.len();
    if hp.ple_layer_multipliers.len() != n_modules * n_gram
        || hp.ple_head_vocab_sizes.len() != n_modules * n_cols
        || hp.ple_head_offsets.len() != n_modules * n_cols
    {
        return Err(shape_err(format!(
            "wired: ple metadata inconsistent (mult {} vs {}/{}, offs {} vs {}, primes {} vs {})",
            hp.ple_layer_multipliers.len(),
            n_modules,
            n_gram,
            hp.ple_head_offsets.len(),
            n_modules * n_cols,
            hp.ple_head_vocab_sizes.len(),
            n_modules * n_cols,
        )));
    }
    if hp.engram_pad_id as usize >= hp.engram_token_map.len() {
        return Err(shape_err(format!(
            "wired: engram_pad_id {} >= token_map len {}",
            hp.engram_pad_id,
            hp.engram_token_map.len()
        )));
    }
    let token_map: Vec<i32> = hp.engram_token_map.iter().map(|&v| v as i32).collect();
    Ok(EngramHash {
        n_gram,
        n_head,
        n_cols,
        pad: token_map[hp.engram_pad_id as usize] as i64,
        mult: hp.ple_layer_multipliers.clone(),
        primes: hp.ple_head_vocab_sizes.clone(),
        offs: hp.ple_head_offsets.clone(),
        token_map,
    })
}

// ---------------------------------------------------------------------------
// The backend
// ---------------------------------------------------------------------------

/// Offset-pread callback (the `gather_engram_rows` contract): exactly
/// `buf.len()` bytes at an absolute file offset.
type ShardRead = dyn FnMut(u64, &mut [u8]) -> io::Result<()>;

/// Sparse-access I/O for the engram table (gap 2, solution (b)): an owned
/// offset-pread path (real model: a dedicated `Model` handle) so the
/// `&mut dyn WeightSource` passed by `run_forward` is never disturbed.
///
/// N2-1 Step 2: `direct` is the optional Direct I/O handle over the engram
/// shard (QD48 window — the owner's anchor). When present, the D1 gather
/// reads all planned page ranges in ONE overlapped batch
/// (`gather_engram_rows_batched`); when absent (lib unavailable / open
/// failed) — or when the batch errors — the sequential `read` pread loop
/// stays in charge (slow-but-correct fallback; identical bytes).
struct EngramIo {
    spec: EngramTableSpec,
    read: Box<ShardRead>,
    direct: Option<beast_ffi::DirectIoFile>,
}

/// The `SublayerBackend` adapter: real attention (Agent A) + engram inject
/// (Agent B) over `engine::run_forward`'s seam.
pub struct WiredBackend {
    hp: Deepseek41Hparams,
    eh: EngramHash,
    routing: Routing,
    cfg: AttentionConfig,
    /// ONE dense state per forward; reset in `begin_forward` (dense-recompute:
    /// state is a pure function of the tokens — ENGINE-DESIGN.md §1/§3).
    /// In STREAMING mode (`set_streaming(true)`) the state PERSISTS across
    /// forwards: the first forward is the dense prefill, every later
    /// single-token forward APPENDs via `build_attention41_step`.
    state: Option<Dsv4State>,
    /// Streaming mode: token history (all tokens so far, including the one
    /// being processed). Feeds the engram n-gram window for single-token
    /// steps (the step call only carries the NEW token).
    history: Vec<u32>,
    /// N3-3 Step 1: KV storage dtype for every `Dsv4State` this backend
    /// creates (default Fp16 — bit-exact; `set_kv_dtype` before forwards).
    kv_dtype: crate::quant::KvDtype,
    /// N3-3 Step 2: cumulative slot-keeping telemetry across forwards
    /// (each forward creates a fresh `Dsv4State`; parity dumps this).
    kv_stats_accum: crate::attention::KvStats,
    streaming: bool,
    /// N3-3 Step 3: KV-snapshot cache dir + digest, when configured
    /// (parity `--incr` only). `None` = snapshots disabled.
    kv_snapshot: Option<(std::path::PathBuf, u64)>,
    engram: EngramIo,
    /// Reusable pread scratch (resized to the largest merged page range per
    /// gather — engram_inject.rs `max_plan_len`).
    scratch: Vec<u8>,
    /// Immutable `engram_kv.weight` bytes per PLE layer, cached on first
    /// use: 128.8 MiB per layer (2 PLE layers) re-read via pread every
    /// token previously cost ~30 ms/layer of the engram bucket. Bytes are
    /// model constants — caching cannot change results.
    kv_cache: std::collections::HashMap<usize, Vec<u8>>,
}

impl WiredBackend {
    /// Compose from hparams + engram I/O (the single construction path; tests
    /// use it with a fake I/O, `for_model` with the real shard pread).
    fn assemble(hp: Deepseek41Hparams, engram: EngramIo) -> Result<Self, EngineError> {
        let eh = engram_hash_from_hp(&hp)?;
        let routing = Routing::from_hparams(&hp).map_err(|e| shape_err(format!("wired: {e}")))?;
        let cfg =
            AttentionConfig::from_hparams(&hp).map_err(|e| shape_err(format!("wired: {e}")))?;
        Ok(Self {
            hp,
            eh,
            routing,
            cfg,
            state: None,
            history: Vec::new(),
            streaming: false,
            kv_snapshot: None,
            kv_dtype: crate::quant::KvDtype::Fp16,
            kv_stats_accum: crate::attention::KvStats::default(),
            engram,
            scratch: Vec::new(),
            kv_cache: std::collections::HashMap::new(),
        })
    }

    /// N2-1 incremental decode mode: after this, `begin_forward` treats a
    /// single-token forward at `pos == state.n_tokens()` (or `+1`, committing
    /// the previous step) as an APPEND continuation of the persistent state
    /// instead of a dense reset, `attention41` dispatches to
    /// `build_attention41_step`, and `engram_inject` derives the n-gram
    /// window from the retained token history. Any other forward shape
    /// (multi-token, or positions restarting at 0) still does a full dense
    /// reset — the dense path stays available on the same backend.
    pub fn set_streaming(&mut self, on: bool) {
        self.streaming = on;
        if !on {
            self.history.clear();
        }
    }

    /// N3-4 Step 1: HCA state for the current single-token step at
    /// `pos`, from this backend's `Dsv4State` — the exact production
    /// points: comp row = `state.comp_rows(20)` last row (ratio 1, one
    /// row per token, F16-rounded at store by `set_comp_row`);
    /// topk32 = Layer-32 indexer selections (`topk_row(32, pos)` in
    /// streaming, flat `topk(32)` row in dense); cand = Layer-20
    /// candidate blocks (`cand_row(pos)` streaming, `cand_sel` flat
    /// row dense). During a step `n_tokens == pos`, so the comp row
    /// for `pos` is the last stored row.
    fn hca_capture(
        &self,
        pos: usize,
    ) -> Result<Option<crate::stage2_client::HcaState>, EngineError> {
        let Some(state) = &self.state else {
            return Ok(None);
        };
        // Routing guard: the capture only matches a start_layer==33
        // HCA stack (L33 kv_src=20, topk_src=32, cand_src=20).
        if self.routing.kv_src.get(33).copied() != Some(20)
            || self.routing.topk_src.get(33).copied() != Some(32)
            || self.cfg.cand_src != 20
        {
            return Err(shape_err(format!(
                "wired hca_state: routing kv_src[33]={:?} topk_src[33]={:?} \
                 cand_src={} != 20/32/20",
                self.routing.kv_src.get(33),
                self.routing.topk_src.get(33),
                self.cfg.cand_src
            )));
        }
        let comp_dim = self.cfg.comp_row_dim();
        if comp_dim != self.hp.n_embd_head + self.hp.indexer_head_size {
            return Err(shape_err(format!(
                "wired hca_state: comp_dim {comp_dim} != {} + {}",
                self.hp.n_embd_head, self.hp.indexer_head_size
            )));
        }
        if pos >= state.comp_n_rows(20) {
            return Err(shape_err(format!(
                "wired hca_state: pos {pos} >= comp_n_rows(20) {}",
                state.comp_n_rows(20)
            )));
        }
        let Some(rows) = state.comp_rows(20) else {
            return Err(shape_err("wired hca_state: comp_rows(20) missing".into()));
        };
        let comp_row = rows[pos * comp_dim..(pos + 1) * comp_dim].to_vec();
        let topk32: Vec<u32> = match state.topk_row(32, pos) {
            Some(r) => r.to_vec(),
            None => {
                let k = state.topk_k(32);
                let Some(flat) = state.topk(32) else {
                    return Err(shape_err("wired hca_state: Layer-32 top-k missing".into()));
                };
                if k == 0 || flat.len() < (pos + 1) * k {
                    return Err(shape_err(format!(
                        "wired hca_state: topk(32) len {} / k {k} for pos {pos}",
                        flat.len()
                    )));
                }
                flat[pos * k..(pos + 1) * k].to_vec()
            }
        };
        let cand: Vec<u32> = match state.cand_row(pos) {
            Some(r) => r.to_vec(),
            None => {
                let k = state.cand_k();
                let Some(flat) = state.cand_sel() else {
                    return Err(shape_err("wired hca_state: cand_sel missing".into()));
                };
                if flat.len() < (pos + 1) * k {
                    return Err(shape_err(format!(
                        "wired hca_state: cand_sel len {} < (pos+1)*k {k} for pos {pos}",
                        flat.len()
                    )));
                }
                flat[pos * k..(pos + 1) * k].to_vec()
            }
        };
        Ok(Some(crate::stage2_client::HcaState {
            comp_rows: comp_row,
            comp_dim,
            topk32,
            cand,
            per_token: Vec::new(),
        }))
    }

    /// N3-3 Step 2: cumulative slot-keeping telemetry across forwards.
    pub fn kv_stats(&self) -> crate::attention::KvStats {
        self.kv_stats_accum
    }

    fn accumulate_kv_stats(&mut self) {
        if let Some(st) = self.state.as_ref() {
            let s = st.kv_stats();
            self.kv_stats_accum.add(&s);
        }
    }

    /// N3-3 Step 1: select KV storage dtype (`Fp16` default). Takes effect
    /// on the next `begin_forward` state creation; compressed modes are
    /// opt-in and gated by G1v2 vs the frozen oracle.
    /// N3-3 Step 3: configure the KV-snapshot cache (dir + digest). Takes
    /// effect on the next `save_kv_snapshot` / `try_restore_kv_snapshot`.
    pub fn set_kv_snapshot(&mut self, dir: std::path::PathBuf, digest: u64) {
        self.kv_snapshot = Some((dir, digest));
    }

    fn snapshot_geometry(&self) -> crate::kv_snapshot::ExpectedGeometry {
        crate::kv_snapshot::ExpectedGeometry {
            n_layer: self.cfg.n_layer,
            window_k_dim: self.cfg.n_embd_head,
            comp_row_dim: self.cfg.comp_row_dim(),
            n_rot: self.cfg.n_rot,
            n_sink: 1,
            n_swa: self.cfg.n_swa,
            dtype: self.kv_dtype,
        }
    }

    /// N3-3 Step 3: persist the current (post-prefill) state for
    /// `tokens`. No-op when unconfigured or no state. Failures are
    /// reported to the caller (parity logs and continues cold).
    pub fn save_kv_snapshot(&self, tokens: &[u32]) -> std::io::Result<()> {
        let Some((dir, digest)) = &self.kv_snapshot else {
            return Ok(());
        };
        let Some(state) = &self.state else {
            return Ok(());
        };
        if state.n_tokens() != tokens.len() {
            return Err(std::io::Error::other(format!(
                "kv-snapshot: state n_tokens {} != prompt {}",
                state.n_tokens(),
                tokens.len()
            )));
        }
        let bin = crate::kv_snapshot::save(state, dir, tokens, *digest)?;
        eprintln!(
            "kv-snapshot: saved {} ({} tokens)",
            bin.display(),
            tokens.len()
        );
        Ok(())
    }

    /// N3-3 Step 3: warm restore for the streaming prefill. On a
    /// prefix+digest+CRC hit, installs the snapshot with its last token
    /// dropped (next step at `pos == n_tokens` replays it bit-identically)
    /// and returns true. Any miss leaves the backend untouched.
    pub fn try_restore_kv_snapshot(&mut self, tokens: &[u32]) -> bool {
        let Some((dir, digest)) = self.kv_snapshot.clone() else {
            return false;
        };
        if !self.streaming || tokens.len() < 2 {
            return false;
        }
        let expect = self.snapshot_geometry();
        let mut fresh = Dsv4State::with_dtype_window(
            expect.n_layer,
            expect.window_k_dim,
            expect.comp_row_dim,
            tokens.len(),
            expect.dtype,
            expect.n_rot,
            expect.n_sink,
            expect.n_swa,
        );
        if crate::kv_snapshot::load_warm(
            &mut fresh,
            &dir,
            tokens,
            digest,
            expect,
            &self.routing.ratio,
        ) {
            eprintln!(
                "kv-snapshot: warm restore HIT ({} tokens, prefill skipped)",
                tokens.len()
            );
            self.history.clear();
            self.history.extend_from_slice(&tokens[..tokens.len() - 1]);
            self.state = Some(fresh);
            true
        } else {
            eprintln!("kv-snapshot: warm restore miss — cold prefill");
            false
        }
    }

    pub fn set_kv_dtype(&mut self, dt: crate::quant::KvDtype) {
        self.kv_dtype = dt;
        if dt != crate::quant::KvDtype::Fp16 {
            eprintln!(
                "kv-dtype: {} (opt-in compressed KV; Fp16 default is bit-exact)",
                dt.name()
            );
        }
    }

    /// Real-model constructor: loads a DEDICATED `Model` handle (second
    /// shard-1 meta parse — see the module header, gap 2) used solely for the
    /// engram table's offset preads; resolves the table geometry from the
    /// tensor table and cross-checks nbytes.
    pub fn for_model(model_dir: &Path, table_path: &Path) -> Result<Self, EngineError> {
        let mut model = Model::load(model_dir, table_path, false)?;
        let hp = model.hparams.clone();
        let info = model
            .table
            .get(ENGRAM_TABLE)
            .ok_or_else(|| shape_err(format!("wired: {ENGRAM_TABLE:?} not in tensor table")))?;
        if info.shape.len() != 2 {
            return Err(shape_err(format!(
                "wired: {ENGRAM_TABLE}: expected 2D shape, got {:?}",
                info.shape
            )));
        }
        let spec = EngramTableSpec {
            qt: info.quant()?,
            row_elems: info.shape[0] as usize,
            table_offset: info.offset,
            n_table_rows: info.shape[1],
        };
        let row_bytes = spec.row_bytes();
        if row_bytes.checked_mul(spec.n_table_rows) != Some(info.nbytes) {
            return Err(shape_err(format!(
                "wired: {ENGRAM_TABLE}: {} rows x {row_bytes} B != nbytes {}",
                spec.n_table_rows, info.nbytes
            )));
        }
        let shard = info.shard.clone();
        // N2-1 Step 2: Direct I/O handle over the engram shard (QD48 window —
        // the owner's anchor). Opened BEFORE `model` is moved into the
        // sequential-read closure; on failure (lib unavailable / open error)
        // the sequential pread path stays in charge.
        let direct = if beast_ffi::available()
            && std::env::var_os("BEAST_NATIVE_NO_DIRECT_IO").is_none()
        {
            match beast_ffi::DirectIoFile::open(&model_dir.join(&shard), 48) {
                Ok(f) => Some(f),
                Err(e) => {
                    eprintln!("wired: Direct I/O open failed ({e}) — engram gather falls back to sequential pread");
                    None
                }
            }
        } else {
            None
        };
        let read = move |off: u64, buf: &mut [u8]| -> io::Result<()> {
            model.pread(&shard, off, buf).map_err(io::Error::other)
        };
        Self::assemble(
            hp,
            EngramIo {
                spec,
                read: Box::new(read),
                direct,
            },
        )
    }
}

impl SublayerBackend for WiredBackend {
    fn hca_state_for_position(
        &self,
        pos: usize,
    ) -> Result<Option<crate::stage2_client::HcaState>, EngineError> {
        self.hca_capture(pos)
    }

    fn begin_forward(&mut self, tokens: &[u32], pos: &[i64]) -> Result<(), EngineError> {
        // Streaming continuation (N2-1): a single-token forward at the next
        // append position continues the persistent state. `pos == n_tokens`
        // is the FIRST step after a prefill of n_tokens; `pos == n_tokens+1`
        // means the previous step completed but was not committed (commit
        // happens here, at the START of the next step — during a step
        // n_tokens stays at the step's position so every layer's append
        // invariant holds).
        // Streaming from scratch or restart (e.g. the N3-4 Stage-2 split,
        // which has no dense prefill): create an EMPTY state
        // (n_tokens = 0) so the first single-token step's append invariant
        // (pos == n_tokens) holds. The dense-reset path below would wrongly
        // seed n_tokens = tokens.len() = 1, making the streaming step's
        // `pos == n_tokens` check fail on pos 0. The continuation check
        // below then takes the streaming path (pos == n) and pushes the
        // token. (A pos-0 restart with nt == 1 also lands here — the same
        // empty-state semantics, not a dense reset.)
        if self.streaming && tokens.len() == 1 && pos.len() == 1 && pos[0] == 0 {
            self.state = Some(Dsv4State::with_dtype_window(
                self.cfg.n_layer,
                self.cfg.n_embd_head,
                self.cfg.comp_row_dim(),
                0,
                self.kv_dtype,
                self.cfg.n_rot,
                1,
                self.cfg.n_swa,
            ));
            self.history.clear();
        }
        if self.streaming {
            if let Some(st) = self.state.as_ref() {
                let n = st.n_tokens();
                if tokens.len() == 1
                    && pos.len() == 1
                    && pos[0] >= 0
                    && (pos[0] as usize == n || pos[0] as usize == n + 1)
                {
                    if pos[0] as usize == n + 1 {
                        self.state.as_mut().unwrap().commit_step();
                    }
                    if self.history.len() != pos[0] as usize {
                        return Err(shape_err(format!(
                            "wired: streaming history len {} != pos {} (desync — \
                             reset via a dense forward)",
                            self.history.len(),
                            pos[0]
                        )));
                    }
                    self.history.push(tokens[0]);
                    return Ok(());
                }
                // Chunked prefill continuation: nt > 1, contiguous
                // positions starting exactly at the committed n_tokens.
                // Keep the persistent state; mark the chunk in flight
                // (append_* methods extend history rows; end_forward
                // commits). history extends (n-gram windows span chunks).
                if tokens.len() > 1
                    && pos.len() == tokens.len()
                    && pos[0] >= 0
                    && pos[0] as usize == n
                    && pos.iter().enumerate().all(|(i, &p)| p as usize == n + i)
                    && self.history.len() == n
                {
                    self.state.as_mut().unwrap().begin_chunk(tokens.len());
                    self.history.extend_from_slice(tokens);
                    return Ok(());
                }
                // any other shape falls through to the dense reset below
            }
        }
        // Dense recompute: ONE fresh state per forward (engine.rs seam contract;
        // Dsv4State::new(n_layer, window_k_dim, comp_row_dim, n_tokens)).
        // N3-3 Step 2: hot slot-keeping with the real sliding window
        // (cfg.n_swa, 128) and first-token sink pinning.
        self.state = Some(Dsv4State::with_dtype_window(
            self.cfg.n_layer,
            self.cfg.n_embd_head,    // window K row width (512 real model)
            self.cfg.comp_row_dim(), // n_embd_head + indexer_head_size (640)
            tokens.len(),
            self.kv_dtype,
            self.cfg.n_rot,
            1, // n_sink: first-token attention sink
            self.cfg.n_swa,
        ));
        self.history.clear();
        self.history.extend_from_slice(tokens);
        Ok(())
    }

    fn end_forward(&mut self) {
        if let Some(st) = self.state.as_mut() {
            st.commit_chunk();
        }
    }

    fn engram_inject(
        &mut self,
        w: &mut dyn WeightSource,
        il: usize,
        inp: &[f32],
        tokens: &[u32],
        pos: &[i64],
    ) -> Result<Vec<f32>, EngineError> {
        let e = self.hp.engram_index(il);
        if e < 0 {
            return Err(shape_err(format!(
                "wired: layer {il} is not a PLE layer (engram_index -1)"
            )));
        }
        let n_embd = self.hp.n_embd;
        let hc = self.hp.hc_mult;
        let nt = tokens.len();
        if inp.len() != n_embd * hc * nt {
            return Err(shape_err(format!(
                "wired engram(layer {il}): inp len {} != {n_embd}*{hc}*{nt}",
                inp.len()
            )));
        }
        let n_cols = self.hp.ple_n_cols();
        let n_prev = self.hp.ple_ngram_size - 1;

        // 1. row ids: the 4-gram rolling hash (deepseek41.cpp:242-280, ported
        //    100%-exact in crate::engram).
        //    DENSE: `prev[i*(n_gram-1)+j]` = the token id at position
        //    i-(n_gram-1)+j; DEAD-fill where the source position is negative
        //    (never read by hash — engram.rs contract).
        //    STREAMING single-token step (N2-1): the step call only carries
        //    the NEW token, so the n-gram window comes from the retained
        //    history. `EngramHash::hash` is a pure per-row function of
        //    (tokens[i], pos[i], prev row i), so hashing JUST the new token
        //    with the contract prev window yields ids bit-identical to the
        //    dense run's row for that position.
        let (ids, n_id_rows): (Vec<i32>, usize) = if self.streaming
            && tokens.len() == 1
            && pos.len() == 1
        {
            let p = pos[0];
            if p < 0
                || self.history.len() != p as usize + 1
                || self.history[p as usize] != tokens[0]
            {
                return Err(shape_err(format!(
                    "wired engram(layer {il}): streaming history desync (len {}, pos {p}, token {})",
                    self.history.len(),
                    tokens[0]
                )));
            }
            // prev[0*n_prev + j] = token id at position p - n_prev + j
            // (DEAD where the source position is negative — engram.rs
            // contract; the hash pads blocked shifts itself).
            let prev: Vec<i64> = (0..n_prev)
                .map(|j| {
                    let src = p - n_prev as i64 + j as i64;
                    if src >= 0 {
                        self.history[src as usize] as i64
                    } else {
                        DEAD
                    }
                })
                .collect();
            let mut ids_one = vec![0i32; n_cols];
            self.eh
                .hash(e as usize, &[tokens[0] as i64], &[p], &prev, &mut ids_one);
            (ids_one, 1)
        } else {
            let toks: Vec<i64> = tokens.iter().map(|&t| t as i64).collect();
            let mut prev = vec![DEAD; nt * n_prev];
            // Chunked prefill: n-gram windows span chunk boundaries, so
            // draw `prev` from the retained history when it covers the
            // whole chunk (begin_forward extended it with this chunk).
            let use_history = pos[0] >= 0
                && self.history.len() == pos[nt - 1] as usize + 1
                && self.history[pos[0] as usize..] == tokens[..];
            for i in 0..nt {
                for j in 0..n_prev {
                    let src = pos[i] - n_prev as i64 + j as i64;
                    if src >= 0 {
                        if use_history {
                            prev[i * n_prev + j] = self.history[src as usize] as i64;
                        } else if src >= pos[0] {
                            prev[i * n_prev + j] = toks[(src - pos[0]) as usize];
                        }
                    }
                }
            }
            let mut ids = vec![0i32; nt * n_cols];
            self.eh.hash(e as usize, &toks, pos, &prev, &mut ids);
            (ids, nt)
        };

        // 2. D1 gather (deepseek41.cpp:1011-1012): rows [rows_dim, n_id_rows]
        //    column-major — the exact reshape the oracle applies.
        let rows_dim = self.hp.ple_head_dim * n_cols;
        let mut rows = vec![0.0f32; rows_dim * n_id_rows];
        {
            let EngramIo { spec, read, direct } = &mut self.engram;
            // N2-1 Step 2: batched D1 gather — ALL planned page ranges in
            // ONE overlapped Direct I/O batch (the handle's QD48 window).
            // No handle (lib unavailable / open failed) OR a batch I/O
            // failure falls back to the sequential pread loop: identical
            // bytes, slow-but-correct (MacSeek principle).
            let batched = match direct {
                Some(file) => {
                    let mut cb = move |ranges: &[(u64, usize)], bufs: &mut [Vec<u8>]| {
                        // seam length type usize (brief-locked); DirectIoFile
                        // takes u64 (brief-locked) — convert (<=48 ranges).
                        let jobs: Vec<(u64, u64)> =
                            ranges.iter().map(|&(o, l)| (o, l as u64)).collect();
                        file.read_batch(&jobs, bufs)
                    };
                    match gather_engram_rows_batched(&ids, n_cols, spec, &mut cb, &mut rows) {
                        Ok(()) => true,
                        Err(e) => {
                            eprintln!(
                                "wired engram(layer {il}): batched gather failed ({e}) — falling back to sequential pread"
                            );
                            false
                        }
                    }
                }
                None => false,
            };
            if !batched {
                // `read: &mut Box<dyn FnMut...>` — std implements FnMut for
                // `Box<F: FnMut>` and for `&mut F`, satisfying the
                // `R: FnMut + Sized` bound of `gather_engram_rows`.
                gather_engram_rows(&ids, n_cols, spec, read, &mut rows, &mut self.scratch)
                    .map_err(|e| shape_err(format!("wired engram(layer {il}): {e}")))?;
            }
        }

        // 3. engram_kv (Q6_K [6144, 25600] → matmul view 25600 rows × 6144
        //    cols; deepseek41.cpp:552) + engram_gate (F32 [5120, 4]).
        let kv_name = lname(il, "engram_kv.weight");
        let kv_qt = w.quant_of(&kv_name)?;
        // Cache the immutable 128.8 MiB kv tensor per PLE layer (first
        // use reads it; every later token borrows the cached bytes).
        if let std::collections::hash_map::Entry::Vacant(e) = self.kv_cache.entry(il) {
            e.insert(w.read_bytes(&kv_name)?);
        }
        let kv_bytes: &[u8] = &self.kv_cache[&il];
        let n_kv = (hc + 1) * n_embd;
        if !rows_dim.is_multiple_of(kv_qt.block_elems())
            || kv_bytes.len() != n_kv * (rows_dim / kv_qt.block_elems() * kv_qt.block_bytes())
        {
            return Err(shape_err(format!(
                "wired engram(layer {il}): {kv_name} {} bytes != {n_kv} rows x {rows_dim} cols ({})",
                kv_bytes.len(),
                kv_qt.name()
            )));
        }
        let egate = f32_vec(w, &lname(il, "engram_gate.weight"), n_embd * hc)?;

        // 4. inject (deepseek41.cpp:555-574). keep = None: the oracle's
        //    per-token keep is 1.0 for every text token (deepseek41.cpp:385-
        //    393) and x1.0 is exact — see the module header.
        let cfg = EngramInjectCfg {
            n_embd,
            hc,
            nt,
            rows_dim,
            eps: self.hp.norm_rms_eps,
        };
        let mut x = inp.to_vec();
        engram_inject(&mut x, &rows, kv_qt, kv_bytes, &egate, None, &cfg)
            .map_err(|e| shape_err(format!("wired engram(layer {il}): {e}")))?;
        Ok(x)
    }

    fn attention41(
        &mut self,
        w: &mut dyn WeightSource,
        il: usize,
        cur: &[f32],
        _tokens: &[u32],
        pos: &[i64],
    ) -> Result<Vec<f32>, EngineError> {
        let n_embd = self.cfg.n_embd;
        let nt = pos.len();
        if cur.len() != n_embd * nt {
            return Err(shape_err(format!(
                "wired attention(layer {il}): cur len {} != {n_embd}*{nt}",
                cur.len()
            )));
        }
        let state = self.state.as_mut().ok_or_else(|| {
            shape_err(format!(
                "wired: attention41(layer {il}) before begin_forward — no Dsv4State"
            ))
        })?;
        let aw = load_attn_weights(w, &self.cfg, &self.routing, il)?;
        // N2-1 incremental step: streaming mode + single token → append-only
        // cached-key path (BIT-IDENTICAL to the dense last position; see
        // build_attention41_step's contract).
        if self.streaming && pos.len() == 1 && cur.len() == n_embd {
            let mut out = vec![0.0f32; n_embd];
            build_attention41_step(
                &self.cfg,
                &self.routing,
                il,
                cur,
                pos[0] as i32,
                &aw,
                state,
                &mut out,
            )
            .map_err(|e| shape_err(format!("wired attention-step(layer {il}): {e}")))?;
            self.accumulate_kv_stats();
            return Ok(out);
        }
        // dense single-sequence recompute: positions are 0..nt-1 (i64 → i32)
        let pos_i32: Vec<i32> = pos.iter().map(|&p| p as i32).collect();
        let mut out = vec![0.0f32; n_embd * nt];
        build_attention41(
            &self.cfg,
            &self.routing,
            il,
            cur,
            &pos_i32,
            &aw,
            state,
            &mut out,
        )
        .map_err(|e| shape_err(format!("wired attention(layer {il}): {e}")))?;
        self.accumulate_kv_stats();
        Ok(out)
    }

    /// N3-1 Step 3: fused attention decode step. When every projection the
    /// step uses is device-resident, the A+/A2/B sub-blocks run on the
    /// global DenseStream (the engine's deferred HC-attn gemv is folded
    /// into A+ — ONE sync). Otherwise the legacy step runs UNCHANGED and the
    /// HC row is produced by a single fused gemv first, so the region never
    /// carries a stale item and the caller always gets its row back.
    #[allow(clippy::too_many_arguments)]
    fn attention41_fused(
        &mut self,
        w: &mut dyn WeightSource,
        il: usize,
        cur: &[f32],
        _tokens: &[u32],
        pos: &[i64],
        hc_attn: Option<(beast_ffi::cuda::DeviceTensor, Vec<f32>)>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), EngineError> {
        let n_embd = self.cfg.n_embd;
        let nt = pos.len();
        if cur.len() != n_embd * nt {
            return Err(shape_err(format!(
                "wired attention-fused(layer {il}): cur len {} != {n_embd}*{nt}",
                cur.len()
            )));
        }
        let state = self.state.as_mut().ok_or_else(|| {
            shape_err(format!(
                "wired: attention41_fused(layer {il}) before begin_forward — no Dsv4State"
            ))
        })?;
        let aw = load_attn_weights(w, &self.cfg, &self.routing, il)?;
        if self.streaming && pos.len() == 1 && cur.len() == n_embd {
            if attention_step_fusion_ready(&aw) {
                let mut out = vec![0.0f32; n_embd];
                let hc_row = build_attention41_step_fused(
                    &self.cfg,
                    &self.routing,
                    il,
                    cur,
                    pos[0] as i32,
                    &aw,
                    state,
                    &mut out,
                    hc_attn,
                )
                .map_err(|e| shape_err(format!("wired attention-fused-step(layer {il}): {e}")))?;
                self.accumulate_kv_stats();
                return Ok((out, hc_row));
            }
            // Fallback: legacy step + the HC row via one fused gemv.
            let hc_row = fused_hc_row(il, hc_attn)?;
            let mut out = vec![0.0f32; n_embd];
            build_attention41_step(
                &self.cfg,
                &self.routing,
                il,
                cur,
                pos[0] as i32,
                &aw,
                state,
                &mut out,
            )
            .map_err(|e| shape_err(format!("wired attention-fused-fallback(layer {il}): {e}")))?;
            self.accumulate_kv_stats();
            return Ok((out, hc_row));
        }
        // nt > 1 reaching the fused seam is a caller bug (the engine only
        // dispatches fused at nt == 1) — run the dense path unchanged.
        let hc_row = fused_hc_row(il, hc_attn)?;
        let pos_i32: Vec<i32> = pos.iter().map(|&p| p as i32).collect();
        let mut out = vec![0.0f32; n_embd * nt];
        build_attention41(
            &self.cfg,
            &self.routing,
            il,
            cur,
            &pos_i32,
            &aw,
            state,
            &mut out,
        )
        .map_err(|e| shape_err(format!("wired attention-fused-dense(layer {il}): {e}")))?;
        self.accumulate_kv_stats();
        Ok((out, hc_row))
    }
}

/// N3-1 Step 3: the engine's deferred HC-attn mixes gemv as a single fused
/// sub-block (fallback path: the projections are not fusion-ready). `None`
/// passes through.
fn fused_hc_row(
    il: usize,
    hc_attn: Option<(beast_ffi::cuda::DeviceTensor, Vec<f32>)>,
) -> Result<Option<Vec<f32>>, EngineError> {
    let Some((dev, col)) = hc_attn else {
        return Ok(None);
    };
    let mut row = vec![0.0f32; crate::hc::HC_MIX_DIM];
    beast_ffi::cuda::with_dense_stream(|s| {
        s.run(
            &[beast_ffi::cuda::Item { w: &dev, x: &col }],
            &mut [&mut row],
        )
    })
    .map_err(|e| shape_err(format!("wired fused hc row(layer {il}): {e}")))?;
    Ok(Some(row))
}

/// N3-1 Step 3: fusion readiness of one layer's attention step — every
/// projection the step uses must be device-resident (`idx_k` is exempt: it
/// fires only at comp-group boundaries as a rare single legacy call).
fn attention_step_fusion_ready(aw: &AttnWeights) -> bool {
    fn dev_of(m: &QuantMat) -> bool {
        m.dev.is_some()
    }
    dev_of(&aw.wq_a)
        && dev_of(&aw.wq_b)
        && dev_of(&aw.wkv)
        && dev_of(&aw.wo_a)
        && dev_of(&aw.wo_b)
        && aw.comp_wkv.as_ref().is_none_or(dev_of)
        && aw.comp_wgate.as_ref().is_none_or(dev_of)
        && aw.idx_qb.as_ref().is_none_or(dev_of)
        && aw.idx_proj.as_ref().is_none_or(dev_of)
}

// ---------------------------------------------------------------------------
// Tests — mock-layer wiring (synthetic weights + fake engram I/O). The math
// itself is covered by attention.rs / engram_inject.rs / engram.rs; these
// tests verify the ADAPTER: weight loading (names/shapes/types), state
// lifecycle, pos conversion, the engram hash+gather+inject orchestration.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram_inject::{plan_engram_preads, D1_PAGE};
    use crate::quant::QuantType;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    // ------------------------------------------- mock geometry (tiny attn)
    //
    // n_layer=4, n_embd=8, neh=8, n_rot=4, qlr=4, n_head=2 (MQA), o_groups=2,
    // o_lora_rank=2, n_swa=2, indexer 2x8, top_k=2, cand_src=2 (bs 2, 2
    // blocks), ratios [0,0,2,2]: layer 2 = kv+indexer source, layer 3 = its
    // consumer. PLE [1,2] → modules 0,1; ngram 4, heads 2 → n_cols 6;
    // ple_head_dim 8 → rows_dim 48; hc 4 → n_kv 40.

    fn mock_hp() -> Deepseek41Hparams {
        Deepseek41Hparams {
            n_layer: 4,
            n_embd: 8,
            n_embd_out: 32,
            ple_head_dim: 8,
            n_vocab: 16,
            n_head: 2,
            n_head_kv: 1,
            n_embd_head: 8,
            n_rot: 4,
            q_lora_rank: 4,
            o_groups: 2,
            o_lora_rank: 2,
            n_swa: 2,
            norm_rms_eps: 1e-20,
            context_length: 64,
            compress_ratios: vec![0, 0, 2, 2, 1, 1],
            compress_rope_freq_base: 160000.0,
            kv_source_layers: vec![2],
            indexer_source_layers: vec![2],
            indexer_top_k: 2,
            indexer_n_head: 2,
            indexer_head_size: 8,
            indexer_cand_src: 2,
            indexer_cand_topk_blocks: 2,
            indexer_cand_block_size: 2,
            rope_freq_base: 10000.0,
            rope_scaling_factor: 16.0,
            rope_orig_ctx: 65536,
            rope_beta_fast: 32.0,
            rope_beta_slow: 1.0,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_sinkhorn_iters: 20,
            n_expert: 4,
            n_expert_used: 2,
            n_expert_shared: 1,
            n_ff_exp: 8,
            expert_weights_norm: true,
            expert_weights_scale: 1.5,
            expert_gating_func: 4,
            ple_layers: vec![1, 2],
            ple_ngram_size: 4,
            ple_heads_per_ngram: 2,
            // module 0 ids in [500,1500), module 1 in [2500,3500): disjoint
            // page ranges so the two modules' gathers are distinguishable.
            ple_head_offsets: vec![500; 6].into_iter().chain(vec![2500; 6]).collect(),
            ple_head_vocab_sizes: vec![1000; 12],
            ple_layer_multipliers: vec![
                1_000_003, 1_000_033, 1_000_993, 7, 2_000_003, 2_000_033, 2_000_993, 11,
            ],
            engram_pad_id: 2,
            engram_token_map: vec![10, 20, 30, 40, 50, 60, 70, 80],
            swiglu_clamp_exp: vec![10.0; 4],
            swiglu_clamp_shexp: vec![10.0; 4],
            tok_model: "gpt2".into(),
            tok_pre: String::new(),
            tok_tokens: vec![],
            tok_merges: vec![],
            tok_scores: vec![],
            tok_token_types: vec![],
            bos_id: 0,
            eos_id: 5,
            padding_id: 0,
            add_bos: false,
            add_eos: false,
        }
    }

    // ------------------------------------------------------- mock weights

    fn fill(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed as usize * 11) % 19) as f32 - 9.0) * 0.01)
            .collect()
    }

    fn f32_le(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    /// Little-endian f32 slice (mock F32 tensors).
    fn le_f32s(b: &[u8]) -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    struct MockW {
        hp: Deepseek41Hparams,
        /// name → (quant, raw bytes); all mock tensors are F32.
        t: HashMap<String, (QuantType, Vec<u8>)>,
    }

    impl MockW {
        fn new() -> Self {
            Self {
                hp: mock_hp(),
                t: HashMap::new(),
            }
        }
        fn put_mat(&mut self, name: &str, rows: usize, cols: usize, seed: u32) {
            let v = fill(rows * cols, seed);
            self.t
                .insert(name.to_string(), (QuantType::F32, f32_le(&v)));
        }
        fn put_vec(&mut self, name: &str, n: usize, seed: u32) {
            self.put_mat(name, n, 1, seed);
        }
        fn f32_of(&self, name: &str) -> Vec<f32> {
            let (_, b) = &self.t[name];
            le_f32s(b)
        }
        /// Base attention tensors for any layer (mock dims: qlr 4, neh 8,
        /// n_embd 8, n_head 2, og*olr 4, hpg*neh 8).
        fn put_attn_base(&mut self, il: usize) {
            let p = |s: &str| lname(il, s);
            self.put_mat(&p("attn_q_a.weight"), 4, 8, 1);
            self.put_vec(&p("attn_q_a_norm.weight"), 4, 2);
            self.put_mat(&p("attn_q_b.weight"), 16, 4, 3);
            self.put_mat(&p("attn_kv.weight"), 8, 8, 4);
            self.put_vec(&p("attn_kv_a_norm.weight"), 8, 5);
            self.put_vec(&p("attn_sinks.weight"), 2, 6);
            self.put_mat(&p("attn_output_a.weight"), 4, 8, 7);
            self.put_mat(&p("attn_output_b.weight"), 8, 4, 8);
        }
        /// Indexer-source extras (idx_qb/proj) — topk-source layers.
        fn put_idx_source(&mut self, il: usize) {
            self.put_mat(&lname(il, "indexer.attn_q_b.weight"), 16, 4, 14);
            self.put_mat(&lname(il, "indexer.proj.weight"), 2, 8, 15);
        }
        /// kv-source extras (compressor + indexer k) — layer 2 (ratio 2).
        fn put_kv_source(&mut self, il: usize) {
            self.put_mat(&lname(il, "attn_compressor_kv.weight"), 8, 8, 9);
            self.put_mat(&lname(il, "attn_compressor_gate.weight"), 8, 8, 10);
            self.put_vec(&lname(il, "attn_compressor_norm.weight"), 8, 11);
            self.put_mat(&lname(il, "indexer.attn_k.weight"), 8, 8, 12);
            self.put_vec(&lname(il, "indexer.k_norm.weight"), 8, 13);
            self.put_idx_source(il);
        }
        /// Engram weights for PLE layer `il` (kv 40x48, gate 32).
        fn put_engram(&mut self, il: usize) {
            self.put_mat(&lname(il, "engram_kv.weight"), 40, 48, 50 + il as u32);
            self.put_vec(&lname(il, "engram_gate.weight"), 32, 60 + il as u32);
        }
    }

    impl WeightSource for MockW {
        fn hparams(&self) -> &Deepseek41Hparams {
            &self.hp
        }
        fn quant_of(&self, name: &str) -> Result<QuantType, EngineError> {
            self.t
                .get(name)
                .map(|(q, _)| *q)
                .ok_or_else(|| shape_err(format!("mock: no tensor {name:?}")))
        }
        fn read_bytes(&mut self, name: &str) -> Result<Vec<u8>, EngineError> {
            self.t
                .get(name)
                .map(|(_, b)| b.clone())
                .ok_or_else(|| shape_err(format!("mock: no tensor {name:?}")))
        }
        fn read_f32(&mut self, name: &str) -> Result<Vec<f32>, EngineError> {
            let (q, b) = self
                .t
                .get(name)
                .cloned()
                .ok_or_else(|| shape_err(format!("mock: no tensor {name:?}")))?;
            assert_eq!(q, QuantType::F32);
            Ok(le_f32s(&b))
        }
        fn read_expert(
            &mut self,
            name: &str,
            expert: usize,
            n_experts: usize,
        ) -> Result<Vec<u8>, EngineError> {
            let (_, b) = self
                .t
                .get(name)
                .cloned()
                .ok_or_else(|| shape_err(format!("mock: no tensor {name:?}")))?;
            if n_experts == 0 || b.is_empty() || b.len() % n_experts != 0 {
                return Err(shape_err(format!(
                    "mock: read_expert {name}: bad geometry (len {} / n_experts {n_experts})",
                    b.len()
                )));
            }
            let stride = b.len() / n_experts;
            let start = expert * stride;
            if start + stride > b.len() {
                return Err(shape_err(format!(
                    "mock: read_expert {name}: expert {expert} slab OOB"
                )));
            }
            Ok(b[start..start + stride].to_vec())
        }
    }

    // ------------------------------------------------------- fake engram io

    const FAKE_ROWS: u64 = 4000;
    const FAKE_ROW_BYTES: usize = 32; // F32 x 8 elems

    /// Recorded `(offset, len)` pread log (shared with the fake reader).
    type CallLog = Rc<RefCell<Vec<(u64, usize)>>>;

    /// Deterministic fake shard bytes: finite small F32 values (random bytes
    /// reinterpreted as F32 can carry NaN/Inf, which would poison the inject
    /// math the tests assert finite).
    fn fake_table() -> Vec<u8> {
        let mut s = 0x9E3779B97F4A7C15u64;
        let mut out = Vec::with_capacity(FAKE_ROWS as usize * FAKE_ROW_BYTES);
        for _ in 0..FAKE_ROWS as usize * FAKE_ROW_BYTES / 4 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = ((s >> 33) as f32 / 8_388_608.0) - 0.5;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// (EngramIo, recorded pread offsets, table copy for test-side checks).
    fn fake_io() -> (EngramIo, CallLog, Vec<u8>) {
        let data = fake_table();
        let calls: CallLog = Rc::new(RefCell::new(Vec::new()));
        let spec = EngramTableSpec {
            qt: QuantType::F32,
            row_elems: 8,
            table_offset: 0,
            n_table_rows: FAKE_ROWS,
        };
        let rec = Rc::clone(&calls);
        let tbl = data.clone();
        let read = move |off: u64, buf: &mut [u8]| -> io::Result<()> {
            rec.borrow_mut().push((off, buf.len()));
            if off as usize + buf.len() > tbl.len() {
                return Err(io::Error::other("fake table oob"));
            }
            buf.copy_from_slice(&tbl[off as usize..off as usize + buf.len()]);
            Ok(())
        };
        (
            EngramIo {
                spec,
                read: Box::new(read),
                direct: None,
            },
            calls,
            data,
        )
    }

    fn mock_backend() -> WiredBackend {
        let (io, _, _) = fake_io();
        WiredBackend::assemble(mock_hp(), io).expect("assemble mock")
    }

    /// The test-side engram hash: field-by-field literal (independent of
    /// `engram_hash_from_hp` — if the adapter's field mapping diverges, the
    /// outputs below diverge). Mirrors `EngramHash::from_meta`'s mapping.
    fn test_eh() -> EngramHash {
        EngramHash {
            n_gram: 4,
            n_head: 2,
            n_cols: 6,
            pad: 30, // token_map[engram_pad_id = 2]
            mult: vec![
                1_000_003, 1_000_033, 1_000_993, 7, 2_000_003, 2_000_033, 2_000_993, 11,
            ],
            primes: vec![1000; 12],
            offs: vec![500; 6].into_iter().chain(vec![2500; 6]).collect(),
            token_map: vec![10, 20, 30, 40, 50, 60, 70, 80],
        }
    }

    /// The `prev` window per the engram.rs contract: prev[i*3+j] = token id
    /// at position i-3+j, DEAD where the source position is negative.
    fn test_prev(tokens: &[i64]) -> Vec<i64> {
        let n = tokens.len();
        let mut prev = vec![DEAD; n * 3];
        for i in 0..n {
            for j in 0..3 {
                let src = i as i64 - 3 + j as i64;
                if src >= 0 {
                    prev[i * 3 + j] = tokens[src as usize];
                }
            }
        }
        prev
    }

    fn pos_i32(n: usize) -> Vec<i32> {
        (0..n as i32).collect()
    }

    fn pos_i64(n: usize) -> Vec<i64> {
        (0..n as i64).collect()
    }

    // ------------------------------------------------- 1. state lifecycle

    #[test]
    fn begin_forward_resets_state() {
        let mut b = mock_backend();
        assert!(b.state.is_none(), "no state before begin_forward");
        SublayerBackend::begin_forward(&mut b, &[1, 2, 3], &[0, 1, 2]).unwrap();
        assert_eq!(b.state.as_ref().unwrap().n_tokens(), 3);
        // a second forward REPLACES the state (dense recompute: pure function
        // of the tokens)
        SublayerBackend::begin_forward(&mut b, &[1, 2, 3, 4, 5], &[0, 1, 2, 3, 4]).unwrap();
        assert_eq!(b.state.as_ref().unwrap().n_tokens(), 5);
    }

    // N3-4 regression: streaming from scratch (no dense prefill — the
    // Stage-2 split path) must initialize an EMPTY state (n_tokens = 0),
    // not the dense-reset seeding (n_tokens = tokens.len() = 1), which
    // broke the streaming append invariant on pos 0 ("step pos 0 !=
    // state.n_tokens 1"). Positions advance monotonically 0,1,2,3,4 with
    // commit_step firing at the start of each subsequent call.
    #[test]
    fn streaming_from_scratch_advances_monotonically() {
        let mut b = mock_backend();
        b.set_streaming(true);
        for pos in 0..5usize {
            SublayerBackend::begin_forward(&mut b, &[10 + pos as u32], &[pos as i64]).unwrap();
            // During a step n_tokens stays at the step's position; the
            // commit lands at the START of the next call.
            assert_eq!(
                b.state.as_ref().unwrap().n_tokens(),
                pos,
                "n_tokens after begin_forward(pos={pos})"
            );
            assert_eq!(b.history.len(), pos + 1, "history after pos={pos}");
        }
        // Restart at pos 0 (new sequence): fresh empty state, no error.
        SublayerBackend::begin_forward(&mut b, &[42], &[0]).unwrap();
        assert_eq!(b.state.as_ref().unwrap().n_tokens(), 0);
        assert_eq!(b.history, vec![42]);
    }

    #[test]
    fn attention_before_begin_forward_fails_loud() {
        let mut b = mock_backend();
        let mut w = MockW::new();
        w.put_attn_base(0);
        let err =
            SublayerBackend::attention41(&mut b, &mut w, 0, &[0.0; 8], &[1], &[0]).unwrap_err();
        assert!(matches!(err, EngineError::Shape(_)), "{err:?}");
    }

    // ------------------------------------------- 2. attention: layer 0 (win)

    #[test]
    fn attention_layer0_matches_direct_build_bitwise() {
        let hp = mock_hp();
        let cfg = AttentionConfig::from_hparams(&hp).unwrap();
        let routing = Routing::from_hparams(&hp).unwrap();
        let nt = 3;
        let cur: Vec<f32> = fill(cfg.n_embd * nt, 77);
        let pos = pos_i32(nt);
        let pos64 = pos_i64(nt);
        let toks = vec![1u32; nt];

        // adapter path
        let mut w = MockW::new();
        w.put_attn_base(0);
        let mut b = mock_backend();
        SublayerBackend::begin_forward(&mut b, &toks, &pos64).unwrap();
        let out =
            SublayerBackend::attention41(&mut b, &mut w, 0, &cur, &toks, &pos64).expect("layer 0");
        assert_eq!(out.len(), cfg.n_embd * nt);
        assert!(out.iter().all(|v| v.is_finite()));
        // window K stored in the (reset) state
        assert!(b.state.as_ref().unwrap().window_k(0).is_some());

        // direct path: same weights built by hand from the same mock bytes
        let aw = AttnWeights {
            wq_a: QuantMat {
                ty: QuantType::F32,
                bytes: w.t["blk.0.attn_q_a.weight"].1.clone(),
                n_rows: 4,
                n_cols: 8,
                dev: None,
            },
            q_a_norm: w.f32_of("blk.0.attn_q_a_norm.weight"),
            wq_b: QuantMat {
                ty: QuantType::F32,
                bytes: w.t["blk.0.attn_q_b.weight"].1.clone(),
                n_rows: 16,
                n_cols: 4,
                dev: None,
            },
            wkv: QuantMat {
                ty: QuantType::F32,
                bytes: w.t["blk.0.attn_kv.weight"].1.clone(),
                n_rows: 8,
                n_cols: 8,
                dev: None,
            },
            kv_norm: w.f32_of("blk.0.attn_kv_a_norm.weight"),
            sinks: w.f32_of("blk.0.attn_sinks.weight"),
            wo_a: QuantMat {
                ty: QuantType::F32,
                bytes: w.t["blk.0.attn_output_a.weight"].1.clone(),
                n_rows: 4,
                n_cols: 8,
                dev: None,
            },
            wo_b: QuantMat {
                ty: QuantType::F32,
                bytes: w.t["blk.0.attn_output_b.weight"].1.clone(),
                n_rows: 8,
                n_cols: 4,
                dev: None,
            },
            comp_wkv: None,
            comp_wgate: None,
            comp_norm: None,
            idx_k: None,
            idx_k_norm: None,
            idx_qb: None,
            idx_proj: None,
        };
        let mut state2 = Dsv4State::new(hp.n_layer, hp.n_embd_head, cfg.comp_row_dim(), nt);
        let mut out2 = vec![0.0f32; cfg.n_embd * nt];
        build_attention41(&cfg, &routing, 0, &cur, &pos, &aw, &mut state2, &mut out2)
            .expect("direct layer 0");
        // same ops, same order → bit-exact; any adapter shape/type/layout
        // divergence shows up here
        assert_eq!(out, out2, "adapter vs direct build_attention41");
    }

    // ------------------------------- 3. attention: source → consumer chain

    #[test]
    fn attention_source_then_consumer_chain() {
        let nt = 4;
        let cur: Vec<f32> = fill(8 * nt, 200);
        let mut w = MockW::new();
        w.put_attn_base(0);
        w.put_attn_base(2);
        w.put_kv_source(2); // layer 2: kv+indexer source (ratio 2)
        w.put_attn_base(3);
        w.put_idx_source(3); // layer 3: topk consumer of layer 2

        let mut b = mock_backend();
        let pos64 = pos_i64(nt);
        let toks = vec![1u32; nt];
        SublayerBackend::begin_forward(&mut b, &toks, &pos64).unwrap();

        let o0 = SublayerBackend::attention41(&mut b, &mut w, 0, &cur, &toks, &pos64).unwrap();
        assert!(o0.iter().all(|v| v.is_finite()));

        let o2 = SublayerBackend::attention41(&mut b, &mut w, 2, &cur, &toks, &pos64).unwrap();
        assert!(o2.iter().all(|v| v.is_finite()));
        {
            let st = b.state.as_ref().unwrap();
            // 4 tokens / ratio 2 → 2 completed comp rows at source 2
            assert_eq!(st.comp_n_rows(2), 2);
            // top-k: min(n_comp=2, indexer_top_k=2) = 2, per token
            assert_eq!(st.topk_k(2), 2);
            assert!(st.topk(2).is_some());
            // level-1 cand blocks at cand_src == 2: n_blk = ceil(2/2) = 1
            assert_eq!(st.cand_k(), 1);
            assert!(st.cand_sel().is_some());
        }

        // layer 3 reads layer 2's comp rows + top-k (consumer path)
        let o3 = SublayerBackend::attention41(&mut b, &mut w, 3, &cur, &toks, &pos64).unwrap();
        assert_eq!(o3.len(), 8 * nt);
        assert!(o3.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn attention_rejects_wrong_cur_len() {
        let mut b = mock_backend();
        let mut w = MockW::new();
        w.put_attn_base(0);
        SublayerBackend::begin_forward(&mut b, &[1, 2], &[0, 1]).unwrap();
        let err = SublayerBackend::attention41(&mut b, &mut w, 0, &[0.0; 5], &[1, 2], &[0, 1])
            .unwrap_err();
        assert!(matches!(err, EngineError::Shape(_)), "{err:?}");
    }

    // ------------------------------------------------ 4. engram orchestration

    #[test]
    fn engram_inject_matches_direct_orchestration_bitwise() {
        let hp = mock_hp();
        let tokens = [5u32, 6, 7];
        let pos = [0i64, 1, 2];
        let n_embd = hp.n_embd;
        let hc = hp.hc_mult;
        let nt = tokens.len();
        let inp: Vec<f32> = fill(n_embd * hc * nt, 9);

        let mut w = MockW::new();
        w.put_engram(1);
        let (io, calls, data) = fake_io();
        let mut b = WiredBackend::assemble(hp.clone(), io).expect("assemble");

        let out = SublayerBackend::engram_inject(&mut b, &mut w, 1, &inp, &tokens, &pos)
            .expect("engram layer 1");
        assert_eq!(out.len(), n_embd * hc * nt);
        assert!(out.iter().all(|v| v.is_finite()));
        assert_ne!(out, inp, "injection must change the residual");

        // --- expected: independent orchestration over the verified primitives
        // ids: test-side EngramHash (literal) + the contract prev window
        let toks: Vec<i64> = tokens.iter().map(|&t| t as i64).collect();
        let prev = test_prev(&toks);
        let eh = test_eh();
        let mut ids = vec![0i32; nt * eh.n_cols];
        eh.hash(0, &toks, &pos, &prev, &mut ids);
        // the adapter must have gathered exactly these ids: its recorded
        // pread offsets == the plan for `ids`
        let expect_plan = plan_engram_preads(&ids, 0, FAKE_ROW_BYTES as u64, FAKE_ROWS).unwrap();
        let expect_offsets: Vec<u64> = expect_plan.iter().map(|&(s, _)| s).collect();
        let got_offsets: Vec<u64> = calls.borrow().iter().map(|&(o, _)| o).collect();
        assert_eq!(got_offsets, expect_offsets, "pread offsets pin the row ids");

        // rows: test-side gather over the same table bytes
        let spec = EngramTableSpec {
            qt: QuantType::F32,
            row_elems: 8,
            table_offset: 0,
            n_table_rows: FAKE_ROWS,
        };
        let mut rows = vec![0.0f32; eh.n_cols * 8 * nt];
        let mut scratch = Vec::new();
        let tbl = &data;
        let mut read = |off: u64, buf: &mut [u8]| -> io::Result<()> {
            buf.copy_from_slice(&tbl[off as usize..off as usize + buf.len()]);
            Ok(())
        };
        gather_engram_rows(&ids, eh.n_cols, &spec, &mut read, &mut rows, &mut scratch).unwrap();

        // direct inject with the same weights
        let kv_bytes = w.t["blk.1.engram_kv.weight"].1.clone();
        let egate = w.f32_of("blk.1.engram_gate.weight");
        let cfg = EngramInjectCfg {
            n_embd,
            hc,
            nt,
            rows_dim: hp.ple_head_dim * eh.n_cols,
            eps: hp.norm_rms_eps,
        };
        let mut want = inp.clone();
        engram_inject(
            &mut want,
            &rows,
            QuantType::F32,
            &kv_bytes,
            &egate,
            None,
            &cfg,
        )
        .unwrap();
        assert_eq!(out, want, "adapter vs direct engram orchestration");
    }

    #[test]
    fn engram_module_index_selects_the_right_mult() {
        // PLE [1, 2]: il 1 → module 0, il 2 → module 1. Same tokens, same
        // geometry → different ids (different mult) → disjoint pread offsets
        // (module 0 ids in [500,1500), module 1 in [2500,3500) by the mock
        // offsets).
        let tokens = [5u32, 6, 7];
        let pos = [0i64, 1, 2];
        let hp = mock_hp();
        let inp: Vec<f32> = fill(hp.n_embd * hp.hc_mult * tokens.len(), 9);

        let mut w = MockW::new();
        w.put_engram(1);
        w.put_engram(2);

        let (io, calls, _) = fake_io();
        let mut b = WiredBackend::assemble(hp, io).expect("assemble");
        SublayerBackend::engram_inject(&mut b, &mut w, 1, &inp, &tokens, &pos).expect("il 1");
        let off0: Vec<u64> = calls.borrow().iter().map(|&(o, _)| o).collect();
        calls.borrow_mut().clear();
        SublayerBackend::engram_inject(&mut b, &mut w, 2, &inp, &tokens, &pos).expect("il 2");
        let off1: Vec<u64> = calls.borrow().iter().map(|&(o, _)| o).collect();

        assert!(!off0.is_empty() && !off1.is_empty());
        assert_ne!(off0, off1, "modules 0/1 must gather different rows");
        // module 0 ids in [500,1500) → bytes [16000,48000); module 1 ids in
        // [2500,3500) → bytes [80000,112000). Page-aligned starts: module 0
        // < page_floor(80000) <= module 1.
        let m1_floor = (2500 * FAKE_ROW_BYTES as u64) & !(D1_PAGE - 1);
        assert!(off0.iter().all(|&o| o < m1_floor));
        assert!(off1.iter().all(|&o| o >= m1_floor));
    }

    #[test]
    fn engram_rejects_non_ple_layer() {
        let mut b = mock_backend();
        let mut w = MockW::new();
        w.put_engram(0);
        let inp = vec![0.0f32; 8 * 4];
        let err = SublayerBackend::engram_inject(&mut b, &mut w, 0, &inp, &[5], &[0]).unwrap_err();
        assert!(matches!(err, EngineError::Shape(_)), "{err:?}");
    }

    #[test]
    fn engram_rejects_wrong_inp_len() {
        let mut b = mock_backend();
        let mut w = MockW::new();
        w.put_engram(1);
        let err =
            SublayerBackend::engram_inject(&mut b, &mut w, 1, &[0.0; 7], &[5], &[0]).unwrap_err();
        assert!(matches!(err, EngineError::Shape(_)), "{err:?}");
    }

    // ------------------------------------- 5. engram hash field-mapping pin

    #[test]
    fn engram_hash_from_hparams_matches_explicit_literal() {
        // The adapter's hparams→EngramHash mapping must produce the SAME ids
        // as the explicit literal (which mirrors EngramHash::from_meta).
        let hp = mock_hp();
        let eh = engram_hash_from_hp(&hp).unwrap();
        let toks: Vec<i64> = vec![5, 6, 7];
        let pos = [0i64, 1, 2];
        let prev = test_prev(&toks);
        let mut a = vec![0i32; 3 * eh.n_cols];
        let mut b = vec![0i32; 3 * eh.n_cols];
        eh.hash(0, &toks, &pos, &prev, &mut a);
        eh.hash(1, &toks, &pos, &prev, &mut b);
        let mut a2 = vec![0i32; 3 * 6];
        let mut b2 = vec![0i32; 3 * 6];
        test_eh().hash(0, &toks, &pos, &prev, &mut a2);
        test_eh().hash(1, &toks, &pos, &prev, &mut b2);
        assert_eq!(a, a2);
        assert_eq!(b, b2);
    }

    // ------------------------- 6. N2-1 streaming backend (bit-exact) -------------------------

    /// Weights for all 4 mock layers (0/1 plain attn, 2 kv+indexer source,
    /// 3 consumer of source 2).
    fn mock_weights_all_layers() -> MockW {
        let mut w = MockW::new();
        w.put_attn_base(0);
        w.put_attn_base(1);
        w.put_attn_base(2);
        w.put_kv_source(2); // compressor + indexer + idx_qb/proj (source)
        w.put_attn_base(3);
        w
    }

    #[test]
    fn streaming_attention_matches_dense_bitwise() {
        // Backend-seam bit-exactness (N2-1): dense 6-token per-layer runs vs
        // streaming (3-token dense prefill + single-token steps 3,4,5 through
        // the SAME SublayerBackend trait). Mock geometry: n_swa = 2 (SWA
        // mask), ratio 2 at source 2 with an ODD prefill (incomplete trailing
        // group → scratch capture across the prefill/step split), cand_src 2.
        let nt_pre = 3;
        let nt = 6;
        let cur_full: Vec<f32> = fill(8 * nt, 555);
        let toks: Vec<u32> = (5..5 + nt as u32).collect();

        let mut w = mock_weights_all_layers();

        // dense reference
        let mut bd = mock_backend();
        SublayerBackend::begin_forward(&mut bd, &toks, &pos_i64(nt)).unwrap();
        let mut dense_out: Vec<Vec<f32>> = Vec::new();
        for il in 0..4 {
            let o =
                SublayerBackend::attention41(&mut bd, &mut w, il, &cur_full, &toks, &pos_i64(nt))
                    .unwrap();
            dense_out.push(o);
        }

        // streaming: prefill then steps
        let mut bs = mock_backend();
        bs.set_streaming(true);
        SublayerBackend::begin_forward(&mut bs, &toks[..nt_pre], &pos_i64(nt_pre)).unwrap();
        for il in 0..4 {
            SublayerBackend::attention41(
                &mut bs,
                &mut w,
                il,
                &cur_full[..8 * nt_pre],
                &toks[..nt_pre],
                &pos_i64(nt_pre),
            )
            .unwrap();
        }
        for p in nt_pre..nt {
            SublayerBackend::begin_forward(&mut bs, &[toks[p]], &[p as i64]).unwrap();
            for (il, d) in dense_out.iter().enumerate() {
                let o = SublayerBackend::attention41(
                    &mut bs,
                    &mut w,
                    il,
                    &cur_full[p * 8..(p + 1) * 8],
                    &[toks[p]],
                    &[p as i64],
                )
                .unwrap();
                assert_eq!(
                    o,
                    d[p * 8..(p + 1) * 8],
                    "layer {il} pos {p}: streaming != dense (bitwise)"
                );
            }
        }
        // and a dense forward on the SAME streaming backend still resets and
        // works (the dense path stays available)
        SublayerBackend::begin_forward(&mut bs, &toks, &pos_i64(nt)).unwrap();
        let o = SublayerBackend::attention41(&mut bs, &mut w, 0, &cur_full, &toks, &pos_i64(nt))
            .unwrap();
        assert_eq!(o, dense_out[0]);
    }

    #[test]
    fn streaming_engram_window_matches_dense_last_row() {
        // The streaming engram path derives the n-gram window from the
        // retained history; its injected residual for the step token must be
        // BIT-IDENTICAL to the dense run's last token block.
        let tokens = [5u32, 6, 7, 8];
        let n_embd = 8;
        let hc = 4;
        let blk = n_embd * hc; // per-token residual block
        let inp_full: Vec<f32> = fill(blk * tokens.len(), 9);

        let mut w = MockW::new();
        w.put_engram(1);

        // dense reference (full sequence)
        let (io, _, _) = fake_io();
        let mut bd = WiredBackend::assemble(mock_hp(), io).expect("assemble");
        let out_dense =
            SublayerBackend::engram_inject(&mut bd, &mut w, 1, &inp_full, &tokens, &pos_i64(4))
                .expect("dense engram");

        // streaming: prefill [5,6,7], step token 8 @ pos 3
        let (io, _, _) = fake_io();
        let mut bs = WiredBackend::assemble(mock_hp(), io).expect("assemble");
        bs.set_streaming(true);
        SublayerBackend::begin_forward(&mut bs, &[5, 6, 7], &[0, 1, 2]).unwrap();
        SublayerBackend::begin_forward(&mut bs, &[8], &[3]).unwrap();
        let out_step = SublayerBackend::engram_inject(
            &mut bs,
            &mut w,
            1,
            &inp_full[3 * blk..4 * blk],
            &[8],
            &[3],
        )
        .expect("step engram");

        assert_eq!(
            out_step,
            out_dense[3 * blk..4 * blk],
            "streaming engram != dense last row"
        );
    }

    #[test]
    fn warm_restore_step_matches_dense_bitwise() {
        // N3-3 Step 3: cold streaming prefill (nt=4 — even, so the ratio-2
        // source completes a comp group on the last token) → snapshot
        // save → fresh backend warm restore → single-token step at pos 3
        // must be bit-identical to the dense full-forward last position.
        let nt = 4usize;
        let cur_full: Vec<f32> = fill(8 * nt, 555);
        let toks: Vec<u32> = (5..5 + nt as u32).collect();
        let mut w = mock_weights_all_layers();

        let mut bd = mock_backend();
        SublayerBackend::begin_forward(&mut bd, &toks, &pos_i64(nt)).unwrap();
        let mut dense_out: Vec<Vec<f32>> = Vec::new();
        for il in 0..4 {
            dense_out.push(
                SublayerBackend::attention41(&mut bd, &mut w, il, &cur_full, &toks, &pos_i64(nt))
                    .unwrap(),
            );
        }

        let dir = std::env::temp_dir().join(format!(
            "beast-warm-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let mut bs = mock_backend();
        bs.set_streaming(true);
        bs.set_kv_snapshot(dir.clone(), 77);
        SublayerBackend::begin_forward(&mut bs, &toks, &pos_i64(nt)).unwrap();
        for il in 0..4 {
            SublayerBackend::attention41(&mut bs, &mut w, il, &cur_full, &toks, &pos_i64(nt))
                .unwrap();
        }
        bs.save_kv_snapshot(&toks).unwrap();

        let mut bw = mock_backend();
        bw.set_streaming(true);
        bw.set_kv_snapshot(dir.clone(), 77);
        assert!(bw.try_restore_kv_snapshot(&toks), "warm restore must hit");
        assert_eq!(bw.state.as_ref().unwrap().n_tokens(), nt - 1);
        SublayerBackend::begin_forward(&mut bw, &[toks[3]], &[3]).unwrap();
        for (il, d) in dense_out.iter().enumerate() {
            let o = SublayerBackend::attention41(
                &mut bw,
                &mut w,
                il,
                &cur_full[3 * 8..4 * 8],
                &[toks[3]],
                &[3],
            )
            .unwrap();
            assert_eq!(o, d[3 * 8..4 * 8], "warm layer {il} pos 3 != dense");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_begin_forward_rejects_desync() {
        let mut b = mock_backend();
        b.set_streaming(true);
        SublayerBackend::begin_forward(&mut b, &[1, 2, 3], &[0, 1, 2]).unwrap();
        // step at a position that is neither n_tokens nor n_tokens+1 → dense
        // reset (not an error); then a history-desynced step fails loud.
        SublayerBackend::begin_forward(&mut b, &[9], &[7]).unwrap();
        assert_eq!(b.state.as_ref().unwrap().n_tokens(), 1);
        // force a desync: history says 1 token, next step claims pos 1 but
        // with a token that doesn't match history... pos 1 == n_tokens → OK;
        // instead check the engram desync guard directly:
        b.history.clear();
        let mut w = MockW::new();
        w.put_engram(1);
        let err =
            SublayerBackend::engram_inject(&mut b, &mut w, 1, &[0.0; 32], &[9], &[1]).unwrap_err();
        assert!(matches!(err, EngineError::Shape(_)), "{err:?}");
    }
}
