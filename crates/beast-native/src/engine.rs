//! beast-native engine — bare-metal `deepseek41` forward (N1: scalar reference).
//!
//! MEMORY MODEL (owner-critical, 2026-12-20): the host has 63 GB RAM (40 GB
//! free) for a 280 GiB model, so NOTHING is fully resident. The oracle runs the
//! same way (mmap; Gate-0 prefill = 18.4M page faults). Weight access is
//! LAZY: tensors are pread on demand from the shards (OS page cache handles
//! reuse) and dequantized / matmul'd immediately. The locked design:
//!   - dense per-layer weights (attn / shared / hc / norms / embd / output):
//!     pread on demand (small; ~150 MB/layer)
//!   - routed experts (~146 GiB): streamed per routed token-group (D5
//!     expert-major — see the MoE build; `layer_ffn` below implements it)
//!   - engram table (~126 GiB, shard 6): sparse 4 KiB-page preads, 48 rows per
//!     token (D1 — 192 KiB page-aligned scratch; owned by the engram-inject
//!     agent, reached through the `SublayerBackend` seam below)
//!
//! This module provides:
//!   1. the Engine handle + lazy weight-access layer (tensor lookup by name,
//!      read, dequantize, matmul),
//!   2. the 40-layer FORWARD orchestration (dense-recompute, ENGINE-DESIGN.md
//!      §1/§4): embed → HC×4 → per-layer [engram → hc/attn/norm/attention →
//!      hc_post → hc/ffn_norm/MoE+shared → hc_post → cvec] → final hc_pre →
//!      output_norm → output head, porting the orchestration of the frozen
//!      oracle's `graph::graph` (deepseek41.cpp:949-1247) and delegating the
//!      math to `crate::hc`, `crate::moe`, `crate::quant`, `crate::ops`,
//!   3. the diag emitter (LLAMA_BEAST_DIAG-compatible JSON, matched
//!      field-by-field against artifacts/native/gate0/diag-bench.json and the
//!      oracle emitter llama-beast-telemetry.cpp:252-354),
//!   4. greedy decode helpers (strict `>` first-max argmax; `--ignore-eos`
//!      -inf EOG bias).
//!
//! AGENT SEAMS (TODO(integration)): attention (Agent A, `crate::attention`)
//! and engram inject (Agent B) are being written CONCURRENTLY and did not
//! exist when this file landed. The forward calls them through the
//! `SublayerBackend` trait (below) so it compiles + unit-tests standalone
//! against mocks; `UnwiredBackend` fails loud until the coordinator wires the
//! real modules. See the trait docs for the exact calls to make.
//!
//! Zero-unsafe (ADR-0002); scalar/reference only (no SIMD/AVX-512/CUDA/Metal).

use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::gguf;
use crate::hc;
use crate::loader::{Deepseek41Hparams, LoadError, Model, TensorInfo};
use crate::moe::{self, MoeConfig};
use crate::ops::rmsnorm::{mul_weight_row, rms_norm_row};
use crate::quant::{dense_matmul, dequantize_row, MatmulError, QuantError, QuantType};
use crate::tokenizer::Tokenizer;

/// Engine-level errors (weight access, orchestration shapes, unwired agents).
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Load(#[from] LoadError),
    #[error(transparent)]
    Quant(#[from] QuantError),
    #[error(transparent)]
    Matmul(#[from] MatmulError),
    #[error(transparent)]
    Moe(#[from] moe::MoeError),
    #[error(transparent)]
    Hc(#[from] hc::HcError),
    #[error(transparent)]
    Gguf(#[from] gguf::GgufError),
    #[error(transparent)]
    Tok(#[from] crate::tokenizer::TokError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Stage2(#[from] crate::stage2_client::Stage2Error),
    /// Shape/length invariant violated by the orchestration or a backend.
    #[error("engine: shape error: {0}")]
    Shape(String),
    /// An agent-owned module (attention / engram inject) is not integrated
    /// yet. Fail loud — NEVER silently substitute math (parity contract).
    #[error("engine: NOT WIRED: {0}")]
    NotWired(&'static str),
}

// ---------------------------------------------------------------------------
// Weight access
// ---------------------------------------------------------------------------

pub struct Engine {
    pub model: Model,
    /// The directory the shards were loaded from (for the tokenizer meta read).
    pub model_dir: PathBuf,
    /// N2-2 Step 2: the resident GPU dense stack (VRAM). `None` = the CPU
    /// `quant::matmul` path for every dense matmul (the parity baseline).
    /// Attach with `Engine::attach_gpu_dense` (or `BEAST_NATIVE_NO_GPU_DENSE`).
    pub gpu: Option<crate::gpu::GpuDense>,
    /// N3-2 Step 3: routed-expert slab (32 GiB default; attach with
    /// `Engine::attach_slab`). `None` = engram Direct I/O batch path
    /// (`read_experts_batch`, the `BEAST_NATIVE_NO_SLAB=1` control).
    pub slab: Option<SlabState>,
    /// Immutable small f32 weights (norms/scales/biases, <= 20 KiB each)
    /// cached on first `read_f32`: they were pread + dequantized on
    /// every token per layer (~240 reads/tok). Model constants —
    /// caching cannot change results.
    f32_cache: std::collections::HashMap<String, Vec<f32>>,
}

/// Pre-gate (next-layer router prediction) counters, main-thread only.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PregateStats {
    /// Predicted expert ids issued for a next layer (nt==1 layers).
    pub predicted: u64,
    /// Predicted ids that the next layer actually selected.
    pub hit: u64,
    /// Keys submitted to the async prefetch worker from predictions.
    pub submitted: u64,
    /// Keys consumed from the worker staging cache into the slab.
    pub staged_used: u64,
}

/// N3-2 Step 3 slab state owned by `Engine`: the single-owner `Slab`, the
/// per-shard Direct I/O handles its `DirectIoReader` borrows, and the model
/// dir. Single-owner `&mut self` throughout (see `slab.rs` threading note).
/// The async prefetch worker owns its own handles/thread and never
/// touches the `Slab` directly; it only fills a staging cache.
pub struct SlabState {
    pub slab: crate::slab::Slab,
    pub handles: std::collections::BTreeMap<String, beast_ffi::DirectIoFile>,
    pub dir: PathBuf,
    pub prefetch: Option<crate::slab::PrefetchWorker>,
    /// Layer the pending prediction targets + predicted expert ids.
    pub pregate_target: Option<usize>,
    pub pregate_predicted: Vec<usize>,
    pub pregate_stats: PregateStats,
}

/// Lazy weight access for the forward, so the orchestration is testable with
/// synthetic weights (mock-layer unit tests) and the agent backends can read
/// weights without owning the Engine. `Engine` implements this over the real
/// model; tests implement it over a synthetic tensor map.
pub trait WeightSource {
    /// Hyperparameters (cloned once at forward start by the caller).
    fn hparams(&self) -> &Deepseek41Hparams;
    /// Quant type of a named tensor (table-declared).
    fn quant_of(&self, name: &str) -> Result<QuantType, EngineError>;
    /// Raw (quantized) tensor bytes, GGUF layout (dim0 contiguous).
    fn read_bytes(&mut self, name: &str) -> Result<Vec<u8>, EngineError>;

    /// Byte range `[start, start + len)` of a tensor (pread, no whole-
    /// tensor read). Default: whole-tensor read + slice (mocks/tests
    /// unaffected); `Engine` overrides with a positional read so
    /// `embed` fetches one token column (5 KiB) instead of the whole
    /// 703 MiB `token_embd.weight` on every token.
    fn read_bytes_range(
        &mut self,
        name: &str,
        start: u64,
        len: usize,
    ) -> Result<Vec<u8>, EngineError> {
        let bytes = self.read_bytes(name)?;
        let start = start as usize;
        bytes
            .get(start..start + len)
            .map(|s| s.to_vec())
            .ok_or_else(|| {
                EngineError::Shape(format!(
                    "{name}: range [{start}, {}] past tensor len {}",
                    start + len,
                    bytes.len()
                ))
            })
    }
    /// Dequantized f32 values (length = product of the tensor shape).
    fn read_f32(&mut self, name: &str) -> Result<Vec<f32>, EngineError>;
    /// N2-2 Step 2: the resident GPU dense stack, when attached (Engine
    /// overrides; mocks/tests default to `None` = full CPU path). Dispatch is
    /// per-tensor: `gpu_dense().and_then(|g| g.get(name))` — a `None` handle
    /// means the CPU `quant::matmul` path for that weight.
    fn gpu_dense(&self) -> Option<&crate::gpu::GpuDense> {
        None
    }

    /// Expert-major sparse read (N2-0): the contiguous byte slab of routed
    /// expert `expert` inside the 3-D `[in, out, n_experts]` tensor `name`
    /// (dim2 = expert is the outermost stride, deepseek41.cpp:212, so each
    /// expert is a packed slab of `nbytes / n_experts` bytes at
    /// `expert * stride`). Bit-identical to
    /// `moe::expert_matrix(read_bytes(name), expert, n_rows, n_cols)` — the
    /// stride equals `n_rows * row_bytes` for the packed tensor — so a
    /// consumer sees exactly the bytes the whole-tensor path would have
    /// sliced out. Lets `layer_ffn` read ONLY the selected experts instead of
    /// all 384 (~148 GB/forward at nt=1 -> ~2.28 GiB).
    fn read_expert(
        &mut self,
        name: &str,
        expert: usize,
        n_experts: usize,
    ) -> Result<Vec<u8>, EngineError>;

    /// N2-1 Step 2: batched expert-slab read — the bytes of slabs
    /// `experts[i]` for i in 0..out.len(), in order, into `out[i]` (each
    /// resized to the slab stride by the impl). Semantically IDENTICAL to
    /// looping `read_expert` (same bytes, same order); the Engine override
    /// issues ONE overlapped Direct I/O batch instead of N sequential
    /// preads, and falls back to the loop on ANY I/O-path failure
    /// (slow-but-correct; a forward never fails because of the I/O path
    /// unless the bytes are genuinely unreadable).
    ///
    /// DEFAULT impl = the sequential loop (MockW + all existing tests
    /// unaffected); implementors override when a batched path exists.
    fn read_experts_batch(
        &mut self,
        name: &str,
        experts: &[usize],
        n_experts: usize,
        out: &mut [Vec<u8>],
    ) -> Result<(), EngineError> {
        for (i, &e) in experts.iter().enumerate() {
            out[i] = self.read_expert(name, e, n_experts)?;
        }
        Ok(())
    }

    /// N3-2 Step 3: the routed-expert slab, when attached (Engine only;
    /// mocks default to `None` -> legacy `read_experts_batch` path).
    fn slab_state(&mut self) -> Option<&mut SlabState> {
        None
    }

    /// (shard, offset, nbytes) of a named tensor — slab key material
    /// (offset = tensor.offset + expert * (nbytes / n_experts)).
    fn tensor_meta(&self, name: &str) -> Result<(String, u64, u64), EngineError> {
        let _ = name;
        Err(EngineError::Shape(
            "tensor_meta: not implemented for this WeightSource".into(),
        ))
    }
}

/// Env-free slab-capacity resolution (pure; unit-tested). Precedence:
/// CLI `--slab-gib` > CLI `--slab-gb` > `BEAST_SLAB_GIB` >
/// `BEAST_NATIVE_SLAB_GB` > 32. Unparseable env strings are ignored.
fn resolve_slab_gb_with(
    slab_gib: Option<usize>,
    slab_gb: Option<usize>,
    env_gib: Option<String>,
    env_gb: Option<String>,
) -> usize {
    if let Some(v) = slab_gib {
        return v;
    }
    if let Some(v) = slab_gb {
        return v;
    }
    if let Some(v) = env_gib
        .as_deref()
        .and_then(|s| s.trim().parse::<usize>().ok())
    {
        return v;
    }
    if let Some(v) = env_gb
        .as_deref()
        .and_then(|s| s.trim().parse::<usize>().ok())
    {
        return v;
    }
    32
}

impl Engine {
    /// Load the model handle (tensor table + shard-1 hparams). `validate`
    /// cross-checks the table against the live shard headers.
    pub fn load(model_dir: &Path, table_path: &Path, validate: bool) -> Result<Self, LoadError> {
        let model = Model::load(model_dir, table_path, validate)?;
        Ok(Self {
            model,
            model_dir: model_dir.to_path_buf(),
            gpu: None,
            slab: None,
            f32_cache: std::collections::HashMap::new(),
        })
    }

    /// N2-2 Step 2: attach the resident GPU dense stack (VRAM budgeting:
    /// conservative WDDM headroom max(1 GiB, free/4) + post-upload free-VRAM
    /// verify with shrink-to-reserve; `force_layers` = Some(n) from
    /// `--gpu-dense-layers` / BEAST_NATIVE_GPU_DENSE_LAYERS pins exactly n
    /// layers regardless of the budget query). `BEAST_NATIVE_NO_GPU_DENSE` set
    /// => honest `Unsupported` (the A/B-off baseline). The report carries the
    /// G2-d log fields.
    pub fn attach_gpu_dense(
        &mut self,
        force_layers: Option<usize>,
    ) -> std::io::Result<crate::gpu::GpuReport> {
        self.attach_gpu_dense_limited(force_layers, None)
    }

    /// `attach_gpu_dense` scoped to layers `0..layer_limit` (exclusive),
    /// for split mode (`Some(stage2_start_layer)`): no L>=limit tensors
    /// and no `output.weight` upload — Stage-2 owns those.
    pub fn attach_gpu_dense_limited(
        &mut self,
        force_layers: Option<usize>,
        layer_limit: Option<usize>,
    ) -> std::io::Result<crate::gpu::GpuReport> {
        if crate::gpu::disabled_by_env() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "BEAST_NATIVE_NO_GPU_DENSE set — CPU dense path",
            ));
        }
        let g = crate::gpu::attach_limited(
            &mut self.model,
            crate::gpu::MIN_HEADROOM,
            force_layers,
            layer_limit,
        )?;
        let report = g.report.clone();
        self.gpu = Some(g);
        Ok(report)
    }

    /// Resolve slab capacity in GiB, highest precedence first:
    /// `--slab-gib`, `--slab-gb`, `BEAST_SLAB_GIB`, `BEAST_NATIVE_SLAB_GB`,
    /// else the 32 GiB default. Unparseable env values are ignored.
    /// Pure apart from env reads (unit-tested via the CLI/env-free
    /// `resolve_slab_gb_with` below).
    pub fn resolve_slab_gb(slab_gib: Option<usize>, slab_gb: Option<usize>) -> usize {
        resolve_slab_gb_with(
            slab_gib,
            slab_gb,
            std::env::var("BEAST_SLAB_GIB").ok(),
            std::env::var("BEAST_NATIVE_SLAB_GB").ok(),
        )
    }

    /// N3-2 Step 3: attach the routed-expert slab. Capacity via
    /// [`Self::resolve_slab_gb`] (default 32 GiB). `BEAST_NATIVE_NO_SLAB=1`
    /// or capacity 0 disables it (experts fetch through
    /// `read_experts_batch` — the "before" control). Spawns the async
    /// prefetch worker unless `BEAST_NATIVE_NO_PREGATE` /
    /// `BEAST_NATIVE_NO_ASYNC_PREFETCH` is set (worker spawn failure
    /// degrades honestly to the synchronous path, never a failed run).
    /// Returns true when a slab was attached.
    pub fn attach_slab(
        &mut self,
        slab_gib: Option<usize>,
        slab_gb: Option<usize>,
    ) -> std::io::Result<bool> {
        if std::env::var_os("BEAST_NATIVE_NO_SLAB").is_some() {
            self.slab = None;
            eprintln!("slab: OFF (BEAST_NATIVE_NO_SLAB) — Direct I/O batch expert path");
            return Ok(false);
        }
        let gb = Self::resolve_slab_gb(slab_gib, slab_gb);
        if gb == 0 {
            self.slab = None;
            eprintln!("slab: OFF (--slab-gib 0 / --slab-gb 0)");
            return Ok(false);
        }
        let capacity_bytes = gb
            .checked_mul(1 << 30)
            .ok_or_else(|| std::io::Error::other("slab: --slab-gib overflow"))?;
        let cfg = crate::slab::SlabConfig {
            capacity_bytes,
            ..crate::slab::SlabConfig::default()
        };
        let slab =
            crate::slab::Slab::new(cfg).map_err(|e| std::io::Error::other(format!("slab: {e}")))?;
        let qd = slab.config().qd;
        eprintln!(
            "slab: {gb} GiB capacity, QD {}, block {} MiB",
            qd,
            slab.config().block_bytes >> 20
        );
        // Async prefetch is OPT-IN: clean A/B (2026-12-26, CS2 closed)
        // measured enabled 831.2 ms/tok vs disabled 672.3 ms/tok — the
        // staging-cache copies + worker NVMe contention cost more than
        // the slab_wait saving (129.7 vs 158.3). Set
        // BEAST_NATIVE_PREGATE=1 to enable; BEAST_NATIVE_NO_PREGATE /
        // BEAST_NATIVE_NO_ASYNC_PREFETCH force it off.
        let prefetch = if std::env::var_os("BEAST_NATIVE_PREGATE").is_none()
            || std::env::var_os("BEAST_NATIVE_NO_PREGATE").is_some()
            || std::env::var_os("BEAST_NATIVE_NO_ASYNC_PREFETCH").is_some()
        {
            eprintln!("slab: async prefetch OFF (opt-in via BEAST_NATIVE_PREGATE=1)");
            None
        } else {
            match crate::slab::PrefetchWorker::spawn(self.model_dir.clone(), qd) {
                Ok(w) => Some(w),
                Err(e) => {
                    eprintln!("slab: async prefetch unavailable ({e}) — synchronous path");
                    None
                }
            }
        };
        self.slab = Some(SlabState {
            slab,
            handles: std::collections::BTreeMap::new(),
            dir: self.model_dir.clone(),
            prefetch,
            pregate_target: None,
            pregate_predicted: Vec::new(),
            pregate_stats: PregateStats::default(),
        });
        Ok(true)
    }

    /// Slab telemetry snapshot, when attached (parity bin end-of-run dump).
    pub fn slab_stats(&self) -> Option<crate::slab::SlabStats> {
        self.slab.as_ref().map(|s| s.slab.stats())
    }

    /// Async prefetch worker stats, when a slab + worker are attached.
    pub fn prefetch_stats(&self) -> Option<crate::slab::PrefetchStats> {
        self.slab.as_ref()?.prefetch.as_ref().map(|w| w.stats())
    }

    /// Pre-gate prediction counters, when a slab is attached.
    pub fn pregate_stats(&self) -> Option<PregateStats> {
        self.slab.as_ref().map(|s| s.pregate_stats)
    }

    /// Look up a tensor by its GGUF name (e.g. "blk.0.attn_q_a.weight").
    pub fn tensor(&self, name: &str) -> Result<&TensorInfo, LoadError> {
        self.model
            .table
            .get(name)
            .ok_or_else(|| LoadError::Table(format!("tensor {name:?} not in table")))
    }

    /// Read a tensor's raw (quantized) bytes. The byte layout matches
    /// `quant::matmul`'s expectation (n_rows * n_cols/block_elems * block_bytes)
    /// because the GGUF tensors are stored exactly that way.
    pub fn read_tensor(&mut self, name: &str) -> Result<Vec<u8>, LoadError> {
        // copy the info so the borrow of self.model.table ends before read
        let info = self.tensor(name)?.clone();
        self.model.read_tensor_vec(&info)
    }

    /// Read + dequantize a tensor to f32. Returns (quant type, f32 values,
    /// shape). For dense weights the forward dequantizes on demand; callers
    /// that only need a matmul should prefer `matmul` (avoids the f32 copy).
    pub fn dequant_f32(
        &mut self,
        name: &str,
    ) -> Result<(QuantType, Vec<f32>, Vec<u64>), LoadError> {
        let info = self.tensor(name)?.clone();
        let qt = info.quant()?;
        let bytes = self.model.read_tensor_vec(&info)?;
        let n_elems: usize = info.shape.iter().map(|&d| d as usize).product();
        let mut out = vec![0f32; n_elems];
        dequantize_row(qt, &bytes, &mut out)?;
        Ok((qt, out, info.shape.clone()))
    }

    /// 2D matmul y = W x with W read lazily (quantized) and the activation
    /// quantized inside `quant::matmul` (the reference pipeline, D11).
    /// `x.len()` must equal W's n_cols (shape[1]); `y` must have shape[0] slots.
    pub fn matmul_2d(&mut self, name: &str, x: &[f32], y: &mut [f32]) -> Result<(), LoadError> {
        let info = self.tensor(name)?.clone();
        let qt = info.quant()?;
        if info.shape.len() != 2 {
            return Err(LoadError::Table(format!(
                "tensor {name:?}: matmul_2d expects a 2D weight, shape {:?}",
                info.shape
            )));
        }
        let n_rows = info.shape[0] as usize;
        let n_cols = info.shape[1] as usize;
        if x.len() != n_cols || y.len() != n_rows {
            return Err(LoadError::Table(format!(
                "tensor {name:?}: x/y length mismatch (shape [{n_rows},{n_cols}], x {}, y {})",
                x.len(),
                y.len()
            )));
        }
        let bytes = self.model.read_tensor_vec(&info)?;
        crate::gpu::time_phase(crate::gpu::PHASE_DENSE_CPU, || {
            dense_matmul(qt, &bytes, n_rows, n_cols, x, y)
        })?;
        Ok(())
    }

    /// Build the tokenizer from the shard-1 GGUF metadata.
    ///
    /// Shard selection replicates `Model::load` (loader.rs:596-608): the
    /// FIRST `.gguf` in sorted order of the model dir. (The dir may also hold
    /// the `dspark-*` drafter file, which is NOT part of the table; sorted
    /// order keeps the `DeepSeek-*` metadata shard first — uppercase sorts
    /// before lowercase.)
    ///
    /// TODO(integration): if `loader.rs` grows a public `Model::meta_path()`,
    /// use it instead of re-scanning (loader.rs is owned by another work
    /// stream; this duplicate is deliberate for now).
    pub fn tokenizer(&self) -> Result<Tokenizer, EngineError> {
        let mut shards: Vec<PathBuf> = std::fs::read_dir(&self.model_dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|x| x == "gguf").unwrap_or(false))
            .collect();
        shards.sort();
        let meta_path = shards
            .first()
            .ok_or_else(|| LoadError::Table("no .gguf shards under model dir".into()))?;
        let meta = gguf::read_meta(meta_path)?;
        Ok(Tokenizer::from_meta(&meta)?)
    }
}

impl WeightSource for Engine {
    fn slab_state(&mut self) -> Option<&mut SlabState> {
        self.slab.as_mut()
    }
    fn tensor_meta(&self, name: &str) -> Result<(String, u64, u64), EngineError> {
        let info = self.tensor(name)?;
        Ok((info.shard.clone(), info.offset, info.nbytes))
    }
    fn hparams(&self) -> &Deepseek41Hparams {
        &self.model.hparams
    }
    fn gpu_dense(&self) -> Option<&crate::gpu::GpuDense> {
        self.gpu.as_ref()
    }
    fn quant_of(&self, name: &str) -> Result<QuantType, EngineError> {
        Ok(self.tensor(name)?.quant()?)
    }
    fn read_bytes(&mut self, name: &str) -> Result<Vec<u8>, EngineError> {
        Ok(self.read_tensor(name)?)
    }
    fn read_bytes_range(
        &mut self,
        name: &str,
        start: u64,
        len: usize,
    ) -> Result<Vec<u8>, EngineError> {
        let (shard, offset, _nbytes) = self.tensor_meta(name)?;
        let mut buf = vec![0u8; len];
        self.model.pread(&shard, offset + start, &mut buf)?;
        Ok(buf)
    }
    fn read_f32(&mut self, name: &str) -> Result<Vec<f32>, EngineError> {
        // Cache small immutable f32 weights (norms/scales/biases):
        // they were pread + dequantized on every token per layer.
        // Only cache tensors up to 64 KiB of f32 (the forward's
        // per-token small weights); larger f32 tensors stay uncached.
        if let Some(v) = self.f32_cache.get(name) {
            return Ok(v.clone());
        }
        let v = self.dequant_f32(name)?.1;
        if v.len() <= 16_384 {
            self.f32_cache.insert(name.to_string(), v.clone());
        }
        Ok(v)
    }
    fn read_expert(
        &mut self,
        name: &str,
        expert: usize,
        n_experts: usize,
    ) -> Result<Vec<u8>, EngineError> {
        if n_experts == 0 {
            return Err(EngineError::Shape(format!(
                "read_expert {name}: n_experts must be > 0"
            )));
        }
        let info = self.tensor(name)?.clone();
        if info.nbytes % n_experts as u64 != 0 {
            return Err(EngineError::Shape(format!(
                "read_expert {name}: nbytes {} not divisible by n_experts {n_experts}",
                info.nbytes
            )));
        }
        let stride = info.nbytes / n_experts as u64;
        let start = expert as u64 * stride;
        if start + stride > info.nbytes {
            return Err(EngineError::Shape(format!(
                "read_expert {name}: expert {expert} slab [{start}, {}) beyond nbytes {}",
                start + stride,
                info.nbytes
            )));
        }
        let mut buf = vec![0u8; stride as usize];
        self.model
            .pread(&info.shard, info.offset + start, &mut buf)?;
        Ok(buf)
    }

    /// N2-1 Step 2: ONE overlapped Direct I/O batch per tensor call
    /// (same stride/offset math as `read_expert` above — byte-identical
    /// slabs). ANY failure (lib unavailable, open error, read error) falls
    /// back to the sequential `read_expert` loop: the fallback overwrites
    /// every output buffer, so a partially-filled batch can never leak
    /// through (slow-but-correct; MacSeek principle).
    fn read_experts_batch(
        &mut self,
        name: &str,
        experts: &[usize],
        n_experts: usize,
        out: &mut [Vec<u8>],
    ) -> Result<(), EngineError> {
        // validation identical to read_expert (fails the same ways)
        if n_experts == 0 {
            return Err(EngineError::Shape(format!(
                "read_expert {name}: n_experts must be > 0"
            )));
        }
        let info = self.tensor(name)?.clone();
        if info.nbytes % n_experts as u64 != 0 {
            return Err(EngineError::Shape(format!(
                "read_expert {name}: nbytes {} not divisible by n_experts {n_experts}",
                info.nbytes
            )));
        }
        let stride = info.nbytes / n_experts as u64;
        for (i, &expert) in experts.iter().enumerate() {
            let start = expert as u64 * stride;
            if start + stride > info.nbytes {
                return Err(EngineError::Shape(format!(
                    "read_expert {name}: expert {expert} slab [{start}, {}) beyond nbytes {}",
                    start + stride,
                    info.nbytes
                )));
            }
            out[i].clear();
            out[i].resize(stride as usize, 0);
        }
        if !beast_ffi::available()
            || experts.is_empty()
            || std::env::var_os("BEAST_NATIVE_NO_DIRECT_IO").is_some()
        {
            // slow-but-correct fallback (also the no-lib path and the
            // BEAST_NATIVE_NO_DIRECT_IO A/B switch for walltime studies)
            for (i, &e) in experts.iter().enumerate() {
                out[i] = self.read_expert(name, e, n_experts)?;
            }
            return Ok(());
        }
        let mut jobs: Vec<(u64, u64)> = Vec::with_capacity(experts.len());
        for &expert in experts {
            let start = expert as u64 * stride;
            jobs.push((info.offset + start, stride));
        }
        let batch = self
            .model
            .direct_io_file(&info.shard)
            .and_then(|f| f.read_batch(&jobs, out));
        match batch {
            Ok(()) => Ok(()),
            Err(e) => {
                // I/O-path failure: fall back to sequential pread (overwrites
                // every buffer). Never fail the forward on the I/O path.
                eprintln!("read_experts_batch {name}: {e} — falling back to sequential pread");
                for (i, &e) in experts.iter().enumerate() {
                    out[i] = self.read_expert(name, e, n_experts)?;
                }
                Ok(())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Agent seams — TODO(integration): wire crate::attention (Agent A) +
// engram inject (Agent B). See ENGINE-DESIGN.md §4.
// ---------------------------------------------------------------------------

/// The two agent-owned sublayers the forward delegates to.
///
/// INTEGRATION CONTRACT (coordinator): implement this trait in an adapter
/// that calls the real modules, then pass it to `Engine::forward`:
///
/// - `attention41` → Agent A's `crate::attention::build_attention41`
///   (deepseek41.cpp:577-947; Dsv4State / AttnWeights / routing are Agent A's).
///   `cur` is the post-`attn_norm` collapsed activation `[n_embd, nt]`
///   (`cur[e + t*n_embd]`); return the attention output in the SAME layout —
///   the forward feeds it straight into `hc::hc_post` (deepseek41.cpp:1173).
///   The adapter owns any per-forward Dsv4State; `begin_forward` is the reset
///   hook (dense-recompute: state is a pure function of the tokens).
/// - `engram_inject` → Agent B's engram inject (build_engram,
///   deepseek41.cpp:540-575) + D1 sparse gather of `per_layer_token_embd`
///   rows (row ids via the verified `crate::engram::EngramHash`). `inp` is the
///   residual `[n_embd, HC, nt]` (`inp[e + h*n_embd + t*n_embd*HC]`); return
///   the injected residual in the SAME layout. The layer filter (PLE layers
///   [1, 14]) is applied by the FORWARD via `Deepseek41Hparams::engram_index`
///   — the backend is called only for PLE layers.
///
/// Both methods may read weights through `w` (the `WeightSource`, i.e. the
/// Engine); caching dequantized weights in the adapter across calls is the
/// adapter's business.
pub trait SublayerBackend {
    /// Reset hook, called once per forward before layer 0 (tokens + positions
    /// 0..nt). Default: no-op.
    fn begin_forward(&mut self, tokens: &[u32], pos: &[i64]) -> Result<(), EngineError> {
        let _ = (tokens, pos);
        Ok(())
    }

    /// End-of-forward hook, called once after all layers (before split
    /// capture). Default: no-op. Chunked prefill uses it to commit the
    /// in-flight chunk's KV/HCA state.
    fn end_forward(&mut self) {}

    /// Engram inject for PLE layer `il` (deepseek41.cpp:1141-1145).
    fn engram_inject(
        &mut self,
        w: &mut dyn WeightSource,
        il: usize,
        inp: &[f32],
        tokens: &[u32],
        pos: &[i64],
    ) -> Result<Vec<f32>, EngineError>;

    /// Attention for layer `il` (deepseek41.cpp:1171).
    fn attention41(
        &mut self,
        w: &mut dyn WeightSource,
        il: usize,
        cur: &[f32],
        tokens: &[u32],
        pos: &[i64],
    ) -> Result<Vec<f32>, EngineError>;

    /// N3-4 Step 1: HCA state for the current single-token step at
    /// `pos` (Stage-1 -> Stage-2 split at L33): the Layer-20 comp row
    /// for this token, Layer-32 indexer `topk32`, and Layer-20
    /// candidate block ids. Default: `None` (backend does not capture
    /// HCA; the distributed path fails loud). `WiredBackend` reads
    /// these from its `Dsv4State` (see `wired.rs`).
    fn hca_state_for_position(
        &self,
        pos: usize,
    ) -> Result<Option<crate::stage2_client::HcaState>, EngineError> {
        let _ = pos;
        Ok(None)
    }

    /// N3-1 Step 3: FUSED attention decode step (nt == 1 only). Runs the
    /// projection sub-blocks on the global `DenseStream` (one H2D/D2H+sync
    /// per sub-block instead of per-call). `hc_attn` is the engine's
    /// DEFERRED HC-attn mixes gemv — the engine already enqueued it into the
    /// stream region; the implementation MUST fetch it (together with the
    /// A+ sub-block outputs, or on its own in the legacy fallback) so the
    /// region never carries a stale item, and return the mixes ROW.
    /// Default: NotWired (the fused path requires the wired backend).
    #[allow(clippy::too_many_arguments)]
    fn attention41_fused(
        &mut self,
        w: &mut dyn WeightSource,
        il: usize,
        cur: &[f32],
        tokens: &[u32],
        pos: &[i64],
        hc_attn: Option<(beast_ffi::cuda::DeviceTensor, Vec<f32>)>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), EngineError> {
        let _ = (w, il, cur, tokens, pos, hc_attn);
        Err(EngineError::NotWired(
            "attention41_fused: fused sub-block backend not integrated",
        ))
    }
}

/// Placeholder until the agent modules are integrated: fails LOUD (parity
/// contract — never substitute placeholder math for attention/engram).
pub struct UnwiredBackend;

impl SublayerBackend for UnwiredBackend {
    fn engram_inject(
        &mut self,
        _w: &mut dyn WeightSource,
        il: usize,
        _inp: &[f32],
        _tokens: &[u32],
        _pos: &[i64],
    ) -> Result<Vec<f32>, EngineError> {
        Err(EngineError::NotWired(Box::leak(
            format!(
                "engram inject for layer {il}: agent module (build_engram, deepseek41.cpp:540-575 \
                 + D1 gather) not integrated — implement SublayerBackend over it (ENGINE-DESIGN.md §4)"
            )
            .into_boxed_str(),
        )))
    }
    fn attention41(
        &mut self,
        _w: &mut dyn WeightSource,
        il: usize,
        _cur: &[f32],
        _tokens: &[u32],
        _pos: &[i64],
    ) -> Result<Vec<f32>, EngineError> {
        Err(EngineError::NotWired(Box::leak(
            format!(
                "attention for layer {il}: agent module (build_attention41, deepseek41.cpp:577-947) \
                 not integrated — implement SublayerBackend over it (ENGINE-DESIGN.md §4)"
            )
            .into_boxed_str(),
        )))
    }
}

// ---------------------------------------------------------------------------
// Forward orchestration (dense recompute, ENGINE-DESIGN.md §1)
// ---------------------------------------------------------------------------

/// Layer weight name helper ("blk.{il}.{suffix}").
fn lw(il: usize, suffix: &str) -> String {
    format!("blk.{il}.{suffix}")
}

/// build_norm (llama-graph.cpp:2049-2082) = rms_norm (per token column over
/// dim0) THEN a separate weight multiply (bias = nullptr for deepseek41).
/// In-place over a `[n_embd, nt]` column-major activation.
fn norm_rows(w: &[f32], eps: f32, x: &mut [f32], n_embd: usize, nt: usize) {
    assert_eq!(w.len(), n_embd);
    assert_eq!(x.len(), n_embd * nt);
    let mut tmp = vec![0.0f32; n_embd];
    for t in 0..nt {
        let col = &x[t * n_embd..(t + 1) * n_embd];
        rms_norm_row(col, eps, &mut tmp);
        mul_weight_row(w, &tmp, &mut x[t * n_embd..(t + 1) * n_embd]);
    }
}

/// Step 1 — embedding (deepseek41.cpp:961 `build_inp_embd(model.tok_embd)` +
/// :1040 `ggml_repeat_4d(..., n_embd, hc, n_tokens, 1)`).
///
/// `token_embd.weight` is GGUF `[n_embd, n_vocab]` with dim0 (n_embd)
/// contiguous, so token `t`'s column is the contiguous byte range
/// `[t*row_bytes, (t+1)*row_bytes)` — block-aligned because
/// `n_embd % block_elems == 0` (checked). Output layout:
/// `inp[e + h*n_embd + t*n_embd*HC] = emb[t][e]` (all HC copies equal).
fn embed(
    hp: &Deepseek41Hparams,
    w: &mut dyn WeightSource,
    tokens: &[u32],
) -> Result<Vec<f32>, EngineError> {
    let n_embd = hp.n_embd;
    let hc = hp.hc_mult;
    let nt = tokens.len();
    let qt = w.quant_of("token_embd.weight")?;
    let be = qt.block_elems();
    let bb = qt.block_bytes();
    if !n_embd.is_multiple_of(be) {
        return Err(EngineError::Shape(format!(
            "token_embd: n_embd {n_embd} not a multiple of {} block elems",
            qt.name()
        )));
    }
    let row_bytes = n_embd / be * bb;
    let (_, _, nbytes) = w.tensor_meta("token_embd.weight")?;
    if nbytes != hp.n_vocab as u64 * row_bytes as u64 {
        return Err(EngineError::Shape(format!(
            "token_embd: {nbytes} bytes != n_vocab {} * row_bytes {row_bytes}",
            hp.n_vocab
        )));
    }
    let hc_dim = hc * n_embd;
    let mut out = vec![0.0f32; hc_dim * nt];
    let mut col = vec![0.0f32; n_embd];
    for (t, &tok) in tokens.iter().enumerate() {
        if tok as usize >= hp.n_vocab {
            return Err(EngineError::Shape(format!(
                "token {tok}: embedding column out of range (n_vocab {})",
                hp.n_vocab
            )));
        }
        // One column (row_bytes) per token — the old whole-tensor
        // read re-fetched 703 MiB on every token.
        let col_bytes = w.read_bytes_range(
            "token_embd.weight",
            tok as u64 * row_bytes as u64,
            row_bytes,
        )?;
        dequantize_row(qt, &col_bytes, &mut col)?;
        for h in 0..hc {
            // out[e + h*n_embd + t*hc_dim] for e in 0..n_embd
            let base = h * n_embd + t * hc_dim;
            out[base..base + n_embd].copy_from_slice(&col);
        }
    }
    Ok(out)
}

/// The MoE config for layer `il`, from hparams (never the hardcoded consts —
/// the mock-layer tests drive small synthetic geometries through the same path).
fn moe_cfg(hp: &Deepseek41Hparams, il: usize) -> Result<MoeConfig, EngineError> {
    if il >= hp.swiglu_clamp_exp.len() || il >= hp.swiglu_clamp_shexp.len() {
        return Err(EngineError::Shape(format!(
            "layer {il}: swiglu_clamp arrays shorter than n_layer {}",
            hp.n_layer
        )));
    }
    Ok(MoeConfig {
        n_experts: hp.n_expert,
        n_expert_used: hp.n_expert_used,
        n_ff: hp.n_ff_exp,
        expert_weights_norm: hp.expert_weights_norm,
        expert_weights_scale: hp.expert_weights_scale,
        swiglu_clamp_exp: hp.swiglu_clamp_exp[il],
        swiglu_clamp_shexp: hp.swiglu_clamp_shexp[il],
    })
}

/// Slab keys for `experts` across the gate/up/down tensor metas
/// `(shard, tensor.offset, nbytes / n_experts)`. Pure (unit-tested).
fn keys_for_experts(metas: &[(String, u64, u64)], experts: &[usize]) -> Vec<crate::slab::SlabKey> {
    let mut keys = Vec::with_capacity(experts.len() * metas.len());
    for &e in experts {
        for (shard, offset, len) in metas {
            keys.push(crate::slab::SlabKey::new(
                shard.clone(),
                *offset + e as u64 * *len,
                *len,
            ));
        }
    }
    keys
}

/// Prefetch key filter: drop keys already resident (a hit needs no
/// load). Pure (unit-tested); the caller passes `Slab::contains`.
fn filter_prefetch_keys(
    keys: &[crate::slab::SlabKey],
    contains: impl Fn(&crate::slab::SlabKey) -> bool,
) -> Vec<crate::slab::SlabKey> {
    keys.iter().filter(|k| !contains(k)).cloned().collect()
}

/// Next-layer router pre-gate (nt == 1, decode only): run layer
/// `next_il`'s router GEMV on THIS layer's post-ffn_norm input and
/// return its predicted top-k expert ids. This is a HEURISTIC proxy
/// for the next layer's true FFN input (which depends on this layer's
/// FFN output + next layer's HC/norm) — predictions only ever enqueue
/// prefetch loads; actual routing always re-runs on the real input.
/// Any failure returns `None` (prefetch is best-effort, never fatal).
fn pregate_predict_next(
    w: &mut dyn WeightSource,
    next_il: usize,
    hp: &Deepseek41Hparams,
    x: &[f32],
) -> Option<Vec<usize>> {
    let cfg_next = moe_cfg(hp, next_il).ok()?;
    let router_dev = if crate::gpu::router_disabled() {
        None
    } else {
        w.gpu_dense()
            .and_then(|g| g.get(&lw(next_il, "ffn_gate_inp.weight")))
            .cloned()
    };
    let sel = if let Some(dev) = &router_dev {
        if dev.n_rows() != cfg_next.n_experts {
            return None;
        }
        let mut logits = vec![0.0f32; cfg_next.n_experts];
        dev.gemv(x, &mut logits).ok()?;
        let bias = w.read_f32(&lw(next_il, "exp_probs_b.bias")).ok()?;
        moe::route_from_logits(logits, &bias, &cfg_next).ok()?
    } else {
        let router_w = w.read_bytes(&lw(next_il, "ffn_gate_inp.weight")).ok()?;
        let bias = w.read_f32(&lw(next_il, "exp_probs_b.bias")).ok()?;
        moe::route_token_router(x, &router_w, &bias, &cfg_next).ok()?
    };
    Some(sel.experts.iter().map(|&e| e as usize).collect())
}

/// N3-2 E2E: routed-expert compute for one layer — expert-major (route
/// already done by caller), returns per-(token, slot) outputs. Slab path
/// (when `WeightSource::slab_state` is Some): keys
/// `(shard, tensor.offset + expert * (nbytes / n_experts), nbytes / n_experts)`
/// for gate/up/down, kernels run INSIDE the `fetch_batch_with` callback
/// while the slab borrow lives. Misses are issued as ONE QD batch
/// (`fetch_batch_with` / `read_superset_batch` QD chunks) before any
/// expert compute waits on them. Next-layer pre-gate (nt == 1): predict
/// layer `il + 1`'s experts from this layer's FFN input and submit
/// non-resident keys to the async prefetch worker; staged entries are
/// consumed (no-evict `insert_prefetched`) before the next layer's
/// fetch. Without a worker, the legacy one-chunk-ahead
/// `queue_prefetch` + `drain_prefetch` applies. Fallback (no slab /
/// `BEAST_NATIVE_NO_SLAB`): the legacy `read_experts_batch` loop —
/// identical bytes, identical `slot_output` (now kernel-dispatched via
/// `moe::expert_ffn`'s `moe_gemv`, bit-exact). Aggregation stays with
/// the caller (slot order is load-bearing).
/// Pure hit test: an expert is a hit iff ALL its gate/up/down keys
/// are already resident in the slab.
#[cfg(test)]
fn expert_all_resident(
    keys: &[crate::slab::SlabKey],
    contains: impl Fn(&crate::slab::SlabKey) -> bool,
) -> bool {
    !keys.is_empty() && keys.iter().all(contains)
}

/// Partition expert pairs into (hits, misses) by slab residency, each
/// with its 3 keys. Misses are sorted by gate disk offset (ascending
/// expert id implies ascending offset within a tensor) for NVMe
/// sequential queue efficiency.
#[cfg(test)]
type ExpertWithKeys = (usize, Vec<(usize, usize)>, Vec<crate::slab::SlabKey>);

#[cfg(test)]
fn partition_expert_pairs(
    pairs: &[(usize, &Vec<(usize, usize)>)],
    metas: &[(String, u64, u64)],
    contains: impl Fn(&crate::slab::SlabKey) -> bool,
) -> (Vec<ExpertWithKeys>, Vec<ExpertWithKeys>) {
    let mut hits = Vec::new();
    let mut misses = Vec::new();
    for &(e, list) in pairs {
        let keys = keys_for_experts(metas, &[e]);
        let entry = (e, list.clone(), keys);
        if expert_all_resident(&entry.2, &contains) {
            hits.push(entry);
        } else {
            misses.push(entry);
        }
    }
    misses.sort_by_key(|(_, _, keys)| keys.first().map(|k| k.offset).unwrap_or(u64::MAX));
    (hits, misses)
}

#[allow(clippy::too_many_arguments)]
fn routed_expert_slots(
    w: &mut dyn WeightSource,
    il: usize,
    hp: &Deepseek41Hparams,
    cfg: &MoeConfig,
    input: &[f32],
    sels: &[crate::ops::moe::MoeSelection],
    gate_qt: QuantType,
    up_qt: QuantType,
    down_qt: QuantType,
) -> Result<Vec<Vec<Vec<f32>>>, EngineError> {
    let n_embd = input.len() / sels.len().max(1);
    let nt = sels.len();
    let mut slots: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); cfg.n_expert_used]; nt];
    let groups = moe::group_by_expert(sels);
    if std::env::var_os("BEAST_NATIVE_MOE_PROFILE").is_some() {
        let mut hist = [0usize; 4]; // k=1, 2..=4, 5..=8, >8
        for (_, list) in &groups {
            hist[match list.len() {
                1 => 0,
                2..=4 => 1,
                5..=8 => 2,
                _ => 3,
            }] += 1;
        }
        eprintln!(
            "moe-profile: layer {il} nt={nt} unique_experts={} k_hist[1,2-4,5-8,>8]={hist:?} slots={}",
            groups.len(),
            sels.iter().map(|s| s.experts.len()).sum::<usize>()
        );
    }
    if groups.is_empty() {
        return Ok(slots);
    }
    let pairs: Vec<(usize, &Vec<(usize, usize)>)> =
        groups.iter().map(|&(e, ref l)| (e, l)).collect();
    const EXPERT_BATCH_CHUNK: usize = 64;
    let gate_name = lw(il, "ffn_gate_exps.weight");
    let up_name = lw(il, "ffn_up_exps.weight");
    let down_name = lw(il, "ffn_down_exps.weight");

    if w.slab_state().is_none() {
        // Legacy Direct I/O batch path (BEAST_NATIVE_NO_SLAB control).
        for chunk in pairs.chunks(EXPERT_BATCH_CHUNK) {
            let experts: Vec<usize> = chunk.iter().map(|&(e, _)| e).collect();
            let mut g: Vec<Vec<u8>> = vec![Vec::new(); chunk.len()];
            let mut u: Vec<Vec<u8>> = vec![Vec::new(); chunk.len()];
            let mut d: Vec<Vec<u8>> = vec![Vec::new(); chunk.len()];
            let t_io = std::time::Instant::now();
            w.read_experts_batch(&gate_name, &experts, cfg.n_experts, &mut g)?;
            w.read_experts_batch(&up_name, &experts, cfg.n_experts, &mut u)?;
            w.read_experts_batch(&down_name, &experts, cfg.n_experts, &mut d)?;
            crate::gpu::phase_add(
                crate::gpu::PHASE_SLAB_WAIT,
                t_io.elapsed().as_nanos() as u64,
            );
            let t_compute = std::time::Instant::now();
            for (ci, &(_expert, list)) in chunk.iter().enumerate() {
                let xs: Vec<&[f32]> = list
                    .iter()
                    .map(|&(t, _)| &input[t * n_embd..(t + 1) * n_embd])
                    .collect();
                let outs = moe::expert_ffn_group(
                    gate_qt,
                    &g[ci],
                    up_qt,
                    &u[ci],
                    down_qt,
                    &d[ci],
                    &xs,
                    cfg.swiglu_clamp_exp,
                )?;
                for (out, &(t, slot)) in outs.into_iter().zip(list.iter()) {
                    slots[t][slot] = out.into_iter().map(|v| v * sels[t].weights[slot]).collect();
                }
            }
            crate::gpu::phase_add(
                crate::gpu::PHASE_MOE_COMPUTE,
                t_compute.elapsed().as_nanos() as u64,
            );
        }
        return Ok(slots);
    }

    // Slab path: tensor meta first (state borrow must not be held across it).
    fn meta(
        w: &mut dyn WeightSource,
        name: &str,
        n_experts: usize,
    ) -> Result<(String, u64, u64), EngineError> {
        let (shard, offset, nbytes) = w.tensor_meta(name)?;
        if nbytes % n_experts as u64 != 0 {
            return Err(EngineError::Shape(format!(
                "{name}: nbytes {nbytes} not divisible by n_experts {n_experts}"
            )));
        }
        Ok((shard, offset, nbytes / n_experts as u64))
    }
    let metas = [
        meta(w, &gate_name, cfg.n_experts)?,
        meta(w, &up_name, cfg.n_experts)?,
        meta(w, &down_name, cfg.n_experts)?,
    ];
    let make_keys = |chunk: &[(usize, &Vec<(usize, usize)>)]| -> Vec<crate::slab::SlabKey> {
        let experts: Vec<usize> = chunk.iter().map(|&(e, _)| e).collect();
        keys_for_experts(&metas, &experts)
    };

    // Score the previous layer's pre-gate prediction against this
    // layer's ACTUAL selection, then (nt == 1) predict `il + 1` from
    // this layer's FFN input. Both need `w` before the slab-state
    // borrow; prediction failures are non-fatal (prefetch only).
    let mut pending_pregate: Option<(usize, Vec<usize>, Vec<crate::slab::SlabKey>)> = None;
    if nt == 1 {
        // Consume staged entries for THIS layer BEFORE predicting /
        // submitting the next layer's keys: submitting L+1's batch
        // first staged ~180 MB and FIFO-evicted this layer's staged
        // entries (256 MiB staging) before they were ever taken.
        if let Some(state) = w.slab_state() {
            if let Some(worker) = state.prefetch.as_ref() {
                let keys = make_keys(&pairs);
                let mut took = 0usize;
                for key in &keys {
                    if let Some(bytes) = worker.take(key) {
                        took += 1;
                        if state.slab.insert_prefetched(key, &bytes) {
                            state.pregate_stats.staged_used += 1;
                        }
                    }
                }
                if std::env::var_os("BEAST_NATIVE_PREGATE_DEBUG").is_some() {
                    eprintln!(
                        "pregate-debug: layer {il} keys={} took={took} worker_stats={:?}",
                        keys.len(),
                        worker.stats()
                    );
                }
            }
        }
        let worker_present = w.slab_state().is_some_and(|s| s.prefetch.is_some());
        if let Some(state) = w.slab_state() {
            if state.pregate_target == Some(il) {
                let actual: std::collections::HashSet<usize> =
                    groups.iter().map(|&(e, _)| e).collect();
                for &p in &state.pregate_predicted {
                    if actual.contains(&p) {
                        state.pregate_stats.hit += 1;
                    }
                }
                state.pregate_target = None;
                state.pregate_predicted.clear();
            }
        }
        // Prediction is only useful when a worker can consume it;
        // skip the router GEMV entirely without one (no-op cost).
        let t_pregate = std::time::Instant::now();
        if worker_present {
            if let Some(next_il) = il.checked_add(1).filter(|&n| n < hp.n_layer) {
                if let Some(predicted) = pregate_predict_next(w, next_il, hp, &input[..n_embd]) {
                    if let Ok(next_metas) = (|| {
                        Ok::<_, EngineError>([
                            meta(w, &lw(next_il, "ffn_gate_exps.weight"), cfg.n_experts)?,
                            meta(w, &lw(next_il, "ffn_up_exps.weight"), cfg.n_experts)?,
                            meta(w, &lw(next_il, "ffn_down_exps.weight"), cfg.n_experts)?,
                        ])
                    })() {
                        let keys = keys_for_experts(&next_metas, &predicted);
                        pending_pregate = Some((next_il, predicted, keys));
                    }
                }
            }
        } // worker_present
        crate::gpu::phase_add(
            crate::gpu::PHASE_PREGATE,
            t_pregate.elapsed().as_nanos() as u64,
        );
    }

    let state = w
        .slab_state()
        .ok_or_else(|| EngineError::Shape("slab state vanished".into()))?;
    // Submit the prediction (resident-filtered) non-blockingly; the
    // worker fills staging while this layer's FFN + next layer's
    // attention compute. Submission itself never blocks on I/O.
    if let Some((target, predicted, keys)) = pending_pregate {
        if let Some(worker) = state.prefetch.as_ref() {
            // Count the prediction unconditionally (hit-rate denominator
            // must match the scoring pass, which runs for every
            // recorded prediction, queue-full or not).
            state.pregate_stats.predicted += predicted.len() as u64;
            let filtered =
                filter_prefetch_keys(&keys, |k| state.slab.contains(k) || worker.is_pending(k));
            if worker.submit(&filtered) == 1 {
                state.pregate_stats.submitted += filtered.len() as u64;
            }
            // Record the prediction for scoring at the next layer even
            // when the worker queue is full (hit-rate stays honest).
            state.pregate_target = Some(target);
            state.pregate_predicted = predicted;
        }
    }
    let crate::engine::SlabState {
        slab,
        handles,
        dir,
        prefetch,
        pregate_stats,
        ..
    } = &mut *state;
    let mut reader = crate::slab::DirectIoReader::new(dir.clone(), &mut *handles, slab.config().qd);
    for (ci, chunk) in pairs.chunks(EXPERT_BATCH_CHUNK).enumerate() {
        // Consume staged prefetch entries (insert_prefetched; misses
        // fall through to the QD batch fetch below). nt == 1 already
        // consumed above, before the next-layer submission.
        let keys = make_keys(chunk);
        if nt > 1 {
            if let Some(worker) = prefetch.as_ref() {
                for key in &keys {
                    if let Some(bytes) = worker.take(key) {
                        if slab.insert_prefetched(key, &bytes) {
                            pregate_stats.staged_used += 1;
                        }
                    }
                }
            }
        }
        // Next chunk (nt > 1, prefill only): synchronous queue+drain.
        // Pass 3D investigation (2026-12-27): async next-chunk submission
        // to a dedicated worker was measured neutral-to-worse (390.7 vs
        // 352.4 ms/tok at nt=33; hit-first completion draining was much
        // worse, ~3.8 s/tok) because per-layer hit rates are ~0 and the
        // worker's reads contend with the main thread's QD batch reads.
        // Keep the blocking drain that converts next-chunk misses to
        // hits. Decode (nt == 1) has a single chunk; its lookahead is
        // the next-layer router pre-gate above, submitted async.
        if nt > 1 {
            if let Some(next) = pairs.chunks(EXPERT_BATCH_CHUNK).nth(ci + 1) {
                let t_drain = std::time::Instant::now();
                slab.queue_prefetch(&make_keys(next));
                slab.drain_prefetch(&mut reader, 1024)
                    .map_err(|e| EngineError::Shape(format!("slab drain_prefetch: {e}")))?;
                crate::gpu::phase_add(
                    crate::gpu::PHASE_SLAB_WAIT,
                    t_drain.elapsed().as_nanos() as u64,
                );
            }
        }
        // All missed keys issue as ONE QD batch before any compute
        // waits on an individual expert.
        let chunk_ref = chunk;
        let t_fetch = std::time::Instant::now();
        let callback_ns = std::cell::Cell::new(0u64);
        let r: Result<(), EngineError> = slab
            .fetch_batch_with(&keys, &mut reader, |_keys, slabs| {
                let t_cb = std::time::Instant::now();
                for (k, &(_expert, list)) in chunk_ref.iter().enumerate() {
                    let (gate, up, down) = (&slabs[k * 3], &slabs[k * 3 + 1], &slabs[k * 3 + 2]);
                    let xs: Vec<&[f32]> = list
                        .iter()
                        .map(|&(t, _)| &input[t * n_embd..(t + 1) * n_embd])
                        .collect();
                    let outs = moe::expert_ffn_group(
                        gate_qt,
                        gate,
                        up_qt,
                        up,
                        down_qt,
                        down,
                        &xs,
                        cfg.swiglu_clamp_exp,
                    )?;
                    for (out, &(t, slot)) in outs.into_iter().zip(list.iter()) {
                        slots[t][slot] =
                            out.into_iter().map(|v| v * sels[t].weights[slot]).collect();
                    }
                }
                callback_ns.set(t_cb.elapsed().as_nanos() as u64);
                Ok(())
            })
            .map_err(|e| EngineError::Shape(format!("slab fetch_batch_with: {e}")))?;
        let fetch_ns = t_fetch.elapsed().as_nanos() as u64;
        crate::gpu::phase_add(crate::gpu::PHASE_MOE_COMPUTE, callback_ns.get());
        crate::gpu::phase_add(
            crate::gpu::PHASE_SLAB_WAIT,
            fetch_ns.saturating_sub(callback_ns.get()),
        );
        r?;
    }
    Ok(slots)
}

/// The layer FFN (deepseek41.cpp:1190-1221): routed MoE + shared expert,
/// `y = moe_out + ffn_shexp` (:1220), EXPERT-MAJOR streaming (D5): route all
/// tokens, group slots by expert (ascending), compute each touched expert's
/// matrices ONCE, store per-(token, slot) outputs, then aggregate in SLOT
/// order (llama-graph.cpp:2836-2849 — the F32 add order is load-bearing;
/// `moe::aggregate_slots` keeps it).
///
/// `xs`: post-`ffn_norm` activation `[n_embd, nt]` column-major
/// (`xs[e + t*n_embd]`); returns `y` in the same layout (input to
/// `hc::hc_post`, deepseek41.cpp:1223).
///
/// NOTE (perf, N2-0): sparse routed-expert reads LANDED — only the selected
/// experts' contiguous slabs are pread per layer (via `WeightSource::read_expert`),
/// not the full `ffn_{gate,up,down}_exps` tensors (~148 GB/forward at nt=1 ->
/// ~2.28 GiB selected). Bit-identical to the whole-tensor path (same slab bytes,
/// same `slot_output`), so G1 parity is preserved exactly.
fn layer_ffn(
    w: &mut dyn WeightSource,
    il: usize,
    hp: &Deepseek41Hparams,
    xs: &[f32],
    tr: &TraceDumps,
) -> Result<Vec<f32>, EngineError> {
    let n_embd = hp.n_embd;
    let nt = xs.len() / n_embd;
    assert_eq!(xs.len(), n_embd * nt);
    let cfg = moe_cfg(hp, il)?;

    // Router + shared-expert weights only (small). N2-0 SPARSE routed-expert
    // reads: the full ffn_{gate,up,down}_exps tensors (~3 GB/layer, ~148 GB/
    // forward at nt=1) are NOT read. We route first (router-only path) and then
    // pread ONLY the selected experts' contiguous slabs via read_expert — the
    // same bytes expert_matrix would have sliced from the whole tensor, so
    // slot_output is bit-identical (parity-preserving).
    //
    // N2-2 Step 2: router + shared-expert weights run from VRAM when resident
    // (per-tensor dispatch via WeightSource::gpu_dense): the CPU byte reads
    // are SKIPPED entirely for those tensors; the GEMV kernels reproduce the
    // CPU matmul pipeline per format (Step-1 contract). Routed experts stay
    // CPU (below).
    let router_dev = if crate::gpu::router_disabled() {
        None
    } else {
        w.gpu_dense()
            .and_then(|g| g.get(&lw(il, "ffn_gate_inp.weight")))
            .cloned()
    };
    let router_w = match router_dev {
        Some(_) => Vec::new(),
        None => w.read_bytes(&lw(il, "ffn_gate_inp.weight"))?,
    };
    let router_bias = w.read_f32(&lw(il, "exp_probs_b.bias"))?;
    let gate_qt = w.quant_of(&lw(il, "ffn_gate_exps.weight"))?;
    let up_qt = w.quant_of(&lw(il, "ffn_up_exps.weight"))?;
    let down_qt = w.quant_of(&lw(il, "ffn_down_exps.weight"))?;
    // shared expert: all three resident => GPU path; otherwise CPU bytes
    let gpu = if crate::gpu::shexp_disabled() {
        None
    } else {
        w.gpu_dense()
    };
    let shexp_dev: Option<(
        beast_ffi::cuda::DeviceTensor,
        beast_ffi::cuda::DeviceTensor,
        beast_ffi::cuda::DeviceTensor,
    )> = match gpu {
        Some(g) => {
            let a = g.get(&lw(il, "ffn_gate_shexp.weight")).cloned();
            let b = g.get(&lw(il, "ffn_up_shexp.weight")).cloned();
            let c = g.get(&lw(il, "ffn_down_shexp.weight")).cloned();
            match (a, b, c) {
                (Some(a), Some(b), Some(c)) => Some((a, b, c)),
                _ => None,
            }
        }
        None => None,
    };
    let (gsh_qt, gate_shexp, ush_qt, up_shexp, dsh_qt, down_shexp) = if shexp_dev.is_some() {
        // geometry is validated by shared_expert_ffn_dev against the device
        // tensors' own (n_rows, n_cols); these CPU-side placeholders unused
        (
            QuantType::F32,
            Vec::new(),
            QuantType::F32,
            Vec::new(),
            QuantType::F32,
            Vec::new(),
        )
    } else {
        (
            w.quant_of(&lw(il, "ffn_gate_shexp.weight"))?,
            w.read_bytes(&lw(il, "ffn_gate_shexp.weight"))?,
            w.quant_of(&lw(il, "ffn_up_shexp.weight"))?,
            w.read_bytes(&lw(il, "ffn_up_shexp.weight"))?,
            w.quant_of(&lw(il, "ffn_down_shexp.weight"))?,
            w.read_bytes(&lw(il, "ffn_down_shexp.weight"))?,
        )
    };

    // route every token FIRST (router-only path; no expert tensors needed;
    // per-token independent; deepseek41.cpp:1190-1210)
    let mut sels = Vec::with_capacity(nt);
    let t_router = std::time::Instant::now();
    if let Some(dev) = &router_dev {
        if dev.n_rows() != cfg.n_experts {
            return Err(EngineError::Shape(format!(
                "layer {il}: resident router rows {} != n_experts {}",
                dev.n_rows(),
                cfg.n_experts
            )));
        }
        if nt > 1 {
            // Batched router: one DenseStream sub-block per staging
            // window instead of nt synchronous GEMVs.
            let mut all_logits = vec![0.0f32; nt * cfg.n_experts];
            let per_run = (1_900_000usize / n_embd.max(1))
                .min(4_000_000usize / cfg.n_experts.max(1))
                .max(1);
            let mut batched = true;
            for base in (0..nt).step_by(per_run) {
                let count = per_run.min(nt - base);
                let r = crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || {
                    use beast_ffi::cuda::{with_dense_stream, Item};
                    let items: Vec<Item> = (0..count)
                        .map(|i| Item {
                            w: dev,
                            x: &xs[(base + i) * n_embd..(base + i + 1) * n_embd],
                        })
                        .collect();
                    let mut outs: Vec<&mut [f32]> = all_logits
                        [base * cfg.n_experts..(base + count) * cfg.n_experts]
                        .chunks_mut(cfg.n_experts)
                        .collect();
                    with_dense_stream(|s| s.run(&items, &mut outs))
                });
                if r.is_err() {
                    batched = false;
                    break;
                }
            }
            if batched {
                for t in 0..nt {
                    sels.push(moe::route_from_logits(
                        all_logits[t * cfg.n_experts..(t + 1) * cfg.n_experts].to_vec(),
                        &router_bias,
                        &cfg,
                    )?);
                }
            } else {
                for t in 0..nt {
                    let mut logits = vec![0.0f32; cfg.n_experts];
                    dev.gemv(&xs[t * n_embd..(t + 1) * n_embd], &mut logits)?;
                    sels.push(moe::route_from_logits(logits, &router_bias, &cfg)?);
                }
            }
        } else {
            for t in 0..nt {
                let mut logits = vec![0.0f32; cfg.n_experts];
                dev.gemv(&xs[t * n_embd..(t + 1) * n_embd], &mut logits)?;
                sels.push(moe::route_from_logits(logits, &router_bias, &cfg)?);
            }
        }
    } else {
        for t in 0..nt {
            sels.push(moe::route_token_router(
                &xs[t * n_embd..(t + 1) * n_embd],
                &router_w,
                &router_bias,
                &cfg,
            )?);
        }
    }
    crate::gpu::phase_add(
        crate::gpu::PHASE_ROUTER,
        t_router.elapsed().as_nanos() as u64,
    );
    if tr.enabled() {
        // diagnostics: per-token selected expert ids then weights (f32), so an
        // offline recompute can resolve selection ambiguity exactly
        let mut flat = Vec::with_capacity(nt * 2 * cfg.n_expert_used);
        for sel in &sels {
            for &e in &sel.experts {
                flat.push(e as f32);
            }
            for &wt in &sel.weights {
                flat.push(wt);
            }
        }
        tr.dump(
            &format!("l{il:02}_router_sel"),
            "per token: n_expert_used ids (as f32) then n_expert_used weights; len=nt*2*n_expert_used",
            &flat,
        );
    }

    // per-(token, slot) expert outputs, expert-major compute.
    // N2-1 Step 2: expert slabs are read in CHUNKS via
    // `WeightSource::read_experts_batch` — one overlapped Direct I/O batch
    // per tensor per chunk instead of three sequential preads per expert
    // (sequential-preed fallback when the native lib is unavailable).
    // NUMERICALLY IDENTICAL to the old per-expert loop: slot_output for
    // (t, slot) depends only on that expert's slab bytes + xs + the slot
    // weight, so the expert processing ORDER cannot change any output; the
    // chunk order is deterministic (group_by_expert yields unique experts
    // ascending). Aggregation below is untouched (slot order is
    // load-bearing; moe::aggregate_slots keeps it).
    // CPU routed-expert section (timed under BEAST_NATIVE_GPU_STATS).
    // N3-2 E2E: slab fetch_batch_with (kernels inside callback) when attached,
    // else legacy Direct I/O batch; both via routed_expert_slots.
    let slots = crate::gpu::time_phase(crate::gpu::PHASE_FFN_ROUTED, || {
        routed_expert_slots(w, il, hp, &cfg, xs, &sels, gate_qt, up_qt, down_qt)
    })?;

    // Shared expert for all tokens up front (batched GPU path; CPU
    // path stays per-token below). Aggregation stays slot-order.
    let shexp_all: Option<Vec<f32>> = if nt > 1 {
        shexp_dev
            .as_ref()
            .map(|(g, u, d)| {
                moe::shared_expert_ffn_dev_batch(g, u, d, xs, nt, n_embd, cfg.swiglu_clamp_shexp)
            })
            .transpose()?
    } else {
        None
    };
    // aggregate in SLOT order + shared expert + y = moe + shexp (:1220)
    let mut out = vec![0.0f32; n_embd * nt];
    for t in 0..nt {
        let refs: Vec<&[f32]> = slots[t].iter().map(|v| v.as_slice()).collect();
        let moe_out = moe::aggregate_slots(&refs)?;
        let shexp = if let Some(all) = &shexp_all {
            all[t * n_embd..(t + 1) * n_embd].to_vec()
        } else if let Some((g, u, d)) = &shexp_dev {
            moe::shared_expert_ffn_dev(
                g,
                u,
                d,
                &xs[t * n_embd..(t + 1) * n_embd],
                cfg.swiglu_clamp_shexp,
            )?
        } else {
            crate::gpu::time_phase(crate::gpu::PHASE_DENSE_CPU, || {
                moe::shared_expert_ffn(
                    gsh_qt,
                    &gate_shexp,
                    ush_qt,
                    &up_shexp,
                    dsh_qt,
                    &down_shexp,
                    &xs[t * n_embd..(t + 1) * n_embd],
                    cfg.swiglu_clamp_shexp,
                )
            })?
        };
        let dst = &mut out[t * n_embd..(t + 1) * n_embd];
        for ((o, m), s) in dst.iter_mut().zip(moe_out.iter()).zip(shexp.iter()) {
            *o = *m + *s;
        }
    }
    Ok(out)
}

/// N3-1 Step 3: per-layer residency gate for the fused sub-block path. HC
/// mixes (attn + ffn), the router and the three shared-expert weights must
/// ALL be resident (the attention projections are gated separately inside
/// the backend — a non-resident projection falls back to the legacy step,
/// which still produces the HC row itself). The Stage-1 A/B env switches
/// ([`crate::gpu::hc_disabled`] & co.) keep their meaning: a disabled
/// component disqualifies the layer from fusion.
fn layer_fusion_ready(w: &dyn WeightSource, il: usize) -> bool {
    use crate::gpu;
    let Some(g) = w.gpu_dense() else {
        return false;
    };
    if gpu::hc_disabled() || gpu::router_disabled() || gpu::shexp_disabled() {
        return false;
    }
    [
        lw(il, "hc_attn_fn.weight"),
        lw(il, "hc_ffn_fn.weight"),
        lw(il, "ffn_gate_inp.weight"),
        lw(il, "ffn_gate_shexp.weight"),
        lw(il, "ffn_up_shexp.weight"),
        lw(il, "ffn_down_shexp.weight"),
    ]
    .iter()
    .all(|n| g.get(n).is_some())
}

/// N3-1 Step 3: the FUSED per-layer body (nt == 1 only) — the same
/// orchestration as the legacy loop body of `run_forward_at_inner` (steps
/// 2b-2l), with the dense GEMVs grouped into contiguous sub-blocks on the
/// global `DenseStream`:
///
///   - the HC-attn gemv is handed to the backend, which folds it into the
///     A+ projection sub-block (ONE sync for HC-attn + wq_a/wkv/comp/idx_proj);
///   - the HC-ffn gemv joins the C1 sub-block [hc_ffn, router, shexp gate,
///     shexp up] (ONE sync; gate/up share the `cur2` staging + quant);
///   - the shexp down-projection (C2) is enqueued WITHOUT a sync and fetched
///     AFTER the CPU routed experts — its GEMV runs under the expert time;
///   - every elementwise op (HC mixes, norms, routing, swiglu, aggregation)
///     stays on the CPU with the identical code on the identical inputs.
///
/// BIT-EXACTNESS: same kernels, same activation bytes, same op order for
/// every host computation — the reordering is only among INDEPENDENT device
/// work (the SHA anchor must hold; verified by replay2). Returns
/// `(inp3, ffn_pre)` — `ffn_pre` becomes the next layer's `pre_prev`.
#[allow(clippy::too_many_arguments)]
fn layer_body_fused(
    w: &mut dyn WeightSource,
    backend: &mut dyn SublayerBackend,
    il: usize,
    hp: &Deepseek41Hparams,
    inp: &[f32],
    tokens: &[u32],
    pos: &[i64],
    pre_prev: Option<&Vec<f32>>,
    tr: &TraceDumps,
) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
    use beast_ffi::cuda::Item;
    let n_embd = hp.n_embd;
    let nt = 1usize;
    assert_eq!(inp.len(), hc::HC_MULT * n_embd * nt);

    // 2b. HC-attn mixes: gather + rms-norm on the host; the gemv itself is
    //     folded into the backend's A+ sub-block (handed over below).
    let hc_scale = w.read_f32(&lw(il, "hc_attn_scale.weight"))?;
    let hc_base = w.read_f32(&lw(il, "hc_attn_base.weight"))?;
    let col1 = hc::hc_normed_col(inp, n_embd, 0, hp.norm_rms_eps)?;
    let hc_attn_dev = w
        .gpu_dense()
        .and_then(|g| g.get(&lw(il, "hc_attn_fn.weight")))
        .cloned()
        .ok_or_else(|| {
            EngineError::Shape(format!(
                "layer {il}: fused path requires resident hc_attn_fn"
            ))
        })?;

    // 2c. attention pre-collapse (unchanged)
    let mut cur = vec![0.0f32; n_embd * nt];
    crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || match pre_prev {
        Some(p) => hc::hc_pre(inp, n_embd, nt, p, &mut cur),
        None => hc::hc_stream_copy(inp, n_embd, nt, 0, &mut cur),
    });

    // 2d. attn_norm (unchanged)
    let aw = w.read_f32(&lw(il, "attn_norm.weight"))?;
    crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || {
        norm_rows(&aw, hp.norm_rms_eps, &mut cur, n_embd, nt)
    });

    // 2e. attention via the fused backend seam (A+/A2/B sub-blocks; the HC
    //     row comes back with the attention output)
    let (attn_out, hc_row) =
        backend.attention41_fused(w, il, &cur, tokens, pos, Some((hc_attn_dev, col1)))?;
    if attn_out.len() != n_embd * nt {
        return Err(EngineError::Shape(format!(
            "attention41_fused(layer {il}): len {} != {}",
            attn_out.len(),
            n_embd * nt
        )));
    }
    let hc_row = hc_row.ok_or_else(|| {
        EngineError::Shape(format!(
            "layer {il}: fused attention did not return the HC-attn row"
        ))
    })?;
    let attn_mix = crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || {
        hc::hc_mixes_from_row(
            &hc_row,
            &hc_scale,
            &hc_base,
            hp.hc_eps,
            hp.hc_sinkhorn_iters,
        )
    })?;
    if tr.enabled() {
        tr.dump(
            &format!("l{il:02}_attn_mix_pre"),
            "[HC, nt] pre[h*nt+t]; len=HC*nt",
            &attn_mix.pre,
        );
        tr.dump(
            &format!("l{il:02}_attn_mix_post"),
            "[HC, nt] post[h*nt+t]; len=HC*nt",
            &attn_mix.post,
        );
        tr.dump(
            &format!("l{il:02}_attn_mix_comb"),
            "[HC, HC, nt] comb[(dst*HC+src)*nt+t]; len=HC*HC*nt",
            &attn_mix.comb,
        );
    }
    tr.dump(
        &format!("l{il:02}_attn_out"),
        "(t,e) at t*n_embd+e; len=n_embd*nt",
        &attn_out,
    );

    // 2f. fold back into the residual (unchanged)
    let mut inp2 = vec![0.0f32; hc::HC_MULT * n_embd * nt];
    crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || {
        hc::hc_post(
            &attn_out,
            inp,
            &attn_mix.post,
            &attn_mix.comb,
            n_embd,
            nt,
            &mut inp2,
        )
    });
    tr.dump(
        &format!("l{il:02}_inp2"),
        "post-attn hc_post residual; (e,h,t) at e + h*n_embd + t*n_embd*hc; len=hc*n_embd*nt",
        &inp2,
    );

    // 2g'+2h+2i. HC-ffn col (host gather+norm) + FFN pre-collapse + ffn_norm
    //     (unchanged); the HC-ffn GEMV is folded into the C1 sub-block.
    let ffn_scale = w.read_f32(&lw(il, "hc_ffn_scale.weight"))?;
    let ffn_base = w.read_f32(&lw(il, "hc_ffn_base.weight"))?;
    let col2 = crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || {
        hc::hc_normed_col(&inp2, n_embd, 0, hp.norm_rms_eps)
    })?;
    let mut cur2 = vec![0.0f32; n_embd * nt];
    crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || {
        hc::hc_pre(&inp2, n_embd, nt, &attn_mix.pre, &mut cur2)
    });
    let fw = w.read_f32(&lw(il, "ffn_norm.weight"))?;
    crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || {
        norm_rows(&fw, hp.norm_rms_eps, &mut cur2, n_embd, nt)
    });
    tr.dump(
        &format!("l{il:02}_ffn_cur"),
        "post-ffn_norm FFN input; (t,e) at t*n_embd+e; len=n_embd*nt",
        &cur2,
    );

    // 2j'. C1 sub-block: [hc_ffn(col2), router(cur2), gate(cur2), up(cur2)]
    //      — ONE H2D (col2 + the shared cur2), ONE D2H + ONE sync.
    let cfg_moe = moe_cfg(hp, il)?;
    let hc_ffn_dev = w
        .gpu_dense()
        .and_then(|g| g.get(&lw(il, "hc_ffn_fn.weight")))
        .cloned()
        .ok_or_else(|| {
            EngineError::Shape(format!(
                "layer {il}: fused path requires resident hc_ffn_fn"
            ))
        })?;
    let router_dev = w
        .gpu_dense()
        .and_then(|g| g.get(&lw(il, "ffn_gate_inp.weight")))
        .cloned()
        .ok_or_else(|| {
            EngineError::Shape(format!("layer {il}: fused path requires resident router"))
        })?;
    if router_dev.n_rows() != cfg_moe.n_experts {
        return Err(EngineError::Shape(format!(
            "layer {il}: resident router rows {} != n_experts {}",
            router_dev.n_rows(),
            cfg_moe.n_experts
        )));
    }
    let shexp = {
        let Some(g) = w.gpu_dense() else {
            return Err(EngineError::Shape(format!(
                "layer {il}: fused path requires a GPU dense stack"
            )));
        };
        let a = g.get(&lw(il, "ffn_gate_shexp.weight")).cloned();
        let b = g.get(&lw(il, "ffn_up_shexp.weight")).cloned();
        let c = g.get(&lw(il, "ffn_down_shexp.weight")).cloned();
        match (a, b, c) {
            (Some(a), Some(b), Some(c)) => Some((a, b, c)),
            _ => None,
        }
    };
    let Some((sh_gate, sh_up, sh_down)) = shexp else {
        return Err(EngineError::Shape(format!(
            "layer {il}: fused path requires resident shexp"
        )));
    };
    // geometry (mirrors moe::shared_expert_ffn_dev's checks)
    let n_ff = sh_gate.n_rows();
    if n_ff == 0
        || sh_gate.n_cols() != n_embd
        || sh_up.n_rows() != n_ff
        || sh_up.n_cols() != n_embd
        || sh_down.n_rows() != n_embd
        || sh_down.n_cols() != n_ff
    {
        return Err(EngineError::Shape(format!(
            "layer {il}: fused shexp geometry: gate {}x{}, up {}x{}, down {}x{}",
            sh_gate.n_rows(),
            sh_gate.n_cols(),
            sh_up.n_rows(),
            sh_up.n_cols(),
            sh_down.n_rows(),
            sh_down.n_cols()
        )));
    }
    let router_bias = w.read_f32(&lw(il, "exp_probs_b.bias"))?;
    let gate_qt = w.quant_of(&lw(il, "ffn_gate_exps.weight"))?;
    let up_qt = w.quant_of(&lw(il, "ffn_up_exps.weight"))?;
    let down_qt = w.quant_of(&lw(il, "ffn_down_exps.weight"))?;

    let mut row2 = vec![0.0f32; hc::HC_MIX_DIM];
    let mut logits = vec![0.0f32; cfg_moe.n_experts];
    let mut gate_out = vec![0.0f32; n_ff];
    let mut up_out = vec![0.0f32; n_ff];
    crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || {
        beast_ffi::cuda::with_dense_stream(|s| {
            s.run(
                &[
                    Item {
                        w: &hc_ffn_dev,
                        x: &col2,
                    },
                    Item {
                        w: &router_dev,
                        x: &cur2,
                    },
                    Item {
                        w: &sh_gate,
                        x: &cur2,
                    },
                    Item {
                        w: &sh_up,
                        x: &cur2,
                    },
                ],
                &mut [&mut row2, &mut logits, &mut gate_out, &mut up_out],
            )
        })
    })?;

    let ffn_mix = crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || {
        hc::hc_mixes_from_row(
            &row2,
            &ffn_scale,
            &ffn_base,
            hp.hc_eps,
            hp.hc_sinkhorn_iters,
        )
    })?;
    if tr.enabled() {
        tr.dump(
            &format!("l{il:02}_ffn_mix_pre"),
            "[HC, nt] pre[h*nt+t]; len=HC*nt",
            &ffn_mix.pre,
        );
        tr.dump(
            &format!("l{il:02}_ffn_mix_post"),
            "[HC, nt] post[h*nt+t]; len=HC*nt",
            &ffn_mix.post,
        );
        tr.dump(
            &format!("l{il:02}_ffn_mix_comb"),
            "[HC, HC, nt] comb[(dst*HC+src)*nt+t]; len=HC*HC*nt",
            &ffn_mix.comb,
        );
    }

    // route (host — the identical router-only path of `layer_ffn`)
    let sel = crate::gpu::time_phase(crate::gpu::PHASE_ROUTER, || {
        moe::route_from_logits(logits, &router_bias, &cfg_moe)
    })?;
    let sels = vec![sel];
    if tr.enabled() {
        let mut flat = Vec::with_capacity(2 * cfg_moe.n_expert_used);
        for &e in &sels[0].experts {
            flat.push(e as f32);
        }
        for &wt in &sels[0].weights {
            flat.push(wt);
        }
        tr.dump(
            &format!("l{il:02}_router_sel"),
            "per token: n_expert_used ids (as f32) then n_expert_used weights; len=nt*2*n_expert_used",
            &flat,
        );
    }

    // swiglu (host — the shared expert's act, identical op to
    // moe::shared_expert_ffn_dev)
    let mut act = vec![0.0f32; n_ff];
    crate::gpu::time_phase(crate::gpu::PHASE_SHEXP, || {
        crate::ops::act::swiglu_clamp_rows(&gate_out, &up_out, cfg_moe.swiglu_clamp_shexp, &mut act)
    });

    // C2: enqueue the shared-expert down projection WITHOUT a sync — the
    // GEMV runs on the stream while the CPU routed experts below run.
    beast_ffi::cuda::with_dense_stream(|s| {
        s.enqueue(&Item {
            w: &sh_down,
            x: &act,
        })
    })?;

    // routed experts (host — IDENTICAL to `layer_ffn`'s expert-major section;
    // N3-2 E2E: same slab/kernel helper, C2 GPU down runs under this time).
    let slots = crate::gpu::time_phase(crate::gpu::PHASE_FFN_ROUTED, || {
        routed_expert_slots(w, il, hp, &cfg_moe, &cur2, &sels, gate_qt, up_qt, down_qt)
    })?;

    // fetch C2 (the down GEMV completed under the expert time)
    let mut shexp_out = vec![0.0f32; n_embd];
    crate::gpu::time_phase(crate::gpu::PHASE_CUDA_STREAM, || {
        beast_ffi::cuda::with_dense_stream(|s| s.fetch(&mut [&mut shexp_out]))
    })?;

    // aggregate in SLOT order + shared expert + y = moe + shexp (the
    // identical tail of `layer_ffn`; nt == 1)
    let mut ffn_out = vec![0.0f32; n_embd * nt];
    for t in 0..nt {
        let refs: Vec<&[f32]> = slots[t].iter().map(|v| v.as_slice()).collect();
        let moe_out = moe::aggregate_slots(&refs)?;
        let dst = &mut ffn_out[t * n_embd..(t + 1) * n_embd];
        for ((o, m), s) in dst.iter_mut().zip(moe_out.iter()).zip(shexp_out.iter()) {
            *o = *m + *s;
        }
    }
    tr.dump(
        &format!("l{il:02}_ffn_out"),
        "(t,e) at t*n_embd+e; len=n_embd*nt",
        &ffn_out,
    );

    // 2k. fold back (unchanged); 2l. cvec = identity (see run_forward docs)
    let mut inp3 = vec![0.0f32; hc::HC_MULT * n_embd * nt];
    crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || {
        hc::hc_post(
            &ffn_out,
            &inp2,
            &ffn_mix.post,
            &ffn_mix.comb,
            n_embd,
            nt,
            &mut inp3,
        )
    });
    tr.dump(
        &format!("l{il:02}_inp_out"),
        "post-ffn hc_post residual; (e,h,t) at e + h*n_embd + t*n_embd*hc; len=hc*n_embd*nt",
        &inp3,
    );

    Ok((inp3, ffn_mix.pre))
}

/// One `build_hc_mixes` call for a sublayer's weights (deepseek41.cpp:1162 /
/// :1177): hc_fn raw bytes + quant type, hc_scale [3], hc_base [24].
#[allow(clippy::too_many_arguments)]
fn hc_mixes_for(
    w: &mut dyn WeightSource,
    il: usize,
    role: &str, // "attn" | "ffn"
    x: &[f32],
    hp: &Deepseek41Hparams,
    nt: usize,
) -> Result<hc::HcMixes, EngineError> {
    let fn_name = lw(il, &format!("hc_{role}_fn.weight"));
    // N2-2 Step 2: resident GPU hc_fn (F32) when pinned — the CPU byte read
    // is skipped; build_hc_mixes_dev runs the resident GEMV per token.
    let fn_dev = if crate::gpu::hc_disabled() {
        None
    } else {
        w.gpu_dense().and_then(|g| g.get(&fn_name)).cloned()
    };
    let (fn_qt, fn_bytes) = match fn_dev {
        Some(_) => (QuantType::F32, Vec::new()),
        None => (w.quant_of(&fn_name)?, w.read_bytes(&fn_name)?),
    };
    let scale = w.read_f32(&lw(il, &format!("hc_{role}_scale.weight")))?;
    let base = w.read_f32(&lw(il, &format!("hc_{role}_base.weight")))?;
    Ok(hc::build_hc_mixes_dev(
        x,
        hp.n_embd,
        nt,
        fn_qt,
        &fn_bytes,
        fn_dev.as_ref(),
        &scale,
        &base,
        hp.norm_rms_eps,
        hp.hc_eps,
        hp.hc_sinkhorn_iters,
    )?)
}

// ---------------------------------------------------------------------------
// Debug trace (N1 divergence root-cause, 2026-12-21)
// ---------------------------------------------------------------------------

/// `BEAST_NATIVE_TRACE=<dir>`: when set, `run_forward` writes raw f32-LE state
/// dumps (`<dir>/<name>.f32bin`, one `meta.txt` line per dump: name, len,
/// layout) for offline analysis. UNSET (default) = no writes, zero behavior
/// change. Diagnostics only — no parity gate reads these files.
struct TraceDumps {
    dir: Option<std::path::PathBuf>,
}

impl TraceDumps {
    fn from_env() -> Self {
        Self {
            dir: std::env::var("BEAST_NATIVE_TRACE")
                .ok()
                .map(std::path::PathBuf::from),
        }
    }

    fn enabled(&self) -> bool {
        self.dir.is_some()
    }

    fn dump(&self, name: &str, layout: &str, xs: &[f32]) {
        let Some(dir) = &self.dir else { return };
        if let Err(e) = std::fs::create_dir_all(dir) {
            eprintln!("trace: mkdir {}: {e}", dir.display());
            return;
        }
        let mut bytes = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        if let Err(e) = std::fs::write(dir.join(format!("{name}.f32bin")), &bytes) {
            eprintln!("trace: write {name}: {e}");
            return;
        }
        use std::io::Write;
        if let Err(e) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("meta.txt"))
            .and_then(|mut f| writeln!(f, "{name}\t{}\t{layout}", xs.len()))
        {
            eprintln!("trace: meta {name}: {e}");
        }
    }
}

/// The full dense-recompute forward (deepseek41.cpp:949-1247 orchestration).
///
/// Returns the FINAL-POSITION logits `[n_vocab]` — the single-batch prefill
/// contract (`llama_get_logits` = last ubatch's output rows,
/// llama-context.cpp:1389-1410; bench capture llama-bench.cpp:2192-2198).
/// Positions are `0..nt` (single full prefill from position 0, port-notes
/// §3; dense path, no pruning — port-notes §5.5).
///
/// Call graph (C++ line → here):
/// - :961  embed (`embed`)  →  :1040 repeat to HC×4
/// - :1141-1145 engram inject (PLE layers only; `SublayerBackend`)
/// - :1162 `hc::build_hc_mixes` (attn)
/// - :1164-1166 `hc::hc_pre` — copy-0 identity at layer 0 (`pre_prev == None`),
///   else the PREVIOUS layer's FFN pre-mix ("single-pass mHC ... collapse the
///   stream lags one sublayer", :1043-1044)
/// - :1168 attn_norm (`norm_rows`)
/// - :1171 attention (`SublayerBackend` → Agent A)
/// - :1173 `hc::hc_post`
/// - :1177-1178 `hc::build_hc_mixes` (ffn); `pre_prev = ffn_mix.pre`
/// - :1180 `hc::hc_pre` with THIS layer's `attn_mix.pre`
/// - :1187 ffn_norm (`norm_rows`)
/// - :1190-1221 MoE + shared (`layer_ffn`, expert-major D5)
/// - :1223 `hc::hc_post`
/// - :1224 cvec — IDENTITY for the frozen replay: no cvec tensors exist in
///   the model (tensor-table census) and `llama_adapter_cvec::apply_to`
///   returns `cur` unchanged when `tensor_for(il) == nullptr`
///   (llama-adapter.cpp:16-31)
/// - :1236 final `hc::hc_pre` with the last FFN's pre-mix ("no hc_head",
///   deepseek41.cpp:1235-1236) → :1239 output_norm → :1243 output head
///   (Q6_K, GGUF `[n_embd, n_vocab]` dim0-contiguous → matmul rows = vocab).
pub fn run_forward(
    w: &mut dyn WeightSource,
    tokens: &[u32],
    backend: &mut dyn SublayerBackend,
) -> Result<Vec<f32>, EngineError> {
    let pos: Vec<i64> = (0..tokens.len() as i64).collect();
    run_forward_at(w, tokens, &pos, backend)
}

/// `run_forward` with EXPLICIT positions (N2-1 incremental decode): the
/// orchestration is byte-for-byte the dense one — every step of it is a pure
/// per-token-column function (embed, HC mixes + sinkhorn, norms, engram,
/// attention via the backend, expert-major MoE, output head on the LAST
/// column) — so calling it with `tokens = [tok]`, `pos = [t]` runs ONE
/// single-token step whose logits are bit-identical to the dense recompute's
/// last position, PROVIDED the backend's attention dispatches to the
/// append-only cached-key path (`attention::build_attention41_step`) instead
/// of rebuilding the whole sequence. `run_forward` is exactly this function
/// with `pos = 0..nt` (the dense-recompute contract).
pub fn run_forward_at(
    w: &mut dyn WeightSource,
    tokens: &[u32],
    pos: &[i64],
    backend: &mut dyn SublayerBackend,
) -> Result<Vec<f32>, EngineError> {
    // N2-2 Step 2 phase timing (env BEAST_NATIVE_GPU_STATS; no-op otherwise)
    let t0 = std::time::Instant::now();
    let r = run_forward_at_inner(w, tokens, pos, backend);
    crate::gpu::phase_add(crate::gpu::PHASE_TOTAL, t0.elapsed().as_nanos() as u64);
    crate::gpu::phase_forward();
    crate::gpu::phase_tokens(tokens.len());
    r
}

fn run_forward_at_inner(
    w: &mut dyn WeightSource,
    tokens: &[u32],
    pos: &[i64],
    backend: &mut dyn SublayerBackend,
) -> Result<Vec<f32>, EngineError> {
    match run_forward_at_inner_ex(w, tokens, pos, backend, None)? {
        ForwardOutcome::Logits(l) => Ok(l),
        // Unreachable: split is None on this path.
        ForwardOutcome::Stage2(_) => Err(EngineError::Shape(
            "run_forward_at_inner: Stage2 outcome without split".into(),
        )),
        ForwardOutcome::Captured(_) => Err(EngineError::Shape(
            "run_forward_at_inner: captured outcome without split".into(),
        )),
        ForwardOutcome::CapturedBatch(_) => Err(EngineError::Shape(
            "run_forward_at_inner: batched capture outcome without split".into(),
        )),
    }
}

enum ForwardOutcome {
    Logits(Vec<f32>),
    Stage2(crate::stage2_client::Stage2Response),
    /// Bisect capture mode: the Stage-1 payload that WOULD be shipped
    /// (hidden + HC residual + Layer-20 HCA state), returned instead of
    /// sending it. Used by the `--stage2-bisect-pos0` diagnostic.
    Captured(Stage2Payload),
    /// Batched Stage-1 capture: one `Stage2Payload` per token position
    /// (`forward_stage1_batch`, `start_pos == 0` only). The batched
    /// dense forward writes all `nt` KV rows; payloads are sliced
    /// per-token from the final residual stream / FFN pre-mix.
    CapturedBatch(Vec<Stage2Payload>),
}

/// Stage-1 payload for one single-token step at `start_layer` (the exact
/// bytes the Stage-2 wire frame carries, before dtype encoding).
#[derive(Debug, Clone)]
pub struct Stage2Payload {
    pub hidden: Vec<f32>,
    pub hc_residual: Vec<f32>,
    pub hca: crate::stage2_client::HcaState,
    /// Layer-32 FFN pre-mix (`[HC]` for the single token; `nt == 1`),
    /// shipped as the trailing `pre_prev` field under
    /// `FLAG_HAS_PRE_PREV`. After the L0..32 loop, `pre_prev` holds
    /// exactly this layer's FFN `pre` (legacy 2g / fused `ffn_pre`).
    pub pre_prev: [f32; 4],
}

/// Convert a single-token capture to a batched-ship payload.
pub fn to_batch_payload(p: &Stage2Payload) -> crate::stage2_client::BatchPayload {
    crate::stage2_client::BatchPayload {
        hidden: p.hidden.clone(),
        hc_residual: p.hc_residual.clone(),
        hca: p.hca.clone(),
        pre_prev: p.pre_prev,
    }
}

/// Split-forward mode for `run_forward_at_inner_ex`: ship to a live
/// Stage-2 client, or capture the payload for the bisect diagnostic.
enum Split<'a> {
    Ship(&'a mut crate::stage2_client::Stage2Client, usize),
    Capture(usize),
    CaptureBatch(usize),
}

impl Split<'_> {
    fn start_layer(&self) -> usize {
        match self {
            Split::Ship(_, s) => *s,
            Split::Capture(s) => *s,
            Split::CaptureBatch(s) => *s,
        }
    }
}

/// N3-4 Step 1: single-token Stage-1 forward + Stage-2 ship.
/// Executes layers `0..start_layer` locally (start_layer must be 33 —
/// the HCA capture assumes the L33-39 ratio-1 stack), captures the
/// Layer-20 HCA state, ships `hidden` (HC channel 0) + the full HC
/// residual stream + HCA payload + the Layer-32 FFN `pre_prev`
/// (trailing, `FLAG_HAS_PRE_PREV`, every token step), and returns the
/// Stage-2 response. `start_layer` != 33 fails loud in the client,
/// before any work.
pub fn run_forward_at_stage2(
    w: &mut dyn WeightSource,
    tokens: &[u32],
    pos: &[i64],
    backend: &mut dyn SublayerBackend,
    client: &mut crate::stage2_client::Stage2Client,
    start_layer: usize,
) -> Result<crate::stage2_client::Stage2Response, EngineError> {
    crate::stage2_client::validate_start_layer(start_layer)?;
    match run_forward_at_inner_ex(
        w,
        tokens,
        pos,
        backend,
        Some(Split::Ship(client, start_layer)),
    )? {
        ForwardOutcome::Stage2(r) => Ok(r),
        ForwardOutcome::Logits(_) => Err(EngineError::Shape(
            "run_forward_at_stage2: local outcome with split set".into(),
        )),
        ForwardOutcome::Captured(_) => Err(EngineError::Shape(
            "run_forward_at_stage2: captured outcome from ship path".into(),
        )),
        ForwardOutcome::CapturedBatch(_) => Err(EngineError::Shape(
            "run_forward_at_stage2: batched capture outcome from ship path".into(),
        )),
    }
}

/// N3-4 bisect: run the split forward for ONE token at `pos` and return
/// the exact Stage-1 payload (hidden + HC residual + Layer-20 HCA state
/// + Layer-32 FFN `pre_prev`) WITHOUT shipping it.
///
/// Used by the `--stage2-bisect-pos0` diagnostic to dump the wire
/// payload alongside local reference vectors for the Mac side.
pub fn run_forward_at_stage2_capture(
    w: &mut dyn WeightSource,
    tokens: &[u32],
    pos: &[i64],
    backend: &mut dyn SublayerBackend,
    start_layer: usize,
) -> Result<Stage2Payload, EngineError> {
    crate::stage2_client::validate_start_layer(start_layer)?;
    match run_forward_at_inner_ex(w, tokens, pos, backend, Some(Split::Capture(start_layer)))? {
        ForwardOutcome::Captured(p) => Ok(p),
        ForwardOutcome::Logits(_) => Err(EngineError::Shape(
            "run_forward_at_stage2_capture: local outcome with capture set".into(),
        )),
        ForwardOutcome::Stage2(_) => Err(EngineError::Shape(
            "run_forward_at_stage2_capture: shipped outcome from capture path".into(),
        )),
        ForwardOutcome::CapturedBatch(_) => Err(EngineError::Shape(
            "run_forward_at_stage2_capture: batched capture outcome from capture path".into(),
        )),
    }
}

/// Batched Stage-1 prefill: run `L0..start_layer` for all `nt` tokens
/// in one pass and return one `Stage2Payload` per position, in order.
/// Any `start_pos` runs batched over the persistent KV/HCA/Engram
/// state (chunk 0 dense, later chunks append history rows), so a
/// subsequent chunk or nt=1 step at `start_pos + nt` sees the exact
/// same state as sequential `nt=1` prefill. `start_layer` must be 33
/// (HCA capture layout). Nothing is shipped on the wire — Pass 2
/// wires batched framing.
pub fn forward_stage1_batch(
    w: &mut dyn WeightSource,
    backend: &mut dyn SublayerBackend,
    tokens: &[u32],
    start_pos: usize,
    start_layer: usize,
) -> Result<Vec<Stage2Payload>, EngineError> {
    crate::stage2_client::validate_start_layer(start_layer)?;
    if tokens.is_empty() {
        return Err(EngineError::Shape(
            "forward_stage1_batch: empty tokens".into(),
        ));
    }
    let pos: Vec<i64> = (0..tokens.len())
        .map(|i| start_pos as i64 + i as i64)
        .collect();
    match run_forward_at_inner_ex(
        w,
        tokens,
        &pos,
        backend,
        Some(Split::CaptureBatch(start_layer)),
    )? {
        ForwardOutcome::CapturedBatch(p) => Ok(p),
        ForwardOutcome::Captured(_) => Err(EngineError::Shape(
            "forward_stage1_batch: single capture from batch path".into(),
        )),
        ForwardOutcome::Stage2(_) => Err(EngineError::Shape(
            "forward_stage1_batch: shipped outcome from capture path".into(),
        )),
        ForwardOutcome::Logits(_) => Err(EngineError::Shape(
            "forward_stage1_batch: local outcome with capture set".into(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_forward_at_inner_ex(
    w: &mut dyn WeightSource,
    tokens: &[u32],
    pos: &[i64],
    backend: &mut dyn SublayerBackend,
    split: Option<Split<'_>>,
) -> Result<ForwardOutcome, EngineError> {
    let stage1_t0 = std::time::Instant::now();
    let hp = w.hparams().clone();
    let nt = tokens.len();
    if nt == 0 {
        return Err(EngineError::Shape("empty token sequence".into()));
    }
    if pos.len() != nt {
        return Err(EngineError::Shape(format!(
            "pos length {} != token count {nt}",
            pos.len()
        )));
    }
    let n_embd = hp.n_embd;
    let hc = hp.hc_mult;
    if hc != hc::HC_MULT {
        return Err(EngineError::Shape(format!(
            "hc_mult {hc} != {} (deepseek4.cpp:412 GGML_ASSERT)",
            hc::HC_MULT
        )));
    }
    if let Some(split) = split.as_ref() {
        let start_layer = split.start_layer();
        // Stage-2 `step` consumes ONE token per call and appends one
        // comp row / window-K row per position, so the Ship path is
        // single-token only: callers ship prompt tokens one by one
        // (batched L0..32 prefill cannot be shipped — server `step`
        // requires `hidden.len() == n_embd`). CaptureBatch is the
        // batched Stage-1 prefill: any contiguous chunk
        // `[pos[0] .. pos[0] + nt)` over the persistent KV/HCA state,
        // capturing per-token handoff payloads for later nt=1 shipping.
        let is_batch = matches!(split, Split::CaptureBatch(_));
        if is_batch {
            if pos[0] < 0 {
                return Err(EngineError::Shape(format!(
                    "stage2 batch capture: pos[0] < 0 (got {pos:?})"
                )));
            }
            if pos.iter().enumerate().any(|(i, &p)| p != pos[0] + i as i64) {
                return Err(EngineError::Shape(format!(
                    "stage2 batch capture: pos must be contiguous (got {pos:?})"
                )));
            }
        } else if nt != 1 || pos[0] < 0 {
            return Err(EngineError::Shape(format!(
                "stage2 split: single-token forward required (nt {nt}, pos {:?})",
                pos
            )));
        }
        if start_layer >= hp.n_layer {
            return Err(EngineError::Shape(format!(
                "stage2 split: start_layer {start_layer} >= n_layer {}",
                hp.n_layer
            )));
        }
        // HCA capture guard: L33-39 must be compress-ratio-1 layers
        // reading Layer-20 comp rows with Layer-32 top-k (cand from
        // Layer 20). A different model layout fails loud, not wrong.
        if hp.compress_ratios.len() < hp.n_layer
            || hp.compress_ratios[33..hp.n_layer].iter().any(|&r| r != 1)
            || !hp.kv_source_layers.contains(&20)
            || !hp.indexer_source_layers.contains(&32)
            || !hp.indexer_source_layers.contains(&36)
            || hp.indexer_cand_src != 20
        {
            return Err(EngineError::Shape(
                "stage2 split: model layout is not the L33-39 ratio-1 HCA \
                 stack (Layer-20 comp, Layer-32 top-k, Layer-20 cand)"
                    .into(),
            ));
        }
    }
    backend.begin_forward(tokens, pos)?;

    let tr = TraceDumps::from_env();

    // 1. embedding + repeat to HC copies (deepseek41.cpp:961, :1040)
    let mut inp = embed(&hp, w, tokens)?; // [n_embd, HC, nt]
    tr.dump(
        "inp_embed",
        "(e,h,t) at e + h*n_embd + t*n_embd*hc; len=hc*n_embd*nt",
        &inp,
    );

    // "single-pass mHC" carry: previous layer's FFN pre-mix (deepseek41.cpp:1044)
    let mut pre_prev: Option<Vec<f32>> = None;

    // N3-1 Step 3: the fused sub-block decode path (nt == 1 only; per-layer
    // residency gate `layer_fusion_ready`). The legacy body below is
    // UNTOUCHED — BEAST_NATIVE_NO_GPU_FUSED, nt > 1 (prefill / dense
    // recompute) or a non-resident layer run the exact legacy orchestration.
    let fused_ok = nt == 1 && crate::gpu::fused_enabled() && w.gpu_dense().is_some();
    // N3-4 split: stop at start_layer — layers start_layer..n_layer and
    // the output head are never touched, so their weights are never read
    // (lazy WeightSource: no pread, no slab fetch, no GPU upload in the
    // distributed path). Local path: layer_limit == hp.n_layer, unchanged.
    let layer_limit = split.as_ref().map_or(hp.n_layer, |s| s.start_layer());

    for il in 0..layer_limit {
        // 2a. engram inject — PLE layers only (deepseek41.cpp:1141-1145)
        if hp.engram_index(il) >= 0 {
            let before = if tr.enabled() {
                Some(inp.clone())
            } else {
                None
            };
            inp = crate::gpu::time_phase(crate::gpu::PHASE_ENGRAM, || {
                backend.engram_inject(w, il, &inp, tokens, pos)
            })?;
            if let (Some(b), true) = (before, tr.enabled()) {
                let delta: Vec<f32> = inp.iter().zip(b.iter()).map(|(a, &x)| a - x).collect();
                tr.dump(
                    &format!("l{il:02}_engram_delta"),
                    "same layout as inp; len=hc*n_embd*nt",
                    &delta,
                );
            }
            if inp.len() != hc * n_embd * nt {
                return Err(EngineError::Shape(format!(
                    "engram_inject(layer {il}): len {} != {}",
                    inp.len(),
                    hc * n_embd * nt
                )));
            }
        }

        // 2b-2l FUSED (nt == 1, residency gate): one function, sub-blocks on
        // the global DenseStream; the legacy body below stays the control.
        if fused_ok && layer_fusion_ready(w, il) {
            let (inp_next, ffn_pre) = layer_body_fused(
                w,
                backend,
                il,
                &hp,
                &inp,
                tokens,
                pos,
                pre_prev.as_ref(),
                &tr,
            )?;
            pre_prev = Some(ffn_pre);
            inp = inp_next;
            continue;
        }

        // 2b. attention HC mixes (:1162)
        let attn_mix = crate::gpu::time_phase(crate::gpu::PHASE_HC, || {
            hc_mixes_for(w, il, "attn", &inp, &hp, nt)
        })?;
        if tr.enabled() {
            tr.dump(
                &format!("l{il:02}_attn_mix_pre"),
                "[HC, nt] pre[h*nt+t]; len=HC*nt",
                &attn_mix.pre,
            );
            tr.dump(
                &format!("l{il:02}_attn_mix_post"),
                "[HC, nt] post[h*nt+t]; len=HC*nt",
                &attn_mix.post,
            );
            tr.dump(
                &format!("l{il:02}_attn_mix_comb"),
                "[HC, HC, nt] comb[(dst*HC+src)*nt+t]; len=HC*HC*nt",
                &attn_mix.comb,
            );
        }

        // 2c. attention pre-collapse (:1164-1166): identity copy-0 at layer 0,
        //     else the previous layer's FFN pre-mix
        let mut cur = vec![0.0f32; n_embd * nt];
        crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || match pre_prev.as_ref() {
            Some(p) => hc::hc_pre(&inp, n_embd, nt, p, &mut cur),
            None => hc::hc_stream_copy(&inp, n_embd, nt, 0, &mut cur),
        });

        // 2d. attn_norm (:1168)
        let aw = w.read_f32(&lw(il, "attn_norm.weight"))?;
        crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || {
            norm_rows(&aw, hp.norm_rms_eps, &mut cur, n_embd, nt)
        });
        tr.dump(
            &format!("l{il:02}_attn_cur"),
            "post-attn_norm attention input; (t,e) at t*n_embd+e; len=n_embd*nt",
            &cur,
        );

        // 2e. attention (:1171) — Agent A
        let cur = crate::gpu::time_phase(crate::gpu::PHASE_ATTN, || {
            backend.attention41(w, il, &cur, tokens, pos)
        })?;
        if cur.len() != n_embd * nt {
            return Err(EngineError::Shape(format!(
                "attention41(layer {il}): len {} != {}",
                cur.len(),
                n_embd * nt
            )));
        }
        tr.dump(
            &format!("l{il:02}_attn_out"),
            "(t,e) at t*n_embd+e; len=n_embd*nt",
            &cur,
        );

        // 2f. fold back into the residual (:1173)
        let mut inp2 = vec![0.0f32; hc * n_embd * nt];
        crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || {
            hc::hc_post(
                &cur,
                &inp,
                &attn_mix.post,
                &attn_mix.comb,
                n_embd,
                nt,
                &mut inp2,
            )
        });
        tr.dump(
            &format!("l{il:02}_inp2"),
            "post-attn hc_post residual; (e,h,t) at e + h*n_embd + t*n_embd*hc; len=hc*n_embd*nt",
            &inp2,
        );

        // 2g. FFN HC mixes (:1177-1178); pre_prev becomes this layer's FFN pre
        let ffn_mix = crate::gpu::time_phase(crate::gpu::PHASE_HC, || {
            hc_mixes_for(w, il, "ffn", &inp2, &hp, nt)
        })?;
        if tr.enabled() {
            tr.dump(
                &format!("l{il:02}_ffn_mix_pre"),
                "[HC, nt] pre[h*nt+t]; len=HC*nt",
                &ffn_mix.pre,
            );
            tr.dump(
                &format!("l{il:02}_ffn_mix_post"),
                "[HC, nt] post[h*nt+t]; len=HC*nt",
                &ffn_mix.post,
            );
            tr.dump(
                &format!("l{il:02}_ffn_mix_comb"),
                "[HC, HC, nt] comb[(dst*HC+src)*nt+t]; len=HC*HC*nt",
                &ffn_mix.comb,
            );
        }
        let hc::HcMixes {
            pre: ffn_pre,
            post: ffn_post,
            comb: ffn_comb,
        } = ffn_mix;
        pre_prev = Some(ffn_pre);

        // 2h. FFN pre-collapse uses THIS layer's attn pre-mix (:1180)
        let mut cur = vec![0.0f32; n_embd * nt];
        crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || {
            hc::hc_pre(&inp2, n_embd, nt, &attn_mix.pre, &mut cur)
        });

        // 2i. ffn_norm (:1187)
        let fw = w.read_f32(&lw(il, "ffn_norm.weight"))?;
        crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || {
            norm_rows(&fw, hp.norm_rms_eps, &mut cur, n_embd, nt)
        });
        tr.dump(
            &format!("l{il:02}_ffn_cur"),
            "post-ffn_norm FFN input; (t,e) at t*n_embd+e; len=n_embd*nt",
            &cur,
        );

        // 2j. routed MoE + shared expert (:1190-1221)
        let ffn_out =
            crate::gpu::time_phase(crate::gpu::PHASE_FFN, || layer_ffn(w, il, &hp, &cur, &tr))?;
        tr.dump(
            &format!("l{il:02}_ffn_out"),
            "(t,e) at t*n_embd+e; len=n_embd*nt",
            &ffn_out,
        );

        // 2k. fold back (:1223); 2l. cvec (:1224) = identity (see fn docs)
        let mut inp3 = vec![0.0f32; hc * n_embd * nt];
        crate::gpu::time_phase(crate::gpu::PHASE_HC_NORMS, || {
            hc::hc_post(&ffn_out, &inp2, &ffn_post, &ffn_comb, n_embd, nt, &mut inp3)
        });
        tr.dump(
            &format!("l{il:02}_inp_out"),
            "(e,h,t) at e + h*n_embd + t*n_embd*hc; len=hc*n_embd*nt",
            &inp3,
        );
        inp = inp3;
    }
    backend.end_forward();

    // N3-4 split: ship the residual stream entering start_layer and
    // return the Stage-2 response. `inp` here is the post-hc_post
    // stream [n_embd, HC, nt=1] at `e + h*n_embd` (see layer body
    // docs): hc_residual = the full stream, hidden = channel 0
    // (`inp[..n_embd]`) — Stage-2 uses it only as the fallback when
    // hc_residual is absent (stage2.rs `step`), and its first-layer
    // hc_pre collapse uses the shipped `pre_prev`. This is NOT a
    // hc_pre-collapsed activation.
    // Layer-32 FFN `pre_prev`: after the L0..32 loop, `pre_prev` is
    // exactly layer 32's FFN `pre` ([HC, nt] with nt == 1, enforced by
    // the split guard above) — the vector L33's hc_pre must collapse
    // with. Capture it on EVERY token step, fail loud if the loop did
    // not set it or its shape is not [HC].
    if let Some(split) = split {
        let stage1_ms = stage1_t0.elapsed().as_secs_f64() * 1e3;
        // PHASE_TOTAL / forward count for the LOCAL Stage-1 work only
        // (excludes the LAN ship + Stage-2 compute, which stage1_ms
        // also excludes). Without this, --stage2-addr breakdowns
        // divided by zero forwards and printed total 0.0.
        crate::gpu::phase_add(
            crate::gpu::PHASE_TOTAL,
            stage1_t0.elapsed().as_nanos() as u64,
        );
        crate::gpu::phase_forward();
        crate::gpu::phase_tokens(nt);
        let start_layer = split.start_layer();
        // Batched capture: one payload per token from the final
        // residual stream + FFN pre-mix, HCA captured per position.
        if matches!(split, Split::CaptureBatch(_)) {
            let Some(pp) = pre_prev.as_ref() else {
                return Err(EngineError::Shape(
                    "stage2 batch capture: pre_prev unset after Stage-1 layers".into(),
                ));
            };
            if pp.len() != hc::HC_MULT * nt {
                return Err(EngineError::Shape(format!(
                    "stage2 batch capture: pre_prev len {} != HC*nt {}",
                    pp.len(),
                    hc::HC_MULT * nt
                )));
            }
            let hc_dim = hc * n_embd;
            let mut payloads = Vec::with_capacity(nt);
            for t in 0..nt {
                let hc_residual: Vec<f32> = inp[t * hc_dim..(t + 1) * hc_dim].to_vec();
                let mut pre_prev_arr = [0.0f32; 4];
                for h in 0..hc {
                    pre_prev_arr[h] = pp[h * nt + t];
                }
                let global_pos = pos[t] as usize;
                let hca = backend.hca_state_for_position(global_pos)?.ok_or_else(|| {
                    EngineError::Shape(format!(
                        "stage2 batch capture: no HCA state for pos {global_pos} (Layer-20 comp / \
                         Layer-32 top-k / Layer-20 cand)"
                    ))
                })?;
                if hca.comp_dim != hp.n_embd_head + hp.indexer_head_size
                    || hca.comp_rows.len() != hca.comp_dim
                {
                    return Err(EngineError::Shape(format!(
                        "stage2 batch capture: HCA comp row shape {}x{} != 1 x {} (pos {t})",
                        hca.comp_rows.len(),
                        hca.comp_dim,
                        hp.n_embd_head + hp.indexer_head_size
                    )));
                }
                payloads.push(Stage2Payload {
                    hidden: hc_residual[..n_embd].to_vec(),
                    hc_residual,
                    hca,
                    pre_prev: pre_prev_arr,
                });
            }
            let _ = stage1_ms;
            return Ok(ForwardOutcome::CapturedBatch(payloads));
        }
        let position = pos[0] as usize;
        let pre_prev_arr: [f32; 4] = match pre_prev.as_deref() {
            Some(pp) if pp.len() == hc::HC_MULT => {
                let mut arr = [0.0f32; 4];
                arr.copy_from_slice(pp);
                arr
            }
            Some(pp) => {
                return Err(EngineError::Shape(format!(
                    "stage2 split: pre_prev len {} != HC {} (start_layer {start_layer})",
                    pp.len(),
                    hc::HC_MULT
                )));
            }
            None => {
                return Err(EngineError::Shape(
                    "stage2 split: pre_prev unset after Stage-1 layers".into(),
                ));
            }
        };
        let hca = backend.hca_state_for_position(position)?.ok_or_else(|| {
            EngineError::Shape(
                "stage2 split: backend did not capture HCA state (Layer-20 comp / \
                     Layer-32 top-k / Layer-20 cand)"
                    .into(),
            )
        })?;
        if hca.comp_dim != hp.n_embd_head + hp.indexer_head_size
            || hca.comp_rows.len() != hca.comp_dim
        {
            return Err(EngineError::Shape(format!(
                "stage2 split: HCA comp row shape {}x{} != 1 x {}",
                hca.comp_rows.len(),
                hca.comp_dim,
                hp.n_embd_head + hp.indexer_head_size
            )));
        }
        let hidden: Vec<f32> = inp[..n_embd].to_vec();
        let hc_residual: Vec<f32> = inp.clone();
        match split {
            Split::Ship(client, _) => {
                let resp = client.step_with_pre_prev(
                    &hidden,
                    Some(&hc_residual),
                    Some(&hca),
                    position,
                    Some(&pre_prev_arr),
                )?;
                eprintln!(
                    "stage2: pos={position} start_layer={start_layer} stage1_ms={stage1_ms:.3} \
                     lan_rtt_ms={:.3} stage2_compute_ms={:.3} stage2_serialize_ms={:.3} \
                     total_ms={:.3} token={} k={}",
                    resp.rtt_us as f64 / 1e3,
                    resp.t_compute_us as f64 / 1e3,
                    resp.t_serialize_us as f64 / 1e3,
                    stage1_ms + resp.rtt_us as f64 / 1e3,
                    resp.selected_token,
                    resp.ids.len()
                );
                return Ok(ForwardOutcome::Stage2(resp));
            }
            Split::Capture(_) => {
                return Ok(ForwardOutcome::Captured(Stage2Payload {
                    hidden,
                    hc_residual,
                    hca,
                    pre_prev: pre_prev_arr,
                }));
            }
            // Handled above (batched capture returns before this match).
            Split::CaptureBatch(_) => unreachable!("CaptureBatch handled above"),
        }
    }

    // 3. output head (:1230-1246). No hc_head: collapse with the LAST FFN's
    //    pre-mix (:1235-1236), output_norm (:1239), output Q6_K matmul (:1243).
    let pre = pre_prev.expect("layer 0 always sets pre_prev");
    let mut cur = vec![0.0f32; n_embd * nt];
    hc::hc_pre(&inp, n_embd, nt, &pre, &mut cur);

    // only the final position's logits are consumed (llama-context.cpp:1389-1410);
    // norms are per-column so normalizing just the last column is equivalent
    let onorm = w.read_f32("output_norm.weight")?;
    let mut last = vec![0.0f32; n_embd];
    rms_norm_row(
        &cur[(nt - 1) * n_embd..nt * n_embd],
        hp.norm_rms_eps,
        &mut last,
    );
    let normed = last.clone();
    mul_weight_row(&onorm, &normed, &mut last);
    tr.dump("final_cur", "(t,e) at t*n_embd+e; len=n_embd*nt", &cur);
    tr.dump(
        "final_last",
        "len=n_embd (post output_norm + weight mul)",
        &last,
    );

    // output.weight: GGUF [n_embd, n_vocab] dim0-contiguous → the matmul
    // "rows" are vocab entries; row v = column v = contiguous n_embd block
    // (aligned: n_embd % block_elems == 0 for the quant types in play).
    // N2-2 Step 2: resident GPU output head when pinned (the CPU byte read
    // is skipped); the Q6_K kernel reproduces matmul's activation
    // quantization + dot structure (Step-1 contract).
    let logits = crate::gpu::time_phase(
        crate::gpu::PHASE_HEAD,
        || -> Result<Vec<f32>, EngineError> {
            if !crate::gpu::head_disabled() {
                if let Some(dev) = w.gpu_dense().and_then(|g| g.get("output.weight")).cloned() {
                    if dev.n_rows() != hp.n_vocab || dev.n_cols() != n_embd {
                        return Err(EngineError::Shape(format!(
                            "output head: resident geometry {}x{} != {}x{n_embd}",
                            dev.n_rows(),
                            dev.n_cols(),
                            hp.n_vocab
                        )));
                    }
                    let mut logits = vec![0.0f32; hp.n_vocab];
                    if crate::gpu::fused_enabled() {
                        // N3-1 Step 3: the head is ONE gemv — run it through
                        // the fused stream (pinned staging, same kernel) for
                        // a single stream + unified stats.
                        beast_ffi::cuda::with_dense_stream(|s| {
                            s.run(
                                &[beast_ffi::cuda::Item { w: &dev, x: &last }],
                                &mut [&mut logits],
                            )
                        })?;
                    } else {
                        dev.gemv(&last, &mut logits)?;
                    }
                    return Ok(logits);
                }
            }
            let out_qt = w.quant_of("output.weight")?;
            let out_bytes = w.read_bytes("output.weight")?;
            let be = out_qt.block_elems();
            let bb = out_qt.block_bytes();
            if !n_embd.is_multiple_of(be) {
                return Err(EngineError::Shape(format!(
                    "output: n_embd {n_embd} not a multiple of {} block elems",
                    out_qt.name()
                )));
            }
            let row_bytes = n_embd / be * bb;
            if out_bytes.len() != hp.n_vocab * row_bytes {
                return Err(EngineError::Shape(format!(
                    "output: {} bytes != n_vocab {} * row_bytes {row_bytes}",
                    out_bytes.len(),
                    hp.n_vocab
                )));
            }
            let mut logits = vec![0.0f32; hp.n_vocab];
            crate::gpu::time_phase(crate::gpu::PHASE_DENSE_CPU, || {
                dense_matmul(out_qt, &out_bytes, hp.n_vocab, n_embd, &last, &mut logits)
            })?;
            Ok(logits)
        },
    )?;
    tr.dump("logits", "len=n_vocab", &logits);
    Ok(ForwardOutcome::Logits(logits))
}

impl Engine {
    /// Full dense-recompute forward (see `run_forward`). `backend` carries the
    /// agent-owned attention + engram sublayers (TODO(integration): wire
    /// `crate::attention` / engram inject — `UnwiredBackend` fails loud).
    pub fn forward(
        &mut self,
        tokens: &[u32],
        backend: &mut dyn SublayerBackend,
    ) -> Result<Vec<f32>, EngineError> {
        run_forward(self, tokens, backend)
    }

    /// `forward` with explicit positions — the N2-1 incremental single-token
    /// step entry (see `run_forward_at`).
    pub fn forward_at(
        &mut self,
        tokens: &[u32],
        pos: &[i64],
        backend: &mut dyn SublayerBackend,
    ) -> Result<Vec<f32>, EngineError> {
        run_forward_at(self, tokens, pos, backend)
    }

    /// N3-4 Step 1: Stage-1 forward (L0..start_layer) + Stage-2 ship.
    pub fn forward_at_stage2(
        &mut self,
        tokens: &[u32],
        pos: &[i64],
        backend: &mut dyn SublayerBackend,
        client: &mut crate::stage2_client::Stage2Client,
        start_layer: usize,
    ) -> Result<crate::stage2_client::Stage2Response, EngineError> {
        run_forward_at_stage2(self, tokens, pos, backend, client, start_layer)
    }

    /// Batched Stage-1 prefill (see `forward_stage1_batch`).
    pub fn forward_stage1_batch(
        &mut self,
        backend: &mut dyn SublayerBackend,
        tokens: &[u32],
        start_pos: usize,
        start_layer: usize,
    ) -> Result<Vec<Stage2Payload>, EngineError> {
        forward_stage1_batch(self, backend, tokens, start_pos, start_layer)
    }
}

// ---------------------------------------------------------------------------
// Greedy decode helpers (Replay 2)
// ---------------------------------------------------------------------------

/// Greedy argmax: strict `>`, FIRST max wins (llama-sampler.cpp:1054-1061,
/// :1114-1121; `--temp 0` chain, common/sampling.cpp:410-415). NaN behaves
/// exactly as in the C++ `if (logits[i] > max)` loop: any comparison with a
/// NaN is false, so a NaN at index 0 freezes index 0, and a NaN elsewhere
/// never wins.
pub fn greedy_argmax(logits: &[f32]) -> usize {
    assert!(!logits.is_empty(), "greedy_argmax: empty logits");
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best
}

/// `--ignore-eos` parity: copy -INFINITY onto ALL EOG ids (EOS BANNED,
/// generation continues; common/common.cpp:1826-1839). `is_eog` maps vocab id
/// → EOG membership (from `Tokenizer::is_eog`, the ported special_eog_ids
/// set, port-notes §2).
pub fn apply_eog_bias(logits: &mut [f32], is_eog: impl Fn(usize) -> bool) {
    for (i, v) in logits.iter_mut().enumerate() {
        if is_eog(i) {
            *v = f32::NEG_INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// Diag emitter (LLAMA_BEAST_DIAG schema)
// ---------------------------------------------------------------------------

/// Telemetry schema version (src/llama-beast-telemetry.h TELEMETRY_SCHEMA_VERSION).
pub const DIAG_SCHEMA: i64 = 1;
/// Top-k width used by the gate0 capture (llama-bench.cpp:2197: k = 20).
pub const DIAG_TOPK_K: usize = 20;

#[derive(Debug, Clone, Serialize)]
pub struct DiagTopkEntry {
    pub id: i32,
    pub score: f64,
}

/// One diag capture — field names/types/order matched to
/// artifacts/native/gate0/diag-bench.json and the oracle emitter
/// (llama-beast-telemetry.cpp:328-350). Consumed by `beast-check oracle`
/// (telemetry.rs compare_diag + oracle.rs run_gate).
#[derive(Debug, Clone, Serialize)]
pub struct DiagCapture {
    pub schema: i64,
    pub kind: &'static str,
    pub node: String,
    pub input_tokens: Vec<i32>,
    pub topk: Vec<DiagTopkEntry>,
    pub eos_rank: i32,
    pub eos_score: f64,
    pub has_nan: bool,
    pub has_inf: bool,
    pub greedy: Vec<i32>,
}

/// Top-k of the final-position logits, matching the oracle emitter EXACTLY
/// (llama-beast-telemetry.cpp:282-290), including its candidate-window quirk:
/// only the first `k*8` vocab ids are considered (`for i < n_logits && i <
/// kk*8`, :285). The C++ `partial_sort` tie order is unspecified; this port
/// uses score DESC, id ASC (deterministic; the gate compares ids as a set and
/// scores per-id, so tie order is absorbed — first_topk_divergence is a
/// report-only diagnostic).
pub fn diag_topk(logits: &[f32], k: usize) -> Vec<DiagTopkEntry> {
    let limit = logits.len().min(k.saturating_mul(8));
    let mut cand: Vec<(f32, i32)> = (0..limit).map(|i| (logits[i], i as i32)).collect();
    cand.sort_by(|a, b| {
        // NaN-safe total order: NaNs sort LAST (by id). The oracle's C++
        // partial_sort has unspecified NaN/tie behavior; the gate reads the
        // has_nan/has_inf flags, and tie order is absorbed by the set/score
        // comparison (first_topk_divergence is report-only).
        match (a.0.is_nan(), b.0.is_nan()) {
            (true, true) => a.1.cmp(&b.1),
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            }
        }
    });
    cand.iter()
        .take(k)
        .map(|&(s, id)| DiagTopkEntry {
            id,
            score: f64::from(s),
        })
        .collect()
}

/// Build a diag capture from the final-position logits (the llama-bench
/// capture semantics, llama-bench.cpp:2192-2199): NaN/Inf scan over ALL
/// logits, top-k, EOS rank/score (rank within top-k, or -2 = outside with
/// the full-logit score still recorded — llama-beast-telemetry.cpp:291-303).
pub fn diag_from_logits(
    node: &str,
    input_tokens: &[u32],
    logits: &[f32],
    eos_id: u32,
    k: usize,
) -> DiagCapture {
    let has_nan = logits.iter().any(|v| v.is_nan());
    let has_inf = logits.iter().any(|v| v.is_infinite());
    let topk = diag_topk(logits, k);
    let (eos_rank, eos_score) = match topk.iter().position(|e| e.id == eos_id as i32) {
        Some(r) => (r as i32, topk[r].score),
        None => {
            // not in top-k: record the full-logit score, rank = -2 (:297-303)
            let score = if (eos_id as usize) < logits.len() {
                f64::from(logits[eos_id as usize])
            } else {
                0.0 // :293 default when the id is out of range
            };
            (-2, score)
        }
    };
    DiagCapture {
        schema: DIAG_SCHEMA,
        kind: "diag",
        node: node.to_string(),
        input_tokens: input_tokens.iter().map(|&t| t as i32).collect(),
        topk,
        eos_rank,
        eos_score,
        has_nan,
        has_inf,
        greedy: Vec::new(),
    }
}

impl DiagCapture {
    /// Attach the greedy token ids (record_diag_greedy_token, :306-310).
    pub fn with_greedy(mut self, greedy: Vec<i32>) -> Self {
        self.greedy = greedy;
        self
    }
    /// Serialize to a serde_json Value (the `beast-check oracle` input shape).
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("diag capture serializes")
    }
}

// ---------------------------------------------------------------------------
// Tests — mock-layer forward (synthetic weights + stubbed agent sublayers)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe::MoeWeights;
    use std::collections::HashMap;

    use crate::quant::{f32_to_fp16, QuantType};

    #[test]
    fn slab_gib_resolution_precedence_and_default() {
        // default stays 32 when nothing overrides it
        assert_eq!(resolve_slab_gb_with(None, None, None, None), 32);
        // CLI --slab-gib beats everything
        assert_eq!(
            resolve_slab_gb_with(Some(48), Some(40), Some("44".into()), Some("36".into())),
            48
        );
        // CLI --slab-gb beats env
        assert_eq!(
            resolve_slab_gb_with(None, Some(44), Some("48".into()), Some("36".into())),
            44
        );
        // BEAST_SLAB_GIB beats BEAST_NATIVE_SLAB_GB
        assert_eq!(
            resolve_slab_gb_with(None, None, Some("48".into()), Some("36".into())),
            48
        );
        assert_eq!(
            resolve_slab_gb_with(None, None, None, Some("36".into())),
            36
        );
        // unparseable env ignored, whitespace tolerated
        assert_eq!(
            resolve_slab_gb_with(None, None, Some("lots".into()), Some(" 44 ".into())),
            44
        );
        assert_eq!(resolve_slab_gb_with(None, None, Some("x".into()), None), 32);
        // explicit 0 disables
        assert_eq!(resolve_slab_gb_with(Some(0), None, None, None), 0);
    }

    #[test]
    fn pregate_key_filter_drops_resident_only() {
        let keys: Vec<crate::slab::SlabKey> = (0..5u64)
            .map(|i| crate::slab::SlabKey::new("shard.gguf", i * 4096, 4096))
            .collect();
        let resident: std::collections::HashSet<u64> = [0, 8192, 16384].into_iter().collect();
        let kept = filter_prefetch_keys(&keys, |k| resident.contains(&k.offset));
        assert_eq!(
            kept.iter().map(|k| k.offset).collect::<Vec<_>>(),
            vec![4096, 12288]
        );
        // all resident -> no-op (no load issued)
        assert!(filter_prefetch_keys(&keys, |_| true).is_empty());
        // none resident -> all kept, order preserved
        assert_eq!(filter_prefetch_keys(&keys, |_| false).len(), 5);
    }

    #[test]
    fn partition_expert_pairs_hit_ratios_and_order() {
        let metas = [
            ("s.gguf".to_string(), 1000u64, 4096u64),
            ("s.gguf".to_string(), 5000u64, 4096u64),
            ("s.gguf".to_string(), 9000u64, 4096u64),
        ];
        let list: Vec<(usize, usize)> = vec![(0, 0)];
        let pairs: Vec<(usize, &Vec<(usize, usize)>)> = (0..6).map(|e| (e, &list)).collect();
        // 0% resident: all misses, ascending gate offset.
        let (hits, misses) = partition_expert_pairs(&pairs, &metas, |_| false);
        assert!(hits.is_empty());
        assert_eq!(misses.len(), 6);
        let offsets: Vec<u64> = misses.iter().map(|(_, _, ks)| ks[0].offset).collect();
        assert!(offsets.windows(2).all(|w| w[0] < w[1]));
        // 100% resident: all hits, no misses.
        let (hits, misses) = partition_expert_pairs(&pairs, &metas, |_| true);
        assert_eq!(hits.len(), 6);
        assert!(misses.is_empty());
        // 50%: all 3 tensors of even experts resident, odd experts miss.
        let resident: std::collections::HashSet<u64> = (0..6)
            .step_by(2)
            .flat_map(|e| [1000, 5000, 9000].map(move |base| base + e as u64 * 4096))
            .collect();
        let (hits, misses) =
            partition_expert_pairs(&pairs, &metas, |k| resident.contains(&k.offset));
        assert_eq!(hits.len(), 3);
        assert_eq!(misses.len(), 3);
        // expert_all_resident requires every key.
        let keys = keys_for_experts(&metas, &[0]);
        assert!(!expert_all_resident(&keys, |k| k.offset == 1000));
        assert!(expert_all_resident(&keys, |_| true));
    }

    #[test]
    fn keys_for_experts_gate_up_down_order() {
        let metas = [
            ("s.gguf".to_string(), 1000u64, 4096u64),
            ("s.gguf".to_string(), 5000u64, 4096u64),
            ("s.gguf".to_string(), 9000u64, 4096u64),
        ];
        let keys = keys_for_experts(&metas, &[1, 3]);
        assert_eq!(keys.len(), 6);
        assert_eq!(keys[0].offset, 1000 + 4096);
        assert_eq!(keys[1].offset, 5000 + 4096);
        assert_eq!(keys[2].offset, 9000 + 4096);
        assert_eq!(keys[3].offset, 1000 + 3 * 4096);
        assert!(keys.iter().all(|k| k.len == 4096 && k.shard == "s.gguf"));
    }

    // ------------------------------------------------------------- helpers

    fn model_dir() -> PathBuf {
        if let Ok(dir) = std::env::var("BEAST_NATIVE_MODEL_DIR") {
            return PathBuf::from(dir);
        }
        PathBuf::from(r"C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS")
    }

    fn table_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/native/deepseek41-tensors.json")
    }

    /// Real-model smoke test of the lazy weight-access path (pre-existing).
    #[test]
    fn engine_weight_access_smoke() {
        let dir = model_dir();
        if !dir.exists() {
            eprintln!("SKIP: model dir absent {}", dir.display());
            return;
        }
        let tp = table_path();
        if !tp.exists() {
            eprintln!("SKIP: tensor table absent {}", tp.display());
            return;
        }
        let mut eng = Engine::load(&dir, &tp, false).expect("engine load");

        // hparams sanity (Gate-0 audited values)
        assert_eq!(eng.model.hparams.n_layer, 40, "n_layer");
        assert_eq!(eng.model.hparams.n_embd, 5120, "n_embd");

        // a dense F32 norm tensor: dequant is an identity copy; length == shape
        let norm_name = eng
            .model
            .table
            .tensors
            .iter()
            .find(|t| t.name.contains("attn_norm") && t.ty_str == "0")
            .map(|t| t.name.clone())
            .expect("an F32 attn_norm tensor");
        let (qt, vals, shape) = eng.dequant_f32(&norm_name).expect("dequant norm");
        assert_eq!(qt, QuantType::F32);
        let n_elems: usize = shape.iter().map(|&d| d as usize).product();
        assert_eq!(vals.len(), n_elems, "dequant length");
        assert!(vals.iter().all(|v| v.is_finite()), "norm values finite");

        // a Q8_0 attention weight: dequant length == shape product, finite
        let q8_name = eng
            .model
            .table
            .tensors
            .iter()
            .find(|t| t.name.contains("attn_q_a") && t.ty_str == "8")
            .map(|t| t.name.clone())
            .expect("a Q8_0 attn_q_a tensor");
        let (qt2, vals2, shape2) = eng.dequant_f32(&q8_name).expect("dequant q8_0");
        assert_eq!(qt2, QuantType::Q8_0);
        let n2: usize = shape2.iter().map(|&d| d as usize).product();
        assert_eq!(vals2.len(), n2, "q8_0 dequant length");
        assert!(vals2.iter().all(|v| v.is_finite()), "q8_0 values finite");

        // matmul_2d on the Q8_0 weight with a synthetic activation: finite out
        if shape2.len() == 2 {
            let n_rows = shape2[0] as usize;
            let n_cols = shape2[1] as usize;
            let x = vec![0.01f32; n_cols];
            let mut y = vec![0f32; n_rows];
            eng.matmul_2d(&q8_name, &x, &mut y).expect("matmul_2d");
            assert!(y.iter().all(|v| v.is_finite()), "matmul output finite");
        }
    }

    // ------------------------------------------------- mock weight source

    /// Synthetic mock geometry (small but block-aligned for every quant used):
    /// n_embd=256 (Q8_0: 8 blocks/row; Q6_K would need 256 — the mock uses
    /// Q8_0 for the output head instead, the engine path is quant-generic),
    /// HC=4, n_layer=2, PLE=[1], n_vocab=64, n_expert=8, n_expert_used=2,
    /// n_ff=32, nt=3.
    const M_N_EMBD: usize = 256;
    const M_NT: usize = 3;
    const M_N_VOCAB: usize = 64;
    const M_N_EXPERT: usize = 8;
    const M_N_USED: usize = 2;
    const M_N_FF: usize = 32;
    const M_HC_DIM: usize = hc::HC_MULT * M_N_EMBD;

    fn mock_hp(ple_layers: Vec<u32>) -> Deepseek41Hparams {
        Deepseek41Hparams {
            n_layer: 2,
            n_embd: M_N_EMBD,
            n_embd_out: M_HC_DIM,
            ple_head_dim: 1,
            n_vocab: M_N_VOCAB,
            n_head: 1,
            n_head_kv: 1,
            n_embd_head: 512,
            n_rot: 64,
            q_lora_rank: 0,
            o_groups: 1,
            o_lora_rank: 0,
            n_swa: 128,
            norm_rms_eps: 1e-20,
            context_length: 4096,
            compress_ratios: vec![0; 2],
            compress_rope_freq_base: 160000.0,
            kv_source_layers: vec![],
            indexer_source_layers: vec![],
            indexer_top_k: 512,
            indexer_n_head: 32,
            indexer_head_size: 128,
            indexer_cand_src: -1,
            indexer_cand_topk_blocks: 2048,
            indexer_cand_block_size: 8,
            rope_freq_base: 10000.0,
            rope_scaling_factor: 16.0,
            rope_orig_ctx: 65536,
            rope_beta_fast: 32.0,
            rope_beta_slow: 1.0,
            hc_mult: hc::HC_MULT,
            hc_eps: 1e-6,
            hc_sinkhorn_iters: 20,
            n_expert: M_N_EXPERT,
            n_expert_used: M_N_USED,
            n_expert_shared: 1,
            n_ff_exp: M_N_FF,
            expert_weights_norm: true,
            expert_weights_scale: 1.5,
            expert_gating_func: 0,
            ple_layers,
            ple_ngram_size: 4,
            ple_heads_per_ngram: 8,
            ple_head_offsets: vec![],
            ple_head_vocab_sizes: vec![],
            ple_layer_multipliers: vec![],
            engram_pad_id: 0,
            engram_token_map: vec![],
            swiglu_clamp_exp: vec![10.0; 2],
            swiglu_clamp_shexp: vec![10.0; 2],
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

    /// One valid Q8_0 block: d = f32 (via the golden-tested fp16 converter),
    /// qs = the given i8s. Keeps every dequant value finite.
    fn q8_block(d: f32, qs: &[i8]) -> Vec<u8> {
        assert_eq!(qs.len(), 32);
        let mut v = f32_to_fp16(d).to_le_bytes().to_vec();
        v.extend(qs.iter().map(|&q| q as u8));
        v
    }

    /// A Q8_0 tensor of `n_rows` rows × `n_cols` cols (n_cols % 32 == 0):
    /// deterministic finite values d=0.05, qs cycling over [-4, 4].
    fn mock_q8(n_rows: usize, n_cols: usize) -> Vec<u8> {
        assert_eq!(n_cols % 32, 0);
        let mut out = Vec::with_capacity(n_rows * n_cols / 32 * 34);
        let mut i = 0usize;
        for _ in 0..n_rows {
            for _ in 0..n_cols / 32 {
                let qs: Vec<i8> = (0..32).map(|j| ((i + j) % 9) as i8 - 4).collect();
                out.extend(q8_block(0.05, &qs));
                i = i.wrapping_add(32);
            }
        }
        out
    }

    fn f32_le(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    /// Deterministic small-magnitude F32 tensor.
    fn mock_f32(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed as usize * 11) % 19) as f32 - 9.0) * 0.01)
            .collect()
    }

    struct MockW {
        hp: Deepseek41Hparams,
        /// name → (quant type, raw bytes, n_elems for read_f32)
        tensors: HashMap<String, (QuantType, Vec<u8>, usize)>,
    }

    impl MockW {
        fn new(ple_layers: Vec<u32>) -> Self {
            let hp = mock_hp(ple_layers);
            let mut t: HashMap<String, (QuantType, Vec<u8>, usize)> = HashMap::new();
            type Tensors = HashMap<String, (QuantType, Vec<u8>, usize)>;
            let put_q8 = |t: &mut Tensors, name: &str, rows: usize, cols: usize| {
                let bytes = mock_q8(rows, cols);
                t.insert(name.to_string(), (QuantType::Q8_0, bytes, rows * cols));
            };
            let put_f32 = |t: &mut Tensors, name: &str, n: usize, seed: u32| {
                let vals = mock_f32(n, seed);
                t.insert(name.to_string(), (QuantType::F32, f32_le(&vals), n));
            };
            // embedding + output head + norms (Q8_0 for both — the engine path
            // is quant-generic; the real model's output is Q6_K)
            put_q8(&mut t, "token_embd.weight", M_N_VOCAB, M_N_EMBD);
            put_q8(&mut t, "output.weight", M_N_VOCAB, M_N_EMBD);
            put_f32(&mut t, "output_norm.weight", M_N_EMBD, 3);
            for il in 0..hp.n_layer {
                put_f32(
                    &mut t,
                    &lw(il, "attn_norm.weight"),
                    M_N_EMBD,
                    10 + il as u32,
                );
                put_f32(&mut t, &lw(il, "ffn_norm.weight"), M_N_EMBD, 20 + il as u32);
                for role in ["attn", "ffn"] {
                    put_f32(
                        &mut t,
                        &lw(il, &format!("hc_{role}_fn.weight")),
                        hc::HC_MIX_DIM * M_HC_DIM,
                        30,
                    );
                    put_f32(&mut t, &lw(il, &format!("hc_{role}_scale.weight")), 3, 31);
                    put_f32(
                        &mut t,
                        &lw(il, &format!("hc_{role}_base.weight")),
                        hc::HC_MIX_DIM,
                        32,
                    );
                }
                put_f32(
                    &mut t,
                    &lw(il, "ffn_gate_inp.weight"),
                    M_N_EXPERT * M_N_EMBD,
                    40 + il as u32,
                );
                put_f32(&mut t, &lw(il, "exp_probs_b.bias"), M_N_EXPERT, 41);
                // [n_embd, n_ff, n_experts] → expert-major bytes: n_experts slabs
                // of [n_ff rows × n_embd cols] (moe::expert_matrix geometry)
                put_q8(
                    &mut t,
                    &lw(il, "ffn_gate_exps.weight"),
                    M_N_EXPERT * M_N_FF,
                    M_N_EMBD,
                );
                put_q8(
                    &mut t,
                    &lw(il, "ffn_up_exps.weight"),
                    M_N_EXPERT * M_N_FF,
                    M_N_EMBD,
                );
                put_q8(
                    &mut t,
                    &lw(il, "ffn_down_exps.weight"),
                    M_N_EXPERT * M_N_EMBD,
                    M_N_FF,
                );
                put_q8(&mut t, &lw(il, "ffn_gate_shexp.weight"), M_N_FF, M_N_EMBD);
                put_q8(&mut t, &lw(il, "ffn_up_shexp.weight"), M_N_FF, M_N_EMBD);
                put_q8(&mut t, &lw(il, "ffn_down_shexp.weight"), M_N_EMBD, M_N_FF);
            }
            Self { hp, tensors: t }
        }
    }

    impl WeightSource for MockW {
        fn hparams(&self) -> &Deepseek41Hparams {
            &self.hp
        }
        fn quant_of(&self, name: &str) -> Result<QuantType, EngineError> {
            self.tensors
                .get(name)
                .map(|(q, _, _)| *q)
                .ok_or_else(|| EngineError::Shape(format!("mock: no tensor {name:?}")))
        }
        fn read_bytes(&mut self, name: &str) -> Result<Vec<u8>, EngineError> {
            self.tensors
                .get(name)
                .map(|(_, b, _)| b.clone())
                .ok_or_else(|| EngineError::Shape(format!("mock: no tensor {name:?}")))
        }
        fn tensor_meta(&self, name: &str) -> Result<(String, u64, u64), EngineError> {
            self.tensors
                .get(name)
                .map(|(_, b, _)| ("mock.gguf".to_string(), 0, b.len() as u64))
                .ok_or_else(|| EngineError::Shape(format!("mock: no tensor {name:?}")))
        }
        fn read_f32(&mut self, name: &str) -> Result<Vec<f32>, EngineError> {
            let (q, b, n) = self
                .tensors
                .get(name)
                .cloned()
                .ok_or_else(|| EngineError::Shape(format!("mock: no tensor {name:?}")))?;
            let mut out = vec![0.0f32; n];
            dequantize_row(q, &b, &mut out)?;
            Ok(out)
        }
        fn read_expert(
            &mut self,
            name: &str,
            expert: usize,
            n_experts: usize,
        ) -> Result<Vec<u8>, EngineError> {
            let (_, b, _) = self
                .tensors
                .get(name)
                .cloned()
                .ok_or_else(|| EngineError::Shape(format!("mock: no tensor {name:?}")))?;
            if n_experts == 0 || b.is_empty() || b.len() % n_experts != 0 {
                return Err(EngineError::Shape(format!(
                    "mock: read_expert {name}: bad geometry (len {} / n_experts {n_experts})",
                    b.len()
                )));
            }
            let stride = b.len() / n_experts;
            let start = expert * stride;
            if start + stride > b.len() {
                return Err(EngineError::Shape(format!(
                    "mock: read_expert {name}: expert {expert} slab OOB"
                )));
            }
            Ok(b[start..start + stride].to_vec())
        }
    }

    /// Stub sublayers: identity attention/engram + a call log (order test).
    struct MockBackend {
        log: Vec<String>,
        /// (il, attention input) per attention call — for the hc-pre wiring test
        captured: Vec<(usize, Vec<f32>)>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                log: Vec::new(),
                captured: Vec::new(),
            }
        }
    }

    impl SublayerBackend for MockBackend {
        fn begin_forward(&mut self, _tokens: &[u32], _pos: &[i64]) -> Result<(), EngineError> {
            self.log.push("begin".into());
            Ok(())
        }
        fn engram_inject(
            &mut self,
            _w: &mut dyn WeightSource,
            il: usize,
            inp: &[f32],
            _tokens: &[u32],
            _pos: &[i64],
        ) -> Result<Vec<f32>, EngineError> {
            self.log.push(format!("engram:{il}"));
            Ok(inp.to_vec()) // identity stub
        }
        fn attention41(
            &mut self,
            _w: &mut dyn WeightSource,
            il: usize,
            cur: &[f32],
            _tokens: &[u32],
            _pos: &[i64],
        ) -> Result<Vec<f32>, EngineError> {
            self.log.push(format!("attn:{il}"));
            self.captured.push((il, cur.to_vec()));
            Ok(cur.to_vec()) // identity stub
        }
    }

    fn mock_tokens() -> Vec<u32> {
        vec![7, 23, 51]
    }

    // ------------------------------------------- orchestration: layer order

    #[test]
    fn forward_calls_sublayers_in_oracle_order() {
        // PLE layers [0, 1]: expect begin → engram:0 → attn:0 → engram:1 → attn:1
        // (deepseek41.cpp:1141-1145 engram BEFORE the attn mixes/hc_pre/norm/
        // attention of the same layer; layers ascend)
        let mut w = MockW::new(vec![0, 1]);
        let mut b = MockBackend::new();
        let logits = run_forward(&mut w, &mock_tokens(), &mut b).expect("mock forward");
        assert_eq!(
            b.log,
            vec!["begin", "engram:0", "attn:0", "engram:1", "attn:1"]
        );
        assert_eq!(logits.len(), M_N_VOCAB, "output head shape [n_vocab]");
        assert!(logits.iter().all(|v| v.is_finite()), "logits finite");
    }

    #[test]
    fn forward_skips_engram_on_non_ple_layers() {
        // PLE = [1] only: layer 0 gets NO engram call (engram_index == -1)
        let mut w = MockW::new(vec![1]);
        let mut b = MockBackend::new();
        run_forward(&mut w, &mock_tokens(), &mut b).expect("mock forward");
        assert_eq!(b.log, vec!["begin", "attn:0", "engram:1", "attn:1"]);
    }

    #[test]
    fn unwired_backend_fails_loud() {
        let mut w = MockW::new(vec![]);
        let mut b = UnwiredBackend;
        let err = run_forward(&mut w, &mock_tokens(), &mut b).unwrap_err();
        assert!(matches!(err, EngineError::NotWired(_)), "{err:?}");
    }

    // ------------------------------------- hc-pre wiring (layer-0 copy-0)

    #[test]
    fn layer0_attention_input_is_normed_stream0() {
        // deepseek41.cpp:1165: at layer 0 (pre_prev == None) the attention
        // input is the IDENTITY pre-mix — HC stream 0 — then attn_norm.
        // With identity stubs the captured layer-0 input must equal
        // mul_weight(attn_norm, rms_norm(emb_col)) per token, computed
        // independently here from the mock weights.
        let mut w = MockW::new(vec![]);
        let mut b = MockBackend::new();
        let tokens = mock_tokens();
        run_forward(&mut w, &tokens, &mut b).expect("mock forward");

        let hp = w.hp.clone();
        // emb columns (dequant the mock Q8_0 token_embd directly)
        let emb_bytes = w.tensors["token_embd.weight"].1.clone();
        let row_bytes = M_N_EMBD / 32 * 34;
        let aw_vals: Vec<f32> = {
            let (q, by, n) = w.tensors["blk.0.attn_norm.weight"].clone();
            let mut v = vec![0.0f32; n];
            dequantize_row(q, &by, &mut v).unwrap();
            v
        };
        let (il0, captured) = &b.captured[0];
        assert_eq!(*il0, 0);
        assert_eq!(captured.len(), M_N_EMBD * M_NT);
        let mut col = vec![0.0f32; M_N_EMBD];
        let mut normed = vec![0.0f32; M_N_EMBD];
        for (t, &tok) in tokens.iter().enumerate() {
            let s = tok as usize * row_bytes;
            dequantize_row(QuantType::Q8_0, &emb_bytes[s..s + row_bytes], &mut col).unwrap();
            rms_norm_row(&col, hp.norm_rms_eps, &mut normed);
            for e in 0..M_N_EMBD {
                let expect = aw_vals[e] * normed[e];
                let got = captured[e + t * M_N_EMBD];
                assert!(
                    (got - expect).abs() <= 1e-6 * expect.abs().max(1.0),
                    "t {t} e {e}: {got} vs {expect}"
                );
            }
        }
    }

    // ------------------------------------------------ moe + shared (D5)

    #[test]
    fn layer_ffn_matches_moe_ffn_token_exactly() {
        // The expert-major orchestration (route → group → per-expert compute →
        // SLOT-order aggregation → + shared) must be numerically IDENTICAL to
        // moe::moe_ffn_token on the same weights (the module's documented
        // decode-path reference). Bit-exact: same ops, same order.
        let mut w = MockW::new(vec![]);
        let hp = w.hp.clone();
        let xs: Vec<f32> = (0..M_N_EMBD * M_NT)
            .map(|i| ((i * 13) % 23) as f32 * 0.02 - 0.2)
            .collect();
        let out = layer_ffn(&mut w, 0, &hp, &xs, &TraceDumps { dir: None }).expect("layer_ffn");
        assert_eq!(out.len(), M_N_EMBD * M_NT);

        let cfg = moe_cfg(&hp, 0).unwrap();
        let router_bias = w.read_f32("blk.0.exp_probs_b.bias").unwrap();
        let mw = MoeWeights {
            router_w: &w.tensors["blk.0.ffn_gate_inp.weight"].1,
            router_bias: &router_bias,
            gate_exp_type: QuantType::Q8_0,
            gate_exps: &w.tensors["blk.0.ffn_gate_exps.weight"].1,
            up_exp_type: QuantType::Q8_0,
            up_exps: &w.tensors["blk.0.ffn_up_exps.weight"].1,
            down_exp_type: QuantType::Q8_0,
            down_exps: &w.tensors["blk.0.ffn_down_exps.weight"].1,
            gate_shexp_type: QuantType::Q8_0,
            gate_shexp: &w.tensors["blk.0.ffn_gate_shexp.weight"].1,
            up_shexp_type: QuantType::Q8_0,
            up_shexp: &w.tensors["blk.0.ffn_up_shexp.weight"].1,
            down_shexp_type: QuantType::Q8_0,
            down_shexp: &w.tensors["blk.0.ffn_down_shexp.weight"].1,
        };
        for t in 0..M_NT {
            let x = &xs[t * M_N_EMBD..(t + 1) * M_N_EMBD];
            let expect = moe::moe_ffn_token(x, &mw, &cfg).expect("moe_ffn_token");
            for e in 0..M_N_EMBD {
                assert_eq!(
                    out[e + t * M_N_EMBD],
                    expect[e],
                    "token {t} elem {e}: expert-major must equal the per-token reference"
                );
            }
        }
    }

    // ------------------------------------------------------- greedy decode

    #[test]
    fn greedy_argmax_first_max_wins_strict_gt() {
        // llama-sampler.cpp:1054-1061: strict `>`, first max wins
        assert_eq!(greedy_argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(greedy_argmax(&[0.0; 5]), 0);
        assert_eq!(greedy_argmax(&[-1.0, -2.0]), 0);
        assert_eq!(greedy_argmax(&[f32::NEG_INFINITY, 1.0]), 1);
        // NaN semantics = the C++ `>` loop: comparison false everywhere.
        // NaN at 0 freezes 0; a NaN elsewhere never wins; -0.0 vs 0.0: first.
        assert_eq!(greedy_argmax(&[f32::NAN, 0.5, f32::NAN]), 0);
        assert_eq!(greedy_argmax(&[0.5, f32::NAN, 0.4]), 0);
        assert_eq!(greedy_argmax(&[-0.0, 0.0]), 0);
    }

    #[test]
    fn eog_bias_bans_eog_tokens() {
        // common/common.cpp:1826-1839: -inf on ALL EOG ids
        let mut logits = vec![1.0, 2.0, 3.0, 0.5];
        apply_eog_bias(&mut logits, |i| i == 2);
        assert_eq!(logits[2], f32::NEG_INFINITY);
        assert_eq!(greedy_argmax(&logits), 1); // EOG (id 2) can no longer win
                                               // all-EOG: argmax stays at 0 (first; everything -inf, strict > never fires)
        let mut all = vec![5.0, 5.0];
        apply_eog_bias(&mut all, |_| true);
        assert_eq!(greedy_argmax(&all), 0);
    }

    // --------------------------------------------------------- diag schema

    fn sample_logits() -> Vec<f32> {
        // deterministic, distinct values; max at id 9
        let mut v: Vec<f32> = (0..M_N_VOCAB)
            .map(|i| (i as f32) * 0.01 + ((i * 7) % 5) as f32 * 0.001)
            .collect();
        v[9] = 100.0;
        v
    }

    #[test]
    fn diag_topk_order_and_window_quirk() {
        let logits = sample_logits();
        let tk = diag_topk(&logits, 20);
        assert_eq!(tk.len(), 20);
        assert_eq!(tk[0].id, 9); // the max
                                 // strictly non-increasing scores
        for wdw in tk.windows(2) {
            assert!(wdw[0].score >= wdw[1].score);
        }
        // oracle candidate-window quirk (llama-beast-telemetry.cpp:285-287):
        // only the first k*8 = 160 ids are candidates. With a 300-wide vocab
        // the global max OUTSIDE the window must NOT appear.
        let mut wide = vec![-1.0f32; 300];
        wide[250] = 1e6; // outside the 160-id window
        wide[3] = 2.0;
        let tk2 = diag_topk(&wide, 20);
        assert!(tk2.iter().all(|e| (e.id as usize) < 160));
        assert_eq!(tk2[0].id, 3);
    }

    #[test]
    fn diag_eos_rank_in_and_outside_topk() {
        let mut logits = sample_logits();
        // EOS = id 9 (the max) → rank 0
        let d = diag_from_logits("TEST", &[1, 2, 3], &logits, 9, 20);
        assert_eq!(d.eos_rank, 0);
        assert!((d.eos_score - 100.0).abs() < 1e-9);
        // EOS outside top-k → rank -2, score = full-logit value (:297-303)
        logits[9] = 0.01; // demote; id 3-ish region wins
        let d2 = diag_from_logits("TEST", &[1, 2, 3], &logits, 9, 20);
        assert_eq!(d2.eos_rank, -2);
        assert!((d2.eos_score - 0.01).abs() < 1e-9);
        // out-of-range EOS → score 0.0 default (:293)
        let d3 = diag_from_logits("TEST", &[1], &logits, 9999, 20);
        assert_eq!(d3.eos_rank, -2);
        assert_eq!(d3.eos_score, 0.0);
    }

    #[test]
    fn diag_nan_inf_flags() {
        let mut logits = sample_logits();
        logits[4] = f32::NAN;
        let d = diag_from_logits("T", &[1], &logits, 5, 20);
        assert!(d.has_nan && !d.has_inf);
        let mut logits2 = sample_logits();
        logits2[4] = f32::INFINITY;
        let d2 = diag_from_logits("T", &[1], &logits2, 5, 20);
        assert!(!d2.has_nan && d2.has_inf);
    }

    #[test]
    fn diag_json_matches_diag_bench_schema() {
        // field-for-field against the frozen gate0 capture (the artifact
        // `beast-check oracle` consumes). Skipped if the artifact is absent.
        let logits = sample_logits();
        let mine = diag_from_logits("NATIVE-TEST", &[1, 2, 3], &logits, 5, DIAG_TOPK_K)
            .with_greedy(vec![9, 8]);
        let v = mine.to_json();

        let bench = table_path().join("../../artifacts/native/gate0/diag-bench.json");
        if bench.exists() {
            let text = std::fs::read_to_string(&bench).expect("read diag-bench.json");
            let bv: serde_json::Value = serde_json::from_str(&text).expect("parse");
            let keys_ref: Vec<&str> = bv.as_object().unwrap().keys().map(|s| s.as_str()).collect();
            let keys_got: Vec<&str> = v.as_object().unwrap().keys().map(|s| s.as_str()).collect();
            assert_eq!(
                keys_ref, keys_got,
                "diag JSON key set/order must match diag-bench.json"
            );
            // topk entry shape
            let t0 = bv["topk"][0].as_object().unwrap();
            let mut tkeys: Vec<&str> = t0.keys().map(|s| s.as_str()).collect();
            tkeys.sort();
            assert_eq!(tkeys, vec!["id", "score"]);
            assert!(bv["input_tokens"].as_array().unwrap().len() == 2048);
            assert!(bv["eos_rank"].is_i64() && bv["eos_score"].is_f64());
            assert!(bv["has_nan"].is_boolean() && bv["has_inf"].is_boolean());
            assert!(bv["greedy"].is_array());
        } else {
            eprintln!("SKIP: diag-bench.json absent");
        }

        // my capture: exact types
        assert_eq!(v["schema"], serde_json::json!(1));
        assert_eq!(v["kind"], serde_json::json!("diag"));
        assert_eq!(v["node"], serde_json::json!("NATIVE-TEST"));
        assert_eq!(v["input_tokens"], serde_json::json!([1, 2, 3]));
        assert_eq!(v["topk"][0]["id"], serde_json::json!(9));
        assert!(v["topk"][0]["score"].is_f64());
        assert_eq!(v["topk"].as_array().unwrap().len(), 20);
        assert!(v["eos_rank"].is_i64());
        assert!(v["eos_score"].is_f64());
        assert!(v["has_nan"].is_boolean());
        assert!(v["has_inf"].is_boolean());
        assert_eq!(v["greedy"], serde_json::json!([9, 8]));
    }

    // ------------------------------------------------------- shape guards

    #[test]
    fn forward_rejects_empty_tokens() {
        let mut w = MockW::new(vec![]);
        let mut b = MockBackend::new();
        let err = run_forward(&mut w, &[], &mut b).unwrap_err();
        assert!(matches!(err, EngineError::Shape(_)), "{err:?}");
    }

    #[test]
    fn forward_rejects_bad_attention_len() {
        struct BadAttn;
        impl SublayerBackend for BadAttn {
            fn engram_inject(
                &mut self,
                _w: &mut dyn WeightSource,
                _il: usize,
                inp: &[f32],
                _t: &[u32],
                _p: &[i64],
            ) -> Result<Vec<f32>, EngineError> {
                Ok(inp.to_vec())
            }
            fn attention41(
                &mut self,
                _w: &mut dyn WeightSource,
                _il: usize,
                _cur: &[f32],
                _t: &[u32],
                _p: &[i64],
            ) -> Result<Vec<f32>, EngineError> {
                Ok(vec![0.0; 3]) // wrong length
            }
        }
        let mut w = MockW::new(vec![]);
        let err = run_forward(&mut w, &mock_tokens(), &mut BadAttn).unwrap_err();
        assert!(matches!(err, EngineError::Shape(_)), "{err:?}");
    }

    // ------------------------------------------------------------------
    // N2-1 Step 2: hermetic Direct I/O expert-batch reads. Fake "shard"
    // temp file + synthetic tensor table (no model): read_experts_batch
    // must return byte-identical slabs to the sequential read_expert loop
    // at UNALIGNED slab offsets (the real model's ffn_*_exps offsets are
    // all unaligned; residue 160 mirrors blk.0's real 2879757472 % 4096),
    // and the Direct I/O path itself must be byte-identical to buffered
    // pread where the native lib is available.
    // ------------------------------------------------------------------
    const IO_TEST_NAME: &str = "blk.0.ffn_gate_exps.weight";
    const IO_TEST_OFF: u64 = 4096 + 160; // UNALIGNED tensor offset
    const IO_TEST_NBYTES: u64 = 64 * 32 * 8; // 16384 B
    const IO_TEST_N_EXPERTS: u64 = 8;
    const IO_TEST_STRIDE: u64 = IO_TEST_NBYTES / IO_TEST_N_EXPERTS; // 2048 B

    /// (engine over a fake shard, temp dir, shard path). The fake file:
    /// [pad][16 KiB deterministic tensor at IO_TEST_OFF][pad].
    fn fake_shard_engine() -> (Engine, PathBuf, PathBuf) {
        let mut dir = std::env::temp_dir();
        dir.push(format!(
            "beast_native_io_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let shard_path = dir.join("fake-00001.gguf");
        let mut data = vec![0u8; (IO_TEST_OFF + IO_TEST_NBYTES + 4096) as usize];
        let mut s = 0x9E37_79B9_7F4A_u64;
        for b in data[IO_TEST_OFF as usize..(IO_TEST_OFF + IO_TEST_NBYTES) as usize].iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&shard_path).unwrap();
            f.write_all(&data).unwrap();
            f.flush().unwrap();
            // Direct I/O reads see ON-DISK state: flush before any batched
            // read below touches the file.
            f.sync_all().unwrap();
        }
        let table = crate::loader::TensorTable {
            shards: vec!["fake-00001.gguf".to_string()],
            n_tensors: 1,
            total_tensor_bytes: IO_TEST_NBYTES,
            tensors: vec![TensorInfo {
                name: IO_TEST_NAME.to_string(),
                // IQ1_S type index (valid; read_expert never dequantizes)
                ty_str: "19".to_string(),
                shape: vec![64, 32, IO_TEST_N_EXPERTS],
                nbytes: IO_TEST_NBYTES,
                shard: "fake-00001.gguf".to_string(),
                offset: IO_TEST_OFF,
            }],
        };
        let engine = Engine {
            model: Model::for_test(dir.clone(), table, mock_hp(vec![])),
            model_dir: dir.clone(),
            gpu: None,
            slab: None,
            f32_cache: std::collections::HashMap::new(),
        };
        (engine, dir, shard_path)
    }

    #[test]
    fn read_experts_batch_matches_sequential_byte_exact() {
        let (mut eng, dir, _shard) = fake_shard_engine();
        let n_experts = IO_TEST_N_EXPERTS as usize;
        // ground truth: the sequential read_expert loop (buffered pread)
        let experts = [0usize, 1, 3, 5, 7];
        let mut seq: Vec<Vec<u8>> = Vec::new();
        for &e in &experts {
            seq.push(eng.read_expert(IO_TEST_NAME, e, n_experts).unwrap());
        }
        // batched via the trait (Engine override — Direct path when the lib
        // is available, sequential fallback otherwise; the CONTRACT is
        // byte-identity either way)
        let mut batched: Vec<Vec<u8>> = vec![Vec::new(); experts.len()];
        eng.read_experts_batch(IO_TEST_NAME, &experts, n_experts, &mut batched)
            .unwrap();
        for i in 0..experts.len() {
            assert_eq!(batched[i].len(), IO_TEST_STRIDE as usize);
            assert_eq!(batched[i], seq[i], "expert {} slab mismatch", experts[i]);
        }
        // all experts (windowing: 8 jobs), empty batch, single expert
        let all: Vec<usize> = (0..n_experts).collect();
        let mut b2: Vec<Vec<u8>> = vec![Vec::new(); all.len()];
        eng.read_experts_batch(IO_TEST_NAME, &all, n_experts, &mut b2)
            .unwrap();
        for (i, &e) in all.iter().enumerate() {
            assert_eq!(b2[i], eng.read_expert(IO_TEST_NAME, e, n_experts).unwrap());
        }
        let mut b3: Vec<Vec<u8>> = vec![];
        eng.read_experts_batch(IO_TEST_NAME, &[], n_experts, &mut b3)
            .unwrap();
        assert!(b3.is_empty());
        let mut b4: Vec<Vec<u8>> = vec![Vec::new()];
        eng.read_experts_batch(IO_TEST_NAME, &[4], n_experts, &mut b4)
            .unwrap();
        assert_eq!(b4[0], eng.read_expert(IO_TEST_NAME, 4, n_experts).unwrap());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(windows)]
    #[test]
    fn direct_io_slabs_match_pread_byte_exact() {
        if !beast_ffi::available() {
            return; // honest degradation: nothing to compare
        }
        let (mut eng, dir, shard_path) = fake_shard_engine();
        let n_experts = IO_TEST_N_EXPERTS as usize;
        // ground truth: sequential BUFFERED pread via the engine
        let mut seq: Vec<Vec<u8>> = Vec::new();
        for e in 0..n_experts {
            seq.push(eng.read_expert(IO_TEST_NAME, e, n_experts).unwrap());
        }
        // Direct I/O batch at the same UNALIGNED offsets
        let mut dio = beast_ffi::DirectIoFile::open(&shard_path, 8).unwrap();
        let jobs: Vec<(u64, u64)> = (0..IO_TEST_N_EXPERTS)
            .map(|e| (IO_TEST_OFF + e * IO_TEST_STRIDE, IO_TEST_STRIDE))
            .collect();
        let mut bufs: Vec<Vec<u8>> = (0..n_experts)
            .map(|_| vec![0u8; IO_TEST_STRIDE as usize])
            .collect();
        dio.read_batch(&jobs, &mut bufs).unwrap();
        for e in 0..n_experts {
            assert_eq!(bufs[e], seq[e], "Direct slab {e} != pread slab");
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
