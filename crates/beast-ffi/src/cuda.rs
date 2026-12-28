//! N2-2 Step 1: safe wrapper around `native/cuda-sm75/bn_cuda.cu` — the RTX
//! 2070 `sm_75` dense quant-GEMV kernel pack (ADR-0003 §2: this crate is the
//! ONLY unsafe boundary). Public API has NO raw pointers; buffers are
//! caller-owned slices.
//!
//! Degradation is honest: when the CUDA lib was not built (non-Windows target,
//! no pinned CUDA v13.5, or no vcvars host compiler), `have_device()` returns
//! false and `gemv` returns `Unsupported` — the engine keeps its scalar
//! `quant/matmul.rs` path (slow-but-correct, MacSeek principle). The runtime
//! sm_75 probe additionally gates use on a non-Turing host even when built.
//! The CUDA lib degrades INDEPENDENTLY of the io + cpu libs.
//!
//! Numerics (G1v2, ADR-0005 — N3-1 Step 2 DUAL PACK; N3-1 Step 2 owner
//! decision 2026-12-22: the fast pack FAILED the G1v2 end-to-end gate
//! (KL_sym 1.43 > 1.0, compound reorder chaos vs the frozen oracle) and its
//! greedy generation degenerated on the gate0 prompt, so the DEFAULT is
//! bit-exact again and the fast pack is an opt-in investigation/benchmark
//! mode):
//! - `BN_CUDA_MODE_EXACT` (the DEFAULT): the N2-2 Step-2 bit-exact pack —
//!   explicit `__fmul_rn`/`__fadd_rn` (no FMA contraction), exact integer
//!   decompositions, sequential f32 folds in matmul.rs order —
//!   bit-invisible vs the CPU `matmul()` path and the source of the
//!   A728EC0B... logits anchor.
//! - `BN_CUDA_MODE_FAST` (opt-in: `--fast-kernels` /
//!   BEAST_NATIVE_FAST_KERNELS): the N2-2 Step-1 dp4a+bsums pack —
//!   exact-int32 `__dp4a` block sums + a REORDERED/parallel f32 fold. NOT
//!   bit-exact vs `quant/matmul.rs`; gated by the G1v2 kernel gate
//!   (max_rel <= 1e-5 / cosine >= 0.999999 / zero NaN/Inf; measured ~1e-7).
//!   ~300 GB/s Q6_K class. NOT shippable as default until a variant passes
//!   the full G1v2 gate (kernel + end-to-end + coherence) — see the N3-1
//!   Step-2/3 records.
//!
//! Both modes share one activation-quantization pre-pass (non-FMA
//! nearest_int). Process-wide mode: see `set_bit_exact` / `bit_exact` (the
//! engine honours BEAST_NATIVE_FAST_KERNELS at attach; the parity bin from
//! its --fast-kernels flag); per-call exact variants (`gemv_exact`,
//! `DeviceTensor::gemv_exact`) exist for tests/hermetic callers.
//!
//! PER-FORMAT override (N3-1 Step-2 follow-up bisection tool, owner
//! 2026-12-22): `BEAST_NATIVE_FAST_FORMATS="Q8_0,Q6_K,Q5_K"` (comma-separated
//! format names, case-insensitive) makes the listed formats run FAST while
//! every other format stays BIT-EXACT. PRECEDENCE: when the variable is set
//! to a non-empty list it is the SOLE selector and WINS over the process-wide
//! global (so `--fast-kernels` + a list = list-only); when unset/empty the
//! global applies to all formats (unchanged --fast-kernels / n22 / test
//! behavior). See `kernel_mode_for` / `fast_formats`. Unknown tokens are
//! ignored; a stderr banner records the parsed set for run provenance.
//!
//! N2-2 Step 2: DEVICE-RESIDENT weights. `DeviceTensor` uploads a quantized
//! weight matrix to VRAM ONCE (init-time) and every `gemv` reuses it — the
//! per-token path is H2D(activations) → quant → GEMV → D2H(outputs) with
//! POOLED scratch buffers (no per-call cudaMalloc). All registry/scratch
//! state lives here (the only crate allowed raw device pointers); the engine
//! side stays `#![forbid(unsafe_code)]` and sees only safe handles.

use std::collections::HashMap;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// C ABI kernel-mode ids (bn_cuda.h `BN_CUDA_MODE_*`).
pub const MODE_FAST: i32 = 0;
pub const MODE_EXACT: i32 = 1;

/// Process-wide kernel mode (G1v2): true = the EXACT bit-exact pack (the
/// DEFAULT shipping path — anchor SHA A728EC0B...); false = the FAST
/// reorder-tolerant pack (opt-in investigation/benchmark mode via
/// `--fast-kernels` / BEAST_NATIVE_FAST_KERNELS; failed the G1v2 end-to-end
/// gate as a default on 2026-12-22 — see the module header).
static BIT_EXACT: AtomicBool = AtomicBool::new(true);

/// Select the kernel pack process-wide: true = bit-exact (default),
/// false = the fast reorder-tolerant pack (opt-in).
pub fn set_bit_exact(on: bool) {
    BIT_EXACT.store(on, Ordering::Relaxed);
}

/// True when the bit-exact pack is selected process-wide (the default).
pub fn bit_exact() -> bool {
    BIT_EXACT.load(Ordering::Relaxed)
}

/// The C ABI mode id for the current process-wide selection.
fn kernel_mode() -> i32 {
    if bit_exact() {
        MODE_EXACT
    } else {
        MODE_FAST
    }
}

/// Per-format FAST selection (N3-1 Step-2 follow-up bisection tool): the
/// parsed `BEAST_NATIVE_FAST_FORMATS` list (comma-separated format names,
/// case-insensitive; unknown tokens ignored, duplicates dropped). EMPTY when
/// the variable is unset/empty/all-whitespace => the process-wide global
/// applies to every format (unchanged behavior). Read ONCE per process
/// (OnceLock, the repo's env convention); a stderr banner records the parsed
/// set + any ignored tokens for run provenance.
static FAST_FORMATS: OnceLock<Vec<CudaFmt>> = OnceLock::new();

fn fast_formats() -> &'static [CudaFmt] {
    FAST_FORMATS
        .get_or_init(|| {
            let raw = std::env::var("BEAST_NATIVE_FAST_FORMATS").unwrap_or_default();
            let mut set: Vec<CudaFmt> = Vec::new();
            let mut ignored: Vec<String> = Vec::new();
            for tok in raw.split(',') {
                let t = tok.trim();
                if t.is_empty() {
                    continue;
                }
                let found = [
                    CudaFmt::F32,
                    CudaFmt::BF16,
                    CudaFmt::Q8_0,
                    CudaFmt::Q5_K,
                    CudaFmt::Q6_K,
                ]
                .iter()
                .find(|f| f.name().eq_ignore_ascii_case(t));
                match found {
                    Some(f) => {
                        if !set.contains(f) {
                            set.push(*f);
                        }
                    }
                    None => ignored.push(t.to_string()),
                }
            }
            if !ignored.is_empty() {
                eprintln!(
                    "cuda: BEAST_NATIVE_FAST_FORMATS: ignored unknown token(s): {}",
                    ignored.join(",")
                );
            }
            if !set.is_empty() {
                let names: Vec<&str> = set.iter().map(|f| f.name()).collect();
                eprintln!(
                    "cuda: BEAST_NATIVE_FAST_FORMATS: fast formats = [{}]; every other format stays bit-exact (the per-format list wins over the process-wide global)",
                    names.join(",")
                );
            }
            set
        })
        .as_slice()
}

/// The C ABI mode id for ONE format: the per-format list ([`fast_formats`])
/// when non-empty (listed = FAST, unlisted = EXACT — the list WINS over the
/// process-wide global), else the process-wide global selection
/// ([`kernel_mode`]). Every engine/parity GEMV dispatch goes through here;
/// the hermetic per-call exact variants stay pinned to MODE_EXACT.
fn kernel_mode_for(fmt: CudaFmt) -> i32 {
    let list = fast_formats();
    if !list.is_empty() {
        if list.contains(&fmt) {
            MODE_FAST
        } else {
            MODE_EXACT
        }
    } else {
        kernel_mode()
    }
}

/// The 5 DENSE weight formats with a CUDA kernel, keyed by their GGUF/ggml
/// type index (the authoritative indices, matching beast-native `QuantType`).
/// Routed IQ experts stay CPU-side (N2-1 Step 3 deferred) — not here.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CudaFmt {
    F32,
    Q8_0,
    Q5_K,
    Q6_K,
    BF16,
}

impl CudaFmt {
    /// GGUF/ggml type index (matches beast-native QuantType discriminants).
    pub const fn as_gguf(self) -> i32 {
        match self {
            Self::F32 => 0,
            Self::Q8_0 => 8,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::BF16 => 30,
        }
    }

    /// C ABI fmt id (bn_cuda.h `BN_CUDA_FMT_*`: 0..4).
    const fn as_c_fmt(self) -> i32 {
        match self {
            Self::F32 => 0,
            Self::Q8_0 => 1,
            Self::Q5_K => 2,
            Self::Q6_K => 3,
            Self::BF16 => 4,
        }
    }

    /// Map a GGUF/ggml type index to a CUDA format, or None if no kernel.
    pub const fn from_quant_index(i: i32) -> Option<Self> {
        match i {
            0 => Some(Self::F32),
            8 => Some(Self::Q8_0),
            13 => Some(Self::Q5_K),
            14 => Some(Self::Q6_K),
            30 => Some(Self::BF16),
            _ => None,
        }
    }

    /// Activation-quantization granularity (elements per block).
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::BF16 => 1,
            Self::Q8_0 => 32,
            Self::Q5_K | Self::Q6_K => 256,
        }
    }

    /// Bytes per quantized weight row for a given `n_in` (mirrors the C block
    /// geometry: Q8_0 34 B/32, Q5_K 176 B/256, Q6_K 210 B/256, BF16 2 B, F32 4 B).
    pub const fn row_bytes(self, n_in: usize) -> usize {
        match self {
            Self::F32 => n_in * 4,
            Self::BF16 => n_in * 2,
            Self::Q8_0 => (n_in / 32) * 34,
            Self::Q5_K => (n_in / 256) * 176,
            Self::Q6_K => (n_in / 256) * 210,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Q8_0 => "Q8_0",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::BF16 => "BF16",
        }
    }
}

/// True when the CUDA kernel lib was built AND an sm_75 (Turing) device is
/// present. False => the engine must use the scalar `quant/matmul.rs` path.
pub fn have_device() -> bool {
    imp::have_device()
}

/// M=1 dense GEMV against HOST-resident quantized weights:
/// `y[r] = dot(w_row_r, quant(x))` for r in 0..n_out.
///
/// `w`: row-major [n_out, n_in] quantized weight matrix, `n_out *
/// row_bytes(fmt, n_in)` bytes. `x`: n_in fp32 activations (rmsnorm-bounded).
/// `y`: n_out fp32 outputs (written on success). Uploads `w` to VRAM per call
/// (parity-gate / simple-caller path; the engine uses device-resident weights
/// via `DeviceTensor`). Kernel mode = the process-wide selection
/// ([`bit_exact`]: false = FAST default, true = EXACT debug). Returns
/// `Unsupported` when the CUDA lib is unavailable; `InvalidInput` on a
/// geometry mismatch (y untouched).
pub fn gemv(fmt: CudaFmt, w: &[u8], x: &[f32], y: &mut [f32]) -> io::Result<()> {
    imp::gemv(fmt, w, x, y, kernel_mode_for(fmt))
}

/// [`gemv`] pinned to the BIT-EXACT debug pack (BN_CUDA_MODE_EXACT),
/// independent of the process-wide mode — for hermetic tests + bisection
/// callers that must not race a global switch.
pub fn gemv_exact(fmt: CudaFmt, w: &[u8], x: &[f32], y: &mut [f32]) -> io::Result<()> {
    imp::gemv(fmt, w, x, y, MODE_EXACT)
}

/// ACTUAL free/total device bytes (cudaMemGetInfo). The Step-2 VRAM budget
/// queries this at init to decide `n_gpu_dense_layers` (>= 1 GiB WDDM
/// headroom reservation happens on the engine side). `Unsupported` without
/// the CUDA lib.
pub fn free_vram() -> io::Result<(u64, u64)> {
    imp::free_vram()
}

/// Cumulative CUDA-side phase counters for the device-resident GEMV path
/// (nanoseconds; byte counts). Filled by `DeviceTensor::gemv` AND the N3-1
/// Step-3 fused sub-block executor (`DenseStream`); the engine reads them
/// (env-gated) for the H2D/D2H+launch-vs-kernel split.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpuStats {
    /// GEMV launches (both paths: legacy per-call and fused sub-block items).
    pub calls: u64,
    pub h2d_ns: u64,
    pub quant_ns: u64,
    pub gemv_ns: u64,
    pub d2h_ns: u64,
    pub upload_ns: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    /// N3-1 Step 3: fused sub-blocks completed (fetches). 0 on the legacy path.
    pub blocks: u64,
    /// N3-1 Step 3: stream syncs (one per fetch/sync — the WDDM round-trips
    /// that remain after fusion; the legacy path's per-call syncs are NOT
    /// counted here, they hide inside its d2h_ns).
    pub syncs: u64,
    /// N3-1 Step 3: fused sub-block wall time (first enqueue -> fetch done).
    pub block_ns: u64,
}

const ST_CALLS: usize = 0;
const ST_H2D_NS: usize = 1;
const ST_QUANT_NS: usize = 2;
const ST_GEMV_NS: usize = 3;
const ST_D2H_NS: usize = 4;
const ST_UPLOAD_NS: usize = 5;
const ST_H2D_BYTES: usize = 6;
const ST_D2H_BYTES: usize = 7;
const ST_BLOCKS: usize = 8;
const ST_SYNCS: usize = 9;
const ST_BLOCK_NS: usize = 10;
static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// Snapshot the cumulative CUDA phase counters.
pub fn gpu_stats() -> GpuStats {
    GpuStats {
        calls: STATS[ST_CALLS].load(Ordering::Relaxed),
        h2d_ns: STATS[ST_H2D_NS].load(Ordering::Relaxed),
        quant_ns: STATS[ST_QUANT_NS].load(Ordering::Relaxed),
        gemv_ns: STATS[ST_GEMV_NS].load(Ordering::Relaxed),
        d2h_ns: STATS[ST_D2H_NS].load(Ordering::Relaxed),
        upload_ns: STATS[ST_UPLOAD_NS].load(Ordering::Relaxed),
        h2d_bytes: STATS[ST_H2D_BYTES].load(Ordering::Relaxed),
        d2h_bytes: STATS[ST_D2H_BYTES].load(Ordering::Relaxed),
        blocks: STATS[ST_BLOCKS].load(Ordering::Relaxed),
        syncs: STATS[ST_SYNCS].load(Ordering::Relaxed),
        block_ns: STATS[ST_BLOCK_NS].load(Ordering::Relaxed),
    }
}

/// Zero the counters (before a timed run).
pub fn reset_gpu_stats() {
    for c in STATS.iter() {
        c.store(0, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// Device-resident weight tensors (Step 2)
// ---------------------------------------------------------------------------

/// Registry state: device allocations + tensor views. Device pointers are
/// stored as `usize` (never a raw-pointer type) so the state is `Send + Sync`
/// by construction; they are only dereferenced inside `imp` under the lock.
#[derive(Default)]
struct RegState {
    next_id: u64,
    /// allocation id -> (device ptr as usize, bytes, refcount)
    allocs: HashMap<u64, (usize, usize, u32)>,
    /// tensor id -> view metadata
    tensors: HashMap<u64, TensorEntry>,
}

#[derive(Clone, Copy)]
struct TensorEntry {
    alloc: u64,
    /// byte offset into the allocation (row-slice views)
    off: usize,
    len: usize,
    fmt: CudaFmt,
    n_rows: usize,
    n_cols: usize,
    /// how many live `DeviceTensor` handles reference this entry
    refs: u32,
}

/// Metadata snapshot of one resident tensor (taken under the registry lock).
#[derive(Clone, Copy)]
struct TensorMeta {
    ptr: usize,
    fmt: CudaFmt,
    n_rows: usize,
    n_cols: usize,
}

static REG: OnceLock<Mutex<RegState>> = OnceLock::new();

fn reg() -> &'static Mutex<RegState> {
    REG.get_or_init(|| Mutex::new(RegState::default()))
}

/// A quantized weight matrix RESIDENT in VRAM: upload once at init, reuse for
/// every GEMV. Safe handle (registry id); refcounted at BOTH levels —
/// clones of one handle share the registry entry (refs), and row-slice views
/// share the underlying allocation (alloc refs). The allocation is freed
/// (VRAM returned) when the last handle drops (the engine's "release hook" —
/// dropping the `GpuDense` plan releases every tensor).
///
/// Without the CUDA lib, `upload` fails with `Unsupported` and a handle can
/// never exist (all methods are inert).
pub struct DeviceTensor {
    id: u64,
}

impl Clone for DeviceTensor {
    fn clone(&self) -> Self {
        imp::retain(self.id);
        DeviceTensor { id: self.id }
    }
}

impl DeviceTensor {
    /// Upload `w` (row-major [n_rows, n_cols], `n_rows * fmt.row_bytes(n_cols)`
    /// bytes) to VRAM. Validates the geometry against `fmt` first.
    pub fn upload(fmt: CudaFmt, n_rows: usize, n_cols: usize, w: &[u8]) -> io::Result<Self> {
        let rb = fmt.row_bytes(n_cols);
        let need = n_rows.checked_mul(rb).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "upload: row-byte overflow")
        })?;
        if w.len() != need {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "upload: w.len() {} != n_rows {n_rows} * row_bytes {rb} ({})",
                    w.len(),
                    fmt.name()
                ),
            ));
        }
        if n_rows == 0 || n_cols == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "upload: empty geometry",
            ));
        }
        if !n_cols.is_multiple_of(fmt.block_elems()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "upload: n_cols {n_cols} not a multiple of {} block elems",
                    fmt.block_elems()
                ),
            ));
        }
        imp::upload(fmt, n_rows, n_cols, w)
    }

    /// Row-slice view `[row0, row0+nrows)` sharing this allocation (the
    /// `wo_a` per-group projections). Refcounted: the view keeps the parent
    /// allocation alive.
    pub fn slice(&self, row0: usize, nrows: usize) -> io::Result<Self> {
        imp::slice(self.id, row0, nrows)
    }

    /// Weight format.
    pub fn fmt(&self) -> CudaFmt {
        imp::tensor_meta(self.id)
            .map(|m| m.fmt)
            .unwrap_or(CudaFmt::F32)
    }

    /// Rows (output features) of this view.
    pub fn n_rows(&self) -> usize {
        imp::tensor_meta(self.id).map(|m| m.n_rows).unwrap_or(0)
    }

    /// Columns (input features) of this view.
    pub fn n_cols(&self) -> usize {
        imp::tensor_meta(self.id).map(|m| m.n_cols).unwrap_or(0)
    }

    /// M=1 GEMV against the resident weights: `y[r] = dot(row_r, quant(x))`.
    /// H2D `x` → on-device activation quantization → GEMV → D2H `y`, through
    /// pooled scratch buffers (no per-call cudaMalloc). Geometry is validated
    /// (`x.len() == n_cols`, `y.len() == n_rows`, block-aligned `n_cols`).
    /// Kernel mode = the process-wide selection ([`bit_exact`]).
    pub fn gemv(&self, x: &[f32], y: &mut [f32]) -> io::Result<()> {
        let Some(meta) = imp::tensor_meta(self.id) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gemv: dead device-tensor handle",
            ));
        };
        imp::gemv_resident(meta, x, y, kernel_mode_for(meta.fmt))
    }

    /// [`DeviceTensor::gemv`] pinned to the BIT-EXACT debug pack
    /// (BN_CUDA_MODE_EXACT), independent of the process-wide mode — for
    /// hermetic tests + bisection callers.
    pub fn gemv_exact(&self, x: &[f32], y: &mut [f32]) -> io::Result<()> {
        let Some(meta) = imp::tensor_meta(self.id) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gemv: dead device-tensor handle",
            ));
        };
        imp::gemv_resident(meta, x, y, MODE_EXACT)
    }
}

impl Drop for DeviceTensor {
    fn drop(&mut self) {
        imp::release(self.id);
    }
}

impl std::fmt::Debug for DeviceTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceTensor")
            .field("id", &self.id)
            .finish()
    }
}

/// Live tensor count in the registry (diagnostics: the release hook test
/// asserts this returns to its baseline after dropping a plan).
pub fn resident_tensor_count() -> usize {
    imp::resident_count()
}

// ---------------------------------------------------------------------------
// N3-1 Step 3: FUSED DENSE SUB-BLOCK executor (DenseStream)
// ---------------------------------------------------------------------------
//
// The Step-2 resident path pays a synchronous H2D + D2H round-trip PER GEMV
// call (measured ~220 us of d2h-sync per call on this WDDM host — ~89% of
// the per-call cost; 489 calls/tok dominated the dense stack's 967 ms/tok).
// `DenseStream` groups each layer's dense GEMVs into CONTIGUOUS sub-blocks
// between CPU boundaries and executes each as:
//
//   ONE H2D (unique inputs, pinned staging) -> batched async quant/GEMV
//   launches on ONE non-blocking stream (intermediates stay in pre-allocated
//   device scratch — zero per-call cudaMalloc, zero intermediate syncs)
//   -> ONE D2H + stream sync (fetch).
//
// BIT-EXACTNESS: every GEMV is the SAME kernel (`gemv_dev_impl`) in the SAME
// process-wide mode with the SAME activation bytes (the quant pre-pass is
// deduplicated only when the input bytes and format are identical, and F32
// activations skip the identity copy kernel by reading the staged input
// directly). Device-input GEMVs (`enqueue_dev`) read an earlier item's
// output still in the region slot — the same f32 bits the legacy path's
// lossless D2H+H2D round-trip carried. Elementwise math (norms/rope/
// attention/swiglu) stays on the CPU: NO new device kernels, so the DEFAULT
// path stays bit-identical to the A728EC0B... anchor (verified by replay2).
//
// LIFETIME/REGION discipline: enqueues accumulate into one output "region"
// (contiguous f32 slot); `fetch` delivers ALL pending items in FIFO order
// (one D2H + one sync) and resets the region. Item `x` slices must not be
// mutated between enqueue and fetch. A region is never abandoned: every
// enqueue sequence ends in a fetch (the engine's overlap case enqueues the
// shexp down-projection, runs the CPU routed experts, THEN fetches).

/// One enqueued GEMV inside a sub-block: `y[n_rows] = dot(w row r, quant(x))`
/// with the input staged by the sub-block's single H2D. Inputs sharing the
/// same `(ptr, len)` are staged/quantized ONCE (the Q/K/V and gate/up
/// input-sharing fusion).
pub struct Item<'a> {
    /// Resident weight matrix (`n_cols` must equal `x.len()`).
    pub w: &'a DeviceTensor,
    /// f32 activations `[n_cols]`.
    pub x: &'a [f32],
}

/// The fused sub-block executor (see the section header). One instance per
/// process behind [`with_dense_stream`]; the engine's forward is
/// single-threaded by policy and concurrent callers serialize on the mutex
/// (same pattern as the Step-2 scratch pool).
pub struct DenseStream {
    stream: usize,
    /// completion event (recorded before the fetch spin-poll)
    event: u64,
    /// pinned H2D staging (bytes)
    pin_x: (usize, usize),
    /// pinned D2H staging (bytes)
    pin_y: (usize, usize),
    /// device raw-f32 input staging (bytes)
    dev_x: (usize, usize),
    /// per-CudaFmt quantized-activation slots (bytes)
    acts: [(usize, usize); 5],
    /// Pass 3A multi-vec activation staging: `m_tile` contiguous
    /// quantized activations (device ptr, bytes)
    acts_multi: (usize, usize),
    /// Pass 3C fast FP16 Tensor Core GEMM handle (lazy; None until first use)
    fast: Option<usize>,
    /// per-CudaFmt: index of the unique input the slot last quantized
    /// (usize::MAX = none/dirty — forces a re-quant)
    act_writer: [usize; 5],
    /// region output slot (device ptr, f32 capacity / f32 used)
    dev_y: (usize, usize),
    y_cap: usize,
    /// f32 used in the region output slot
    y_used: usize,
    /// per-pending-item (output offset f32, len f32), FIFO
    items: Vec<(usize, usize)>,
    /// unique inputs: (dev_x offset f32, len f32)
    inputs: Vec<(usize, usize)>,
    /// unique-input dedup keys: (host ptr, len)
    input_keys: Vec<(usize, usize)>,
    /// f32 used in dev_x staging
    x_used: usize,
    /// bytes used in pin_x staging (PER-INPUT pinned slots — the H2D is
    /// async: a pinned source must not be overwritten by the next input's
    /// staging copy before its DMA runs)
    pin_x_used: usize,
    /// region start (for the block_ns stat); None when the region is empty
    region_t0: Option<std::time::Instant>,
}

// Region/staging geometry: sized for the deepseek41 dense stack with margin
// (largest region = the output head's 129280-f32 logits; largest input set =
// the o-proj sub-block's 8 x 4096-f32 group inputs; largest act = 20480 f32
// BF16 = 80 KiB). Grow-only reallocs happen ONLY at region start (no pending
// launch can reference the old pointer), so a future larger geometry degrades
// to one realloc instead of an error.
const PIN_X_CAP: usize = 8 * 1024 * 1024;
const DEV_X_CAP: usize = 8 * 1024 * 1024;
const DEV_Y_CAP_F32: usize = 4_194_304; // 16 MiB
const PIN_Y_CAP: usize = DEV_Y_CAP_F32 * 4;
const ACT_CAP: usize = 128 * 1024;

impl DenseStream {
    /// Create the stream + staging pools. `Unsupported` without the CUDA lib /
    /// device (the engine never reaches fusion then — no resident tensors).
    pub fn new() -> io::Result<Self> {
        let mut stream: usize = 0;
        // SAFETY: imp::stream_create writes a fresh cudaStream_t through the
        // out-param on success only.
        imp::stream_create(&mut stream)?;
        let mut ev: u64 = 0;
        // Completion-event for the fetch spin-poll (see `fetch`).
        imp::event_create(&mut ev)?;
        let mut s = Self {
            stream,
            event: ev,
            pin_x: (0, 0),
            pin_y: (0, 0),
            dev_x: (0, 0),
            acts: [(0, 0); 5],
            acts_multi: (0, 0),
            fast: None,
            act_writer: [usize::MAX; 5],
            dev_y: (0, 0),
            y_cap: 0,
            y_used: 0,
            items: Vec::new(),
            inputs: Vec::new(),
            input_keys: Vec::new(),
            x_used: 0,
            pin_x_used: 0,
            region_t0: None,
        };
        Self::ensure_pinned(&mut s.pin_x, PIN_X_CAP)?;
        Self::ensure_pinned(&mut s.pin_y, PIN_Y_CAP)?;
        Self::ensure_dev(&mut s.dev_x, DEV_X_CAP)?;
        Self::ensure_dev(&mut s.dev_y, DEV_Y_CAP_F32 * 4)?;
        s.y_cap = DEV_Y_CAP_F32;
        for i in 0..s.acts.len() {
            Self::ensure_dev(&mut s.acts[i], ACT_CAP)?;
        }
        Self::ensure_dev(&mut s.acts_multi, 256 * 1024)?;
        Ok(s)
    }

    /// Enqueue one GEMV into the current region (no sync). See the section
    /// header for the region/fetch discipline.
    pub fn enqueue(&mut self, it: &Item) -> io::Result<()> {
        let meta = tensor_meta_or_err(it.w.id)?;
        if it.x.len() != meta.n_cols {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "enqueue: x.len() {} != weight n_cols {}",
                    it.x.len(),
                    meta.n_cols
                ),
            ));
        }
        if meta.n_rows == 0 || it.x.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "enqueue: empty geometry",
            ));
        }
        if self.region_t0.is_none() {
            self.region_t0 = Some(std::time::Instant::now());
        }
        // Region capacity (grow ONLY at region start — a pending launch may
        // reference the slot pointer).
        if self.y_used + meta.n_rows > self.y_cap {
            if !self.items.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "enqueue: region output slot exhausted mid-sub-block",
                ));
            }
            let need = (self.y_used + meta.n_rows).max(self.y_cap * 2);
            Self::ensure_dev(&mut self.dev_y, need * 4)?;
            self.y_cap = need;
            Self::ensure_pinned(&mut self.pin_y, self.y_cap * 4)?;
        }
        // Stage the input ONCE per unique (ptr, len).
        let key = (it.x.as_ptr() as usize, it.x.len());
        let uniq = match self.input_keys.iter().position(|&k| k == key) {
            Some(u) => u,
            None => {
                let u = self.inputs.len();
                let need_f32 = self.x_used + it.x.len();
                // Grow dev_x + pin_x ONLY at region start (a pending DMA may
                // reference the old pointers).
                if need_f32 * 4 > self.dev_x.1 && self.inputs.is_empty() {
                    let need = need_f32 * 2;
                    Self::ensure_dev(&mut self.dev_x, need * 4)?;
                    Self::ensure_pinned(&mut self.pin_x, need * 4)?;
                }
                if need_f32 * 4 > self.dev_x.1 || need_f32 * 4 > self.pin_x.1 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "enqueue: input staging exhausted mid-sub-block",
                    ));
                }
                self.stage_input(it.x, self.x_used)?;
                self.inputs.push((self.x_used, it.x.len()));
                self.input_keys.push(key);
                self.x_used += it.x.len();
                u
            }
        };
        let (x_off, _n_in) = self.inputs[uniq];
        // Activation: F32 reads the staged input directly (the quant pre-pass
        // is the identity copy — k_quant_f32); other formats quantize into
        // the per-format slot, deduplicated per (slot, input).
        let act_ptr = match meta.fmt {
            CudaFmt::F32 => self.dev_x.0 + x_off * 4,
            fmt => {
                let fi = fmt_index(fmt);
                let act_bytes = quant_act_bytes_or_err(fmt, it.x.len())?;
                if act_bytes > self.acts[fi].1 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("enqueue: act slot exhausted ({} B)", act_bytes),
                    ));
                }
                if self.act_writer[fi] != uniq {
                    let t = std::time::Instant::now();
                    imp::quant_act_dev(
                        fmt,
                        self.dev_x.0 + x_off * 4,
                        self.acts[fi].0,
                        it.x.len(),
                        self.stream,
                    )?;
                    STATS[ST_QUANT_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    self.act_writer[fi] = uniq;
                }
                self.acts[fi].0
            }
        };
        let y_off = self.y_used;
        let t = std::time::Instant::now();
        imp::gemv_dev(
            meta.fmt,
            meta.ptr,
            act_ptr,
            self.dev_y.0 + y_off * 4,
            meta.n_rows,
            meta.n_cols,
            kernel_mode_for(meta.fmt),
            self.stream,
        )?;
        STATS[ST_GEMV_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        STATS[ST_CALLS].fetch_add(1, Ordering::Relaxed);
        self.items.push((y_off, meta.n_rows));
        self.y_used += meta.n_rows;
        Ok(())
    }

    /// Enqueue a GEMV whose input is a DEVICE f32 span of the current region
    /// (an earlier item's outputs — the o-proj wo_a -> wo_b chain stays on
    /// device). `in_len` must equal the weight's `n_cols`. No H2D.
    pub fn enqueue_dev(
        &mut self,
        w: &DeviceTensor,
        in_off: usize,
        in_len: usize,
    ) -> io::Result<()> {
        let meta = tensor_meta_or_err(w.id)?;
        if in_len != meta.n_cols {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "enqueue_dev: input len {in_len} != weight n_cols {}",
                    meta.n_cols
                ),
            ));
        }
        if in_off + in_len > self.y_used || meta.n_rows == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "enqueue_dev: region span [{in_off}, {}) beyond {} staged f32",
                    in_off + in_len,
                    self.y_used
                ),
            ));
        }
        if self.region_t0.is_none() {
            self.region_t0 = Some(std::time::Instant::now());
        }
        if self.y_used + meta.n_rows > self.y_cap {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "enqueue_dev: region output slot exhausted",
            ));
        }
        let act_ptr = match meta.fmt {
            CudaFmt::F32 => self.dev_y.0 + in_off * 4,
            fmt => {
                let fi = fmt_index(fmt);
                let act_bytes = quant_act_bytes_or_err(fmt, in_len)?;
                if act_bytes > self.acts[fi].1 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("enqueue_dev: act slot exhausted ({} B)", act_bytes),
                    ));
                }
                // Always quantize (a device span is never a dedup candidate)
                // and mark the slot dirty so a later host-input enqueue
                // re-quantizes.
                let t = std::time::Instant::now();
                imp::quant_act_dev(
                    fmt,
                    self.dev_y.0 + in_off * 4,
                    self.acts[fi].0,
                    in_len,
                    self.stream,
                )?;
                STATS[ST_QUANT_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                self.act_writer[fi] = usize::MAX;
                self.acts[fi].0
            }
        };
        let y_off = self.y_used;
        let t = std::time::Instant::now();
        imp::gemv_dev(
            meta.fmt,
            meta.ptr,
            act_ptr,
            self.dev_y.0 + y_off * 4,
            meta.n_rows,
            meta.n_cols,
            kernel_mode_for(meta.fmt),
            self.stream,
        )?;
        STATS[ST_GEMV_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        STATS[ST_CALLS].fetch_add(1, Ordering::Relaxed);
        self.items.push((y_off, meta.n_rows));
        self.y_used += meta.n_rows;
        Ok(())
    }

    /// Fetch ALL pending region items: ONE async D2H + ONE stream sync, then
    /// slice the outputs into `ys` (FIFO order; lengths must match the
    /// enqueued items exactly). Resets the region.
    pub fn fetch(&mut self, ys: &mut [&mut [f32]]) -> io::Result<()> {
        if self.items.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "fetch: no pending items",
            ));
        }
        if ys.len() != self.items.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "fetch: {} output slices for {} pending items",
                    ys.len(),
                    self.items.len()
                ),
            ));
        }
        for (i, (y, &(_, len))) in ys.iter().zip(self.items.iter()).enumerate() {
            if y.len() != len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("fetch: slice {i} len {} != item len {len}", y.len()),
                ));
            }
        }
        let bytes = self.y_used * 4;
        if bytes > self.pin_y.1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "fetch: pin_y exhausted",
            ));
        }
        let t = std::time::Instant::now();
        imp::d2h_async(self.pin_y.0, self.dev_y.0, bytes, self.stream)?;
        // Completion wait via EVENT SPIN-POLL, not cudaStreamSynchronize: the
        // WDDM blocking-sync round-trip measured ~800 us per sub-block on
        // this host, while a user-space query poll stays at tens of us (the
        // CPU is idle-waiting anyway). Bounded spin, then a blocking-sync
        // fallback — correct either way, the poll only cuts latency.
        imp::event_record(self.event, self.stream)?;
        let mut spins = 0u32;
        loop {
            match imp::event_query(self.event) {
                Ok(true) => break,
                Ok(false) => {
                    spins += 1;
                    if spins > 20_000_000 {
                        imp::stream_sync(self.stream)?;
                        break;
                    }
                    std::hint::spin_loop();
                }
                Err(_) => {
                    imp::stream_sync(self.stream)?;
                    break;
                }
            }
        }
        STATS[ST_D2H_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        STATS[ST_D2H_BYTES].fetch_add(bytes as u64, Ordering::Relaxed);
        // Slice the staged outputs into the caller's buffers.
        let mut src = 0usize;
        for (y, &(_, len)) in ys.iter_mut().zip(self.items.iter()) {
            // SAFETY: pin_y.0 is a live cudaMallocHost pointer of >= pin_y.1
            // bytes; `src + len` is within the fetched span (validated above);
            // y has exactly `len` f32s.
            unsafe {
                let p = std::slice::from_raw_parts((self.pin_y.0 + src * 4) as *const f32, len);
                y.copy_from_slice(p);
            }
            src += len;
        }
        debug_assert_eq!(src, self.y_used);
        if let Some(t0) = self.region_t0.take() {
            STATS[ST_BLOCK_NS].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        STATS[ST_BLOCKS].fetch_add(1, Ordering::Relaxed);
        STATS[ST_SYNCS].fetch_add(1, Ordering::Relaxed);
        self.items.clear();
        self.inputs.clear();
        self.input_keys.clear();
        self.x_used = 0;
        self.pin_x_used = 0;
        self.y_used = 0;
        self.act_writer = [usize::MAX; 5];
        Ok(())
    }

    /// Sugar: enqueue every item, then fetch (one H2D + launches + one D2H +
    /// one sync). Pass 3A: when every item shares one weight view and the
    /// kernel mode is EXACT, items are executed in multi-vec tiles
    /// (`gemv_multi_dev` — weight read once per tile instead of once
    /// per token); otherwise the per-item path runs unchanged.
    pub fn run(&mut self, items: &[Item], ys: &mut [&mut [f32]]) -> io::Result<()> {
        if self.try_run_fast_gemm(items, ys)? {
            return Ok(());
        }
        if self.try_run_multi(items, ys)? {
            return Ok(());
        }
        for it in items {
            self.enqueue(it)?;
        }
        self.fetch(ys)
    }

    /// Pass 3C fast Tensor Core GEMM path for `m >= 4` items sharing one
    /// weight view. Returns Ok(true) when handled (fetched), Ok(false)
    /// when not applicable (caller falls back to the exact multi path).
    /// `BEAST_NATIVE_EXACT_PREFILL_CUDA=1` disables this path.
    fn try_run_fast_gemm(&mut self, items: &[Item], ys: &mut [&mut [f32]]) -> io::Result<bool> {
        if items.len() < 4 || ys.len() != items.len() {
            return Ok(false);
        }
        if std::env::var_os("BEAST_NATIVE_EXACT_PREFILL_CUDA").is_some() || !fast_gemm_enabled() {
            return Ok(false);
        }
        let first = tensor_meta_or_err(items[0].w.id)?;
        if first.n_rows == 0 || !first.n_cols.is_multiple_of(256) {
            return Ok(false);
        }
        for it in items {
            let m = tensor_meta_or_err(it.w.id)?;
            if m.ptr != first.ptr
                || m.n_rows != first.n_rows
                || m.n_cols != first.n_cols
                || m.fmt != first.fmt
                || it.x.len() != first.n_cols
            {
                return Ok(false);
            }
        }
        if !imp::stream::fast_gemm_available() {
            return Ok(false);
        }
        if !self.items.is_empty() {
            return Ok(false);
        }
        let fmt = first.fmt;
        let n_rows = first.n_rows;
        let n_cols = first.n_cols;
        let total_out = items.len() * n_rows;
        if self.y_used + total_out > self.y_cap {
            let need = (self.y_used + total_out).max(self.y_cap * 2);
            Self::ensure_dev(&mut self.dev_y, need * 4)?;
            self.y_cap = need;
            Self::ensure_pinned(&mut self.pin_y, self.y_cap * 4)?;
        }
        // Pre-check input staging so a failure stays clean.
        let total_in: usize = items.iter().map(|it| it.x.len()).sum();
        if self.x_used + total_in > self.dev_x.1 / 4 || self.x_used + total_in > self.pin_x.1 / 4 {
            return Ok(false);
        }
        let fast = match self.fast {
            Some(g) => g,
            None => {
                let g = imp::stream::fast_gemm_create()?;
                self.fast = Some(g);
                g
            }
        };
        if self.region_t0.is_none() {
            self.region_t0 = Some(std::time::Instant::now());
        }
        for it in items {
            self.stage_input(it.x, self.x_used)?;
            self.inputs.push((self.x_used, it.x.len()));
            self.input_keys.push((it.x.as_ptr() as usize, it.x.len()));
            self.x_used += it.x.len();
        }
        let y_base = self.y_used;
        let t = std::time::Instant::now();
        imp::stream::fast_gemm_run(
            fast,
            fmt,
            first.ptr,
            self.dev_x.0,
            self.dev_y.0 + y_base * 4,
            n_rows,
            n_cols,
            items.len(),
            self.stream,
        )?;
        STATS[ST_GEMV_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        STATS[ST_CALLS].fetch_add(1, Ordering::Relaxed);
        for _ in 0..items.len() {
            self.items
                .push((y_base + self.items.len() * n_rows, n_rows));
        }
        self.y_used += total_out;
        self.fetch(ys).map(|()| true)
    }

    /// Multi-vec fast path for `run`. Returns Ok(true) when handled
    /// (fetched), Ok(false) when not applicable (caller falls back to
    /// per-item enqueue). Never partially launches before deciding.
    fn try_run_multi(&mut self, items: &[Item], ys: &mut [&mut [f32]]) -> io::Result<bool> {
        if std::env::var_os("BEAST_NATIVE_NO_MULTI_GEMV").is_some() {
            return Ok(false);
        }
        if items.len() < 2 || ys.len() != items.len() {
            return Ok(false);
        }
        let first = tensor_meta_or_err(items[0].w.id)?;
        if first.n_rows == 0 {
            return Ok(false);
        }
        for it in items {
            let m = tensor_meta_or_err(it.w.id)?;
            if m.ptr != first.ptr
                || m.n_rows != first.n_rows
                || m.n_cols != first.n_cols
                || m.fmt != first.fmt
                || it.x.len() != first.n_cols
            {
                return Ok(false);
            }
        }
        if kernel_mode_for(first.fmt) != MODE_EXACT {
            return Ok(false);
        }
        let fmt = first.fmt;
        let n_rows = first.n_rows;
        let n_cols = first.n_cols;
        let tile = multi_tile(fmt, n_cols);
        if tile < 2 {
            return Ok(false);
        }
        if !self.items.is_empty() {
            // Region already carries pending launches; the multi path
            // needs a clean region (grow + acts_multi only at start).
            return Ok(false);
        }
        let total_out = items.len() * n_rows;
        if self.y_used + total_out > self.y_cap {
            // Region empty here (checked above): grow dev_y/pin_y.
            let need = (self.y_used + total_out).max(self.y_cap * 2);
            Self::ensure_dev(&mut self.dev_y, need * 4)?;
            self.y_cap = need;
            Self::ensure_pinned(&mut self.pin_y, self.y_cap * 4)?;
        }
        let act_bytes = quant_act_bytes_or_err(fmt, n_cols)?;
        if tile * act_bytes > self.acts_multi.1 {
            Self::ensure_dev(&mut self.acts_multi, tile * act_bytes)?;
        }
        if self.region_t0.is_none() {
            self.region_t0 = Some(std::time::Instant::now());
        }
        // Stage all inputs (single H2D per input into dev_x, as before).
        // Pre-check capacity so a fallback stays clean (nothing staged).
        let total_in: usize = items.iter().map(|it| it.x.len()).sum();
        if self.x_used + total_in > self.dev_x.1 / 4 || self.x_used + total_in > self.pin_x.1 / 4 {
            return Ok(false);
        }
        for it in items {
            self.stage_input(it.x, self.x_used)?;
            self.inputs.push((self.x_used, it.x.len()));
            self.input_keys.push((it.x.as_ptr() as usize, it.x.len()));
            self.x_used += it.x.len();
        }
        let mut y_base = self.y_used;
        for tile_start in (0..items.len()).step_by(tile) {
            let count = tile.min(items.len() - tile_start);
            for j in 0..count {
                let (x_off, _) = self.inputs[tile_start + j];
                let t = std::time::Instant::now();
                imp::quant_act_dev(
                    fmt,
                    self.dev_x.0 + x_off * 4,
                    self.acts_multi.0 + j * act_bytes,
                    n_cols,
                    self.stream,
                )?;
                STATS[ST_QUANT_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let t = std::time::Instant::now();
            imp::gemv_multi_dev(
                fmt,
                first.ptr,
                self.acts_multi.0,
                self.dev_y.0 + y_base * 4,
                n_rows,
                n_cols,
                count,
                MODE_EXACT,
                self.stream,
            )?;
            STATS[ST_GEMV_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            STATS[ST_CALLS].fetch_add(1, Ordering::Relaxed);
            for _ in 0..count {
                self.items.push((y_base, n_rows));
                y_base += n_rows;
            }
            self.y_used += count * n_rows;
        }
        self.fetch(ys).map(|()| true)
    }

    /// Sync the stream without fetching (diagnostics / overlap barriers).
    pub fn sync(&mut self) -> io::Result<()> {
        let t = std::time::Instant::now();
        imp::stream_sync(self.stream)?;
        STATS[ST_D2H_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        STATS[ST_SYNCS].fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Pending (unfetched) item count (diagnostics/tests).
    pub fn pending_items(&self) -> usize {
        self.items.len()
    }

    /// CPU-copy one input slice into ITS OWN pinned slot + async DMA it into
    /// the device staging at `dev_off` f32. The pinned slots are never
    /// reused within a region: `cudaMemcpyAsync` from pinned host memory is
    /// async w.r.t. the host, so the source bytes must stay intact until the
    /// stream's DMA runs (fetch's sync is the release point).
    fn stage_input(&mut self, x: &[f32], dev_off: usize) -> io::Result<()> {
        let bytes = x.len() * 4;
        let poff = self.pin_x_used;
        if poff + bytes > self.pin_x.1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "stage_input: pin_x exhausted",
            ));
        }
        let t = std::time::Instant::now();
        // SAFETY: pin_x.0 is a live cudaMallocHost pointer of >= pin_x.1
        // bytes; `poff + bytes` is within it (checked above); x is
        // caller-owned with `bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                x.as_ptr() as *const u8,
                (self.pin_x.0 + poff) as *mut u8,
                bytes,
            );
        }
        imp::h2d_async(
            self.dev_x.0 + dev_off * 4,
            self.pin_x.0 + poff,
            bytes,
            self.stream,
        )?;
        STATS[ST_H2D_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        STATS[ST_H2D_BYTES].fetch_add(bytes as u64, Ordering::Relaxed);
        self.pin_x_used += bytes;
        Ok(())
    }

    fn ensure_pinned(slot: &mut (usize, usize), need: usize) -> io::Result<()> {
        imp::ensure_pinned(slot, need)
    }

    fn ensure_dev(slot: &mut (usize, usize), need: usize) -> io::Result<()> {
        imp::ensure_dev(slot, need)
    }
}

impl Drop for DenseStream {
    fn drop(&mut self) {
        // Best-effort teardown (the process is exiting or the stream is being
        // replaced; errors cannot be surfaced here).
        if self.event != 0 {
            let _ = imp::event_destroy(self.event);
        }
        if self.stream != 0 {
            let _ = imp::stream_destroy(self.stream);
        }
        if self.pin_x.0 != 0 {
            let _ = imp::free_pinned(self.pin_x.0);
        }
        if self.pin_y.0 != 0 {
            let _ = imp::free_pinned(self.pin_y.0);
        }
        if self.dev_x.0 != 0 {
            let _ = imp::free_dev(self.dev_x.0);
        }
        if self.dev_y.0 != 0 {
            let _ = imp::free_dev(self.dev_y.0);
        }
        for slot in self.acts.iter_mut() {
            if slot.0 != 0 {
                let _ = imp::free_dev(slot.0);
                slot.0 = 0;
                slot.1 = 0;
            }
        }
        if self.acts_multi.0 != 0 {
            let _ = imp::free_dev(self.acts_multi.0);
        }
        if let Some(g) = self.fast {
            imp::stream::fast_gemm_destroy(g);
        }
    }
}

/// Pass 3C fast-GEMM enable flag. Default OFF: only split-mode chunked
/// prefill (`replay2 --stage2-addr`) turns it on, so the local cold
/// gate / bisect / nt==1 decode stay bit-exact. `BEAST_NATIVE_EXACT_PREFILL_CUDA=1`
/// also forces it off.
static FAST_GEMM_ENABLED: AtomicBool = AtomicBool::new(false);

pub fn set_fast_gemm_enabled(on: bool) {
    FAST_GEMM_ENABLED.store(on, Ordering::Relaxed);
}

pub fn fast_gemm_enabled() -> bool {
    FAST_GEMM_ENABLED.load(Ordering::Relaxed)
}

/// Process-wide fused-sub-block executor (created lazily on first use;
/// creation failure is returned to the caller, which degrades to the legacy
/// per-call path — honest degradation, same contract as the GEMV pack).
static DENSE_STREAM: OnceLock<Mutex<Option<DenseStream>>> = OnceLock::new();

/// Run `f` against the process-wide [`DenseStream`], creating it on first
/// use. The forward is single-threaded by policy; concurrent callers
/// serialize on the mutex.
pub fn with_dense_stream<T>(f: impl FnOnce(&mut DenseStream) -> io::Result<T>) -> io::Result<T> {
    let m = DENSE_STREAM.get_or_init(|| Mutex::new(None));
    let mut g = m.lock().expect("cuda dense-stream mutex poisoned");
    if g.is_none() {
        *g = Some(DenseStream::new()?);
    }
    f(g.as_mut().expect("dense stream initialized"))
}

/// Largest multi-vec tile fitting the 48 KiB shared budget for
/// `fmt`/`n_in` (Pass 3A kernels); 1 = multi path inapplicable.
fn multi_tile(fmt: CudaFmt, n_in: usize) -> usize {
    match fmt {
        CudaFmt::F32 | CudaFmt::BF16 => 16,
        CudaFmt::Q8_0 => {
            let n_blk = n_in / 32;
            let mut m = 4usize;
            while m > 1 && m * n_blk * 36 + m * 8 * n_blk * 4 + 16 > 48 * 1024 {
                m /= 2;
            }
            m
        }
        CudaFmt::Q5_K | CudaFmt::Q6_K => {
            let n_blk = n_in / 256;
            let mut m = 4usize;
            while m > 1 && m * n_blk * 292 + 8 * 2 * 8 * 36 + 16 > 48 * 1024 {
                m /= 2;
            }
            m
        }
    }
}

/// CudaFmt -> slot index (0..4).
const fn fmt_index(f: CudaFmt) -> usize {
    match f {
        CudaFmt::F32 => 0,
        CudaFmt::Q8_0 => 1,
        CudaFmt::Q5_K => 2,
        CudaFmt::Q6_K => 3,
        CudaFmt::BF16 => 4,
    }
}

fn tensor_meta_or_err(id: u64) -> io::Result<TensorMeta> {
    imp::tensor_meta(id)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "dead device-tensor handle"))
}

fn quant_act_bytes_or_err(fmt: CudaFmt, n_in: usize) -> io::Result<usize> {
    let b = imp::quant_act_bytes(fmt, n_in);
    if b == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "bad fmt scratch sizing",
        ));
    }
    Ok(b)
}

// ---------------------------------------------------------------------------
// N2-2 Step 3: STANDALONE streamed-prefill GEMM prototype (bn_stream.cu)
// ---------------------------------------------------------------------------
//
// Double-buffered 2-stream pipeline: Stream A pinned-H2D-DMA's expert-sized
// BN2B quantized weight blocks while Stream B dequant-to-FP16 + cublasGemmEx
// (FP16 TC / FP32 accumulate) consumes the previous block — a THROUGHPUT
// prototype proving compute hides behind the PCIe transfer. The ENGINE NEVER
// CALLS THIS (engine.rs/forward untouched; the engine stays at its Step-2
// GPU-dense state). cuBLAS is delay-loaded inside the .cu (pinned v13.5
// first), so `stream_available()` is false on any host without the toolkit —
// honest degradation, same contract as the GEMV pack. Not a parity gate: the
// BN2B dequant is a simple throughput kernel (bit-exact-vs-reorder is N3).

/// True when the streamed-prefill prototype can run: an sm_75 device is
/// present AND cublas64_13.dll loaded (pinned CUDA v13.5 preferred; the
/// dual-CUDA v13.1 hazard is never picked when v13.5 exists).
pub fn stream_available() -> bool {
    imp::stream::available()
}

/// One interleaved trial of the pipeline (bn_stream.h contract): the four
/// timed segments back-to-back (CUDA events; syncs outside the timed
/// region), so environmental drift hits all modes equally within a trial.
/// Drop trial 0 (cold) before taking medians, like the N2-0 convention.
#[derive(Debug, Clone, Copy, Default)]
pub struct StreamTrial {
    /// solo Stream A: n_blocks pinned H2D memcpys (block_bytes each).
    pub h2d_ms: f64,
    /// solo Stream B: n_blocks BN2B dequant kernels (breakdown only).
    pub dequant_ms: f64,
    /// solo Stream B: n_blocks x (dequant + cublasGemmEx FP16-TC/FP32-accum).
    pub gemm_ms: f64,
    /// the double-buffered 2-stream pipeline over all blocks.
    pub overlap_ms: f64,
    /// sum |C| over the LAST block's fp32 GEMM output (nonzero + finite
    /// proves the GEMM consumed real dequantized data).
    pub gemm_checksum: f64,
    /// true iff the last staging buffer is byte-identical to the pinned host
    /// block DMA'd into it (proves the H2D moved the real bytes).
    pub dma_bytes_exact: bool,
}

/// A streamed-prefill pipeline session: all device/pinned buffers, streams,
/// events and the cublas handle for one (m, k, n, n_blocks, block_bytes)
/// configuration. Created once, `run_trial` called per interleaved trial,
/// dropped -> everything freed (VRAM + pinned host). Single-threaded by
/// design (the engine's GPU work is one-at-a-time by policy).
pub struct StreamSession {
    ptr: usize,
}

impl StreamSession {
    /// Create the session. `k` must be a multiple of 32; `block_bytes` must
    /// equal the BN2B full-slab size `(k/32) * n * 10` (the dequant kernel's
    /// only contract); `n_blocks` 1..64 with the pinned total <= 256 MiB.
    /// `Unsupported` without the CUDA/stream lib or device; `InvalidInput` on
    /// a geometry mismatch (the C side re-validates everything).
    pub fn new(
        m: usize,
        k: usize,
        n: usize,
        n_blocks: usize,
        block_bytes: usize,
    ) -> io::Result<Self> {
        imp::stream::session_new(m, k, n, n_blocks, block_bytes)
    }

    /// Run one interleaved trial (h2d solo -> dequant solo -> gemm solo ->
    /// overlap) + post-run checksums.
    pub fn run_trial(&mut self) -> io::Result<StreamTrial> {
        imp::stream::run_trial(self.ptr)
    }

    /// Total device bytes allocated by this session (cublas's internal
    /// workspace is NOT counted — query `free_vram` around a run for the
    /// true delta).
    pub fn vram_bytes(&self) -> u64 {
        imp::stream::vram_bytes(self.ptr)
    }

    /// cuBLAS version the session's handle reports (major*100+minor, e.g.
    /// 131100). Bench provenance: proves which cuBLAS ran.
    pub fn cublas_version(&self) -> u32 {
        imp::stream::cublas_version(self.ptr)
    }
}

impl Drop for StreamSession {
    fn drop(&mut self) {
        imp::stream::session_destroy(self.ptr);
    }
}

impl std::fmt::Debug for StreamSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamSession")
            .field("ptr", &self.ptr)
            .finish()
    }
}

/// Pure pinned H2D DMA bench result (G-3a): per-trial ms + decimal GB/s
/// (trial 0 is cold — the caller drops it), plus the post-run byte-exactness
/// check of the last-written staging buffer.
#[derive(Debug, Clone, Default)]
pub struct StreamH2dBench {
    pub ms: Vec<f64>,
    pub gbps: Vec<f64>,
    pub dma_bytes_exact: bool,
}

/// Pure pinned H2D bench: DMA `total_bytes` from a pinned host buffer into
/// 2 alternating device staging buffers of `block_bytes` (the pipeline's
/// solo-H2D pattern). `trials` >= 1 (first is cold).
pub fn stream_h2d_bench(
    block_bytes: usize,
    total_bytes: usize,
    trials: usize,
) -> io::Result<StreamH2dBench> {
    imp::stream::h2d_bench(block_bytes, total_bytes, trials)
}

/// N2-2 Step-2 DIAGNOSTIC: run the GPU activation-quantization pre-pass on
/// `x` and return the RAW quantized bytes (Q8_0: 34 B/32-blk; Q5_K/Q6_K:
/// 292 B/256-blk Q8_K; F32/BF16: n_in*4 f32). Lets a test memcmp the GPU
/// act bytes against the Rust `quantize_act` reference bit-for-bit (the
/// L27 wo_a divergence hunt). Not a hot path; allocates per call.
pub fn debug_quant_act_bytes(fmt: CudaFmt, x: &[f32]) -> io::Result<Vec<u8>> {
    imp::debug_quant_act(fmt, x)
}

// ---------------------------------------------------------------------------
// CUDA implementation
// ---------------------------------------------------------------------------

#[cfg(beast_ffi_cuda)]
mod imp {
    use super::{reg, CudaFmt, DeviceTensor, TensorEntry, TensorMeta};
    use std::ffi::CStr;
    use std::io;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    extern "C" {
        fn bn_cuda_have_device() -> i32;
        fn bn_cuda_last_error() -> *const std::os::raw::c_char;
        fn bn_cuda_mem_get_info(free_b: *mut u64, total_b: *mut u64) -> i32;
        fn bn_cuda_alloc(dev: *mut *mut std::ffi::c_void, len: usize) -> i32;
        fn bn_cuda_free(dev: *mut std::ffi::c_void) -> i32;
        fn bn_cuda_h2d(
            dev: *mut std::ffi::c_void,
            host: *const std::ffi::c_void,
            len: usize,
        ) -> i32;
        fn bn_cuda_d2h(
            host: *mut std::ffi::c_void,
            dev: *const std::ffi::c_void,
            len: usize,
        ) -> i32;
        fn bn_cuda_quant_act_bytes(fmt: i32, n_in: usize) -> usize;
        fn bn_cuda_quant_act_dev(
            fmt: i32,
            dev_x: *const f32,
            dev_act: *mut std::ffi::c_void,
            n_in: usize,
            stream: *mut std::ffi::c_void,
        ) -> i32;
        fn bn_cuda_quant_act(
            fmt: i32,
            host_x: *const f32,
            dev_act: *mut std::ffi::c_void,
            n_in: usize,
            stream: *mut std::ffi::c_void,
        ) -> i32;
        fn bn_cuda_gemv_dev(
            fmt: i32,
            dev_w: *const std::ffi::c_void,
            dev_act: *const std::ffi::c_void,
            dev_y: *mut std::ffi::c_void,
            n_out: usize,
            n_in: usize,
            mode: i32,
            stream: *mut std::ffi::c_void,
        ) -> i32;
        fn bn_cuda_gemv_multi_dev(
            fmt: i32,
            dev_w: *const std::ffi::c_void,
            dev_act: *const std::ffi::c_void,
            dev_y: *mut std::ffi::c_void,
            n_out: usize,
            n_in: usize,
            m: i32,
            mode: i32,
            stream: *mut std::ffi::c_void,
        ) -> i32;
        fn bn_cuda_gemv_host(
            fmt: i32,
            host_w: *const u8,
            w_len: usize,
            host_x: *const f32,
            host_y: *mut f32,
            n_out: usize,
            n_in: usize,
            mode: i32,
            stream: *mut std::ffi::c_void,
        ) -> i32;
        fn bn_cuda_stream_create(out: *mut *mut std::ffi::c_void) -> i32;
        fn bn_cuda_stream_destroy(s: *mut std::ffi::c_void) -> i32;
        fn bn_cuda_stream_sync(s: *mut std::ffi::c_void) -> i32;
        fn bn_cuda_h2d_async(
            dev: *mut std::ffi::c_void,
            host: *const std::ffi::c_void,
            len: usize,
            s: *mut std::ffi::c_void,
        ) -> i32;
        fn bn_cuda_d2h_async(
            host: *mut std::ffi::c_void,
            dev: *const std::ffi::c_void,
            len: usize,
            s: *mut std::ffi::c_void,
        ) -> i32;
        fn bn_cuda_alloc_pinned(len: usize) -> *mut std::ffi::c_void;
        fn bn_cuda_free_pinned(p: *mut std::ffi::c_void) -> i32;
        fn bn_cuda_event_create(out: *mut u64) -> i32;
        fn bn_cuda_event_record(ev: u64, s: *mut std::ffi::c_void) -> i32;
        fn bn_cuda_event_query(ev: u64) -> i32;
        fn bn_cuda_event_destroy(ev: u64) -> i32;
    }

    fn last_error() -> io::Error {
        // SAFETY: bn_cuda_last_error returns a NUL-terminated thread-local
        // string valid until the next failing call on this thread; copy it
        // immediately.
        unsafe {
            let p = bn_cuda_last_error();
            if p.is_null() {
                io::Error::other("cuda gemv failed (no message)")
            } else {
                io::Error::other(CStr::from_ptr(p).to_string_lossy().into_owned())
            }
        }
    }

    pub fn have_device() -> bool {
        // SAFETY: no args; returns a constant probe result.
        unsafe { bn_cuda_have_device() != 0 }
    }

    pub fn gemv(fmt: CudaFmt, w: &[u8], x: &[f32], y: &mut [f32], mode: i32) -> io::Result<()> {
        let n_in = x.len();
        let n_out = y.len();
        let be = fmt.block_elems();
        if n_in == 0 || !n_in.is_multiple_of(be) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("gemv: x.len() {n_in} not a multiple of block_elems {be}"),
            ));
        }
        if n_out == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gemv: y is empty",
            ));
        }
        let rb = fmt.row_bytes(n_in);
        if w.len() != n_out * rb {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "gemv: w.len() {} != n_out {n_out} * row_bytes {rb} ({} x {})",
                    w.len(),
                    n_out,
                    fmt.name()
                ),
            ));
        }
        // SAFETY: w/x/y slices are caller-owned and outlive the call; lengths
        // validated above; fmt/mode are valid kernel ids; stream = NULL
        // (default stream). The C side re-validates.
        let rc = unsafe {
            bn_cuda_gemv_host(
                fmt.as_c_fmt(),
                w.as_ptr(),
                w.len(),
                x.as_ptr(),
                y.as_mut_ptr(),
                n_out,
                n_in,
                mode,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn free_vram() -> io::Result<(u64, u64)> {
        let mut free = 0u64;
        let mut total = 0u64;
        // SAFETY: two caller-owned u64 out-params; the C side only writes
        // through them on success.
        let rc = unsafe { bn_cuda_mem_get_info(&mut free, &mut total) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok((free, total))
    }

    // ---- pooled scratch (device) ----

    /// Pooled device scratch buffers for the resident-GEMV path. Guarded by
    /// one global mutex (the engine's forward is single-threaded; concurrent
    /// callers serialize — GPU work is one-at-a-time by policy anyway).
    struct Scratch {
        /// raw f32 activation staging (H2D target for x)
        x: (usize, usize),
        /// quantized activations
        act: (usize, usize),
        /// f32 outputs (D2H source)
        y: (usize, usize),
    }

    static SCRATCH: OnceLock<Mutex<Scratch>> = OnceLock::new();

    fn scratch() -> &'static Mutex<Scratch> {
        SCRATCH.get_or_init(|| {
            Mutex::new(Scratch {
                x: (0, 0),
                act: (0, 0),
                y: (0, 0),
            })
        })
    }

    /// Ensure `slot` has >= `need` bytes; realloc (free+malloc) when not.
    /// `slot` is (ptr, cap) in the locked Scratch.
    ///
    /// # Safety
    /// Caller holds the scratch mutex; `ptr` (when nonzero) was allocated by
    /// `bn_cuda_alloc` and not yet freed.
    unsafe fn ensure(slot: &mut (usize, usize), need: usize) -> io::Result<()> {
        if slot.1 >= need && need > 0 {
            return Ok(());
        }
        if slot.0 != 0 {
            // SAFETY: slot.0 is a live bn_cuda_alloc pointer under the lock.
            if unsafe { bn_cuda_free(slot.0 as *mut std::ffi::c_void) } != 0 {
                slot.0 = 0;
                slot.1 = 0;
                return Err(last_error());
            }
        }
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: p is an out-param; len > 0 checked by callers.
        if unsafe { bn_cuda_alloc(&mut p, need) } != 0 {
            slot.0 = 0;
            slot.1 = 0;
            return Err(last_error());
        }
        slot.0 = p as usize;
        slot.1 = need;
        Ok(())
    }

    pub fn upload(
        fmt: CudaFmt,
        n_rows: usize,
        n_cols: usize,
        w: &[u8],
    ) -> io::Result<DeviceTensor> {
        let t0 = Instant::now();
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: p is an out-param; w is caller-owned and `w.len()` bytes
        // (geometry validated by the caller). The C side re-validates.
        if unsafe { bn_cuda_alloc(&mut p, w.len()) } != 0 {
            return Err(last_error());
        }
        // SAFETY: p was just allocated with w.len() bytes; w outlives the call.
        if unsafe { bn_cuda_h2d(p, w.as_ptr() as *const std::ffi::c_void, w.len()) } != 0 {
            // SAFETY: p is the live allocation from the failed call path.
            unsafe { bn_cuda_free(p) };
            return Err(last_error());
        }
        let ns = t0.elapsed().as_nanos() as u64;
        super::STATS[super::ST_UPLOAD_NS].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        super::STATS[super::ST_H2D_BYTES]
            .fetch_add(w.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let mut g = reg().lock().expect("cuda registry poisoned");
        let alloc_id = g.next_id;
        g.next_id += 1;
        g.allocs.insert(alloc_id, (p as usize, w.len(), 1));
        let tensor_id = g.next_id;
        g.next_id += 1;
        g.tensors.insert(
            tensor_id,
            TensorEntry {
                alloc: alloc_id,
                off: 0,
                len: w.len(),
                fmt,
                n_rows,
                n_cols,
                refs: 1,
            },
        );
        Ok(DeviceTensor { id: tensor_id })
    }

    pub fn slice(id: u64, row0: usize, nrows: usize) -> io::Result<DeviceTensor> {
        let mut g = reg().lock().expect("cuda registry poisoned");
        let Some(&entry) = g.tensors.get(&id) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "slice: dead device-tensor handle",
            ));
        };
        let rb = entry.fmt.row_bytes(entry.n_cols);
        let start = entry
            .off
            .checked_add(row0.checked_mul(rb).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "slice: row offset overflow")
            })?)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "slice: offset overflow"))?;
        let len = nrows
            .checked_mul(rb)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "slice: length overflow"))?;
        if start + len > entry.off + entry.len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "slice: rows [{row0}, {}) beyond {} rows",
                    row0 + nrows,
                    entry.n_rows
                ),
            ));
        }
        if let Some((_, _, refs)) = g.allocs.get_mut(&entry.alloc) {
            *refs += 1;
        }
        let id = g.next_id;
        g.next_id += 1;
        g.tensors.insert(
            id,
            TensorEntry {
                alloc: entry.alloc,
                off: start,
                len,
                fmt: entry.fmt,
                n_rows: nrows,
                n_cols: entry.n_cols,
                refs: 1,
            },
        );
        Ok(DeviceTensor { id })
    }

    pub fn tensor_meta(id: u64) -> Option<TensorMeta> {
        let g = reg().lock().expect("cuda registry poisoned");
        let e = g.tensors.get(&id)?;
        let (ptr, _, _) = *g.allocs.get(&e.alloc)?;
        Some(TensorMeta {
            ptr: ptr + e.off,
            fmt: e.fmt,
            n_rows: e.n_rows,
            n_cols: e.n_cols,
        })
    }

    pub fn release(id: u64) {
        let mut g = reg().lock().expect("cuda registry poisoned");
        // tensor-entry refcount: the entry (and its allocation ref) is only
        // released when the LAST DeviceTensor handle for it drops. Clones
        // share one entry (retain/release pair) — releasing per-handle would
        // kill the entry out from under live clones (the dead-handle bug
        // caught by replay2 --incr's second forward).
        let Some(entry) = g.tensors.get_mut(&id) else {
            return;
        };
        entry.refs = entry.refs.saturating_sub(1);
        if entry.refs > 0 {
            return;
        }
        let Some(entry) = g.tensors.remove(&id) else {
            return;
        };
        if let Some((ptr, _, refs)) = g.allocs.get_mut(&entry.alloc) {
            *refs = refs.saturating_sub(1);
            if *refs == 0 {
                // SAFETY: this allocation's refcount hit zero; no other tensor
                // view references it (every view holds a ref).
                unsafe { bn_cuda_free(*ptr as *mut std::ffi::c_void) };
                g.allocs.remove(&entry.alloc);
            }
        }
    }

    pub fn retain(id: u64) {
        let mut g = reg().lock().expect("cuda registry poisoned");
        if let Some(e) = g.tensors.get_mut(&id) {
            e.refs = e.refs.saturating_add(1);
        }
    }

    pub fn resident_count() -> usize {
        reg().lock().expect("cuda registry poisoned").tensors.len()
    }

    pub fn debug_quant_act(fmt: CudaFmt, x: &[f32]) -> io::Result<Vec<u8>> {
        let n_in = x.len();
        let be = fmt.block_elems();
        if n_in == 0 || !n_in.is_multiple_of(be) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("debug_quant_act: n_in {n_in} not a multiple of block_elems {be}"),
            ));
        }
        // SAFETY: bn_cuda_quant_act_bytes is a pure size function.
        let act_bytes = unsafe { bn_cuda_quant_act_bytes(fmt.as_c_fmt(), n_in) };
        if act_bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "debug_quant_act: bad fmt sizing",
            ));
        }
        let mut dev: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: dev is an out-param; act_bytes > 0.
        if unsafe { bn_cuda_alloc(&mut dev, act_bytes) } != 0 {
            return Err(last_error());
        }
        // SAFETY: dev holds act_bytes bytes; x is caller-owned f32[n_in];
        // the C side validates + synchronizes before returning.
        let rc = unsafe {
            bn_cuda_quant_act(fmt.as_c_fmt(), x.as_ptr(), dev, n_in, std::ptr::null_mut())
        };
        if rc != 0 {
            // SAFETY: dev is the live allocation from the failed call path.
            unsafe { bn_cuda_free(dev) };
            return Err(last_error());
        }
        let mut out = vec![0u8; act_bytes];
        // SAFETY: dev holds act_bytes initialized bytes; out is caller-owned.
        let rc2 = unsafe { bn_cuda_d2h(out.as_mut_ptr() as *mut std::ffi::c_void, dev, act_bytes) };
        // SAFETY: dev is the live allocation; freeing after the copy.
        unsafe { bn_cuda_free(dev) };
        if rc2 != 0 {
            return Err(last_error());
        }
        Ok(out)
    }

    pub fn gemv_resident(meta: TensorMeta, x: &[f32], y: &mut [f32], mode: i32) -> io::Result<()> {
        let n_in = meta.n_cols;
        let n_out = meta.n_rows;
        let be = meta.fmt.block_elems();
        if x.len() != n_in || y.len() != n_out {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "gemv: x/y geometry {}x{} != tensor {n_out}x{n_in}",
                    y.len(),
                    x.len()
                ),
            ));
        }
        if n_in == 0 || !n_in.is_multiple_of(be) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("gemv: n_in {n_in} not a multiple of block_elems {be}"),
            ));
        }
        let x_bytes = n_in * 4;
        let act_bytes = {
            // SAFETY: bn_cuda_quant_act_bytes is a pure size function.
            unsafe { bn_cuda_quant_act_bytes(meta.fmt.as_c_fmt(), n_in) }
        };
        let y_bytes = n_out * 4;
        if act_bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gemv: bad fmt scratch sizing",
            ));
        }

        let mut g = scratch().lock().expect("cuda scratch poisoned");
        // SAFETY: the scratch mutex is held; slot pointers are live
        // bn_cuda_alloc pointers or null; needs > 0 checked above.
        unsafe {
            ensure(&mut g.x, x_bytes)?;
            ensure(&mut g.act, act_bytes)?;
            ensure(&mut g.y, y_bytes)?;

            let t0 = Instant::now();
            if bn_cuda_h2d(
                g.x.0 as *mut std::ffi::c_void,
                x.as_ptr() as *const std::ffi::c_void,
                x_bytes,
            ) != 0
            {
                return Err(last_error());
            }
            super::STATS[super::ST_H2D_NS].fetch_add(
                t0.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            super::STATS[super::ST_H2D_BYTES]
                .fetch_add(x_bytes as u64, std::sync::atomic::Ordering::Relaxed);

            let t1 = Instant::now();
            if bn_cuda_quant_act_dev(
                meta.fmt.as_c_fmt(),
                g.x.0 as *const f32,
                g.act.0 as *mut std::ffi::c_void,
                n_in,
                std::ptr::null_mut(),
            ) != 0
            {
                return Err(last_error());
            }
            super::STATS[super::ST_QUANT_NS].fetch_add(
                t1.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );

            let t2 = Instant::now();
            if bn_cuda_gemv_dev(
                meta.fmt.as_c_fmt(),
                meta.ptr as *const std::ffi::c_void,
                g.act.0 as *const std::ffi::c_void,
                g.y.0 as *mut std::ffi::c_void,
                n_out,
                n_in,
                mode,
                std::ptr::null_mut(),
            ) != 0
            {
                return Err(last_error());
            }
            super::STATS[super::ST_GEMV_NS].fetch_add(
                t2.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );

            let t3 = Instant::now();
            if bn_cuda_d2h(
                y.as_mut_ptr() as *mut std::ffi::c_void,
                g.y.0 as *const std::ffi::c_void,
                y_bytes,
            ) != 0
            {
                return Err(last_error());
            }
            super::STATS[super::ST_D2H_NS].fetch_add(
                t3.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            super::STATS[super::ST_D2H_BYTES]
                .fetch_add(y_bytes as u64, std::sync::atomic::Ordering::Relaxed);
        }
        super::STATS[super::ST_CALLS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    // ---- N3-1 Step 3: fused sub-block primitives (DenseStream) ----
    //
    // All take/return raw handles as `usize` (never a raw-pointer type) —
    // the unsafe boundary stays inside these fns; DenseStream (above) is
    // safe code. The C side re-validates every pointer/length.

    pub fn stream_create(out: &mut usize) -> io::Result<()> {
        let mut s: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `s` is an out-param; the C side writes a fresh stream only
        // on success.
        if unsafe { bn_cuda_stream_create(&mut s) } != 0 {
            return Err(last_error());
        }
        *out = s as usize;
        Ok(())
    }

    pub fn stream_destroy(s: usize) -> io::Result<()> {
        if s == 0 {
            return Ok(());
        }
        // SAFETY: `s` is the DenseStream's own stream, dropped exactly once.
        if unsafe { bn_cuda_stream_destroy(s as *mut std::ffi::c_void) } != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn stream_sync(s: usize) -> io::Result<()> {
        // SAFETY: `s` is a live stream handle owned by the caller.
        if unsafe { bn_cuda_stream_sync(s as *mut std::ffi::c_void) } != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn event_create(out: &mut u64) -> io::Result<()> {
        let mut ev: u64 = 0;
        // SAFETY: `ev` is an out-param; the C side writes a fresh event only
        // on success.
        if unsafe { bn_cuda_event_create(&mut ev) } != 0 {
            return Err(last_error());
        }
        *out = ev;
        Ok(())
    }

    pub fn event_record(ev: u64, s: usize) -> io::Result<()> {
        // SAFETY: `ev` is the DenseStream's own event; `s` its live stream.
        if unsafe { bn_cuda_event_record(ev, s as *mut std::ffi::c_void) } != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    /// 1 = complete, 0 = pending, Err = driver error (the caller falls back
    /// to a blocking sync).
    pub fn event_query(ev: u64) -> io::Result<bool> {
        // SAFETY: `ev` is the DenseStream's own event.
        match unsafe { bn_cuda_event_query(ev) } {
            1 => Ok(true),
            0 => Ok(false),
            _ => Err(last_error()),
        }
    }

    pub fn event_destroy(ev: u64) -> io::Result<()> {
        if ev == 0 {
            return Ok(());
        }
        // SAFETY: `ev` is dropped exactly once (Drop runs once).
        if unsafe { bn_cuda_event_destroy(ev) } != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn h2d_async(dev: usize, host: usize, len: usize, s: usize) -> io::Result<()> {
        // SAFETY: `dev` is a live bn_cuda_alloc pointer of >= len bytes and
        // `host` a live pinned buffer of >= len bytes, both owned by the
        // caller; the C side re-validates.
        if unsafe {
            bn_cuda_h2d_async(
                dev as *mut std::ffi::c_void,
                host as *const std::ffi::c_void,
                len,
                s as *mut std::ffi::c_void,
            )
        } != 0
        {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn d2h_async(host: usize, dev: usize, len: usize, s: usize) -> io::Result<()> {
        // SAFETY: `host` is a live pinned buffer of >= len bytes and `dev` a
        // live bn_cuda_alloc pointer of >= len bytes, both caller-owned.
        if unsafe {
            bn_cuda_d2h_async(
                host as *mut std::ffi::c_void,
                dev as *const std::ffi::c_void,
                len,
                s as *mut std::ffi::c_void,
            )
        } != 0
        {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn free_pinned(p: usize) -> io::Result<()> {
        if p == 0 {
            return Ok(());
        }
        // SAFETY: `p` is a live cudaMallocHost pointer owned by the caller.
        if unsafe { bn_cuda_free_pinned(p as *mut std::ffi::c_void) } != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn free_dev(p: usize) -> io::Result<()> {
        if p == 0 {
            return Ok(());
        }
        // SAFETY: `p` is a live bn_cuda_alloc pointer owned by the caller.
        if unsafe { bn_cuda_free(p as *mut std::ffi::c_void) } != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    /// Ensure `slot` (ptr, cap) has >= `need` bytes; free+realloc when not.
    /// Safe wrapper over the scratch pool's ensure (no external lock:
    /// DenseStream is only touched under the global dense-stream mutex).
    pub fn ensure_pinned(slot: &mut (usize, usize), need: usize) -> io::Result<()> {
        if slot.1 >= need && need > 0 {
            return Ok(());
        }
        if slot.0 != 0 {
            free_pinned(slot.0)?;
            slot.0 = 0;
            slot.1 = 0;
        }
        // SAFETY: bn_cuda_alloc_pinned returns a fresh pinned pointer or NULL.
        let p = unsafe { bn_cuda_alloc_pinned(need) };
        if p.is_null() {
            return Err(last_error());
        }
        slot.0 = p as usize;
        slot.1 = need;
        Ok(())
    }

    /// Device-memory twin of [`ensure_pinned`].
    pub fn ensure_dev(slot: &mut (usize, usize), need: usize) -> io::Result<()> {
        if slot.1 >= need && need > 0 {
            return Ok(());
        }
        if slot.0 != 0 {
            free_dev(slot.0)?;
            slot.0 = 0;
            slot.1 = 0;
        }
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `p` is an out-param; need > 0 checked by callers.
        if unsafe { bn_cuda_alloc(&mut p, need) } != 0 {
            return Err(last_error());
        }
        slot.0 = p as usize;
        slot.1 = need;
        Ok(())
    }

    pub fn quant_act_bytes(fmt: CudaFmt, n_in: usize) -> usize {
        // SAFETY: pure size function (no pointers).
        unsafe { bn_cuda_quant_act_bytes(fmt.as_c_fmt(), n_in) }
    }

    pub fn quant_act_dev(
        fmt: CudaFmt,
        dev_x: usize,
        dev_act: usize,
        n_in: usize,
        stream: usize,
    ) -> io::Result<()> {
        // SAFETY: `dev_x`/`dev_act` are live caller-owned device pointers
        // sized for `n_in` (validated by the DenseStream caller); the C side
        // re-validates and enqueues on `stream` WITHOUT synchronizing.
        if unsafe {
            bn_cuda_quant_act_dev(
                fmt.as_c_fmt(),
                dev_x as *const f32,
                dev_act as *mut std::ffi::c_void,
                n_in,
                stream as *mut std::ffi::c_void,
            )
        } != 0
        {
            return Err(last_error());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_dev(
        fmt: CudaFmt,
        dev_w: usize,
        dev_act: usize,
        dev_y: usize,
        n_out: usize,
        n_in: usize,
        mode: i32,
        stream: usize,
    ) -> io::Result<()> {
        // SAFETY: `dev_w` is the resident weight (registry-owned, >= the
        // format's row bytes), `dev_act`/`dev_y` live caller-owned device
        // pointers sized for n_in/n_out; the C side re-validates and
        // enqueues on `stream` WITHOUT synchronizing.
        if unsafe {
            bn_cuda_gemv_dev(
                fmt.as_c_fmt(),
                dev_w as *const std::ffi::c_void,
                dev_act as *const std::ffi::c_void,
                dev_y as *mut std::ffi::c_void,
                n_out,
                n_in,
                mode,
                stream as *mut std::ffi::c_void,
            )
        } != 0
        {
            return Err(last_error());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_multi_dev(
        fmt: CudaFmt,
        dev_w: usize,
        dev_act: usize,
        dev_y: usize,
        n_out: usize,
        n_in: usize,
        m: usize,
        mode: i32,
        stream: usize,
    ) -> io::Result<()> {
        // SAFETY: same ownership contract as gemv_dev; dev_act holds m
        // contiguous quantized activations, dev_y is [m][n_out].
        if unsafe {
            bn_cuda_gemv_multi_dev(
                fmt.as_c_fmt(),
                dev_w as *const std::ffi::c_void,
                dev_act as *const std::ffi::c_void,
                dev_y as *mut std::ffi::c_void,
                n_out,
                n_in,
                m as i32,
                mode,
                stream as *mut std::ffi::c_void,
            )
        } != 0
        {
            return Err(last_error());
        }
        Ok(())
    }

    // ---- N2-2 Step 3: streamed-prefill prototype (bn_stream.cu) ----

    /// The stream lib object was NOT compiled (bn_stream.cu missing/failed):
    /// honest Unsupported degradation; the GEMV pack is unaffected.
    #[cfg(not(beast_ffi_cuda_stream))]
    pub mod stream {
        use super::super::{CudaFmt, StreamH2dBench, StreamSession, StreamTrial};
        use std::io;

        pub fn available() -> bool {
            false
        }

        fn unsupported() -> io::Error {
            io::Error::new(
                io::ErrorKind::Unsupported,
                "streamed-prefill prototype lib not built (bn_stream.cu)",
            )
        }

        pub fn session_new(
            _m: usize,
            _k: usize,
            _n: usize,
            _n_blocks: usize,
            _block_bytes: usize,
        ) -> io::Result<StreamSession> {
            Err(unsupported())
        }

        pub fn run_trial(_ptr: usize) -> io::Result<StreamTrial> {
            Err(unsupported())
        }

        pub fn vram_bytes(_ptr: usize) -> u64 {
            0
        }

        pub fn cublas_version(_ptr: usize) -> u32 {
            0
        }

        pub fn session_destroy(_ptr: usize) {}

        pub fn h2d_bench(
            _block_bytes: usize,
            _total_bytes: usize,
            _trials: usize,
        ) -> io::Result<StreamH2dBench> {
            Err(unsupported())
        }

        pub fn fast_gemm_available() -> bool {
            false
        }

        pub fn fast_gemm_create() -> io::Result<usize> {
            Err(unsupported())
        }

        pub fn fast_gemm_destroy(_g: usize) {}

        #[allow(clippy::too_many_arguments)]
        pub fn fast_gemm_run(
            _g: usize,
            _fmt: CudaFmt,
            _dev_w: usize,
            _dev_x: usize,
            _dev_y: usize,
            _n_out: usize,
            _n_in: usize,
            _m: usize,
            _stream: usize,
        ) -> io::Result<()> {
            Err(unsupported())
        }
    }

    #[cfg(beast_ffi_cuda_stream)]
    pub mod stream {
        use super::super::{CudaFmt, StreamH2dBench, StreamSession, StreamTrial};
        use std::ffi::CStr;
        use std::io;

        /// Mirror of the C `bn_stream_trial` (bn_stream.h): 4 timing doubles
        /// + checksum double + int flag.
        #[repr(C)]
        struct StreamTrialC {
            h2d_ms: f64,
            dequant_ms: f64,
            gemm_ms: f64,
            overlap_ms: f64,
            gemm_checksum: f64,
            dma_bytes_exact: i32,
        }

        extern "C" {
            fn bn_stream_available() -> i32;
            fn bn_stream_last_error() -> *const std::os::raw::c_char;
            fn bn_stream_session_create(
                m: i32,
                k: i32,
                n: i32,
                n_blocks: i32,
                block_bytes: usize,
                out: *mut *mut std::ffi::c_void,
            ) -> i32;
            fn bn_stream_session_run_trial(
                s: *mut std::ffi::c_void,
                trial: *mut StreamTrialC,
            ) -> i32;
            fn bn_stream_session_vram_bytes(s: *const std::ffi::c_void) -> u64;
            fn bn_stream_session_cublas_version(s: *const std::ffi::c_void) -> i32;
            fn bn_stream_session_destroy(s: *mut std::ffi::c_void);
            fn bn_fast_gemm_available() -> i32;
            fn bn_fast_gemm_create(out: *mut *mut std::ffi::c_void) -> i32;
            fn bn_fast_gemm_destroy(g: *mut std::ffi::c_void);
            fn bn_fast_gemm_run(
                g: *mut std::ffi::c_void,
                fmt: i32,
                dev_w: *const std::ffi::c_void,
                dev_x: *const f32,
                dev_y: *mut f32,
                n_out: usize,
                n_in: usize,
                m: i32,
                stream: *mut std::ffi::c_void,
            ) -> i32;
            #[allow(clippy::too_many_arguments)]
            fn bn_h2d_bench(
                block_bytes: usize,
                total_bytes: usize,
                trials: i32,
                ms_out: *mut f64,
                gbps_out: *mut f64,
                exact_out: *mut i32,
            ) -> i32;
        }

        fn last_error() -> io::Error {
            // SAFETY: bn_stream_last_error returns a NUL-terminated
            // thread-local string valid until the next failing call on this
            // thread; copy it immediately.
            unsafe {
                let p = bn_stream_last_error();
                if p.is_null() {
                    io::Error::other("stream prototype failed (no message)")
                } else {
                    io::Error::other(CStr::from_ptr(p).to_string_lossy().into_owned())
                }
            }
        }

        pub fn available() -> bool {
            // SAFETY: no args; returns a cached probe result.
            unsafe { bn_stream_available() != 0 }
        }

        pub fn session_new(
            m: usize,
            k: usize,
            n: usize,
            n_blocks: usize,
            block_bytes: usize,
        ) -> io::Result<StreamSession> {
            let to_i32 = |v: usize, name: &str| -> io::Result<i32> {
                i32::try_from(v).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("{name} {v} exceeds the C int range"),
                    )
                })
            };
            let (m, k, n, n_blocks) = (
                to_i32(m, "m")?,
                to_i32(k, "k")?,
                to_i32(n, "n")?,
                to_i32(n_blocks, "n_blocks")?,
            );
            let mut out: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: `out` is an out-param; the C side validates every
            // dimension/geometry and only writes through `out` on success.
            let rc = unsafe { bn_stream_session_create(m, k, n, n_blocks, block_bytes, &mut out) };
            if rc != 0 {
                return Err(last_error());
            }
            Ok(StreamSession { ptr: out as usize })
        }

        pub fn run_trial(ptr: usize) -> io::Result<StreamTrial> {
            let mut c = StreamTrialC {
                h2d_ms: 0.0,
                dequant_ms: 0.0,
                gemm_ms: 0.0,
                overlap_ms: 0.0,
                gemm_checksum: 0.0,
                dma_bytes_exact: 0,
            };
            // SAFETY: `ptr` is a live session pointer (StreamSession owns it;
            // single-threaded by policy); `c` is a caller-owned, zeroed
            // repr(C) mirror of the C trial struct; the C side validates.
            let rc = unsafe { bn_stream_session_run_trial(ptr as *mut std::ffi::c_void, &mut c) };
            if rc != 0 {
                return Err(last_error());
            }
            Ok(StreamTrial {
                h2d_ms: c.h2d_ms,
                dequant_ms: c.dequant_ms,
                gemm_ms: c.gemm_ms,
                overlap_ms: c.overlap_ms,
                gemm_checksum: c.gemm_checksum,
                dma_bytes_exact: c.dma_bytes_exact != 0,
            })
        }

        pub fn vram_bytes(ptr: usize) -> u64 {
            // SAFETY: `ptr` is a live session pointer; the C side only reads
            // its own tracked counter.
            unsafe { bn_stream_session_vram_bytes(ptr as *const std::ffi::c_void) }
        }

        pub fn cublas_version(ptr: usize) -> u32 {
            // SAFETY: `ptr` is a live session pointer; the C side reads its
            // own cached version int.
            unsafe { bn_stream_session_cublas_version(ptr as *const std::ffi::c_void) as u32 }
        }

        pub fn session_destroy(ptr: usize) {
            if ptr == 0 {
                return;
            }
            // SAFETY: `ptr` is the session's own pointer, dropped exactly
            // once (Drop runs once); the C side frees everything and is
            // NULL-safe.
            unsafe { bn_stream_session_destroy(ptr as *mut std::ffi::c_void) };
        }

        pub fn h2d_bench(
            block_bytes: usize,
            total_bytes: usize,
            trials: usize,
        ) -> io::Result<StreamH2dBench> {
            let trials_i = i32::try_from(trials).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "trials exceeds the C int range",
                )
            })?;
            let mut ms = vec![0.0f64; trials];
            let mut gbps = vec![0.0f64; trials];
            let mut exact = 0i32;
            // SAFETY: `ms`/`gbps` are caller-owned vectors of exactly
            // `trials` f64s; `exact` is a caller-owned i32; the C side
            // validates the sizes/caps and only writes within `trials`.
            let rc = unsafe {
                bn_h2d_bench(
                    block_bytes,
                    total_bytes,
                    trials_i,
                    ms.as_mut_ptr(),
                    gbps.as_mut_ptr(),
                    &mut exact,
                )
            };
            if rc != 0 {
                return Err(last_error());
            }
            Ok(StreamH2dBench {
                ms,
                gbps,
                dma_bytes_exact: exact != 0,
            })
        }

        /// Pass 3C fast GEMM availability (cuBLAS delay-load probe).
        pub fn fast_gemm_available() -> bool {
            // SAFETY: no args; cached probe result.
            unsafe { bn_fast_gemm_available() != 0 }
        }

        pub fn fast_gemm_create() -> io::Result<usize> {
            let mut out: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: `out` is an out-param; C side writes it only on success.
            if unsafe { bn_fast_gemm_create(&mut out) } != 0 {
                return Err(last_error());
            }
            Ok(out as usize)
        }

        pub fn fast_gemm_destroy(g: usize) {
            if g != 0 {
                // SAFETY: handle created by fast_gemm_create, destroyed once.
                unsafe { bn_fast_gemm_destroy(g as *mut std::ffi::c_void) };
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn fast_gemm_run(
            g: usize,
            fmt: CudaFmt,
            dev_w: usize,
            dev_x: usize,
            dev_y: usize,
            n_out: usize,
            n_in: usize,
            m: usize,
            stream: usize,
        ) -> io::Result<()> {
            // SAFETY: caller-owned device pointers sized for the geometry
            // (validated by the DenseStream caller); C side re-validates.
            if unsafe {
                bn_fast_gemm_run(
                    g as *mut std::ffi::c_void,
                    fmt.as_c_fmt(),
                    dev_w as *const std::ffi::c_void,
                    dev_x as *const f32,
                    dev_y as *mut f32,
                    n_out,
                    n_in,
                    m as i32,
                    stream as *mut std::ffi::c_void,
                )
            } != 0
            {
                return Err(last_error());
            }
            Ok(())
        }
    }
}

#[cfg(not(beast_ffi_cuda))]
mod imp {
    use super::{CudaFmt, DeviceTensor, TensorMeta};
    use std::io;

    pub fn have_device() -> bool {
        false
    }

    pub fn gemv(
        _fmt: CudaFmt,
        _w: &[u8],
        _x: &[f32],
        _y: &mut [f32],
        _mode: i32,
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built; use the scalar quant matmul path",
        ))
    }

    pub fn free_vram() -> io::Result<(u64, u64)> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built; no device memory info",
        ))
    }

    pub fn upload(
        _fmt: CudaFmt,
        _n_rows: usize,
        _n_cols: usize,
        _w: &[u8],
    ) -> io::Result<DeviceTensor> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built; cannot upload device weights",
        ))
    }

    pub fn slice(_id: u64, _row0: usize, _nrows: usize) -> io::Result<DeviceTensor> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built",
        ))
    }

    pub fn tensor_meta(_id: u64) -> Option<TensorMeta> {
        None
    }

    pub fn release(_id: u64) {}

    pub fn retain(_id: u64) {}

    pub fn resident_count() -> usize {
        0
    }

    pub fn debug_quant_act(_fmt: CudaFmt, _x: &[f32]) -> io::Result<Vec<u8>> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built",
        ))
    }

    pub fn gemv_resident(
        _meta: TensorMeta,
        _x: &[f32],
        _y: &mut [f32],
        _mode: i32,
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built",
        ))
    }

    // N3-1 Step 3: fused sub-block primitives — honest Unsupported on the
    // stub (the engine never reaches fusion without a device: no resident
    // tensors exist, so DenseStream is never created).
    pub fn stream_create(_out: &mut usize) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built; no stream",
        ))
    }
    pub fn stream_destroy(_s: usize) -> io::Result<()> {
        Ok(())
    }
    pub fn event_create(_out: &mut u64) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built; no event",
        ))
    }
    pub fn event_record(_ev: u64, _s: usize) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built",
        ))
    }
    pub fn event_query(_ev: u64) -> io::Result<bool> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built",
        ))
    }
    pub fn event_destroy(_ev: u64) -> io::Result<()> {
        Ok(())
    }
    pub fn stream_sync(_s: usize) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built",
        ))
    }
    pub fn h2d_async(_dev: usize, _host: usize, _len: usize, _s: usize) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built",
        ))
    }
    pub fn d2h_async(_host: usize, _dev: usize, _len: usize, _s: usize) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built",
        ))
    }
    pub fn free_pinned(_p: usize) -> io::Result<()> {
        Ok(())
    }
    pub fn free_dev(_p: usize) -> io::Result<()> {
        Ok(())
    }
    pub fn ensure_pinned(_slot: &mut (usize, usize), _need: usize) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built",
        ))
    }
    pub fn ensure_dev(_slot: &mut (usize, usize), _need: usize) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built",
        ))
    }
    pub fn quant_act_bytes(_fmt: CudaFmt, _n_in: usize) -> usize {
        0
    }
    pub fn quant_act_dev(
        _fmt: CudaFmt,
        _dev_x: usize,
        _dev_act: usize,
        _n_in: usize,
        _stream: usize,
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built",
        ))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_dev(
        _fmt: CudaFmt,
        _dev_w: usize,
        _dev_act: usize,
        _dev_y: usize,
        _n_out: usize,
        _n_in: usize,
        _mode: i32,
        _stream: usize,
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_multi_dev(
        _fmt: CudaFmt,
        _dev_w: usize,
        _dev_act: usize,
        _dev_y: usize,
        _n_out: usize,
        _n_in: usize,
        _m: usize,
        _mode: i32,
        _stream: usize,
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CUDA kernel lib not built",
        ))
    }

    pub mod stream {
        // super::super = the cuda.rs root (this stub mod is nested inside the
        // no-CUDA-lib `mod imp`; the types live at the crate-root cuda module —
        // same path the built-lib imp::stream uses). Latent bug fixed 2026-12-22:
        // `super::` only resolved when the CUDA lib build FAILED (the stub is
        // cfg(not(beast_ffi_cuda))), which never happened on this host until a
        // kernel edit broke the nvcc step.
        use super::super::{StreamH2dBench, StreamSession, StreamTrial};
        use std::io;

        pub fn available() -> bool {
            false
        }

        fn unsupported() -> io::Error {
            io::Error::new(
                io::ErrorKind::Unsupported,
                "CUDA kernel lib not built; streamed-prefill prototype unavailable",
            )
        }

        pub fn session_new(
            _m: usize,
            _k: usize,
            _n: usize,
            _n_blocks: usize,
            _block_bytes: usize,
        ) -> io::Result<StreamSession> {
            Err(unsupported())
        }

        pub fn run_trial(_ptr: usize) -> io::Result<StreamTrial> {
            Err(unsupported())
        }

        pub fn vram_bytes(_ptr: usize) -> u64 {
            0
        }

        pub fn cublas_version(_ptr: usize) -> u32 {
            0
        }

        pub fn session_destroy(_ptr: usize) {}

        pub fn h2d_bench(
            _block_bytes: usize,
            _total_bytes: usize,
            _trials: usize,
        ) -> io::Result<StreamH2dBench> {
            Err(unsupported())
        }
    }
}

#[cfg(test)]
mod multi_tests {
    use super::*;

    fn lcg_bytes(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 24) & 0xff) as u8
            })
            .collect()
    }

    /// Pass 3C fast Tensor Core GEMM vs exact per-token GEMV: cosine
    /// >= 0.9999, no NaN/Inf, bounded max_abs/rel_l2 (FP16 rounding).
    #[test]
    fn fast_gemm_matches_exact_gemv_within_fp16_tolerance() {
        if !have_device() || !imp::stream::fast_gemm_available() {
            return;
        }
        for fmt in [
            CudaFmt::F32,
            CudaFmt::BF16,
            CudaFmt::Q8_0,
            CudaFmt::Q6_K,
            CudaFmt::Q5_K,
        ] {
            for &m in &[4usize, 16, 33, 64, 128] {
                let (n_out, n_in) = (512usize, 5120usize);
                let rb = fmt.row_bytes(n_in);
                let w: Vec<u8> = match fmt {
                    CudaFmt::F32 => {
                        let mut v = Vec::with_capacity(n_out * n_in * 4);
                        for i in 0..n_out * n_in {
                            v.extend_from_slice(&((((i % 7) as f32 - 3.0) * 0.25).to_le_bytes()));
                        }
                        v
                    }
                    CudaFmt::BF16 => {
                        let mut v = Vec::with_capacity(n_out * n_in * 2);
                        for i in 0..n_out * n_in {
                            v.extend_from_slice(
                                &((((i % 7) as f32 - 3.0) * 0.25).to_bits().to_le_bytes()[2..]),
                            );
                        }
                        v
                    }
                    _ => {
                        let mut v = vec![0u8; n_out * rb];
                        for (i, b) in v.iter_mut().enumerate() {
                            *b = ((i * 37) % 61) as u8;
                        }
                        // Bound scale fields so random bytes stay finite.
                        for blk in v.chunks_exact_mut(rb / (n_in / fmt.block_elems())) {
                            match fmt {
                                CudaFmt::Q8_0 => {
                                    blk[0..2].copy_from_slice(&0.5f32.to_bits().to_le_bytes()[2..]);
                                }
                                CudaFmt::Q6_K => {
                                    blk[208..210]
                                        .copy_from_slice(&0.5f32.to_bits().to_le_bytes()[2..]);
                                }
                                CudaFmt::Q5_K => {
                                    blk[0..2].copy_from_slice(&0.5f32.to_bits().to_le_bytes()[2..]);
                                    blk[2..4]
                                        .copy_from_slice(&0.25f32.to_bits().to_le_bytes()[2..]);
                                }
                                _ => {}
                            }
                        }
                        v
                    }
                };
                let tensor = DeviceTensor::upload(fmt, n_out, n_in, &w).unwrap();
                let meta = imp::tensor_meta(tensor.id).expect("tensor meta");
                let xs: Vec<f32> = (0..m * n_in)
                    .map(|i| (((i * 37) % 23) as f32 - 11.0) * 0.05)
                    .collect();
                let mut stream = 0usize;
                imp::stream_create(&mut stream).unwrap();
                let mut x_dev = (0usize, 0usize);
                imp::ensure_dev(&mut x_dev, m * n_in * 4).unwrap();
                let mut x_pin = (0usize, 0usize);
                imp::ensure_pinned(&mut x_pin, m * n_in * 4).unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        xs.as_ptr() as *const u8,
                        x_pin.0 as *mut u8,
                        m * n_in * 4,
                    );
                }
                imp::h2d_async(x_dev.0, x_pin.0, m * n_in * 4, stream).unwrap();
                let mut y_fast = (0usize, 0usize);
                imp::ensure_dev(&mut y_fast, m * n_out * 4).unwrap();
                let g = imp::stream::fast_gemm_create().unwrap();
                imp::stream::fast_gemm_run(
                    g, fmt, meta.ptr, x_dev.0, y_fast.0, n_out, n_in, m, stream,
                )
                .unwrap();
                imp::stream_sync(stream).unwrap();
                let mut y_pin = (0usize, 0usize);
                imp::ensure_pinned(&mut y_pin, m * n_out * 4).unwrap();
                imp::d2h_async(y_pin.0, y_fast.0, m * n_out * 4, stream).unwrap();
                imp::stream_sync(stream).unwrap();
                let got: Vec<f32> = unsafe {
                    std::slice::from_raw_parts(y_pin.0 as *const f32, m * n_out).to_vec()
                };
                imp::stream::fast_gemm_destroy(g);
                // Reference: exact per-token gemv via DeviceTensor.
                let mut max_abs = 0.0f32;
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for t in 0..m {
                    let mut want = vec![0.0f32; n_out];
                    tensor
                        .gemv(&xs[t * n_in..(t + 1) * n_in], &mut want)
                        .unwrap();
                    for (a, b) in got[t * n_out..(t + 1) * n_out].iter().zip(want.iter()) {
                        assert!(a.is_finite() && b.is_finite(), "{fmt:?} m={m} non-finite");
                        max_abs = max_abs.max((a - b).abs());
                        dot += *a as f64 * *b as f64;
                        na += (*a as f64) * (*a as f64);
                        nb += (*b as f64) * (*b as f64);
                    }
                }
                let cos = dot / (na.sqrt() * nb.sqrt());
                let rel_l2 = ((na + nb - 2.0 * dot) / nb).sqrt();
                eprintln!("fast_gemm {fmt:?} m={m}: cos={cos} max_abs={max_abs} rel_l2={rel_l2}");
                assert!(cos >= 0.9999, "{fmt:?} m={m}: cos {cos} max_abs {max_abs}");
                assert!(
                    rel_l2 < 1e-2,
                    "{fmt:?} m={m}: rel_l2 {rel_l2} max_abs {max_abs}"
                );
            }
        }
    }

    #[test]
    fn fast_gemm_available_probe() {
        eprintln!("fast_gemm_available={}", imp::stream::fast_gemm_available());
        if imp::stream::fast_gemm_available() {
            let g = imp::stream::fast_gemm_create();
            eprintln!("fast_gemm_create ok={}", g.is_ok());
        }
    }

    /// DenseStream::run (multi path) vs per-item DeviceTensor::gemv,
    /// hc_fn shape (F32, n_in=20480, n_out=24, nt=33).
    #[test]
    fn dense_stream_run_multi_matches_gemv() {
        if !have_device() {
            return;
        }
        let (n_out, n_in, nt) = (24usize, 20480usize, 33usize);
        let mut w = Vec::with_capacity(n_out * n_in * 4);
        for i in 0..n_out * n_in {
            w.extend_from_slice(&((((i % 7) as f32 - 3.0) * 0.25).to_le_bytes()));
        }
        let tensor = DeviceTensor::upload(CudaFmt::F32, n_out, n_in, &w).unwrap();
        let xs: Vec<f32> = (0..nt * n_in)
            .map(|i| (((i * 37) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let mut outs_run: Vec<f32> = vec![0.0; nt * n_out];
        with_dense_stream(|s| {
            let items: Vec<Item> = (0..nt)
                .map(|t| Item {
                    w: &tensor,
                    x: &xs[t * n_in..(t + 1) * n_in],
                })
                .collect();
            let mut outs: Vec<&mut [f32]> = outs_run.chunks_mut(n_out).collect();
            s.run(&items, &mut outs)
        })
        .unwrap();
        for t in 0..nt {
            let mut want = vec![0.0f32; n_out];
            tensor
                .gemv(&xs[t * n_in..(t + 1) * n_in], &mut want)
                .unwrap();
            assert_eq!(
                &outs_run[t * n_out..(t + 1) * n_out],
                &want[..],
                "token {t}: DenseStream::run != gemv"
            );
        }
    }

    /// Bit-exact: gemv_multi_dev vs gemv_dev per token, EXACT.
    #[test]
    fn multi_dev_bit_exact_vs_single() {
        if !have_device() {
            return;
        }
        for (n_out, n_in, m) in [
            (17usize, 512usize, 4usize),
            (512usize, 5120usize, 4usize),
            (512usize, 5120usize, 3usize),
            (512usize, 5120usize, 2usize),
            (128usize, 2048usize, 4usize),
            (24usize, 20480usize, 16usize),
            (24usize, 20480usize, 2usize),
        ] {
            run_multi_case(n_out, n_in, m);
        }
    }

    fn run_multi_case(n_out: usize, n_in: usize, m: usize) {
        for fmt in [
            CudaFmt::F32,
            CudaFmt::BF16,
            CudaFmt::Q8_0,
            CudaFmt::Q5_K,
            CudaFmt::Q6_K,
        ] {
            if multi_tile(fmt, n_in) < m {
                continue; // shared budget: DenseStream falls back
            }
            let rb = fmt.row_bytes(n_in);
            let w: Vec<u8> = match fmt {
                CudaFmt::F32 => {
                    let mut v = Vec::with_capacity(n_out * n_in * 4);
                    for i in 0..n_out * n_in {
                        v.extend_from_slice(&((((i % 7) as f32 - 3.0) * 0.25).to_le_bytes()));
                    }
                    v
                }
                CudaFmt::BF16 => {
                    let mut v = Vec::with_capacity(n_out * n_in * 2);
                    for i in 0..n_out * n_in {
                        // small bf16 values via f32 bits >> 16
                        v.extend_from_slice(
                            &((((i % 7) as f32 - 3.0) * 0.25).to_bits().to_le_bytes()[2..]),
                        );
                    }
                    v
                }
                _ => lcg_bytes(n_out * rb, 1234),
            };
            let tensor = DeviceTensor::upload(fmt, n_out, n_in, &w).unwrap();
            let meta = imp::tensor_meta(tensor.id).expect("tensor meta");
            let mut stream = 0usize;
            imp::stream_create(&mut stream).unwrap();
            let act_bytes = imp::quant_act_bytes(fmt, n_in);
            let mut act_buf = (0usize, 0usize);
            imp::ensure_dev(&mut act_buf, m * act_bytes).unwrap();
            let mut y_multi = (0usize, 0usize);
            imp::ensure_dev(&mut y_multi, m * n_out * 4).unwrap();
            let mut y_single = (0usize, 0usize);
            imp::ensure_dev(&mut y_single, n_out * 4).unwrap();
            // Host inputs: stage into dev_x-like buffer via quant_act_dev
            // needs a DEVICE f32 source; use a pinned+dev copy via h2d.
            let xs: Vec<f32> = (0..m * n_in)
                .map(|i| (((i * 37) % 23) as f32 - 11.0) * 0.05)
                .collect();
            let mut x_dev = (0usize, 0usize);
            imp::ensure_dev(&mut x_dev, m * n_in * 4).unwrap();
            let mut x_pin = (0usize, 0usize);
            imp::ensure_pinned(&mut x_pin, m * n_in * 4).unwrap();
            // SAFETY: test-owned pinned/dev buffers sized above.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    xs.as_ptr() as *const u8,
                    x_pin.0 as *mut u8,
                    m * n_in * 4,
                );
            }
            imp::h2d_async(x_dev.0, x_pin.0, m * n_in * 4, stream).unwrap();
            for t in 0..m {
                imp::quant_act_dev(
                    fmt,
                    x_dev.0 + t * n_in * 4,
                    act_buf.0 + t * act_bytes,
                    n_in,
                    stream,
                )
                .unwrap();
            }
            imp::gemv_multi_dev(
                fmt, meta.ptr, act_buf.0, y_multi.0, n_out, n_in, m, MODE_EXACT, stream,
            )
            .unwrap();
            imp::stream_sync(stream).unwrap();
            // Read multi outputs back via pinned copy.
            let mut y_pin = (0usize, 0usize);
            imp::ensure_pinned(&mut y_pin, m * n_out * 4).unwrap();
            imp::d2h_async(y_pin.0, y_multi.0, m * n_out * 4, stream).unwrap();
            imp::stream_sync(stream).unwrap();
            let got: Vec<f32> =
                unsafe { std::slice::from_raw_parts(y_pin.0 as *const f32, m * n_out).to_vec() };
            // Reference: single gemv per token (quantized act already
            // staged per token above).
            for t in 0..m {
                imp::gemv_dev(
                    fmt,
                    meta.ptr,
                    act_buf.0 + t * act_bytes,
                    y_single.0,
                    n_out,
                    n_in,
                    MODE_EXACT,
                    stream,
                )
                .unwrap();
                imp::stream_sync(stream).unwrap();
                imp::d2h_async(y_pin.0, y_single.0, n_out * 4, stream).unwrap();
                imp::stream_sync(stream).unwrap();
                let want: Vec<f32> =
                    unsafe { std::slice::from_raw_parts(y_pin.0 as *const f32, n_out).to_vec() };
                for (g, w) in got[t * n_out..(t + 1) * n_out].iter().zip(want.iter()) {
                    assert!(
                        g == w || (g.is_nan() && w.is_nan()),
                        "{:?} token {t}: multi {g} != single {w}",
                        fmt
                    );
                }
            }
        }
    }
}
