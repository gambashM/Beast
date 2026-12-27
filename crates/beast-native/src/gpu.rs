//! N2-2 Step 2 — RESIDENT GPU dense-stack wiring (RTX 2070 sm_75).
//!
//! The dense weight stack (attention projections, router, shared experts, HC
//! mixes, output head) is uploaded to VRAM ONCE at init and every per-token
//! GEMV runs against the resident copy through the safe `beast_ffi::cuda`
//! wrappers (this crate stays `#![forbid(unsafe_code)]`). Routed experts stay
//! on the CPU path (Step-2 async Direct I/O + scalar kernels) so the dense
//! speedup is cleanly isolated; KV stays in DDR5 (VRAM flat vs context).
//!
//! VRAM BUDGETING (owner requirement, HARDENED N3-C for WDDM co-tenancy):
//! at init we query ACTUAL free VRAM (`cudaMemGetInfo`), reserve a CONSERVATIVE
//! headroom — `max(1 GiB, free/4)` — because cudaMemGetInfo OVER-REPORTS free
//! VRAM under WDDM co-tenancy (observed: 7154 MiB "free" vs nvidia-smi 5111
//! with a co-tenant holding ~2 GiB; the old flat 1 GiB reserve over-pinned
//! 5.878 GiB and OOM'd the gemv scratch pool). After the upload, the ACTUAL
//! post-upload free VRAM is RE-VERIFIED: while it sits below the scratch
//! reserve, resident layers are released (highest index first) and finally the
//! output head, so the plan can never leave the scratch pool starved. Upload
//! order: `output.weight` first, then CONTIGUOUS dense layers
//! `L0..n_gpu_dense_layers`; the rest SPILL to the CPU path automatically
//! (per-tensor dispatch: a tensor with no resident handle runs the scalar
//! `quant::matmul`). Overrides: `BEAST_NATIVE_NO_GPU_DENSE` (engine stays on
//! the CPU path — the parity baseline); `--gpu-dense-layers <N>` /
//! `BEAST_NATIVE_GPU_DENSE_LAYERS=<N>` (force a layer count regardless of the
//! budget query — upload failures then degrade honestly to the CPU path).
//! NVML cross-check was evaluated and SKIPPED deliberately: no clean FFI path
//! exists without a fragile new dependency; conservative headroom + post-
//! upload verify + explicit override fully satisfy the requirement.
//!
//! Release hook: dropping the `GpuDense` drops every `DeviceTensor`, which
//! frees the VRAM allocations (verified by `release_frees_vram_handles`).

use std::collections::HashMap;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use beast_ffi::cuda::{free_vram, have_device, CudaFmt, DeviceTensor};

use crate::loader::{Model, TensorInfo};

/// WDDM safety headroom FLOOR reserved on top of the resident stack (owner:
/// >= 1.0 GiB — prevents silent system-RAM paging of the dedicated segment).
pub const MIN_HEADROOM: u64 = 1 << 30;

/// N3-C WDDM hardening: cudaMemGetInfo OVER-REPORTS free VRAM when a co-tenant
/// holds dedicated segments (observed 7154 MiB "free" vs 5111 real). The
/// effective headroom is `max(MIN_HEADROOM, free * WDDM_HEADROOM_NUM/DEN)` —
/// a fraction-of-free reserve that scales with the (over-reported) query, so
/// the co-tenant slack is covered even on big-free cards. Pure + unit-tested
/// via [`effective_headroom`]; the post-upload verify in [`attach`] is the
/// second line of defense.
pub const WDDM_HEADROOM_NUM: u64 = 1;
pub const WDDM_HEADROOM_DEN: u64 = 4;

/// Extra reservation for the activation/scratch device buffers + driver slack
/// (the pooled scratch is small — largest activation is 20480 f32 = 80 KiB —
/// but WDDM bookkeeping + cudart context overhead justify a fixed reserve).
pub const SCRATCH_RESERVE: u64 = 64 << 20;

/// Effective headroom for a `cudaMemGetInfo` free-VRAM query (N3-C): the
/// fraction-of-free WDDM co-tenant reserve, never below MIN_HEADROOM. Pure.
pub fn effective_headroom(free: u64) -> u64 {
    effective_headroom_den(free, WDDM_HEADROOM_DEN)
}

fn effective_headroom_den(free: u64, den: u64) -> u64 {
    let frac = free.saturating_mul(WDDM_HEADROOM_NUM) / den.max(1);
    frac.max(MIN_HEADROOM)
}

/// Split-mode headroom: `free/8` (floor 1 GiB). Stage-1 only needs
/// L0..32 (5.51 GiB, no output head); the unscoped `free/4` reserve
/// pinned only 30/33 layers, leaving 3 on the slow per-op-sync legacy
/// path. The post-upload free-VRAM verify in `attach` still releases
/// trailing layers if actual free drops below the scratch reserve, so
/// co-tenant over-reporting self-corrects. Pure.
pub fn effective_headroom_split(free: u64) -> u64 {
    effective_headroom_den(free, 8)
}

/// The dense-stack tensor suffixes considered for residency, per layer
/// (engine.rs router/HC/output + attention projections via wired.rs + shared
/// experts). Norms/biases/sinks/base/scale vectors stay on the CPU path (tiny
/// f32 reads). Presence in the tensor table decides per-layer (compressor /
/// indexer weights exist only at their source layers).
pub const DENSE_SUFFIXES: &[&str] = &[
    // attention projections (the bulk; attention.rs QuantMat)
    "attn_q_a.weight",
    "attn_q_b.weight",
    "attn_kv.weight",
    "attn_output_a.weight",
    "attn_output_b.weight",
    "attn_compressor_kv.weight",
    "attn_compressor_gate.weight",
    "indexer.attn_k.weight",
    "indexer.attn_q_b.weight",
    "indexer.proj.weight",
    // HC mixes (hc.rs)
    "hc_attn_fn.weight",
    "hc_ffn_fn.weight",
    // router + shared experts (moe.rs)
    "ffn_gate_inp.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
];

/// The output head tensor (always considered first — it is ONE matmul per
/// forward and the largest single dense tensor).
pub const OUTPUT_TENSOR: &str = "output.weight";

/// Parse "blk.{il}.{suffix}" -> (il, suffix) when the name is a dense-stack
/// candidate. Pure (unit-tested).
pub fn dense_layer_tensor(name: &str) -> Option<(usize, String)> {
    let rest = name.strip_prefix("blk.")?;
    let (il_s, suffix) = rest.split_once('.')?;
    let il: usize = il_s.parse().ok()?;
    if DENSE_SUFFIXES.contains(&suffix) {
        Some((il, suffix.to_string()))
    } else {
        None
    }
}

/// `dense_layer_tensor` restricted to `il < layer_limit` (exclusive).
/// `None` = no limit (full local forward). Split mode passes
/// `Some(stage2_start_layer)` so Stage-2-owned layers never upload.
/// Pure (unit-tested).
pub fn dense_layer_tensor_scoped(
    name: &str,
    layer_limit: Option<usize>,
) -> Option<(usize, String)> {
    let (il, suffix) = dense_layer_tensor(name)?;
    if let Some(lim) = layer_limit {
        if il >= lim {
            return None;
        }
    }
    Some((il, suffix))
}

/// Whether the LM head (`output.weight`) may be resident under
/// `layer_limit`. Split mode (`Some(..)`) never uploads it: Stage-2
/// owns the head. Pure.
pub fn output_head_in_scope(layer_limit: Option<usize>) -> bool {
    layer_limit.is_none()
}

/// Pure VRAM budget plan (unit-tested hermetically): how many contiguous
/// dense layers fit under `free - headroom - scratch_reserve`, output head
/// first. `layer_bytes[il]` = total dense bytes of layer `il` (0 = no dense
/// tensors). Returns (n_gpu_dense_layers, pinned bytes incl. output, spill
/// count = layers with dense bytes beyond the prefix).
pub fn plan_gpu_layers(
    free: u64,
    headroom: u64,
    output_bytes: u64,
    output_fits_fmt: bool,
    layer_bytes: &[u64],
) -> (usize, u64, usize) {
    let budget = free.saturating_sub(headroom + SCRATCH_RESERVE);
    let mut pinned = 0u64;
    // output head first (owner directive); skipped when its format has no
    // kernel or it cannot fit at all.
    if output_fits_fmt && output_bytes <= budget {
        pinned += output_bytes;
    }
    let mut n = 0usize;
    for &lb in layer_bytes {
        if lb == 0 {
            // layer without dense tensors: keep the prefix going (it costs
            // nothing); NOT counted as GPU or spilled.
            continue;
        }
        if pinned + lb <= budget {
            pinned += lb;
            n += 1;
        } else {
            break;
        }
    }
    let spilled = layer_bytes
        .iter()
        .enumerate()
        .skip(n)
        .filter(|(_, &lb)| lb > 0)
        .count();
    (n, pinned, spilled)
}

/// N3-C post-upload shrink plan (pure, unit-tested): given the ACTUAL
/// post-upload free VRAM, how many trailing resident layers (and finally the
/// output head) must be released so the free VRAM recovers to at least
/// `reserve` (the gemv scratch pool must never be starved — the co-tenant OOM
/// this hardening prevents). `resident_desc` = the resident layers' pinned
/// bytes, HIGHEST index first (release order). Returns (n_layers_to_release,
/// drop_output_head): releasing them recovers >= reserve, or releases
/// everything available when even that is not enough (the caller then holds
/// an empty plan — per-tensor dispatch keeps the engine on the CPU path).
pub fn shrink_release_plan(
    free_after: u64,
    reserve: u64,
    resident_desc: &[u64],
    output_bytes: Option<u64>,
) -> (usize, bool) {
    if free_after >= reserve {
        return (0, false);
    }
    let mut freed = free_after;
    let mut n = 0usize;
    while freed < reserve && n < resident_desc.len() {
        freed = freed.saturating_add(resident_desc[n]);
        n += 1;
    }
    if freed < reserve {
        // layers exhausted and still short: release the output head too when
        // present (whether or not that alone reaches the reserve — when it
        // does not, the caller holds an empty plan and dispatches CPU).
        if output_bytes.is_some() {
            return (n, true);
        }
        return (n, false);
    }
    (n, false)
}

/// What `attach` decided + measured (for the G2-d log).
#[derive(Debug, Clone)]
pub struct GpuReport {
    pub n_gpu_dense_layers: usize,
    pub n_layers_total: usize,
    /// Exclusive layer scope (`Some(stage2_start_layer)` in split mode);
    /// `None` = unscoped full-forward attach.
    pub layer_limit: Option<usize>,
    pub bytes_pinned: u64,
    pub output_pinned: bool,
    pub spilled_layers: usize,
    pub vram_free_before: u64,
    pub vram_free_after: u64,
    pub vram_total: u64,
    pub headroom: u64,
    pub tensors_uploaded: usize,
    /// N3-C: layers released by the post-upload verify (free VRAM recovered to
    /// the scratch reserve; 0 = the plan stood as uploaded). `output_released`
    /// mirrors that for the output head.
    pub shrunk_after_upload: bool,
    /// true when the layer count came from --gpu-dense-layers /
    /// BEAST_NATIVE_GPU_DENSE_LAYERS (budget query bypassed).
    pub forced_layers: bool,
}

/// The resident dense stack: per-layer tensor handles + the output head.
/// Dispatch is per-tensor (`get`): a name with no resident handle (spilled
/// layer, unsupported format, A/B-off) runs the CPU `quant::matmul` path.
pub struct GpuDense {
    per_layer: Vec<HashMap<String, DeviceTensor>>,
    output: Option<DeviceTensor>,
    pub report: GpuReport,
}

impl GpuDense {
    /// Resident handle for `blk.{il}.{suffix}` / `output.weight`, if pinned.
    pub fn get(&self, name: &str) -> Option<&DeviceTensor> {
        if name == OUTPUT_TENSOR {
            return self.output.as_ref();
        }
        let (il, suffix) = dense_layer_tensor(name)?;
        self.per_layer.get(il)?.get(&suffix)
    }

    /// True when layer `il` has AT LEAST ONE resident dense tensor (dispatch
    /// granularity is per-tensor, so this is informational).
    pub fn layer_resident(&self, il: usize) -> bool {
        self.per_layer.get(il).is_some_and(|m| !m.is_empty())
    }

    /// Number of live device-tensor handles held by this plan.
    pub fn tensor_count(&self) -> usize {
        let mut n = self.output.iter().count();
        n += self.per_layer.iter().map(|m| m.len()).sum::<usize>();
        n
    }

    /// Clean GPU buffer release hook (owner requirement): dropping the plan
    /// drops every `DeviceTensor`, freeing the VRAM allocations. Call
    /// `cuda::free_vram()` after to observe the return.
    pub fn release(self) {
        // field drops -> DeviceTensor::drop -> bn_cuda_free
    }
}

/// Upload the resident dense stack per the VRAM budget. Fails (without
/// partial state leaking) when the device/lib is unavailable; NEVER panics —
/// every failure is an `Err` the caller degrades on (CPU path).
///
/// `force_layers`: Some(n) (from `--gpu-dense-layers` /
/// `BEAST_NATIVE_GPU_DENSE_LAYERS`) pins exactly `min(n, n_layer)` layers +
/// the output head REGARDLESS of the budget query (upload failures then
/// propagate — the caller degrades to the full CPU path). None = the
/// conservative-headroom budget plan.
///
/// N3-C WDDM policy (both lines of defense):
///  1. headroom = max(MIN_HEADROOM, free/4, caller floor) — cudaMemGetInfo
///     over-reports free VRAM under co-tenancy, so the reserve scales with the
///     (over-reported) query;
///  2. post-upload verify: re-query free VRAM; while it is below
///     SCRATCH_RESERVE, release trailing resident layers (highest first) and
///     finally the output head ([`shrink_release_plan`]) so the gemv scratch
///     pool can never be starved. A free-VRAM query failure during the verify
///     is treated as "cannot verify" (the plan stands; the budget already
///     reserved conservatively).
pub fn attach(
    model: &mut Model,
    headroom: u64,
    force_layers: Option<usize>,
) -> Result<GpuDense, io::Error> {
    attach_limited(model, headroom, force_layers, None)
}

/// `attach` scoped to layers `0..layer_limit` (exclusive), for split
/// mode (`Some(stage2_start_layer)`): the census, budget plan and upload
/// loop see only layers below the limit, and the output head is never
/// uploaded (Stage-2 owns L>=limit + head). `force_layers` is clamped
/// to the limit, never beyond it. `None` = unscoped (see [`attach`]).
/// The budget plan is unchanged otherwise: prefix layers pin under the
/// conservative headroom, the rest spill to the CPU path.
pub fn attach_limited(
    model: &mut Model,
    headroom: u64,
    force_layers: Option<usize>,
    layer_limit: Option<usize>,
) -> Result<GpuDense, io::Error> {
    if !have_device() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "no sm_75 CUDA device / kernel lib",
        ));
    }
    // Kernel-pack selection (N3-1 Step 2 owner decision 2026-12-22): the
    // DEFAULT is the bit-exact pack (process-wide global default true);
    // BEAST_NATIVE_FAST_KERNELS opts INTO the fast reorder-tolerant pack
    // (investigation/benchmark mode — it failed the G1v2 end-to-end gate as
    // a default). Downgrade-only: a CLI --fast-kernels (parity bin) may
    // already have selected it; attach never upgrades an explicit
    // fast selection back to exact.
    if fast_kernels_by_env() {
        beast_ffi::cuda::set_bit_exact(false);
    }
    let (free, total) = free_vram()?;
    let headroom = if layer_limit.is_some() {
        effective_headroom_split(free)
    } else {
        effective_headroom(free)
    }
    .max(headroom.max(MIN_HEADROOM));

    // census the dense candidates per layer (table-only: names, types, sizes).
    // TensorInfo is CLONED out of the table so the upload loop can take
    // `&mut model` (pread) without borrowing the table.
    let n_layer = model.hparams.n_layer;
    // Scoped census: layers >= layer_limit (and, when scoped, the output
    // head) are Stage-2-owned and never enter the plan/upload loop.
    let effective_n_layer = layer_limit.unwrap_or(n_layer).min(n_layer);
    let mut layer_bytes = vec![0u64; n_layer];
    let mut layer_tensors: Vec<Vec<TensorInfo>> = vec![Vec::new(); n_layer];
    let mut output_info: Option<TensorInfo> = None;
    let mut output_fmt = None;
    for t in &model.table.tensors {
        if t.name == OUTPUT_TENSOR {
            if output_head_in_scope(layer_limit) {
                if let Some(qt) = t
                    .ty_str
                    .parse::<i32>()
                    .ok()
                    .and_then(CudaFmt::from_quant_index)
                {
                    output_info = Some(t.clone());
                    output_fmt = Some(qt);
                }
            }
            continue;
        }
        if let Some((il, _)) = dense_layer_tensor_scoped(&t.name, layer_limit) {
            if il < effective_n_layer
                && t.ty_str
                    .parse::<i32>()
                    .ok()
                    .and_then(CudaFmt::from_quant_index)
                    .is_some()
            {
                layer_bytes[il] = layer_bytes[il].saturating_add(t.nbytes);
                layer_tensors[il].push(t.clone());
            }
        }
    }
    let output_bytes = output_info.as_ref().map(|t| t.nbytes).unwrap_or(0);
    let output_fits_fmt = output_fmt.is_some();
    let (n_gpu, _plan_pinned, _plan_spilled) = match force_layers {
        Some(n) => (n.min(effective_n_layer), 0, 0),
        None => plan_gpu_layers(
            free,
            headroom,
            output_bytes,
            output_fits_fmt,
            &layer_bytes[..effective_n_layer],
        ),
    };

    // upload output head first, then layers 0..n_gpu (all-or-nothing per
    // layer: the plan already guaranteed the prefix fits; the forced path
    // skips the budget check — an upload failure propagates as Err and the
    // caller degrades to the full CPU path)
    let output_budget_ok =
        force_layers.is_some() || output_bytes <= free.saturating_sub(headroom + SCRATCH_RESERVE);
    let mut per_layer: Vec<HashMap<String, DeviceTensor>> = vec![HashMap::new(); n_layer];
    let mut uploaded = 0usize;
    let mut pinned_actual = 0u64;
    let mut output: Option<DeviceTensor> = None;
    if let (Some(info), Some(fmt)) = (output_info, output_fmt) {
        if output_budget_ok {
            let bytes = model
                .read_tensor_vec(&info)
                .map_err(|e| io::Error::other(format!("read {OUTPUT_TENSOR}: {e}")))?;
            // GGUF [n_embd, n_vocab] dim0-contiguous -> matmul rows = vocab
            // (engine.rs output-head convention): rows = shape[1], cols = shape[0].
            let (n_rows, n_cols) = matmul_geometry(&info)?;
            match DeviceTensor::upload(fmt, n_rows, n_cols, &bytes) {
                Ok(d) => {
                    pinned_actual = pinned_actual.saturating_add(info.nbytes);
                    uploaded += 1;
                    output = Some(d);
                }
                Err(e) => {
                    return Err(io::Error::other(format!("upload {OUTPUT_TENSOR}: {e}")));
                }
            }
        }
    }
    for il in 0..n_gpu {
        let mut map = HashMap::new();
        for t in &layer_tensors[il] {
            let Some(fmt) = t
                .ty_str
                .parse::<i32>()
                .ok()
                .and_then(CudaFmt::from_quant_index)
            else {
                continue; // unsupported format: CPU path (plan excluded it)
            };
            let bytes = model
                .read_tensor_vec(t)
                .map_err(|e| io::Error::other(format!("read {}: {e}", t.name)))?;
            let (n_rows, n_cols) = matmul_geometry(t)?;
            match DeviceTensor::upload(fmt, n_rows, n_cols, &bytes) {
                Ok(d) => {
                    pinned_actual = pinned_actual.saturating_add(t.nbytes);
                    uploaded += 1;
                    map.insert(
                        t.name
                            .strip_prefix(&format!("blk.{il}."))
                            .unwrap_or(&t.name)
                            .to_string(),
                        d,
                    );
                }
                Err(e) => {
                    // upload failure mid-layer: return the Err; the partial
                    // GpuDense is dropped here, freeing every uploaded tensor
                    // (the caller degrades to the full CPU path).
                    return Err(io::Error::other(format!("upload {}: {e}", t.name)));
                }
            }
        }
        per_layer[il] = map;
    }

    // N3-C post-upload verify: re-query ACTUAL free VRAM; if a co-tenant ate
    // into it during the upload, release trailing layers (highest first) and
    // finally the output head until the scratch reserve is restored.
    let mut shrunk = false;
    let mut free_after = 0u64;
    if let Ok((fa, _)) = free_vram() {
        free_after = fa;
        if fa < SCRATCH_RESERVE {
            let resident_desc: Vec<(usize, u64)> = (0..n_gpu)
                .filter(|&il| !per_layer[il].is_empty())
                .map(|il| (il, layer_bytes[il]))
                .rev()
                .collect();
            let (n_rel, drop_output) = shrink_release_plan(
                fa,
                SCRATCH_RESERVE,
                &resident_desc.iter().map(|&(_, b)| b).collect::<Vec<_>>(),
                output.as_ref().map(|_| output_bytes),
            );
            for &(il, bytes) in resident_desc.iter().take(n_rel) {
                per_layer[il].clear(); // DeviceTensor drop frees the VRAM
                pinned_actual = pinned_actual.saturating_sub(bytes);
                uploaded = uploaded.saturating_sub(layer_tensors[il].len());
                shrunk = true;
            }
            if drop_output {
                output = None;
                pinned_actual = pinned_actual.saturating_sub(output_bytes);
                uploaded = uploaded.saturating_sub(1);
                shrunk = true;
            }
            if let Ok((fa2, _)) = free_vram() {
                free_after = fa2;
            }
        }
    }
    // report reflects the POST-verify residency: a dense layer counts as
    // resident iff it still holds handles; everything else with dense bytes
    // (within the scope) is spilled to the CPU path. Layers >= layer_limit
    // are Stage-2-owned, not spilled.
    let resident_layer = |il: usize| !per_layer[il].is_empty() && layer_bytes[il] > 0;
    let n_resident = (0..effective_n_layer)
        .filter(|&il| resident_layer(il))
        .count();
    let spilled = (0..effective_n_layer)
        .filter(|&il| layer_bytes[il] > 0 && !resident_layer(il))
        .count();
    let output_pinned = output.is_some();
    Ok(GpuDense {
        per_layer,
        output,
        report: GpuReport {
            n_gpu_dense_layers: n_resident,
            n_layers_total: n_layer,
            layer_limit,
            bytes_pinned: pinned_actual,
            output_pinned,
            spilled_layers: spilled,
            vram_free_before: free,
            vram_free_after: free_after,
            vram_total: total,
            headroom,
            tensors_uploaded: uploaded,
            shrunk_after_upload: shrunk,
            forced_layers: force_layers.is_some(),
        },
    })
}

/// matmul geometry of a GGUF dense tensor: dim0 (contiguous) is the
/// CONTRACTION dim, so rows = shape[1], cols = shape[0] (verified against
/// every dense tensor: attn_q_a [5120,1280] -> 1280x5120 QuantMat, output
/// [5120,129280] -> 129280x5120, hc_fn [20480,24] -> 24x20480, ...).
fn matmul_geometry(t: &TensorInfo) -> Result<(usize, usize), io::Error> {
    if t.shape.len() != 2 {
        return Err(io::Error::other(format!(
            "{}: dense residency expects 2-D, shape {:?}",
            t.name, t.shape
        )));
    }
    Ok((t.shape[1] as usize, t.shape[0] as usize))
}

/// Env A/B switch (mirrors BEAST_NATIVE_NO_DIRECT_IO / BEAST_NATIVE_NO_AVX512):
/// set => the engine NEVER attaches the GPU dense stack (CPU parity baseline).
pub fn disabled_by_env() -> bool {
    std::env::var_os("BEAST_NATIVE_NO_GPU_DENSE").is_some()
}

/// N3-C explicit layer-count override (mirrors the BEAST_NATIVE_NO_GPU_DENSE
/// convention): `BEAST_NATIVE_GPU_DENSE_LAYERS=<n>` forces `n` dense layers
/// resident regardless of the budget query (the `--gpu-dense-layers` CLI flag
/// takes precedence when both are present). Unparseable/absent => None
/// (budget-driven attach).
pub fn layers_override_from_env() -> Option<usize> {
    std::env::var("BEAST_NATIVE_GPU_DENSE_LAYERS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
}

/// Stage-2 sub-switch: attention projections only (for isolating a Stage-2
/// parity break): set => engine-level dense (router/HC/shexp/head) on GPU but
/// attention projections stay CPU.
pub fn attn_disabled_by_env() -> bool {
    std::env::var_os("BEAST_NATIVE_NO_GPU_DENSE_ATTN").is_some()
}

/// Opt-in investigation/benchmark switch (mirrors the
/// BEAST_NATIVE_NO_GPU_DENSE convention): set => the GPU dense path selects
/// the FAST reorder-tolerant kernel pack instead of the bit-exact DEFAULT
/// (the fast pack failed the G1v2 end-to-end gate as a default on
/// 2026-12-22 — KL_sym 1.43 > 1.0 + degenerate gate0 generation; kept for
/// Step-3 benchmarking and the precision investigation). Honoured at
/// [`attach`]; the parity bin's `--fast-kernels` CLI flag sets the same
/// selection directly.
pub fn fast_kernels_by_env() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BEAST_NATIVE_FAST_KERNELS").is_some())
}

/// Per-component Stage-1 A/B switches (parity-bisection tooling): each keeps
/// ONE Stage-1 component on the CPU path while the others stay on GPU.
/// Env is read once per process (OnceLock) — dispatch must stay cheap.
macro_rules! env_switch {
    ($name:ident, $env:literal) => {
        pub fn $name() -> bool {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| std::env::var_os($env).is_some())
        }
    };
}
env_switch!(router_disabled, "BEAST_NATIVE_NO_GPU_ROUTER");
env_switch!(shexp_disabled, "BEAST_NATIVE_NO_GPU_SHEXP");
env_switch!(hc_disabled, "BEAST_NATIVE_NO_GPU_HC");
env_switch!(head_disabled, "BEAST_NATIVE_NO_GPU_HEAD");

/// N3-1 Step 3 A/B switch (mirrors the BEAST_NATIVE_NO_GPU_* convention):
/// set => the engine NEVER uses the fused sub-block dense path — every
/// resident GEMV runs the legacy per-matmul synchronous path (the same-binary
/// interleaved A/B control for the Step-3 benchmarking). The fused path is
/// the DEFAULT whenever a GPU dense stack is attached; it is numerically
/// invisible (same kernels, same activation bytes, one H2D/D2H+sync per
/// sub-block instead of per call) — the SHA anchor holds on both sides.
pub fn fused_disabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BEAST_NATIVE_NO_GPU_FUSED").is_some())
}

/// True when the fused sub-block path is enabled (default ON; see
/// [`fused_disabled`]).
pub fn fused_enabled() -> bool {
    !fused_disabled()
}

// ---------------------------------------------------------------------------
// Phase timing (engine-side ms/tok split; env-gated dump)
// ---------------------------------------------------------------------------

const PH_ATTN: usize = 0;
const PH_FFN: usize = 1;
const PH_FFN_ROUTED: usize = 2;
const PH_HC: usize = 3;
const PH_HEAD: usize = 4;
const PH_TOTAL: usize = 5;
const PH_FORWARDS: usize = 6;
const PH_DENSE_CPU: usize = 7;
// Always-on Stage-1 breakdown buckets: recorded regardless of
// BEAST_NATIVE_GPU_STATS so `replay2` can print the default summary.
const PH_ROUTER: usize = 8;
const PH_SLAB_WAIT: usize = 9;
const PH_MOE_COMPUTE: usize = 10;
const PH_PREGATE: usize = 11;
// Sub-buckets of gpu_dense_residual (always-on; see
// parity::print_gpu_dense_subbreakdown).
const PH_CUDA_STREAM: usize = 12;
const PH_ATTN_GLUE: usize = 13;
const PH_HC_NORMS: usize = 14;
const PH_SHEXP: usize = 15;
const PH_ENGRAM: usize = 16;
/// Dense-attention attend loop (dot + softmax + weighted sum only,
/// projections/norms/rope stay in PHASE_ATTN_GLUE / PHASE_CUDA_STREAM).
const PH_ATTN_COMPUTE: usize = 17;
/// Total tokens processed (per-token breakdown denominator; PH_FORWARDS
/// counts forwards, which chunked prefill collapses 128:1).
const PH_TOKENS: usize = 18;
static PHASES: [AtomicU64; 19] = [const { AtomicU64::new(0) }; 19];

fn phases_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BEAST_NATIVE_GPU_STATS").is_some())
}

/// Always-on buckets record even without BEAST_NATIVE_GPU_STATS: the
/// breakdown buckets (>= PH_ROUTER) plus TOTAL / FFN_ROUTED / DENSE_CPU,
/// which the default `stage1-breakdown` summary decomposes. Other legacy
/// buckets keep the env gate.
fn bucket_on(which: usize) -> bool {
    which >= PH_ROUTER
        || which == PH_TOTAL
        || which == PH_FORWARDS
        || which == PH_TOKENS
        || which == PH_FFN_ROUTED
        || which == PH_DENSE_CPU
        || phases_on()
}

/// Accumulate one phase's nanoseconds (legacy buckets: no-op unless
/// BEAST_NATIVE_GPU_STATS; always-on buckets: always recorded).
pub fn phase_add(which: usize, ns: u64) {
    if bucket_on(which) {
        PHASES[which].fetch_add(ns, Ordering::Relaxed);
    }
}

/// Time `f` and accumulate it into phase `which` (helper for call sites).
pub fn time_phase<T>(which: usize, f: impl FnOnce() -> T) -> T {
    if !bucket_on(which) {
        return f();
    }
    let t0 = std::time::Instant::now();
    let out = f();
    phase_add(which, t0.elapsed().as_nanos() as u64);
    out
}

/// Count one forward (denominator for the ms/tok split).
pub fn phase_forward() {
    phase_add(PH_FORWARDS, 1);
}

/// Count `nt` processed tokens (per-token breakdown denominator for
/// chunked prefill, where one forward covers many tokens).
pub fn phase_tokens(nt: usize) {
    phase_add(PH_TOKENS, nt as u64);
}

/// Phase id constants (parity bin reads these).
pub const PHASE_ATTN: usize = PH_ATTN;
pub const PHASE_FFN: usize = PH_FFN;
pub const PHASE_FFN_ROUTED: usize = PH_FFN_ROUTED;
pub const PHASE_HC: usize = PH_HC;
pub const PHASE_HEAD: usize = PH_HEAD;
pub const PHASE_TOTAL: usize = PH_TOTAL;
/// N3-2 E2E: spilled CPU dense GEMVs (attention/hc/engram/output-head CPU
/// branches + CPU shared expert). Additive only; routed experts stay in
/// PHASE_FFN_ROUTED, GPU dense is derived as total - routed - dense_cpu - ...
/// in the parity bin report. Not counted in dump_phases names array (kept
/// stable); read via PhaseSnapshot::dense_cpu_ns.
pub const PHASE_DENSE_CPU: usize = PH_DENSE_CPU;
/// Always-on Stage-1 breakdown buckets (see `bucket_on`).
pub const PHASE_ROUTER: usize = PH_ROUTER;
pub const PHASE_SLAB_WAIT: usize = PH_SLAB_WAIT;
pub const PHASE_MOE_COMPUTE: usize = PH_MOE_COMPUTE;
pub const PHASE_PREGATE: usize = PH_PREGATE;
pub const PHASE_CUDA_STREAM: usize = PH_CUDA_STREAM;
pub const PHASE_ATTN_GLUE: usize = PH_ATTN_GLUE;
pub const PHASE_HC_NORMS: usize = PH_HC_NORMS;
pub const PHASE_SHEXP: usize = PH_SHEXP;
pub const PHASE_ENGRAM: usize = PH_ENGRAM;
pub const PHASE_ATTN_COMPUTE: usize = PH_ATTN_COMPUTE;

/// N3-1 Step 3: point-in-time copy of the phase counters (ns + forward count).
/// The parity bin snapshots around the decode-step loop to get the STEP-ONLY
/// phase split (the `dump_phases` averages mix the nt>1 prefill forward in).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PhaseSnapshot {
    pub attn_ns: u64,
    pub ffn_ns: u64,
    pub ffn_routed_ns: u64,
    pub hc_ns: u64,
    pub head_ns: u64,
    pub total_ns: u64,
    pub forwards: u64,
    pub tokens: u64,
    pub dense_cpu_ns: u64,
    pub router_ns: u64,
    pub slab_wait_ns: u64,
    pub moe_compute_ns: u64,
    pub pregate_ns: u64,
    pub cuda_stream_ns: u64,
    pub attn_glue_ns: u64,
    pub hc_norms_ns: u64,
    pub shexp_ns: u64,
    pub engram_ns: u64,
    pub attn_compute_ns: u64,
}

/// Snapshot the phase counters (no reset; no-op gating does NOT apply — this
/// is a read-only diagnostic accessor).
pub fn phase_snapshot() -> PhaseSnapshot {
    PhaseSnapshot {
        attn_ns: PHASES[PH_ATTN].load(Ordering::Relaxed),
        ffn_ns: PHASES[PH_FFN].load(Ordering::Relaxed),
        ffn_routed_ns: PHASES[PH_FFN_ROUTED].load(Ordering::Relaxed),
        hc_ns: PHASES[PH_HC].load(Ordering::Relaxed),
        head_ns: PHASES[PH_HEAD].load(Ordering::Relaxed),
        total_ns: PHASES[PH_TOTAL].load(Ordering::Relaxed),
        forwards: PHASES[PH_FORWARDS].load(Ordering::Relaxed),
        tokens: PHASES[PH_TOKENS].load(Ordering::Relaxed),
        dense_cpu_ns: PHASES[PH_DENSE_CPU].load(Ordering::Relaxed),
        router_ns: PHASES[PH_ROUTER].load(Ordering::Relaxed),
        slab_wait_ns: PHASES[PH_SLAB_WAIT].load(Ordering::Relaxed),
        moe_compute_ns: PHASES[PH_MOE_COMPUTE].load(Ordering::Relaxed),
        pregate_ns: PHASES[PH_PREGATE].load(Ordering::Relaxed),
        cuda_stream_ns: PHASES[PH_CUDA_STREAM].load(Ordering::Relaxed),
        attn_glue_ns: PHASES[PH_ATTN_GLUE].load(Ordering::Relaxed),
        hc_norms_ns: PHASES[PH_HC_NORMS].load(Ordering::Relaxed),
        shexp_ns: PHASES[PH_SHEXP].load(Ordering::Relaxed),
        engram_ns: PHASES[PH_ENGRAM].load(Ordering::Relaxed),
        attn_compute_ns: PHASES[PH_ATTN_COMPUTE].load(Ordering::Relaxed),
    }
}

/// Dump the phase averages (ns/forward) — the parity bin prints this under
/// BEAST_NATIVE_GPU_STATS. Zeroes the counters after dumping.
pub fn dump_phases() {
    if !phases_on() {
        return;
    }
    let n = PHASES[PH_FORWARDS].swap(0, Ordering::Relaxed).max(1);
    let names = ["attn", "ffn", "ffn_routed", "hc", "head", "total"];
    for (i, name) in names.iter().enumerate() {
        let v = PHASES[i].swap(0, Ordering::Relaxed);
        eprintln!(
            "gpu-stats: {name}: {:.3} ms/forward",
            v as f64 / n as f64 / 1e6
        );
    }
    eprintln!("gpu-stats: forwards = {n}");
}

// ---------------------------------------------------------------------------
// Tests — hermetic budget/dispatch-geometry pins (no GPU, no model)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_suffix_list_matches_dispatch_sites() {
        // every engine/wired/attention dense matmul weight must be listed, or
        // it can never be resident (silent CPU fallback) — pin the list.
        for s in [
            "attn_q_a.weight",
            "attn_q_b.weight",
            "attn_kv.weight",
            "attn_output_a.weight",
            "attn_output_b.weight",
            "attn_compressor_kv.weight",
            "attn_compressor_gate.weight",
            "indexer.attn_k.weight",
            "indexer.attn_q_b.weight",
            "indexer.proj.weight",
            "hc_attn_fn.weight",
            "hc_ffn_fn.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ] {
            assert!(DENSE_SUFFIXES.contains(&s), "missing dense suffix {s}");
        }
        // routed experts + norms + embeddings must NEVER be resident candidates
        for s in [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
            "attn_norm.weight",
            "ffn_norm.weight",
        ] {
            assert!(!DENSE_SUFFIXES.contains(&s), "{s} must stay CPU");
        }
    }

    #[test]
    fn dense_layer_tensor_parsing() {
        assert_eq!(
            dense_layer_tensor("blk.17.ffn_gate_inp.weight"),
            Some((17, "ffn_gate_inp.weight".to_string()))
        );
        assert_eq!(
            dense_layer_tensor("blk.3.indexer.proj.weight"),
            Some((3, "indexer.proj.weight".to_string()))
        );
        assert_eq!(dense_layer_tensor("output.weight"), None);
        assert_eq!(dense_layer_tensor("blk.0.attn_norm.weight"), None);
        assert_eq!(dense_layer_tensor("token_embd.weight"), None);
    }

    #[test]
    fn split_mode_scope_excludes_stage2_layers_and_head() {
        // stage2_start_layer = 33: L0..32 in scope, L33+ and output.weight out.
        let lim = Some(33usize);
        assert_eq!(
            dense_layer_tensor_scoped("blk.0.attn_q_a.weight", lim),
            Some((0, "attn_q_a.weight".to_string()))
        );
        assert_eq!(
            dense_layer_tensor_scoped("blk.32.ffn_down_shexp.weight", lim),
            Some((32, "ffn_down_shexp.weight".to_string()))
        );
        assert_eq!(
            dense_layer_tensor_scoped("blk.32.hc_ffn_fn.weight", lim).map(|(i, _)| i),
            Some(32)
        );
        for name in [
            "blk.33.attn_q_a.weight",
            "blk.33.ffn_gate_inp.weight",
            "blk.36.indexer.proj.weight",
            "blk.39.ffn_down_shexp.weight",
            "blk.100.attn_kv.weight",
        ] {
            assert_eq!(
                dense_layer_tensor_scoped(name, lim),
                None,
                "{name} must be Stage-2-owned"
            );
        }
        assert!(
            !output_head_in_scope(lim),
            "head is Stage-2-owned in split mode"
        );
        assert!(
            dense_layer_tensor("blk.33.attn_q_a.weight").is_some(),
            "unscoped still sees L33"
        );
        assert!(
            output_head_in_scope(None),
            "head in scope for full forwards"
        );
        assert_eq!(
            dense_layer_tensor_scoped("blk.39.attn_q_a.weight", None).map(|(i, _)| i),
            Some(39)
        );
        // non-dense names stay out under both scopes
        assert_eq!(
            dense_layer_tensor_scoped("blk.1.attn_norm.weight", lim),
            None
        );
        assert_eq!(
            dense_layer_tensor_scoped("blk.1.attn_norm.weight", None),
            None
        );
        // budget plan over the scoped prefix only: plan sees 33 layers,
        // never the L33+ tail; output excluded when scoped.
        let gib = 1u64 << 30;
        let layer_bytes = vec![200u64 * 1024 * 1024; 40];
        let (n, pinned, _) = plan_gpu_layers(16 * gib, MIN_HEADROOM, 0, false, &layer_bytes[..33]);
        assert!(n <= 33, "scoped plan must not exceed 33 layers, got {n}");
        assert!(pinned <= 16 * gib - MIN_HEADROOM - SCRATCH_RESERVE);
        let (n_full, _, _) = plan_gpu_layers(16 * gib, MIN_HEADROOM, 0, false, &layer_bytes);
        assert!(
            n_full > n,
            "unscoped plan should see the full 40-layer prefix"
        );
    }

    #[test]
    fn budget_plan_spills_and_reserves_headroom() {
        // 8 GiB card, 7 GiB free, 1 GiB headroom + 64 MiB scratch reserve
        // -> budget = 7 - 1.0625 GiB = 5.9375 GiB. Output 0.5 GiB + layers
        // of 0.2 GiB: 0.5 + 27*0.2 = 5.9 -> n = 27, spill the rest.
        let gib = 1u64 << 30;
        let free = 7 * gib;
        let layer_bytes = vec![200u64 * 1024 * 1024; 40];
        let (n, pinned, spilled) =
            plan_gpu_layers(free, MIN_HEADROOM, 500u64 * 1024 * 1024, true, &layer_bytes);
        let budget = free - MIN_HEADROOM - SCRATCH_RESERVE;
        assert_eq!(pinned, 500 * 1024 * 1024 + (n as u64) * 200 * 1024 * 1024);
        assert!(pinned <= budget);
        assert!(
            pinned + 200 * 1024 * 1024 > budget,
            "prefix must be maximal"
        );
        assert_eq!(n + spilled, 40);

        // no output head (format unsupported): layers get the whole budget
        let (n2, pinned2, _) = plan_gpu_layers(
            free,
            MIN_HEADROOM,
            500u64 * 1024 * 1024,
            false,
            &layer_bytes,
        );
        assert!(n2 > n);
        assert_eq!(pinned2, (n2 as u64) * 200 * 1024 * 1024);

        // tiny free VRAM: nothing fits, everything spills, nothing pins
        let (n3, pinned3, spilled3) =
            plan_gpu_layers(1 << 20, MIN_HEADROOM, 0, false, &layer_bytes);
        assert_eq!((n3, pinned3, spilled3), (0, 0, 40));

        // headroom is a floor, never negative budget
        let (n4, pinned4, _) = plan_gpu_layers(0, MIN_HEADROOM, 0, false, &layer_bytes);
        assert_eq!((n4, pinned4), (0, 0));
    }

    #[test]
    fn headroom_floor_is_at_least_one_gib() {
        const { assert!(MIN_HEADROOM >= 1 << 30) };
        // attach() clamps: headroom.max(MIN_HEADROOM) — pinned here and in
        // the attach path review.
    }

    #[test]
    fn effective_headroom_is_fraction_of_free_floored_at_one_gib() {
        // N3-C: cudaMemGetInfo over-reports free VRAM under WDDM co-tenancy
        // (observed 7154 MiB "free" vs 5111 real). The reserve scales with the
        // (over-reported) query: max(1 GiB, free/4).
        let gib = 1u64 << 30;
        assert_eq!(effective_headroom(0), MIN_HEADROOM);
        assert_eq!(effective_headroom(2 * gib), MIN_HEADROOM, "floor holds");
        assert_eq!(effective_headroom(4 * gib), gib, "4 GiB free -> 1 GiB");
        assert_eq!(
            effective_headroom(7154 * 1048576),
            (7154 * 1048576) / 4,
            "the observed co-tenant case: ~1788 MiB reserve covers the ~2 GiB hold"
        );
        assert_eq!(effective_headroom(8 * gib), 2 * gib);
        // monotone + never below the floor
        for free in [0u64, gib / 2, gib, 3 * gib, 16 * gib, 1 << 34] {
            assert!(effective_headroom(free) >= MIN_HEADROOM);
            assert!(effective_headroom(free) <= free || free < MIN_HEADROOM);
        }
    }

    #[test]
    fn split_headroom_fits_l0_32_at_observed_free() {
        // Observed split attach: cuda-free 7154 MiB. L0..32 dense =
        // 5,918,887,936 B (5.51 GiB). free/4 headroom (1788 MiB) budgets
        // 5.18 GiB -> 30/33 layers; split free/8 (1 GiB floor) budgets
        // 6.04 GiB -> all 33, leaving ~500 MiB free post-upload.
        let free = 7154u64 * 1048576;
        let gib = 1u64 << 30;
        assert_eq!(effective_headroom_split(free), gib, "free/8 < floor");
        let budget = free - effective_headroom_split(free) - SCRATCH_RESERVE;
        assert!(
            budget >= 5918887936,
            "split budget {budget} must fit L0..32 dense bytes"
        );
        assert!(free - effective_headroom(free) - SCRATCH_RESERVE < 5918887936);
        assert_eq!(effective_headroom_split(0), MIN_HEADROOM);
    }

    #[test]
    fn shrink_release_plan_recovers_scratch_reserve() {
        let mib = 1048576u64;
        // healthy post-upload free: release nothing
        assert_eq!(
            shrink_release_plan(
                2 * 1024 * mib,
                SCRATCH_RESERVE,
                &[100 * mib; 5],
                Some(500 * mib)
            ),
            (0, false)
        );
        // co-tenant ate the headroom: 32 MiB free < 64 MiB reserve, trailing
        // layers of 100 MiB each: releasing ONE recovers to 132 >= 64.
        assert_eq!(
            shrink_release_plan(32 * mib, SCRATCH_RESERVE, &[100 * mib; 5], Some(500 * mib)),
            (1, false)
        );
        // deep shortfall: every layer released AND the output head too
        // (8 + 3*15 = 53 MiB < 64 reserve even after all layers)
        assert_eq!(
            shrink_release_plan(8 * mib, SCRATCH_RESERVE, &[15 * mib; 3], Some(50 * mib)),
            (3, true)
        );
        // no output head + still short after all layers: release all layers
        assert_eq!(
            shrink_release_plan(8 * mib, SCRATCH_RESERVE, &[15 * mib; 3], None),
            (3, false)
        );
        // reserve exactly met by the free amount: no release
        assert_eq!(
            shrink_release_plan(SCRATCH_RESERVE, SCRATCH_RESERVE, &[10 * mib; 2], None),
            (0, false)
        );
        // minimal release order: the plan releases from the START of the
        // highest-index-first list (caller passes .rev() bytes)
        let (n, drop_out) = shrink_release_plan(
            50 * mib,
            SCRATCH_RESERVE,
            &[30 * mib, 10 * mib],
            Some(1000 * mib),
        );
        assert_eq!((n, drop_out), (1, false));
    }

    #[test]
    fn matmul_geometry_is_transpose_of_gguf_shape() {
        use crate::loader::TensorInfo;
        let t = TensorInfo {
            name: "blk.0.attn_q_a.weight".into(),
            ty_str: "8".into(),
            shape: vec![5120, 1280],
            nbytes: 6_963_200,
            shard: "s".into(),
            offset: 0,
        };
        assert_eq!(matmul_geometry(&t).unwrap(), (1280, 5120));
        let t3 = TensorInfo {
            name: "x".into(),
            ty_str: "14".into(),
            shape: vec![1, 2, 3],
            nbytes: 0,
            shard: "s".into(),
            offset: 0,
        };
        assert!(matmul_geometry(&t3).is_err());
    }

    #[test]
    fn env_switches_default_off() {
        // hermetic-ish: we only pin that the readers exist and are env-driven;
        // do NOT mutate process env here (tests run in parallel).
        let _ = disabled_by_env();
        let _ = attn_disabled_by_env();
    }

    // ------------------------------------------------- bit-exactness gate
    //
    // The bit-exact kernel pack (BN_CUDA_MODE_EXACT — the DEFAULT since the
    // N3-1 Step 2 owner decision 2026-12-22; the A728EC0B... anchor) must be
    // BIT-EXACT vs `quant::matmul` (the G1-verified oracle port) for all five
    // dense formats: the GPU path is then numerically INVISIBLE (G1/G2 metrics
    // identical to the CPU baseline). The FAST reorder-tolerant pack (opt-in
    // `--fast-kernels` / BEAST_NATIVE_FAST_KERNELS) is gated by the G1v2
    // kernel tolerance test (tests/n22_cuda_kernels.rs, which pins the mode
    // explicitly) instead — these tests call the explicit
    // `gemv_exact` / `DeviceTensor::gemv_exact` variants so they never race
    // the process-wide mode. Device-gated: skips without an sm_75 device.

    /// Seeded LCG byte fill.
    fn lcg_fill(buf: &mut [u8], seed: u64) {
        let mut s = seed;
        for b in buf.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
    }

    /// Bounded random f32 activations (rmsnorm-like, never NaN/Inf).
    fn act_fill(buf: &mut [f32], seed: u64) {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        for v in buf.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = ((s >> 40) as f32 / (1u32 << 20) as f32) - 0.5;
        }
    }

    #[test]
    fn cuda_gemv_bitexact_vs_cpu_matmul() {
        if !beast_ffi::cuda_have_device() {
            eprintln!("SKIP: no sm_75 device");
            return;
        }
        use crate::quant::{matmul, QuantType};
        use beast_ffi::cuda::{gemv_exact as cuda_gemv, CudaFmt};

        let n_out = 96usize;
        let n_in = 2048usize; // 8 Q8_0 blocks / 8 Q8_K blocks
        let mut x = vec![0.0f32; n_in];
        act_fill(&mut x, 4242);

        // ---- F32 ----
        {
            let mut wf = vec![0u8; n_out * n_in * 4];
            let mut xf = vec![0.0f32; n_in];
            act_fill(&mut xf, 7);
            // bounded f32 weights (exponent small -> never NaN/Inf patterns)
            let mut s = 991u64;
            for chunk in wf.as_chunks_mut::<4>().0 {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = ((s >> 40) as f32 / (1u32 << 21) as f32) - 0.25;
                chunk.copy_from_slice(&v.to_le_bytes());
            }
            let mut y1 = vec![0.0f32; n_out];
            let mut y2 = vec![0.0f32; n_out];
            cuda_gemv(CudaFmt::F32, &wf, &xf, &mut y1).expect("cuda F32 gemv");
            matmul(QuantType::F32, &wf, n_out, n_in, &xf, &mut y2).expect("cpu F32 matmul");
            assert_eq!(y1, y2, "F32 kernel != matmul.rs (bit-exact)");
        }
        // ---- BF16 ----
        {
            // bf16 weights = top 16 bits of bounded f32 bits (exp never 0xFF)
            let mut wb = vec![0u8; n_out * n_in * 2];
            let mut s = 555u64;
            for chunk in wb.as_chunks_mut::<2>().0 {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = ((s >> 40) as f32 / (1u32 << 21) as f32) - 0.25;
                let bits = (v.to_bits() >> 16) as u16;
                chunk.copy_from_slice(&bits.to_le_bytes());
            }
            let mut y1 = vec![0.0f32; n_out];
            let mut y2 = vec![0.0f32; n_out];
            cuda_gemv(CudaFmt::BF16, &wb, &x, &mut y1).expect("cuda BF16 gemv");
            matmul(QuantType::BF16, &wb, n_out, n_in, &x, &mut y2).expect("cpu BF16 matmul");
            assert_eq!(y1, y2, "BF16 kernel != matmul.rs (bit-exact)");
        }
        // ---- Q8_0 ---- (fp16 d = 0x3800 (finite nonzero); qs random)
        {
            let rb = CudaFmt::Q8_0.row_bytes(n_in);
            let mut wq = vec![0u8; n_out * rb];
            lcg_fill(&mut wq, 31337);
            for blk in wq.as_chunks_mut::<34>().0 {
                blk[0] = 0x00;
                blk[1] = 0x38;
            }
            let mut y1 = vec![0.0f32; n_out];
            let mut y2 = vec![0.0f32; n_out];
            cuda_gemv(CudaFmt::Q8_0, &wq, &x, &mut y1).expect("cuda Q8_0 gemv");
            matmul(QuantType::Q8_0, &wq, n_out, n_in, &x, &mut y2).expect("cpu Q8_0 matmul");
            assert_eq!(y1, y2, "Q8_0 kernel != matmul.rs (bit-exact)");
        }
        // ---- Q5_K ---- (d/dmin fp16 @ wb[0..4] = 0x3800; rest random)
        {
            let rb = CudaFmt::Q5_K.row_bytes(n_in);
            let mut wq = vec![0u8; n_out * rb];
            lcg_fill(&mut wq, 61515);
            for blk in wq.as_chunks_mut::<176>().0 {
                blk[0] = 0x00;
                blk[1] = 0x38;
                blk[2] = 0x00;
                blk[3] = 0x38;
            }
            let mut y1 = vec![0.0f32; n_out];
            let mut y2 = vec![0.0f32; n_out];
            cuda_gemv(CudaFmt::Q5_K, &wq, &x, &mut y1).expect("cuda Q5_K gemv");
            matmul(QuantType::Q5_K, &wq, n_out, n_in, &x, &mut y2).expect("cpu Q5_K matmul");
            assert_eq!(y1, y2, "Q5_K kernel != matmul.rs (bit-exact)");
        }
        // ---- Q6_K ---- (d fp16 @ wb[208..210] = 0x3800; rest random)
        {
            let rb = CudaFmt::Q6_K.row_bytes(n_in);
            let mut wq = vec![0u8; n_out * rb];
            lcg_fill(&mut wq, 90210);
            for blk in wq.as_chunks_mut::<210>().0 {
                blk[208] = 0x00;
                blk[209] = 0x38;
            }
            let mut y1 = vec![0.0f32; n_out];
            let mut y2 = vec![0.0f32; n_out];
            cuda_gemv(CudaFmt::Q6_K, &wq, &x, &mut y1).expect("cuda Q6_K gemv");
            matmul(QuantType::Q6_K, &wq, n_out, n_in, &x, &mut y2).expect("cpu Q6_K matmul");
            assert_eq!(y1, y2, "Q6_K kernel != matmul.rs (bit-exact)");
        }
    }

    /// G2-d release hook (model+device gated): attaching the GPU dense plan
    /// uploads hundreds of device tensors; dropping the plan must release
    /// EVERY one (registry returns to its pre-attach baseline = VRAM freed).
    #[test]
    fn gpu_attach_release_frees_handles() {
        if !beast_ffi::cuda_have_device() {
            eprintln!("SKIP: no sm_75 device");
            return;
        }
        let dir = std::path::PathBuf::from(
            std::env::var("BEAST_NATIVE_MODEL_DIR")
                .unwrap_or_else(|_| r"C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS".into()),
        );
        if !dir.exists() {
            eprintln!("SKIP: model dir absent");
            return;
        }
        let table = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/native/deepseek41-tensors.json");
        let base = beast_ffi::cuda::resident_tensor_count();
        let mut eng = crate::engine::Engine::load(&dir, &table, false).expect("engine load");
        // tiny headroom so the attach succeeds but stays small (a few layers)
        let gpu = crate::gpu::attach(&mut eng.model, 6u64 << 30, None).expect("attach");
        if gpu.report.tensors_uploaded == 0 {
            // Co-tenancy hardening (N3-2 housekeeping, owner-directed): under
            // VRAM exhaustion (another app holding the device) the budget plan
            // can LEGITIMATELY pin 0 layers — the upload>0 / handle-count
            // assertions would then be vacuous fails (observed: 213 MiB free
            // under a co-tenant -> 0-layer plan -> assert fail; NOT a
            // regression). Exercise the (trivial) release hook and skip
            // honestly — matching the suite's device-gated skip convention.
            eprintln!(
                "SKIP: 0 layers pinned (free-VRAM exhaustion under co-tenancy) — release hook exercised trivially"
            );
            gpu.release();
            assert_eq!(
                beast_ffi::cuda::resident_tensor_count(),
                base,
                "release hook did not free the (empty) plan's handles"
            );
            return;
        }
        assert!(gpu.report.tensors_uploaded > 0);
        assert_eq!(
            beast_ffi::cuda::resident_tensor_count(),
            base + gpu.tensor_count(),
            "attach leaked handles"
        );
        gpu.release();
        assert_eq!(
            beast_ffi::cuda::resident_tensor_count(),
            base,
            "release hook did not free the plan's handles"
        );
    }

    /// Engine-exact wo_a replay: the L27 trace divergence is isolated to the
    /// wo_a GPU path on real captured group inputs (BEAST_NATIVE_DBG_ATTN
    /// dumps `l{il}_dbg_xg_t{t}_g{g}.f32bin`). This test replays the engine's
    /// THREE paths on the real bytes + real inputs and pins them equal:
    ///   1. CPU `matmul` on the host row-slice (what the OFF run computes),
    ///   2. host-weight `cuda_gemv` on the same slice (full GPU pipeline),
    ///   3. resident `DeviceTensor` upload + `slice(g*olr, olr)` + `gemv`
    ///      (exactly what the engine's matmul_rows GPU branch does).
    #[test]
    fn cuda_gemv_bitexact_woa_engine_paths() {
        if !beast_ffi::cuda_have_device() {
            eprintln!("SKIP: no sm_75 device");
            return;
        }
        let dir = std::path::PathBuf::from(
            std::env::var("BEAST_NATIVE_MODEL_DIR")
                .unwrap_or_else(|_| r"C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS".into()),
        );
        let act_dir = match std::env::var("BEAST_NATIVE_TEST_ACT") {
            Ok(d) => std::path::PathBuf::from(d),
            Err(_) => {
                eprintln!("SKIP: BEAST_NATIVE_TEST_ACT unset");
                return;
            }
        };
        if !dir.exists() {
            eprintln!("SKIP: model dir absent");
            return;
        }
        use crate::quant::{matmul, QuantType};
        use beast_ffi::cuda::{gemv_exact as cuda_gemv, CudaFmt, DeviceTensor};

        // blk.27.attn_output_a: QuantMat view rows=8192 (o_groups*o_lora_rank,
        // o_groups=8, o_lora_rank=1024), cols=4096 (hpg*neh, hpg=8, neh=512);
        // engine slices 1024-row groups (DEEPSEEK41-SPEC: block-diagonal
        // [4096, 8192] stored 2-D, logical {4096, 1024, 8}).
        let table = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/native/deepseek41-tensors.json");
        let mut eng = crate::engine::Engine::load(&dir, &table, false).expect("engine load");
        let name = "blk.27.attn_output_a.weight";
        let info = eng.tensor(name).unwrap().clone();
        let (n_rows, n_cols) = (info.shape[1] as usize, info.shape[0] as usize);
        assert_eq!((n_rows, n_cols), (8192, 4096), "wo_a geometry drift");
        let bytes = eng.read_tensor(name).expect("read wo_a");
        let fmt = CudaFmt::Q6_K;
        let rb = fmt.row_bytes(n_cols);

        let full = DeviceTensor::upload(fmt, n_rows, n_cols, &bytes).expect("upload wo_a");

        // gather the dbg dumps (l27_dbg_xg_t{t}_g{g}.f32bin), sorted
        let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&act_dir)
            .expect("read act dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .map(|n| {
                        let s = n.to_string_lossy().to_string();
                        s.starts_with("l27_dbg_xg_t") && s.ends_with(".f32bin")
                    })
                    .unwrap_or(false)
            })
            .collect();
        files.sort();
        assert!(
            !files.is_empty(),
            "no l27_dbg_xg dumps in {}",
            act_dir.display()
        );

        let mut checked = 0usize;
        for path in &files {
            let raw = std::fs::read(path).expect("read xg dump");
            assert_eq!(raw.len(), n_cols * 4, "{}: len", path.display());
            let x: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            // group id from the file name (..._t{t}_g{g}.f32bin)
            let stem = path.file_stem().unwrap().to_string_lossy().to_string();
            let g: usize = stem
                .rsplit("_g")
                .next()
                .and_then(|s| s.parse().ok())
                .expect("group id");
            let olr = 1024usize;
            let row0 = g * olr;
            // 1. CPU matmul on the host row-slice
            let mut y_cpu = vec![0.0f32; olr];
            matmul(
                QuantType::Q6_K,
                &bytes[row0 * rb..(row0 + olr) * rb],
                olr,
                n_cols,
                &x,
                &mut y_cpu,
            )
            .expect("cpu wo_a");
            // 2. host-weight cuda_gemv on the same slice
            let mut y_host = vec![0.0f32; olr];
            cuda_gemv(fmt, &bytes[row0 * rb..(row0 + olr) * rb], &x, &mut y_host)
                .expect("host gemv wo_a");
            // 3. resident slice gemv (engine path)
            let view = full.slice(row0, olr).expect("slice");
            let mut y_dev = vec![0.0f32; olr];
            view.gemv_exact(&x, &mut y_dev).expect("resident gemv wo_a");
            // --- divergence triage: bisect the 256-elem Q8_K blocks ---
            if y_host != y_cpu {
                let n_blk = n_cols / 256;
                let mut trig: Vec<usize> = Vec::new();
                for b in 0..n_blk {
                    let mut x2 = x.clone();
                    for v in x2[b * 256..(b + 1) * 256].iter_mut() {
                        *v = 0.0;
                    }
                    let mut y1 = vec![0.0f32; olr];
                    let mut y2 = vec![0.0f32; olr];
                    cuda_gemv(fmt, &bytes[row0 * rb..(row0 + olr) * rb], &x2, &mut y1)
                        .expect("bisect gemv");
                    matmul(
                        QuantType::Q6_K,
                        &bytes[row0 * rb..(row0 + olr) * rb],
                        olr,
                        n_cols,
                        &x2,
                        &mut y2,
                    )
                    .expect("bisect matmul");
                    if y1 != y2 {
                        trig.push(b);
                    }
                }
                eprintln!("{stem}: MISMATCH; trigger 256-blocks = {trig:?}");
                // the REAL trigger is the block whose zeroing made the paths
                // AGREE (absent from `trig`) when exactly one is missing.
                let missing: Vec<usize> = (0..n_blk).filter(|b| !trig.contains(b)).collect();
                eprintln!("{stem}: non-trigger (real trigger if single) = {missing:?}");
                for &b in &missing {
                    let blk: Vec<f32> = x[b * 256..(b + 1) * 256].to_vec();
                    let mut hex = String::new();
                    for &v in &blk {
                        hex.push_str(&format!("{:08x} ", v.to_bits()));
                    }
                    eprintln!("  TRIGGER block {b} bits: {hex}");
                    // GPU act-quant bytes vs the Rust reference, field-wise
                    use crate::quant::{quantize_row_q8_k, Q8KBlock};
                    let gpu = beast_ffi::cuda::debug_quant_act_bytes(CudaFmt::Q6_K, &blk)
                        .expect("gpu q8k act");
                    assert_eq!(gpu.len(), 292, "Q8_K act block size");
                    let mut rust = vec![
                        Q8KBlock {
                            d: 0.0,
                            qs: [0; 256],
                            bsums: [0; 16],
                        };
                        1
                    ];
                    quantize_row_q8_k(&blk, &mut rust).expect("rust q8k");
                    let gd = f32::from_le_bytes([gpu[0], gpu[1], gpu[2], gpu[3]]);
                    let gqs: Vec<i8> = gpu[4..260].iter().map(|&v| v as i8).collect();
                    let gbs: Vec<i16> = gpu[260..292]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| i16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    eprintln!("  act d: gpu={gd:?} rust={:?}", rust[0].d);
                    let qs_diff: Vec<usize> =
                        (0..256).filter(|&i| gqs[i] != rust[0].qs[i]).collect();
                    let bs_diff: Vec<usize> =
                        (0..16).filter(|&i| gbs[i] != rust[0].bsums[i]).collect();
                    eprintln!("  act qs diffs: {qs_diff:?}");
                    eprintln!("  act bsums diffs: {bs_diff:?}");
                    if !qs_diff.is_empty() {
                        for &i in qs_diff.iter().take(8) {
                            eprintln!(
                                "    qs[{i}]: x={:e} gpu={} rust={}",
                                blk[i], gqs[i], rust[0].qs[i]
                            );
                        }
                    }
                }
            }
            assert_eq!(y_host, y_cpu, "{stem}: host gemv != cpu matmul");
            assert_eq!(y_dev, y_cpu, "{stem}: resident slice gemv != cpu matmul");
            checked += 1;
        }
        eprintln!("checked {checked} wo_a group inputs bit-exact");
    }
    /// REAL-shape + REAL-weight bit-exactness: the synthetic test above uses
    /// small geometries (96x2048); the L27 trace divergence (first Q6_K attn
    /// layer) demanded the exact production shapes + the actual model bytes.
    /// Model-gated: skips without the model dir. Covers Q6_K (L27+ attn),
    /// Q5_K (L27+ shexp), Q8_0, BF16 (indexer) at their real (n_rows, n_cols)
    /// incl. the wo_a row-slice view, with several activation distributions.
    #[test]
    fn cuda_gemv_bitexact_real_shapes_and_weights() {
        if !beast_ffi::cuda_have_device() {
            eprintln!("SKIP: no sm_75 device");
            return;
        }
        let dir = std::path::PathBuf::from(
            std::env::var("BEAST_NATIVE_MODEL_DIR")
                .unwrap_or_else(|_| r"C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS".into()),
        );
        if !dir.exists() {
            eprintln!("SKIP: model dir absent {}", dir.display());
            return;
        }
        use crate::quant::{matmul, QuantType};
        use beast_ffi::cuda::{gemv_exact as cuda_gemv, CudaFmt};

        let table = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/native/deepseek41-tensors.json");
        let mut eng = crate::engine::Engine::load(&dir, &table, false).expect("engine load");

        // (tensor name, QuantType, optional trace-dump stem holding REAL
        // captured activations — engine BEAST_NATIVE_TRACE layout)
        let cases: &[(&str, QuantType, Option<&str>)] = &[
            // L27 Q6_K attention (the trace-divergence layer); attn_cur is
            // the exact input of wq_a / wkv
            (
                "blk.27.attn_q_a.weight",
                QuantType::Q6_K,
                Some("l27_attn_cur"),
            ),
            ("blk.27.attn_q_b.weight", QuantType::Q6_K, None),
            (
                "blk.27.attn_kv.weight",
                QuantType::Q6_K,
                Some("l27_attn_cur"),
            ),
            ("blk.27.attn_output_a.weight", QuantType::Q6_K, None),
            ("blk.27.attn_output_b.weight", QuantType::Q6_K, None),
            // L27+ Q5_K shared expert
            ("blk.27.ffn_gate_shexp.weight", QuantType::Q5_K, None),
            ("blk.27.ffn_up_shexp.weight", QuantType::Q5_K, None),
            ("blk.27.ffn_down_shexp.weight", QuantType::Q5_K, None),
            // L20 compressor (BF16) + BF16 indexer (source layer) + head/router
            ("blk.20.attn_compressor_kv.weight", QuantType::BF16, None),
            ("blk.2.indexer.attn_q_b.weight", QuantType::BF16, None),
            ("blk.2.indexer.attn_k.weight", QuantType::BF16, None),
            ("blk.2.indexer.proj.weight", QuantType::BF16, None),
            ("blk.39.ffn_gate_inp.weight", QuantType::F32, None),
            ("output.weight", QuantType::Q6_K, None),
        ];

        let mut seed = 0x5EEDu64;
        for &(name, qt, act_stem) in cases {
            let info = eng
                .tensor(name)
                .unwrap_or_else(|e| panic!("{name}: {e}"))
                .clone();
            assert_eq!(info.shape.len(), 2, "{name}: expected 2-D");
            let (n_rows, n_cols) = (info.shape[1] as usize, info.shape[0] as usize);
            let fmt = CudaFmt::from_quant_index(qt as i32).expect("fmt");
            let bytes = eng.read_tensor(name).expect("read");
            assert_eq!(
                bytes.len(),
                n_rows * fmt.row_bytes(n_cols),
                "{name}: geometry"
            );
            // three activation distributions: rmsnorm-like, large-amplitude,
            // sparse-with-one-hot (exercises amax edge cases)
            for dist in 0..3u32 {
                let mut x = vec![0.0f32; n_cols];
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let mut s = seed;
                for v in x.iter_mut() {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    match dist {
                        0 => *v = ((s >> 40) as f32 / (1u32 << 20) as f32) - 0.5,
                        1 => *v = ((s >> 40) as f32 / (1u32 << 12) as f32) - 65536.0,
                        _ => {
                            *v = 0.0;
                            if (s >> 33).is_multiple_of(97) {
                                *v = ((s >> 40) as f32 / (1u32 << 20) as f32) - 0.5;
                            }
                        }
                    }
                }
                let mut y1 = vec![0.0f32; n_rows];
                let mut y2 = vec![0.0f32; n_rows];
                cuda_gemv(fmt, &bytes, &x, &mut y1)
                    .unwrap_or_else(|e| panic!("{name} dist{dist}: cuda {e}"));
                matmul(qt, &bytes, n_rows, n_cols, &x, &mut y2)
                    .unwrap_or_else(|e| panic!("{name} dist{dist}: cpu {e}"));
                assert_eq!(y1, y2, "{name} dist{dist}: kernel != matmul.rs (bit-exact)");
            }
            // dist 3 (optional): REAL captured activations —
            // BEAST_NATIVE_TEST_ACT=<dir> with the case's trace-dump stem
            // (engine BEAST_NATIVE_TRACE layout, e.g. l27_attn_cur.f32bin).
            // Exercises the activation-quantization pre-pass on production
            // activation values (the L27 Q6_K divergence hunt).
            if let (Some(stem), Ok(dir)) = (act_stem, std::env::var("BEAST_NATIVE_TEST_ACT")) {
                let path = std::path::Path::new(&dir).join(format!("{stem}.f32bin"));
                if path.exists() {
                    let raw = std::fs::read(&path).expect("read act dump");
                    assert_eq!(raw.len() % 4, 0, "{name}: act dump not f32-aligned");
                    let vals: Vec<f32> = raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    assert!(
                        vals.len() >= n_cols,
                        "{name}: act dump {} < n_cols {n_cols}",
                        vals.len()
                    );
                    for (ci, chunk) in vals.chunks_exact(n_cols).enumerate() {
                        let mut y1 = vec![0.0f32; n_rows];
                        let mut y2 = vec![0.0f32; n_rows];
                        cuda_gemv(fmt, &bytes, chunk, &mut y1)
                            .unwrap_or_else(|e| panic!("{name} real-act col{ci}: cuda {e}"));
                        matmul(qt, &bytes, n_rows, n_cols, chunk, &mut y2)
                            .unwrap_or_else(|e| panic!("{name} real-act col{ci}: cpu {e}"));
                        assert_eq!(
                            y1, y2,
                            "{name} real-act col{ci}: kernel != matmul.rs (bit-exact)"
                        );
                    }
                }
            }
            // row-slice view (wo_a per-group): rows [n_rows/2, n_rows)
            if n_rows >= 2 {
                let full =
                    beast_ffi::cuda::DeviceTensor::upload(fmt, n_rows, n_cols, &bytes).expect("up");
                let half = full.slice(n_rows / 2, n_rows - n_rows / 2).expect("slice");
                let mut x = vec![0.0f32; n_cols];
                act_fill(&mut x, 11);
                let mut y1 = vec![0.0f32; n_rows - n_rows / 2];
                let mut y2 = vec![0.0f32; n_rows];
                half.gemv_exact(&x, &mut y1).expect("slice gemv");
                matmul(qt, &bytes, n_rows, n_cols, &x, &mut y2).expect("cpu matmul");
                assert_eq!(
                    y1,
                    &y2[n_rows / 2..],
                    "{name} slice: kernel != matmul.rs (bit-exact)"
                );
            }
        }
    }
}
