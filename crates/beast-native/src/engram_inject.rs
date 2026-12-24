//! Engram (PLE) inject — exact port of the frozen oracle's `build_engram`
//! (beast-m5 @ 9083e4348, `src/models/deepseek41.cpp:540-575`) plus the D1
//! sparse gather of engram table rows (deepseek41.cpp:1001-1023).
//!
//! PLE layers are [1, 14] (`deepseek41.ple.layers`, tensors.json:138-145).
//! Inject happens BEFORE the layer's attention (deepseek41.cpp:1141-1145):
//! the forward (engine.rs) calls `engram_inject` on the layer-input residual
//! `x`, then runs hc_mixes/attention as usual.
//!
//! ===========================================================================
//! VERIFIED SHAPES + STRIDES (header-verified census
//! docs/native/deepseek41-tensors.json; NOT guessed — every number below is
//! either read off the JSON or arithmetic-checked against `nbytes`):
//!
//! - `per_layer_token_embd.weight` (the engram table), JSON:11427-11437:
//!   Q5_K (type 13), shape [256, 768_022_850] = [ne0=256 elems/row,
//!   ne1=768,022,850 rows], 176 B/row (Q5_K block = 256 elems = 176 B;
//!   768,022,850 * 176 = 135,172,021,600 = nbytes ✓), shard 6, offset 192.
//!   ~126 GiB, sparse-accessed → D1 gather below.
//! - `blk.{1,14}.engram_kv.weight`, JSON:699-709 / 4374-4384: Q6_K (type 14),
//!   shape [6144, 25600] = [ne0=6144 INPUT dim, ne1=25600 OUTPUT rows].
//!   6144 = ple_head_dim (256, `embedding_length_per_layer_input`,
//!   tensors.json:148) * ple_n_heads (24 = (ngram_size-1)*heads_per_ngram =
//!   3*8, tensors.json:146-147; matches `EngramHash::n_cols` and
//!   `hparams.ple_n_cols()`). 25600 = (hc+1)*n_embd = 5*5120 (key 4x5120 +
//!   value 5120). Row bytes = 6144/256*210 = 5040 (Q6_K); 25600*5040 =
//!   129,024,000 = nbytes ✓. GGUF shape convention [ne0, ne1] with ne0 =
//!   matmul INPUT dim, verified against `blk.1.attn_q_a.weight` [5120, 1280]
//!   (n_embd -> q_lora_rank) and `attn_q_b` [1280, 32768] (JSON:646-677).
//! - `blk.{1,14}.engram_gate.weight` (egate), JSON:688-698 / 4363-4373:
//!   F32 (type 0), shape [5120, 4] = [n_embd, hc]. 5120*4*4 = 81,920 =
//!   nbytes ✓. F32 → the oracle's quantized-cast branch (deepseek41.cpp:560)
//!   is a no-op for this model.
//! - Gathered rows (deepseek41.cpp:1011-1012): `get_rows(table, ids)` with
//!   ids = [ple_n_heads * nt] i32 (deepseek41.cpp:1006) → [256, 24*nt],
//!   reshaped [6144, nt]. get_rows on a quantized src0 = exact dequantize of
//!   each row (port-notes §4; ops.cpp:5416-5458) → gather dequantizes Q5_K
//!   rows via `crate::quant::dequantize_row`.
//! - `x` (layer input, deepseek41.cpp:1040): [n_embd, hc, nt] =
//!   [5120, 4, nt]; `nt = x->ne[2]` (deepseek41.cpp:548).
//! - `kv = engram_kv · rows` (deepseek41.cpp:552): [25600, nt] F32.
//! - `engram_keep` (deepseek41.cpp:1017-1023): F32 [1, 1, nt] graph input.
//!
//! VERIFIED KEY/VALUE SPLIT (deepseek41.cpp:555-557): kv is [25600, nt]
//! column-major (dim0 contiguous, 4 B/elem, F32). The views are
//!   key   = view_3d(kv, n_embd, hc, nt, nb1=row_size(F32, n_embd),
//!                    nb2=kv->nb[1], offset=0)
//!   value = view_3d(kv, n_embd,  1, nt, nb1=row_size(F32, n_embd),
//!                    nb2=kv->nb[1], offset=row_size(F32, hc*n_embd))
//! With kv->nb[1] = 25600*4 B (token stride) and the dim-1 (hc) stride
//! 20480 B = 5120 floats, this is EXACTLY:
//!   key[a, b, t]   = kv[b*n_embd + a, t]     (first hc*n_embd = 20480 rows)
//!   value[a, _, t] = kv[hc*n_embd + a, t]    (last n_embd = 5120 rows)
//! i.e. "key = first 4x5120 rows, value = last 5120 rows" — confirmed.
//!
//! VERIFIED rms_norm DIMENSION (ggml-cpu/ops.cpp:4256-4319, the same kernel
//! `crate::ops::rmsnorm` ports): the loop normalizes over **dim 0 (ne00 =
//! n_embd = 5120)** for each (i01, i02, i03) = each (hc copy, token) column:
//! sum += (double)(x*x) [F64 accumulate], mean = sum/ne00, scale =
//! 1/sqrtf(mean + eps), y = x*scale. NO weight (build_norm applies it
//! separately; `build_engram` calls bare `ggml_rms_norm`, deepseek41.cpp:561).
//! So rms_norm(x)/rms_norm(key) keep shape [5120, 4, nt].
//!
//! VERIFIED GATE GEOMETRY — per (hc, token), NOT per token:
//!   t1 = mul(mul(rms_norm(x), rms_norm(key)), egate)   // [5120, 4, nt];
//!        egate [5120, 4] broadcasts over nt (dim0=n_embd contiguous)
//!   dot = scale(sum_rows(t1), 1/sqrtf(n_embd))          // deepseek41.cpp:561-562
//! `ggml_sum_rows` (ggml.c:2540-2554) reduces dim 0 only → dot is [1, 4, nt]:
//! PER (hc copy, token). `ggml_vec_sum_f32` (vec.h:1685-1695) accumulates in
//! F64 sequentially, casts to F32; the 1/sqrt scale is F32
//! (`1.0f/sqrtf((float)n_embd)`).
//!
//! PORT-NOTES RECONCILIATION (n1-deepseek41-port-notes.md:205-208): the notes
//! say "x += value⊗gate (broadcast over 4 hc copies)" — this AGREES with the
//! C++: gate is [1, hc, nt] (per hc copy, per token), value [5120, 1, nt] is
//! repeated over the hc axis (deepseek41.cpp:574 `ggml_repeat_4d(value,
//! n_embd, hc, nt, 1)`), and keep [1, 1, nt] broadcasts over hc
//! (deepseek41.cpp:569-571). No conflict found.
//!
//! ===========================================================================
//! C++ -> Rust line map (deepseek41.cpp:540-575):
//!   547  hc                -> cfg.hc (validated == 4 by loader.rs:351-356)
//!   548  nt = x->ne[2]     -> cfg.nt
//!   550  GGML_ASSERT(rows) -> length validation in `engram_inject`
//!   552  kv = lora_mm(kv_w, rows) -> `crate::quant::matmul` per token column
//!   555  key view          -> index kv[t*n_kv + b*n_embd + a]
//!   556  value view        -> index kv[t*n_kv + hc*n_embd + a]
//!   560  egate quant cast  -> no-op (engram_gate is F32, JSON:690)
//!   561  rms_norm mul egate-> `ops::rmsnorm::rms_norm_row` per (b, t) column
//!                            + elementwise (rx*rk)*eg, F32 mul order kept
//!   562  sum_rows + scale  -> F64 sequential sum, F32 scale 1/sqrt(n_embd)
//!   566  mag               -> sqrt(max(|dot|, 1e-6))   (clamp max = inf)
//!   567  sign              -> step(-dot)*(-2)+1; step(x)=(x>0)?1:0
//!                            (vec.h:936, STRICT) => sign(0) = +1
//!   568  gate = sigmoid    -> `ops::sigmoid` = 1/(1+exp(-x)) (act.rs:14-16)
//!   569-571 gate *= keep   -> keep[t] broadcast over b
//!   574  x += repeat(v)*g  -> x[a,b,t] += value[a,t]*gate[b,t]
//!
//! Known tolerance-absorbed residual: Rust `f32::exp` vs C `expf` ULP diff
//! (port-notes §5, same class as the softmax residual).
//!
//! Zero unsafe, scalar only (crate invariants). All functions PURE over
//! slices — the forward owns file I/O and passes bytes in.

use crate::ops::{rms_norm_row, sigmoid};
use crate::quant::{dense_matmul, dequantize_row, MatmulError, QuantError, QuantType};

#[derive(Debug, thiserror::Error)]
pub enum EngramError {
    #[error("engram_inject: {0}")]
    Msg(String),
    #[error("engram: io: {0}")]
    Io(#[from] std::io::Error),
    #[error("engram: quant: {0}")]
    Quant(#[from] QuantError),
    #[error("engram: matmul: {0}")]
    Matmul(#[from] MatmulError),
}

// ===========================================================================
// build_engram (deepseek41.cpp:540-575)
// ===========================================================================

/// Geometry for one `engram_inject` call. All fields fixed by hparams/census;
/// see the module header for the verification citations.
#[derive(Debug, Clone, Copy)]
pub struct EngramInjectCfg {
    /// n_embd = 5120 (`deepseek41.embedding_length`).
    pub n_embd: usize,
    /// hc = dsv4_hc_mult = 4 (loader validates == 4, loader.rs:351-356).
    pub hc: usize,
    /// nt = tokens in this ubatch (x->ne[2], deepseek41.cpp:548).
    pub nt: usize,
    /// rows dim0 = ple_head_dim * ple_n_heads = 256 * 24 = 6144
    /// (= engram_kv ne0, deepseek41.cpp:550 assert).
    pub rows_dim: usize,
    /// norm_rms_eps (hparams.norm_rms_eps; passed to bare ggml_rms_norm,
    /// deepseek41.cpp:561).
    pub eps: f32,
}

/// In-place `x += repeat(value) ⊗ gate` — exact port of `build_engram`.
///
/// # Layouts (f32 slices; column-major, ggml dim0 contiguous — the convention
/// established in hc.rs:27-38)
///
/// ```text
/// x    [(a, b, t)] = x[a + b*n_embd + t*n_embd*hc]     // [n_embd, hc, nt], IN/OUT
/// rows [(a, t)]    = rows[a + t*rows_dim]              // [rows_dim, nt] (gathered)
/// egate[(a, b)]    = egate[a + b*n_embd]               // [n_embd, hc] F32
/// keep [t]         = keep[t]                           // [nt] (ggml [1,1,nt])
/// kv_wt/kv_bytes   : crate::quant::matmul weight layout —
///                    n_kv = (hc+1)*n_embd = 25600 rows x rows_dim cols,
///                    row r contiguous, kv_bytes.len() == n_kv * row_bytes
/// ```
///
/// `kv_wt` is the engram_kv quant type (Q6_K for this model); the matmul goes
/// through `crate::quant::matmul` so the activation quantization (Q8_K) matches
/// the reference pipeline (port-notes §4-5, hazard 2).
pub fn engram_inject(
    x: &mut [f32],
    rows: &[f32],
    kv_wt: QuantType,
    kv_bytes: &[u8],
    egate: &[f32],
    keep: Option<&[f32]>,
    cfg: &EngramInjectCfg,
) -> Result<(), EngramError> {
    let n_embd = cfg.n_embd;
    let hc = cfg.hc;
    let nt = cfg.nt;
    let rows_dim = cfg.rows_dim;
    let n_kv = (hc + 1) * n_embd; // 25600 (deepseek41.cpp:555-557 view extents)

    // deepseek41.cpp:550 GGML_ASSERT(rows->ne[0] == ple_head_dim*ple_n_heads
    // && rows->ne[1] == nt) + slice-length validation.
    if x.len() != n_embd * hc * nt {
        return Err(EngramError::Msg(format!(
            "x len {} != n_embd*hc*nt {}",
            x.len(),
            n_embd * hc * nt
        )));
    }
    if rows.len() != rows_dim * nt {
        return Err(EngramError::Msg(format!(
            "rows len {} != rows_dim*nt {}",
            rows.len(),
            rows_dim * nt
        )));
    }
    if egate.len() != n_embd * hc {
        return Err(EngramError::Msg(format!(
            "egate len {} != n_embd*hc {}",
            egate.len(),
            n_embd * hc
        )));
    }
    if let Some(k) = keep {
        if k.len() != nt {
            return Err(EngramError::Msg(format!("keep len {} != nt {nt}", k.len())));
        }
    }
    let kv_row_bytes = rows_dim / kv_wt.block_elems() * kv_wt.block_bytes();
    if !rows_dim.is_multiple_of(kv_wt.block_elems()) || kv_bytes.len() != n_kv * kv_row_bytes {
        return Err(EngramError::Msg(format!(
            "kv_bytes len {} != {n_kv} rows x {kv_row_bytes} B ({kv_wt:?}, rows_dim {rows_dim})",
            kv_bytes.len()
        )));
    }

    // deepseek41.cpp:552: kv = build_lora_mm(engram_kv, rows) -> [25600, nt].
    // build_lora_mm == ggml_mul_mat_ext with null scales here (plain quantized
    // weight); per-token columns are independent (activation quantization is
    // per-row of the activation vector), so column-wise matmul is equivalent
    // to the single graph-level mul_mat.
    let mut kv = vec![0.0f32; n_kv * nt];
    for t in 0..nt {
        // N3-2 Step 2: spilled CPU dense (engram_kv is Q6_K).
        crate::gpu::time_phase(crate::gpu::PHASE_DENSE_CPU, || {
            dense_matmul(
                kv_wt,
                kv_bytes,
                n_kv,
                rows_dim,
                &rows[t * rows_dim..(t + 1) * rows_dim],
                &mut kv[t * n_kv..(t + 1) * n_kv],
            )
        })?;
    }

    // deepseek41.cpp:561-562:
    //   dot = sum_rows((rms(x) * rms(key)) * egate) / sqrt(n_embd)
    // rms_norm reduces dim0 (n_embd) per (b, t) — ops.cpp:4284-4296; the
    // n_embd elements of a column are CONTIGUOUS in both x and kv layouts.
    let inv_sqrt_n = 1.0f32 / (n_embd as f32).sqrt(); // F32: 1.0f/sqrtf((float)n_embd)
    let mut rx = vec![0.0f32; n_embd];
    let mut rk = vec![0.0f32; n_embd];
    // gate as computed, before keep (kept for diagnostics-free clarity; the
    // C++ multiplies keep in place at :569-571).
    let mut gate = vec![0.0f32; hc * nt]; // gate[(b, t)] = gate[b + t*hc]

    for t in 0..nt {
        for b in 0..hc {
            let x_col = &mut x[t * n_embd * hc + b * n_embd..][..n_embd];
            let k_col = &kv[t * n_kv + b * n_embd..][..n_embd]; // key[a,b,t] = kv[b*n_embd + a]
            rms_norm_row(x_col, cfg.eps, &mut rx);
            rms_norm_row(k_col, cfg.eps, &mut rk);

            // t1 = (rms(x) * rms(key)) * egate — F32 mul order preserved
            // (ggml_mul(mul(...), egate), deepseek41.cpp:561); egate[(a, b)]
            // broadcasts over t.
            let eg = &egate[b * n_embd..(b + 1) * n_embd];
            let mut acc = 0.0f64; // ggml_vec_sum_f32: F64 sequential accum (vec.h:1685-1695)
            for a in 0..n_embd {
                acc += ((rx[a] * rk[a]) * eg[a]) as f64;
            }
            let dot = (acc as f32) * inv_sqrt_n; // sum_rows cast + ggml_scale (:562)

            // :566 mag = sqrt(clamp(|dot|, 1e-6, inf)); clamp max = inf is a
            // no-op, so mag = sqrt(max(|dot|, 1e-6)).
            let mag = dot.abs().max(1e-6f32).sqrt();
            // :567 sign = step(-dot)*(-2) + 1 with step STRICT (vec.h:936):
            // dot < 0 -> -1, dot >= 0 -> +1 (sign(0) = +1, as copysign).
            let sign = if -dot > 0.0f32 { -1.0f32 } else { 1.0f32 };
            // :568 gate = sigmoid(mag * sign)
            let mut g = sigmoid(mag * sign);
            // :569-571 gate *= keep ([1,1,nt] broadcasts over b)
            if let Some(k) = keep {
                g *= k[t];
            }
            gate[b + t * hc] = g;

            // :574 x += repeat(value) * gate; value[a,t] = kv[hc*n_embd + a]
            // (deepseek41.cpp:556-557 offset row_size(type, hc*n_embd)), the
            // SAME value vector for every hc copy, scaled per-copy by gate.
            let v_base = t * n_kv + hc * n_embd;
            for a in 0..n_embd {
                x[t * n_embd * hc + b * n_embd + a] += kv[v_base + a] * g;
            }
        }
    }
    Ok(())
}

// ===========================================================================
// D1 sparse gather (deepseek41.cpp:1001-1023)
// ===========================================================================
//
// The engram table (per_layer_token_embd.weight) is ~126 GiB (135,172,021,600
// B, shard 6 @ offset 192) and sparse-accessed: per ubatch only 24 rows per
// token per PLE layer (x2 layers = 48 rows/token) are touched. D1 pattern:
//
//   1. `EngramHash::hash` (crate::engram, 100% exact vs Gate-0 capture) gives
//      the row ids: out[t*n_cols + c], token-major, c in 0..n_cols (24).
//   2. ROW -> BYTE math (Q5_K, 256 elems = 176 B/row, table at shard offset
//      `table_offset` = 192):
//
//          row_bytes = 176
//          row_off(r) = table_offset + r * row_bytes          (engram_row_offset)
//          page(r)    = [row_off & !4095, ceil(page_end)*4096) (page_range)
//
//      A 176 B row lies inside ONE 4 KiB page unless it straddles a page
//      boundary (then two). Because row_off is NOT page-aligned (192 % 4096 =
//      192), reads are issued as 4 KiB-ALIGNED FILE-OFFSET ranges: plan()
//      sorts + merges the per-row page ranges (adjacent/overlapping merge),
//      so consecutive row ids coalesce into one pread.
//   3. Each merged range is pread into a page scratch, then the 176 B row is
//      copied out and dequantized (get_rows on quantized src0 = exact
//      dequantize_row, port-notes §4) into the gathered `rows` tensor.
//
// Scratch note (owner design: "192 KiB page-aligned scratch, 48 rows/token"):
// 48 rows * 4 KiB = 196,608 B assumes <= 1 page per row; a straddling row
// needs 2, so the tight bound is 2 pages/row and the ACTUAL requirement is
// `max_plan_len()` (largest merged range), computed here. N1 uses a plain
// Vec (Rust cannot page-align-allocate without unsafe); only the FILE offsets
// are page-aligned, which is what a future Direct-I/O (N3) path needs.

/// D1 page size (4 KiB) — the alignment granularity for engram preads.
pub const D1_PAGE: u64 = 4096;

/// Byte offset of engram table row `row` within its shard file.
/// `row_off = table_offset + row * row_bytes` (192 + r*176 for this model).
pub fn engram_row_offset(table_offset: u64, row_bytes: u64, row: u64) -> u64 {
    table_offset + row * row_bytes
}

/// 4 KiB-ALIGNED [start, end) file range covering bytes [off, off + len).
pub fn page_range(off: u64, len: u64) -> (u64, u64) {
    let start = off - off % D1_PAGE;
    let end = off + len;
    let end = end / D1_PAGE * D1_PAGE
        + if !end.is_multiple_of(D1_PAGE) {
            D1_PAGE
        } else {
            0
        };
    (start, end)
}

/// Engram table geometry (fixed by the tensor census; see module header):
/// `per_layer_token_embd.weight` — Q5_K, 256 elems (176 B) per row,
/// 768,022,850 rows at shard-6 byte offset 192.
#[derive(Debug, Clone, Copy)]
pub struct EngramTableSpec {
    /// table quant type (Q5_K).
    pub qt: QuantType,
    /// ple_head_dim — elements per row (256); multiple of block_elems.
    pub row_elems: usize,
    /// shard byte offset of the tensor (192).
    pub table_offset: u64,
    /// table row count (768,022,850) — id bound check.
    pub n_table_rows: u64,
}

impl EngramTableSpec {
    /// Bytes per table row (row_elems / block_elems * block_bytes; 176 for
    /// Q5_K x 256).
    pub fn row_bytes(&self) -> u64 {
        (self.row_elems / self.qt.block_elems() * self.qt.block_bytes()) as u64
    }
}

/// Sorted, merged, non-overlapping 4 KiB-aligned page ranges covering every
/// row in `row_ids` (D1 step 2). Validates each id against the table row
/// count. Pure — no I/O.
pub fn plan_engram_preads(
    row_ids: &[i32],
    table_offset: u64,
    row_bytes: u64,
    n_table_rows: u64,
) -> Result<Vec<(u64, u64)>, EngramError> {
    if row_bytes == 0 {
        return Err(EngramError::Msg(
            "plan_engram_preads: row_bytes == 0".into(),
        ));
    }
    let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(row_ids.len());
    for &id in row_ids {
        let r = id as u64; // ids validated below; negative ids would wrap huge
        if id < 0 || r >= n_table_rows {
            return Err(EngramError::Msg(format!(
                "engram row id {id} out of range [0, {n_table_rows})"
            )));
        }
        let off = engram_row_offset(table_offset, row_bytes, r);
        ranges.push(page_range(off, row_bytes));
    }
    ranges.sort_unstable();
    // merge overlapping OR adjacent (end == next start) ranges
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges {
        match merged.last_mut() {
            Some(prev) if s <= prev.1 => {
                if e > prev.1 {
                    prev.1 = e;
                }
            }
            _ => merged.push((s, e)),
        }
    }
    Ok(merged)
}

/// Largest merged range length — the scratch bytes `gather_engram_rows` needs
/// (tight bound: <= 2 * D1_PAGE per row; the design's 48 rows * 4 KiB =
/// 196,608 B holds while no row straddles a page boundary).
pub fn max_plan_len(plan: &[(u64, u64)]) -> usize {
    plan.iter()
        .map(|&(s, e)| (e - s) as usize)
        .max()
        .unwrap_or(0)
}

/// D1 gather: row ids (from `crate::engram::EngramHash`) -> dequantized
/// `rows` tensor for `engram_inject` (deepseek41.cpp:1011-1012 semantics).
///
/// # Arguments
/// - `row_ids`: EngramHash output, token-major `id[t*n_cols + c]`, len
///   `nt * n_cols`.
/// - `n_cols`: rows per token per PLE layer (24).
/// - `spec`: table geometry (`EngramTableSpec`).
/// - `read`: shard pread callback — `read(file_offset, buf)` reads exactly
///   `buf.len()` bytes at the absolute file offset. (The forward adapts its
///   shard `File` to this; `crate::loader::Model` currently exposes only
///   whole-tensor `read_tensor` — a `Model::pread` is the natural home, see
///   the report.)
/// - `out`: gathered rows, [rows_dim, nt] column-major:
///   `out[a + t*rows_dim]` with `rows_dim = n_cols * spec.row_elems` (6144) —
///   exactly the reshape at deepseek41.cpp:1012.
/// - `scratch`: reusable byte buffer, resized to `max_plan_len(plan)`
///   internally.
pub fn gather_engram_rows<R>(
    row_ids: &[i32],
    n_cols: usize,
    spec: &EngramTableSpec,
    read: &mut R,
    out: &mut [f32],
    scratch: &mut Vec<u8>,
) -> Result<(), EngramError>
where
    R: FnMut(u64, &mut [u8]) -> std::io::Result<()>,
{
    let row_bytes = gather_precheck(row_ids, n_cols, spec, out)?;
    let plan = plan_engram_preads(row_ids, spec.table_offset, row_bytes, spec.n_table_rows)?;
    scratch.resize(max_plan_len(&plan), 0);
    let mut io = GatherIo::Seq {
        read,
        scratch: &mut scratch[..],
    };
    gather_sweep(row_ids, spec, &plan, out, &mut io)
}

/// Common pre-checks for both gather paths (N2-1 Step 2 refactor): returns
/// the table's row_bytes. Identical checks to the original single-path
/// gather_engram_rows (error variants unchanged; tests pin behavior).
fn gather_precheck(
    row_ids: &[i32],
    n_cols: usize,
    spec: &EngramTableSpec,
    out: &[f32],
) -> Result<u64, EngramError> {
    if n_cols == 0 {
        return Err(EngramError::Msg("gather: n_cols == 0".into()));
    }
    if !spec.row_elems.is_multiple_of(spec.qt.block_elems()) {
        return Err(EngramError::Msg(format!(
            "row_elems {} not a multiple of {} ({:?} block)",
            spec.row_elems,
            spec.qt.block_elems(),
            spec.qt
        )));
    }
    let rows_dim = n_cols * spec.row_elems;
    if !row_ids.len().is_multiple_of(n_cols) || out.len() != row_ids.len() / n_cols * rows_dim {
        return Err(EngramError::Msg(format!(
            "gather shape mismatch: row_ids {} (n_cols {n_cols}), out {} (need {})",
            row_ids.len(),
            out.len(),
            row_ids.len() / n_cols * rows_dim
        )));
    }
    Ok(spec.row_bytes())
}

/// Where the dequant sweep gets each merged range's bytes (N2-1 Step 2):
/// sequential per-range pread into reusable scratch, or a pre-filled batch
/// (all ranges read in ONE overlapped Direct I/O batch).
enum GatherIo<'b, R> {
    /// `scratch` is pre-sized to `max_plan_len(plan)` by the caller.
    Seq {
        read: &'b mut R,
        scratch: &'b mut [u8],
    },
    /// `bufs[k]` holds exactly the bytes of `plan[k]` (filled by the
    /// caller's batch reader before the sweep).
    Batched { bufs: &'b mut [Vec<u8>] },
}

/// Shared dequant sweep: rows are visited in offset order against the sorted
/// plan; each merged range's bytes come from `io` once and its rows are
/// copied + dequantized. Byte-identical math for both I/O modes (the mode
/// only changes WHERE the range bytes come from).
fn gather_sweep<R>(
    row_ids: &[i32],
    spec: &EngramTableSpec,
    plan: &[(u64, u64)],
    out: &mut [f32],
    io: &mut GatherIo<'_, R>,
) -> Result<(), EngramError>
where
    R: FnMut(u64, &mut [u8]) -> std::io::Result<()>,
{
    let row_bytes = spec.row_bytes();
    // Sweep rows in offset order against the sorted plan (O(n log n)); each
    // merged range is read once, its rows copied + dequantized.
    let mut order: Vec<usize> = (0..row_ids.len()).collect();
    order.sort_by_key(|&i| engram_row_offset(spec.table_offset, row_bytes, row_ids[i] as u64));

    let mut p = 0usize; // next row (in offset order) not yet placed
    for (k, &(start, end)) in plan.iter().enumerate() {
        let len = (end - start) as usize;
        let src: &[u8] = match io {
            GatherIo::Seq { read, scratch } => {
                (*read)(start, &mut scratch[..len])?;
                scratch
            }
            GatherIo::Batched { bufs } => {
                debug_assert_eq!(bufs[k].len(), len);
                &bufs[k][..len]
            }
        };
        while p < order.len() {
            let i = order[p];
            let off = engram_row_offset(spec.table_offset, row_bytes, row_ids[i] as u64);
            if off >= end {
                break;
            }
            let s = (off - start) as usize;
            let dst = &mut out[i * spec.row_elems..(i + 1) * spec.row_elems];
            dequantize_row(spec.qt, &src[s..s + row_bytes as usize], dst)?;
            p += 1;
        }
    }
    debug_assert_eq!(p, row_ids.len());
    Ok(())
}

/// D1 gather, BATCHED I/O seam (N2-1 Step 2): same plan/sort/dequant
/// internals as `gather_engram_rows` (shared `gather_sweep`), but all
/// planned ranges are read in ONE call to `read_batch` — the wired backend
/// implements it over the engram shard's Direct I/O handle (QD48, the
/// owner's anchor) with a sequential-preed fallback. Identical output for
/// identical row ids.
///
/// `read_batch(ranges, bufs)`: `ranges[k] = (start, len)` are the merged
/// plan ranges in plan order; `bufs[k]` is pre-sized to `len` and must be
/// filled with exactly those bytes (one overlapped batch internally).
pub type EngramBatchReader<'a> =
    dyn FnMut(&[(u64, usize)], &mut [Vec<u8>]) -> std::io::Result<()> + 'a;

pub fn gather_engram_rows_batched(
    row_ids: &[i32],
    n_cols: usize,
    spec: &EngramTableSpec,
    read_batch: &mut EngramBatchReader<'_>,
    out: &mut [f32],
) -> Result<(), EngramError> {
    let row_bytes = gather_precheck(row_ids, n_cols, spec, out)?;
    let plan = plan_engram_preads(row_ids, spec.table_offset, row_bytes, spec.n_table_rows)?;
    let jobs: Vec<(u64, usize)> = plan.iter().map(|&(s, e)| (s, (e - s) as usize)).collect();
    let mut bufs: Vec<Vec<u8>> = jobs.iter().map(|&(_, len)| vec![0u8; len]).collect();
    read_batch(&jobs, &mut bufs)?;
    // R is unconstrained by the Batched variant; pin it to a fn-pointer type
    // that satisfies gather_sweep's FnMut bound (the Seq arm — and thus the
    // reader — is unreachable when the variant is Batched).
    type SeqReader = fn(u64, &mut [u8]) -> std::io::Result<()>;
    let mut io: GatherIo<'_, SeqReader> = GatherIo::Batched { bufs: &mut bufs };
    gather_sweep(row_ids, spec, &plan, out, &mut io)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ------------------------------------------------------------------
    // hand-computed synthetic geometry:
    //   n_embd=2, hc=2, nt=2, rows_dim=3  (=> n_kv = 6)
    //
    //   x[a + b*2 + t*4]:
    //     t0: b0=[1,2]  b1=[3,4]
    //     t1: b0=[5,6]  b1=[7,8]
    //   rows[a + t*3]:
    //     t0: [1,2,4]   t1: [0.5,1,2]
    //   kv weight (F32 for tests; 6 rows x 3 cols, row r contiguous):
    //     r0=[1,0,0] r1=[0,1,0] r2=[0,0,1]
    //     r3=[2,0,0] r4=[0,2,0] r5=[0,0,0.5]
    //   => kv[t][r] = w[r] . rows_col_t:
    //     t0: [1,2,4, 2,4,2]
    //     t1: [0.5,1,2, 1,2,1]
    //   key[a,b,t]   = kv[t*6 + b*2 + a]
    //     t0: b0=[1,2]  b1=[4,2]      value[a,t] = kv[t*6 + 4 + a]
    //     t1: b0=[0.5,1] b1=[1,2]       t0: [4,2]   t1: [2,1]
    //   egate = ones(4); eps = 0.
    // ------------------------------------------------------------------
    const NE: usize = 2;
    const HC: usize = 2;
    const NT: usize = 2;
    const RD: usize = 3;

    fn cfg() -> EngramInjectCfg {
        EngramInjectCfg {
            n_embd: NE,
            hc: HC,
            nt: NT,
            rows_dim: RD,
            eps: 0.0,
        }
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }

    fn kv_weights() -> Vec<u8> {
        f32_bytes(&[
            1.0, 0.0, 0.0, // r0
            0.0, 1.0, 0.0, // r1
            0.0, 0.0, 1.0, // r2
            2.0, 0.0, 0.0, // r3
            0.0, 2.0, 0.0, // r4
            0.0, 0.0, 0.5, // r5
        ])
    }

    fn x0() -> Vec<f32> {
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    }
    fn rows0() -> Vec<f32> {
        vec![1.0, 2.0, 4.0, 0.5, 1.0, 2.0]
    }

    /// Independent reference transcription of deepseek41.cpp:552-574, written
    /// straight from the C++ (different code structure than the port).
    fn reference(
        x: &[f32],
        rows: &[f32],
        w: &[f32],
        egate: &[f32],
        keep: Option<&[f32]>,
        eps: f32,
    ) -> Vec<f32> {
        let (ne, hc, nt, rd) = (NE, HC, NT, RD);
        let n_kv = (hc + 1) * ne;
        // :552 kv = w * rows, per token column
        let mut kv = vec![0.0f32; n_kv * nt];
        for t in 0..nt {
            for r in 0..n_kv {
                let mut s = 0.0f32;
                for k in 0..rd {
                    s += w[r * rd + k] * rows[t * rd + k];
                }
                kv[t * n_kv + r] = s;
            }
        }
        let mut out = x.to_vec();
        let scale = 1.0f32 / (ne as f32).sqrt();
        for t in 0..nt {
            for b in 0..hc {
                // :561 rms over dim0 (ne) per (b, t)
                let rms = |col: &[f32]| -> Vec<f32> {
                    let mut sum = 0.0f64;
                    for &v in col {
                        sum += (v * v) as f64;
                    }
                    let sc = 1.0f32 / ((sum / ne as f64) as f32 + eps).sqrt();
                    col.iter().map(|&v| v * sc).collect::<Vec<_>>()
                };
                let xcol: Vec<f32> = (0..ne).map(|a| out[t * ne * hc + b * ne + a]).collect();
                let kcol: Vec<f32> = (0..ne).map(|a| kv[t * n_kv + b * ne + a]).collect();
                let rx = rms(&xcol);
                let rk = rms(&kcol);
                let mut acc = 0.0f64;
                for a in 0..ne {
                    acc += ((rx[a] * rk[a]) * egate[a + b * ne]) as f64;
                }
                let dot = (acc as f32) * scale;
                let mag = dot.abs().max(1e-6).sqrt();
                let s = if dot < 0.0 { -1.0 } else { 1.0 };
                let mut g = 1.0 / (1.0 + (-(mag * s)).exp());
                if let Some(k) = keep {
                    g *= k[t];
                }
                for a in 0..ne {
                    let v = kv[t * n_kv + hc * ne + a];
                    out[t * ne * hc + b * ne + a] += v * g;
                }
            }
        }
        out
    }

    #[test]
    fn matches_reference_ones_gate() {
        let egate = vec![1.0f32; NE * HC];
        let mut x = x0();
        engram_inject(
            &mut x,
            &rows0(),
            QuantType::F32,
            &kv_weights(),
            &egate,
            None,
            &cfg(),
        )
        .unwrap();
        // w layout: row r contiguous 3 f32 (same as kv_weights())
        let mut w = [0.0f32; 18];
        w[0] = 1.0; // r0
        w[4] = 1.0; // r1
        w[8] = 1.0; // r2
        w[9] = 2.0; // r3
        w[13] = 2.0; // r4
        w[17] = 0.5; // r5
        let want = reference(&x0(), &rows0(), &w, &egate, None, 0.0);
        assert_eq!(x, want);
    }

    #[test]
    fn key_value_split_and_hand_values() {
        // Hand-computed for the synthetic geometry above (egate=ones, eps=0):
        //   kv[t0] = [1,2,4, 2,4,2], kv[t1] = [0.5,1,2, 1,2,1]
        //   key[a,b,t] = kv[t*6 + b*2 + a]:  t0: b0=[1,2] b1=[4,2]
        //   value[a,t] = kv[t*6 + 4 + a]:    t0=[4,2]     t1=[2,1]
        //   dot[t0,b0] = (1/2.5 + 4/2.5)/sqrt(2) = 2/sqrt(2) = sqrt(2)
        //   mag = sqrt(sqrt(2)); sign = +1; gate = sigmoid(mag)
        //   x[0,0,0] += value[0]*g = 4*g ; x[1,0,0] += 2*g
        let egate = vec![1.0f32; NE * HC];
        let mut x = x0();
        engram_inject(
            &mut x,
            &rows0(),
            QuantType::F32,
            &kv_weights(),
            &egate,
            None,
            &cfg(),
        )
        .unwrap();

        let dot = 2.0f32 / std::f32::consts::SQRT_2;
        let mag = dot.abs().sqrt();
        let g00 = sigmoid(mag); // (b=0, t=0)

        // value[t0] = [4, 2]
        assert!((x[0] - (1.0 + 4.0 * g00)).abs() < 1e-6, "x[0] = {}", x[0]);
        assert!((x[1] - (2.0 + 2.0 * g00)).abs() < 1e-6, "x[1] = {}", x[1]);

        // hc copy 1 at t0: x[b1] = [3,4], key = [4,2]
        //   rms(x) = [3,4]/sqrt(12.5); rms(key) = [4,2]/sqrt(10)
        //   dot = (3*4 + 4*2)/(sqrt(12.5)*sqrt(10)*sqrt(2)) = 20/sqrt(250)
        let dot01 = 20.0f32 / (12.5f32 * 10.0f32 * 2.0f32).sqrt();
        let g01 = sigmoid(dot01.sqrt());
        // value[t0] = [4, 2] — SAME value vector for every hc copy
        assert!((x[2] - (3.0 + 4.0 * g01)).abs() < 1e-6, "x[2] = {}", x[2]);
        assert!((x[3] - (4.0 + 2.0 * g01)).abs() < 1e-6, "x[3] = {}", x[3]);
        // per-copy gates differ -> proves gate is per (hc, token), not per token
        assert!((g00 - g01).abs() > 1e-3);
    }

    #[test]
    fn value_uses_last_rows_and_broadcasts_over_hc() {
        // Sentinel test: make ONLY the value rows (r4, r5) nonzero-ish and
        // check the update lands in x for BOTH hc copies with the same value
        // vector (scaled by per-copy gate).
        // w: r3=[0,0,0] r4=[0,0,1] r5=[0,0,0] -> value[a,t] = kv[4+a]
        //   value[0,t] = rows[2,t], value[1,t] = 0
        let w = f32_bytes(&[
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, // r0..r2 identity
            0.0, 0.0, 0.0, // r3 zero
            0.0, 0.0, 1.0, // r4: value[0] = rows[2]
            0.0, 0.0, 0.0, // r5 zero
        ]);
        let egate = vec![1.0f32; NE * HC];
        let mut x = x0();
        engram_inject(&mut x, &rows0(), QuantType::F32, &w, &egate, None, &cfg()).unwrap();
        // t0: rows[2] = 4 -> value = [4, 0]; t1: rows[2] = 2 -> value = [2, 0]
        let mut wv = [0.0f32; 18];
        wv[0] = 1.0;
        wv[4] = 1.0;
        wv[8] = 1.0;
        wv[14] = 1.0;
        let want = reference(&x0(), &rows0(), &wv, &egate, None, 0.0);
        assert_eq!(x, want);
        // explicit: x[0] (a=0,b=0,t=0) gained 4*g00; x[2] (a=0,b=1,t=0) gained 4*g01
        let g00 = x[0] - 1.0;
        let g01 = x[2] - 3.0;
        assert!(g00 > 0.0 && g01 > 0.0);
        assert!((g00 / 4.0 - g01 / 4.0).abs() < 0.5); // same value, different gates
                                                      // x[1] (a=1) unchanged: value[1] = 0
        assert_eq!(x[1], 2.0);
        assert_eq!(x[3], 4.0);
    }

    #[test]
    fn sign_of_zero_is_plus_one() {
        // egate = 0 -> dot = 0 -> sign(0) = +1 (step STRICT, vec.h:936) ->
        // gate = sigmoid(+sqrt(1e-6)) = sigmoid(1e-3) > 0.5.
        let egate = vec![0.0f32; NE * HC];
        let mut x = x0();
        engram_inject(
            &mut x,
            &rows0(),
            QuantType::F32,
            &kv_weights(),
            &egate,
            None,
            &cfg(),
        )
        .unwrap();
        let want = sigmoid(1e-3f32);
        // value[t0] = [4, 2]; x[0] = 1 + 4*want
        assert!((x[0] - (1.0 + 4.0 * want)).abs() < 1e-6, "x[0] = {}", x[0]);
        assert!(want > 0.5, "sign(0) must be +1, gate > 0.5");
    }

    #[test]
    fn negative_dot_gives_gate_below_half() {
        // egate negative -> dot < 0 -> sign = -1 -> gate < 0.5
        let egate = vec![-1.0f32; NE * HC];
        let mut x = x0();
        engram_inject(
            &mut x,
            &rows0(),
            QuantType::F32,
            &kv_weights(),
            &egate,
            None,
            &cfg(),
        )
        .unwrap();
        let dot = -(2.0f32 / std::f32::consts::SQRT_2);
        let want = sigmoid(-(dot.abs().sqrt()));
        // value[t0] = [4, 2]
        assert!((x[0] - (1.0 + 4.0 * want)).abs() < 1e-6, "x[0] = {}", x[0]);
        assert!(want < 0.5);
    }

    #[test]
    fn clamp_floor_at_1e_minus_6() {
        // tiny egate -> |dot| << 1e-6 -> mag = sqrt(1e-6) = 1e-3 exactly
        let egate = vec![1e-9f32; NE * HC];
        let mut x = x0();
        engram_inject(
            &mut x,
            &rows0(),
            QuantType::F32,
            &kv_weights(),
            &egate,
            None,
            &cfg(),
        )
        .unwrap();
        let want = sigmoid(1e-3f32);
        // value[t0] = [4, 2]
        assert!((x[0] - (1.0 + 4.0 * want)).abs() < 1e-6, "x[0] = {}", x[0]);
    }

    #[test]
    fn keep_masks_tokens() {
        // keep = [0, 1]: token 0 gate zeroed (x untouched), token 1 scaled.
        let egate = vec![1.0f32; NE * HC];
        let keep = [0.0f32, 1.0];
        let mut x = x0();
        let x_ref = {
            let mut y = x0();
            engram_inject(
                &mut y,
                &rows0(),
                QuantType::F32,
                &kv_weights(),
                &egate,
                Some(&keep),
                &cfg(),
            )
            .unwrap();
            y
        };
        engram_inject(
            &mut x,
            &rows0(),
            QuantType::F32,
            &kv_weights(),
            &egate,
            Some(&keep),
            &cfg(),
        )
        .unwrap();
        assert_eq!(x, x_ref);
        // token 0 (x[0..4]) unchanged from x0
        assert_eq!(&x[0..4], &[1.0, 2.0, 3.0, 4.0]);
        // token 1 changed
        assert_ne!(x[4], 5.0);
    }

    #[test]
    fn rms_norm_dimension_is_n_embd_per_hc_token() {
        // If rms normalized over the wrong axis (e.g. over hc or nt), the
        // per-(b,t) scales would differ. Build x where copy b=1 is a large
        // multiple of copy b=0 at t=0; rms makes them IDENTICAL, so the two
        // copies' dots must differ ONLY via key/egate — verify against
        // ops::rmsnorm on the exact slices.
        let egate = vec![1.0f32; NE * HC];
        let mut x = vec![1.0, 2.0, 10.0, 20.0, 5.0, 6.0, 7.0, 8.0];
        engram_inject(
            &mut x,
            &rows0(),
            QuantType::F32,
            &kv_weights(),
            &egate,
            None,
            &cfg(),
        )
        .unwrap();
        // rms of [1,2] and [10,20] are identical -> the x-side rms factor is
        // the SAME for both copies; verify gate[b1] from rms(key[b1]) alone.
        // key[b1, t0] = kv[2..4] = [4, 2] (NOT [2,4] — order matters).
        let mut rk = [0.0f32; NE];
        rms_norm_row(&[4.0, 2.0], 0.0, &mut rk);
        let mut acc = 0.0f64;
        for a in 0..NE {
            // rms(x[t0,b1]) == rms([1,2]) == [1,2]/sqrt(2.5)
            let rxv = [1.0f32, 2.0][a] / 2.5f32.sqrt();
            acc += ((rxv * rk[a]) * 1.0) as f64;
        }
        let dot = (acc as f32) / std::f32::consts::SQRT_2;
        let g = sigmoid(dot.sqrt());
        // value[t0] = [4, 2]; x[2] (a=0, b=1) gained 4*g
        assert!((x[2] - (10.0 + 4.0 * g)).abs() < 1e-5, "x[2] = {}", x[2]);
    }

    #[test]
    fn rejects_bad_lengths() {
        let egate = vec![1.0f32; NE * HC];
        let mut x = x0();
        let e = engram_inject(
            &mut x,
            &[0.0; 5],
            QuantType::F32,
            &kv_weights(),
            &egate,
            None,
            &cfg(),
        );
        assert!(e.is_err());
        let e = engram_inject(
            &mut x,
            &rows0(),
            QuantType::F32,
            &kv_weights(),
            &[1.0; 3],
            None,
            &cfg(),
        );
        assert!(e.is_err());
        let e = engram_inject(
            &mut x,
            &rows0(),
            QuantType::F32,
            &kv_weights(),
            &egate,
            Some(&[1.0, 2.0, 3.0]),
            &cfg(),
        );
        assert!(e.is_err());
    }

    // ------------------------------------------------------------------
    // D1 gather
    // ------------------------------------------------------------------

    #[test]
    fn row_offset_and_page_math() {
        // real model: table @ 192, Q5_K 176 B/row
        assert_eq!(engram_row_offset(192, 176, 0), 192);
        assert_eq!(engram_row_offset(192, 176, 1), 368);
        assert_eq!(engram_row_offset(192, 176, 23), 192 + 23 * 176);
        // row inside one page
        assert_eq!(page_range(192, 176), (0, 4096));
        // row straddling a page boundary -> two pages
        assert_eq!(page_range(4000, 176), (0, 8192));
        // exactly page-aligned start
        assert_eq!(page_range(4096, 176), (4096, 8192));
        // len ending exactly on a boundary does not over-extend
        assert_eq!(page_range(4096 - 176, 176), (0, 4096));
    }

    #[test]
    fn plan_merges_and_validates() {
        // contiguous rows 0..3 with 2048 B rows @ 0:
        //   row0 [0,2048) row1 [2048,4096) -> pages (0,4096)
        //   row2 [4096,6144) row3 -> pages (4096,8192)
        // adjacent ranges merge -> one range (0, 8192)
        let ids = [0i32, 1, 2, 3];
        let p = plan_engram_preads(&ids, 0, 2048, 1_000_000).unwrap();
        assert_eq!(p, vec![(0, 8192)]);

        // scattered rows -> separate ranges, sorted
        let ids = [2000i32, 0, 1000];
        let p = plan_engram_preads(&ids, 192, 176, 1_000_000).unwrap();
        assert_eq!(p.len(), 3);
        assert!(p[0].0 < p[1].0 && p[1].0 < p[2].0);
        // every range page-aligned
        for &(s, e) in &p {
            assert_eq!(s % D1_PAGE, 0);
            assert_eq!(e % D1_PAGE, 0);
            assert!(e > s);
        }
        // duplicates collapse
        let ids = [5i32, 5, 5];
        let p = plan_engram_preads(&ids, 192, 176, 1_000_000).unwrap();
        assert_eq!(p.len(), 1);

        // out of range
        assert!(plan_engram_preads(&[-1], 192, 176, 10).is_err());
        assert!(plan_engram_preads(&[10], 192, 176, 10).is_err());
    }

    #[test]
    fn gather_dequantizes_and_scatters_token_major() {
        // synthetic table: n_rows rows of 256 elems, Q5_K (176 B), at offset
        // 192. Random-ish bytes -> arbitrary valid Q5_K blocks.
        let n_rows: u64 = 5000;
        let row_bytes = 176usize;
        let table_offset = 192u64;
        // pad a page past the table end: the last row's page-aligned range can
        // extend past the tensor (in the real engine the shard file continues)
        let mut table = vec![0u8; (table_offset + n_rows * row_bytes as u64 + D1_PAGE) as usize];
        // deterministic pseudo-random fill (no rand dep): LCG bytes
        let mut s = 0x12345678u64;
        for b in table[table_offset as usize..].iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        // rows: 2 tokens x 24 cols; ids reference distinct + duplicate rows
        let n_cols = 24usize;
        let nt = 2usize;
        let ids: Vec<i32> = (0..nt * n_cols)
            .map(|i| ((i as u64 * 137 + 11) % n_rows) as i32)
            .collect();
        let rows_dim = n_cols * 256;
        let mut out = vec![f32::NAN; rows_dim * nt];
        let mut scratch = Vec::new();

        // fake reader: serves from `table`, records call offsets
        let mut calls: Vec<(u64, usize)> = Vec::new();
        let tbl = &table;
        let mut read = |off: u64, buf: &mut [u8]| -> std::io::Result<()> {
            calls.push((off, buf.len()));
            let o = off as usize;
            if o + buf.len() > tbl.len() {
                return Err(std::io::Error::other("oob"));
            }
            buf.copy_from_slice(&tbl[o..o + buf.len()]);
            Ok(())
        };
        let spec = EngramTableSpec {
            qt: QuantType::Q5_K,
            row_elems: 256,
            table_offset,
            n_table_rows: n_rows,
        };
        gather_engram_rows(&ids, n_cols, &spec, &mut read, &mut out, &mut scratch).unwrap();

        // every pread page-aligned; scratch sized to max range
        let plan = plan_engram_preads(&ids, table_offset, row_bytes as u64, n_rows).unwrap();
        assert_eq!(scratch.len(), max_plan_len(&plan));
        for &(off, _len) in &calls {
            assert_eq!(off % D1_PAGE, 0, "pread offset {off} not page-aligned");
        }
        assert_eq!(calls.len(), plan.len(), "one pread per merged range");

        // each row dequantized independently (get_rows = exact dequantize).
        // Random bytes can carry NaN/Inf fp16 scales -> compare NaN-aware
        // (NaN == NaN counts as equal; bit patterns are identical anyway).
        let mut expect = vec![0.0f32; 256];
        for (i, &id) in ids.iter().enumerate() {
            let off = (table_offset + id as u64 * row_bytes as u64) as usize;
            dequantize_row(QuantType::Q5_K, &table[off..off + row_bytes], &mut expect).unwrap();
            for (j, (&got, &want)) in out[i * 256..(i + 1) * 256]
                .iter()
                .zip(expect.iter())
                .enumerate()
            {
                // bit-exact (NaN payloads included)
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "row {i} (id {id}) elem {j}: {got} != {want}"
                );
            }
        }
    }

    #[test]
    fn gather_rejects_bad_ids_and_shapes() {
        let spec = EngramTableSpec {
            qt: QuantType::Q5_K,
            row_elems: 256,
            table_offset: 192,
            n_table_rows: 100,
        };
        let ids = [0i32, 999];
        let mut out = vec![0.0f32; 2 * 256];
        let mut scratch = Vec::new();
        let mut read = |_o: u64, _b: &mut [u8]| -> std::io::Result<()> { Ok(()) };
        // id 999 >= n_table_rows 100 -> error
        assert!(gather_engram_rows(&ids, 2, &spec, &mut read, &mut out, &mut scratch).is_err());
        // wrong out len
        let ids = [0i32, 1];
        assert!(
            gather_engram_rows(&ids, 2, &spec, &mut read, &mut out[..100], &mut scratch).is_err()
        );
    }

    #[test]
    fn gather_row_spanning_two_pages() {
        // choose table_offset/row_bytes so a row straddles a page boundary:
        // off = 4096 - 88 = 4008, len = 176 -> [4008, 4184) crosses 4096.
        let row_bytes = 176u64;
        let table_offset = 4096u64 - 88;
        let ids = [0i32, 1];
        // row0: [4008, 4184) -> pages (0, 8192)
        // row1: off = 4008+176 = 4184 -> (0, 8192) merged with row0
        let p = plan_engram_preads(&ids, table_offset, row_bytes, 100).unwrap();
        assert_eq!(p, vec![(0, 8192)]);
        assert_eq!(max_plan_len(&p), 8192);

        // serve a synthetic table and verify both rows dequantize correctly
        // (table padded to cover the full merged page range)
        let table = vec![7u8; 8192usize];
        let mut expect0 = [0.0f32; 256];
        let mut expect1 = [0.0f32; 256];
        dequantize_row(
            QuantType::Q5_K,
            &table[table_offset as usize..][..176],
            &mut expect0,
        )
        .unwrap();
        dequantize_row(
            QuantType::Q5_K,
            &table[(table_offset + row_bytes) as usize..][..176],
            &mut expect1,
        )
        .unwrap();
        let mut out = vec![0.0f32; 512];
        let mut scratch = Vec::new();
        let tbl = &table;
        let mut read = |off: u64, buf: &mut [u8]| -> std::io::Result<()> {
            buf.copy_from_slice(&tbl[off as usize..off as usize + buf.len()]);
            Ok(())
        };
        let spec = EngramTableSpec {
            qt: QuantType::Q5_K,
            row_elems: 256,
            table_offset,
            n_table_rows: 100,
        };
        gather_engram_rows(&ids, 2, &spec, &mut read, &mut out, &mut scratch).unwrap();
        assert_eq!(&out[..256], &expect0[..]);
        assert_eq!(&out[256..], &expect1[..]);
    }

    #[test]
    fn gather_batched_matches_sequential() {
        // N2-1 Step 2: the batched seam (gather_engram_rows_batched) must
        // produce BIT-IDENTICAL rows to the sequential seam on the same
        // table + ids, and must issue exactly ONE batch call for the whole
        // gather (all planned ranges together).
        let n_rows: u64 = 5000;
        let row_bytes = 176usize;
        let table_offset = 192u64;
        let mut table = vec![0u8; (table_offset + n_rows * row_bytes as u64 + D1_PAGE) as usize];
        let mut s = 0x12345678u64;
        for b in table[table_offset as usize..].iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        let n_cols = 24usize;
        let nt = 3usize;
        let ids: Vec<i32> = (0..nt * n_cols)
            .map(|i| ((i as u64 * 137 + 11) % n_rows) as i32)
            .collect();
        let rows_dim = n_cols * 256;
        let spec = EngramTableSpec {
            qt: QuantType::Q5_K,
            row_elems: 256,
            table_offset,
            n_table_rows: n_rows,
        };
        let mut out_seq = vec![0.0f32; rows_dim * nt];
        let mut out_batch = vec![0.0f32; rows_dim * nt];
        let mut scratch = Vec::new();
        {
            let tbl = &table;
            let mut read = |off: u64, buf: &mut [u8]| -> std::io::Result<()> {
                buf.copy_from_slice(&tbl[off as usize..off as usize + buf.len()]);
                Ok(())
            };
            gather_engram_rows(&ids, n_cols, &spec, &mut read, &mut out_seq, &mut scratch).unwrap();
        }
        let mut batch_calls: Vec<(Vec<(u64, usize)>, usize)> = Vec::new();
        {
            let tbl = &table;
            let mut read_batch =
                |ranges: &[(u64, usize)], bufs: &mut [Vec<u8>]| -> std::io::Result<()> {
                    batch_calls.push((ranges.to_vec(), bufs.len()));
                    for (k, &(off, len)) in ranges.iter().enumerate() {
                        bufs[k].copy_from_slice(&tbl[off as usize..off as usize + len]);
                    }
                    Ok(())
                };
            gather_engram_rows_batched(&ids, n_cols, &spec, &mut read_batch, &mut out_batch)
                .unwrap();
        }
        assert_eq!(batch_calls.len(), 1, "one batch call for the whole gather");
        let plan = plan_engram_preads(&ids, table_offset, row_bytes as u64, n_rows).unwrap();
        assert_eq!(
            batch_calls[0].0.len(),
            plan.len(),
            "one job per merged range"
        );
        assert_eq!(batch_calls[0].1, plan.len(), "one buf per merged range");
        for (i, (&a, &b)) in out_seq.iter().zip(out_batch.iter()).enumerate() {
            // bit-exact (NaN payloads included)
            assert_eq!(a.to_bits(), b.to_bits(), "elem {i} differs");
        }
    }
}
