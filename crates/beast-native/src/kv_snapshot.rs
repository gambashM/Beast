//! N3-3 Step 3: page-aligned SSD KV page snapshots via `beast_io`.
//!
//! Immutable, checksummed `Dsv4State` snapshots persisted to NVMe, keyed by
//! exact token-prefix hash + model/hparams/kv-dtype digest + CRC32.
//!
//! ============ FORMAT ============
//! File `<dir>/<prefix:016x>-<digest:016x>.bin`, 4096-byte pages.
//! - Page 0 (4096 B): 256-byte header + section directory (16 B/entry:
//!   `u32 id, u32 reserved, u64 len`), rest zero.
//!   Header (all little-endian): magic `BEASTKV1` [0..8], `u32 version=1`,
//!   `u32 dtype` (0=fp16, 1=fp8, 2=fp4), `u64 n_tokens, n_layer,
//!   window_k_dim, comp_row_dim, n_rot, n_sink, n_swa`, `u8 slot_keeping`
//!   (+7 pad), `u64 prefix_hash, digest, crc32, payload_len, n_sections`,
//!   reserved to 256 B.
//! - Payload: one section per id, each starting on a 4096 boundary, zero
//!   padded between sections. CRC32 (IEEE, poly 0xEDB88320) covers the
//!   payload only: `file[4096..]`, inter-section padding included. The
//!   header (incl. CRC field) is NOT covered; a header-field lie is caught
//!   by the explicit prefix/digest/dtype/geometry checks on load.
//!   Sections: 0 window K (all layers, `n_tokens` rows each) — fp16: f16
//!   bytes of the (already F16-rounded) f32 buffers; fp8/fp4: the packed
//!   buffers verbatim (never dequantized). 1 comp rows — per-layer `u32`
//!   row count (0 = absent) then the rows in the same storage layout.
//!   2 compressor scratch: raw f32 `s_kv`/`s_sc`
//!   per source layer. 3 top-k: `n_layer` x `u32` widths, then each
//!   present layer's ids. 4 cand: `u32 k` + flag byte + ids. 5 resident
//!   sink rows (f32, per layer slot-presence). 6 resident recent rings
//!   (f32 + `u64` position). A layer with `None` contributes zero bytes
//!   for its section part (presence is encoded by length checks).
//!
//! ============ ATOMICITY / INVALIDATION ============
//! Save writes `<key>.tmp` (page-aligned, flushed via `beast_io` Direct
//! I/O write when available, else buffered `sync_all`), then renames over
//! `<key>.bin`. A crash leaves only a `.tmp` orphan, never a corrupt
//! `.bin`; loads only ever open `.bin`. On load, ANY failure (missing,
//! bad magic/version/dtype/geometry, prefix/digest mismatch, CRC
//! mismatch, truncation) deletes the `.bin` and reports `Miss` so the
//! caller falls back to a cold prefill.
//!
//! ============ WARM RESTORE ============
//! Snapshots are taken after a dense prefill in streaming (`--incr`)
//! mode only: dense recompute rewrites every KV buffer from `cur`, so a
//! restore there would be overwritten layer by layer. On a hit, the state
//! is installed with its LAST token dropped (`Dsv4State::drop_last_token`)
//! and the next single-token step at `pos == n_tokens` re-pushes that
//! row from its own `cur` — bit-identical to the dense prefill's last
//! position, so decode continues exactly as after a cold prefill while
//! the dense nt-token forward is skipped. Resident (slot-keeping) rows
//! are stored verbatim, not re-derived from packed bytes.
//!
//! Default directory: `BEAST_NATIVE_KV_SNAPSHOT_DIR`, else
//! `std::env::temp_dir()/beast-kv-cache`. Disable:
//! `BEAST_NATIVE_NO_KV_SNAPSHOT=1` or `--no-kv-snapshot`. Default ON
//! for `--incr` only (see above).
//!
//! No new dependencies; zero unsafe (crate forbid).

use std::io;
use std::path::{Path, PathBuf};

use crate::attention::{Dsv4State, SnapshotFields};
use crate::loader::Deepseek41Hparams;
use crate::quant::{f32_to_fp16, fp16_to_f32, KvDtype};

pub const PAGE_SIZE: usize = 4096;
pub const HEADER_SIZE: usize = 256;
const MAGIC: &[u8; 8] = b"BEASTKV1";
const VERSION: u32 = 1;

const SEC_WINDOW_K: u32 = 0;
const SEC_COMP_ROWS: u32 = 1;
const SEC_COMP_SCRATCH: u32 = 2;
const SEC_TOPK: u32 = 3;
const SEC_CAND: u32 = 4;
const SEC_RESIDENT_SINK: u32 = 5;
const SEC_RESIDENT_RECENT: u32 = 6;

#[derive(Debug, thiserror::Error)]
pub enum SnapshotError {
    #[error("io: {0}")]
    Io(#[from] io::Error),
    #[error("snapshot: {0}")]
    Bad(String),
}

/// Why a restore missed (diagnostics only; every miss deletes the file).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissReason {
    Missing,
    BadHeader,
    BadGeometry,
    PrefixMismatch,
    DigestMismatch,
    CrcMismatch,
    Truncated,
    DtypeMismatch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadOutcome {
    Hit,
    Miss(MissReason),
}

fn fnv1a64(data: &[u8], mut h: u64) -> u64 {
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Exact token-prefix hash: FNV-1a over `n_tokens` (u64 LE) then each
/// token id (u32 LE). Any token difference changes the key.
pub fn prefix_hash(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv1a64(&tokens.len().to_le_bytes(), h);
    for &t in tokens {
        h = fnv1a64(&t.to_le_bytes(), h);
    }
    h
}

fn push_u64(h: &mut u64, v: u64) {
    *h = fnv1a64(&v.to_le_bytes(), *h);
}
fn push_u32(h: &mut u64, v: u32) {
    *h = fnv1a64(&v.to_le_bytes(), *h);
}
fn push_f32(h: &mut u64, v: f32) {
    *h = fnv1a64(&v.to_le_bytes(), *h);
}
fn push_usize(h: &mut u64, v: usize) {
    push_u64(h, v as u64);
}
fn push_slice_u32(h: &mut u64, v: &[u32]) {
    push_usize(h, v.len());
    for &x in v {
        push_u32(h, x);
    }
}
fn push_slice_u64(h: &mut u64, v: &[u64]) {
    push_usize(h, v.len());
    for &x in v {
        push_u64(h, x);
    }
}
fn push_slice_f32(h: &mut u64, v: &[f32]) {
    push_usize(h, v.len());
    for &x in v {
        push_f32(h, x);
    }
}

/// Model/hparams/kv-dtype digest: FNV-1a over the attention-relevant
/// hparams fields + dtype name + `model_identity` (caller-supplied
/// shard layout: shard names, `n_tensors`, `total_tensor_bytes`).
pub fn digest(hp: &Deepseek41Hparams, dtype: KvDtype, model_identity: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv1a64(b"beast-kv-snapshot-v1", h);
    push_usize(&mut h, hp.n_layer);
    push_usize(&mut h, hp.n_embd);
    push_usize(&mut h, hp.n_embd_out);
    push_usize(&mut h, hp.ple_head_dim);
    push_usize(&mut h, hp.n_vocab);
    push_usize(&mut h, hp.n_head);
    push_usize(&mut h, hp.n_head_kv);
    push_usize(&mut h, hp.n_embd_head);
    push_usize(&mut h, hp.n_rot);
    push_usize(&mut h, hp.q_lora_rank);
    push_usize(&mut h, hp.o_groups);
    push_usize(&mut h, hp.o_lora_rank);
    push_usize(&mut h, hp.n_swa);
    push_f32(&mut h, hp.norm_rms_eps);
    push_usize(&mut h, hp.context_length);
    push_slice_u32(&mut h, &hp.compress_ratios);
    push_f32(&mut h, hp.compress_rope_freq_base);
    push_slice_u32(&mut h, &hp.kv_source_layers);
    push_slice_u32(&mut h, &hp.indexer_source_layers);
    push_usize(&mut h, hp.indexer_top_k);
    push_usize(&mut h, hp.indexer_n_head);
    push_usize(&mut h, hp.indexer_head_size);
    push_u32(&mut h, hp.indexer_cand_src as u32);
    push_usize(&mut h, hp.indexer_cand_topk_blocks);
    push_usize(&mut h, hp.indexer_cand_block_size);
    push_f32(&mut h, hp.rope_freq_base);
    push_f32(&mut h, hp.rope_scaling_factor);
    push_usize(&mut h, hp.rope_orig_ctx);
    push_f32(&mut h, hp.rope_beta_fast);
    push_f32(&mut h, hp.rope_beta_slow);
    push_usize(&mut h, hp.hc_mult);
    push_f32(&mut h, hp.hc_eps);
    push_usize(&mut h, hp.hc_sinkhorn_iters);
    push_usize(&mut h, hp.n_expert);
    push_usize(&mut h, hp.n_expert_used);
    push_usize(&mut h, hp.n_expert_shared);
    push_usize(&mut h, hp.n_ff_exp);
    push_u32(&mut h, hp.expert_weights_norm as u32);
    push_f32(&mut h, hp.expert_weights_scale);
    push_u32(&mut h, hp.expert_gating_func as u32);
    push_slice_u32(&mut h, &hp.ple_layers);
    push_usize(&mut h, hp.ple_ngram_size);
    push_usize(&mut h, hp.ple_heads_per_ngram);
    push_slice_u32(&mut h, &hp.ple_head_offsets);
    push_slice_u32(&mut h, &hp.ple_head_vocab_sizes);
    push_slice_u64(&mut h, &hp.ple_layer_multipliers);
    push_u32(&mut h, hp.engram_pad_id);
    push_slice_f32(&mut h, &hp.swiglu_clamp_exp);
    push_slice_f32(&mut h, &hp.swiglu_clamp_shexp);
    h = fnv1a64(dtype.name().as_bytes(), h);
    h = fnv1a64(model_identity.as_bytes(), h);
    h
}

pub fn snapshot_path(dir: &Path, prefix: u64, digest: u64) -> PathBuf {
    dir.join(format!("kv-{prefix:016x}-{digest:016x}.bin"))
}

fn tmp_path(bin: &Path) -> PathBuf {
    let mut s = bin.as_os_str().to_owned();
    s.push(".tmp");
    PathBuf::from(s)
}

pub fn snapshot_disabled_by_env() -> bool {
    std::env::var("BEAST_NATIVE_NO_KV_SNAPSHOT").is_ok_and(|v| v == "1")
}

/// Resolve snapshot directory: explicit flag wins; then
/// `BEAST_NATIVE_KV_SNAPSHOT_DIR`; then `temp_dir()/beast-kv-cache`.
/// `None` when disabled (`--no-kv-snapshot` or env `=1`).
pub fn resolve_snapshot_dir(flag: Option<&Path>, no_snapshot: bool) -> Option<PathBuf> {
    if no_snapshot || snapshot_disabled_by_env() {
        return None;
    }
    if let Some(p) = flag {
        return Some(p.to_path_buf());
    }
    if let Ok(d) = std::env::var("BEAST_NATIVE_KV_SNAPSHOT_DIR") {
        if !d.is_empty() {
            return Some(PathBuf::from(d));
        }
    }
    Some(std::env::temp_dir().join("beast-kv-cache"))
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    crc ^ 0xFFFF_FFFF
}

fn dtype_code(dt: KvDtype) -> u32 {
    match dt {
        KvDtype::Fp16 => 0,
        KvDtype::Fp8 => 1,
        KvDtype::Fp4 => 2,
    }
}

fn dtype_from_code(c: u32) -> Option<KvDtype> {
    match c {
        0 => Some(KvDtype::Fp16),
        1 => Some(KvDtype::Fp8),
        2 => Some(KvDtype::Fp4),
        _ => None,
    }
}

fn put_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn put_u64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
fn put_f32s(out: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}
fn put_u32s(out: &mut Vec<u8>, vals: &[u32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Serialize one section's bytes (no padding; padding added by caller).
fn section_window_k(f: &SnapshotFields) -> Vec<u8> {
    let mut out = Vec::new();
    match f.dtype {
        KvDtype::Fp16 => {
            for rows in f.window_k.iter().flatten() {
                for &v in rows {
                    out.extend_from_slice(&f32_to_fp16(v).to_le_bytes());
                }
            }
        }
        _ => {
            for b in f.window_k_packed.iter().flatten() {
                out.extend_from_slice(b);
            }
        }
    }
    out
}

fn section_comp_rows(f: &SnapshotFields) -> Vec<u8> {
    // Layout: per layer: u32 n_rows (0 = absent), then n_rows rows
    // (f16 bytes for Fp16; packed bytes for fp8/fp4). Row counts vary
    // per source (floor(n_tokens / ratio)), hence the explicit prefix.
    let mut out = Vec::new();
    match f.dtype {
        KvDtype::Fp16 => {
            for slot in &f.comp_rows {
                match slot {
                    Some(rows) => {
                        out.extend_from_slice(
                            &((rows.len() / f.comp_row_dim) as u32).to_le_bytes(),
                        );
                        for &v in rows {
                            out.extend_from_slice(&f32_to_fp16(v).to_le_bytes());
                        }
                    }
                    None => out.extend_from_slice(&0u32.to_le_bytes()),
                }
            }
        }
        _ => {
            let rl = crate::quant::packed_row_len(
                &[
                    (0, f.window_k_dim),
                    (f.window_k_dim, f.comp_row_dim - f.window_k_dim),
                ],
                f.n_rot,
                f.dtype,
            );
            for slot in &f.comp_rows_packed {
                match slot {
                    Some(b) => {
                        out.extend_from_slice(&((b.len() / rl) as u32).to_le_bytes());
                        out.extend_from_slice(b);
                    }
                    None => out.extend_from_slice(&0u32.to_le_bytes()),
                }
            }
        }
    }
    out
}

fn section_comp_scratch(f: &SnapshotFields) -> Vec<u8> {
    // Layout: per layer: u64 kv_len, f32[kv_len], u64 sc_len, f32[sc_len].
    let mut out = Vec::new();
    for slot in &f.comp_scratch {
        match slot {
            Some((kv, sc)) => {
                out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
                put_f32s(&mut out, kv);
                out.extend_from_slice(&(sc.len() as u64).to_le_bytes());
                put_f32s(&mut out, sc);
            }
            None => {
                out.extend_from_slice(&0u64.to_le_bytes());
                out.extend_from_slice(&0u64.to_le_bytes());
            }
        }
    }
    out
}

fn section_topk(f: &SnapshotFields) -> Vec<u8> {
    let mut out = Vec::new();
    put_u32s(
        &mut out,
        &f.topk_k.iter().map(|&k| k as u32).collect::<Vec<u32>>(),
    );
    for slot in &f.topk {
        if let Some(ids) = slot {
            out.extend_from_slice(&(ids.len() as u64).to_le_bytes());
            put_u32s(&mut out, ids);
        } else {
            out.extend_from_slice(&0u64.to_le_bytes());
        }
    }
    out
}

fn section_cand(f: &SnapshotFields) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(match f.cand_sel {
        Some(_) => 1,
        None => 0,
    });
    out.extend_from_slice(&(f.cand_k as u32).to_le_bytes());
    if let Some(ids) = &f.cand_sel {
        out.extend_from_slice(&(ids.len() as u64).to_le_bytes());
        put_u32s(&mut out, ids);
    }
    out
}

fn section_resident_sink(f: &SnapshotFields) -> Vec<u8> {
    let mut out = Vec::new();
    for slot in &f.resident_sink {
        match slot {
            Some(rows) => {
                out.extend_from_slice(&(rows.len() as u32).to_le_bytes());
                for r in rows {
                    if r.is_empty() {
                        out.push(0);
                    } else {
                        out.push(1);
                        put_f32s(&mut out, r);
                    }
                }
            }
            None => out.extend_from_slice(&0u32.to_le_bytes()),
        }
    }
    out
}

fn section_resident_recent(f: &SnapshotFields) -> Vec<u8> {
    let mut out = Vec::new();
    for ring in &f.resident_recent {
        out.extend_from_slice(&(ring.len() as u32).to_le_bytes());
        for (pos, row) in ring {
            out.extend_from_slice(&(*pos as u64).to_le_bytes());
            put_f32s(&mut out, row);
        }
    }
    out
}

fn build_sections(f: &SnapshotFields) -> Vec<(u32, Vec<u8>)> {
    vec![
        (SEC_WINDOW_K, section_window_k(f)),
        (SEC_COMP_ROWS, section_comp_rows(f)),
        (SEC_COMP_SCRATCH, section_comp_scratch(f)),
        (SEC_TOPK, section_topk(f)),
        (SEC_CAND, section_cand(f)),
        (SEC_RESIDENT_SINK, section_resident_sink(f)),
        (SEC_RESIDENT_RECENT, section_resident_recent(f)),
    ]
}

fn align_up(n: usize) -> usize {
    n.div_ceil(PAGE_SIZE) * PAGE_SIZE
}

/// Write `data` (must be a multiple of 4096) to `path` via `beast_io`
/// Direct I/O when available, else buffered + `sync_all`.
fn write_page_aligned(path: &Path, data: &[u8]) -> io::Result<()> {
    debug_assert!(data.len().is_multiple_of(PAGE_SIZE));
    if beast_ffi::available() {
        // Direct I/O requires a 4 KiB-aligned buffer (no unsafe in this
        // crate): over-allocate a Vec and take the aligned sub-slice.
        let mut buf = vec![0u8; data.len() + PAGE_SIZE];
        let off = (PAGE_SIZE - (buf.as_ptr() as usize % PAGE_SIZE)) % PAGE_SIZE;
        buf[off..off + data.len()].copy_from_slice(data);
        let r = beast_ffi::write_direct_file(path, &buf[off..off + data.len()]);
        match r {
            Ok(()) => return Ok(()),
            Err(e) => {
                eprintln!("kv-snapshot: beast_io direct write failed ({e}) — buffered fallback")
            }
        }
    }
    let mut f = std::fs::File::create(path)?;
    io::Write::write_all(&mut f, data)?;
    f.sync_all()
}

/// Serialize + atomically persist `state` for `tokens`. Returns the
/// `.bin` path. Failures leave at most a `.tmp` orphan.
pub fn save(state: &Dsv4State, dir: &Path, tokens: &[u32], digest: u64) -> io::Result<PathBuf> {
    let f = state.snapshot_fields();
    std::fs::create_dir_all(dir)?;
    let prefix = prefix_hash(tokens);
    let bin = snapshot_path(dir, prefix, digest);
    let sections = build_sections(&f);
    // payload with page-aligned sections
    let mut payload: Vec<u8> = Vec::new();
    for (_, bytes) in &sections {
        payload.extend_from_slice(bytes);
        while !payload.len().is_multiple_of(PAGE_SIZE) {
            payload.push(0);
        }
    }
    let crc = crc32(&payload);
    let mut header = vec![0u8; PAGE_SIZE];
    header[0..8].copy_from_slice(MAGIC);
    put_u32(&mut header, 8, VERSION);
    put_u32(&mut header, 12, dtype_code(f.dtype));
    put_u64(&mut header, 16, f.n_tokens as u64);
    put_u64(&mut header, 24, f.n_layer as u64);
    put_u64(&mut header, 32, f.window_k_dim as u64);
    put_u64(&mut header, 40, f.comp_row_dim as u64);
    put_u64(&mut header, 48, f.n_rot as u64);
    put_u64(&mut header, 56, f.n_sink as u64);
    put_u64(&mut header, 64, f.n_swa as u64);
    header[72] = f.slot_keeping as u8;
    put_u64(&mut header, 80, prefix);
    put_u64(&mut header, 88, digest);
    put_u64(&mut header, 96, crc as u64);
    put_u64(&mut header, 104, payload.len() as u64);
    put_u64(&mut header, 112, sections.len() as u64);
    for (i, (id, bytes)) in sections.iter().enumerate() {
        let off = HEADER_SIZE + i * 16;
        put_u32(&mut header, off, *id);
        put_u64(&mut header, off + 8, bytes.len() as u64);
    }
    let mut file = header;
    file.extend_from_slice(&payload);
    let tmp = tmp_path(&bin);
    write_page_aligned(&tmp, &file)?;
    std::fs::rename(&tmp, &bin)?;
    Ok(bin)
}

/// Expected geometry a restore must match (from the backend's cfg).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpectedGeometry {
    pub n_layer: usize,
    pub window_k_dim: usize,
    pub comp_row_dim: usize,
    pub n_rot: usize,
    pub n_sink: usize,
    pub n_swa: usize,
    pub dtype: KvDtype,
}

/// Cursor over one section's bytes.
struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], SnapshotError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| SnapshotError::Bad("section cursor overflow".into()))?;
        let s = self.b.get(self.pos..end).ok_or_else(|| {
            SnapshotError::Bad(format!("section truncated at {} (need {n})", self.pos))
        })?;
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, SnapshotError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, SnapshotError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, SnapshotError> {
        let s = self.take(n * 4)?;
        Ok(s.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
    fn u32s(&mut self, n: usize) -> Result<Vec<u32>, SnapshotError> {
        let s = self.take(n * 4)?;
        Ok(s.as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
    fn done(&self) -> bool {
        self.pos == self.b.len()
    }
}

fn parse_window_k(b: &[u8], f: &mut SnapshotFields) -> Result<(), SnapshotError> {
    match f.dtype {
        // All layers hold n_tokens rows after a full prefill (the only
        // state `save` is called on); each layer consumes a fixed block.
        KvDtype::Fp16 => {
            let row_bytes = f.window_k_dim * 2;
            let mut r = Reader { b, pos: 0 };
            let mut out = Vec::with_capacity(f.n_layer);
            for _ in 0..f.n_layer {
                let raw = r.take(f.n_tokens * row_bytes)?;
                let mut rows = Vec::with_capacity(f.n_tokens * f.window_k_dim);
                for c in raw.as_chunks::<2>().0 {
                    rows.push(fp16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                }
                out.push(Some(rows));
            }
            if !r.done() {
                return Err(SnapshotError::Bad(
                    "window_k section has trailing bytes".into(),
                ));
            }
            f.window_k = out;
        }
        _ => {
            let rl = crate::quant::packed_segment_len(f.window_k_dim, f.n_rot, f.dtype);
            let mut r = Reader { b, pos: 0 };
            let mut out = Vec::with_capacity(f.n_layer);
            for _ in 0..f.n_layer {
                out.push(Some(r.take(f.n_tokens * rl)?.to_vec()));
            }
            if !r.done() {
                return Err(SnapshotError::Bad("window_k packed trailing bytes".into()));
            }
            f.window_k_packed = out;
        }
    }
    Ok(())
}

fn parse_comp_rows(b: &[u8], f: &mut SnapshotFields) -> Result<(), SnapshotError> {
    let mut r = Reader { b, pos: 0 };
    match f.dtype {
        KvDtype::Fp16 => {
            let mut out = Vec::with_capacity(f.n_layer);
            for _ in 0..f.n_layer {
                let n = r.u32()? as usize;
                if n == 0 {
                    out.push(None);
                } else {
                    let mut rows = Vec::with_capacity(n * f.comp_row_dim);
                    for _ in 0..n * f.comp_row_dim {
                        let c = r.take(2)?;
                        rows.push(fp16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                    }
                    out.push(Some(rows));
                }
            }
            if !r.done() {
                return Err(SnapshotError::Bad("comp_rows trailing bytes".into()));
            }
            f.comp_rows = out;
        }
        _ => {
            let rl = crate::quant::packed_row_len(
                &[
                    (0, f.window_k_dim),
                    (f.window_k_dim, f.comp_row_dim - f.window_k_dim),
                ],
                f.n_rot,
                f.dtype,
            );
            let mut out = Vec::with_capacity(f.n_layer);
            for _ in 0..f.n_layer {
                let n = r.u32()? as usize;
                if n == 0 {
                    out.push(None);
                } else {
                    out.push(Some(r.take(n * rl)?.to_vec()));
                }
            }
            if !r.done() {
                return Err(SnapshotError::Bad("comp_rows packed trailing bytes".into()));
            }
            f.comp_rows_packed = out;
        }
    }
    Ok(())
}

fn parse_sections(sections: &[(u32, &[u8])], f: &mut SnapshotFields) -> Result<(), SnapshotError> {
    for &(id, bytes) in sections {
        match id {
            SEC_WINDOW_K => parse_window_k(bytes, f)?,
            SEC_COMP_ROWS => parse_comp_rows(bytes, f)?,
            SEC_COMP_SCRATCH => {
                let mut r = Reader { b: bytes, pos: 0 };
                let mut out = Vec::with_capacity(f.n_layer);
                for _ in 0..f.n_layer {
                    let kv_len = r.u64()? as usize;
                    let kv = r.f32s(kv_len)?;
                    let sc_len = r.u64()? as usize;
                    let sc = r.f32s(sc_len)?;
                    out.push(if kv_len == 0 && sc_len == 0 {
                        None
                    } else {
                        Some((kv, sc))
                    });
                }
                if !r.done() {
                    return Err(SnapshotError::Bad("comp_scratch trailing bytes".into()));
                }
                f.comp_scratch = out;
            }
            SEC_TOPK => {
                let mut r = Reader { b: bytes, pos: 0 };
                let ks = r.u32s(f.n_layer)?;
                f.topk_k = ks.iter().map(|&k| k as usize).collect();
                let mut out = Vec::with_capacity(f.n_layer);
                for _ in 0..f.n_layer {
                    let n = r.u64()? as usize;
                    out.push(if n == 0 { None } else { Some(r.u32s(n)?) });
                }
                if !r.done() {
                    return Err(SnapshotError::Bad("topk trailing bytes".into()));
                }
                f.topk = out;
            }
            SEC_CAND => {
                let mut r = Reader { b: bytes, pos: 0 };
                let present = r.take(1)?[0] != 0;
                f.cand_k = r.u32()? as usize;
                if present {
                    let n = r.u64()? as usize;
                    f.cand_sel = Some(r.u32s(n)?);
                } else {
                    f.cand_sel = None;
                }
                if !r.done() {
                    return Err(SnapshotError::Bad("cand trailing bytes".into()));
                }
            }
            SEC_RESIDENT_SINK => {
                let mut r = Reader { b: bytes, pos: 0 };
                let mut out = Vec::with_capacity(f.n_layer);
                for _ in 0..f.n_layer {
                    let n = r.u32()? as usize;
                    if n == 0 {
                        out.push(None);
                    } else {
                        let mut rows = Vec::with_capacity(n);
                        for _ in 0..n {
                            let present = r.take(1)?[0] != 0;
                            rows.push(if present {
                                r.f32s(f.window_k_dim)?
                            } else {
                                Vec::new()
                            });
                        }
                        out.push(Some(rows));
                    }
                }
                if !r.done() {
                    return Err(SnapshotError::Bad("resident_sink trailing bytes".into()));
                }
                f.resident_sink = out;
            }
            SEC_RESIDENT_RECENT => {
                let mut r = Reader { b: bytes, pos: 0 };
                let mut out = Vec::with_capacity(f.n_layer);
                for _ in 0..f.n_layer {
                    let n = r.u32()? as usize;
                    let mut ring = Vec::with_capacity(n);
                    for _ in 0..n {
                        let pos = r.u64()? as usize;
                        ring.push((pos, r.f32s(f.window_k_dim)?));
                    }
                    out.push(ring);
                }
                if !r.done() {
                    return Err(SnapshotError::Bad("resident_recent trailing bytes".into()));
                }
                f.resident_recent = out;
            }
            _ => return Err(SnapshotError::Bad(format!("unknown section id {id}"))),
        }
    }
    Ok(())
}

fn get_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
fn get_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn invalidate(bin: &Path) {
    let _ = std::fs::remove_file(bin);
}

/// Load + validate the snapshot for `tokens`/`digest` into `state`.
/// On any mismatch the `.bin` is deleted and `Miss` returned.
pub fn load(
    state: &mut Dsv4State,
    dir: &Path,
    tokens: &[u32],
    digest: u64,
    expect: ExpectedGeometry,
) -> LoadOutcome {
    let bin = snapshot_path(dir, prefix_hash(tokens), digest);
    let data = match std::fs::read(&bin) {
        Ok(d) => d,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return LoadOutcome::Miss(MissReason::Missing)
        }
        Err(_) => {
            invalidate(&bin);
            return LoadOutcome::Miss(MissReason::BadHeader);
        }
    };
    let miss = |r: MissReason| {
        invalidate(&bin);
        LoadOutcome::Miss(r)
    };
    if data.len() < PAGE_SIZE || data.len() % PAGE_SIZE != 0 {
        return miss(MissReason::Truncated);
    }
    if &data[0..8] != MAGIC || get_u32(&data, 8) != VERSION {
        return miss(MissReason::BadHeader);
    }
    let Some(dt) = dtype_from_code(get_u32(&data, 12)) else {
        return miss(MissReason::BadHeader);
    };
    if dt != expect.dtype {
        return miss(MissReason::DtypeMismatch);
    }
    let n_tokens = get_u64(&data, 16) as usize;
    if n_tokens != tokens.len() {
        return miss(MissReason::BadGeometry);
    }
    if get_u64(&data, 24) as usize != expect.n_layer
        || get_u64(&data, 32) as usize != expect.window_k_dim
        || get_u64(&data, 40) as usize != expect.comp_row_dim
        || get_u64(&data, 48) as usize != expect.n_rot
        || get_u64(&data, 56) as usize != expect.n_sink
        || get_u64(&data, 64) as usize != expect.n_swa
    {
        return miss(MissReason::BadGeometry);
    }
    if get_u64(&data, 80) != prefix_hash(tokens) {
        return miss(MissReason::PrefixMismatch);
    }
    if get_u64(&data, 88) != digest {
        return miss(MissReason::DigestMismatch);
    }
    let payload_len = get_u64(&data, 104) as usize;
    if payload_len != data.len() - PAGE_SIZE {
        return miss(MissReason::Truncated);
    }
    if crc32(&data[PAGE_SIZE..]) != get_u64(&data, 96) as u32 {
        return miss(MissReason::CrcMismatch);
    }
    let n_sections = get_u64(&data, 112) as usize;
    let mut sections: Vec<(u32, &[u8])> = Vec::with_capacity(n_sections);
    let mut cursor = PAGE_SIZE;
    for i in 0..n_sections {
        let off = HEADER_SIZE + i * 16;
        if off + 16 > PAGE_SIZE {
            return miss(MissReason::BadHeader);
        }
        let id = get_u32(&data, off);
        let len = get_u64(&data, off + 8) as usize;
        if cursor + len > data.len() || !cursor.is_multiple_of(PAGE_SIZE) {
            return miss(MissReason::Truncated);
        }
        sections.push((id, &data[cursor..cursor + len]));
        cursor = align_up(cursor + len);
    }
    if cursor != data.len() {
        return miss(MissReason::Truncated);
    }
    let mut f = SnapshotFields {
        n_tokens,
        n_layer: expect.n_layer,
        window_k_dim: expect.window_k_dim,
        comp_row_dim: expect.comp_row_dim,
        n_rot: expect.n_rot,
        n_sink: expect.n_sink,
        n_swa: expect.n_swa,
        slot_keeping: data[72] != 0,
        dtype: dt,
        window_k: (0..expect.n_layer).map(|_| None).collect(),
        comp_rows: (0..expect.n_layer).map(|_| None).collect(),
        topk: (0..expect.n_layer).map(|_| None).collect(),
        topk_k: vec![0; expect.n_layer],
        cand_sel: None,
        cand_k: 0,
        comp_scratch: (0..expect.n_layer).map(|_| None).collect(),
        window_k_packed: (0..expect.n_layer).map(|_| None).collect(),
        comp_rows_packed: (0..expect.n_layer).map(|_| None).collect(),
        resident_sink: (0..expect.n_layer).map(|_| None).collect(),
        resident_recent: vec![Vec::new(); expect.n_layer],
    };
    if parse_sections(&sections, &mut f).is_err() {
        return miss(MissReason::Truncated);
    }
    state.install_snapshot(f);
    LoadOutcome::Hit
}

/// Warm restore: on hit, install the state with its last token dropped
/// so the next streaming step replays that token. Returns true on hit.
pub fn load_warm(
    state: &mut Dsv4State,
    dir: &Path,
    tokens: &[u32],
    digest: u64,
    expect: ExpectedGeometry,
    ratios: &[u32],
) -> bool {
    if tokens.len() < 2 {
        return false;
    }
    if load(state, dir, tokens, digest, expect) == LoadOutcome::Hit {
        state.drop_last_token(ratios);
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::KvDtype;

    fn test_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "beast-kv-test-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn seed_state(dt: KvDtype, nt: usize) -> Dsv4State {
        let mut st = Dsv4State::with_dtype_window(2, 8, 16, nt, dt, 4, 1, 2);
        for il in 0..2 {
            let rows: Vec<f32> = (0..nt * 8)
                .map(|i| ((i * 7 + il * 3) as f32 % 17.0) - 8.0)
                .collect();
            st.seed_window_k_for_test(il, &rows);
        }
        let row: Vec<f32> = (0..16).map(|i| (i as f32 * 0.25) - 2.0).collect();
        st.seed_comp_row_for_test(1, 0, &row);
        st
    }

    fn expect_for(dt: KvDtype) -> ExpectedGeometry {
        ExpectedGeometry {
            n_layer: 2,
            window_k_dim: 8,
            comp_row_dim: 16,
            n_rot: 4,
            n_sink: 1,
            n_swa: 2,
            dtype: dt,
        }
    }

    #[test]
    fn roundtrip_all_dtypes_byte_exact() {
        for dt in [KvDtype::Fp16, KvDtype::Fp8, KvDtype::Fp4] {
            let dir = test_dir(&format!("rt-{}", dt.name()));
            let tokens: Vec<u32> = (10..18).collect();
            let st = seed_state(dt, tokens.len());
            let want = st.snapshot_fields();
            let bin = save(&st, &dir, &tokens, 0xABCD).unwrap();
            assert!(bin.exists());
            assert!(std::fs::metadata(&bin)
                .unwrap()
                .len()
                .is_multiple_of(PAGE_SIZE as u64));
            let mut got = Dsv4State::with_dtype_window(2, 8, 16, 0, dt, 4, 1, 2);
            assert_eq!(
                load(&mut got, &dir, &tokens, 0xABCD, expect_for(dt)),
                LoadOutcome::Hit
            );
            assert_eq!(got.snapshot_fields(), want, "{} round-trip", dt.name());
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn crc_mismatch_deletes_and_misses() {
        let dir = test_dir("crc");
        let tokens = vec![1u32, 2, 3];
        let st = seed_state(KvDtype::Fp16, 3);
        let bin = save(&st, &dir, &tokens, 42).unwrap();
        let mut bytes = std::fs::read(&bin).unwrap();
        bytes[PAGE_SIZE + 10] ^= 0xFF;
        std::fs::write(&bin, &bytes).unwrap();
        let mut got = Dsv4State::with_dtype_window(2, 8, 16, 0, KvDtype::Fp16, 4, 1, 2);
        assert_eq!(
            load(&mut got, &dir, &tokens, 42, expect_for(KvDtype::Fp16)),
            LoadOutcome::Miss(MissReason::CrcMismatch)
        );
        assert!(!bin.exists(), "corrupt snapshot must be deleted");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn digest_and_prefix_mismatch_delete() {
        let dir = test_dir("digest");
        let tokens = vec![1u32, 2, 3];
        let st = seed_state(KvDtype::Fp16, 3);
        let bin = save(&st, &dir, &tokens, 42).unwrap();
        let mut got = Dsv4State::with_dtype_window(2, 8, 16, 0, KvDtype::Fp16, 4, 1, 2);
        // wrong digest -> different filename -> Missing (file untouched)
        assert_eq!(
            load(&mut got, &dir, &tokens, 43, expect_for(KvDtype::Fp16)),
            LoadOutcome::Miss(MissReason::Missing)
        );
        assert!(bin.exists());
        // same digest, different tokens -> different filename -> Missing
        assert_eq!(
            load(&mut got, &dir, &[1, 2, 4], 42, expect_for(KvDtype::Fp16)),
            LoadOutcome::Miss(MissReason::Missing)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn orphan_tmp_never_served() {
        let dir = test_dir("orphan");
        let tokens = vec![1u32, 2, 3];
        let bin = snapshot_path(&dir, prefix_hash(&tokens), 42);
        std::fs::write(tmp_path(&bin), vec![0u8; PAGE_SIZE]).unwrap();
        assert!(!bin.exists());
        let mut got = Dsv4State::with_dtype_window(2, 8, 16, 0, KvDtype::Fp16, 4, 1, 2);
        assert_eq!(
            load(&mut got, &dir, &tokens, 42, expect_for(KvDtype::Fp16)),
            LoadOutcome::Miss(MissReason::Missing)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
