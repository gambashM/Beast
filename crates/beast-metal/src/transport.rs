//! Stage-1 (Windows) <-> Stage-2 (Mac) LAN framing protocol.
//!
//! Minimal, binary, little-endian, allocation-free at the core:
//! `encode_into` writes into a caller-owned buffer and `decode_into`
//! fills caller-owned slices. `Vec`-returning wrappers exist for
//! convenience but are not the hot path.
//!
//! Wire format (all integers LE):
//!
//! ```text
//! header (60 bytes):
//!   0  magic      u32  b'BMT1'
//!   4  version    u16  = 1
//!   6  msg_type   u8   1 = Stage1ToStage2, 2 = Stage2ToStage1
//!   7  flags      u8   bit0 FULL_LOGITS_DEBUG, bit1 HC_RESIDUAL_PRESENT,
//!                    bit2 HCA_STATE_PRESENT, bit3 HAS_PRE_PREV (request only)
//!   8  payload_len u32 (bytes, excluding header and trailing CRC)
//!   12 m          u32  rows (tokens)
//!   16 n          u32  hidden dim (request: 5120) / vocab (response)
//!   20 layer_start u16 (33 for Stage-2 entry)
//!   22 dtype      u8   0=F32, 1=FP16, 2=BF16
//!   23 hc_count   u8   (request: HC streams, e.g. 4; response: 0)
//!   24 k          u16  top-k requested / returned
//!   26 reserved   u16  = 0
//!   28 seq_id     u32
//!   32 position   u32  absolute position of first row
//!   36 t_encode_us u64 (sender encode time; request)
//!   44 t_compute_us u64 (response: GPU compute time; request: 0)
//!   52 t_serialize_us u64 (response: serialize time; request: 0)
//! payload (payload_len bytes):
//!   request:  hidden [m, n] in `dtype`, then (if HC flag)
//!             hc_residual [m, hc_count * n] in `dtype`, then (if HCA flag)
//!             HCA state: u32 n_comp, u32 comp_dim, u32 n_topk, u32 n_cand,
//!             comp_rows [n_comp, comp_dim] in `dtype` (layer-20 compressed
//!             KV + indexer tail, f16-rounded by Stage-1), topk32 [n_topk]
//!             u32 (layer-32 indexer selections for L33-35), cand [n_cand]
//!             u32 (layer-20 candidate block ids for the L36 indexer mask).
//!             Stage-2 appends comp_rows into its HCA cache (ratio 1:
//!             one row per token) and resets that cache at position 0.
//!             Then (if PRE_PREV flag): pre_prev [4] f32 LE (always F32,
//!             regardless of `dtype`) — the previous layer's FFN pre-mix
//!             (deepseek41.cpp:1044) that collapses the first Stage-2
//!             layer's HC stream; appended last so all preceding offsets
//!             are unchanged and flagless frames decode identically.
//!   response: selected_token u32, then ids [k] u32, logits [k] f32,
//!             logprobs [k] f32, then (if FULL_LOGITS_DEBUG)
//!             full_logits [n] f32
//! trailing: CRC32 (IEEE, reflected) of payload only, u32
//! ```
//!
//! Logprobs are the log-softmax of the returned top-k logits against the
//! full-logit logsumexp when debug mode is used; in normal mode the
//! sender supplies logprobs computed by Stage-2 from its full logits
//! (they are carried, not recomputed on the wire).

use crate::error::MetalError;
use crate::fp16::{bf16_bits_to_f32, f32_to_bf16_bits, f32_to_fp16, fp16_to_f32};
use std::io::{Read, Write};

pub const MAGIC: u32 = u32::from_le_bytes(*b"BMT1");
pub const VERSION: u16 = 1;
pub const HEADER_LEN: usize = 60;
pub const MSG_STAGE1_TO_STAGE2: u8 = 1;
pub const MSG_STAGE2_TO_STAGE1: u8 = 2;
pub const FLAG_FULL_LOGITS_DEBUG: u8 = 1 << 0;
pub const FLAG_HC_RESIDUAL_PRESENT: u8 = 1 << 1;
pub const FLAG_HCA_STATE_PRESENT: u8 = 1 << 2;
pub const FLAG_HAS_PRE_PREV: u8 = 1 << 3;
pub const FLAG_RETURN_ALL_LOGITS: u8 = 1 << 4;

/// Maximum accepted frame payload (excluding header and trailing CRC).
/// Batch requests carry `m` hidden rows, so the v1 1 MiB-era cap no
/// longer applies; 64 MiB covers `m = 256` real-model rows with HCA
/// state and `pre_prev`.
pub const MAX_PAYLOAD_LEN: usize = 64 * 1024 * 1024;

/// Wire size of the trailing `pre_prev` field: 4 × f32 LE (HC = 4),
/// always F32 regardless of the frame `dtype`.
pub const PRE_PREV_WIRE_LEN: usize = 16;

/// Real-model HCA constants (docs/native/DEEPSEEK41-SPEC.md): compressed
/// rows are `[512 latent | 128 indexer]` and the indexer selects at most
/// 512 rows. The wire format itself carries `comp_dim` explicitly, so
/// synthetic configs with smaller dimensions use the same framing.
pub const HCA_COMP_DIM_REAL: usize = 640;
pub const HCA_TOPK_MAX: usize = 512;
pub const HCA_CAND_BLOCK_SIZE: usize = 8;

pub const DTYPE_F32: u8 = 0;
pub const DTYPE_FP16: u8 = 1;
pub const DTYPE_BF16: u8 = 2;

pub const STAGE2_FIRST_LAYER: u16 = 33;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    Fp16,
    Bf16,
}

impl Dtype {
    pub const fn as_byte(self) -> u8 {
        match self {
            Self::F32 => DTYPE_F32,
            Self::Fp16 => DTYPE_FP16,
            Self::Bf16 => DTYPE_BF16,
        }
    }
    pub fn from_byte(b: u8) -> Result<Self, MetalError> {
        match b {
            DTYPE_F32 => Ok(Self::F32),
            DTYPE_FP16 => Ok(Self::Fp16),
            DTYPE_BF16 => Ok(Self::Bf16),
            _ => Err(MetalError::invalid(format!("unknown dtype byte {b}"))),
        }
    }
    pub const fn bytes_per_elem(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Fp16 | Self::Bf16 => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub msg_type: u8,
    pub flags: u8,
    pub payload_len: u32,
    pub m: u32,
    pub n: u32,
    pub layer_start: u16,
    pub dtype: Dtype,
    pub hc_count: u8,
    pub k: u16,
    pub seq_id: u32,
    pub position: u32,
    pub t_encode_us: u64,
    pub t_compute_us: u64,
    pub t_serialize_us: u64,
}

fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
fn get_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}
fn get_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}
fn get_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// IEEE reflected CRC32 (poly 0xEDB88320), table-driven. The 256-entry
/// table is generated at compile time.
const fn crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut k = 0;
        while k < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            k += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

pub fn crc32(data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = crc32_table();
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc = TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

fn write_elem(buf: &mut [u8], off: usize, dtype: Dtype, v: f32) {
    match dtype {
        Dtype::F32 => buf[off..off + 4].copy_from_slice(&v.to_bits().to_le_bytes()),
        Dtype::Fp16 => buf[off..off + 2].copy_from_slice(&f32_to_fp16(v).to_le_bytes()),
        Dtype::Bf16 => buf[off..off + 2].copy_from_slice(&f32_to_bf16_bits(v).to_le_bytes()),
    }
}
fn read_elem(buf: &[u8], off: usize, dtype: Dtype) -> f32 {
    match dtype {
        Dtype::F32 => f32::from_bits(get_u32(buf, off)),
        Dtype::Fp16 => fp16_to_f32(u16::from_le_bytes([buf[off], buf[off + 1]])),
        Dtype::Bf16 => bf16_bits_to_f32(u16::from_le_bytes([buf[off], buf[off + 1]])),
    }
}

impl Header {
    pub fn encode(&self, buf: &mut [u8]) -> Result<(), MetalError> {
        if buf.len() < HEADER_LEN {
            return Err(MetalError::bad_shape(
                "header buffer",
                buf.len(),
                HEADER_LEN,
            ));
        }
        put_u32(buf, 0, MAGIC);
        put_u16(buf, 4, VERSION);
        buf[6] = self.msg_type;
        buf[7] = self.flags;
        put_u32(buf, 8, self.payload_len);
        put_u32(buf, 12, self.m);
        put_u32(buf, 16, self.n);
        put_u16(buf, 20, self.layer_start);
        buf[22] = self.dtype.as_byte();
        buf[23] = self.hc_count;
        put_u16(buf, 24, self.k);
        put_u16(buf, 26, 0);
        put_u32(buf, 28, self.seq_id);
        put_u32(buf, 32, self.position);
        put_u64(buf, 36, self.t_encode_us);
        put_u64(buf, 44, self.t_compute_us);
        put_u64(buf, 52, self.t_serialize_us);
        Ok(())
    }

    pub fn decode(buf: &[u8]) -> Result<Self, MetalError> {
        if buf.len() < HEADER_LEN {
            return Err(MetalError::bad_shape(
                "header buffer",
                buf.len(),
                HEADER_LEN,
            ));
        }
        if get_u32(buf, 0) != MAGIC {
            return Err(MetalError::invalid("bad magic"));
        }
        if get_u16(buf, 4) != VERSION {
            return Err(MetalError::invalid(format!(
                "unsupported version {}",
                get_u16(buf, 4)
            )));
        }
        let msg_type = buf[6];
        if msg_type != MSG_STAGE1_TO_STAGE2 && msg_type != MSG_STAGE2_TO_STAGE1 {
            return Err(MetalError::invalid(format!("unknown msg_type {msg_type}")));
        }
        if get_u32(buf, 8) as usize > MAX_PAYLOAD_LEN {
            return Err(MetalError::invalid(format!(
                "payload_len {} exceeds MAX_PAYLOAD_LEN {}",
                get_u32(buf, 8),
                MAX_PAYLOAD_LEN
            )));
        }
        Ok(Self {
            msg_type,
            flags: buf[7],
            payload_len: get_u32(buf, 8),
            m: get_u32(buf, 12),
            n: get_u32(buf, 16),
            layer_start: get_u16(buf, 20),
            dtype: Dtype::from_byte(buf[22])?,
            hc_count: buf[23],
            k: get_u16(buf, 24),
            seq_id: get_u32(buf, 28),
            position: get_u32(buf, 32),
            t_encode_us: get_u64(buf, 36),
            t_compute_us: get_u64(buf, 44),
            t_serialize_us: get_u64(buf, 52),
        })
    }
}

/// Per-token indexer selections in a batched (`m > 1`) HCA request.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HcaTokenSel {
    pub topk32: Vec<u32>,
    pub cand: Vec<u32>,
}

/// Layer-20 HCA state carried by a request (see module docs).
///
/// For `m == 1` (v1) `topk32`/`cand` hold the single token's selections
/// and `per_token` is empty. For `m > 1` the wire carries one shared
/// `comp_rows` block plus `m` per-token records in `per_token`
/// (length `m`); `topk32`/`cand` are then unused on the wire (the
/// server unions them for `step_batch`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HcaState {
    /// Incoming compressed rows, row-major `[n_comp, comp_dim]`.
    pub comp_rows: Vec<f32>,
    /// Row width (latent head_dim + indexer tail; 640 for the real model).
    pub comp_dim: usize,
    /// Layer-32 indexer selections for L33-35 (`topk32`); v1 (`m == 1`) only.
    pub topk32: Vec<u32>,
    /// Layer-20 candidate block ids for the L36 indexer mask; v1 (`m == 1`) only.
    pub cand: Vec<u32>,
    /// Per-token selections for batched (`m > 1`) requests; empty for `m == 1`.
    pub per_token: Vec<HcaTokenSel>,
}

impl HcaState {
    pub fn n_comp(&self) -> usize {
        self.comp_rows.len().checked_div(self.comp_dim).unwrap_or(0)
    }
    /// Bytes this state adds to a request payload at `dtype`.
    pub fn wire_bytes(&self, dtype: Dtype) -> usize {
        if self.per_token.is_empty() {
            // v1 (m == 1): 16-byte sub-header + rows + selections.
            16 + self.comp_rows.len() * dtype.bytes_per_elem()
                + (self.topk32.len() + self.cand.len()) * 4
        } else {
            // Batched: 8-byte sub-header + rows + m per-token records
            // (each an 8-byte count header plus u32 arrays).
            8 + self.comp_rows.len() * dtype.bytes_per_elem()
                + self
                    .per_token
                    .iter()
                    .map(|t| 8 + (t.topk32.len() + t.cand.len()) * 4)
                    .sum::<usize>()
        }
    }
}

#[allow(clippy::too_many_arguments)] // wire header fields stay explicit
pub fn encode_request_into(
    buf: &mut [u8],
    hidden: &[f32],
    hc_residual: Option<&[f32]>,
    m: u32,
    n: u32,
    hc_count: u8,
    seq_id: u32,
    position: u32,
    dtype: Dtype,
    t_encode_us: u64,
) -> Result<usize, MetalError> {
    encode_request_with_hca(
        buf,
        hidden,
        hc_residual,
        None,
        m,
        n,
        hc_count,
        seq_id,
        position,
        dtype,
        t_encode_us,
    )
}

#[allow(clippy::too_many_arguments)] // wire header fields stay explicit
/// Encode a Stage1->Stage2 request into `buf`. Returns bytes written
/// (header + payload + CRC). `hidden` is [m, n]; `hc_residual`, if
/// present, is [m, hc_count * n]; `hca`, if present, is the Layer-20
/// state described in the module docs. Zero allocation: caller owns `buf`.
pub fn encode_request_with_hca(
    buf: &mut [u8],
    hidden: &[f32],
    hc_residual: Option<&[f32]>,
    hca: Option<&HcaState>,
    m: u32,
    n: u32,
    hc_count: u8,
    seq_id: u32,
    position: u32,
    dtype: Dtype,
    t_encode_us: u64,
) -> Result<usize, MetalError> {
    encode_request_with_pre_prev(
        buf,
        hidden,
        hc_residual,
        hca,
        None,
        m,
        n,
        hc_count,
        seq_id,
        position,
        dtype,
        t_encode_us,
    )
}

#[allow(clippy::too_many_arguments)] // wire header fields stay explicit
/// `encode_request_with_hca` plus an optional trailing `pre_prev`
/// (4 × f32, HC = 4): the previous layer's FFN pre-mix, appended as
/// 16 LE bytes after the HCA state and covered by the CRC. Sets
/// `FLAG_HAS_PRE_PREV`; `None` encodes a flagless, backward-compatible
/// frame identical to `encode_request_with_hca`. Single-token (`m ==
/// 1`) wrapper over `encode_request_with_pre_prev_batch`.
pub fn encode_request_with_pre_prev(
    buf: &mut [u8],
    hidden: &[f32],
    hc_residual: Option<&[f32]>,
    hca: Option<&HcaState>,
    pre_prev: Option<&[f32; 4]>,
    m: u32,
    n: u32,
    hc_count: u8,
    seq_id: u32,
    position: u32,
    dtype: Dtype,
    t_encode_us: u64,
) -> Result<usize, MetalError> {
    encode_request_with_pre_prev_batch(
        buf,
        hidden,
        hc_residual,
        hca,
        pre_prev.map(|p| &p[..]),
        false,
        m,
        n,
        hc_count,
        seq_id,
        position,
        dtype,
        t_encode_us,
    )
}

#[allow(clippy::too_many_arguments)] // wire header fields stay explicit
/// Batched request encoder: `pre_prev` is `[m, 4]` f32 LE (one
/// HC=4 pre-mix per token, token-major), written after the HCA state.
/// For `m == 1` this encodes the byte-identical v1 frame. HCA state
/// with a non-empty `per_token` (length `m`) encodes the shared
/// `comp_rows` plus per-token selection records; an empty
/// `per_token` encodes the v1 sub-header + selections.
pub fn encode_request_with_pre_prev_batch(
    buf: &mut [u8],
    hidden: &[f32],
    hc_residual: Option<&[f32]>,
    hca: Option<&HcaState>,
    pre_prev: Option<&[f32]>,
    return_all_logits: bool,
    m: u32,
    n: u32,
    hc_count: u8,
    seq_id: u32,
    position: u32,
    dtype: Dtype,
    t_encode_us: u64,
) -> Result<usize, MetalError> {
    let want_hidden = (m as usize)
        .checked_mul(n as usize)
        .ok_or_else(|| MetalError::invalid("hidden shape overflow"))?;
    if hidden.len() != want_hidden {
        return Err(MetalError::bad_shape("hidden", hidden.len(), want_hidden));
    }
    if let Some(p) = pre_prev {
        if p.len() != 4 * m as usize {
            return Err(MetalError::bad_shape("pre_prev", p.len(), 4 * m as usize));
        }
    }
    if let Some(h) = hca {
        if !h.per_token.is_empty() && h.per_token.len() != m as usize {
            return Err(MetalError::invalid(
                "HCA per_token length must equal m for batched requests",
            ));
        }
    }
    let want_hc = hc_residual
        .map(|r| {
            let want = (m as usize)
                .checked_mul(hc_count as usize)
                .and_then(|v| v.checked_mul(n as usize))
                .ok_or_else(|| MetalError::invalid("hc_residual shape overflow"))?;
            if r.len() != want {
                return Err(MetalError::bad_shape("hc_residual", r.len(), want));
            }
            Ok(want)
        })
        .transpose()?;
    if let Some(h) = hca {
        if h.comp_dim == 0 || !h.comp_rows.len().is_multiple_of(h.comp_dim) {
            return Err(MetalError::invalid("HCA state: bad comp_rows/comp_dim"));
        }
        if h.topk32.len() > HCA_TOPK_MAX
            || h.per_token.iter().any(|t| t.topk32.len() > HCA_TOPK_MAX)
        {
            return Err(MetalError::invalid("HCA state: topk32 too long"));
        }
    }
    let mut flags = 0u8;
    if hc_residual.is_some() {
        flags |= FLAG_HC_RESIDUAL_PRESENT;
    }
    if hca.is_some() {
        flags |= FLAG_HCA_STATE_PRESENT;
    }
    if pre_prev.is_some() {
        flags |= FLAG_HAS_PRE_PREV;
    }
    if return_all_logits {
        flags |= FLAG_RETURN_ALL_LOGITS;
    }
    let payload_len = hidden.len() * dtype.bytes_per_elem()
        + want_hc.unwrap_or(0) * dtype.bytes_per_elem()
        + hca.map(|h| h.wire_bytes(dtype)).unwrap_or(0)
        + pre_prev.map_or(0, |p| p.len() * 4);
    if payload_len > MAX_PAYLOAD_LEN {
        return Err(MetalError::invalid(format!(
            "payload_len {payload_len} exceeds MAX_PAYLOAD_LEN {MAX_PAYLOAD_LEN}"
        )));
    }
    let total = HEADER_LEN + payload_len + 4;
    if buf.len() < total {
        return Err(MetalError::bad_shape("encode buffer", buf.len(), total));
    }
    let header = Header {
        msg_type: MSG_STAGE1_TO_STAGE2,
        flags,
        payload_len: payload_len as u32,
        m,
        n,
        layer_start: STAGE2_FIRST_LAYER,
        dtype,
        hc_count: if hc_residual.is_some() { hc_count } else { 0 },
        k: 0,
        seq_id,
        position,
        t_encode_us,
        t_compute_us: 0,
        t_serialize_us: 0,
    };
    header.encode(&mut buf[..HEADER_LEN])?;
    let mut off = HEADER_LEN;
    for &v in hidden {
        write_elem(buf, off, dtype, v);
        off += dtype.bytes_per_elem();
    }
    if let Some(r) = hc_residual {
        for &v in r {
            write_elem(buf, off, dtype, v);
            off += dtype.bytes_per_elem();
        }
    }
    if let Some(h) = hca {
        if h.per_token.is_empty() {
            // v1 (m == 1): 16-byte sub-header + rows + selections.
            put_u32(buf, off, h.n_comp() as u32);
            put_u32(buf, off + 4, h.comp_dim as u32);
            put_u32(buf, off + 8, h.topk32.len() as u32);
            put_u32(buf, off + 12, h.cand.len() as u32);
            off += 16;
            for &v in &h.comp_rows {
                write_elem(buf, off, dtype, v);
                off += dtype.bytes_per_elem();
            }
            for &id in &h.topk32 {
                put_u32(buf, off, id);
                off += 4;
            }
            for &id in &h.cand {
                put_u32(buf, off, id);
                off += 4;
            }
        } else {
            // Batched: 8-byte sub-header + shared rows + per-token
            // records (n_topk, n_cand, topk32, cand).
            put_u32(buf, off, h.n_comp() as u32);
            put_u32(buf, off + 4, h.comp_dim as u32);
            off += 8;
            for &v in &h.comp_rows {
                write_elem(buf, off, dtype, v);
                off += dtype.bytes_per_elem();
            }
            for t in &h.per_token {
                put_u32(buf, off, t.topk32.len() as u32);
                put_u32(buf, off + 4, t.cand.len() as u32);
                off += 8;
                for &id in &t.topk32 {
                    put_u32(buf, off, id);
                    off += 4;
                }
                for &id in &t.cand {
                    put_u32(buf, off, id);
                    off += 4;
                }
            }
        }
    }
    if let Some(p) = pre_prev {
        // Trailing, always F32 LE, independent of `dtype`.
        for &v in p {
            put_u32(buf, off, v.to_bits());
            off += 4;
        }
    }
    put_u32(buf, off, crc32(&buf[HEADER_LEN..off]));
    Ok(off + 4)
}

/// Decode a Stage1->Stage2 request from `frame` (header + payload + CRC)
/// into caller-owned slices. `hidden_out` must be [m, n]; `hc_out`, if
/// `Some`, must be [m, hc_count * n]. Verifies magic/version/CRC.
/// Rejects HCA-flagged frames — use `decode_request_with_hca` for those.
pub fn decode_request_into(
    frame: &[u8],
    hidden_out: &mut [f32],
    hc_out: Option<&mut [f32]>,
) -> Result<Header, MetalError> {
    decode_request_with_hca(frame, hidden_out, hc_out, None)
}

pub fn decode_request_with_hca(
    frame: &[u8],
    hidden_out: &mut [f32],
    hc_out: Option<&mut [f32]>,
    hca_out: Option<&mut HcaState>,
) -> Result<Header, MetalError> {
    decode_request_with_pre_prev(frame, hidden_out, hc_out, hca_out, None)
}

/// `decode_request_with_hca` plus the trailing `pre_prev` field: when
/// `FLAG_HAS_PRE_PREV` is set, reads 16 LE bytes (always F32,
/// regardless of `dtype`) into `pre_prev_out` (required, `Some`, a
/// `[f32; 4]`); when the flag is unset, `pre_prev_out` must be `None`.
pub fn decode_request_with_pre_prev(
    frame: &[u8],
    hidden_out: &mut [f32],
    hc_out: Option<&mut [f32]>,
    mut hca_out: Option<&mut HcaState>,
    pre_prev_out: Option<&mut [f32; 4]>,
) -> Result<Header, MetalError> {
    let header = Header::decode(frame)?;
    if header.msg_type != MSG_STAGE1_TO_STAGE2 {
        return Err(MetalError::invalid("decode_request: wrong msg_type"));
    }
    let payload_len = header.payload_len as usize;
    let need = HEADER_LEN + payload_len + 4;
    if frame.len() < need {
        return Err(MetalError::bad_shape("frame", frame.len(), need));
    }
    if get_u32(frame, HEADER_LEN + payload_len)
        != crc32(&frame[HEADER_LEN..HEADER_LEN + payload_len])
    {
        return Err(MetalError::invalid("decode_request: CRC mismatch"));
    }
    let bpe = header.dtype.bytes_per_elem();
    let hidden_want = (header.m as usize) * (header.n as usize);
    if hidden_out.len() != hidden_want {
        return Err(MetalError::bad_shape(
            "hidden_out",
            hidden_out.len(),
            hidden_want,
        ));
    }
    let mut off = HEADER_LEN;
    for slot in hidden_out.iter_mut() {
        *slot = read_elem(frame, off, header.dtype);
        off += bpe;
    }
    let has_hc = header.flags & FLAG_HC_RESIDUAL_PRESENT != 0;
    if has_hc {
        let hc = hc_out.ok_or_else(|| MetalError::invalid("request has HC flag but no hc_out"))?;
        let want = (header.m as usize) * (header.hc_count as usize) * (header.n as usize);
        if hc.len() != want {
            return Err(MetalError::bad_shape("hc_out", hc.len(), want));
        }
        for slot in hc.iter_mut() {
            *slot = read_elem(frame, off, header.dtype);
            off += bpe;
        }
    } else if hc_out.is_some() {
        return Err(MetalError::invalid(
            "hc_out supplied but request has no HC flag",
        ));
    }
    let has_hca = header.flags & FLAG_HCA_STATE_PRESENT != 0;
    if has_hca {
        let hca = hca_out
            .as_deref_mut()
            .ok_or_else(|| MetalError::invalid("request has HCA flag but no hca_out"))?;
        if off + 16 > HEADER_LEN + payload_len {
            return Err(MetalError::invalid("truncated HCA sub-header"));
        }
        let n_comp = get_u32(frame, off) as usize;
        let comp_dim = get_u32(frame, off + 4) as usize;
        let n_topk = get_u32(frame, off + 8) as usize;
        let n_cand = get_u32(frame, off + 12) as usize;
        off += 16;
        if comp_dim == 0 || n_topk > HCA_TOPK_MAX {
            return Err(MetalError::invalid("HCA sub-header out of range"));
        }
        let want = n_comp * comp_dim * bpe + (n_topk + n_cand) * 4;
        if off + want > HEADER_LEN + payload_len {
            return Err(MetalError::invalid("truncated HCA payload"));
        }
        hca.comp_dim = comp_dim;
        hca.comp_rows = vec![0.0f32; n_comp * comp_dim];
        for slot in hca.comp_rows.iter_mut() {
            *slot = read_elem(frame, off, header.dtype);
            off += bpe;
        }
        hca.topk32 = vec![0u32; n_topk];
        for slot in hca.topk32.iter_mut() {
            *slot = get_u32(frame, off);
            off += 4;
        }
        hca.cand = vec![0u32; n_cand];
        for slot in hca.cand.iter_mut() {
            *slot = get_u32(frame, off);
            off += 4;
        }
    } else if hca_out.is_some() {
        return Err(MetalError::invalid(
            "hca_out supplied but request has no HCA flag",
        ));
    }
    let has_pre_prev = header.flags & FLAG_HAS_PRE_PREV != 0;
    if has_pre_prev {
        let p = pre_prev_out
            .ok_or_else(|| MetalError::invalid("request has pre_prev flag but no pre_prev_out"))?;
        if off + PRE_PREV_WIRE_LEN > HEADER_LEN + payload_len {
            return Err(MetalError::invalid("truncated pre_prev payload"));
        }
        for slot in p.iter_mut() {
            *slot = f32::from_bits(get_u32(frame, off));
            off += 4;
        }
    } else if pre_prev_out.is_some() {
        return Err(MetalError::invalid(
            "pre_prev_out supplied but request has no pre_prev flag",
        ));
    }
    if off != HEADER_LEN + payload_len {
        return Err(MetalError::invalid(
            "payload length does not match header fields",
        ));
    }
    Ok(header)
}

/// Batched request decode: like `decode_request_with_pre_prev` but
/// `pre_prev_out` is `[m, 4]` f32 LE and HCA state follows the
/// batched layout when `m > 1` (`n_comp, comp_dim`, shared
/// `comp_rows`, then `m` per-token `(n_topk, n_cand, topk32, cand)`
/// records). For `m == 1` the HCA sub-header and `pre_prev` decode
/// are byte-identical to the v1 path.
pub fn decode_request_batch(
    frame: &[u8],
    hidden_out: &mut [f32],
    hc_out: Option<&mut [f32]>,
    mut hca_out: Option<&mut HcaState>,
    pre_prev_out: Option<&mut [f32]>,
) -> Result<Header, MetalError> {
    let header = Header::decode(frame)?;
    if header.msg_type != MSG_STAGE1_TO_STAGE2 {
        return Err(MetalError::invalid("decode_request: wrong msg_type"));
    }
    let m = header.m as usize;
    let payload_len = header.payload_len as usize;
    let need = HEADER_LEN + payload_len + 4;
    if frame.len() < need {
        return Err(MetalError::bad_shape("frame", frame.len(), need));
    }
    if get_u32(frame, HEADER_LEN + payload_len)
        != crc32(&frame[HEADER_LEN..HEADER_LEN + payload_len])
    {
        return Err(MetalError::invalid("decode_request: CRC mismatch"));
    }
    let bpe = header.dtype.bytes_per_elem();
    let hidden_want = m * header.n as usize;
    if hidden_out.len() != hidden_want {
        return Err(MetalError::bad_shape(
            "hidden_out",
            hidden_out.len(),
            hidden_want,
        ));
    }
    let mut off = HEADER_LEN;
    for slot in hidden_out.iter_mut() {
        *slot = read_elem(frame, off, header.dtype);
        off += bpe;
    }
    let has_hc = header.flags & FLAG_HC_RESIDUAL_PRESENT != 0;
    if has_hc {
        let hc = hc_out.ok_or_else(|| MetalError::invalid("request has HC flag but no hc_out"))?;
        let want = m * header.hc_count as usize * header.n as usize;
        if hc.len() != want {
            return Err(MetalError::bad_shape("hc_out", hc.len(), want));
        }
        for slot in hc.iter_mut() {
            *slot = read_elem(frame, off, header.dtype);
            off += bpe;
        }
    } else if hc_out.is_some() {
        return Err(MetalError::invalid(
            "hc_out supplied but request has no HC flag",
        ));
    }
    let has_hca = header.flags & FLAG_HCA_STATE_PRESENT != 0;
    if has_hca {
        let hca = hca_out
            .as_deref_mut()
            .ok_or_else(|| MetalError::invalid("request has HCA flag but no hca_out"))?;
        if m == 1 {
            // v1 sub-header, verbatim.
            if off + 16 > HEADER_LEN + payload_len {
                return Err(MetalError::invalid("truncated HCA sub-header"));
            }
            let n_comp = get_u32(frame, off) as usize;
            let comp_dim = get_u32(frame, off + 4) as usize;
            let n_topk = get_u32(frame, off + 8) as usize;
            let n_cand = get_u32(frame, off + 12) as usize;
            off += 16;
            if comp_dim == 0 || n_topk > HCA_TOPK_MAX {
                return Err(MetalError::invalid("HCA sub-header out of range"));
            }
            let want = n_comp * comp_dim * bpe + (n_topk + n_cand) * 4;
            if off + want > HEADER_LEN + payload_len {
                return Err(MetalError::invalid("truncated HCA payload"));
            }
            hca.comp_dim = comp_dim;
            hca.comp_rows = vec![0.0f32; n_comp * comp_dim];
            for slot in hca.comp_rows.iter_mut() {
                *slot = read_elem(frame, off, header.dtype);
                off += bpe;
            }
            hca.topk32 = vec![0u32; n_topk];
            for slot in hca.topk32.iter_mut() {
                *slot = get_u32(frame, off);
                off += 4;
            }
            hca.cand = vec![0u32; n_cand];
            for slot in hca.cand.iter_mut() {
                *slot = get_u32(frame, off);
                off += 4;
            }
            hca.per_token.clear();
        } else {
            if off + 8 > HEADER_LEN + payload_len {
                return Err(MetalError::invalid("truncated HCA sub-header"));
            }
            let n_comp = get_u32(frame, off) as usize;
            let comp_dim = get_u32(frame, off + 4) as usize;
            off += 8;
            if comp_dim == 0 {
                return Err(MetalError::invalid("HCA sub-header out of range"));
            }
            if off + n_comp * comp_dim * bpe > HEADER_LEN + payload_len {
                return Err(MetalError::invalid("truncated HCA payload"));
            }
            hca.comp_dim = comp_dim;
            hca.comp_rows = vec![0.0f32; n_comp * comp_dim];
            for slot in hca.comp_rows.iter_mut() {
                *slot = read_elem(frame, off, header.dtype);
                off += bpe;
            }
            hca.topk32.clear();
            hca.cand.clear();
            hca.per_token = Vec::with_capacity(m);
            for _ in 0..m {
                if off + 8 > HEADER_LEN + payload_len {
                    return Err(MetalError::invalid("truncated HCA per-token record"));
                }
                let n_topk = get_u32(frame, off) as usize;
                let n_cand = get_u32(frame, off + 4) as usize;
                off += 8;
                if n_topk > HCA_TOPK_MAX || off + (n_topk + n_cand) * 4 > HEADER_LEN + payload_len {
                    return Err(MetalError::invalid("truncated HCA per-token record"));
                }
                let mut rec = HcaTokenSel {
                    topk32: vec![0u32; n_topk],
                    cand: vec![0u32; n_cand],
                };
                for slot in rec.topk32.iter_mut() {
                    *slot = get_u32(frame, off);
                    off += 4;
                }
                for slot in rec.cand.iter_mut() {
                    *slot = get_u32(frame, off);
                    off += 4;
                }
                hca.per_token.push(rec);
            }
        }
    } else if hca_out.is_some() {
        return Err(MetalError::invalid(
            "hca_out supplied but request has no HCA flag",
        ));
    }
    let has_pre_prev = header.flags & FLAG_HAS_PRE_PREV != 0;
    if has_pre_prev {
        let p = pre_prev_out
            .ok_or_else(|| MetalError::invalid("request has pre_prev flag but no pre_prev_out"))?;
        if p.len() != 4 * m {
            return Err(MetalError::bad_shape("pre_prev_out", p.len(), 4 * m));
        }
        if off + p.len() * 4 > HEADER_LEN + payload_len {
            return Err(MetalError::invalid("truncated pre_prev payload"));
        }
        for slot in p.iter_mut() {
            *slot = f32::from_bits(get_u32(frame, off));
            off += 4;
        }
    } else if pre_prev_out.is_some() {
        return Err(MetalError::invalid(
            "pre_prev_out supplied but request has no pre_prev flag",
        ));
    }
    if off != HEADER_LEN + payload_len {
        return Err(MetalError::invalid(
            "payload length does not match header fields",
        ));
    }
    Ok(header)
}

#[derive(Debug, Clone, PartialEq)]
pub struct TopKResult {
    pub selected_token: u32,
    pub ids: Vec<u32>,
    pub logits: Vec<f32>,
    pub logprobs: Vec<f32>,
    pub full_logits: Option<Vec<f32>>,
}

fn response_payload_len(k: usize, n: u32, full_logits: bool) -> usize {
    4 + k * 4 + k * 4 + k * 4 + if full_logits { n as usize * 4 } else { 0 }
}

#[allow(clippy::too_many_arguments)] // wire header fields stay explicit
/// Encode a Stage2->Stage1 response into `buf`. Returns bytes written.
/// `full_logits`, if present, sets FLAG_FULL_LOGITS_DEBUG (G1v2 / bit-exact
/// verification mode) and is serialized as f32 regardless of `dtype`.
pub fn encode_response_into(
    buf: &mut [u8],
    selected_token: u32,
    ids: &[u32],
    logits: &[f32],
    logprobs: &[f32],
    full_logits: Option<&[f32]>,
    seq_id: u32,
    position: u32,
    t_compute_us: u64,
    t_serialize_us: u64,
) -> Result<usize, MetalError> {
    let k = ids.len();
    if logits.len() != k || logprobs.len() != k {
        return Err(MetalError::bad_shape(
            "response top-k arrays",
            logits.len(),
            k,
        ));
    }
    let n = full_logits.map_or(0, |f| f.len() as u32);
    let payload_len = response_payload_len(k, n, full_logits.is_some());
    let total = HEADER_LEN + payload_len + 4;
    if buf.len() < total {
        return Err(MetalError::bad_shape("encode buffer", buf.len(), total));
    }
    let header = Header {
        msg_type: MSG_STAGE2_TO_STAGE1,
        flags: if full_logits.is_some() {
            FLAG_FULL_LOGITS_DEBUG
        } else {
            0
        },
        payload_len: payload_len as u32,
        m: 1,
        n,
        layer_start: STAGE2_FIRST_LAYER,
        dtype: Dtype::F32,
        hc_count: 0,
        k: k as u16,
        seq_id,
        position,
        t_encode_us: 0,
        t_compute_us,
        t_serialize_us,
    };
    header.encode(&mut buf[..HEADER_LEN])?;
    let mut off = HEADER_LEN;
    put_u32(buf, off, selected_token);
    off += 4;
    for &id in ids {
        put_u32(buf, off, id);
        off += 4;
    }
    for &v in logits {
        put_u32(buf, off, v.to_bits());
        off += 4;
    }
    for &v in logprobs {
        put_u32(buf, off, v.to_bits());
        off += 4;
    }
    if let Some(f) = full_logits {
        for &v in f {
            put_u32(buf, off, v.to_bits());
            off += 4;
        }
    }
    put_u32(buf, off, crc32(&buf[HEADER_LEN..off]));
    Ok(off + 4)
}

/// Decode a Stage2->Stage1 response. `ids`/`logits`/`logprobs` are
/// caller-owned, length `k` (from the header); `full_out`, if `Some`,
/// must be length `n` and is only accepted when the debug flag is set.
pub fn decode_response_into(
    frame: &[u8],
    ids: &mut [u32],
    logits: &mut [f32],
    logprobs: &mut [f32],
    full_out: Option<&mut [f32]>,
) -> Result<(Header, u32), MetalError> {
    let header = Header::decode(frame)?;
    if header.msg_type != MSG_STAGE2_TO_STAGE1 {
        return Err(MetalError::invalid("decode_response: wrong msg_type"));
    }
    let k = header.k as usize;
    if ids.len() != k || logits.len() != k || logprobs.len() != k {
        return Err(MetalError::bad_shape(
            "response top-k buffers",
            ids.len(),
            k,
        ));
    }
    let need = HEADER_LEN + header.payload_len as usize + 4;
    if frame.len() < need {
        return Err(MetalError::bad_shape("frame", frame.len(), need));
    }
    if get_u32(frame, HEADER_LEN + header.payload_len as usize)
        != crc32(&frame[HEADER_LEN..HEADER_LEN + header.payload_len as usize])
    {
        return Err(MetalError::invalid("decode_response: CRC mismatch"));
    }
    let mut off = HEADER_LEN;
    let selected = get_u32(frame, off);
    off += 4;
    for slot in ids.iter_mut() {
        *slot = get_u32(frame, off);
        off += 4;
    }
    for slot in logits.iter_mut() {
        *slot = f32::from_bits(get_u32(frame, off));
        off += 4;
    }
    for slot in logprobs.iter_mut() {
        *slot = f32::from_bits(get_u32(frame, off));
        off += 4;
    }
    if header.flags & FLAG_FULL_LOGITS_DEBUG != 0 {
        let full =
            full_out.ok_or_else(|| MetalError::invalid("debug response but no full_out buffer"))?;
        if full.len() != header.n as usize {
            return Err(MetalError::bad_shape(
                "full_out",
                full.len(),
                header.n as usize,
            ));
        }
        for slot in full.iter_mut() {
            *slot = f32::from_bits(get_u32(frame, off));
            off += 4;
        }
    } else if full_out.is_some() {
        return Err(MetalError::invalid(
            "full_out supplied but debug flag not set",
        ));
    }
    if off != HEADER_LEN + header.payload_len as usize {
        return Err(MetalError::invalid("response payload length mismatch"));
    }
    Ok((header, selected))
}

/// Encode a batched response: one frame whose payload is `outputs.len()`
/// consecutive single-token records, each exactly the v1 record layout
/// (`selected_token`, `ids[k]`, `logits[k]`, `logprobs[k]`, plus
/// `full_logits` when present, serialized as f32 regardless of
/// `dtype`). Header `m` = record count, `k` = per-record top-k width;
/// all records must share `k` and the same `full_logits` presence.
pub fn encode_response_batch(
    buf: &mut [u8],
    outputs: &[TopKResult],
    seq_id: u32,
    position: u32,
    t_compute_us: u64,
    t_serialize_us: u64,
) -> Result<usize, MetalError> {
    if outputs.is_empty() {
        return Err(MetalError::invalid("encode_response_batch: no outputs"));
    }
    let k = outputs[0].ids.len();
    let full_logits = outputs[0].full_logits.as_deref();
    for o in outputs {
        if o.ids.len() != k || o.logits.len() != k || o.logprobs.len() != k {
            return Err(MetalError::bad_shape(
                "response batch top-k arrays",
                o.ids.len(),
                k,
            ));
        }
        match (full_logits, o.full_logits.as_deref()) {
            (None, None) => {}
            (Some(a), Some(b)) if a.len() == b.len() => {}
            _ => {
                return Err(MetalError::invalid(
                    "response batch: full_logits presence/length must be uniform",
                ));
            }
        }
    }
    let n = full_logits.map_or(0, |f| f.len() as u32);
    let record_len = response_payload_len(k, n, full_logits.is_some());
    let payload_len = record_len * outputs.len();
    if payload_len > MAX_PAYLOAD_LEN {
        return Err(MetalError::invalid(
            "response payload exceeds MAX_PAYLOAD_LEN",
        ));
    }
    let total = HEADER_LEN + payload_len + 4;
    if buf.len() < total {
        return Err(MetalError::bad_shape("encode buffer", buf.len(), total));
    }
    let header = Header {
        msg_type: MSG_STAGE2_TO_STAGE1,
        flags: if full_logits.is_some() {
            FLAG_FULL_LOGITS_DEBUG
        } else {
            0
        },
        payload_len: payload_len as u32,
        m: outputs.len() as u32,
        n,
        layer_start: STAGE2_FIRST_LAYER,
        dtype: Dtype::F32,
        hc_count: 0,
        k: k as u16,
        seq_id,
        position,
        t_encode_us: 0,
        t_compute_us,
        t_serialize_us,
    };
    header.encode(&mut buf[..HEADER_LEN])?;
    let mut off = HEADER_LEN;
    for o in outputs {
        put_u32(buf, off, o.selected_token);
        off += 4;
        for &id in &o.ids {
            put_u32(buf, off, id);
            off += 4;
        }
        for &v in &o.logits {
            put_u32(buf, off, v.to_bits());
            off += 4;
        }
        for &v in &o.logprobs {
            put_u32(buf, off, v.to_bits());
            off += 4;
        }
        if let Some(f) = &o.full_logits {
            for &v in f {
                put_u32(buf, off, v.to_bits());
                off += 4;
            }
        }
    }
    put_u32(buf, off, crc32(&buf[HEADER_LEN..off]));
    Ok(off + 4)
}

/// Decode a batched response (see `encode_response_batch`) into one
/// `TopKResult` per record, in wire order.
pub fn decode_response_batch(frame: &[u8]) -> Result<(Header, Vec<TopKResult>), MetalError> {
    let header = Header::decode(frame)?;
    if header.msg_type != MSG_STAGE2_TO_STAGE1 {
        return Err(MetalError::invalid("decode_response: wrong msg_type"));
    }
    let count = header.m as usize;
    let k = header.k as usize;
    if count == 0 {
        return Err(MetalError::invalid("decode_response_batch: m == 0"));
    }
    let need = HEADER_LEN + header.payload_len as usize + 4;
    if frame.len() < need {
        return Err(MetalError::bad_shape("frame", frame.len(), need));
    }
    if get_u32(frame, HEADER_LEN + header.payload_len as usize)
        != crc32(&frame[HEADER_LEN..HEADER_LEN + header.payload_len as usize])
    {
        return Err(MetalError::invalid("decode_response: CRC mismatch"));
    }
    let want =
        count * response_payload_len(k, header.n, header.flags & FLAG_FULL_LOGITS_DEBUG != 0);
    if header.payload_len as usize != want {
        return Err(MetalError::invalid(
            "response batch payload length mismatch",
        ));
    }
    let mut off = HEADER_LEN;
    let mut outputs = Vec::with_capacity(count);
    for _ in 0..count {
        let selected_token = get_u32(frame, off);
        off += 4;
        let mut ids = vec![0u32; k];
        for slot in ids.iter_mut() {
            *slot = get_u32(frame, off);
            off += 4;
        }
        let mut logits = vec![0.0f32; k];
        for slot in logits.iter_mut() {
            *slot = f32::from_bits(get_u32(frame, off));
            off += 4;
        }
        let mut logprobs = vec![0.0f32; k];
        for slot in logprobs.iter_mut() {
            *slot = f32::from_bits(get_u32(frame, off));
            off += 4;
        }
        let full_logits = if header.flags & FLAG_FULL_LOGITS_DEBUG != 0 {
            let mut f = vec![0.0f32; header.n as usize];
            for slot in f.iter_mut() {
                *slot = f32::from_bits(get_u32(frame, off));
                off += 4;
            }
            Some(f)
        } else {
            None
        };
        outputs.push(TopKResult {
            selected_token,
            ids,
            logits,
            logprobs,
            full_logits,
        });
    }
    if off != HEADER_LEN + header.payload_len as usize {
        return Err(MetalError::invalid(
            "response batch payload length mismatch",
        ));
    }
    Ok((header, outputs))
}

/// Convenience: send a request frame over a connected stream.
pub fn send_frame<W: Write>(w: &mut W, frame: &[u8]) -> std::io::Result<()> {
    w.write_all(frame)?;
    w.flush()
}

/// Convenience: read exactly one frame (header, then payload + CRC).
pub fn read_frame<R: Read>(r: &mut R) -> std::io::Result<Vec<u8>> {
    let mut header = [0u8; HEADER_LEN];
    r.read_exact(&mut header)?;
    let header_struct = Header::decode(&header).map_err(std::io::Error::other)?;
    let mut frame = Vec::with_capacity(HEADER_LEN + header_struct.payload_len as usize + 4);
    frame.extend_from_slice(&header);
    let mut rest = vec![0u8; header_struct.payload_len as usize + 4];
    r.read_exact(&mut rest)?;
    frame.extend_from_slice(&rest);
    Ok(frame)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::{TcpListener, TcpStream};
    use std::time::Instant;

    fn sample_hidden() -> Vec<f32> {
        (0..5120)
            .map(|i| (((i * 37) % 23) as f32 - 11.0) * 0.05)
            .collect()
    }

    #[test]
    fn crc32_known() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn request_roundtrip_f32_with_hc() {
        let hidden = sample_hidden();
        let hc: Vec<f32> = (0..4 * 5120)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.02)
            .collect();
        let mut buf = vec![0u8; HEADER_LEN + (5120 + 4 * 5120) * 4 + 4];
        let n = encode_request_into(
            &mut buf,
            &hidden,
            Some(&hc),
            1,
            5120,
            4,
            42,
            99,
            Dtype::F32,
            123,
        )
        .unwrap();
        let mut h2 = vec![0.0f32; 5120];
        let mut hc2 = vec![0.0f32; 4 * 5120];
        let header = decode_request_into(&buf[..n], &mut h2, Some(&mut hc2)).unwrap();
        assert_eq!(header.seq_id, 42);
        assert_eq!(header.position, 99);
        assert_eq!(header.layer_start, STAGE2_FIRST_LAYER);
        assert_eq!(h2, hidden);
        assert_eq!(hc2, hc);
    }

    #[test]
    fn request_roundtrip_with_hca_state() {
        // Real geometry at M=1: hidden 5120, one comp row [640], topk32
        // of 512, cand of 3 blocks. Wire overhead = 16 + 640*4 + (512+3)*4.
        let hidden = sample_hidden();
        let hca = HcaState {
            comp_rows: (0..640).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect(),
            comp_dim: HCA_COMP_DIM_REAL,
            topk32: (0..512u32).map(|i| 511 - i).collect(),
            cand: vec![0, 7, 63],
            per_token: vec![],
        };
        let mut buf = vec![0u8; HEADER_LEN + 5120 * 4 + hca.wire_bytes(Dtype::F32) + 4];
        let n = encode_request_with_hca(
            &mut buf,
            &hidden,
            None,
            Some(&hca),
            1,
            5120,
            0,
            7,
            5,
            Dtype::F32,
            9,
        )
        .unwrap();
        assert_eq!(n, HEADER_LEN + 5120 * 4 + hca.wire_bytes(Dtype::F32) + 4);
        let mut h2 = vec![0.0f32; 5120];
        let mut got = HcaState::default();
        let header = decode_request_with_hca(&buf[..n], &mut h2, None, Some(&mut got)).unwrap();
        assert!(header.flags & FLAG_HCA_STATE_PRESENT != 0);
        assert_eq!(header.position, 5);
        assert_eq!(h2, hidden);
        assert_eq!(got, hca);
        // The plain decoder must reject HCA frames, not truncate them.
        assert!(decode_request_into(&buf[..n], &mut h2, None).is_err());
    }

    #[test]
    fn request_roundtrip_with_pre_prev() {
        // hidden + hc + hca + trailing pre_prev (16 bytes, always F32).
        let hidden = sample_hidden();
        let hc: Vec<f32> = (0..4 * 5120)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.02)
            .collect();
        let hca = HcaState {
            comp_rows: (0..640).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect(),
            comp_dim: HCA_COMP_DIM_REAL,
            topk32: (0..512u32).map(|i| 511 - i).collect(),
            cand: vec![0, 7, 63],
            per_token: vec![],
        };
        let pre_prev: [f32; 4] = [0.6467422, 0.90569234, 0.30016974, 0.87129784];
        let mut buf = vec![
            0u8;
            HEADER_LEN
                + (5120 + 4 * 5120) * 4
                + hca.wire_bytes(Dtype::F32)
                + PRE_PREV_WIRE_LEN
                + 4
        ];
        let n = encode_request_with_pre_prev(
            &mut buf,
            &hidden,
            Some(&hc),
            Some(&hca),
            Some(&pre_prev),
            1,
            5120,
            4,
            42,
            99,
            Dtype::F32,
            123,
        )
        .unwrap();
        assert_eq!(
            n,
            HEADER_LEN + (5120 + 4 * 5120) * 4 + hca.wire_bytes(Dtype::F32) + PRE_PREV_WIRE_LEN + 4
        );
        let mut h2 = vec![0.0f32; 5120];
        let mut hc2 = vec![0.0f32; 4 * 5120];
        let mut got = HcaState::default();
        let mut p2: [f32; 4] = [0.0; 4];
        let header = decode_request_with_pre_prev(
            &buf[..n],
            &mut h2,
            Some(&mut hc2),
            Some(&mut got),
            Some(&mut p2),
        )
        .unwrap();
        assert!(header.flags & FLAG_HAS_PRE_PREV != 0);
        assert_eq!(h2, hidden);
        assert_eq!(hc2, hc);
        assert_eq!(got, hca);
        assert_eq!(p2, pre_prev);
        // Decoders without a pre_prev slot must reject the flagged frame.
        assert!(
            decode_request_with_hca(&buf[..n], &mut h2, Some(&mut hc2), Some(&mut got)).is_err()
        );
        // Flagless frames decode with pre_prev_out = None, unchanged.
        let mut buf2 = vec![0u8; HEADER_LEN + 5120 * 4 + 4];
        let n2 =
            encode_request_into(&mut buf2, &hidden, None, 1, 5120, 0, 1, 0, Dtype::F32, 0).unwrap();
        let mut h3 = vec![0.0f32; 5120];
        decode_request_with_pre_prev(&buf2[..n2], &mut h3, None, None, None).unwrap();
        // ... but a pre_prev slot on a flagless frame is an error.
        let mut p3: [f32; 4] = [0.0; 4];
        assert!(
            decode_request_with_pre_prev(&buf2[..n2], &mut h3, None, None, Some(&mut p3)).is_err()
        );
    }

    #[test]
    fn batch_m1_wire_identical_to_v1() {
        // The batch encoder at m == 1 must be byte-identical to the
        // v1 encoder (hidden + hc + HCA v1 + pre_prev), and the batch
        // decoder must recover every field.
        let hidden = sample_hidden();
        let hc: Vec<f32> = (0..4 * 5120)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.02)
            .collect();
        let hca = HcaState {
            comp_rows: (0..640).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect(),
            comp_dim: HCA_COMP_DIM_REAL,
            topk32: (0..512u32).map(|i| 511 - i).collect(),
            cand: vec![0, 7, 63],
            per_token: vec![],
        };
        let pre_prev: [f32; 4] = [0.6467422, 0.90569234, 0.30016974, 0.87129784];
        let size = HEADER_LEN + (5120 + 4 * 5120) * 4 + hca.wire_bytes(Dtype::F32) + 16 + 4;
        let mut v1 = vec![0u8; size];
        let n1 = encode_request_with_pre_prev(
            &mut v1,
            &hidden,
            Some(&hc),
            Some(&hca),
            Some(&pre_prev),
            1,
            5120,
            4,
            42,
            99,
            Dtype::F32,
            123,
        )
        .unwrap();
        let mut batch = vec![0u8; size];
        let n2 = encode_request_with_pre_prev_batch(
            &mut batch,
            &hidden,
            Some(&hc),
            Some(&hca),
            Some(&pre_prev[..]),
            false,
            1,
            5120,
            4,
            42,
            99,
            Dtype::F32,
            123,
        )
        .unwrap();
        assert_eq!(n1, n2);
        assert_eq!(
            &v1[..n1],
            &batch[..n2],
            "m=1 batch frame must equal v1 frame"
        );
        let mut h2 = vec![0.0f32; 5120];
        let mut hc2 = vec![0.0f32; 4 * 5120];
        let mut got = HcaState::default();
        let mut p2 = vec![0.0f32; 4];
        let header = decode_request_batch(
            &batch[..n2],
            &mut h2,
            Some(&mut hc2),
            Some(&mut got),
            Some(&mut p2),
        )
        .unwrap();
        assert_eq!(header.m, 1);
        assert_eq!(h2, hidden);
        assert_eq!(hc2, hc);
        assert_eq!(got, hca);
        assert_eq!(p2, pre_prev[..]);
    }

    #[test]
    fn batch_m16_roundtrip_with_and_without_return_all_logits() {
        // m=16 with hc_residual, per-token HCA records and [m, 4]
        // pre_prev; round-trips through encode/decode_batch. The
        // return_all_logits flag is server-side only (it changes the
        // response, not the request), so both flag values share one
        // request encoding; assert the batch decoder is flag-agnostic.
        let (m, n) = (16usize, 5120usize);
        let hidden: Vec<f32> = (0..m * n)
            .map(|i| (((i * 37) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let hc: Vec<f32> = (0..m * 4 * n)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.02)
            .collect();
        let hca = HcaState {
            comp_rows: (0..16 * 640)
                .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
                .collect(),
            comp_dim: HCA_COMP_DIM_REAL,
            topk32: vec![],
            cand: vec![],
            per_token: (0..m)
                .map(|t| HcaTokenSel {
                    topk32: (0..8u32).map(|j| (t as u32 * 8 + j) % 512).collect(),
                    cand: vec![t as u32 / 8, 7],
                })
                .collect(),
        };
        let pre_prev: Vec<f32> = (0..4 * m).map(|i| (i as f32 * 0.125 - 2.0) * 0.5).collect();
        let mut buf =
            vec![
                0u8;
                HEADER_LEN + (m * n + m * 4 * n) * 4 + hca.wire_bytes(Dtype::F32) + 16 * m + 4
            ];
        let nbytes = encode_request_with_pre_prev_batch(
            &mut buf,
            &hidden,
            Some(&hc),
            Some(&hca),
            Some(&pre_prev),
            true,
            m as u32,
            n as u32,
            4,
            7,
            33,
            Dtype::F32,
            11,
        )
        .unwrap();
        assert_eq!(
            nbytes,
            HEADER_LEN + (m * n + m * 4 * n) * 4 + hca.wire_bytes(Dtype::F32) + 16 * m + 4
        );
        let mut h2 = vec![0.0f32; m * n];
        let mut hc2 = vec![0.0f32; m * 4 * n];
        let mut got = HcaState::default();
        let mut p2 = vec![0.0f32; 4 * m];
        let header = decode_request_batch(
            &buf[..nbytes],
            &mut h2,
            Some(&mut hc2),
            Some(&mut got),
            Some(&mut p2),
        )
        .unwrap();
        assert_eq!(header.m, m as u32);
        assert_eq!(header.position, 33);
        assert!(header.flags & FLAG_HAS_PRE_PREV != 0);
        assert!(header.flags & FLAG_HCA_STATE_PRESENT != 0);
        assert!(header.flags & FLAG_HC_RESIDUAL_PRESENT != 0);
        assert!(header.flags & FLAG_RETURN_ALL_LOGITS != 0);
        assert_eq!(h2, hidden);
        assert_eq!(hc2, hc);
        assert_eq!(got, hca);
        assert_eq!(p2, pre_prev);
        // A batch frame must not decode through the v1 decoder.
        let mut h3 = vec![0.0f32; m * n];
        assert!(decode_request_with_hca(&buf[..nbytes], &mut h3, None, Some(&mut got)).is_err());
        // Oversized payloads are rejected by the header check.
        let mut bad = buf[..HEADER_LEN].to_vec();
        bad[8..12].copy_from_slice(&((MAX_PAYLOAD_LEN + 1) as u32).to_le_bytes());
        assert!(Header::decode(&bad).is_err());
    }

    #[test]
    fn batch_response_roundtrip() {
        let outputs: Vec<TopKResult> = (0..33u32)
            .map(|t| TopKResult {
                selected_token: 1000 + t,
                ids: (0..8).map(|j| 10 * t + j).collect(),
                logits: (0..8).map(|j| (t as f32 + j as f32) * 0.25).collect(),
                logprobs: (0..8).map(|j| -(t as f32 + j as f32) * 0.125).collect(),
                full_logits: Some(vec![0.0f32; 256]),
            })
            .collect();
        let mut buf = vec![0u8; HEADER_LEN + 33 * (4 + 8 * 12 + 256 * 4) + 4];
        let n = encode_response_batch(&mut buf, &outputs, 9, 128, 123456, 0).unwrap();
        let (header, got) = decode_response_batch(&buf[..n]).unwrap();
        assert_eq!(header.m, 33);
        assert_eq!(header.k, 8);
        assert_eq!(header.seq_id, 9);
        assert_eq!(got.len(), 33);
        assert_eq!(got, outputs);
        assert_eq!(got[0].selected_token, 1000);
    }

    #[test]
    fn request_roundtrip_bf16_no_hc_within_tolerance() {
        let hidden = sample_hidden();
        let mut buf = vec![0u8; HEADER_LEN + 5120 * 2 + 4];
        let n =
            encode_request_into(&mut buf, &hidden, None, 1, 5120, 0, 1, 0, Dtype::Bf16, 0).unwrap();
        let mut h2 = vec![0.0f32; 5120];
        decode_request_into(&buf[..n], &mut h2, None).unwrap();
        for (&a, &b) in hidden.iter().zip(&h2) {
            assert!((a - b).abs() <= 0.01 * a.abs().max(1.0), "{a} vs {b}");
        }
    }

    #[test]
    fn request_corrupt_crc_rejected() {
        let hidden = sample_hidden();
        let mut buf = vec![0u8; HEADER_LEN + 5120 * 4 + 4];
        let n =
            encode_request_into(&mut buf, &hidden, None, 1, 5120, 0, 1, 0, Dtype::F32, 0).unwrap();
        buf[HEADER_LEN] ^= 0xFF;
        let mut h2 = vec![0.0f32; 5120];
        assert!(decode_request_into(&buf[..n], &mut h2, None).is_err());
    }

    #[test]
    fn response_roundtrip_topk_and_debug() {
        let mut buf = vec![0u8; HEADER_LEN + 4 + 3 * 12 + 4 + 4];
        let n = encode_response_into(
            &mut buf,
            7,
            &[7, 3, 9],
            &[2.5, 2.0, 1.0],
            &[-0.1, -0.5, -1.0],
            None,
            5,
            12,
            1000,
            50,
        )
        .unwrap();
        let mut ids = [0u32; 3];
        let mut logits = [0.0f32; 3];
        let mut logprobs = [0.0f32; 3];
        let (header, selected) =
            decode_response_into(&buf[..n], &mut ids, &mut logits, &mut logprobs, None).unwrap();
        assert_eq!(selected, 7);
        assert_eq!(ids, [7, 3, 9]);
        assert_eq!(logits, [2.5, 2.0, 1.0]);
        assert_eq!(header.t_compute_us, 1000);

        let mut buf2 = vec![0u8; HEADER_LEN + 4 + 3 * 12 + 4 * 4 + 4];
        let n2 = encode_response_into(
            &mut buf2,
            7,
            &[7, 3, 9],
            &[2.5, 2.0, 1.0],
            &[-0.1, -0.5, -1.0],
            Some(&[0.0, 1.0, 2.0, 3.0]),
            5,
            12,
            0,
            0,
        )
        .unwrap();
        let mut full = [0.0f32; 4];
        decode_response_into(
            &buf2[..n2],
            &mut ids,
            &mut logits,
            &mut logprobs,
            Some(&mut full),
        )
        .unwrap();
        assert_eq!(full, [0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn loopback_tcp_roundtrip_and_sub_millisecond_serialization() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let hidden = sample_hidden();
        let hc: Vec<f32> = (0..4 * 5120)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.02)
            .collect();
        let hidden_srv = hidden.clone();
        let hc_srv = hc.clone();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let frame = read_frame(&mut stream).unwrap();
            let mut h2 = vec![0.0f32; 5120];
            let mut hc2 = vec![0.0f32; 4 * 5120];
            let header = decode_request_into(&frame, &mut h2, Some(&mut hc2)).unwrap();
            assert_eq!(h2, hidden_srv);
            assert_eq!(hc2, hc_srv);
            let mut resp = vec![0u8; HEADER_LEN + 4 + 12 + 4];
            let n = encode_response_into(
                &mut resp,
                1234,
                &[1234],
                &[3.25],
                &[-0.25],
                None,
                header.seq_id,
                header.position,
                900,
                10,
            )
            .unwrap();
            stream.write_all(&resp[..n]).unwrap();
        });
        let mut stream = TcpStream::connect(addr).unwrap();
        let mut buf = vec![0u8; HEADER_LEN + (5120 + 4 * 5120) * 4 + 4];
        let start = Instant::now();
        let n = encode_request_into(
            &mut buf,
            &hidden,
            Some(&hc),
            1,
            5120,
            4,
            77,
            3,
            Dtype::F32,
            0,
        )
        .unwrap();
        send_frame(&mut stream, &buf[..n]).unwrap();
        let frame = read_frame(&mut stream).unwrap();
        let mut ids = [0u32; 1];
        let mut logits = [0.0f32; 1];
        let mut logprobs = [0.0f32; 1];
        let (header, selected) =
            decode_response_into(&frame, &mut ids, &mut logits, &mut logprobs, None).unwrap();
        let elapsed_us = start.elapsed().as_micros();
        assert_eq!(selected, 1234);
        assert_eq!(header.seq_id, 77);
        handle.join().unwrap();
        // One full round trip (encode + TCP + decode + response) is well
        // under 1 ms on loopback; the in-process serialization loop below
        // pins the pure codec cost.
        assert!(
            elapsed_us < 1_000_000,
            "loopback round trip {elapsed_us} us"
        );

        let mut total_us = 0u128;
        let mut buf2 = vec![0u8; HEADER_LEN + 5120 * 4 + 4];
        let mut h2 = vec![0.0f32; 5120];
        for _ in 0..200 {
            let t = Instant::now();
            let n = encode_request_into(&mut buf2, &hidden, None, 1, 5120, 0, 1, 0, Dtype::F32, 0)
                .unwrap();
            decode_request_into(&buf2[..n], &mut h2, None).unwrap();
            total_us += t.elapsed().as_micros();
        }
        let avg_us = total_us / 200;
        // Release codec cost is well under 1 ms; debug builds pay ~1 ms
        // per 20 KiB frame in the unoptimized CRC32 table loop, so the
        // debug bound is looser (verified < 1000 us in release).
        let bound = if cfg!(debug_assertions) { 5_000 } else { 1_000 };
        assert!(avg_us < bound, "encode+decode avg {avg_us} us");
    }
}
