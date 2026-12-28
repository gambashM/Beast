//! N3-4 Integration Step 1 — Stage-1 (Windows) TCP client for `beast-stage2`.
//!
//! Std-only re-implementation of the wire contract in
//! `crates/beast-metal/src/transport.rs` (that crate is a separate
//! workspace and cannot be linked from here). Byte layout is copied
//! field-for-field from the reference: 60-byte LE header (`BMT1`,
//! version 1, msg_type 1=request / 2=response), request payload
//! hidden `[m, n]` + optional HC residual `[m, hc_count * n]` +
//! optional HCA state (16-byte sub-header `n_comp, comp_dim, n_topk,
//! n_cand` then comp rows, topk32, cand) + optional trailing
//! `pre_prev` (`[4]` f32 LE, always F32 regardless of frame dtype,
//! appended last under FLAG_HAS_PRE_PREV), response payload
//! selected_token + ids[k] + logits[k] + logprobs[k] (+ optional
//! full_logits when FLAG_FULL_LOGITS_DEBUG), and a trailing CRC32
//! (IEEE, reflected) over the payload only.
//!
//! Wire dtype is FP16 for requests (hidden 5120x2 + hc_residual
//! 4x5120x2 ~= 51 KiB/token, half the F32 cost; comp rows are
//! F16-rounded by Stage-1 already). FP16 rounding changes
//! distributed numerics vs local — distributed parity is G1v2
//! cosine/KL, not SHA; the local default (no `--stage2-addr`) is
//! untouched. Responses are always F32 (transport.rs
//! `encode_response_into`).
//!
//! `layer_start` is fixed at 33: `encode_request_with_hca` in the
//! reference hard-codes `STAGE2_FIRST_LAYER`, and the HCA capture
//! (Layer-20 comp rows, Layer-32 top-k, Layer-20 cand) only matches
//! the L33-39 ratio-1 HCA stack. Any other start layer is rejected
//! at client construction, never encoded as if it were 33.

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::Instant;

use thiserror::Error;

use crate::quant::{bf16_bits_to_f32, f32_to_bf16_bits, f32_to_fp16, fp16_to_f32};

/// Stage-1 client errors: transport failures and wire-contract
/// violations are hard errors — never a silent fallback to local math.
#[derive(Debug, Error)]
pub enum Stage2Error {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("stage2: shape error: {0}")]
    Shape(String),
    #[error("stage2: invalid frame: {0}")]
    Invalid(String),
}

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

/// Wire size of the trailing `pre_prev` field: 4 x f32 LE (HC = 4),
/// always F32 regardless of the frame `dtype` (transport.rs).
pub const PRE_PREV_WIRE_LEN: usize = 16;

pub const DTYPE_F32: u8 = 0;
pub const DTYPE_FP16: u8 = 1;
pub const DTYPE_BF16: u8 = 2;

/// Only start layer this client supports (see module docs).
pub const STAGE2_FIRST_LAYER: u16 = 33;
/// Request wire dtype (see module docs).
pub const WIRE_DTYPE: Dtype = Dtype::Fp16;
/// Layer-32 indexer top-k cap, mirrored from transport.rs.
pub const HCA_TOPK_MAX: usize = 512;
/// Maximum accepted frame payload (excluding header and trailing CRC).
/// Batch requests carry `m` hidden rows, so the v1 cap no longer
/// applies; 64 MiB covers `m = 256` real-model rows with HCA state
/// and `pre_prev` (mirrors transport.rs).
pub const MAX_PAYLOAD_LEN: usize = 64 * 1024 * 1024;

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
    pub fn from_byte(b: u8) -> Result<Self, Stage2Error> {
        match b {
            DTYPE_F32 => Ok(Self::F32),
            DTYPE_FP16 => Ok(Self::Fp16),
            DTYPE_BF16 => Ok(Self::Bf16),
            _ => Err(Stage2Error::Invalid(format!("unknown dtype byte {b}"))),
        }
    }
    pub const fn bytes_per_elem(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Fp16 | Self::Bf16 => 2,
        }
    }
}

/// True when a `--stage2-addr` value actually enables distributed
/// mode. `None` / empty => 100% local path, no socket is opened.
pub fn stage2_enabled(addr: Option<&str>) -> bool {
    addr.is_some_and(|s| !s.trim().is_empty())
}

/// Guard for `--stage2-start-layer`: only 33 is supported (see module
/// docs — the HCA capture assumes L33-39 ratio-1 layers fed by
/// Layer-20 comp rows and Layer-32 top-k).
pub fn validate_start_layer(start_layer: usize) -> Result<(), Stage2Error> {
    if start_layer != STAGE2_FIRST_LAYER as usize {
        return Err(Stage2Error::Invalid(format!(
            "--stage2-start-layer {start_layer} unsupported: only 33 \
             (L33-39 HCA ratio-1 stack, Layer-20 comp / Layer-32 top-k \
             capture) is implemented"
        )));
    }
    Ok(())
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

/// IEEE reflected CRC32 (poly 0xEDB88320), table-driven — identical
/// to `transport.rs::crc32`.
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

impl Header {
    pub fn encode(&self, buf: &mut [u8]) -> Result<(), Stage2Error> {
        if buf.len() < HEADER_LEN {
            return Err(Stage2Error::Shape(format!(
                "header buffer {} < {HEADER_LEN}",
                buf.len()
            )));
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

    pub fn decode(buf: &[u8]) -> Result<Self, Stage2Error> {
        if buf.len() < HEADER_LEN {
            return Err(Stage2Error::Shape(format!(
                "header buffer {} < {HEADER_LEN}",
                buf.len()
            )));
        }
        if get_u32(buf, 0) != MAGIC {
            return Err(Stage2Error::Invalid("bad magic".into()));
        }
        if get_u16(buf, 4) != VERSION {
            return Err(Stage2Error::Invalid(format!(
                "unsupported version {}",
                get_u16(buf, 4)
            )));
        }
        if get_u32(buf, 8) as usize > MAX_PAYLOAD_LEN {
            return Err(Stage2Error::Invalid(format!(
                "payload_len {} exceeds MAX_PAYLOAD_LEN {MAX_PAYLOAD_LEN}",
                get_u32(buf, 8)
            )));
        }
        let msg_type = buf[6];
        if msg_type != MSG_STAGE1_TO_STAGE2 && msg_type != MSG_STAGE2_TO_STAGE1 {
            return Err(Stage2Error::Invalid(format!("unknown msg_type {msg_type}")));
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

/// Layer-20 HCA state carried by a request (transport.rs::HcaState).
///
/// For `m == 1` (v1) `topk32`/`cand` hold the single token's selections
/// and `per_token` is empty. For `m > 1` the wire carries one shared
/// `comp_rows` block plus `m` per-token records in `per_token`
/// (length `m`); `topk32`/`cand` are then unused on the wire.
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
/// Encode a Stage1->Stage2 request into `buf`. Returns bytes written
/// (header + payload + CRC). `hidden` is [m, n]; `hc_residual`, if
/// present, is [m, hc_count * n]; `hca`, if present, is the Layer-20
/// state. `layer_start` is always 33 (validated by callers).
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
) -> Result<usize, Stage2Error> {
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
/// (4 x f32, HC = 4): the previous layer's FFN pre-mix, appended as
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
) -> Result<usize, Stage2Error> {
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
) -> Result<usize, Stage2Error> {
    let want_hidden = (m as usize)
        .checked_mul(n as usize)
        .ok_or_else(|| Stage2Error::Invalid("hidden shape overflow".into()))?;
    if hidden.len() != want_hidden {
        return Err(Stage2Error::Shape(format!(
            "hidden {} != {want_hidden}",
            hidden.len()
        )));
    }
    if let Some(p) = pre_prev {
        if p.len() != 4 * m as usize {
            return Err(Stage2Error::Shape(format!(
                "pre_prev {} != {}",
                p.len(),
                4 * m as usize
            )));
        }
    }
    if let Some(h) = hca {
        if !h.per_token.is_empty() && h.per_token.len() != m as usize {
            return Err(Stage2Error::Invalid(
                "HCA per_token length must equal m for batched requests".into(),
            ));
        }
    }
    let want_hc = hc_residual
        .map(|r| {
            let want = (m as usize)
                .checked_mul(hc_count as usize)
                .and_then(|v| v.checked_mul(n as usize))
                .ok_or_else(|| Stage2Error::Invalid("hc_residual shape overflow".into()))?;
            if r.len() != want {
                return Err(Stage2Error::Shape(format!(
                    "hc_residual {} != {want}",
                    r.len()
                )));
            }
            Ok(want)
        })
        .transpose()?;
    if let Some(h) = hca {
        if h.comp_dim == 0 || !h.comp_rows.len().is_multiple_of(h.comp_dim) {
            return Err(Stage2Error::Invalid(
                "HCA state: bad comp_rows/comp_dim".into(),
            ));
        }
        if h.topk32.len() > HCA_TOPK_MAX
            || h.per_token.iter().any(|t| t.topk32.len() > HCA_TOPK_MAX)
        {
            return Err(Stage2Error::Invalid("HCA state: topk32 too long".into()));
        }
    }
    // m == 1 with a single per_token record must encode as v1
    // (16-byte HCA sub-header, top-level topk32/cand), never the
    // 8-byte batch sub-header under an m == 1 header (Mac's
    // decode_request_batch reads v1 for m == 1).
    let hca_m1_norm: Option<HcaState> = if m == 1 {
        hca.map(|h| {
            if h.per_token.len() == 1 {
                HcaState {
                    comp_rows: h.comp_rows.clone(),
                    comp_dim: h.comp_dim,
                    topk32: h.per_token[0].topk32.clone(),
                    cand: h.per_token[0].cand.clone(),
                    per_token: Vec::new(),
                }
            } else {
                h.clone()
            }
        })
    } else {
        None
    };
    let hca: Option<&HcaState> = hca_m1_norm.as_ref().map(|h| h as &HcaState).or(hca);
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
        return Err(Stage2Error::Invalid(format!(
            "payload_len {payload_len} exceeds MAX_PAYLOAD_LEN {MAX_PAYLOAD_LEN}"
        )));
    }
    let total = HEADER_LEN + payload_len + 4;
    if buf.len() < total {
        return Err(Stage2Error::Shape(format!(
            "encode buffer {} < {total}",
            buf.len()
        )));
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

pub fn decode_request_with_hca(
    frame: &[u8],
    hidden_out: &mut [f32],
    hc_out: Option<&mut [f32]>,
    hca_out: Option<&mut HcaState>,
) -> Result<Header, Stage2Error> {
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
) -> Result<Header, Stage2Error> {
    let header = Header::decode(frame)?;
    if header.msg_type != MSG_STAGE1_TO_STAGE2 {
        return Err(Stage2Error::Invalid(
            "decode_request: wrong msg_type".into(),
        ));
    }
    let payload_len = header.payload_len as usize;
    if payload_len > MAX_PAYLOAD_LEN {
        return Err(Stage2Error::Invalid(format!(
            "payload_len {payload_len} > MAX_PAYLOAD_LEN"
        )));
    }
    let need = HEADER_LEN + payload_len + 4;
    if frame.len() < need {
        return Err(Stage2Error::Shape(format!(
            "frame {} < {need}",
            frame.len()
        )));
    }
    if get_u32(frame, HEADER_LEN + payload_len)
        != crc32(&frame[HEADER_LEN..HEADER_LEN + payload_len])
    {
        return Err(Stage2Error::Invalid("decode_request: CRC mismatch".into()));
    }
    let bpe = header.dtype.bytes_per_elem();
    let hidden_want = (header.m as usize) * (header.n as usize);
    if hidden_out.len() != hidden_want {
        return Err(Stage2Error::Shape(format!(
            "hidden_out {} != {hidden_want}",
            hidden_out.len()
        )));
    }
    let mut off = HEADER_LEN;
    for slot in hidden_out.iter_mut() {
        *slot = read_elem(frame, off, header.dtype);
        off += bpe;
    }
    let has_hc = header.flags & FLAG_HC_RESIDUAL_PRESENT != 0;
    if has_hc {
        let hc = hc_out
            .ok_or_else(|| Stage2Error::Invalid("request has HC flag but no hc_out".into()))?;
        let want = (header.m as usize) * (header.hc_count as usize) * (header.n as usize);
        if hc.len() != want {
            return Err(Stage2Error::Shape(format!("hc_out {} != {want}", hc.len())));
        }
        for slot in hc.iter_mut() {
            *slot = read_elem(frame, off, header.dtype);
            off += bpe;
        }
    } else if hc_out.is_some() {
        return Err(Stage2Error::Invalid(
            "hc_out supplied but request has no HC flag".into(),
        ));
    }
    let has_hca = header.flags & FLAG_HCA_STATE_PRESENT != 0;
    if has_hca {
        let hca = hca_out
            .as_deref_mut()
            .ok_or_else(|| Stage2Error::Invalid("request has HCA flag but no hca_out".into()))?;
        if off + 16 > HEADER_LEN + payload_len {
            return Err(Stage2Error::Invalid("truncated HCA sub-header".into()));
        }
        let n_comp = get_u32(frame, off) as usize;
        let comp_dim = get_u32(frame, off + 4) as usize;
        let n_topk = get_u32(frame, off + 8) as usize;
        let n_cand = get_u32(frame, off + 12) as usize;
        off += 16;
        if comp_dim == 0 || n_topk > HCA_TOPK_MAX {
            return Err(Stage2Error::Invalid("HCA sub-header out of range".into()));
        }
        let want = n_comp * comp_dim * bpe + (n_topk + n_cand) * 4;
        if off + want > HEADER_LEN + payload_len {
            return Err(Stage2Error::Invalid("truncated HCA payload".into()));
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
        return Err(Stage2Error::Invalid(
            "hca_out supplied but request has no HCA flag".into(),
        ));
    }
    let has_pre_prev = header.flags & FLAG_HAS_PRE_PREV != 0;
    if has_pre_prev {
        let p = pre_prev_out.ok_or_else(|| {
            Stage2Error::Invalid("request has pre_prev flag but no pre_prev_out".into())
        })?;
        if off + PRE_PREV_WIRE_LEN > HEADER_LEN + payload_len {
            return Err(Stage2Error::Invalid("truncated pre_prev payload".into()));
        }
        for slot in p.iter_mut() {
            *slot = f32::from_bits(get_u32(frame, off));
            off += 4;
        }
    } else if pre_prev_out.is_some() {
        return Err(Stage2Error::Invalid(
            "pre_prev_out supplied but request has no pre_prev flag".into(),
        ));
    }
    if off != HEADER_LEN + payload_len {
        return Err(Stage2Error::Invalid(
            "payload length does not match header fields".into(),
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
) -> Result<Header, Stage2Error> {
    let header = Header::decode(frame)?;
    if header.msg_type != MSG_STAGE1_TO_STAGE2 {
        return Err(Stage2Error::Invalid(
            "decode_request: wrong msg_type".into(),
        ));
    }
    let m = header.m as usize;
    let payload_len = header.payload_len as usize;
    let need = HEADER_LEN + payload_len + 4;
    if frame.len() < need {
        return Err(Stage2Error::Shape(format!(
            "frame {} < {need}",
            frame.len()
        )));
    }
    if get_u32(frame, HEADER_LEN + payload_len)
        != crc32(&frame[HEADER_LEN..HEADER_LEN + payload_len])
    {
        return Err(Stage2Error::Invalid("decode_request: CRC mismatch".into()));
    }
    let bpe = header.dtype.bytes_per_elem();
    let hidden_want = m * header.n as usize;
    if hidden_out.len() != hidden_want {
        return Err(Stage2Error::Shape(format!(
            "hidden_out {} != {hidden_want}",
            hidden_out.len()
        )));
    }
    let mut off = HEADER_LEN;
    for slot in hidden_out.iter_mut() {
        *slot = read_elem(frame, off, header.dtype);
        off += bpe;
    }
    let has_hc = header.flags & FLAG_HC_RESIDUAL_PRESENT != 0;
    if has_hc {
        let hc = hc_out
            .ok_or_else(|| Stage2Error::Invalid("request has HC flag but no hc_out".into()))?;
        let want = m * header.hc_count as usize * header.n as usize;
        if hc.len() != want {
            return Err(Stage2Error::Shape(format!("hc_out {} != {want}", hc.len())));
        }
        for slot in hc.iter_mut() {
            *slot = read_elem(frame, off, header.dtype);
            off += bpe;
        }
    } else if hc_out.is_some() {
        return Err(Stage2Error::Invalid(
            "hc_out supplied but request has no HC flag".into(),
        ));
    }
    let has_hca = header.flags & FLAG_HCA_STATE_PRESENT != 0;
    if has_hca {
        let hca = hca_out
            .as_deref_mut()
            .ok_or_else(|| Stage2Error::Invalid("request has HCA flag but no hca_out".into()))?;
        if m == 1 {
            // v1 sub-header, verbatim.
            if off + 16 > HEADER_LEN + payload_len {
                return Err(Stage2Error::Invalid("truncated HCA sub-header".into()));
            }
            let n_comp = get_u32(frame, off) as usize;
            let comp_dim = get_u32(frame, off + 4) as usize;
            let n_topk = get_u32(frame, off + 8) as usize;
            let n_cand = get_u32(frame, off + 12) as usize;
            off += 16;
            if comp_dim == 0 || n_topk > HCA_TOPK_MAX {
                return Err(Stage2Error::Invalid("HCA sub-header out of range".into()));
            }
            let want = n_comp * comp_dim * bpe + (n_topk + n_cand) * 4;
            if off + want > HEADER_LEN + payload_len {
                return Err(Stage2Error::Invalid("truncated HCA payload".into()));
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
                return Err(Stage2Error::Invalid("truncated HCA sub-header".into()));
            }
            let n_comp = get_u32(frame, off) as usize;
            let comp_dim = get_u32(frame, off + 4) as usize;
            off += 8;
            if comp_dim == 0 {
                return Err(Stage2Error::Invalid("HCA sub-header out of range".into()));
            }
            if off + n_comp * comp_dim * bpe > HEADER_LEN + payload_len {
                return Err(Stage2Error::Invalid("truncated HCA payload".into()));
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
                    return Err(Stage2Error::Invalid(
                        "truncated HCA per-token record".into(),
                    ));
                }
                let n_topk = get_u32(frame, off) as usize;
                let n_cand = get_u32(frame, off + 4) as usize;
                off += 8;
                if n_topk > HCA_TOPK_MAX || off + (n_topk + n_cand) * 4 > HEADER_LEN + payload_len {
                    return Err(Stage2Error::Invalid(
                        "truncated HCA per-token record".into(),
                    ));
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
        return Err(Stage2Error::Invalid(
            "hca_out supplied but request has no HCA flag".into(),
        ));
    }
    let has_pre_prev = header.flags & FLAG_HAS_PRE_PREV != 0;
    if has_pre_prev {
        let p = pre_prev_out.ok_or_else(|| {
            Stage2Error::Invalid("request has pre_prev flag but no pre_prev_out".into())
        })?;
        if p.len() != 4 * m {
            return Err(Stage2Error::Shape(format!(
                "pre_prev_out {} != {}",
                p.len(),
                4 * m
            )));
        }
        if off + p.len() * 4 > HEADER_LEN + payload_len {
            return Err(Stage2Error::Invalid("truncated pre_prev payload".into()));
        }
        for slot in p.iter_mut() {
            *slot = f32::from_bits(get_u32(frame, off));
            off += 4;
        }
    } else if pre_prev_out.is_some() {
        return Err(Stage2Error::Invalid(
            "pre_prev_out supplied but request has no pre_prev flag".into(),
        ));
    }
    if off != HEADER_LEN + payload_len {
        return Err(Stage2Error::Invalid(
            "payload length does not match header fields".into(),
        ));
    }
    Ok(header)
}

#[allow(clippy::too_many_arguments)] // wire header fields stay explicit
/// Encode a Stage2->Stage1 response into `buf` (mirror of
/// transport.rs::encode_response_into, used by loopback tests).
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
) -> Result<usize, Stage2Error> {
    let k = ids.len();
    if logits.len() != k || logprobs.len() != k {
        return Err(Stage2Error::Shape(format!(
            "response top-k arrays: logits {} / logprobs {} != k {k}",
            logits.len(),
            logprobs.len()
        )));
    }
    let n = full_logits.map_or(0, |f| f.len() as u32);
    let payload_len = 4
        + k * 4
        + k * 4
        + k * 4
        + if full_logits.is_some() {
            n as usize * 4
        } else {
            0
        };
    let total = HEADER_LEN + payload_len + 4;
    if buf.len() < total {
        return Err(Stage2Error::Shape(format!(
            "encode buffer {} < {total}",
            buf.len()
        )));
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

/// Encode a batched response: one frame whose payload is
/// `outputs.len()` consecutive single-token records, each exactly
/// the v1 record layout. Header `m` = record count, `k` = per-record
/// top-k width; all records must share `k` and `full_logits`
/// presence.
pub fn encode_response_batch(
    buf: &mut [u8],
    outputs: &[TopKResult],
    seq_id: u32,
    position: u32,
    t_compute_us: u64,
    t_serialize_us: u64,
) -> Result<usize, Stage2Error> {
    if outputs.is_empty() {
        return Err(Stage2Error::Invalid(
            "encode_response_batch: no outputs".into(),
        ));
    }
    let k = outputs[0].ids.len();
    let full_logits = outputs[0].full_logits.as_deref();
    for o in outputs {
        if o.ids.len() != k || o.logits.len() != k || o.logprobs.len() != k {
            return Err(Stage2Error::Shape(format!(
                "response batch top-k arrays: {} != {k}",
                o.ids.len()
            )));
        }
        match (full_logits, o.full_logits.as_deref()) {
            (None, None) => {}
            (Some(a), Some(b)) if a.len() == b.len() => {}
            _ => {
                return Err(Stage2Error::Invalid(
                    "response batch: full_logits presence/length must be uniform".into(),
                ));
            }
        }
    }
    let n = full_logits.map_or(0, |f| f.len() as u32);
    let record_len = response_payload_len(k, n, full_logits.is_some());
    let payload_len = record_len * outputs.len();
    if payload_len > MAX_PAYLOAD_LEN {
        return Err(Stage2Error::Invalid(
            "response payload exceeds MAX_PAYLOAD_LEN".into(),
        ));
    }
    let total = HEADER_LEN + payload_len + 4;
    if buf.len() < total {
        return Err(Stage2Error::Shape(format!(
            "encode buffer {} < {total}",
            buf.len()
        )));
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
pub fn decode_response_batch(frame: &[u8]) -> Result<(Header, Vec<TopKResult>), Stage2Error> {
    let header = Header::decode(frame)?;
    if header.msg_type != MSG_STAGE2_TO_STAGE1 {
        return Err(Stage2Error::Invalid(
            "decode_response: wrong msg_type".into(),
        ));
    }
    let count = header.m as usize;
    let k = header.k as usize;
    if count == 0 {
        return Err(Stage2Error::Invalid("decode_response_batch: m == 0".into()));
    }
    let need = HEADER_LEN + header.payload_len as usize + 4;
    if frame.len() < need {
        return Err(Stage2Error::Shape(format!(
            "frame {} < {need}",
            frame.len()
        )));
    }
    if get_u32(frame, HEADER_LEN + header.payload_len as usize)
        != crc32(&frame[HEADER_LEN..HEADER_LEN + header.payload_len as usize])
    {
        return Err(Stage2Error::Invalid("decode_response: CRC mismatch".into()));
    }
    let want =
        count * response_payload_len(k, header.n, header.flags & FLAG_FULL_LOGITS_DEBUG != 0);
    if header.payload_len as usize != want {
        return Err(Stage2Error::Invalid(
            "response batch payload length mismatch".into(),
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
        return Err(Stage2Error::Invalid(
            "response batch payload length mismatch".into(),
        ));
    }
    Ok((header, outputs))
}

pub fn decode_response_into(
    frame: &[u8],
    ids: &mut [u32],
    logits: &mut [f32],
    logprobs: &mut [f32],
    full_out: Option<&mut [f32]>,
) -> Result<(Header, u32), Stage2Error> {
    let header = Header::decode(frame)?;
    if header.msg_type != MSG_STAGE2_TO_STAGE1 {
        return Err(Stage2Error::Invalid(
            "decode_response: wrong msg_type".into(),
        ));
    }
    let payload_len = header.payload_len as usize;
    if payload_len > MAX_PAYLOAD_LEN {
        return Err(Stage2Error::Invalid(format!(
            "payload_len {payload_len} > MAX_PAYLOAD_LEN"
        )));
    }
    let k = header.k as usize;
    if ids.len() != k || logits.len() != k || logprobs.len() != k {
        return Err(Stage2Error::Shape(format!(
            "response top-k buffers: {} / {} / {} != k {k}",
            ids.len(),
            logits.len(),
            logprobs.len()
        )));
    }
    let need = HEADER_LEN + payload_len + 4;
    if frame.len() < need {
        return Err(Stage2Error::Shape(format!(
            "frame {} < {need}",
            frame.len()
        )));
    }
    if get_u32(frame, HEADER_LEN + payload_len)
        != crc32(&frame[HEADER_LEN..HEADER_LEN + payload_len])
    {
        return Err(Stage2Error::Invalid("decode_response: CRC mismatch".into()));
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
        let full = full_out
            .ok_or_else(|| Stage2Error::Invalid("debug response but no full_out buffer".into()))?;
        if full.len() != header.n as usize {
            return Err(Stage2Error::Shape(format!(
                "full_out {} != n {}",
                full.len(),
                header.n
            )));
        }
        for slot in full.iter_mut() {
            *slot = f32::from_bits(get_u32(frame, off));
            off += 4;
        }
    } else if full_out.is_some() {
        return Err(Stage2Error::Invalid(
            "full_out supplied but debug flag not set".into(),
        ));
    }
    if off != HEADER_LEN + payload_len {
        return Err(Stage2Error::Invalid(
            "response payload length mismatch".into(),
        ));
    }
    Ok((header, selected))
}

/// One decoded Stage-2 response.
#[derive(Debug, Clone)]
pub struct Stage2Response {
    pub selected_token: u32,
    pub ids: Vec<u32>,
    pub logits: Vec<f32>,
    pub logprobs: Vec<f32>,
    pub full_logits: Option<Vec<f32>>,
    pub seq_id: u32,
    pub position: u32,
    pub t_compute_us: u64,
    pub t_serialize_us: u64,
    /// Send->response-received wall time (LAN RTT + server compute +
    /// serialize), measured by the client.
    pub rtt_us: u64,
}

fn decode_response(frame: &[u8], rtt_us: u64) -> Result<Stage2Response, Stage2Error> {
    let header = Header::decode(frame)?;
    if header.msg_type != MSG_STAGE2_TO_STAGE1 {
        return Err(Stage2Error::Invalid(
            "decode_response: wrong msg_type".into(),
        ));
    }
    let k = header.k as usize;
    let mut ids = vec![0u32; k];
    let mut logits = vec![0.0f32; k];
    let mut logprobs = vec![0.0f32; k];
    let mut full: Option<Vec<f32>> = if header.flags & FLAG_FULL_LOGITS_DEBUG != 0 {
        Some(vec![0.0f32; header.n as usize])
    } else {
        None
    };
    let (header, selected) = decode_response_into(
        frame,
        &mut ids,
        &mut logits,
        &mut logprobs,
        full.as_deref_mut(),
    )?;
    Ok(Stage2Response {
        selected_token: selected,
        ids,
        logits,
        logprobs,
        full_logits: full,
        seq_id: header.seq_id,
        position: header.position,
        t_compute_us: header.t_compute_us,
        t_serialize_us: header.t_serialize_us,
        rtt_us,
    })
}

/// One token's Stage-1 payload for a batched (`m > 1`) ship. The
/// batch frame concatenates `hidden`/`hc_residual` token-major, unions
/// `hca` into shared `comp_rows` + per-token selections, and appends
/// `[m, 4]` `pre_prev` in the same order.
#[derive(Debug, Clone)]
pub struct BatchPayload {
    pub hidden: Vec<f32>,
    pub hc_residual: Vec<f32>,
    pub hca: HcaState,
    pub pre_prev: [f32; 4],
}

/// Decoded batched response: `responses.len() == m` when the request
/// set `FLAG_RETURN_ALL_LOGITS`, else `len() == 1` (the last token
/// `m - 1` record, exact v1 layout).
#[derive(Debug, Clone)]
pub struct Stage2BatchResponse {
    pub responses: Vec<Stage2Response>,
    /// Send->response-received wall time (LAN RTT + server compute
    /// + serialize), measured by the client.
    pub rtt_us: u64,
}

fn decode_response_batch_client(
    frame: &[u8],
    start_pos: usize,
    rtt_us: u64,
) -> Result<Stage2BatchResponse, Stage2Error> {
    let (header, outputs) = decode_response_batch(frame)?;
    let responses = outputs
        .into_iter()
        .enumerate()
        .map(|(i, o)| Stage2Response {
            selected_token: o.selected_token,
            ids: o.ids,
            logits: o.logits,
            logprobs: o.logprobs,
            full_logits: o.full_logits,
            seq_id: header.seq_id,
            position: (start_pos + i) as u32,
            t_compute_us: header.t_compute_us,
            t_serialize_us: header.t_serialize_us,
            rtt_us,
        })
        .collect();
    Ok(Stage2BatchResponse { responses, rtt_us })
}

pub fn send_frame<W: Write>(w: &mut W, frame: &[u8]) -> io::Result<()> {
    w.write_all(frame)?;
    w.flush()
}

/// Read exactly one frame (header, then payload + CRC).
pub fn read_frame<R: Read>(r: &mut R) -> Result<Vec<u8>, Stage2Error> {
    let mut header = [0u8; HEADER_LEN];
    r.read_exact(&mut header)?;
    let header_struct = Header::decode(&header)?;
    if header_struct.payload_len as usize > MAX_PAYLOAD_LEN {
        return Err(Stage2Error::Invalid(format!(
            "payload_len {} > MAX_PAYLOAD_LEN",
            header_struct.payload_len
        )));
    }
    let mut frame = Vec::with_capacity(HEADER_LEN + header_struct.payload_len as usize + 4);
    frame.extend_from_slice(&header);
    let mut rest = vec![0u8; header_struct.payload_len as usize + 4];
    r.read_exact(&mut rest)?;
    frame.extend_from_slice(&rest);
    Ok(frame)
}

/// Persistent Stage-2 connection (one TCP stream, `TCP_NODELAY`).
/// `step` sends exactly one token (`m == 1`); the server advances
/// its KV/HCA state only when `position == kv_len` (or 0 to reset),
/// so callers must ship positions in order.
pub struct Stage2Client {
    stream: TcpStream,
    addr: String,
    start_layer: usize,
    next_seq_id: u32,
}

impl Stage2Client {
    pub fn connect(addr: &str, start_layer: usize) -> Result<Self, Stage2Error> {
        validate_start_layer(start_layer)?;
        let stream = TcpStream::connect(addr)?;
        stream.set_nodelay(true)?;
        Ok(Self {
            stream,
            addr: addr.to_string(),
            start_layer,
            next_seq_id: 0,
        })
    }

    pub fn addr(&self) -> &str {
        &self.addr
    }

    pub fn start_layer(&self) -> usize {
        self.start_layer
    }

    /// One Stage-2 step. `hidden` is `[n_embd]` (channel 0 of the HC
    /// residual stream); `hc_residual` is the full `[hc_count *
    /// n_embd]` stream entering the split layer; `hca` is the
    /// Layer-20 state for this token. Returns the server response
    /// with `rtt_us` filled in. Ships no `pre_prev` (flagless frame);
    /// split forwards use `step_with_pre_prev`.
    pub fn step(
        &mut self,
        hidden: &[f32],
        hc_residual: Option<&[f32]>,
        hca: Option<&HcaState>,
        position: usize,
    ) -> Result<Stage2Response, Stage2Error> {
        self.step_with_pre_prev(hidden, hc_residual, hca, position, None)
    }

    /// `step` with the previous layer's FFN pre-mix (`[f32; 4]`),
    /// shipped as the trailing `pre_prev` field under
    /// `FLAG_HAS_PRE_PREV` (always F32 LE, independent of wire dtype).
    /// In a split forward this is Layer 32's FFN pre-mix: Stage-2's
    /// first layer (L33) must collapse with it, not with the layer-0
    /// identity copy. `None` encodes a flagless frame.
    #[allow(clippy::too_many_arguments)] // step signature + pre_prev
    pub fn step_with_pre_prev(
        &mut self,
        hidden: &[f32],
        hc_residual: Option<&[f32]>,
        hca: Option<&HcaState>,
        position: usize,
        pre_prev: Option<&[f32; 4]>,
    ) -> Result<Stage2Response, Stage2Error> {
        if hidden.is_empty() {
            return Err(Stage2Error::Shape("hidden is empty".into()));
        }
        let n = hidden.len() as u32;
        let hc_count = match hc_residual {
            Some(r) => {
                if r.len() % hidden.len() != 0 {
                    return Err(Stage2Error::Shape(format!(
                        "hc_residual len {} not a multiple of n_embd {}",
                        r.len(),
                        hidden.len()
                    )));
                }
                let hc = r.len() / hidden.len();
                u8::try_from(hc).map_err(|_| Stage2Error::Shape(format!("hc_count {hc} > 255")))?
            }
            None => 0,
        };
        let dtype = WIRE_DTYPE;
        let payload_len = hidden.len() * dtype.bytes_per_elem()
            + hc_residual.map_or(0, |r| r.len() * dtype.bytes_per_elem())
            + hca.map_or(0, |h| h.wire_bytes(dtype))
            + if pre_prev.is_some() {
                PRE_PREV_WIRE_LEN
            } else {
                0
            };
        let mut buf = vec![0u8; HEADER_LEN + payload_len + 4];
        let seq_id = self.next_seq_id;
        let t_encode_start = Instant::now();
        let written = encode_request_with_pre_prev(
            &mut buf,
            hidden,
            hc_residual,
            hca,
            pre_prev,
            1,
            n,
            hc_count,
            seq_id,
            position as u32,
            dtype,
            0, // patched below with measured encode time
        )?;
        let t_encode_us = t_encode_start.elapsed().as_micros() as u64;
        if t_encode_us != 0 {
            buf[36..44].copy_from_slice(&t_encode_us.to_le_bytes());
            // Re-stamp CRC? t_encode_us is in the HEADER, CRC covers
            // payload only — no re-stamp needed.
        }
        let t_rtt = Instant::now();
        send_frame(&mut self.stream, &buf[..written])?;
        let frame = read_frame(&mut self.stream)?;
        let rtt_us = t_rtt.elapsed().as_micros() as u64;
        self.next_seq_id = self.next_seq_id.wrapping_add(1);
        decode_response(&frame, rtt_us)
    }

    /// Batched Stage-2 ship: ONE `BMT1` frame for `payloads` (chunk
    /// starting at `start_pos`). `return_all_logits` sets
    /// `FLAG_RETURN_ALL_LOGITS`; when false the server returns only
    /// the last token's record (v1 layout). Assembles the shared
    /// `comp_rows` + per-token HCA records from the payloads.
    pub fn step_batch(
        &mut self,
        payloads: &[BatchPayload],
        start_pos: usize,
        return_all_logits: bool,
    ) -> Result<Stage2BatchResponse, Stage2Error> {
        if payloads.is_empty() {
            return Err(Stage2Error::Shape("step_batch: empty payloads".into()));
        }
        let m = payloads.len() as u32;
        let n = payloads[0].hidden.len();
        if n == 0
            || payloads
                .iter()
                .any(|p| p.hidden.len() != n || p.hc_residual.len() != 4 * n)
        {
            return Err(Stage2Error::Shape(
                "step_batch: payload hidden/hc_residual shape mismatch".into(),
            ));
        }
        let comp_dim = payloads[0].hca.comp_dim;
        if comp_dim == 0
            || payloads
                .iter()
                .any(|p| p.hca.comp_dim != comp_dim || p.hca.comp_rows.len() != comp_dim)
        {
            return Err(Stage2Error::Shape(
                "step_batch: payload HCA comp row shape mismatch".into(),
            ));
        }
        let mut hidden: Vec<f32> = Vec::with_capacity(m as usize * n);
        let mut hc_residual: Vec<f32> = Vec::with_capacity(m as usize * 4 * n);
        let mut comp_rows: Vec<f32> = Vec::with_capacity(m as usize * comp_dim);
        let mut per_token: Vec<HcaTokenSel> = Vec::with_capacity(m as usize);
        let mut pre_prev: Vec<f32> = Vec::with_capacity(4 * m as usize);
        for p in payloads {
            hidden.extend_from_slice(&p.hidden);
            hc_residual.extend_from_slice(&p.hc_residual);
            comp_rows.extend_from_slice(&p.hca.comp_rows);
            per_token.push(HcaTokenSel {
                topk32: p.hca.topk32.clone(),
                cand: p.hca.cand.clone(),
            });
            pre_prev.extend_from_slice(&p.pre_prev);
        }
        // m == 1 must be a byte-identical v1 frame: top-level
        // topk32/cand + empty per_token (16-byte HCA sub-header).
        // Mac's decode_request_batch reads the v1 sub-header for m == 1
        // and rejects the 8-byte batch sub-header as out of range.
        let hca = if m == 1 {
            let sel = per_token.into_iter().next().unwrap();
            HcaState {
                comp_rows,
                comp_dim,
                topk32: sel.topk32,
                cand: sel.cand,
                per_token: Vec::new(),
            }
        } else {
            HcaState {
                comp_rows,
                comp_dim,
                topk32: Vec::new(),
                cand: Vec::new(),
                per_token,
            }
        };
        let dtype = WIRE_DTYPE;
        let payload_len = hidden.len() * dtype.bytes_per_elem()
            + hc_residual.len() * dtype.bytes_per_elem()
            + hca.wire_bytes(dtype)
            + pre_prev.len() * 4;
        let mut buf = vec![0u8; HEADER_LEN + payload_len + 4];
        let seq_id = self.next_seq_id;
        let t_encode_start = Instant::now();
        let written = encode_request_with_pre_prev_batch(
            &mut buf,
            &hidden,
            Some(&hc_residual),
            Some(&hca),
            Some(&pre_prev),
            return_all_logits,
            m,
            n as u32,
            4,
            seq_id,
            start_pos as u32,
            dtype,
            0,
        )?;
        let t_encode_us = t_encode_start.elapsed().as_micros() as u64;
        if t_encode_us != 0 {
            buf[36..44].copy_from_slice(&t_encode_us.to_le_bytes());
        }
        let t_rtt = Instant::now();
        send_frame(&mut self.stream, &buf[..written])?;
        let frame = read_frame(&mut self.stream)?;
        let rtt_us = t_rtt.elapsed().as_micros() as u64;
        self.next_seq_id = self.next_seq_id.wrapping_add(1);
        if return_all_logits {
            decode_response_batch_client(&frame, start_pos, rtt_us)
        } else {
            Ok(Stage2BatchResponse {
                responses: vec![decode_response(&frame, rtt_us)?],
                rtt_us,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;
    use std::thread;

    // FP16-representable, so hidden/hc/hca round-trip exactly at the
    // wire dtype; `pre_prev` values below are NOT FP16-representable,
    // proving the trailing field stays F32.
    fn sample_hidden() -> Vec<f32> {
        (0..5120).map(|i| (((i % 9) as f32) - 4.0) * 0.5).collect()
    }
    fn sample_hc() -> Vec<f32> {
        (0..4 * 5120)
            .map(|i| (((i % 7) as f32) - 3.0) * 0.25)
            .collect()
    }
    fn sample_hca() -> HcaState {
        HcaState {
            comp_rows: (0..640).map(|i| (((i % 5) as f32) - 2.0) * 0.5).collect(),
            comp_dim: 640,
            topk32: (0..512u32).map(|i| 511 - i).collect(),
            cand: vec![0, 7, 63],
            per_token: Vec::new(),
        }
    }

    #[test]
    fn request_with_pre_prev_fp16_trailing_f32_exact() {
        let hidden = sample_hidden();
        let hc = sample_hc();
        let hca = sample_hca();
        // Values from the Mac transport test; none is FP16-exact.
        let pre_prev: [f32; 4] = [0.6467422, 0.90569234, 0.30016974, 0.87129784];

        let base_len = (5120 + 4 * 5120) * 2 + hca.wire_bytes(Dtype::Fp16);
        let mut buf = vec![0u8; HEADER_LEN + base_len + PRE_PREV_WIRE_LEN + 4];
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
            Dtype::Fp16,
            123,
        )
        .unwrap();

        // Flag byte 7: HC | HCA | HAS_PRE_PREV, nothing else.
        assert_eq!(
            buf[7],
            FLAG_HC_RESIDUAL_PRESENT | FLAG_HCA_STATE_PRESENT | FLAG_HAS_PRE_PREV
        );
        assert_eq!(FLAG_HAS_PRE_PREV, 1 << 3);
        // payload_len is exactly the flagless frame + 16.
        let header = Header::decode(&buf[..n]).unwrap();
        assert_eq!(header.payload_len as usize, base_len + PRE_PREV_WIRE_LEN);
        assert_eq!(header.dtype, Dtype::Fp16);
        assert_eq!(n, HEADER_LEN + base_len + PRE_PREV_WIRE_LEN + 4);

        // Trailing 16 bytes: raw F32 LE bits, in order, after HCA.
        let tail = HEADER_LEN + base_len;
        for (i, &v) in pre_prev.iter().enumerate() {
            assert_eq!(
                u32::from_le_bytes(buf[tail + i * 4..tail + i * 4 + 4].try_into().unwrap()),
                v.to_bits(),
                "pre_prev[{i}] raw bits"
            );
        }
        // Trailing CRC32 covers the payload INCLUDING pre_prev.
        let payload_len = header.payload_len as usize;
        assert_eq!(
            u32::from_le_bytes(
                buf[HEADER_LEN + payload_len..HEADER_LEN + payload_len + 4]
                    .try_into()
                    .unwrap()
            ),
            crc32(&buf[HEADER_LEN..HEADER_LEN + payload_len])
        );

        // Exact decode of every section.
        let mut h2 = vec![0.0f32; 5120];
        let mut hc2 = vec![0.0f32; 4 * 5120];
        let mut got = HcaState::default();
        let mut p2: [f32; 4] = [0.0; 4];
        decode_request_with_pre_prev(
            &buf[..n],
            &mut h2,
            Some(&mut hc2),
            Some(&mut got),
            Some(&mut p2),
        )
        .unwrap();
        assert_eq!(h2, hidden);
        assert_eq!(hc2, hc);
        assert_eq!(got, hca);
        assert_eq!(p2, pre_prev);

        // Decoders without a pre_prev slot reject the flagged frame;
        // a pre_prev slot on a flagless frame is an error.
        assert!(
            decode_request_with_hca(&buf[..n], &mut h2, Some(&mut hc2), Some(&mut got)).is_err()
        );
        assert!(decode_request_with_pre_prev(
            &buf[..n],
            &mut h2,
            Some(&mut hc2),
            Some(&mut got),
            None
        )
        .is_err());
        let mut buf2 = vec![0u8; HEADER_LEN + 5120 * 2 + 4];
        let n2 = encode_request_into_flagless(&mut buf2, &hidden);
        let mut h3 = vec![0.0f32; 5120];
        decode_request_with_pre_prev(&buf2[..n2], &mut h3, None, None, None).unwrap();
        let mut p3: [f32; 4] = [0.0; 4];
        assert!(
            decode_request_with_pre_prev(&buf2[..n2], &mut h3, None, None, Some(&mut p3)).is_err()
        );
    }

    fn encode_request_into_flagless(buf: &mut [u8], hidden: &[f32]) -> usize {
        encode_request_with_hca(buf, hidden, None, None, 1, 5120, 0, 1, 0, Dtype::Fp16, 0).unwrap()
    }

    #[test]
    fn batch_m1_wire_identical_to_v1() {
        // Batch encoder at m == 1 must be byte-identical to the v1
        // encoder (mirrors transport.rs::batch_m1_wire_identical_to_v1).
        let hidden = sample_hidden();
        let hc: Vec<f32> = (0..4 * 5120)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.02)
            .collect();
        let hca = HcaState {
            comp_rows: (0..640).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect(),
            comp_dim: 640,
            topk32: (0..512u32).map(|i| 511 - i).collect(),
            cand: vec![0, 7, 63],
            per_token: Vec::new(),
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
    fn batch_m1_per_token_normalizes_to_v1() {
        // encode_request_with_pre_prev_batch with m == 1 and
        // per_token.len() == 1 must emit the v1 16-byte HCA
        // sub-header (byte-identical to encode_request_with_pre_prev),
        // never the 8-byte batch sub-header.
        let hidden = sample_hidden();
        let hc = sample_hc();
        let mut hca_batch = sample_hca();
        hca_batch.per_token = vec![HcaTokenSel {
            topk32: hca_batch.topk32.clone(),
            cand: hca_batch.cand.clone(),
        }];
        hca_batch.topk32 = Vec::new();
        hca_batch.cand = Vec::new();
        let pre_prev: [f32; 4] = [0.6467422, 0.90569234, 0.30016974, 0.87129784];
        let size =
            HEADER_LEN + (5120 + 4 * 5120) * 4 + sample_hca().wire_bytes(Dtype::F32) + 16 + 4;
        let mut v1 = vec![0u8; size];
        let n1 = encode_request_with_pre_prev(
            &mut v1,
            &hidden,
            Some(&hc),
            Some(&sample_hca()),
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
            Some(&hca_batch),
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
            "m=1 per_token frame must equal v1 frame"
        );
        // v1 decoder must accept it.
        let mut h2 = vec![0.0f32; 5120];
        let mut hc2 = vec![0.0f32; 4 * 5120];
        let mut got = HcaState::default();
        let mut p2: [f32; 4] = [0.0; 4];
        decode_request_with_pre_prev(
            &batch[..n2],
            &mut h2,
            Some(&mut hc2),
            Some(&mut got),
            Some(&mut p2),
        )
        .unwrap();
        assert!(got.per_token.is_empty());
    }

    #[test]
    fn batch_m16_roundtrip_with_and_without_return_all_logits() {
        let (m, n) = (16usize, 5120usize);
        let hidden: Vec<f32> = (0..m * n)
            .map(|i| (((i * 37) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let hc: Vec<f32> = (0..m * 4 * n)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.02)
            .collect();
        let hca = HcaState {
            comp_rows: (0..m * 640)
                .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
                .collect(),
            comp_dim: 640,
            topk32: Vec::new(),
            cand: Vec::new(),
            per_token: (0..m)
                .map(|t| HcaTokenSel {
                    topk32: (0..8u32).map(|j| (t as u32 * 8 + j) % 512).collect(),
                    cand: vec![t as u32 / 8, 7],
                })
                .collect(),
        };
        let pre_prev: Vec<f32> = (0..4 * m).map(|i| (i as f32 * 0.125 - 2.0) * 0.5).collect();
        for return_all in [false, true] {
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
                return_all,
                m as u32,
                n as u32,
                4,
                7,
                33,
                Dtype::F32,
                11,
            )
            .unwrap();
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
            assert_eq!(header.flags & FLAG_RETURN_ALL_LOGITS != 0, return_all);
            assert_eq!(h2, hidden);
            assert_eq!(hc2, hc);
            assert_eq!(got, hca);
            assert_eq!(p2, pre_prev);
        }
    }

    #[test]
    fn batch_response_roundtrip_with_and_without_full_logits() {
        for full in [false, true] {
            let outputs: Vec<TopKResult> = (0..16u32)
                .map(|t| TopKResult {
                    selected_token: 1000 + t,
                    ids: (0..8).map(|j| 10 * t + j).collect(),
                    logits: (0..8).map(|j| (t as f32 + j as f32) * 0.25).collect(),
                    logprobs: (0..8).map(|j| -(t as f32 + j as f32) * 0.125).collect(),
                    full_logits: full.then(|| vec![0.0f32; 256]),
                })
                .collect();
            let mut buf =
                vec![0u8; HEADER_LEN + 16 * (4 + 8 * 12 + if full { 256 * 4 } else { 0 }) + 4];
            let n = encode_response_batch(&mut buf, &outputs, 9, 33, 1234, 56).unwrap();
            let (header, got) = decode_response_batch(&buf[..n]).unwrap();
            assert_eq!(header.m, 16);
            assert_eq!(header.k, 8);
            assert_eq!(got, outputs);
        }
    }

    #[test]
    fn loopback_step_batch_return_all_and_single() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let handle = thread::spawn(move || {
            // First frame: return_all=false -> single v1 record.
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.set_nodelay(true);
            let frame = read_frame(&mut stream).unwrap();
            let header = Header::decode(&frame).unwrap();
            assert_eq!(header.m, 16);
            assert_eq!(header.flags & FLAG_RETURN_ALL_LOGITS, 0);
            let mut hidden = vec![0.0f32; 16 * 5120];
            let mut hc = vec![0.0f32; 16 * 4 * 5120];
            let mut hca = HcaState::default();
            let mut pp = vec![0.0f32; 64];
            decode_request_batch(
                &frame,
                &mut hidden,
                Some(&mut hc),
                Some(&mut hca),
                Some(&mut pp),
            )
            .unwrap();
            assert_eq!(hca.per_token.len(), 16);
            assert_eq!(hca.comp_rows.len(), 16 * 640);
            let mut resp = vec![0u8; HEADER_LEN + 4 + 3 * 12 + 4];
            let n = encode_response_into(
                &mut resp,
                42,
                &[42, 7, 9],
                &[3.0, 2.0, 1.0],
                &[-0.1, -0.6, -1.2],
                None,
                header.seq_id,
                header.position,
                1234,
                56,
            )
            .unwrap();
            stream.write_all(&resp[..n]).unwrap();
            // Second frame: return_all=true -> m batch records.
            let frame = read_frame(&mut stream).unwrap();
            let header = Header::decode(&frame).unwrap();
            assert_ne!(header.flags & FLAG_RETURN_ALL_LOGITS, 0);
            let outputs: Vec<TopKResult> = (0..16u32)
                .map(|t| TopKResult {
                    selected_token: 100 + t,
                    ids: vec![100 + t],
                    logits: vec![1.0],
                    logprobs: vec![-0.1],
                    full_logits: None,
                })
                .collect();
            let mut resp = vec![0u8; HEADER_LEN + 16 * (4 + 12) + 4];
            let n =
                encode_response_batch(&mut resp, &outputs, header.seq_id, header.position, 99, 1)
                    .unwrap();
            stream.write_all(&resp[..n]).unwrap();
        });
        let payloads: Vec<BatchPayload> = (0..16)
            .map(|t| BatchPayload {
                hidden: vec![t as f32; 5120],
                hc_residual: vec![t as f32; 4 * 5120],
                hca: HcaState {
                    comp_rows: vec![t as f32; 640],
                    comp_dim: 640,
                    topk32: vec![t as u32],
                    cand: vec![t as u32 / 8],
                    per_token: Vec::new(),
                },
                pre_prev: [t as f32; 4],
            })
            .collect();
        let mut client = Stage2Client::connect(&addr, 33).unwrap();
        let single = client.step_batch(&payloads, 0, false).unwrap();
        assert_eq!(single.responses.len(), 1);
        assert_eq!(single.responses[0].selected_token, 42);
        let all = client.step_batch(&payloads, 16, true).unwrap();
        assert_eq!(all.responses.len(), 16);
        assert_eq!(all.responses[15].selected_token, 115);
        assert_eq!(all.responses[15].position, 31);
        drop(client);
        handle.join().unwrap();
    }

    #[test]
    fn loopback_step_batch_m1_tail() {
        // m == 1 tail chunk (e.g. --prefill-chunk 16 on 33 tokens):
        // step_batch must emit a v1 frame that both the v1 decoder
        // (Mac step path) and decode_request_batch accept, for both
        // return_all_logits values.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.set_nodelay(true);
            for return_all in [false, true] {
                let frame = read_frame(&mut stream).unwrap();
                let header = Header::decode(&frame).unwrap();
                assert_eq!(header.m, 1);
                assert_eq!(header.flags & FLAG_RETURN_ALL_LOGITS != 0, return_all);
                // v1 decode (the Mac m == 1 path).
                let mut hidden = vec![0.0f32; 5120];
                let mut hc = vec![0.0f32; 4 * 5120];
                let mut hca = HcaState::default();
                let mut pre_prev: [f32; 4] = [0.0; 4];
                decode_request_with_pre_prev(
                    &frame,
                    &mut hidden,
                    Some(&mut hc),
                    Some(&mut hca),
                    Some(&mut pre_prev),
                )
                .unwrap();
                assert_eq!(hidden[0], 3.0);
                assert_eq!(hca.topk32, vec![3]);
                assert_eq!(hca.cand, vec![0]);
                assert!(hca.per_token.is_empty());
                assert_eq!(pre_prev, [3.0; 4]);
                // Batch decode must agree (v1 sub-header branch).
                let mut hca2 = HcaState::default();
                let mut pp = vec![0.0f32; 4];
                decode_request_batch(
                    &frame,
                    &mut hidden,
                    Some(&mut hc),
                    Some(&mut hca2),
                    Some(&mut pp),
                )
                .unwrap();
                assert_eq!(hca2, hca);
                if return_all {
                    let outputs = vec![TopKResult {
                        selected_token: 42,
                        ids: vec![42],
                        logits: vec![1.0],
                        logprobs: vec![-0.1],
                        full_logits: None,
                    }];
                    let mut resp = vec![0u8; HEADER_LEN + (4 + 12) + 4];
                    let n = encode_response_batch(
                        &mut resp,
                        &outputs,
                        header.seq_id,
                        header.position,
                        99,
                        1,
                    )
                    .unwrap();
                    stream.write_all(&resp[..n]).unwrap();
                } else {
                    let mut resp = vec![0u8; HEADER_LEN + 4 + 12 + 4];
                    let n = encode_response_into(
                        &mut resp,
                        42,
                        &[42],
                        &[1.0],
                        &[-0.1],
                        None,
                        header.seq_id,
                        header.position,
                        99,
                        1,
                    )
                    .unwrap();
                    stream.write_all(&resp[..n]).unwrap();
                }
            }
        });
        let payload = BatchPayload {
            hidden: vec![3.0f32; 5120],
            hc_residual: vec![3.0f32; 4 * 5120],
            hca: HcaState {
                comp_rows: vec![3.0f32; 640],
                comp_dim: 640,
                topk32: vec![3],
                cand: vec![0],
                per_token: Vec::new(),
            },
            pre_prev: [3.0; 4],
        };
        let mut client = Stage2Client::connect(&addr, 33).unwrap();
        let single = client
            .step_batch(std::slice::from_ref(&payload), 32, false)
            .unwrap();
        assert_eq!(single.responses.len(), 1);
        assert_eq!(single.responses[0].selected_token, 42);
        let all = client.step_batch(&[payload], 32, true).unwrap();
        assert_eq!(all.responses.len(), 1);
        assert_eq!(all.responses[0].selected_token, 42);
        assert_eq!(all.responses[0].position, 32);
        drop(client);
        handle.join().unwrap();
    }

    #[test]
    fn loopback_step_with_pre_prev_flag_len_crc_and_exact_payload() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let expected_pre_prev: [f32; 4] = [0.6467422, 0.90569234, 0.30016974, 0.87129784];
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.set_nodelay(true).unwrap();
            let frame = read_frame(&mut stream).unwrap();
            // Header byte 7 + payload_len (+16 over flagless) checked on raw bytes.
            assert_ne!(frame[7] & FLAG_HAS_PRE_PREV, 0);
            let header = Header::decode(&frame).unwrap();
            let hca_bytes = HcaState {
                comp_rows: (0..640).map(|i| (((i % 5) as f32) - 2.0) * 0.5).collect(),
                comp_dim: 640,
                topk32: (0..512u32).map(|i| 511 - i).collect(),
                cand: vec![0, 7, 63],
                per_token: Vec::new(),
            }
            .wire_bytes(Dtype::Fp16);
            assert_eq!(
                header.payload_len as usize,
                (5120 + 4 * 5120) * 2 + hca_bytes + PRE_PREV_WIRE_LEN
            );
            // CRC32 over payload (including trailing pre_prev).
            assert_eq!(
                u32::from_le_bytes(
                    frame[HEADER_LEN + header.payload_len as usize
                        ..HEADER_LEN + header.payload_len as usize + 4]
                        .try_into()
                        .unwrap()
                ),
                crc32(&frame[HEADER_LEN..HEADER_LEN + header.payload_len as usize])
            );
            let mut hidden = vec![0.0f32; 5120];
            let mut hc = vec![0.0f32; 4 * 5120];
            let mut hca = HcaState::default();
            let mut p: [f32; 4] = [0.0; 4];
            decode_request_with_pre_prev(
                &frame,
                &mut hidden,
                Some(&mut hc),
                Some(&mut hca),
                Some(&mut p),
            )
            .unwrap();
            assert_eq!(p, expected_pre_prev, "exact 4-float payload decode");
            assert_eq!(hidden, sample_hidden());
            assert_eq!(hc, sample_hc());
            assert_eq!(hca.comp_dim, 640);
            assert_eq!(hca.topk32.len(), 512);
            assert_eq!(hca.cand, vec![0, 7, 63]);
            let mut resp = vec![0u8; HEADER_LEN + 4 + 3 * 12 + 4];
            let n = encode_response_into(
                &mut resp,
                42,
                &[42, 7, 9],
                &[3.0, 2.0, 1.0],
                &[-0.1, -0.6, -1.2],
                None,
                header.seq_id,
                header.position,
                1234,
                56,
            )
            .unwrap();
            stream.write_all(&resp[..n]).unwrap();
            // Corrupting a pre_prev byte must trip CRC on the client
            // side of the next decode path: prove the flagless decoder
            // (which would skip the field) also rejects it as flagged.
            assert!(
                decode_request_with_hca(&frame, &mut hidden, Some(&mut hc), Some(&mut hca))
                    .is_err()
            );
        });
        let mut client = Stage2Client::connect(&addr, 33).unwrap();
        let r = client
            .step_with_pre_prev(
                &sample_hidden(),
                Some(&sample_hc()),
                Some(&sample_hca()),
                0,
                Some(&expected_pre_prev),
            )
            .unwrap();
        assert_eq!(r.selected_token, 42);
        assert_eq!(r.position, 0);
        drop(client);
        handle.join().unwrap();
    }

    #[test]
    fn step_without_pre_prev_stays_flagless() {
        // `step` delegates to `step_with_pre_prev(.., None)`: the mock
        // decodes with the flagless HCA decoder and must succeed.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let frame = read_frame(&mut stream).unwrap();
            assert_eq!(frame[7] & FLAG_HAS_PRE_PREV, 0);
            let mut hidden = vec![0.0f32; 5120];
            decode_request_with_hca(&frame, &mut hidden, None, None).unwrap();
            let header = Header::decode(&frame).unwrap();
            let mut resp = vec![0u8; HEADER_LEN + 4 + 12 + 4];
            let n = encode_response_into(
                &mut resp,
                7,
                &[7],
                &[1.0],
                &[-1.0],
                None,
                header.seq_id,
                header.position,
                1,
                1,
            )
            .unwrap();
            stream.write_all(&resp[..n]).unwrap();
        });
        let mut client = Stage2Client::connect(&addr, 33).unwrap();
        let r = client.step(&sample_hidden(), None, None, 0).unwrap();
        assert_eq!(r.selected_token, 7);
        drop(client);
        handle.join().unwrap();
    }
}
