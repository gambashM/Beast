//! N3-4 Integration Step 1 — Stage-1 (Windows) TCP client for `beast-stage2`.
//!
//! Std-only re-implementation of the wire contract in
//! `crates/beast-metal/src/transport.rs` (that crate is a separate
//! workspace and cannot be linked from here). Byte layout is copied
//! field-for-field from the reference: 60-byte LE header (`BMT1`,
//! version 1, msg_type 1=request / 2=response), request payload
//! hidden `[m, n]` + optional HC residual `[m, hc_count * n]` +
//! optional HCA state (16-byte sub-header `n_comp, comp_dim, n_topk,
//! n_cand` then comp rows, topk32, cand), response payload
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

pub const DTYPE_F32: u8 = 0;
pub const DTYPE_FP16: u8 = 1;
pub const DTYPE_BF16: u8 = 2;

/// Only start layer this client supports (see module docs).
pub const STAGE2_FIRST_LAYER: u16 = 33;
/// Request wire dtype (see module docs).
pub const WIRE_DTYPE: Dtype = Dtype::Fp16;
/// Layer-32 indexer top-k cap, mirrored from transport.rs.
pub const HCA_TOPK_MAX: usize = 512;
/// Defensive cap on one frame's payload (full-logits response is
/// ~517 KiB; 16 MiB leaves headroom without letting a corrupt header
/// force a huge allocation). The reference has no cap.
pub const MAX_PAYLOAD_LEN: usize = 16 * 1024 * 1024;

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

/// Layer-20 HCA state carried by one request (transport.rs::HcaState).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HcaState {
    /// Incoming compressed rows, row-major `[n_comp, comp_dim]`.
    pub comp_rows: Vec<f32>,
    /// Row width (latent head_dim + indexer tail; 640 for the real model).
    pub comp_dim: usize,
    /// Layer-32 indexer selections for L33-35 (`topk32`).
    pub topk32: Vec<u32>,
    /// Layer-20 candidate block ids for the L36 indexer mask.
    pub cand: Vec<u32>,
}

impl HcaState {
    pub fn n_comp(&self) -> usize {
        self.comp_rows.len().checked_div(self.comp_dim).unwrap_or(0)
    }
    pub fn wire_bytes(&self, dtype: Dtype) -> usize {
        16 + self.comp_rows.len() * dtype.bytes_per_elem()
            + (self.topk32.len() + self.cand.len()) * 4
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
    let want_hidden = (m as usize)
        .checked_mul(n as usize)
        .ok_or_else(|| Stage2Error::Invalid("hidden shape overflow".into()))?;
    if hidden.len() != want_hidden {
        return Err(Stage2Error::Shape(format!(
            "hidden {} != {want_hidden}",
            hidden.len()
        )));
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
        if h.topk32.len() > HCA_TOPK_MAX {
            return Err(Stage2Error::Invalid("HCA state: topk32 too long".into()));
        }
    }
    let mut flags = 0u8;
    if hc_residual.is_some() {
        flags |= FLAG_HC_RESIDUAL_PRESENT;
    }
    if hca.is_some() {
        flags |= FLAG_HCA_STATE_PRESENT;
    }
    let payload_len = hidden.len() * dtype.bytes_per_elem()
        + want_hc.unwrap_or(0) * dtype.bytes_per_elem()
        + hca.map(|h| h.wire_bytes(dtype)).unwrap_or(0);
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
    }
    put_u32(buf, off, crc32(&buf[HEADER_LEN..off]));
    Ok(off + 4)
}

pub fn decode_request_with_hca(
    frame: &[u8],
    hidden_out: &mut [f32],
    hc_out: Option<&mut [f32]>,
    mut hca_out: Option<&mut HcaState>,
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
    /// with `rtt_us` filled in.
    pub fn step(
        &mut self,
        hidden: &[f32],
        hc_residual: Option<&[f32]>,
        hca: Option<&HcaState>,
        position: usize,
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
            + hca.map_or(0, |h| h.wire_bytes(dtype));
        let mut buf = vec![0u8; HEADER_LEN + payload_len + 4];
        let seq_id = self.next_seq_id;
        let t_encode_start = Instant::now();
        let written = encode_request_with_hca(
            &mut buf,
            hidden,
            hc_residual,
            hca,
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
}
