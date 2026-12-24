//! Selective Stage-2 GGUF v3 shard loader.
//!
//! Self-contained minimal GGUF v3 (and v2) reader, matching
//! `crates/beast-native/src/gguf.rs`: magic `0x4655_4747`, version, KV
//! section (all scalar/array value types 0..=12), then tensor infos, then
//! the data section aligned to `general.alignment` (default 32).
//!
//! `load_stage2` parses every shard header in a model directory but only
//! *reads tensor data* for the requested layer range (`start_layer..end_layer`)
//! plus `output_norm.weight` and `output.weight`. IQ*/Q2_K routed-expert
//! tensors in that range are inventoried (metadata only) and never buffered
//! — they total ~32 GiB for L33-39 and are not executable by this crate;
//! `stage2::Stage2Weights::from_loaded` rejects them explicitly.
//!
//! Loaded bytes are staged into page-aligned `StorageModeShared` buffers
//! by `upload_page_aligned` (buffer length rounded up to 4096, written
//! with `buffer_write` at offset 0 — never `newBufferWithBytesNoCopy` on
//! unaligned file offsets).

use crate::error::MetalError;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const GGUF_MAGIC: u32 = 0x4655_4747;
const PAGE: usize = 4096;

/// GGUF type index -> (block_bytes, block_elems, name). Only types present
/// in the DeepSeek-V4.1 UD-IQ2_XXS census (beast-native quant/mod.rs) are
/// listed; anything else fails closed.
pub fn gguf_type_info(ty: u32) -> Option<(usize, usize, &'static str)> {
    Some(match ty {
        0 => (4, 1, "F32"),
        8 => (34, 32, "Q8_0"),
        10 => (84, 256, "Q2_K"),
        12 => (144, 256, "Q4_K"),
        13 => (176, 256, "Q5_K"),
        14 => (210, 256, "Q6_K"),
        15 => (292, 256, "Q8_K"),
        16 => (66, 256, "IQ2_XXS"),
        17 => (74, 256, "IQ2_XS"),
        18 => (98, 256, "IQ3_XXS"),
        19 => (50, 256, "IQ1_S"),
        22 => (82, 256, "IQ2_S"),
        30 => (2, 1, "BF16"),
        _ => return None,
    })
}

/// Quant types this crate can execute via `kernels::gemm`. Includes the
/// routed-expert IQ types (IQ2_XXS 16, IQ3_XXS 18, IQ2_S 22); IQ2_XS,
/// IQ1_S and Q2_K/Q4_K remain inventoried-only.
pub fn is_executable_type(ty: u32) -> bool {
    matches!(ty, 0 | 8 | 13 | 14 | 16 | 18 | 22 | 30)
}

#[derive(Debug, Clone)]
pub enum KvValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(Vec<u8>),
    Arr(u32, Vec<KvValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl KvValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            Self::U32(v) => Some(*v as u64),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            Self::I32(v) if *v >= 0 => Some(*v as u64),
            Self::U16(v) => Some(*v as u64),
            Self::U8(v) => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(*v),
            Self::F32(v) => Some(*v as f64),
            _ => None,
        }
    }
}

struct Reader {
    f: File,
    pos: u64,
    path: String,
}

impl Reader {
    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), MetalError> {
        self.f.read_exact(buf).map_err(|e| {
            MetalError::invalid(format!("{}: read at {}: {e}", self.path, self.pos))
        })?;
        self.pos += buf.len() as u64;
        Ok(())
    }
    fn u8(&mut self) -> Result<u8, MetalError> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }
    fn u16(&mut self) -> Result<u16, MetalError> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }
    fn u32(&mut self) -> Result<u32, MetalError> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> Result<u64, MetalError> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn i32(&mut self) -> Result<i32, MetalError> {
        Ok(self.u32()? as i32)
    }
    fn i64(&mut self) -> Result<i64, MetalError> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> Result<f32, MetalError> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64, MetalError> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn string(&mut self) -> Result<Vec<u8>, MetalError> {
        let len = self.u64()? as usize;
        if len > 1 << 24 {
            return Err(MetalError::invalid(format!(
                "{}: string len {len} implausible",
                self.path
            )));
        }
        let mut buf = vec![0u8; len];
        self.read_exact(&mut buf)?;
        Ok(buf)
    }
}

fn read_value(r: &mut Reader, ty: u32, key: &str) -> Result<KvValue, MetalError> {
    match ty {
        0 => Ok(KvValue::U8(r.u8()?)),
        1 => Ok(KvValue::I8(r.u8()? as i8)),
        2 => Ok(KvValue::U16(r.u16()?)),
        3 => Ok(KvValue::I16(r.u16()? as i16)),
        4 => Ok(KvValue::U32(r.u32()?)),
        5 => Ok(KvValue::I32(r.i32()?)),
        6 => Ok(KvValue::F32(r.f32()?)),
        7 => Ok(KvValue::Bool(r.u8()? != 0)),
        8 => Ok(KvValue::Str(r.string()?)),
        9 => {
            let elem_ty = r.u32()?;
            let count = r.u64()?;
            if count > 1 << 30 {
                return Err(MetalError::invalid(format!(
                    "kv {key}: array count {count} implausible"
                )));
            }
            let mut elems = Vec::with_capacity(count as usize);
            for _ in 0..count {
                elems.push(read_value(r, elem_ty, key)?);
            }
            Ok(KvValue::Arr(elem_ty, elems))
        }
        10 => Ok(KvValue::U64(r.u64()?)),
        11 => Ok(KvValue::I64(r.i64()?)),
        12 => Ok(KvValue::F64(r.f64()?)),
        _ => Err(MetalError::invalid(format!("kv {key}: unknown type {ty}"))),
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<u64>, // GGUF order: dim0 first (contiguous)
    pub ty: u32,
    pub offset: u64, // relative to the data section
    pub nbytes: u64,
}

impl TensorInfo {
    pub fn type_name(&self) -> Option<&'static str> {
        gguf_type_info(self.ty).map(|x| x.2)
    }
    pub fn is_executable(&self) -> bool {
        is_executable_type(self.ty)
    }
}

/// Parsed header + tensor infos of one shard. `data_offset` is the absolute
/// file offset of the data section.
#[derive(Debug)]
pub struct ShardHeader {
    pub version: u32,
    pub kv: BTreeMap<String, KvValue>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64,
    pub alignment: u64,
}

fn nbytes_for(shape: &[u64], ty: u32) -> Result<u64, MetalError> {
    let (bb, be, _) =
        gguf_type_info(ty).ok_or_else(|| MetalError::invalid(format!("unknown GGUF type {ty}")))?;
    let total: u64 = shape.iter().product();
    if !total.is_multiple_of(be as u64) {
        return Err(MetalError::invalid(format!(
            "tensor shape {shape:?} not a multiple of block_elems {be}"
        )));
    }
    Ok(total / be as u64 * bb as u64)
}

pub fn parse_shard_header(path: &Path) -> Result<ShardHeader, MetalError> {
    let path_s = path.display().to_string();
    let mut f = File::open(path).map_err(|e| MetalError::invalid(format!("open {path_s}: {e}")))?;
    f.seek(SeekFrom::Start(0))
        .map_err(|e| MetalError::invalid(format!("seek {path_s}: {e}")))?;
    let mut r = Reader {
        f,
        pos: 0,
        path: path_s,
    };
    let magic = r.u32()?;
    if magic != GGUF_MAGIC {
        return Err(MetalError::invalid(format!("bad GGUF magic {magic:#010x}")));
    }
    let version = r.u32()?;
    if version != 2 && version != 3 {
        return Err(MetalError::invalid(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let (n_tensors, n_kv) = if version == 3 {
        (r.u64()?, r.u64()?)
    } else {
        (r.u32()? as u64, r.u32()? as u64)
    };
    if n_kv > 1_000_000 || n_tensors > 1_000_000 {
        return Err(MetalError::invalid("GGUF counts implausible"));
    }
    let mut kv = BTreeMap::new();
    for _ in 0..n_kv {
        let key = String::from_utf8_lossy(&r.string()?).into_owned();
        let ty = r.u32()?;
        kv.insert(key.clone(), read_value(&mut r, ty, &key)?);
    }
    let mut tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = String::from_utf8_lossy(&r.string()?).into_owned();
        let n_dims = r.u32()? as usize;
        if n_dims == 0 || n_dims > 4 {
            return Err(MetalError::invalid(format!(
                "tensor {name}: n_dims {n_dims}"
            )));
        }
        let mut shape = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            shape.push(r.u64()?);
        }
        let ty = r.u32()?;
        let offset = r.u64()?;
        let nbytes = nbytes_for(&shape, ty)?;
        tensors.push(TensorInfo {
            name,
            shape,
            ty,
            offset,
            nbytes,
        });
    }
    let alignment = kv
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .filter(|&a| a.is_power_of_two() && a > 0)
        .unwrap_or(32);
    let data_offset = r.pos.div_ceil(alignment) * alignment;
    Ok(ShardHeader {
        version,
        kv,
        tensors,
        data_offset,
        alignment,
    })
}

/// One selected Stage-2 tensor. `bytes` is `Some` for executable types
/// (F32/BF16/Q8_0/Q5_K/Q6_K/IQ2_XXS/IQ3_XXS/IQ2_S); other types are
/// inventoried with `bytes: None` and never buffered.
#[derive(Debug, Clone)]
pub struct LoadedTensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub ty: u32,
    pub nbytes: u64,
    pub shard: String,
    pub bytes: Option<Vec<u8>>,
}

impl LoadedTensor {
    pub fn type_name(&self) -> Option<&'static str> {
        gguf_type_info(self.ty).map(|x| x.2)
    }
    /// GGUF dim0-contiguous matrix geometry: rows = product(shape[1..]),
    /// cols = shape[0]. `None` for 1-D tensors.
    pub fn matrix_shape(&self) -> Option<(usize, usize)> {
        if self.shape.len() < 2 {
            return None;
        }
        let cols = self.shape[0] as usize;
        let rows: usize = self.shape[1..].iter().map(|&d| d as usize).product();
        Some((rows, cols))
    }
}

#[derive(Debug)]
pub struct LoadedStage2 {
    pub start_layer: u32,
    pub end_layer: u32,
    pub tensors: Vec<LoadedTensor>,
    /// Bytes of executable tensor data actually buffered.
    pub buffered_bytes: u64,
    /// Bytes of non-executable tensors inventoried only.
    pub inventoried_only_bytes: u64,
}

impl LoadedStage2 {
    pub fn get(&self, name: &str) -> Option<&LoadedTensor> {
        self.tensors.iter().find(|t| t.name == name)
    }
    pub fn f32(&self, name: &str) -> Result<Vec<f32>, MetalError> {
        let t = self
            .get(name)
            .ok_or_else(|| MetalError::invalid(format!("missing tensor {name}")))?;
        let bytes = t
            .bytes
            .as_ref()
            .ok_or_else(|| MetalError::invalid(format!("tensor {name} was not buffered")))?;
        if t.ty != 0 {
            return Err(MetalError::invalid(format!(
                "tensor {name} is not F32 (type {})",
                t.ty
            )));
        }
        if !bytes.len().is_multiple_of(4) {
            return Err(MetalError::invalid(format!(
                "tensor {name}: bad byte length"
            )));
        }
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from_le_bytes(*c)))
            .collect())
    }
}

fn is_stage2_tensor(name: &str, start: u32, end: u32) -> bool {
    if name == "output.weight" || name == "output_norm.weight" {
        return true;
    }
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((num, _)) = rest.split_once('.') {
            if let Ok(l) = num.parse::<u32>() {
                return start <= l && l < end;
            }
        }
    }
    false
}

fn shard_files(path: &Path) -> Result<Vec<PathBuf>, MetalError> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(MetalError::invalid(format!(
            "model path {path:?} is neither file nor directory"
        )));
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(path)
        .map_err(|e| MetalError::invalid(format!("read_dir {path:?}: {e}")))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(MetalError::invalid(format!("no .gguf files in {path:?}")));
    }
    Ok(files)
}

/// Parse all shard headers under `path` (file or directory) and load only
/// the Stage-2 tensor range. `max_buffered_bytes` gates executable data
/// *before* any tensor bytes are read (fail cleanly, Jetsam-aware).
/// Defaults: `start_layer=33, end_layer=40` via `load_stage2_default`.
#[allow(clippy::too_many_arguments)]
pub fn load_stage2(
    path: &Path,
    start_layer: u32,
    end_layer: u32,
    max_buffered_bytes: u64,
) -> Result<LoadedStage2, MetalError> {
    if start_layer >= end_layer {
        return Err(MetalError::invalid("load_stage2: start_layer >= end_layer"));
    }
    let mut tensors = Vec::new();
    let mut buffered_bytes = 0u64;
    let mut inventoried_only_bytes = 0u64;
    for file in shard_files(path)? {
        let header = parse_shard_header(&file)?;
        let shard_name = file
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| file.display().to_string());
        for info in &header.tensors {
            if !is_stage2_tensor(&info.name, start_layer, end_layer) {
                continue;
            }
            if info.is_executable() {
                buffered_bytes += info.nbytes;
                if buffered_bytes > max_buffered_bytes {
                    return Err(MetalError::invalid(format!(
                        "Stage-2 executable bytes exceed budget: {buffered_bytes} > {max_buffered_bytes} (Jetsam guard)"
                    )));
                }
            } else {
                inventoried_only_bytes += info.nbytes;
            }
            let bytes = if info.is_executable() {
                let mut buf = vec![0u8; info.nbytes as usize];
                let mut f = File::open(&file)
                    .map_err(|e| MetalError::invalid(format!("open {file:?}: {e}")))?;
                f.seek(SeekFrom::Start(header.data_offset + info.offset))
                    .map_err(|e| MetalError::invalid(format!("seek {file:?}: {e}")))?;
                f.read_exact(&mut buf)
                    .map_err(|e| MetalError::invalid(format!("read tensor {}: {e}", info.name)))?;
                Some(buf)
            } else {
                None
            };
            tensors.push(LoadedTensor {
                name: info.name.clone(),
                shape: info.shape.clone(),
                ty: info.ty,
                nbytes: info.nbytes,
                shard: shard_name.clone(),
                bytes,
            });
        }
    }
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(LoadedStage2 {
        start_layer,
        end_layer,
        tensors,
        buffered_bytes,
        inventoried_only_bytes,
    })
}

pub fn load_stage2_default(
    path: &Path,
    max_buffered_bytes: u64,
) -> Result<LoadedStage2, MetalError> {
    load_stage2(path, 33, 40, max_buffered_bytes)
}

/// Stage `bytes` into a page-aligned `StorageModeShared` `MTLBuffer`:
/// length rounded up to a 4096-byte page, written at offset 0. Never uses
/// `newBufferWithBytesNoCopy` on unaligned file offsets.
#[cfg(target_os = "macos")]
pub fn upload_page_aligned(
    ctx: &crate::context::MetalContext,
    bytes: &[u8],
) -> Result<crate::ffi::Buffer, MetalError> {
    let len = bytes.len().div_ceil(PAGE) * PAGE;
    let buf = ctx.make_buffer_len(len)?;
    if !bytes.is_empty() {
        ctx.buffer_write(&buf, bytes, 0)?;
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn synthetic_header_parse_and_selective_filter() {
        let dir =
            std::env::temp_dir().join(format!("beast-metal-gguf-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("synth-00001-of-00001.gguf");
        write_synthetic2(&path);
        let header = parse_shard_header(&path).unwrap();
        assert_eq!(header.version, 3);
        assert_eq!(header.alignment, 32);
        assert_eq!(header.tensors.len(), 5);
        let q = header
            .tensors
            .iter()
            .find(|t| t.name == "blk.33.attn_q_a.weight")
            .unwrap();
        assert_eq!(q.shape, vec![256, 1]);
        assert_eq!(q.nbytes, 210);
        assert_eq!(q.offset, 16);
        let loaded = load_stage2(&path, 33, 40, 1 << 20).unwrap();
        let names: Vec<&str> = loaded.tensors.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "blk.33.attn_norm.weight",
                "blk.33.attn_q_a.weight",
                "output.weight",
                "output_norm.weight"
            ]
        );
        let norm = loaded.get("blk.33.attn_norm.weight").unwrap();
        assert_eq!(
            norm.bytes.as_ref().unwrap(),
            &[0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x00, 0x40]
        ); // 1.0, 2.0
        assert!(loaded.get("blk.32.attn_norm.weight").is_none());
        assert_eq!(loaded.f32("output_norm.weight").unwrap(), vec![3.0]);
        assert_eq!(loaded.buffered_bytes, 8 + 210 + 210 + 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write_synthetic2(path: &Path) {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&5u64.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        put_str(&mut out, "general.alignment");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&32u32.to_le_bytes());
        let info = |out: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32, off: u64| {
            put_str(out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        };
        // offsets: blk.32 0 (8B), blk.33.norm 8 (8B), attn_q_a 16 (210B),
        // output_norm 226 (4B), output 230 (210B)
        info(&mut out, "blk.32.attn_norm.weight", &[2], 0, 0);
        info(&mut out, "blk.33.attn_norm.weight", &[2], 0, 8);
        info(&mut out, "blk.33.attn_q_a.weight", &[256, 1], 14, 16);
        info(&mut out, "output_norm.weight", &[1], 0, 226);
        info(&mut out, "output.weight", &[256, 1], 14, 230);
        let pad = (32 - out.len() % 32) % 32;
        out.extend(std::iter::repeat_n(0u8, pad));
        out.extend_from_slice(&[0u8; 8]); // blk.32 junk
        out.extend_from_slice(&1.0f32.to_le_bytes());
        out.extend_from_slice(&2.0f32.to_le_bytes());
        out.extend(std::iter::repeat_n(0x5Au8, 210)); // attn_q_a
        out.extend_from_slice(&3.0f32.to_le_bytes());
        out.extend(std::iter::repeat_n(0xA5u8, 210)); // output.weight
        let mut f = File::create(path).unwrap();
        f.write_all(&out).unwrap();
    }

    #[test]
    fn budget_gate_fails_before_reading_data() {
        let dir =
            std::env::temp_dir().join(format!("beast-metal-gguf-budget-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("synth.gguf");
        write_synthetic2(&path);
        assert!(load_stage2(&path, 33, 40, 10).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn iq_expert_tensor_is_buffered() {
        // 3-D IQ2_S expert tensor [cols=256, rows=2, experts=2] (328 B):
        // must be buffered (executable) with its shape preserved so
        // Stage2Weights::from_loaded can slice per-expert matrices.
        let dir = std::env::temp_dir().join(format!("beast-metal-gguf-iq-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("iq.gguf");
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        put_str(&mut out, "blk.33.ffn_gate_exps.weight");
        out.extend_from_slice(&3u32.to_le_bytes());
        for d in [256u64, 2, 2] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&22u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        let pad = (32 - out.len() % 32) % 32;
        out.extend(std::iter::repeat_n(0u8, pad));
        out.extend(std::iter::repeat_n(0x3Cu8, 328));
        let mut f = File::create(&path).unwrap();
        f.write_all(&out).unwrap();
        let loaded = load_stage2(&path, 33, 40, 1 << 20).unwrap();
        let t = loaded.get("blk.33.ffn_gate_exps.weight").unwrap();
        assert_eq!(t.shape, vec![256, 2, 2]);
        assert_eq!(t.bytes.as_ref().unwrap().len(), 328);
        assert_eq!(loaded.buffered_bytes, 328);
        assert_eq!(loaded.inventoried_only_bytes, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_type_fails_closed() {
        assert_eq!(gguf_type_info(99), None);
        assert!(is_executable_type(22)); // IQ2_S expert
        assert!(is_executable_type(18)); // IQ3_XXS expert
        assert!(is_executable_type(16)); // IQ2_XXS
        assert!(!is_executable_type(17)); // IQ2_XS (not implemented)
        assert!(!is_executable_type(19)); // IQ1_S (not implemented)
        assert!(is_executable_type(14)); // Q6_K
    }
}
