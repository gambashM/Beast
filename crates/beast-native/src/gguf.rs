//! Minimal GGUF v2/v3 metadata (KV) reader for the N1 loader.
//!
//! Scope: parse the header + KV section of a shard (shard 1 of the model
//! carries ALL metadata + the tokenizer; shards 2-6 carry tensors only).
//! The tensor DATA section is never touched here — tensor locations come from
//! the header-verified table (docs/native/deepseek41-tensors.json) and are
//! cross-checked against the frozen scan via `beast_check::gguf_manifest::
//! scan_headers` (see loader.rs).
//!
//! Format reference (pinned, read-only): C:\Beast\llama.cpp gguf/include/
//! gguf.h:55-67 (value types) + ggml/src/gguf.cpp (layout); GGUF magic
//! 0x46475547 ("GGUF" LE), version u32, then v3: u64 n_tensors + u64 n_kv /
//! v2: u32 + u32, then n_kv KV entries (string key = u64 len + bytes, u32
//! type, value), then tensor infos (skipped here), then alignment padding.
//!
//! Zero-unsafe (ADR-0002): std::io + explicit LE decoding only.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// "GGUF" as a little-endian u32: bytes 47 47 55 46 -> 0x46554747.
pub const GGUF_MAGIC: u32 = 0x4655_4747;

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("{path}: bad GGUF magic {magic:#010x}")]
    BadMagic { path: String, magic: u32 },
    #[error("unsupported GGUF version {0}")]
    BadVersion(u32),
    #[error("unknown KV type {0} for key '{1}'")]
    BadType(u32, String),
    #[error("truncated at offset {0}")]
    Truncated(u64),
    #[error("{path}: KV count {n} exceeds sane bound {bound}")]
    KvCountOverflow { path: String, n: u64, bound: u64 },
}

/// One GGUF value (recursive for arrays).
#[derive(Debug, Clone)]
pub enum KvValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(Vec<u8>),
    Arr(Box<KvValue>, Vec<KvValue>), // (element type marker, elements)
}

impl KvValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            Self::I32(v) if *v >= 0 => Some(*v as u32),
            Self::U8(v) => Some(*v as u32),
            Self::I8(v) if *v >= 0 => Some(*v as u32),
            Self::U16(v) => Some(*v as u32),
            Self::U64(v) if *v <= u32::MAX as u64 => Some(*v as u32),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::I64(v) => Some(*v),
            Self::U64(v) if *v <= i64::MAX as u64 => Some(*v as i64),
            Self::I32(v) => Some(*v as i64),
            Self::U32(v) => Some(*v as i64),
            Self::I16(v) => Some(*v as i64),
            Self::U16(v) => Some(*v as i64),
            Self::I8(v) => Some(*v as i64),
            Self::U8(v) => Some(*v as i64),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            Self::U32(v) => Some(*v as u64),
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
            Self::I64(v) => Some(*v as f64),
            Self::U64(v) => Some(*v as f64),
            Self::I32(v) => Some(*v as f64),
            Self::U32(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            Self::U8(v) => Some(*v != 0),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(b) => std::str::from_utf8(b).ok(),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[KvValue]> {
        match self {
            Self::Arr(_, a) => Some(a),
            _ => None,
        }
    }
    /// String array as owned Strings (utf-8 lossy on invalid — tokenizer
    /// pieces may contain arbitrary bytes in theory; the vocab loader uses
    /// bytes for pieces and str for merges; this helper is for text-ish keys).
    pub fn as_str_arr(&self) -> Option<Vec<&str>> {
        self.as_arr()?.iter().map(|v| v.as_str()).collect()
    }
}

/// Parsed KV map of one shard (insertion-ordered).
#[derive(Debug, Default)]
pub struct GgufMeta {
    pub version: u32,
    pub n_tensors: u64,
    pub kv: BTreeMap<String, KvValue>,
}

impl GgufMeta {
    pub fn get(&self, key: &str) -> Option<&KvValue> {
        self.kv.get(key)
    }
    pub fn require_str(&self, key: &str) -> Result<String, GgufError> {
        self.get(key)
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .ok_or_else(|| GgufError::BadType(8, key.to_string()))
    }
    pub fn require_u32(&self, key: &str) -> Result<u32, GgufError> {
        self.get(key)
            .and_then(|v| v.as_u32())
            .ok_or_else(|| GgufError::BadType(4, key.to_string()))
    }
    pub fn opt_u32(&self, key: &str) -> Option<u32> {
        self.get(key).and_then(|v| v.as_u32())
    }
    pub fn require_i64(&self, key: &str) -> Result<i64, GgufError> {
        self.get(key)
            .and_then(|v| v.as_i64())
            .ok_or_else(|| GgufError::BadType(5, key.to_string()))
    }
    pub fn opt_i64(&self, key: &str) -> Option<i64> {
        self.get(key).and_then(|v| v.as_i64())
    }
    pub fn require_f64(&self, key: &str) -> Result<f64, GgufError> {
        self.get(key)
            .and_then(|v| v.as_f64())
            .ok_or_else(|| GgufError::BadType(6, key.to_string()))
    }
    pub fn opt_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(|v| v.as_f64())
    }
    pub fn require_bool(&self, key: &str) -> Result<bool, GgufError> {
        self.get(key)
            .and_then(|v| v.as_bool())
            .ok_or_else(|| GgufError::BadType(7, key.to_string()))
    }
    pub fn opt_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(|v| v.as_bool())
    }
    pub fn opt_str(&self, key: &str) -> Option<String> {
        self.get(key).and_then(|v| v.as_str()).map(str::to_string)
    }
    pub fn require_arr(&self, key: &str) -> Result<&[KvValue], GgufError> {
        self.get(key)
            .and_then(|v| v.as_arr())
            .ok_or_else(|| GgufError::BadType(9, key.to_string()))
    }
    pub fn require_str_arr(&self, key: &str) -> Result<Vec<String>, GgufError> {
        let arr = self.require_arr(key)?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(
                v.as_str()
                    .ok_or_else(|| GgufError::BadType(8, key.to_string()))?
                    .to_string(),
            );
        }
        Ok(out)
    }
    pub fn require_i64_arr(&self, key: &str) -> Result<Vec<i64>, GgufError> {
        let arr = self.require_arr(key)?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(
                v.as_i64()
                    .ok_or_else(|| GgufError::BadType(5, key.to_string()))?,
            );
        }
        Ok(out)
    }
    /// i64 array read as u32 (token_type etc.)
    pub fn require_u32_arr(&self, key: &str) -> Result<Vec<u32>, GgufError> {
        let arr = self.require_arr(key)?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(
                v.as_u32()
                    .ok_or_else(|| GgufError::BadType(4, key.to_string()))?,
            );
        }
        Ok(out)
    }
    /// u64 array (deepseek41.ple.layer_multipliers etc.)
    pub fn require_u64_arr(&self, key: &str) -> Result<Vec<u64>, GgufError> {
        let arr = self.require_arr(key)?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(
                v.as_u64()
                    .ok_or_else(|| GgufError::BadType(10, key.to_string()))?,
            );
        }
        Ok(out)
    }
    /// f64 array (scores may be int32 or float32 per llama-vocab.cpp:2889-2908)
    pub fn require_f64_arr(&self, key: &str) -> Result<Vec<f64>, GgufError> {
        let arr = self.require_arr(key)?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(
                v.as_f64()
                    .ok_or_else(|| GgufError::BadType(6, key.to_string()))?,
            );
        }
        Ok(out)
    }
}

struct Reader<'a> {
    f: File,
    path: String,
    pos: u64,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> Reader<'a> {
    fn fill(&mut self, buf: &mut [u8]) -> Result<(), GgufError> {
        self.f.read_exact(buf).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                GgufError::Truncated(self.pos)
            } else {
                GgufError::Io(e)
            }
        })?;
        self.pos += buf.len() as u64;
        Ok(())
    }
    fn u8(&mut self) -> Result<u8, GgufError> {
        let mut b = [0u8; 1];
        self.fill(&mut b)?;
        Ok(b[0])
    }
    fn u16(&mut self) -> Result<u16, GgufError> {
        let mut b = [0u8; 2];
        self.fill(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        let mut b = [0u8; 4];
        self.fill(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        let mut b = [0u8; 8];
        self.fill(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.u8()? as i8)
    }
    fn i16(&mut self) -> Result<i16, GgufError> {
        let mut b = [0u8; 2];
        self.fill(&mut b)?;
        Ok(i16::from_le_bytes(b))
    }
    fn i32(&mut self) -> Result<i32, GgufError> {
        let mut b = [0u8; 4];
        self.fill(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }
    fn i64(&mut self) -> Result<i64, GgufError> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn string(&mut self) -> Result<Vec<u8>, GgufError> {
        let len = self.u64()?;
        // GGUF_MAX_STRING_LENGTH = 1 GiB (gguf_reader.py:36); bound anyway.
        if len > 1 << 30 {
            return Err(GgufError::KvCountOverflow {
                path: self.path.clone(),
                n: len,
                bound: 1 << 30,
            });
        }
        let mut b = vec![0u8; len as usize];
        self.fill(&mut b)?;
        Ok(b)
    }
}

/// Read one KV value (recursive for arrays).
fn read_value(r: &mut Reader<'_>, ty: u32, key: &str) -> Result<KvValue, GgufError> {
    match ty {
        0 => Ok(KvValue::U8(r.u8()?)),
        1 => Ok(KvValue::I8(r.i8()?)),
        2 => Ok(KvValue::U16(r.u16()?)),
        3 => Ok(KvValue::I16(r.i16()?)),
        4 => Ok(KvValue::U32(r.u32()?)),
        5 => Ok(KvValue::I32(r.i32()?)),
        6 => Ok(KvValue::F32(r.f32()?)),
        7 => Ok(KvValue::Bool(r.u8()? != 0)),
        8 => Ok(KvValue::Str(r.string()?)),
        9 => {
            let elem_ty = r.u32()?;
            let count = r.u64()?;
            if count > 1 << 30 {
                return Err(GgufError::KvCountOverflow {
                    path: r.path.clone(),
                    n: count,
                    bound: 1 << 30,
                });
            }
            let mut elems = Vec::with_capacity(count as usize);
            for _ in 0..count {
                elems.push(read_value(r, elem_ty, key)?);
            }
            Ok(KvValue::Arr(Box::new(KvValue::U32(elem_ty)), elems))
        }
        10 => Ok(KvValue::U64(r.u64()?)),
        11 => Ok(KvValue::I64(r.i64()?)),
        12 => Ok(KvValue::F64(r.f64()?)),
        other => Err(GgufError::BadType(other, key.to_string())),
    }
}

/// Parse the header + KV section of a GGUF shard (tensor infos skipped; the
/// file position after this call is at the first tensor info, NOT the data).
pub fn read_meta(path: &Path) -> Result<GgufMeta, GgufError> {
    let path_s = path.display().to_string();
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(0))?;
    let mut r = Reader {
        f,
        path: path_s.clone(),
        pos: 0,
        _marker: std::marker::PhantomData,
    };
    let magic = r.u32()?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::BadMagic {
            path: path_s,
            magic,
        });
    }
    let version = r.u32()?;
    if version != 2 && version != 3 {
        return Err(GgufError::BadVersion(version));
    }
    let (n_tensors, n_kv) = if version == 3 {
        (r.u64()?, r.u64()?)
    } else {
        (r.u32()? as u64, r.u32()? as u64)
    };
    // Sane bound: the real model has 96 KVs in shard 1; 1M is generous.
    if n_kv > 1_000_000 {
        return Err(GgufError::KvCountOverflow {
            path: path_s,
            n: n_kv,
            bound: 1_000_000,
        });
    }
    let mut kv = BTreeMap::new();
    for _ in 0..n_kv {
        let key_bytes = r.string()?;
        let key = String::from_utf8_lossy(&key_bytes).into_owned();
        let ty = r.u32()?;
        let val = read_value(&mut r, ty, &key)?;
        kv.insert(key, val);
    }
    Ok(GgufMeta {
        version,
        n_tensors,
        kv,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- synthetic GGUF v3 writer (mirrors beast-check gguf_manifest tests) ----

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_synth(path: &Path) {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // n_tensors
        out.extend_from_slice(&12u64.to_le_bytes()); // n_kv
                                                     // u32 scalar
        put_str(&mut out, "test.u32");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&42u32.to_le_bytes());
        // bool
        put_str(&mut out, "test.bool");
        out.extend_from_slice(&7u32.to_le_bytes());
        out.push(1);
        // string
        put_str(&mut out, "test.str");
        out.extend_from_slice(&8u32.to_le_bytes());
        put_str(&mut out, "hello");
        // f32 array
        put_str(&mut out, "test.f32arr");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&6u32.to_le_bytes()); // elem FLOAT32
        out.extend_from_slice(&3u64.to_le_bytes());
        for v in [1.5f32, -2.25, 0.0] {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        // string array
        put_str(&mut out, "test.strarr");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes()); // elem STRING
        out.extend_from_slice(&2u64.to_le_bytes());
        put_str(&mut out, "alpha");
        put_str(&mut out, "beta");
        // every remaining scalar type (regression: UINT16 must read 2 bytes,
        // not 4 — a live-shard misalignment bug caught 2026-12-20)
        for (key, ty, bytes) in [
            ("test.u8", 0u32, vec![0xABu8]),
            ("test.i8", 1, vec![0xFDu8]),
            ("test.u16", 2, vec![0x34u8, 0x12]),
            ("test.i16", 3, vec![0xFEu8, 0xFF]),
            (
                "test.u64",
                10,
                0x0102_0304_0506_0708u64.to_le_bytes().to_vec(),
            ),
            ("test.i64", 11, (-7i64).to_le_bytes().to_vec()),
            ("test.f64", 12, 1.5f64.to_bits().to_le_bytes().to_vec()),
        ] {
            put_str(&mut out, key);
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&bytes);
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn roundtrip_synthetic_v3() {
        let dir = std::env::temp_dir().join("beast-native-gguf-test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("synth.gguf");
        write_synth(&p);
        let m = read_meta(&p).unwrap();
        assert_eq!(m.version, 3);
        assert_eq!(m.n_tensors, 0);
        assert_eq!(m.kv.len(), 12);
        assert_eq!(m.require_u32("test.u32").unwrap(), 42);
        assert!(m.require_bool("test.bool").unwrap());
        assert_eq!(m.require_str("test.str").unwrap(), "hello");
        let arr = m.require_arr("test.f32arr").unwrap();
        assert_eq!(arr.len(), 3);
        assert!((arr[0].as_f64().unwrap() - 1.5).abs() < 1e-6);
        let sa = m.require_str_arr("test.strarr").unwrap();
        assert_eq!(sa, vec!["alpha".to_string(), "beta".to_string()]);
        // scalar-type coverage (UINT16 = 2-byte read regression guard)
        assert_eq!(m.get("test.u8").unwrap().as_u32(), Some(0xAB));
        assert_eq!(m.get("test.i8").unwrap().as_i64(), Some(-3));
        assert_eq!(m.get("test.u16").unwrap().as_u32(), Some(0x1234));
        assert_eq!(m.get("test.i16").unwrap().as_i64(), Some(-2));
        assert_eq!(
            m.get("test.u64").unwrap().as_u64(),
            Some(0x0102_0304_0506_0708)
        );
        assert_eq!(m.get("test.i64").unwrap().as_i64(), Some(-7));
        assert!((m.get("test.f64").unwrap().as_f64().unwrap() - 1.5).abs() < 1e-12);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bad_magic_rejected() {
        let dir = std::env::temp_dir().join("beast-native-gguf-test2");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("bad.gguf");
        std::fs::write(&p, b"XXXX").unwrap();
        assert!(matches!(read_meta(&p), Err(GgufError::BadMagic { .. })));
        std::fs::remove_dir_all(&dir).ok();
    }
}
