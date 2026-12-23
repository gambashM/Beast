//! Beast M3 (increment 4): GGUF tensor-manifest builder.
//!
//! `beast-check manifest` reads a GGUF file or a directory of `*.gguf` shards
//! and emits two sidecars:
//!
//!   * `<prefix>.beast-manifest.json` — version, shard list, tensor count,
//!     total tensor bytes, and per-tensor `{name, shard, offset, nbytes, sha256}`.
//!   * `<prefix>.beast-manifest.tsv`  — the exact format consumed by
//!     `beast_manifest()` in `ggml-rpc.cpp`: one `<sha256_hex>\t<nbytes>\t<name>`
//!     line per tensor, `\n` endings, no header, 64-char lowercase hex.
//!
//! The GGUF v2/v3 header is parsed directly here (no C++ dependency): magic
//! check, metadata KV pairs skipped cleanly (capturing `general.alignment`),
//! tensor infos read, then the alignment-padded data offset. Per-tensor
//! `nbytes = type_size * (ne0 / blck_size) * ne1 * ne2 * ne3` is derived from
//! the ggml type table extracted from the built `ggml-base.dll` (see
//! [`crate::gguf_type_table`]). Tensor bytes are streamed in fixed chunks into
//! a SHA-256 hasher so memory stays constant (~4 MiB) regardless of model size.
//!
//! Layout facts are taken from the authoritative reference parser
//! (`ggml/src/gguf.cpp`, identical at upstream `77d428cd1`):
//!   * header: `"GGUF"` magic, `version:u32`, `n_tensors:u64`, `n_kv:u64`;
//!   * each tensor info stores an explicit `offset:u64` (relative to the start
//!     of the data section, a multiple of the alignment);
//!   * `data_offset = GGML_PAD(pos_after_tensor_infos, alignment)`;
//!   * a tensor's file offset is `data_offset + offset`;
//!   * the stored offsets must equal the running sum of `GGML_PAD(nbytes, align)`
//!     — we recompute and cross-check them (fail closed on any mismatch).

use std::cmp::min;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::gguf_type_table::GGML_TYPE_TABLE;

/// GGUF file magic (ASCII "GGUF").
const GGUF_MAGIC: &[u8; 4] = b"GGUF";
/// Default data-section alignment when `general.alignment` is absent.
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
/// Sanity bound on a single GGUF string length (16 MiB) — guards against a
/// corrupt length field causing a huge allocation.
const MAX_STRING_LEN: u64 = 16 * 1024 * 1024;
/// Chunk size for streaming tensor bytes into the hasher (4 MiB).
const HASH_CHUNK: usize = 4 * 1024 * 1024;
/// Manifest format version emitted in the `.json` sidecar.
pub const MANIFEST_VERSION: u32 = 1;

/// One tensor entry in the manifest.
#[derive(Debug, Clone, serde::Serialize)]
pub struct TensorEntry {
    /// Tensor name (must match `gguf_get_tensor_name` / the client's `tensor->name`).
    pub name: String,
    /// Shard file name (base name) that contains this tensor.
    pub shard: String,
    /// Absolute byte offset of the tensor data within that shard file
    /// (`data_offset + tensor_offset`).
    pub offset: u64,
    /// Tensor size in bytes (from ggml type + dims).
    pub nbytes: u64,
    /// SHA-256 of the tensor bytes, 64-char lowercase hex.
    pub sha256: String,
}

/// The full manifest (serialized to `.beast-manifest.json`).
#[derive(Debug, Clone, serde::Serialize)]
pub struct Manifest {
    /// Manifest format version.
    pub version: u32,
    /// Source GGUF version (2 or 3).
    pub gguf_version: u32,
    /// Data-section alignment (from `general.alignment`, or 32).
    pub alignment: u64,
    /// Shard file names, deterministically sorted.
    pub shards: Vec<String>,
    /// Total number of tensors across all shards.
    pub tensor_count: usize,
    /// Sum of all tensor `nbytes`.
    pub total_tensor_bytes: u64,
    /// Per-tensor entries, sorted by name.
    pub tensors: Vec<TensorEntry>,
}

/// Result of a successful `build`: the manifest plus the sidecar paths written.
#[derive(Debug)]
pub struct BuildOutput {
    pub manifest: Manifest,
    pub json_path: PathBuf,
    pub tsv_path: PathBuf,
}

// ---------------------------------------------------------------------------
// Little-endian reader with position tracking
// ---------------------------------------------------------------------------

struct LeReader<R: Read> {
    inner: R,
    pos: u64,
}

impl<R: Read> LeReader<R> {
    fn new(inner: R) -> Self {
        Self { inner, pos: 0 }
    }

    fn pos(&self) -> u64 {
        self.pos
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact(buf)?;
        self.pos += buf.len() as u64;
        Ok(())
    }

    fn u32(&mut self) -> io::Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn i32(&mut self) -> io::Result<i32> {
        Ok(self.u32()? as i32)
    }

    fn u64(&mut self) -> io::Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn string(&mut self) -> io::Result<String> {
        let len = self.u64()?;
        if len > MAX_STRING_LEN {
            return Err(invalid_data(format!(
                "GGUF string length {len} exceeds {MAX_STRING_LEN} (corrupt?)"
            )));
        }
        let mut buf = vec![0u8; len as usize];
        self.read_exact(&mut buf)?;
        String::from_utf8(buf).map_err(|e| invalid_data(format!("GGUF string not UTF-8: {e}")))
    }

    /// Skip `n` bytes using a small stack buffer (no large allocation).
    fn skip_bytes(&mut self, mut n: u64) -> io::Result<()> {
        let mut buf = [0u8; 8192];
        while n > 0 {
            let want = min(n as usize, buf.len());
            self.read_exact(&mut buf[..want])?;
            n -= want as u64;
        }
        Ok(())
    }

    /// Skip one scalar KV value of the given GGUF type.
    fn skip_scalar(&mut self, ty: i32) -> io::Result<()> {
        match ty {
            0 | 1 | 7 => self.skip_bytes(1), // u8, i8, bool
            2..=3 => self.skip_bytes(2),     // u16, i16
            4..=6 => self.skip_bytes(4),     // u32, i32, f32
            10..=12 => self.skip_bytes(8),   // u64, i64, f64
            8 => {
                // string
                let len = self.u64()?;
                if len > MAX_STRING_LEN {
                    return Err(invalid_data(format!(
                        "GGUF string length {len} exceeds {MAX_STRING_LEN} (corrupt?)"
                    )));
                }
                self.skip_bytes(len)
            }
            other => Err(invalid_data(format!(
                "invalid GGUF value type {other} while skipping KV"
            ))),
        }
    }

    /// Skip an array KV value: `n` elements of `elem_type`.
    fn skip_array(&mut self, elem_type: i32, n: u64) -> io::Result<()> {
        // Scalar element types: skip the whole block in one go.
        let elem_size = match elem_type {
            0 | 1 | 7 => Some(1u64),
            2..=3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        };
        if let Some(sz) = elem_size {
            let total = n
                .checked_mul(sz)
                .ok_or_else(|| invalid_data(format!("GGUF array size overflow ({n} * {sz})")))?;
            return self.skip_bytes(total);
        }
        // String (or nested-array, which GGUF does not allow) elements.
        if elem_type == 8 {
            for _ in 0..n {
                let len = self.u64()?;
                if len > MAX_STRING_LEN {
                    return Err(invalid_data(format!(
                        "GGUF string length {len} exceeds {MAX_STRING_LEN} (corrupt?)"
                    )));
                }
                self.skip_bytes(len)?;
            }
            Ok(())
        } else {
            Err(invalid_data(format!(
                "invalid GGUF array element type {elem_type}"
            )))
        }
    }
}

fn invalid_data(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn pad(x: u64, a: u64) -> u64 {
    debug_assert!(a.is_power_of_two());
    x.div_ceil(a) * a
}

/// Tensor byte size from ggml type + dims:
/// `type_size * (ne0 / blck_size) * ne1 * ne2 * ne3` (ne0 must be a multiple of
/// blck_size). Returns 0 if any dim is 0 (matching `ggml_nbytes`).
fn tensor_nbytes(type_idx: i32, ne: &[u64; 4]) -> io::Result<u64> {
    if type_idx < 0 || type_idx as usize >= GGML_TYPE_TABLE.len() {
        return Err(invalid_data(format!(
            "ggml type {type_idx} out of range [0, {})",
            GGML_TYPE_TABLE.len()
        )));
    }
    let (blck, type_size) = GGML_TYPE_TABLE[type_idx as usize];
    if blck == 0 {
        return Err(invalid_data(format!(
            "ggml type {type_idx} is removed/invalid (blck_size 0)"
        )));
    }
    // A zero dim => zero-element tensor => 0 bytes (ggml_nbytes returns 0).
    if ne.contains(&0) {
        return Ok(0);
    }
    let blck = blck as u64;
    let type_size = type_size as u64;
    if !ne[0].is_multiple_of(blck) {
        return Err(invalid_data(format!(
            "tensor row size {} not a multiple of block size {blck} (ggml type {type_idx})",
            ne[0]
        )));
    }
    let rows = ne[0] / blck;
    type_size
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(ne[1]))
        .and_then(|v| v.checked_mul(ne[2]))
        .and_then(|v| v.checked_mul(ne[3]))
        .ok_or_else(|| {
            invalid_data(format!(
                "tensor nbytes overflow for type {type_idx} dims {ne:?}"
            ))
        })
}

/// Parsed tensor info for one shard (before hashing).
struct ParsedTensor {
    name: String,
    /// Offset relative to the start of the data section (as stored in the file).
    stored_offset: u64,
    nbytes: u64,
}

struct ParsedShard {
    gguf_version: u32,
    alignment: u64,
    /// Absolute file offset where the data section begins.
    data_offset: u64,
    tensors: Vec<ParsedTensor>,
}

/// Parse a GGUF file's header, metadata (skipping KV values, capturing
/// `general.alignment`) and tensor infos. Does NOT read tensor data.
fn parse_shard_metadata(path: &Path) -> io::Result<ParsedShard> {
    let file = File::open(path)
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    let mut r = LeReader::new(BufReader::new(file));

    // magic
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(invalid_data(format!(
            "{}: bad GGUF magic {magic:02x?} (expected 47 47 55 46)",
            path.display()
        )));
    }

    // header
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(invalid_data(format!(
            "{}: unsupported GGUF version {version} (expected 2 or 3)",
            path.display()
        )));
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;

    // metadata KV pairs (skip values; capture general.alignment)
    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    for _ in 0..n_kv {
        let key = r.string()?;
        let ty = r.i32()?;
        if ty == 9 {
            // array
            if key == "general.alignment" {
                return Err(invalid_data(format!(
                    "{}: general.alignment must be a scalar u32, not an array",
                    path.display()
                )));
            }
            let elem = r.i32()?;
            let n = r.u64()?;
            r.skip_array(elem, n)?;
        } else if key == "general.alignment" {
            if ty != 4 {
                return Err(invalid_data(format!(
                    "{}: general.alignment must be type u32 (got {ty})",
                    path.display()
                )));
            }
            alignment = r.u32()? as u64;
        } else {
            r.skip_scalar(ty)?;
        }
    }
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(invalid_data(format!(
            "{}: alignment {alignment} is not a power of two",
            path.display()
        )));
    }

    // tensor infos
    let mut tensors = Vec::with_capacity(min(n_tensors, 1_000_000) as usize);
    for i in 0..n_tensors {
        let name = r
            .string()
            .map_err(|e| invalid_data(format!("{}: tensor {i} name: {e}", path.display())))?;
        let n_dims = r.u32()?;
        if n_dims > 4 {
            return Err(invalid_data(format!(
                "{}: tensor '{name}' has n_dims {n_dims} > 4",
                path.display()
            )));
        }
        let mut ne = [1u64; 4];
        for slot in ne.iter_mut().take(n_dims as usize) {
            *slot = r.u64()?;
        }
        let type_idx = r.i32()?;
        let stored_offset = r.u64()?;
        let nbytes = tensor_nbytes(type_idx, &ne)
            .map_err(|e| invalid_data(format!("{}: tensor '{name}': {e}", path.display())))?;
        tensors.push(ParsedTensor {
            name,
            stored_offset,
            nbytes,
        });
    }

    // data section starts at the alignment-padded position after tensor infos
    let data_offset = pad(r.pos(), alignment);

    // Cross-check stored offsets against the recomputed cumulative padded sizes
    // (offset[i+1] = offset[i] + pad(nbytes[i], alignment), offset[0] = 0). The
    // runtime requires these to match exactly; a mismatch means our nbytes or
    // alignment computation diverges from the file — fail closed.
    let mut acc = 0u64;
    for (i, t) in tensors.iter().enumerate() {
        if t.stored_offset != acc {
            return Err(invalid_data(format!(
                "{}: tensor {i} ('{}') stored offset {} != expected {acc} \
                 (nbytes/alignment mismatch)",
                path.display(),
                t.name,
                t.stored_offset
            )));
        }
        let padded = pad(t.nbytes, alignment);
        acc = acc.checked_add(padded).ok_or_else(|| {
            invalid_data(format!("{}: data section size overflow", path.display()))
        })?;
    }

    Ok(ParsedShard {
        gguf_version: version,
        alignment,
        data_offset,
        tensors,
    })
}

/// Stream the `nbytes` bytes of a tensor at `offset` into a SHA-256 hasher,
/// returning 64-char lowercase hex. Uses a caller-provided scratch buffer so
/// memory stays constant across many tensors.
fn hash_tensor_range(
    file: &mut File,
    offset: u64,
    nbytes: u64,
    scratch: &mut Vec<u8>,
) -> io::Result<String> {
    file.seek(SeekFrom::Start(offset))?;
    let mut hasher = Sha256::new();
    let mut remaining = nbytes;
    while remaining > 0 {
        let want = min(HASH_CHUNK as u64, remaining) as usize;
        if scratch.len() < want {
            scratch.resize(want, 0);
        }
        let n = file.read(&mut scratch[..want])?;
        if n == 0 {
            return Err(invalid_data(format!(
                "unexpected EOF reading {remaining} tensor bytes at offset {offset}"
            )));
        }
        hasher.update(&scratch[..n]);
        remaining -= n as u64;
    }
    Ok(hex_encode(hasher.finalize()))
}

fn hex_encode(bytes: impl AsRef<[u8]>) -> String {
    let mut s = String::with_capacity(bytes.as_ref().len() * 2);
    for b in bytes.as_ref() {
        s.push(char::from_digit((b >> 4) as u32, 16).unwrap());
        s.push(char::from_digit((b & 0xf) as u32, 16).unwrap());
    }
    // char::from_digit gives lowercase hex digits
    s
}

/// Discover shard files: a single GGUF file, or every `*.gguf` in a directory
/// (deterministically sorted by file name).
fn discover_shards(model: &Path) -> io::Result<Vec<PathBuf>> {
    if model.is_file() {
        return Ok(vec![model.to_path_buf()]);
    }
    if model.is_dir() {
        let mut shards: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(model)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", model.display())))?
        {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() {
                if let Some(ext) = path.extension() {
                    if ext.eq_ignore_ascii_case("gguf") {
                        shards.push(path);
                    }
                }
            }
        }
        if shards.is_empty() {
            return Err(invalid_data(format!(
                "no *.gguf shards found in directory {}",
                model.display()
            )));
        }
        shards.sort();
        return Ok(shards);
    }
    Err(invalid_data(format!(
        "model path is neither a file nor a directory: {}",
        model.display()
    )))
}

/// Parse + hash every shard, assembling the full manifest.
fn build_manifest(model: &Path) -> io::Result<Manifest> {
    let shards = discover_shards(model)?;
    let mut tensors: Vec<TensorEntry> = Vec::new();
    let mut shard_names: Vec<String> = Vec::with_capacity(shards.len());
    let mut gguf_version = 0u32;
    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    let mut total_bytes = 0u64;

    for shard_path in &shards {
        let shard_name = shard_path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| shard_path.display().to_string());
        shard_names.push(shard_name.clone());

        let parsed = parse_shard_metadata(shard_path)?;
        if gguf_version == 0 {
            gguf_version = parsed.gguf_version;
            alignment = parsed.alignment;
        } else if parsed.gguf_version != gguf_version || parsed.alignment != alignment {
            return Err(invalid_data(format!(
                "shard {shard_name} has mismatched gguf_version/alignment vs earlier shards"
            )));
        }

        // Re-open for random-access hashing (parsing used a separate handle).
        let mut file = File::open(shard_path)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", shard_path.display())))?;
        let mut scratch = Vec::new(); // grows to at most HASH_CHUNK, reused across tensors

        for t in &parsed.tensors {
            let file_offset = parsed
                .data_offset
                .checked_add(t.stored_offset)
                .ok_or_else(|| {
                    invalid_data(format!("{shard_name}: tensor '{}' offset overflow", t.name))
                })?;
            let sha256 = hash_tensor_range(&mut file, file_offset, t.nbytes, &mut scratch)?;
            total_bytes = total_bytes
                .checked_add(t.nbytes)
                .ok_or_else(|| invalid_data("total tensor bytes overflow".into()))?;
            tensors.push(TensorEntry {
                name: t.name.clone(),
                shard: shard_name.clone(),
                offset: file_offset,
                nbytes: t.nbytes,
                sha256,
            });
        }
    }

    // Deterministic order: sort tensors by name (names are unique across shards).
    tensors.sort_by(|a, b| a.name.cmp(&b.name));

    Ok(Manifest {
        version: MANIFEST_VERSION,
        gguf_version,
        alignment,
        shards: shard_names,
        tensor_count: tensors.len(),
        total_tensor_bytes: total_bytes,
        tensors,
    })
}

/// Resolve the two sidecar output paths from the model path + overrides.
fn resolve_sidecar_paths(
    model: &Path,
    out_dir: Option<&Path>,
    out_prefix: Option<&Path>,
) -> (PathBuf, PathBuf) {
    if let Some(p) = out_prefix {
        let base = p.to_string_lossy().into_owned();
        return (
            PathBuf::from(format!("{base}.beast-manifest.json")),
            PathBuf::from(format!("{base}.beast-manifest.tsv")),
        );
    }
    // Base name: file stem for a file model, directory name for a directory.
    let (base_dir, base_name) = if model.is_dir() {
        let name = model
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model".to_string());
        (model.to_path_buf(), name)
    } else {
        let stem = model
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model".to_string());
        let parent = model
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("."));
        (parent, stem)
    };
    let dir = out_dir.map(|d| d.to_path_buf()).unwrap_or(base_dir);
    (
        dir.join(format!("{base_name}.beast-manifest.json")),
        dir.join(format!("{base_name}.beast-manifest.tsv")),
    )
}

/// One tensor from a header-only shard scan (M4 placement planner input).
#[derive(Debug, Clone, serde::Serialize)]
pub struct HeaderTensor {
    pub name: String,
    /// Shard file name (base name) containing this tensor.
    pub shard: String,
    /// Tensor size in bytes (ggml type + dims).
    pub nbytes: u64,
    /// Absolute byte offset of the tensor data within the shard file
    /// (`data_offset + stored_offset`). Added 2026-12-20 so the beast-native
    /// loader validation can verify table offsets against the live header —
    /// a generator bug had made every offset high by a per-shard constant and
    /// name+nbytes alone did not catch it.
    pub offset: u64,
}

/// Header-only scan for the M4 placement planner: every tensor's
/// {name, shard, nbytes} across a model (single GGUF file or a directory of
/// shards). Reads ONLY the header/metadata/tensor-info regions (a few MB even
/// for ~280 GB models) - never the tensor data section, never hashes.
pub fn scan_headers(model: &Path) -> io::Result<Vec<HeaderTensor>> {
    let shards = discover_shards(model)?;
    let mut out = Vec::new();
    for shard_path in &shards {
        let shard_name = shard_path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| shard_path.display().to_string());
        let parsed = parse_shard_metadata(shard_path)?;
        for t in &parsed.tensors {
            out.push(HeaderTensor {
                name: t.name.clone(),
                shard: shard_name.clone(),
                nbytes: t.nbytes,
                offset: parsed.data_offset + t.stored_offset,
            });
        }
    }
    Ok(out)
}

/// Top-level entry: build the manifest for `model` and write both sidecars.
pub fn build(
    model: &Path,
    out_dir: Option<&Path>,
    out_prefix: Option<&Path>,
) -> io::Result<BuildOutput> {
    let manifest = build_manifest(model)?;
    let (json_path, tsv_path) = resolve_sidecar_paths(model, out_dir, out_prefix);

    if let Some(parent) = json_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    // JSON sidecar (pretty-printed).
    let json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| io::Error::other(format!("json serialize: {e}")))?;
    let mut f = File::create(&json_path)?;
    f.write_all(json.as_bytes())?;
    f.write_all(b"\n")?;

    // TSV sidecar: exact `beast_manifest()` contract —
    // `<sha256_hex>\t<nbytes>\t<name>` per line, `\n` endings, no header.
    let mut tsv = String::new();
    tsv.reserve(manifest.tensors.len() * 96);
    for t in &manifest.tensors {
        tsv.push_str(&t.sha256);
        tsv.push('\t');
        tsv.push_str(&t.nbytes.to_string());
        tsv.push('\t');
        tsv.push_str(&t.name);
        tsv.push('\n');
    }
    let mut f = File::create(&tsv_path)?;
    f.write_all(tsv.as_bytes())?;

    Ok(BuildOutput {
        manifest,
        json_path,
        tsv_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    // ---- synthetic GGUF v3 writer (ground-truth offsets from data.len()) ----

    struct TT {
        name: &'static str,
        type_idx: i32,
        ne: [u64; 4],
        data: Vec<u8>,
    }

    fn write_le_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn write_le_u64(out: &mut Vec<u8>, v: u64) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn write_str(out: &mut Vec<u8>, s: &str) {
        write_le_u64(out, s.len() as u64);
        out.extend_from_slice(s.as_bytes());
    }

    /// Write a valid GGUF v3 file. `nbytes` per tensor is the ground-truth
    /// `data.len()`; offsets are the cumulative `pad(nbytes, alignment)` the
    /// runtime expects. The parser must independently derive the same nbytes
    /// from (type, dims) and cross-check the stored offsets.
    fn write_synthetic_gguf(path: &Path, tensors: &[TT], alignment: u32) {
        let mut out = Vec::new();
        // magic + version + counts
        out.extend_from_slice(GGUF_MAGIC);
        write_le_u32(&mut out, 3);
        write_le_u64(&mut out, tensors.len() as u64);
        // KV count = 2: general.alignment (u32) + general.name (string)
        write_le_u64(&mut out, 2);
        // KV: general.alignment (type 4 = u32)
        write_str(&mut out, "general.alignment");
        write_le_u32(&mut out, 4); // GGUF_TYPE_UINT32
        write_le_u32(&mut out, alignment);
        // KV: general.name (type 8 = string)
        write_str(&mut out, "general.name");
        write_le_u32(&mut out, 8); // GGUF_TYPE_STRING
        write_str(&mut out, "beast-test");
        // tensor infos
        let mut offsets = Vec::with_capacity(tensors.len());
        let mut acc = 0u64;
        for t in tensors {
            offsets.push(acc);
            acc += pad(t.data.len() as u64, alignment as u64);
        }
        for (t, off) in tensors.iter().zip(&offsets) {
            write_str(&mut out, t.name);
            write_le_u32(&mut out, 4); // n_dims = GGML_MAX_DIMS (always all dims)
            for &d in &t.ne {
                write_le_u64(&mut out, d);
            }
            write_le_u32(&mut out, t.type_idx as u32);
            write_le_u64(&mut out, *off);
        }
        // pad to alignment, then data section
        let data_offset = pad(out.len() as u64, alignment as u64);
        while (out.len() as u64) < data_offset {
            out.push(0);
        }
        for t in tensors {
            out.extend_from_slice(&t.data);
            // pad each tensor to alignment
            let padded = pad(t.data.len() as u64, alignment as u64) as usize;
            out.resize(out.len() + (padded - t.data.len()), 0);
        }
        std::fs::write(path, &out).unwrap();
    }

    fn sha256_hex_of(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    fn pattern(nbytes: usize, seed: u8) -> Vec<u8> {
        (0..nbytes).map(|i| seed.wrapping_add(i as u8)).collect()
    }

    #[test]
    fn parses_single_shard_types_offsets_and_hashes() {
        let dir = std::env::temp_dir().join(format!("beast_mf_single_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("model.gguf");

        // F32 (type 0): ne=[4,1,1,1] -> 4*4 = 16 bytes
        // F16 (type 1): ne=[8,1,1,1] -> 2*8 = 16 bytes
        // Q4_0 (type 2): ne=[32,1,1,1] -> 18*(32/32) = 18 bytes
        // Q8_0 (type 8): ne=[64,1,1,1] -> 34*(64/32) = 68 bytes
        // IQ2_XXS (type 16): ne=[256,1,1,1] -> 66*(256/256) = 66 bytes
        let tensors = vec![
            TT {
                name: "t.f32",
                type_idx: 0,
                ne: [4, 1, 1, 1],
                data: pattern(16, 1),
            },
            TT {
                name: "t.f16",
                type_idx: 1,
                ne: [8, 1, 1, 1],
                data: pattern(16, 2),
            },
            TT {
                name: "t.q4_0",
                type_idx: 2,
                ne: [32, 1, 1, 1],
                data: pattern(18, 3),
            },
            TT {
                name: "t.q8_0",
                type_idx: 8,
                ne: [64, 1, 1, 1],
                data: pattern(68, 4),
            },
            TT {
                name: "t.iq2_xxs",
                type_idx: 16,
                ne: [256, 1, 1, 1],
                data: pattern(66, 5),
            },
        ];
        write_synthetic_gguf(&model, &tensors, 32);

        let out = build(&model, None, None).unwrap();
        let m = &out.manifest;

        assert_eq!(m.gguf_version, 3);
        assert_eq!(m.alignment, 32);
        assert_eq!(m.shards, vec!["model.gguf".to_string()]);
        assert_eq!(m.tensor_count, 5);
        // total = 16+16+18+68+66 = 184
        assert_eq!(m.total_tensor_bytes, 184);

        // tensors sorted by name
        let names: Vec<&str> = m.tensors.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["t.f16", "t.f32", "t.iq2_xxs", "t.q4_0", "t.q8_0"]
        );

        let by_name: std::collections::HashMap<&str, &TensorEntry> =
            m.tensors.iter().map(|t| (t.name.as_str(), t)).collect();

        // nbytes derived from type + dims must match ground truth
        assert_eq!(by_name["t.f32"].nbytes, 16);
        assert_eq!(by_name["t.f16"].nbytes, 16);
        assert_eq!(by_name["t.q4_0"].nbytes, 18);
        assert_eq!(by_name["t.q8_0"].nbytes, 68);
        assert_eq!(by_name["t.iq2_xxs"].nbytes, 66);

        // sha256 must match an independent hash of the exact bytes
        for t in &tensors {
            let entry = by_name[t.name];
            assert_eq!(
                entry.sha256,
                sha256_hex_of(&t.data),
                "sha mismatch {}",
                t.name
            );
            assert_eq!(entry.shard, "model.gguf");
        }

        // offsets: data_offset = pad(header_size, 32); file_offset = data_offset + stored
        // verify t.f32 (first in file) is at data_offset, and each subsequent at
        // cumulative padded offsets.
        let f32_entry = by_name["t.f32"];
        let q4_entry = by_name["t.q4_0"];
        // stored offsets: f32@0, f16@pad(16)=32, q4_0@64, q8_0@pad(64+18->96)... verify relative
        // f16 stored offset = 32, q4_0 = 64 (32 + pad(16,32)=32), etc.
        assert_eq!(f32_entry.offset % 32, 0, "data_offset must be 32-aligned");
        assert!(q4_entry.offset > f32_entry.offset);
        // the gap between consecutive tensors reflects per-tensor alignment padding
        assert!(f32_entry.offset + 32 <= q4_entry.offset); // f32(16->pad32) then f16(16->pad32) then q4_0

        // sidecar files exist
        assert!(out.json_path.exists());
        assert!(out.tsv_path.exists());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tsv_format_is_exact() {
        let dir = std::env::temp_dir().join(format!("beast_mf_tsv_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("m.gguf");
        let tensors = vec![
            TT {
                name: "blk.0.attn_q.weight",
                type_idx: 0,
                ne: [4, 1, 1, 1],
                data: pattern(16, 9),
            },
            TT {
                name: "blk.0.attn_k.weight",
                type_idx: 0,
                ne: [4, 1, 1, 1],
                data: pattern(16, 8),
            },
        ];
        write_synthetic_gguf(&model, &tensors, 32);
        let out = build(&model, None, None).unwrap();

        let tsv = std::fs::read_to_string(&out.tsv_path).unwrap();
        // no header, \n endings, lowercase hex, tab-separated
        assert!(!tsv.contains("\r"), "TSV must use \\n endings, not CRLF");
        let lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(lines.len(), 2);
        // sorted by name: attn_k before attn_q
        assert!(lines[0].starts_with("blk.0.attn_k") || lines[0].contains("attn_k"));
        for line in &lines {
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 3, "each line is sha256\\tnbytes\\tname");
            assert_eq!(cols[0].len(), 64, "sha256 must be 64 hex chars");
            assert!(
                cols[0]
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "sha256 must be lowercase hex"
            );
            assert!(cols[1].parse::<u64>().is_ok());
        }
        // exact content check for attn_k (pattern(16,8))
        let expected_k = sha256_hex_of(&pattern(16, 8));
        assert!(tsv.contains(&format!("{expected_k}\t16\tblk.0.attn_k.weight")));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn multi_shard_aggregates_and_sorts() {
        let dir = std::env::temp_dir().join(format!("beast_mf_multi_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // two shards, written out of order to exercise deterministic sorting
        let s1 = dir.join("model-00002-of-00002.gguf");
        let s0 = dir.join("model-00001-of-00002.gguf");
        write_synthetic_gguf(
            &s0,
            &[TT {
                name: "toks.weight",
                type_idx: 0,
                ne: [4, 1, 1, 1],
                data: pattern(16, 1),
            }],
            32,
        );
        write_synthetic_gguf(
            &s1,
            &[TT {
                name: "head.weight",
                type_idx: 1,
                ne: [8, 1, 1, 1],
                data: pattern(16, 2),
            }],
            32,
        );

        let out = build(&dir, None, None).unwrap();
        let m = &out.manifest;
        // shards deterministically sorted by file name
        assert_eq!(
            m.shards,
            vec![
                "model-00001-of-00002.gguf".to_string(),
                "model-00002-of-00002.gguf".to_string()
            ]
        );
        assert_eq!(m.tensor_count, 2);
        assert_eq!(m.total_tensor_bytes, 32);
        // tensors sorted by name across shards
        let names: Vec<&str> = m.tensors.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, vec!["head.weight", "toks.weight"]);
        // each tensor carries its own shard name
        let head = m.tensors.iter().find(|t| t.name == "head.weight").unwrap();
        assert_eq!(head.shard, "model-00002-of-00002.gguf");
        let toks = m.tensors.iter().find(|t| t.name == "toks.weight").unwrap();
        assert_eq!(toks.shard, "model-00001-of-00002.gguf");
        // hashes correct per shard
        assert_eq!(head.sha256, sha256_hex_of(&pattern(16, 2)));
        assert_eq!(toks.sha256, sha256_hex_of(&pattern(16, 1)));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn custom_alignment_is_respected() {
        let dir = std::env::temp_dir().join(format!("beast_mf_align_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("a.gguf");
        // alignment 64: a 16-byte tensor pads to 64, so the next tensor's stored
        // offset is 64. data_offset must be 64-aligned.
        write_synthetic_gguf(
            &model,
            &[
                TT {
                    name: "a",
                    type_idx: 0,
                    ne: [4, 1, 1, 1],
                    data: pattern(16, 1),
                },
                TT {
                    name: "b",
                    type_idx: 0,
                    ne: [4, 1, 1, 1],
                    data: pattern(16, 2),
                },
            ],
            64,
        );
        let out = build(&model, None, None).unwrap();
        let m = &out.manifest;
        assert_eq!(m.alignment, 64);
        let a = m.tensors.iter().find(|t| t.name == "a").unwrap();
        let b = m.tensors.iter().find(|t| t.name == "b").unwrap();
        assert_eq!(a.offset % 64, 0, "data_offset 64-aligned");
        assert_eq!(b.offset - a.offset, 64, "16-byte tensor padded to 64");
        // hashes still correct (proves data_offset/alignment math is right)
        assert_eq!(a.sha256, sha256_hex_of(&pattern(16, 1)));
        assert_eq!(b.sha256, sha256_hex_of(&pattern(16, 2)));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_bad_magic() {
        let dir = std::env::temp_dir().join(format!("beast_mf_bad_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("bad.gguf");
        std::fs::write(&model, b"NOTGUF").unwrap();
        let err = build(&model, None, None).unwrap_err();
        assert!(err.to_string().contains("magic"), "got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn out_prefix_and_out_dir_place_sidecars() {
        let dir = std::env::temp_dir().join(format!("beast_mf_out_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("m.gguf");
        write_synthetic_gguf(
            &model,
            &[TT {
                name: "x",
                type_idx: 0,
                ne: [4, 1, 1, 1],
                data: pattern(16, 1),
            }],
            32,
        );

        // --out-prefix
        let prefix = dir.join("custom/prefix");
        let out = build(&model, None, Some(&prefix)).unwrap();
        assert_eq!(
            out.json_path,
            PathBuf::from(format!("{}.beast-manifest.json", prefix.display()))
        );
        assert_eq!(
            out.tsv_path,
            PathBuf::from(format!("{}.beast-manifest.tsv", prefix.display()))
        );
        assert!(out.json_path.exists());
        assert!(out.tsv_path.exists());

        // --out-dir
        let out_dir = dir.join("outdir");
        let out2 = build(&model, Some(&out_dir), None).unwrap();
        assert_eq!(out2.json_path, out_dir.join("m.beast-manifest.json"));
        assert_eq!(out2.tsv_path, out_dir.join("m.beast-manifest.tsv"));
        assert!(out2.json_path.exists());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn nbytes_formula_matches_ggml() {
        // direct unit checks of the type+dims -> nbytes formula
        assert_eq!(tensor_nbytes(0, &[4, 1, 1, 1]).unwrap(), 16); // F32
        assert_eq!(tensor_nbytes(1, &[8, 1, 1, 1]).unwrap(), 16); // F16
        assert_eq!(tensor_nbytes(2, &[32, 1, 1, 1]).unwrap(), 18); // Q4_0
        assert_eq!(tensor_nbytes(8, &[64, 1, 1, 1]).unwrap(), 68); // Q8_0
        assert_eq!(tensor_nbytes(16, &[256, 1, 1, 1]).unwrap(), 66); // IQ2_XXS
                                                                     // 2D tensor: F32 [4,3] -> 4*4*3 = 48
        assert_eq!(tensor_nbytes(0, &[4, 3, 1, 1]).unwrap(), 48);
        // 3D: Q8_0 [32,2,3] -> 34*(32/32)*2*3 = 204
        assert_eq!(tensor_nbytes(8, &[32, 2, 3, 1]).unwrap(), 204);
        // zero dim -> 0 bytes
        assert_eq!(tensor_nbytes(0, &[0, 1, 1, 1]).unwrap(), 0);
        // row not multiple of block -> error
        assert!(tensor_nbytes(2, &[31, 1, 1, 1]).is_err()); // Q4_0 blck=32, ne0=31
                                                            // removed type -> error
        assert!(tensor_nbytes(4, &[32, 1, 1, 1]).is_err()); // type 4 removed (blck 0)
    }

    #[test]
    fn hex_encode_is_lowercase() {
        assert_eq!(hex_encode([0x0a, 0xff, 0x00]), "0aff00");
    }
}
