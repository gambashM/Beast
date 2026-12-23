//! GGUF model manifest verification (port of Python beast_check/models.py).
//!
//! Manifest v2: shards map name -> int(size) or {size, sha256}. Optional
//! `source` object records provenance (repo, revision, local_path).
//! Verification: exact sizes always; GGUF magic by default; SHA-256 only when
//! requested. Never downloads or repairs.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::Value;

use crate::sha256;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone, Serialize)]
pub struct ShardStatus {
    pub name: String,
    pub expected_bytes: Option<u64>,
    pub actual_bytes: Option<u64>,
    pub present: bool,
    pub magic_ok: Option<bool>,
    pub state: String, // complete | size_mismatch | corrupt_header | checksum_mismatch | missing
    pub downloading: bool,
    pub sha256_ok: Option<bool>,
    pub sha256_actual: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VerifyResult {
    pub manifest: String,
    pub directory: String,
    pub complete: bool,
    pub download_active: bool,
    pub verification_level: String,
    pub source: Value,
    pub notes: Vec<String>,
    pub shards: Vec<ShardStatus>,
}

#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("manifest {path}: {msg}")]
    Invalid { path: String, msg: String },
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

fn shard_size(spec: &Value) -> Result<u64, ManifestError> {
    let n = match spec {
        Value::Number(n) => n.as_u64(),
        Value::Object(map) => map.get("size").and_then(Value::as_u64),
        _ => None,
    };
    n.filter(|&s| s > 0).ok_or_else(|| ManifestError::Invalid {
        path: "<shard>".into(),
        msg: format!("shard spec must be positive int or {{size, sha256?}}: {spec}"),
    })
}

fn shard_sha256(spec: &Value) -> Option<String> {
    match spec {
        Value::Object(map) => {
            let v = map.get("sha256")?.as_str()?;
            if v.len() == 64 {
                Some(v.to_string())
            } else {
                None
            }
        }
        _ => None,
    }
}

pub fn load_manifest(path: &Path) -> Result<Value, ManifestError> {
    let text = std::fs::read_to_string(path)?;
    let data: Value = serde_json::from_str(&text)?;
    for key in ["name", "shards"] {
        if data.get(key).is_none() {
            return Err(ManifestError::Invalid {
                path: path.display().to_string(),
                msg: format!("missing required key '{key}'"),
            });
        }
    }
    let shards = data
        .get("shards")
        .and_then(Value::as_object)
        .cloned()
        .ok_or_else(|| ManifestError::Invalid {
            path: path.display().to_string(),
            msg: "'shards' must be a non-empty object".into(),
        })?;
    if shards.is_empty() {
        return Err(ManifestError::Invalid {
            path: path.display().to_string(),
            msg: "'shards' must be a non-empty object".into(),
        });
    }
    for (name, spec) in &shards {
        shard_size(spec).map_err(|e| ManifestError::Invalid {
            path: path.display().to_string(),
            msg: format!("shard '{name}': {e}"),
        })?;
    }
    Ok(data)
}

fn download_activity(directory: &Path) -> bool {
    walk_artifacts(directory).any(|(_, a)| {
        a.extension()
            .map(|e| e == "lock" || e == "incomplete")
            .unwrap_or(false)
    })
}

fn walk_artifacts(dir: &Path) -> impl Iterator<Item = (PathBuf, PathBuf)> {
    // collect eagerly: simple, directory trees here are small metadata dirs
    // plus huge .gguf files which we only stat, never read.
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        if let Ok(rd) = std::fs::read_dir(&d) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else {
                    out.push((d.clone(), p));
                }
            }
        }
    }
    out.into_iter()
}

fn partial_names(directory: &Path, expected: &BTreeMap<String, Value>) -> Vec<String> {
    let mut partial = Vec::new();
    for (_, artifact) in walk_artifacts(directory) {
        let ext = artifact.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext == "lock" || ext == "incomplete" {
            let stem = artifact.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            for name in expected.keys() {
                if name.starts_with(stem) {
                    partial.push(name.clone());
                }
            }
        }
    }
    partial
}

pub fn verify(
    manifest_path: &Path,
    directory: &Path,
    check_magic: bool,
    checksums: bool,
) -> Result<VerifyResult, ManifestError> {
    let manifest = load_manifest(manifest_path)?;
    let mut result = VerifyResult {
        manifest: manifest_path.display().to_string(),
        directory: directory.display().to_string(),
        complete: false,
        download_active: false,
        verification_level: if check_magic { "size+magic" } else { "size" }.into(),
        source: manifest.get("source").cloned().unwrap_or(Value::Null),
        notes: Vec::new(),
        shards: Vec::new(),
    };

    if !directory.is_dir() {
        result
            .notes
            .push(format!("directory does not exist: {}", directory.display()));
        return Ok(result);
    }

    result.download_active = download_activity(directory);

    let mut expected: BTreeMap<String, Value> = BTreeMap::new();
    for (k, v) in manifest["shards"].as_object().unwrap() {
        expected.insert(k.clone(), v.clone());
    }

    // split-count consistency
    let mut totals = std::collections::BTreeSet::new();
    for name in expected.keys() {
        if let Some(cap) = name.rsplit("-of-").next() {
            if let Some(num) = cap.strip_suffix(".gguf") {
                totals.insert(num.to_string());
            }
        }
    }
    if totals.len() > 1 {
        result.notes.push(format!(
            "manifest declares inconsistent split totals: {totals:?}"
        ));
    }

    let partials = if result.download_active {
        partial_names(directory, &expected)
    } else {
        Vec::new()
    };

    for (name, spec) in &expected {
        let size = shard_size(spec)?;
        let want_sha = shard_sha256(spec);
        let mut st = ShardStatus {
            name: name.clone(),
            expected_bytes: Some(size),
            actual_bytes: None,
            present: false,
            magic_ok: None,
            state: "missing".into(),
            downloading: false,
            sha256_ok: None,
            sha256_actual: None,
        };
        let path = directory.join(name);
        if path.is_file() {
            st.present = true;
            st.actual_bytes = std::fs::metadata(&path).map(|m| m.len()).ok();
            if st.actual_bytes != Some(size) {
                st.state = "size_mismatch".into();
            } else if check_magic {
                use std::io::Read;
                let mut f = std::fs::File::open(&path)?;
                let mut magic = [0u8; 4];
                let n = f.read(&mut magic)?;
                st.magic_ok = Some(n == 4 && &magic == GGUF_MAGIC);
                st.state = if st.magic_ok == Some(true) {
                    "complete".into()
                } else {
                    "corrupt_header".into()
                };
            } else {
                st.state = "complete".into();
            }
            if checksums && st.state == "complete" {
                match want_sha {
                    None => result.notes.push(format!(
                        "{name}: checksums requested but manifest declares no sha256 for this shard"
                    )),
                    Some(want) => {
                        let got = sha256::sha256_file_hex(&path)?;
                        st.sha256_actual = Some(got.clone());
                        st.sha256_ok = Some(got == want);
                        if st.sha256_ok == Some(false) {
                            st.state = "checksum_mismatch".into();
                            result.notes.push(format!("{name}: SHA-256 mismatch"));
                        }
                    }
                }
            }
        } else if result.download_active && partials.iter().any(|p| p == name) {
            st.downloading = true;
        }
        result.shards.push(st);
    }

    if checksums {
        result.verification_level = "size+magic+sha256".into();
    }
    result.complete = result.shards.iter().all(|s| s.state == "complete");
    let missing = result
        .shards
        .iter()
        .filter(|s| s.state == "missing")
        .count();
    if missing > 0 {
        result.notes.push(format!(
            "{missing} shard(s) missing{}",
            if result.download_active {
                " (download activity detected — do not interrupt)"
            } else {
                ""
            }
        ));
    }
    Ok(result)
}

/// Resolve the FIRST shard of a manifest to an absolute path against the
/// VERIFIED model installation directory — the same identity `verify` uses.
///
/// Phase D execution defect: the runner previously joined the shard key onto
/// "." (the current working directory), so the engine received a path the
/// verifier never checked and that broke when invoked from an unrelated cwd.
/// Resolution order for the install directory:
///   1. explicit `model_dir` (CLI/config override), else
///   2. manifest `source.local_path` (the verified installation directory), else
///   3. the manifest's own parent directory.
///
/// Returns Err (caller refuses BEFORE spawning any executable) when the
/// resolved path is not an existing file.
pub fn resolve_first_shard(
    manifest: &Value,
    manifest_path: &Path,
    model_dir: Option<&str>,
) -> Result<PathBuf, ManifestError> {
    let base: PathBuf = match model_dir {
        Some(d) if !d.trim().is_empty() => PathBuf::from(d),
        _ => manifest
            .get("source")
            .and_then(|s| s.get("local_path"))
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                manifest_path
                    .parent()
                    .unwrap_or(Path::new("."))
                    .to_path_buf()
            }),
    };
    let first = manifest
        .get("shards")
        .and_then(Value::as_object)
        .and_then(|o| o.keys().next())
        .cloned()
        .ok_or_else(|| ManifestError::Invalid {
            path: manifest_path.display().to_string(),
            msg: "manifest has no 'shards' entries".into(),
        })?;
    let joined = base.join(&first);
    let abs = std::path::absolute(&joined).map_err(|e| ManifestError::Invalid {
        path: manifest_path.display().to_string(),
        msg: format!("cannot absolutize {}: {e}", joined.display()),
    })?;
    if !abs.is_file() {
        return Err(ManifestError::Invalid {
            path: manifest_path.display().to_string(),
            msg: format!(
                "resolved model shard does not exist: {} (install dir: {})",
                abs.display(),
                base.display()
            ),
        });
    }
    Ok(abs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tmpdir(tag: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("beast-check-models-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn gguf_file(path: &Path, size: u64) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut v = Vec::new();
        v.extend_from_slice(GGUF_MAGIC);
        v.resize(size as usize, 0);
        std::fs::write(path, v).unwrap();
    }

    fn write_manifest(dir: &Path, shards: Value) -> PathBuf {
        let p = dir.join("manifest.json");
        std::fs::write(&p, json!({"name": "fake", "shards": shards}).to_string()).unwrap();
        p
    }

    #[test]
    fn missing_keys_rejected() {
        let d = tmpdir("missing-keys");
        let p = d.join("m.json");
        std::fs::write(&p, r#"{"name": "x"}"#).unwrap();
        assert!(load_manifest(&p).is_err());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn bad_shard_size_rejected() {
        let d = tmpdir("bad-size");
        let p = write_manifest(&d, json!({"a.gguf": -1}));
        assert!(load_manifest(&p).is_err());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn all_complete() {
        let d = tmpdir("all-complete");
        let p = write_manifest(
            &d,
            json!({
                "fake-00001-of-00002.gguf": 64,
                "fake-00002-of-00002.gguf": 128
            }),
        );
        gguf_file(&d.join("fake-00001-of-00002.gguf"), 64);
        gguf_file(&d.join("fake-00002-of-00002.gguf"), 128);
        let res = verify(&p, &d, true, false).unwrap();
        assert!(res.complete);
        assert!(!res.download_active);
        assert_eq!(res.shards[0].state, "complete");
        assert_eq!(res.shards[1].state, "complete");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn missing_shard() {
        let d = tmpdir("missing-shard");
        let p = write_manifest(
            &d,
            json!({
                "fake-00001-of-00002.gguf": 64,
                "fake-00002-of-00002.gguf": 128
            }),
        );
        gguf_file(&d.join("fake-00001-of-00002.gguf"), 64);
        let res = verify(&p, &d, true, false).unwrap();
        assert!(!res.complete);
        assert_eq!(res.shards[1].state, "missing");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn size_mismatch() {
        let d = tmpdir("size-mismatch");
        let p = write_manifest(
            &d,
            json!({
                "fake-00001-of-00002.gguf": 64,
                "fake-00002-of-00002.gguf": 128
            }),
        );
        gguf_file(&d.join("fake-00001-of-00002.gguf"), 64);
        gguf_file(&d.join("fake-00002-of-00002.gguf"), 100);
        let res = verify(&p, &d, true, false).unwrap();
        assert!(!res.complete);
        assert_eq!(res.shards[1].state, "size_mismatch");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn corrupt_header() {
        let d = tmpdir("corrupt");
        let p = write_manifest(
            &d,
            json!({
                "fake-00001-of-00002.gguf": 64,
                "fake-00002-of-00002.gguf": 128
            }),
        );
        std::fs::write(d.join("fake-00001-of-00002.gguf"), vec![b'X'; 64]).unwrap();
        gguf_file(&d.join("fake-00002-of-00002.gguf"), 128);
        let res = verify(&p, &d, true, false).unwrap();
        assert!(!res.complete);
        assert_eq!(res.shards[0].state, "corrupt_header");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn download_activity_detected() {
        let d = tmpdir("download");
        let p = write_manifest(
            &d,
            json!({
                "fake-00001-of-00002.gguf": 64,
                "fake-00002-of-00002.gguf": 128
            }),
        );
        gguf_file(&d.join("fake-00001-of-00002.gguf"), 64);
        std::fs::write(d.join("fake-00002-of-00002.gguf.lock"), b"").unwrap();
        let res = verify(&p, &d, true, false).unwrap();
        assert!(!res.complete);
        assert!(res.download_active);
        assert!(res.shards[1].downloading);
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn missing_directory() {
        let d = tmpdir("missing-dir");
        let p = write_manifest(&d, json!({"a-00001-of-00001.gguf": 64}));
        let res = verify(&p, &d.join("nope"), true, false).unwrap();
        assert!(!res.complete);
        assert!(res.notes.iter().any(|n| n.contains("does not exist")));
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn inconsistent_split_totals() {
        let d = tmpdir("split-totals");
        let p = write_manifest(
            &d,
            json!({
                "a-00001-of-00002.gguf": 64,
                "b-00001-of-00003.gguf": 64
            }),
        );
        let res = verify(&p, &d, true, false).unwrap();
        assert!(res
            .notes
            .iter()
            .any(|n| n.contains("inconsistent split totals")));
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn checksum_pass_and_level() {
        let d = tmpdir("sha-pass");
        gguf_file(&d.join("a-00001-of-00001.gguf"), 64);
        let sha = sha256::sha256_file_hex(&d.join("a-00001-of-00001.gguf")).unwrap();
        let p = write_manifest(
            &d,
            json!({
                "a-00001-of-00001.gguf": {"size": 64, "sha256": sha}
            }),
        );
        let res = verify(&p, &d, true, true).unwrap();
        assert!(res.complete);
        assert_eq!(res.verification_level, "size+magic+sha256");
        assert_eq!(res.shards[0].sha256_ok, Some(true));
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn resolve_first_shard_uses_install_dir_not_cwd() {
        // install dir with spaces + Unicode; shard under a subdirectory
        let d = tmpdir("resolve ok");
        let install = d.join("model ünï install dir");
        std::fs::create_dir_all(install.join("sub")).unwrap();
        let shard = install.join("sub").join("m-00001-of-00006.gguf");
        gguf_file(&shard, 64);
        let man_path = d.join("manifest.json");
        std::fs::write(
            &man_path,
            serde_json::to_string(&json!({
                "source": {"local_path": install.display().to_string()},
                "shards": {"sub/m-00001-of-00006.gguf": 64}
            }))
            .unwrap(),
        )
        .unwrap();
        let man: Value =
            serde_json::from_str(&std::fs::read_to_string(&man_path).unwrap()).unwrap();
        // resolve from an UNRELATED cwd: result must be the install-dir path
        let got = resolve_first_shard(&man, &man_path, None).unwrap();
        assert!(got.is_absolute());
        assert_eq!(got, std::path::absolute(&shard).unwrap());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn resolve_first_shard_missing_is_error() {
        let d = tmpdir("resolve missing");
        let man_path = d.join("manifest.json");
        std::fs::write(
            &man_path,
            serde_json::to_string(&json!({
                "source": {"local_path": d.display().to_string()},
                "shards": {"nope.gguf": 64}
            }))
            .unwrap(),
        )
        .unwrap();
        let man: Value =
            serde_json::from_str(&std::fs::read_to_string(&man_path).unwrap()).unwrap();
        let err = resolve_first_shard(&man, &man_path, None).unwrap_err();
        assert!(err.to_string().contains("does not exist"), "{err}");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn checksum_mismatch() {
        let d = tmpdir("sha-fail");
        gguf_file(&d.join("a-00001-of-00001.gguf"), 64);
        let p = write_manifest(
            &d,
            json!({
                "a-00001-of-00001.gguf": {"size": 64, "sha256": "0".repeat(64)}
            }),
        );
        let res = verify(&p, &d, true, true).unwrap();
        assert!(!res.complete);
        assert_eq!(res.shards[0].state, "checksum_mismatch");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn plain_int_spec_supported() {
        let d = tmpdir("plain-int");
        gguf_file(&d.join("a-00001-of-00001.gguf"), 64);
        let p = write_manifest(&d, json!({"a-00001-of-00001.gguf": 64}));
        let res = verify(&p, &d, true, false).unwrap();
        assert!(res.complete);
        assert_eq!(res.verification_level, "size+magic");
        assert_eq!(res.shards[0].sha256_ok, None);
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn source_recorded() {
        let d = tmpdir("source");
        gguf_file(&d.join("a-00001-of-00001.gguf"), 64);
        let p = d.join("m.json");
        std::fs::write(
            &p,
            json!({
                "name": "x",
                "source": {"repo": "org/repo", "revision": "r".repeat(40)},
                "shards": {"a-00001-of-00001.gguf": 64}
            })
            .to_string(),
        )
        .unwrap();
        let res = verify(&p, &d, true, false).unwrap();
        assert_eq!(res.source["repo"], "org/repo");
        assert_eq!(res.source["revision"], "r".repeat(40));
        std::fs::remove_dir_all(&d).ok();
    }
}
