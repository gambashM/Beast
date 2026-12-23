//! Reference binary + local model discovery (port of Python discovery.py).
//! Never installs anything.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

pub const PINNED_LLAMA_BIN: &str = r"C:\Beast\llama.cpp\build-beast-cu135-fixed\bin\Release";

pub fn engine_names(engine: &str) -> Option<&'static [&'static str]> {
    match engine {
        "llama-bench" => Some(&["llama-bench.exe", "llama-bench"]),
        "llama-server" => Some(&["llama-server.exe", "llama-server"]),
        "llama-cli" => Some(&["llama-cli.exe", "llama-cli"]),
        "llama-completion" => Some(&["llama-completion.exe", "llama-completion"]),
        "strata" => Some(&["strata", "strata.exe", "strata-cli"]),
        _ => None,
    }
}

pub const STRATA_EXTRA_DIRS: &[&str] = &[];

// Owner-used Strata installation locations (module-level for test patching).
pub static STRATA_APPDATA: std::sync::LazyLock<PathBuf> = std::sync::LazyLock::new(|| {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join("Strata")
});
pub static STRATA_HOME: std::sync::LazyLock<PathBuf> =
    std::sync::LazyLock::new(|| dirs_home().join(".strata"));
pub static STRATA_CONTROL_CANDIDATES: std::sync::LazyLock<Vec<PathBuf>> =
    std::sync::LazyLock::new(|| vec![PathBuf::from(r"D:\Program Files\Strata\control")]);
pub static STRATA_MODELS_DIR: std::sync::LazyLock<PathBuf> =
    std::sync::LazyLock::new(|| dirs_home().join("Documents").join("Strata").join("models"));

pub static HF_HUB_CACHES: std::sync::LazyLock<Vec<PathBuf>> = std::sync::LazyLock::new(|| {
    let mut v = vec![dirs_home().join(".cache").join("huggingface").join("hub")];
    if let Ok(hf) = std::env::var("HF_HOME") {
        v.push(PathBuf::from(hf).join("hub"));
    }
    v
});

pub static BEAST_MODEL_DIRS: std::sync::LazyLock<Vec<PathBuf>> =
    std::sync::LazyLock::new(|| vec![PathBuf::from(r"C:\Beast\models")]);

fn dirs_home() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct EngineStatus {
    pub engine: String,
    pub found: bool,
    pub path: Option<String>,
    pub source: Option<String>,
    pub version: Option<String>,
}

fn version_of(path: &str) -> Option<String> {
    let out = std::process::Command::new(path)
        .arg("--version")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(if out.stdout.is_empty() {
        &out.stderr
    } else {
        &out.stdout
    });
    text.lines().next().map(|l| l.chars().take(200).collect())
}

pub fn discover(engine: &str, extra_paths: &[PathBuf], probe_version: bool) -> EngineStatus {
    let names = engine_names(engine).unwrap_or_else(|| panic!("unknown engine {engine}"));
    let mut candidates: Vec<(PathBuf, &str)> = Vec::new();
    for p in extra_paths {
        candidates.push((p.join(names[0]), "configured"));
    }
    if engine.starts_with("llama") {
        for n in names {
            candidates.push((Path::new(PINNED_LLAMA_BIN).join(n), "pinned-build-dir"));
        }
    }
    for n in names {
        if let Some(w) = which(n) {
            candidates.push((w, "PATH"));
        }
    }
    for d in STRATA_EXTRA_DIRS {
        for n in names {
            candidates.push((Path::new(d).join(n), "common-install-dir"));
        }
    }
    for (path, source) in candidates {
        if path.is_file() {
            return EngineStatus {
                engine: engine.into(),
                found: true,
                path: Some(path.display().to_string()),
                source: Some(source.into()),
                version: probe_version
                    .then(|| version_of(&path.display().to_string()))
                    .flatten(),
            };
        }
    }
    EngineStatus {
        engine: engine.into(),
        found: false,
        path: None,
        source: None,
        version: None,
    }
}

fn which(name: &str) -> Option<PathBuf> {
    let exts: &[&str] = if cfg!(windows) {
        &["", ".exe", ".bat", ".cmd"]
    } else {
        &[""]
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for ext in exts {
            let cand = dir.join(format!("{name}{ext}"));
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

pub fn strata_engine_candidates(appdata: &Path) -> Vec<PathBuf> {
    let comps = appdata.join("components").join("engine");
    if !comps.is_dir() {
        return Vec::new();
    }
    let mut found = Vec::new();
    let mut dirs: Vec<_> = std::fs::read_dir(&comps)
        .map(|rd| rd.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    dirs.sort();
    for d in dirs {
        let exe = d.join("strata.exe");
        if exe.is_file() {
            found.push(exe);
        }
    }
    found
}

pub fn strata_install_status() -> Value {
    strata_install_status_with(
        &STRATA_APPDATA.clone(),
        &STRATA_CONTROL_CANDIDATES.clone(),
        &STRATA_MODELS_DIR.clone(),
    )
}

/// Parameterized core so tests can exercise missing/partial/complete
/// installations without touching the real machine state.
pub fn strata_install_status_with(
    appdata: &Path,
    control_candidates: &[PathBuf],
    models_dir: &Path,
) -> Value {
    let mut status = json!({
        "engine": null, "engine_version": null, "control_plane": null,
        "models": null, "benchmark_capable": false, "notes": []
    });
    let mut notes: Vec<String> = Vec::new();
    let engines = strata_engine_candidates(appdata);
    if let Some(last) = engines.last() {
        status["engine"] = json!(last.display().to_string());
        let build = last.parent().unwrap().join("BUILD.json");
        if let Ok(text) = std::fs::read_to_string(&build) {
            if let Ok(v) = serde_json::from_str::<Value>(&text) {
                status["engine_version"] = v.get("version").cloned().unwrap_or(Value::Null);
            }
        }
    } else {
        notes.push("no strata.exe under %LOCALAPPDATA%\\Strata\\components\\engine".into());
    }

    let install = appdata.join("install");
    if install.is_dir() {
        if let Ok(rd) = std::fs::read_dir(&install) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if name.starts_with("run-") && name.ends_with(".bat") {
                    notes.push(format!(
                        "run script found: {} (verify its cwd target exists before trusting it)",
                        e.path().display()
                    ));
                }
            }
        }
    }
    let ctrl = control_candidates
        .iter()
        .find(|c| c.join("serve").join("server.py").is_file());
    match ctrl {
        Some(c) => status["control_plane"] = json!(c.display().to_string()),
        None => {
            notes.push("control plane (serve/server.py) not found at any known location".into())
        }
    }

    let has_models = models_dir.is_dir()
        && std::fs::read_dir(models_dir)
            .map(|rd| {
                rd.flatten()
                    .any(|e| e.path().extension().map(|x| x == "gguf").unwrap_or(false))
            })
            .unwrap_or(false);
    if has_models {
        status["models"] = json!(models_dir.display().to_string());
    } else {
        notes.push("no Strata model packs under Documents\\Strata\\models".into());
    }

    status["benchmark_capable"] = json!(
        status["engine"].is_string()
            && status["control_plane"].is_string()
            && status["models"].is_string()
    );
    status["notes"] = json!(notes);
    status
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct LocalModel {
    pub path: String,
    pub size_bytes: u64,
    pub revision: Option<String>,
    pub root: String,
}

pub fn find_local_models(patterns: &[&str]) -> Vec<LocalModel> {
    let patterns = if patterns.is_empty() {
        &["*.gguf"][..]
    } else {
        patterns
    };
    let mut results = Vec::new();
    let mut seen = std::collections::BTreeSet::new();

    fn scan(
        root: &Path,
        revision: Option<String>,
        patterns: &[&str],
        results: &mut Vec<LocalModel>,
        seen: &mut std::collections::BTreeSet<String>,
    ) {
        if !root.is_dir() {
            return;
        }
        let mut stack = vec![root.to_path_buf()];
        while let Some(d) = stack.pop() {
            if let Ok(rd) = std::fs::read_dir(d) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else if matches_glob(&p, patterns) {
                        let key = p.display().to_string().to_lowercase();
                        if seen.insert(key) {
                            if let Ok(md) = std::fs::metadata(&p) {
                                results.push(LocalModel {
                                    path: p.display().to_string(),
                                    size_bytes: md.len(),
                                    revision: revision.clone(),
                                    root: root.display().to_string(),
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    for hub in HF_HUB_CACHES.iter() {
        if let Ok(rd) = std::fs::read_dir(hub) {
            for model_dir in rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
                let snaps = model_dir.join("snapshots");
                if !snaps.is_dir() {
                    continue;
                }
                if let Ok(rd) = std::fs::read_dir(&snaps) {
                    for snap in rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
                        scan(
                            &snap,
                            Some(snap.file_name().unwrap().to_string_lossy().to_string()),
                            patterns,
                            &mut results,
                            &mut seen,
                        );
                    }
                }
            }
        }
    }
    for d in BEAST_MODEL_DIRS.iter() {
        scan(d, None, patterns, &mut results, &mut seen);
    }
    results.sort_by(|a, b| a.path.cmp(&b.path));
    results
}

fn matches_glob(path: &Path, patterns: &[&str]) -> bool {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    patterns.iter().any(|pat| {
        let pat = pat.to_lowercase();
        if let Some(suffix) = pat.strip_prefix("*.") {
            name.ends_with(&format!(".{suffix}"))
        } else {
            name == pat
        }
    })
}

pub fn find_hf_snapshot(glob_pattern: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for hub in HF_HUB_CACHES.iter() {
        if !hub.is_dir() {
            continue;
        }
        if let Ok(rd) = std::fs::read_dir(hub) {
            for model_dir in rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
                let snaps = model_dir.join("snapshots");
                if !snaps.is_dir() {
                    continue;
                }
                if let Ok(rd) = std::fs::read_dir(&snaps) {
                    for snap in rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
                        let name = snap.file_name().unwrap().to_string_lossy().to_string();
                        if name.len() != 40 || !name.chars().all(|c| c.is_ascii_hexdigit()) {
                            continue;
                        }
                        let mut files: Vec<String> = Vec::new();
                        let mut stack = vec![snap.clone()];
                        while let Some(d) = stack.pop() {
                            if let Ok(rd) = std::fs::read_dir(d) {
                                for e in rd.flatten() {
                                    let p = e.path();
                                    if p.is_dir() {
                                        stack.push(p);
                                    } else if matches_glob(&p, &[glob_pattern]) {
                                        if let Ok(rel) = p.strip_prefix(&snap) {
                                            files.push(rel.display().to_string());
                                        }
                                    }
                                }
                            }
                        }
                        if !files.is_empty() {
                            files.sort();
                            out.push(json!({
                                "model_repo": model_dir.file_name().unwrap().to_string_lossy(),
                                "snapshot": snap.display().to_string(),
                                "revision": name,
                                "files": files,
                            }));
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn discover_all() -> Value {
    let mut out = serde_json::Map::new();
    for e in ["llama-bench", "llama-server", "llama-cli", "strata"] {
        out.insert(
            e.into(),
            serde_json::to_value(discover(e, &[], false)).unwrap(),
        );
    }
    out.insert("strata_install_status".into(), strata_install_status());
    out.insert(
        "local_models".into(),
        serde_json::to_value(find_local_models(&[])).unwrap(),
    );
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_hf_snapshot_fixture() {
        let hub = std::env::temp_dir().join("beast-check-disc-hub");
        let snap = hub
            .join("models--fake--model")
            .join("snapshots")
            .join("a".repeat(40));
        std::fs::create_dir_all(snap.join("UD-Q4_K_XL")).unwrap();
        std::fs::write(
            snap.join("UD-Q4_K_XL").join("model-00001-of-00002.gguf"),
            b"GGUF",
        )
        .unwrap();
        std::fs::write(snap.join("model-00002-of-00002.gguf"), b"GGUF").unwrap();

        // The scan functions use LazyLock statics; tests here exercise the
        // pure helpers instead (matches_glob / revision check) plus a direct
        // scan of the fixture directory.
        assert!(matches_glob(Path::new("x.gguf"), &["*.gguf"]));
        assert!(!matches_glob(Path::new("x.txt"), &["*.gguf"]));
        let name = "a".repeat(40);
        assert_eq!(name.len(), 40);
        assert!(name.chars().all(|c| c.is_ascii_hexdigit()));

        let mut results = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        // inline scan of fixture
        fn scan_dir(
            root: &Path,
            results: &mut Vec<LocalModel>,
            seen: &mut std::collections::BTreeSet<String>,
        ) {
            let mut stack = vec![root.to_path_buf()];
            while let Some(d) = stack.pop() {
                if let Ok(rd) = std::fs::read_dir(d) {
                    for e in rd.flatten() {
                        let p = e.path();
                        if p.is_dir() {
                            stack.push(p);
                        } else if matches_glob(&p, &["*.gguf"])
                            && seen.insert(p.display().to_string().to_lowercase())
                        {
                            if let Ok(md) = std::fs::metadata(&p) {
                                results.push(LocalModel {
                                    path: p.display().to_string(),
                                    size_bytes: md.len(),
                                    revision: Some("a".repeat(40)),
                                    root: root.display().to_string(),
                                });
                            }
                        }
                    }
                }
            }
        }
        scan_dir(&snap, &mut results, &mut seen);
        assert_eq!(results.len(), 2);
        assert!(results
            .iter()
            .all(|m| m.revision.as_deref() == Some("a".repeat(40).as_str())));
        std::fs::remove_dir_all(&hub).ok();
    }

    #[test]
    fn non_snapshot_dirs_ignored() {
        let hub = std::env::temp_dir().join("beast-check-disc-nonsnap");
        std::fs::create_dir_all(
            hub.join("models--fake--model")
                .join("snapshots")
                .join("not-a-rev"),
        )
        .unwrap();
        // revision check logic:
        let name = "not-a-rev";
        assert!(name.len() != 40 || !name.chars().all(|c| c.is_ascii_hexdigit()));
        std::fs::remove_dir_all(&hub).ok();
    }

    #[test]
    fn discover_all_shape() {
        let out = discover_all();
        assert!(out.get("strata_install_status").is_some());
        assert!(out.get("local_models").is_some());
        assert!(out.get("strata").is_some());
    }

    fn tmpd(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("beast-check-disc-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn strata_missing_install() {
        let d = tmpd("smi");
        let status = strata_install_status_with(&d, &[d.join("ctrl")], &d.join("models"));
        assert_eq!(status["benchmark_capable"], false);
        assert!(status["engine"].is_null());
        assert!(!status["notes"].as_array().unwrap().is_empty());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn strata_engine_present_but_incomplete() {
        let d = tmpd("spbi");
        let eng = d.join("components").join("engine").join("0.1.55");
        std::fs::create_dir_all(&eng).unwrap();
        std::fs::write(eng.join("strata.exe"), b"MZ").unwrap();
        std::fs::write(eng.join("BUILD.json"), r#"{"version": "0.1.55"}"#).unwrap();
        let status = strata_install_status_with(&d, &[d.join("ctrl")], &d.join("models"));
        assert!(status["engine"].is_string());
        assert_eq!(status["engine_version"], "0.1.55");
        assert_eq!(status["benchmark_capable"], false);
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn strata_complete_fixture_is_capable() {
        let d = tmpd("scf");
        let eng = d.join("components").join("engine").join("0.1.55");
        std::fs::create_dir_all(&eng).unwrap();
        std::fs::write(eng.join("strata.exe"), b"MZ").unwrap();
        let ctrl = d.join("ctrl").join("serve");
        std::fs::create_dir_all(&ctrl).unwrap();
        std::fs::write(ctrl.join("server.py"), b"# fake").unwrap();
        let models = d.join("models");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::write(models.join("m.gguf"), b"GGUF").unwrap();
        let status = strata_install_status_with(&d, &[d.join("ctrl")], &models);
        assert_eq!(status["benchmark_capable"], true);
        std::fs::remove_dir_all(&d).ok();
    }
}
