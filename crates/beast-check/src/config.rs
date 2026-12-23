//! Benchmark configuration loading/validation (port of Python config.py).

use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Profile {
    pub name: String,
    pub repetitions: u32,
    pub pre_actions: Vec<String>,
    pub settle_s: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchConfig {
    pub name: String,
    pub engine: String,
    pub binary: Option<String>,
    pub model_manifest: Option<String>,
    pub model_args: Vec<String>,
    pub profiles: BTreeMap<String, Profile>,
    pub timeout_s: f64,
    pub env: BTreeMap<String, String>,
    pub notes: String,
    /// Optional monitor block: {"proc": name, "csv": path, "max_minutes": n}
    pub monitor: Option<serde_json::Value>,
    /// Optional pre-load memory projection gate (see validate()).
    pub projection_gate: Option<serde_json::Value>,
    /// Optional owned-PID tracking file (append-only JSON lines).
    pub owned_pids_file: Option<String>,
    #[serde(skip)]
    pub source_path: Option<PathBuf>,
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("config not found: {0}")]
    NotFound(String),
    #[error("config {0}: invalid JSON: {1}")]
    Json(String, String),
    #[error("config validation failed:\n- {0}")]
    Validation(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

pub const ENGINES: &[&str] = &["llama-bench", "llama-server", "llama-completion", "strata"];

impl BenchConfig {
    pub fn base_dir(&self) -> PathBuf {
        self.source_path
            .as_ref()
            .and_then(|p| p.parent())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    }

    pub fn resolve_path(&self, p: &str) -> PathBuf {
        let pp = Path::new(p);
        if pp.is_absolute() {
            pp.to_path_buf()
        } else {
            self.base_dir().join(pp)
        }
    }

    pub fn manifest_path(&self) -> Option<PathBuf> {
        self.model_manifest.as_deref().map(|m| self.resolve_path(m))
    }

    pub fn resolve_model(&self, model_path: &str) -> Vec<String> {
        self.model_args
            .iter()
            .map(|a| a.replace("{model}", model_path))
            .collect()
    }
}

fn valid_profile_name(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

pub fn load_config(path: &Path) -> Result<BenchConfig, ConfigError> {
    let text = std::fs::read_to_string(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => ConfigError::NotFound(path.display().to_string()),
        _ => ConfigError::Io(e),
    })?;
    let data: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| ConfigError::Json(path.display().to_string(), e.to_string()))?;
    validate(&data, Some(path))
}

pub fn validate(
    data: &serde_json::Value,
    source_path: Option<&Path>,
) -> Result<BenchConfig, ConfigError> {
    let mut errs: Vec<String> = Vec::new();

    let name = data
        .get("name")
        .and_then(json_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if name.is_empty() {
        errs.push("'name' must be a non-empty string".into());
    }
    let name = if name.is_empty() {
        "<unnamed>".to_string()
    } else {
        name
    };

    let engine = data.get("engine").and_then(json_str).unwrap_or("");
    if !ENGINES.contains(&engine) {
        errs.push(format!(
            "'engine' must be one of {ENGINES:?}, got {engine:?}"
        ));
    }
    let engine = if ENGINES.contains(&engine) {
        engine
    } else {
        "llama-bench"
    }
    .to_string();

    let base = source_path
        .and_then(|p| p.parent())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let resolve = |p: &str| -> PathBuf {
        let pp = Path::new(p);
        if pp.is_absolute() {
            pp.to_path_buf()
        } else {
            base.join(pp)
        }
    };

    let mut binary: Option<String> = None;
    if let Some(b) = data.get("binary").filter(|v| !v.is_null()) {
        match b.as_str() {
            Some(s) if !s.is_empty() => {
                if !resolve(s).is_file() {
                    errs.push(format!("'binary' path does not exist: {s}"));
                }
                binary = Some(s.to_string());
            }
            _ => errs.push("'binary' must be a non-empty string or null".into()),
        }
    }

    let mut manifest: Option<String> = None;
    if let Some(m) = data.get("model_manifest").filter(|v| !v.is_null()) {
        match m.as_str() {
            Some(s) => {
                if !resolve(s).is_file() {
                    errs.push(format!("'model_manifest' path does not exist: {s}"));
                }
                manifest = Some(s.to_string());
            }
            None => errs.push("'model_manifest' must be a string or null".into()),
        }
    }

    let mut model_args: Vec<String> = Vec::new();
    match data.get("model_args") {
        None | Some(serde_json::Value::Null) => {}
        Some(v) => match v.as_array() {
            Some(arr) if arr.iter().all(|a| a.is_string()) => {
                model_args = arr
                    .iter()
                    .filter_map(|a| a.as_str())
                    .map(str::to_string)
                    .collect();
            }
            _ => errs.push("'model_args' must be a list of strings".into()),
        },
    }

    let mut timeout_s: f64 = 3600.0;
    match data.get("timeout_s") {
        None | Some(serde_json::Value::Null) => {}
        Some(v) => match v.as_f64().filter(|t| *t > 0.0) {
            Some(t) => timeout_s = t,
            None => errs.push("'timeout_s' must be a positive number".into()),
        },
    }

    let mut env: BTreeMap<String, String> = BTreeMap::new();
    if let Some(v) = data.get("env").filter(|v| !v.is_null()) {
        match v.as_object() {
            Some(obj)
                if obj
                    .iter()
                    .all(|(_k, val)| val.is_string() || val.is_number()) =>
            {
                for (k, val) in obj {
                    env.insert(
                        k.clone(),
                        val.as_str()
                            .map(str::to_string)
                            .unwrap_or_else(|| val.to_string()),
                    );
                }
            }
            _ => errs.push("'env' must be an object of string->scalar".into()),
        }
    }

    let mut profiles: BTreeMap<String, Profile> = BTreeMap::new();
    match data.get("profiles") {
        None | Some(serde_json::Value::Null) => {}
        Some(v) => match v.as_object() {
            Some(obj) if !obj.is_empty() => {
                for (pname, praw) in obj {
                    if !valid_profile_name(pname) {
                        errs.push(format!("profile name invalid: {pname:?}"));
                        continue;
                    }
                    let o = match praw.as_object() {
                        Some(o) => o,
                        None => {
                            errs.push(format!("profile {pname}: must be an object"));
                            continue;
                        }
                    };
                    let reps = o.get("repetitions").and_then(|r| r.as_u64()).unwrap_or(1);
                    if reps < 1 {
                        errs.push(format!(
                            "profile {pname}: 'repetitions' must be a positive int"
                        ));
                    }
                    let settle = o.get("settle_s").and_then(|s| s.as_f64()).unwrap_or(0.0);
                    if settle < 0.0 {
                        errs.push(format!("profile {pname}: 'settle_s' must be >= 0"));
                    }
                    let mut pre = Vec::new();
                    if let Some(pa) = o.get("pre_actions").filter(|v| !v.is_null()) {
                        match pa.as_array() {
                            Some(arr) if arr.iter().all(|a| a.is_string()) => {
                                pre = arr
                                    .iter()
                                    .filter_map(|a| a.as_str())
                                    .map(str::to_string)
                                    .collect();
                            }
                            _ => errs.push(format!(
                                "profile {pname}: 'pre_actions' must be a list of strings"
                            )),
                        }
                    }
                    profiles.insert(
                        pname.clone(),
                        Profile {
                            name: pname.clone(),
                            repetitions: reps as u32,
                            pre_actions: pre,
                            settle_s: settle,
                        },
                    );
                }
            }
            _ => errs.push("'profiles' must be a non-empty object".into()),
        },
    }

    if let Some(w) = data.get("workload").filter(|v| !v.is_null()) {
        match w.as_object() {
            Some(obj) => {
                if let Some(pf) = obj.get("prompt_file").and_then(|v| v.as_str()) {
                    if !resolve(pf).is_file() {
                        errs.push(format!("workload prompt_file does not exist: {pf}"));
                    }
                }
            }
            None => errs.push("'workload' must be an object or null".into()),
        }
    }

    // optional monitor block (Phase D runner correction):
    // {"proc": <name>, "csv": <path>, "max_minutes": <n>}
    let mut monitor: Option<serde_json::Value> = None;
    if let Some(mv) = data.get("monitor").filter(|v| !v.is_null()) {
        match mv.as_object() {
            Some(obj) => {
                if obj.get("proc").and_then(json_str).is_none() {
                    errs.push("'monitor.proc' must be a string".into());
                }
                if obj.get("csv").and_then(json_str).is_none() {
                    errs.push("'monitor.csv' must be a string".into());
                }
                if let Some(mm) = obj.get("max_minutes") {
                    if !mm.is_number() {
                        errs.push("'monitor.max_minutes' must be a number".into());
                    }
                }
                monitor = Some(mv.clone());
            }
            None => errs.push("'monitor' must be an object or null".into()),
        }
    }

    // optional pre-load memory projection gate (Phase D correction 10):
    // {"device": "CUDA0", "vram_total_mib": n, "existing_usage_mib": n,
    //  "projected_mib": {"weights": n, "compute": n, "kv": n},
    //  "allowance_mib": n, "min_headroom_mib": n}
    // headroom = total - existing - projected - allowance; launch refused
    // when headroom < min_headroom. The pinned engine's own fit is ADVISORY
    // when -ngl is explicit (Phase D experiment B evidence), so the gate
    // lives in the harness and runs BEFORE any tensor loading.
    let mut projection_gate: Option<serde_json::Value> = None;
    if let Some(pg) = data.get("projection_gate").filter(|v| !v.is_null()) {
        match pg.as_object() {
            Some(obj) => {
                for key in [
                    "vram_total_mib",
                    "existing_usage_mib",
                    "allowance_mib",
                    "min_headroom_mib",
                ] {
                    if !obj.get(key).map(|v| v.is_number()).unwrap_or(false) {
                        errs.push(format!("'projection_gate.{key}' must be a number"));
                    }
                }
                match obj.get("projected_mib") {
                    Some(p) if p.is_object() => {
                        for key in ["weights", "compute", "kv"] {
                            if !p.get(key).map(|v| v.is_number()).unwrap_or(false) {
                                errs.push(format!(
                                    "'projection_gate.projected_mib.{key}' must be a number"
                                ));
                            }
                        }
                    }
                    _ => errs.push("'projection_gate.projected_mib' must be an object".into()),
                }
                projection_gate = Some(pg.clone());
            }
            None => errs.push("'projection_gate' must be an object or null".into()),
        }
    }

    // optional owned-PID tracking file
    let mut owned_pids_file: Option<String> = None;
    if let Some(op) = data.get("owned_pids_file").filter(|v| !v.is_null()) {
        match op.as_str() {
            Some(s) if !s.is_empty() => owned_pids_file = Some(s.to_string()),
            _ => errs.push("'owned_pids_file' must be a non-empty string or null".into()),
        }
    }

    if !errs.is_empty() {
        return Err(ConfigError::Validation(errs.join("\n- ")));
    }

    Ok(BenchConfig {
        name,
        engine,
        binary,
        model_manifest: manifest,
        model_args,
        profiles,
        timeout_s,
        env,
        notes: data
            .get("notes")
            .and_then(json_str)
            .unwrap_or("")
            .to_string(),
        monitor,
        projection_gate,
        owned_pids_file,
        source_path: source_path.map(Path::to_path_buf),
    })
}

/// Evaluate the pre-load projection gate. Returns None when no gate is
/// configured. headroom = total - existing - (weights+compute+kv) - allowance.
pub fn eval_projection_gate(cfg: &BenchConfig) -> Option<serde_json::Value> {
    let g = cfg.projection_gate.as_ref()?;
    let total = g.get("vram_total_mib")?.as_f64()?;
    let existing = g.get("existing_usage_mib")?.as_f64()?;
    let proj = g.get("projected_mib")?;
    let weights = proj.get("weights")?.as_f64()?;
    let compute = proj.get("compute")?.as_f64()?;
    let kv = proj.get("kv")?.as_f64()?;
    let allowance = g.get("allowance_mib")?.as_f64()?;
    let min_headroom = g.get("min_headroom_mib")?.as_f64()?;
    let projected = weights + compute + kv;
    let headroom = total - existing - projected - allowance;
    Some(json!({
        "device": g.get("device"),
        "vram_total_mib": total,
        "existing_usage_mib": existing,
        "projected_weights_mib": weights,
        "projected_compute_mib": compute,
        "projected_kv_mib": kv,
        "projected_total_mib": projected,
        "allowance_mib": allowance,
        "headroom_mib": headroom,
        "min_headroom_mib": min_headroom,
        "pass": headroom >= min_headroom,
    }))
}

fn json_str(v: &serde_json::Value) -> Option<&str> {
    v.as_str()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn valid() -> serde_json::Value {
        json!({
            "name": "test-cfg",
            "engine": "llama-bench",
            "model_args": ["-m", "{model}", "-p", "512"],
            "profiles": {
                "cold": {"repetitions": 5, "settle_s": 10, "pre_actions": []},
                "warm": {"repetitions": 3}
            },
            "timeout_s": 60,
            "env": {"FOO": "bar"}
        })
    }

    #[test]
    fn valid_config() {
        let cfg = validate(&valid(), None).unwrap();
        assert_eq!(cfg.name, "test-cfg");
        let mut names: Vec<_> = cfg.profiles.keys().cloned().collect();
        names.sort();
        assert_eq!(names, vec!["cold", "warm"]);
        assert!((cfg.timeout_s - 60.0).abs() < 1e-9);
    }

    #[test]
    fn model_placeholder_resolution() {
        let cfg = validate(&valid(), None).unwrap();
        let argv = cfg.resolve_model("/x/model.gguf");
        assert!(argv.contains(&"/x/model.gguf".to_string()));
        assert!(!argv.iter().any(|a| a == "{model}"));
    }

    #[test]
    fn missing_name() {
        let mut v = valid();
        v.as_object_mut().unwrap().remove("name");
        assert!(validate(&v, None).is_err());
    }

    #[test]
    fn bad_engine() {
        let mut v = valid();
        v["engine"] = json!("vllm");
        assert!(validate(&v, None).is_err());
    }

    #[test]
    fn empty_profiles() {
        let mut v = valid();
        v["profiles"] = json!({});
        assert!(validate(&v, None).is_err());
    }

    // ---- pre-load projection gate (Phase D correction 10) ----

    #[test]
    fn projection_gate_pass_and_fail() {
        let mut v = valid();
        v["projection_gate"] = json!({
            "device": "CUDA0",
            "vram_total_mib": 8191,
            "existing_usage_mib": 1037,
            "projected_mib": {"weights": 3832, "compute": 3038, "kv": 16},
            "allowance_mib": 500,
            "min_headroom_mib": 1024
        });
        // headroom = 8191 - 1037 - 6886 - 500 = -232 -> fail
        let cfg = validate(&v, None).unwrap();
        let g = eval_projection_gate(&cfg).unwrap();
        assert_eq!(g["pass"], false);
        assert_eq!(g["headroom_mib"].as_f64().unwrap(), -232.0);

        v["projection_gate"]["min_headroom_mib"] = json!(-300);
        let cfg = validate(&v, None).unwrap();
        let g = eval_projection_gate(&cfg).unwrap();
        assert_eq!(g["pass"], true);
    }

    #[test]
    fn projection_gate_malformed_rejected() {
        let mut v = valid();
        v["projection_gate"] = json!({"vram_total_mib": "lots"});
        assert!(validate(&v, None).is_err());
        let mut v2 = valid();
        v2["projection_gate"] = json!({"vram_total_mib": 1, "existing_usage_mib": 1,
            "projected_mib": {"weights": 1}, "allowance_mib": 1, "min_headroom_mib": 1});
        assert!(validate(&v2, None).is_err()); // missing kv
    }

    #[test]
    fn bad_repetitions() {
        let mut v = valid();
        v["profiles"]["cold"]["repetitions"] = json!(0);
        assert!(validate(&v, None).is_err());
    }

    #[test]
    fn bad_profile_name() {
        let mut v = valid();
        v["profiles"]["Cold Run!"] = json!({});
        assert!(validate(&v, None).is_err());
    }

    #[test]
    fn load_missing_file() {
        assert!(matches!(
            load_config(Path::new("does/not/exist.json")),
            Err(ConfigError::NotFound(_))
        ));
    }

    #[test]
    fn load_invalid_json() {
        let d = std::env::temp_dir().join("beast-check-cfg-invalid");
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("bad.json");
        std::fs::write(&p, "{not json").unwrap();
        assert!(matches!(load_config(&p), Err(ConfigError::Json(_, _))));
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn repo_configs_valid() {
        let cfgdir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/beast-check/configs/matrix");
        let mut found: Vec<_> = std::fs::read_dir(&cfgdir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().map(|e| e == "json").unwrap_or(false))
            .collect();
        found.sort();
        assert_eq!(
            found.len(),
            9,
            "benchmark matrix must contain exactly 9 configs"
        );
        for p in &found {
            let cfg = load_config(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            assert!(!cfg.profiles.is_empty());
        }
    }

    #[test]
    fn matrix_gates_and_workloads() {
        let cfgdir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/beast-check/configs/matrix");
        let mut workload_ids = std::collections::BTreeSet::new();
        let mut entries: Vec<_> = std::fs::read_dir(&cfgdir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().map(|e| e == "json").unwrap_or(false))
            .collect();
        entries.sort();
        for p in &entries {
            let data: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
            assert!(
                data.get("gate").is_some(),
                "every matrix config declares a gate"
            );
            let status = data["status"].as_str().unwrap_or("");
            assert!(status == "ready" || status == "gated" || status == "prepared-not-executed");
            let wl = data.get("workload").unwrap();
            assert!(wl.is_object(), "every matrix config declares a workload");
            workload_ids.insert(wl["id"].as_str().unwrap().to_string());
            if let Some(pf) = wl["prompt_file"].as_str() {
                assert!(
                    p.parent().unwrap().join(pf).is_file(),
                    "prompt file missing for {}",
                    p.display()
                );
            }
        }
        assert_eq!(
            workload_ids,
            ["long", "medium", "short"]
                .into_iter()
                .map(String::from)
                .collect::<std::collections::BTreeSet<_>>()
        );
    }

    #[test]
    fn relative_manifest_resolves_against_config_dir() {
        let cfgdir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/beast-check/configs/matrix");
        let old = std::env::current_dir().unwrap();
        std::env::set_current_dir(cfgdir.parent().unwrap().parent().unwrap()).unwrap();
        let mut entries: Vec<_> = std::fs::read_dir(&cfgdir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().map(|e| e == "json").unwrap_or(false))
            .collect();
        entries.sort();
        for p in &entries {
            let cfg = load_config(p).unwrap();
            if let Some(mp) = cfg.manifest_path() {
                assert!(mp.is_file(), "{}", mp.display());
            }
        }
        std::env::set_current_dir(old).unwrap();
    }
}
