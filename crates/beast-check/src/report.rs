//! Result envelope serialization + A/B comparison (port of Python report.py).

use std::path::Path;

use serde_json::{json, Map, Value};

use crate::config::BenchConfig;
use crate::discovery::EngineStatus;
use crate::runner::RunResult;
use crate::{metrics, SCHEMA_VERSION};

pub fn new_envelope(kind: &str, name: &str, engine: &str) -> Value {
    let mut env = Map::new();
    env.insert("schema".into(), json!(SCHEMA_VERSION));
    env.insert("tool_version".into(), json!(env!("CARGO_PKG_VERSION")));
    env.insert("kind".into(), json!(kind));
    env.insert("name".into(), json!(name));
    env.insert("created_utc".into(), json!(crate::inventory::utc_now()));
    env.insert("engine".into(), json!(engine));
    env.insert("metric_availability".into(), metrics::schema_dict());
    Value::Object(env)
}

fn config_dict(cfg: &BenchConfig) -> Value {
    let profiles: Map<String, Value> = cfg
        .profiles
        .iter()
        .map(|(k, p)| (k.clone(), serde_json::to_value(p).unwrap()))
        .collect();
    json!({
        "name": cfg.name, "engine": cfg.engine, "binary": cfg.binary,
        "model_manifest": cfg.model_manifest, "model_args": cfg.model_args,
        "profiles": profiles, "timeout_s": cfg.timeout_s,
        "env": cfg.env, "notes": cfg.notes,
    })
}

fn sha256_file(path: &Path) -> Option<String> {
    crate::sha256::sha256_file_hex(path).ok()
}

pub fn run_envelope(
    cfg: &BenchConfig,
    profile_name: Option<&str>,
    run_result: &RunResult,
    parsed: &Value,
    engine_status: &EngineStatus,
    model_path: Option<&str>,
) -> Value {
    let mut env = new_envelope("run", &cfg.name, &cfg.engine);
    let obj = env.as_object_mut().unwrap();
    obj.insert("host".into(), Value::Null);
    obj.insert("config".into(), config_dict(cfg));
    obj.insert(
        "config_sha256".into(),
        cfg.source_path
            .as_ref()
            .and_then(|p| sha256_file(p))
            .map(Value::String)
            .unwrap_or(Value::Null),
    );
    obj.insert(
        "profile".into(),
        profile_name
            .map(|s| Value::String(s.to_string()))
            .unwrap_or(Value::Null),
    );
    obj.insert(
        "binary".into(),
        serde_json::to_value(engine_status).unwrap(),
    );
    obj.insert(
        "model_path".into(),
        model_path
            .map(|s| Value::String(s.to_string()))
            .unwrap_or(Value::Null),
    );
    obj.insert("run".into(), serde_json::to_value(run_result).unwrap());
    obj.insert("metrics".into(), parsed.clone());
    obj.insert("status".into(), json!(status_from_run(run_result)));
    env
}

fn status_from_run(r: &RunResult) -> &'static str {
    if r.timed_out {
        "timeout"
    } else if r.cancelled {
        "cancelled"
    } else if r.exit_reason == "spawn_error" {
        "error"
    } else if r.ok() {
        "ok"
    } else {
        "error"
    }
}

pub fn save(path: &Path, envelope: &Value) -> std::io::Result<()> {
    crate::runner::write_envelope(path, envelope)
}

pub fn load(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    serde_json::from_str(&text).map_err(|e| e.to_string())
}

const NUMERIC_METRIC_KEYS: &[&str] = &["pp_tps", "tg_tps", "pp_stddev", "tg_stddev"];

pub fn compare(a: &Value, b: &Value) -> Value {
    let mut deltas = Map::new();
    let ma = a.get("metrics").cloned().unwrap_or(Value::Null);
    let mb = b.get("metrics").cloned().unwrap_or(Value::Null);
    for key in NUMERIC_METRIC_KEYS {
        let va = ma.get(*key).and_then(Value::as_f64);
        let vb = mb.get(*key).and_then(Value::as_f64);
        match (va, vb) {
            (Some(x), Some(y)) if x != 0.0 => {
                deltas.insert(
                    (*key).to_string(),
                    json!({"a": x, "b": y, "abs": round3(y - x), "pct": round3((y - x) / x * 100.0)}),
                );
            }
            _ => {
                deltas.insert(
                    (*key).to_string(),
                    json!({"a": va, "b": vb, "abs": null, "pct": null,
                           "note": "unavailable in one or both inputs"}),
                );
            }
        }
    }
    let sha_a = a.get("config_sha256").and_then(Value::as_str);
    let sha_b = b.get("config_sha256").and_then(Value::as_str);
    let drift = sha_a.is_some() && sha_b.is_some() && sha_a != sha_b;
    let mut warnings = Vec::new();
    if drift {
        warnings.push("config hashes differ — inputs may not be apples-to-apples; inspect 'inputs' and both envelopes".to_string());
    }
    for (side, env) in [("A", a), ("B", b)] {
        if env.get("status").and_then(Value::as_str) != Some("ok") {
            warnings.push(format!(
                "{side} status is '{}', not 'ok'",
                env.get("status").and_then(Value::as_str).unwrap_or("?")
            ));
        }
    }
    let mut out = Map::new();
    out.insert("schema".into(), json!(SCHEMA_VERSION));
    out.insert("kind".into(), json!("compare"));
    out.insert("created_utc".into(), json!(crate::inventory::utc_now()));
    out.insert(
        "inputs".into(),
        json!({
            "A": {"name": a.get("name"), "engine": a.get("engine"), "profile": a.get("profile"),
                  "config_sha256": a.get("config_sha256"), "status": a.get("status")},
            "B": {"name": b.get("name"), "engine": b.get("engine"), "profile": b.get("profile"),
                  "config_sha256": b.get("config_sha256"), "status": b.get("status")},
        }),
    );
    out.insert("config_drift".into(), json!(drift));
    out.insert("deltas".into(), Value::Object(deltas));
    out.insert("warnings".into(), json!(warnings));
    Value::Object(out)
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_envelope(name: &str, pp: f64, tg: f64, sha: &str, status: &str) -> Value {
        let mut env = new_envelope("run", name, "llama-bench");
        let obj = env.as_object_mut().unwrap();
        obj.insert("config_sha256".into(), json!(sha));
        obj.insert("status".into(), json!(status));
        obj.insert("metrics".into(), json!({"pp_tps": pp, "tg_tps": tg}));
        env
    }

    #[test]
    fn schema_fields() {
        let env = fake_envelope("a", 100.0, 20.0, "abc", "ok");
        assert_eq!(env["schema"], 1);
        assert_eq!(env["kind"], "run");
        assert!(env["metric_availability"]
            .get("prefill_throughput_tps")
            .is_some());
        assert!(env.get("created_utc").is_some());
    }

    #[test]
    fn save_load_roundtrip() {
        let dir = std::env::temp_dir().join(format!("beast-check-report-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("env.json");
        save(&p, &fake_envelope("a", 1.0, 2.0, "x", "ok")).unwrap();
        let loaded = load(&p).unwrap();
        assert_eq!(loaded["name"], "a");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn compare_deltas() {
        let a = fake_envelope("base", 100.0, 20.0, "x", "ok");
        let b = fake_envelope("tuned", 150.0, 25.0, "x", "ok");
        let out = compare(&a, &b);
        assert_eq!(out["kind"], "compare");
        assert_eq!(out["config_drift"], false);
        assert!((out["deltas"]["pp_tps"]["pct"].as_f64().unwrap() - 50.0).abs() < 1e-9);
        assert!((out["deltas"]["tg_tps"]["abs"].as_f64().unwrap() - 5.0).abs() < 1e-9);
    }

    #[test]
    fn compare_config_drift_warning() {
        let a = fake_envelope("a", 1.0, 1.0, "x", "ok");
        let b = fake_envelope("b", 1.0, 1.0, "y", "ok");
        let out = compare(&a, &b);
        assert_eq!(out["config_drift"], true);
        assert!(out["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap().contains("apples-to-apples")));
    }

    #[test]
    fn compare_unavailable_metric_reported() {
        let a = fake_envelope("a", 1.0, 2.0, "x", "ok");
        let mut b = fake_envelope("b", 1.0, 0.0, "x", "ok");
        b.as_object_mut()
            .unwrap()
            .insert("metrics".into(), json!({"pp_tps": 1.0}));
        let out = compare(&a, &b);
        assert_eq!(out["deltas"]["tg_tps"]["abs"], Value::Null);
        assert!(out["deltas"]["tg_tps"]["note"]
            .as_str()
            .unwrap()
            .contains("unavailable"));
    }

    #[test]
    fn compare_non_ok_status_warning() {
        let a = fake_envelope("a", 1.0, 1.0, "x", "ok");
        let b = fake_envelope("b", 1.0, 1.0, "x", "timeout");
        let out = compare(&a, &b);
        assert!(out["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap().contains("timeout")));
    }
}
