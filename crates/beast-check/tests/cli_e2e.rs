//! CLI end-to-end tests (port of Python tests/test_cli.py). No model
//! loading, no network, no GPU: fake engines are `cmd /c type <fixture>`.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

fn bin_path() -> PathBuf {
    // Cargo sets CARGO_BIN_EXE_<bin> for integration tests.
    PathBuf::from(env!("CARGO_BIN_EXE_beast-check"))
}

static E2E_COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn run_cli(args: &[&str]) -> (i32, Value) {
    // unique per call: tests run in parallel threads of one process
    let n = E2E_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let out_file =
        std::env::temp_dir().join(format!("beast-check-e2e-{}-{n}.json", std::process::id()));
    let mut full = args.to_vec();
    full.push("--out");
    full.push(out_file.to_str().unwrap());
    let status = Command::new(bin_path())
        .args(&full)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .unwrap();
    let value = std::fs::read_to_string(&out_file)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(Value::Null);
    std::fs::remove_file(&out_file).ok();
    (status.code().unwrap_or(-1), value)
}

fn fixture_json() -> Value {
    json!([
        {"build_commit": "TESTNOTACOMMIT", "cpu_info": "FakeCPU (test fixture)",
         "gpu_info": "FakeGPU (test fixture)", "backends": "CUDA",
         "model_filename": "fake-model.gguf", "model_type": "TESTM",
         "n_batch": 2048, "n_ubatch": 512, "n_threads": 8,
         "type_k": "f16", "type_v": "f16", "n_gpu_layers": 99, "n_cpu_moe": 0,
         "split_mode": "layer", "load_mode": "auto", "lazy_mode": "auto",
         "n_prompt": 512, "n_gen": 0, "n_depth": 0,
         "avg_ns": 1000000, "stddev_ns": 10000, "avg_ts": 500.0, "stddev_ts": 5.0},
        {"build_commit": "TESTNOTACOMMIT", "cpu_info": "FakeCPU (test fixture)",
         "gpu_info": "FakeGPU (test fixture)", "backends": "CUDA",
         "model_filename": "fake-model.gguf", "model_type": "TESTM",
         "n_batch": 2048, "n_ubatch": 512, "n_threads": 8,
         "type_k": "f16", "type_v": "f16", "n_gpu_layers": 99, "n_cpu_moe": 0,
         "split_mode": "layer", "load_mode": "auto", "lazy_mode": "auto",
         "n_prompt": 0, "n_gen": 128, "n_depth": 0,
         "avg_ns": 40000000, "stddev_ns": 400000, "avg_ts": 25.0, "stddev_ts": 0.25}
    ])
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("beast-check-e2e-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_fake_config(dir: &Path, name: &str, extra: Value) -> PathBuf {
    let fixture = dir.join("fixture.json");
    std::fs::write(&fixture, fixture_json().to_string()).unwrap();
    let cfg = dir.join(format!("{name}.json"));
    let mut base = json!({
        "name": name, "engine": "llama-bench",
        "binary": r"C:\Windows\System32\cmd.exe",
        "model_args": ["/C", "type", fixture.display().to_string()],
        "profiles": {"cold": {"repetitions": 1}},
        "timeout_s": 60
    });
    if let (Some(obj), Some(e)) = (base.as_object_mut(), extra.as_object()) {
        for (k, v) in e {
            obj.insert(k.clone(), v.clone());
        }
    }
    std::fs::write(&cfg, base.to_string()).unwrap();
    cfg
}

#[test]
fn metrics_schema_cmd() {
    let (rc, v) = run_cli(&["metrics-schema"]);
    assert_eq!(rc, 0);
    assert_eq!(v["available"].as_array().unwrap().len(), 3);
    assert_eq!(v["unavailable"].as_array().unwrap().len(), 8);
}

#[test]
fn discover_cmd() {
    let (rc, v) = run_cli(&["discover"]);
    assert_eq!(rc, 0);
    assert!(v.get("strata_install_status").is_some());
    assert!(v.get("local_models").is_some());
}

#[test]
fn validate_config_failure_exit_code() {
    let d = tmpdir("vc");
    let bad = d.join("bad.json");
    std::fs::write(&bad, r#"{"name": "x"}"#).unwrap();
    let (rc, v) = run_cli(&["validate-config", "--config", bad.to_str().unwrap()]);
    assert_eq!(rc, 2);
    assert_eq!(v["valid"], false);
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn dry_run_plans_without_executing() {
    let d = tmpdir("dry");
    let cfg = write_fake_config(&d, "dry", json!({"profiles": {"cold": {"repetitions": 2}}}));
    let (rc, v) = run_cli(&[
        "run",
        "--config",
        cfg.to_str().unwrap(),
        "--profile",
        "cold",
        "--dry-run",
        "--no-omlx-probe",
    ]);
    assert_eq!(rc, 0, "dry-run rc={rc} out={v}");
    assert_eq!(v["dry_run"], true);
    let argv = v["argv"].as_array().unwrap();
    assert!(argv.iter().any(|a| a == "-r"));
    assert!(argv.iter().any(|a| a == "2"));
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn run_without_owner_approval_refused() {
    let d = tmpdir("gate");
    let cfg = write_fake_config(&d, "gate", json!({}));
    let (rc, _) = run_cli(&[
        "run",
        "--config",
        cfg.to_str().unwrap(),
        "--profile",
        "cold",
    ]);
    assert_eq!(rc, 2);
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn run_with_fake_engine_produces_envelope() {
    let d = tmpdir("run");
    let cfg = write_fake_config(&d, "fake-run", json!({}));
    let (rc, v) = run_cli(&[
        "run",
        "--config",
        cfg.to_str().unwrap(),
        "--profile",
        "cold",
        "--owner-approved",
        "--results-dir",
        d.join("r").to_str().unwrap(),
    ]);
    assert_eq!(rc, 0, "rc={rc} out={v}");
    assert_eq!(v["status"], "ok");
    assert!((v["metrics"]["pp_tps"].as_f64().unwrap() - 500.0).abs() < 1e-9);
    assert!((v["metrics"]["tg_tps"].as_f64().unwrap() - 25.0).abs() < 1e-9);
    assert_eq!(v["run"]["exit_reason"], "completed");
    assert!(v["metric_availability"]
        .get("prefill_throughput_tps")
        .is_some());
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn strata_engine_unavailable_path() {
    let d = tmpdir("strata");
    let cfg = d.join("cfg.json");
    std::fs::write(
        &cfg,
        json!({
            "name": "strata-x", "engine": "strata", "model_args": [],
            "profiles": {"cold": {"repetitions": 1}}, "timeout_s": 30
        })
        .to_string(),
    )
    .unwrap();
    let (rc, v) = run_cli(&[
        "run",
        "--config",
        cfg.to_str().unwrap(),
        "--profile",
        "cold",
        "--owner-approved",
        "--results-dir",
        d.join("r").to_str().unwrap(),
    ]);
    assert_eq!(rc, 1);
    assert_eq!(v["status"], "unavailable");
    assert!(v["error"]
        .as_str()
        .unwrap()
        .to_lowercase()
        .contains("strata"));
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn compare_cmd_cli() {
    let d = tmpdir("cmp");
    let a = d.join("a.json");
    let b = d.join("b.json");
    std::fs::write(
        &a,
        json!({"schema": 1, "kind": "run", "name": "a", "engine": "llama-bench",
               "status": "ok", "config_sha256": "x",
               "metrics": {"pp_tps": 100.0, "tg_tps": 20.0}})
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        &b,
        json!({"schema": 1, "kind": "run", "name": "b", "engine": "llama-bench",
               "status": "ok", "config_sha256": "x",
               "metrics": {"pp_tps": 120.0, "tg_tps": 22.0}})
        .to_string(),
    )
    .unwrap();
    let (rc, v) = run_cli(&["compare", a.to_str().unwrap(), b.to_str().unwrap()]);
    assert_eq!(rc, 0);
    assert!((v["deltas"]["pp_tps"]["pct"].as_f64().unwrap() - 20.0).abs() < 1e-9);
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn model_gate_refuses_incomplete_model() {
    let d = tmpdir("modelgate");
    let models = d.join("models");
    std::fs::create_dir_all(&models).unwrap();
    let mut v = Vec::new();
    v.extend_from_slice(b"GGUF");
    v.resize(64, 0);
    std::fs::write(models.join("m-00001-of-00002.gguf"), &v).unwrap();
    let manifest = d.join("manifest.json");
    std::fs::write(
        &manifest,
        json!({
            "name": "fake",
            "source": {"local_path": models.display().to_string()},
            "shards": {"m-00001-of-00002.gguf": 64, "m-00002-of-00002.gguf": 64}
        })
        .to_string(),
    )
    .unwrap();
    let cfg = write_fake_config(
        &d,
        "gate-model",
        json!({"model_manifest": manifest.display().to_string()}),
    );
    let (rc, v) = run_cli(&[
        "run",
        "--config",
        cfg.to_str().unwrap(),
        "--profile",
        "cold",
        "--owner-approved",
        "--results-dir",
        d.join("r").to_str().unwrap(),
    ]);
    assert_eq!(rc, 4);
    assert_eq!(v["status"], "model_incomplete");
    assert_eq!(v["model_gate"]["complete"], false);
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn model_gate_allows_complete_model() {
    let d = tmpdir("modelgate-ok");
    let models = d.join("models");
    std::fs::create_dir_all(&models).unwrap();
    let mut v = Vec::new();
    v.extend_from_slice(b"GGUF");
    v.resize(64, 0);
    std::fs::write(models.join("m-00001-of-00002.gguf"), &v).unwrap();
    std::fs::write(models.join("m-00002-of-00002.gguf"), &v).unwrap();
    let manifest = d.join("manifest.json");
    std::fs::write(
        &manifest,
        json!({
            "name": "fake",
            "source": {"local_path": models.display().to_string()},
            "shards": {"m-00001-of-00002.gguf": 64, "m-00002-of-00002.gguf": 64}
        })
        .to_string(),
    )
    .unwrap();
    let cfg = write_fake_config(
        &d,
        "gate-ok",
        json!({"model_manifest": manifest.display().to_string()}),
    );
    let (rc, v) = run_cli(&[
        "run",
        "--config",
        cfg.to_str().unwrap(),
        "--profile",
        "cold",
        "--owner-approved",
        "--results-dir",
        d.join("r").to_str().unwrap(),
    ]);
    assert_eq!(rc, 0, "rc={rc} out={v}");
    assert_eq!(v["status"], "ok");
    assert_eq!(v["model_gate"]["complete"], true);
    std::fs::remove_dir_all(&d).ok();
}
