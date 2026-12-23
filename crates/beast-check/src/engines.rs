//! Engine adapters (port of Python engines.py). Never installs engines.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{json, Value};

use crate::config::{self, BenchConfig};
use crate::discovery::{self, EngineStatus};
use crate::parsers;
use crate::runner::{self, RunResult};

#[derive(Debug)]
pub struct Outcome {
    pub dry_run: bool,
    pub engine_status: EngineStatus,
    pub run: Option<RunResult>,
    pub metrics: Value,
    pub raw: Value,
    /// Tri-field state (process / metrics / correctness). None for dry runs.
    pub state: Option<StateClass>,
}

fn resolve_binary(cfg: &BenchConfig) -> Result<EngineStatus, parsers::EngineUnavailable> {
    if let Some(b) = &cfg.binary {
        let p = Path::new(b);
        let status = EngineStatus {
            engine: cfg.engine.clone(),
            found: p.is_file(),
            path: p.is_file().then(|| p.display().to_string()),
            source: Some("configured".into()),
            version: None,
        };
        if !status.found {
            return Err(parsers::EngineUnavailable(format!(
                "configured binary not found: {b}"
            )));
        }
        return Ok(status);
    }
    let status = discovery::discover(&cfg.engine, &[], false);
    if !status.found {
        let mut msg = format!(
            "engine '{}' not discovered (searched: configured paths, pinned build dir {}, PATH, common dirs). beast-check does not install engines.",
            cfg.engine, discovery::PINNED_LLAMA_BIN);
        if cfg.engine == "strata" {
            msg.push_str(&format!(
                " | local Strata install status: {}",
                discovery::strata_install_status()
            ));
        }
        return Err(parsers::EngineUnavailable(msg));
    }
    Ok(status)
}

#[allow(clippy::too_many_arguments)]
pub fn run_config(
    cfg: &BenchConfig,
    profile: Option<&str>,
    model_path: Option<&str>,
    dry_run: bool,
    logdir: Option<&Path>,
    timeout_override: Option<f64>,
    cancel: Option<&crate::cancel::CancelToken>,
) -> Result<Outcome, parsers::EngineUnavailable> {
    let status = resolve_binary(cfg)?;

    if let Some(p) = profile {
        if !cfg.profiles.contains_key(p) {
            let mut names: Vec<_> = cfg.profiles.keys().cloned().collect();
            names.sort();
            return Err(parsers::EngineUnavailable(format!(
                "profile '{p}' not in config (available: {names:?})"
            )));
        }
    }
    let prof = profile.and_then(|p| cfg.profiles.get(p));

    let mut argv: Vec<String> = vec![status.path.clone().unwrap_or_default()];
    argv.extend(cfg.resolve_model(model_path.unwrap_or("{model}")));
    if let Some(p) = prof {
        if p.repetitions > 1
            && cfg.engine == "llama-bench"
            && !argv.iter().any(|a| a == "-r" || a == "--repetitions")
        {
            argv.push("-r".into());
            argv.push(p.repetitions.to_string());
        }
    }

    let env: BTreeMap<String, String> = runner::recorded_env(&cfg.env);

    if dry_run {
        return Ok(Outcome {
            dry_run: true,
            engine_status: status,
            run: None,
            metrics: json!({}),
            raw: json!({
                "dry_run": true, "engine": cfg.engine,
                "profile": profile, "argv": argv, "cwd": null,
                "env_keys": env.keys().collect::<Vec<_>>(),
                "timeout_s": timeout_override.unwrap_or(cfg.timeout_s),
                "pre_actions": prof.map(|p| p.pre_actions.clone()).unwrap_or_default(),
                "settle_s": prof.map(|p| p.settle_s).unwrap_or(0.0),
                "note": "dry run: nothing executed",
            }),
            state: None,
        });
    }

    // Pre-load memory projection gate (correction 10): evaluated BEFORE any
    // tensor loading / process spawn. The pinned engine's own fit check is
    // advisory when -ngl is explicit (Phase D experiment B evidence: CUDA
    // fit reported 272 MiB free vs margin yet the load proceeded to 0 MiB),
    // so the harness refuses unsafe projected placements up front.
    if let Some(gate) = config::eval_projection_gate(cfg) {
        if gate.get("pass").and_then(Value::as_bool) == Some(false) {
            let mut names: Vec<_> = gate
                .as_object()
                .map(|o| o.keys().cloned().collect())
                .unwrap_or_default();
            names.sort();
            return Err(parsers::EngineUnavailable(format!(
                "projection gate FAILED (headroom={} < min={}): {}",
                gate.get("headroom_mib")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                gate.get("min_headroom_mib")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                serde_json::to_string(&gate).unwrap_or_default()
            )));
        }
    }

    // Owned-PID tracking (correction 7/8): every child this session spawns is
    // recorded with pid + name + creation time so cleanup and cancellation
    // act on tracked PIDs only, never on image-name matches.
    let owned_file = cfg.owned_pids_file.as_deref().map(Path::new);

    // Monitor: pid-based (correction 7), started CONCURRENTLY via the spawn
    // hook so it watches the exact owned pid while the child is ALIVE
    // (post-run spawning would miss short runs and could never abort a
    // running child). Run-specific CSV path comes from the config so stale
    // CSVs can never classify this run. Optional threshold overrides flow
    // through for fixture-based abort testing (defaults = final Phase D
    // thresholds in monitor.ps1).
    let monitor_csv = cfg
        .monitor
        .as_ref()
        .and_then(|m| m.get("csv").and_then(Value::as_str).map(Path::new));
    let child_name = Path::new(&argv[0])
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| argv[0].clone());
    let run_label = cfg.name.clone();
    let on_spawn = |pid: u32| {
        if let Some(f) = owned_file {
            let _ = crate::owned::append(
                f,
                &[json!({
                    "id": pid, "name": child_name, "role": cfg.engine,
                    "started_unix": crate::owned::now_unix(), "run": run_label,
                })],
            );
        }
        if let Some(mv) = cfg.monitor.as_ref() {
            let proc_name = mv
                .get("proc")
                .and_then(Value::as_str)
                .unwrap_or("llama-completion");
            let max_min = mv.get("max_minutes").and_then(Value::as_u64).unwrap_or(45);
            let script =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/beast-check/monitor.ps1");
            let mut args: Vec<String> = vec![
                "-NoProfile".into(),
                "-ExecutionPolicy".into(),
                "Bypass".into(),
                "-File".into(),
                script.display().to_string(),
                "-ProcName".into(),
                proc_name.to_string(),
                "-OwnedPid".into(),
                pid.to_string(),
                "-Csv".into(),
                monitor_csv
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                "-IntervalSec".into(),
                "1".into(),
                "-MaxMinutes".into(),
                max_min.to_string(),
            ];
            for (key, param) in [
                ("abort_avail_mb", "AbortAvailMB"),
                ("abort_avail_samples", "AbortAvailSamples"),
                ("abort_commit_pct", "AbortCommitPct"),
                ("abort_commit_samples", "AbortCommitSamples"),
                ("abort_vram_mb", "AbortVramMB"),
                ("abort_vram_samples", "AbortVramSamples"),
            ] {
                if let Some(v) = mv.get(key).and_then(Value::as_u64) {
                    args.push(format!("-{param}"));
                    args.push(v.to_string());
                }
            }
            if let Ok(mc) = std::process::Command::new("powershell")
                .args(&args)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
            {
                if let Some(f) = owned_file {
                    let _ = crate::owned::append(
                        f,
                        &[json!({
                            "id": mc.id(), "name": "powershell", "role": "monitor",
                            "started_unix": crate::owned::now_unix(), "run": run_label,
                        })],
                    );
                }
            }
        }
    };

    let res = runner::run_with_spawn_hook(
        &argv,
        None,
        &env,
        Some(timeout_override.unwrap_or(cfg.timeout_s)),
        logdir,
        &format!("{}-{}", cfg.engine, cfg.name),
        cancel,
        &on_spawn,
    );

    let mut monitor_abort: Option<String> = None;
    let (metrics, raw) = parse(cfg, &res);
    // Correction 4: completion-path load/prompt-eval timings share one
    // interval by construction (llama-context.cpp:1161-1165 overwrites
    // t_load at first eval) -> mark contaminated, keep raw values.
    let mut metrics = metrics;
    if cfg.engine == "llama-completion" {
        if let Some(obj) = metrics.as_object_mut() {
            obj.insert("timings_contaminated".into(), json!(true));
            obj.insert("controlled_comparison_suitable".into(), json!(false));
            obj.insert("contamination_note".into(), json!(
                "load time and prompt-eval time share one interval (llama-context.cpp:1161-1165); unsuitable for controlled PP/load comparisons; raw values preserved"));
        }
    }
    if let Some(csv) = monitor_csv {
        monitor_abort = monitor_abort_reason(csv);
    }
    let state = classify_state(&res, &metrics, monitor_abort.as_deref());
    Ok(Outcome {
        dry_run: false,
        engine_status: status,
        run: Some(res),
        metrics,
        raw,
        state: Some(state),
    })
}

fn parse(cfg: &BenchConfig, res: &RunResult) -> (Value, Value) {
    if res.exit_reason != "completed" {
        return (
            json!({}),
            json!({"parse": format!("skipped: exit_reason={}", res.exit_reason)}),
        );
    }
    let text = match &res.stdout_path {
        Some(p) => std::fs::read_to_string(p).unwrap_or_default(),
        None => String::new(),
    };
    let result: Result<(Value, Value), parsers::EngineUnavailable> = match cfg.engine.as_str() {
        "llama-bench" => parsers::parse_llama_bench_json(&text)
            .map_err(|e| parsers::EngineUnavailable(e.to_string()))
            .map(|rows| {
            let summary = parsers::bench_summary(&rows);
            let raw_rows: Vec<Value> = rows.iter().map(|r| json!({
                "kind": r.kind, "avg_tps": r.avg_tps, "stddev_tps": r.stddev_tps,
                "n_prompt": r.n_prompt, "n_gen": r.n_gen, "raw": r.raw,
            })).collect();
            (summary, json!({"rows": raw_rows}))
        }),
        "llama-server" => {
            let mut lines = Vec::new();
            for line in text.lines() {
                if let Some(t) = parsers::parse_timings_log_line(line) {
                    lines.push(t);
                }
            }
            let mut metrics = serde_json::Map::new();
            for t in &lines {
                metrics.insert(format!("{}_tps", t["kind"]), t["tps"].clone());
                metrics.insert(format!("{}_n_tokens", t["kind"]), t["n_tokens"].clone());
            }
            Ok((Value::Object(metrics), json!({"timing_lines": lines})))
        }
        "llama-completion" => {
            // perf lines go to STDERR (common_perf_print / common/sampling.cpp)
            let text = match &res.stderr_path {
                Some(p) => std::fs::read_to_string(p).unwrap_or_default(),
                None => String::new(),
            };
            let m = parsers::parse_completion_perf(&text);
            Ok((m.clone(), json!({"perf": m})))
        }
        "strata" => Err(parsers::EngineUnavailable(
            "strata output parsing not implemented: no compatible Strata installation has been inspected for output format yet".into(),
        )),
        other => Err(parsers::EngineUnavailable(format!("unknown engine {other}"))),
    };
    match result {
        Ok((m, r)) => (m, r),
        Err(e) => (json!({}), json!({"parse_error": e.to_string()})),
    }
}

/// Explicit run-state model (Phase D runner correction). Three INDEPENDENT
/// axes, per owner correction 2:
///  - process_state: success | failure | unknown | resource-aborted
///    (process execution status only)
///  - metrics_valid: whether parsed throughput/load metrics are usable
///    (inf/NaN/zero-duration/immediate-EOS are invalid)
///  - output_correctness: unverified | verified | incorrect — the runner
///    NEVER sets verified; a zero exit code plus valid throughput does not
///    prove correct inference, and correctness stays "unverified" until a
///    human/agent inspects the captured output.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StateClass {
    pub process_state: &'static str,
    pub process_reason: String,
    pub metrics_valid: bool,
    pub metrics_reason: String,
    pub output_correctness: &'static str,
}

/// Classify a run. `monitor_abort` is the abort reason recorded by THIS run's
/// monitor CSV (run-specific path; stale CSVs cannot contribute).
pub fn classify_state(res: &RunResult, metrics: &Value, monitor_abort: Option<&str>) -> StateClass {
    // metrics validity is independent of process outcome
    let parse_ok = metrics
        .get("parse_ok")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let tg_valid = metrics.get("tg_valid").and_then(Value::as_bool);
    let metrics_valid = parse_ok
        && tg_valid.unwrap_or_else(|| {
            // engines without an explicit tg_valid (llama-bench) need a finite
            // figure somewhere
            metrics
                .get("tg_tps")
                .and_then(Value::as_f64)
                .map(|x| x.is_finite() && x > 0.0)
                .or_else(|| {
                    metrics
                        .get("pp_tps")
                        .and_then(Value::as_f64)
                        .map(|x| x.is_finite() && x > 0.0)
                })
                .unwrap_or(false)
        });
    let metrics_reason = if !parse_ok {
        "no parseable metrics".to_string()
    } else if tg_valid == Some(false) {
        format!(
            "exit=0 but generation invalid: eos_immediate={} tg_valid=false tg_tps_raw={}",
            metrics
                .get("eos_immediate")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            metrics
                .get("tg_tps_raw")
                .and_then(Value::as_str)
                .unwrap_or("null")
        )
    } else if !metrics_valid {
        "metrics not finite/positive".to_string()
    } else {
        String::new()
    };

    let (process_state, process_reason) = if let Some(reason) = monitor_abort {
        ("resource-aborted", reason.to_string())
    } else if res.exit_reason == "spawn_error" {
        (
            "unknown",
            format!("spawn error: {}", res.error.as_deref().unwrap_or("?")),
        )
    } else if res.timed_out {
        ("failure", "timeout".to_string())
    } else if res.cancelled {
        ("failure", "cancelled".to_string())
    } else {
        let rc = res.returncode.unwrap_or(-1);
        if rc != 0 {
            ("failure", format!("exit={rc}"))
        } else if !metrics_valid {
            (
                "failure",
                format!("exit=0 with invalid metrics: {metrics_reason}"),
            )
        } else {
            ("success", String::new())
        }
    };

    StateClass {
        process_state,
        process_reason,
        metrics_valid,
        metrics_reason,
        // correction 2/3: correctness is never auto-verified; EOS-suppression
        // diagnostics do not establish it either.
        output_correctness: "unverified",
    }
}

/// Read the last non-empty abort reason from a monitor CSV (final column).
pub fn monitor_abort_reason(csv: &Path) -> Option<String> {
    let text = std::fs::read_to_string(csv).ok()?;
    // The monitor breaks immediately after writing an abort row, so the abort
    // reason is the LAST row's final column; an empty final column means the
    // run ended without an abort (no stale-row carry-over by construction).
    let mut reason = None;
    for line in text.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if let Some(last) = cols.last() {
            reason = (!last.trim().is_empty()).then(|| last.trim().to_string());
        }
    }
    reason
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg(engine: &str) -> BenchConfig {
        BenchConfig {
            name: "x".into(),
            engine: engine.into(),
            binary: None,
            model_manifest: None,
            model_args: vec![],
            profiles: Default::default(),
            timeout_s: 1.0,
            env: Default::default(),
            notes: String::new(),
            monitor: None,
            projection_gate: None,
            owned_pids_file: None,
            source_path: None,
        }
    }

    #[test]
    fn unknown_engine_rejected() {
        let cfg = test_cfg("llama-bench");
        // llama-bench discovery may succeed on this machine; the strata path
        // must fail cleanly with install diagnostics.
        let mut cfg2 = cfg.clone_struct();
        cfg2.engine = "strata".into();
        let err = run_config(&cfg2, None, None, true, None, None, None).unwrap_err();
        assert!(err.to_string().contains("Strata install status"));
    }

    impl BenchConfig {
        fn clone_struct(&self) -> BenchConfig {
            BenchConfig {
                name: self.name.clone(),
                engine: self.engine.clone(),
                binary: self.binary.clone(),
                model_manifest: self.model_manifest.clone(),
                model_args: self.model_args.clone(),
                profiles: self.profiles.clone(),
                timeout_s: self.timeout_s,
                env: self.env.clone(),
                notes: self.notes.clone(),
                monitor: self.monitor.clone(),
                projection_gate: self.projection_gate.clone(),
                owned_pids_file: self.owned_pids_file.clone(),
                source_path: self.source_path.clone(),
            }
        }
    }

    #[test]
    fn parse_error_captured_not_raised() {
        let cfg = test_cfg("llama-bench");
        let res = RunResult {
            argv: vec![],
            cwd: None,
            pid: None,
            env: Default::default(),
            started_utc: String::new(),
            finished_utc: None,
            duration_s: None,
            returncode: Some(0),
            timed_out: false,
            cancelled: false,
            stdout_path: None,
            stderr_path: None,
            exit_reason: "completed".into(),
            error: None,
            extra: json!({}),
        };
        let (m, raw) = parse(&cfg, &res);
        assert_eq!(m, json!({}));
        // empty stdout => parse error captured, not raised
        assert!(raw.get("parse_error").is_some());
    }

    // ---- state classification (Phase D runner correction) ----

    fn res_with(code: Option<i32>, reason: &str) -> RunResult {
        RunResult {
            argv: vec![],
            cwd: None,
            pid: None,
            env: Default::default(),
            started_utc: String::new(),
            finished_utc: None,
            duration_s: None,
            returncode: code,
            timed_out: false,
            cancelled: false,
            stdout_path: None,
            stderr_path: None,
            exit_reason: reason.into(),
            error: None,
            extra: json!({}),
        }
    }

    #[test]
    fn state_success_requires_valid_metrics() {
        let res = res_with(Some(0), "completed");
        let good = json!({"parse_ok": true, "tg_valid": true, "tg_tps": 2.0});
        let s = classify_state(&res, &good, None);
        assert_eq!(s.process_state, "success");
        assert!(s.metrics_valid);
        // correction 2: correctness is never auto-verified
        assert_eq!(s.output_correctness, "unverified");
    }

    #[test]
    fn state_zero_exit_invalid_metrics_is_failure() {
        let res = res_with(Some(0), "completed");
        let eos = json!({"parse_ok": true, "tg_valid": false, "eos_immediate": true, "tg_tps_raw": "inf"});
        let s = classify_state(&res, &eos, None);
        assert_eq!(s.process_state, "failure");
        assert!(!s.metrics_valid);
        assert!(s.process_reason.contains("invalid"));
    }

    #[test]
    fn state_monitor_abort_wins() {
        let res = res_with(Some(1), "completed");
        let good = json!({"parse_ok": true, "tg_valid": true, "tg_tps": 2.0});
        let s = classify_state(&res, &good, Some("vram_sustained"));
        assert_eq!(s.process_state, "resource-aborted");
        assert_eq!(s.process_reason, "vram_sustained");
    }

    #[test]
    fn state_spawn_error_unknown() {
        let res = res_with(None, "spawn_error");
        let s = classify_state(&res, &json!({}), None);
        assert_eq!(s.process_state, "unknown");
    }

    #[test]
    fn state_nonzero_exit_failure() {
        let res = res_with(Some(3), "completed");
        let good = json!({"parse_ok": true, "tg_valid": true, "tg_tps": 2.0});
        let s = classify_state(&res, &good, None);
        assert_eq!(s.process_state, "failure");
        assert_eq!(s.process_reason, "exit=3");
    }

    #[test]
    fn monitor_abort_reason_reads_last_row() {
        let dir = std::env::temp_dir().join(format!("beast-mon-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("m.csv");
        std::fs::write(&f, "hdr\n1,2\n3,4,vram_sustained\n").unwrap();
        assert_eq!(monitor_abort_reason(&f).as_deref(), Some("vram_sustained"));
        std::fs::write(&f, "hdr\n1,2\n3,4,\n").unwrap();
        assert_eq!(monitor_abort_reason(&f), None);
        std::fs::remove_dir_all(&dir).ok();
    }
}
