//! Metric parsers (port of Python parsers.py).
//!
//! llama-bench JSON field names verified against the pinned source
//! C:\Beast\llama.cpp\tools\llama-bench\llama-bench.cpp get_fields()
//! (:1569-1583) and json_printer (:1770). Server timing-line formats verified
//! against tools/server/server-context.cpp print_timings() (:792-806).

use serde_json::{json, Value};

#[derive(Debug, thiserror::Error)]
pub enum ParseError {
    #[error("no JSON array found in llama-bench output")]
    NoArray,
    #[error("invalid JSON array: {0}")]
    Json(String),
    #[error("llama-bench output: empty or non-list JSON")]
    Empty,
    #[error("record missing numeric avg_ts: {0}")]
    MissingAvg(String),
}

#[derive(Debug, Clone)]
pub struct BenchRow {
    pub kind: String, // "pp" | "tg" | "unknown"
    pub avg_tps: f64,
    pub stddev_tps: Option<f64>,
    pub n_prompt: Option<u64>,
    pub n_gen: Option<u64>,
    pub raw: Value,
}

pub fn parse_llama_bench_json(text: &str) -> Result<Vec<BenchRow>, ParseError> {
    let start = text.find('[').ok_or(ParseError::NoArray)?;
    let end = text.rfind(']').ok_or(ParseError::NoArray)?;
    if end <= start {
        return Err(ParseError::NoArray);
    }
    let records: Value =
        serde_json::from_str(&text[start..=end]).map_err(|e| ParseError::Json(e.to_string()))?;
    let arr = records
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or(ParseError::Empty)?;

    let mut rows = Vec::new();
    for rec in arr {
        let obj = rec.as_object().ok_or(ParseError::Empty)?;
        let n_prompt = obj.get("n_prompt").and_then(Value::as_u64);
        let n_gen = obj.get("n_gen").and_then(Value::as_u64);
        let kind = if n_gen.unwrap_or(0) > 0 {
            "tg"
        } else if n_prompt.unwrap_or(0) > 0 {
            "pp"
        } else {
            "unknown"
        };
        let avg = obj.get("avg_ts").and_then(Value::as_f64).ok_or_else(|| {
            ParseError::MissingAvg(
                obj.get("model_filename")
                    .and_then(Value::as_str)
                    .unwrap_or("?")
                    .to_string(),
            )
        })?;
        rows.push(BenchRow {
            kind: kind.into(),
            avg_tps: avg,
            stddev_tps: obj.get("stddev_ts").and_then(Value::as_f64),
            n_prompt,
            n_gen,
            raw: rec.clone(),
        });
    }
    Ok(rows)
}

pub fn bench_summary(rows: &[BenchRow]) -> Value {
    let mut out = serde_json::Map::new();
    out.insert("pp_tps".into(), Value::Null);
    out.insert("tg_tps".into(), Value::Null);
    out.insert("pp_stddev".into(), Value::Null);
    out.insert("tg_stddev".into(), Value::Null);
    out.insert("rows".into(), serde_json::json!(rows.len()));
    for (kind, key) in [("pp", "pp_tps"), ("tg", "tg_tps")] {
        let vals: Vec<f64> = rows
            .iter()
            .filter(|r| r.kind == kind)
            .map(|r| r.avg_tps)
            .collect();
        if !vals.is_empty() {
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            out.insert(key.into(), serde_json::json!(round3(mean)));
            let stds: Vec<f64> = rows
                .iter()
                .filter(|r| r.kind == kind)
                .filter_map(|r| r.stddev_tps)
                .collect();
            if !stds.is_empty() {
                let smean = stds.iter().sum::<f64>() / stds.len() as f64;
                out.insert(
                    key.replace("_tps", "_stddev"),
                    serde_json::json!(round3(smean)),
                );
            }
        }
    }
    Value::Object(out)
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

const TIMINGS_KEYS: &[&str] = &[
    "prompt_n",
    "prompt_ms",
    "predicted_n",
    "predicted_ms",
    "prompt_per_second",
    "predicted_per_second",
];

pub fn parse_server_response(payload: &Value) -> Value {
    let mut timings = serde_json::Map::new();
    if let Some(t) = payload.get("timings").and_then(Value::as_object) {
        for k in TIMINGS_KEYS {
            if let Some(v) = t.get(*k) {
                timings.insert((*k).to_string(), v.clone());
            }
        }
    }
    let mut draft = serde_json::Map::new();
    let draft_keys = [
        "draft_n_accepted",
        "draft_n_total",
        "draft_ratio",
        "mean_acc_len",
        "n_draft_accepted",
        "n_draft_verif_steps",
    ];
    let containers: Vec<&Value> = std::iter::once(payload)
        .chain(payload.get("slot"))
        .chain(
            payload
                .get("slots")
                .and_then(Value::as_array)
                .map(|a| -> Vec<&Value> { a.iter().collect() })
                .unwrap_or_default(),
        )
        .collect();
    for c in containers {
        for k in draft_keys {
            if let Some(v) = c.get(k).filter(|v| v.is_number()) {
                draft.insert((*k).to_string(), v.clone());
            }
        }
        if !draft.is_empty() {
            break;
        }
    }
    serde_json::json!({ "timings": Value::Object(timings), "draft": Value::Object(draft) })
}

/// Parse llama-server per-request timing log lines (format from pinned
/// server-context.cpp print_timings(), :792-806). Hand-rolled (no regex dep).
pub fn parse_timings_log_line(line: &str) -> Option<Value> {
    const PP_MARKER: &str = "prompt eval time =";
    if let Some(i) = line.find(PP_MARKER) {
        return parse_timings_tail(&line[i + PP_MARKER.len()..], "pp");
    }
    let trimmed = line.trim_start();
    if trimmed.starts_with("eval time =") && !line.contains("prompt eval time") {
        return parse_timings_tail(&trimmed["eval time =".len()..], "tg");
    }
    None
}

fn parse_timings_tail(rest: &str, kind: &str) -> Option<Value> {
    // Format: " =  1182.00 ms /   512 tokens (    2.31 ms per token,   433.16 tokens per second)"
    let rest = rest.trim_start().trim_start_matches('=').trim_start();
    let ms: f64 = rest.split_whitespace().next()?.parse().ok()?;
    let after_ms = rest.split_once(" ms")?.1;
    // after_ms looks like " /   512 tokens (    2.31 ms per token, 433.16 tokens per second)"
    let tokens: u64 = after_ms.split_whitespace().nth(1)?.parse().ok()?;
    let tps_part = after_ms.split_once("tokens per second")?.0;
    // last number before "tokens per second"
    let tps: f64 = tps_part.split_whitespace().last()?.parse().ok()?;
    Some(serde_json::json!({
        "kind": kind, "ms": ms, "n_tokens": tokens, "tps": tps
    }))
}

/// Parse llama-completion/llama-cli perf lines (common_perf_print, written
/// to STDERR). Format verified against the pinned source
/// common/sampling.cpp:593-600 and the Phase D artifacts
/// (results/phase-d/dist-smoke.err, dist-resident-experts.log):
///   "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)"
///   "eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)"
///   "load time = %10.2f ms"
/// Throughput tokens may be "inf" (0-duration) — recorded as non-finite and
/// flagged invalid; callers must never treat inf/NaN/zero-duration generation
/// as valid TG.
pub fn parse_completion_perf(text: &str) -> Value {
    let mut load_ms: Option<f64> = None;
    let mut pp_ms: Option<f64> = None;
    let mut pp_n: Option<u64> = None;
    let mut pp_tps: Option<f64> = None;
    let mut tg_ms: Option<f64> = None;
    let mut tg_runs: Option<u64> = None;
    let mut tg_tps: Option<f64> = None;
    let mut tg_tps_raw: Option<String> = None;
    for line in text.lines() {
        if let Some(rest) = line.find("load time =").map(|i| &line[i..]) {
            if let Some(v) = parse_leading_float(&rest["load time =".len()..]) {
                load_ms = Some(v);
            }
        }
        if let Some(rest) = line.find("prompt eval time =").map(|i| &line[i..]) {
            let rest = &rest["prompt eval time =".len()..];
            if let Some(v) = parse_leading_float(rest) {
                pp_ms = Some(v);
            }
            // "/ N tokens ("
            if let Some(after) = rest.split_once("/ ").map(|(_, b)| b) {
                pp_n = after.split_whitespace().next().and_then(|s| s.parse().ok());
            }
            if let Some(tps) = parse_trailing_tps(rest) {
                pp_tps = tps.value;
            }
        }
        // NOTE: perf lines carry a log prefix ("0.00.002 I common_perf_print:
        //        eval time = ..."), so match by substring, not prefix.
        if let Some(i) = line.find("eval time =") {
            if !line.contains("prompt eval time") {
                let rest = &line[i + "eval time =".len()..];
                if let Some(v) = parse_leading_float(rest) {
                    tg_ms = Some(v);
                }
                if let Some(after) = rest.split_once("/ ").map(|(_, b)| b) {
                    tg_runs = after.split_whitespace().next().and_then(|s| s.parse().ok());
                }
                if let Some(tps) = parse_trailing_tps(rest) {
                    // non-finite ("inf"/"nan") throughput is recorded raw but
                    // never as a numeric value: callers must not treat it as TG
                    tg_tps = tps.value.filter(|v| v.is_finite());
                    tg_tps_raw = Some(tps.raw);
                }
            }
        }
    }
    let finite = |v: Option<f64>| v.map(|x| x.is_finite() && x > 0.0).unwrap_or(false);
    let tg_valid = finite(tg_tps)
        && tg_ms.map(|m| m > 0.0).unwrap_or(false)
        && tg_runs.map(|r| r > 1).unwrap_or(false);
    let eos_immediate = tg_runs.map(|r| r <= 1).unwrap_or(false);
    json!({
        "parse_ok": load_ms.is_some() || pp_ms.is_some() || tg_ms.is_some(),
        "load_ms": load_ms,
        "pp_ms": pp_ms, "pp_n": pp_n, "pp_tps": pp_tps,
        "tg_ms": tg_ms, "tg_runs": tg_runs,
        "tg_tps": tg_tps, "tg_tps_raw": tg_tps_raw,
        "tg_valid": tg_valid, "eos_immediate": eos_immediate,
    })
}

struct TpsParse {
    value: Option<f64>,
    raw: String,
}

fn parse_trailing_tps(rest: &str) -> Option<TpsParse> {
    // "... tokens per second)" — take the last whitespace token before ')'
    let idx = rest.find("tokens per second")?;
    let head = &rest[..idx];
    let raw = head.split_whitespace().last()?.to_string();
    let value = raw.parse::<f64>().ok();
    Some(TpsParse { value, raw })
}

fn parse_leading_float(s: &str) -> Option<f64> {
    let s = s.trim_start();
    let end = s.find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+'))?;
    s[..end].parse::<f64>().ok()
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct EngineUnavailable(pub String);

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture_stdout() -> String {
        let records = json!([
            {
                "build_commit": "TESTNOTACOMMIT", "cpu_info": "FakeCPU (test fixture)",
                "gpu_info": "FakeGPU (test fixture)", "backends": "CUDA",
                "model_filename": "fake-model.gguf", "model_type": "TESTM",
                "n_batch": 2048, "n_ubatch": 512, "n_threads": 8,
                "type_k": "f16", "type_v": "f16", "n_gpu_layers": 99, "n_cpu_moe": 0,
                "split_mode": "layer", "load_mode": "auto", "lazy_mode": "auto",
                "n_prompt": 512, "n_gen": 0, "n_depth": 0,
                "avg_ns": 1000000, "stddev_ns": 10000, "avg_ts": 500.0, "stddev_ts": 5.0,
                "samples_ns": [1000000, 1000100], "samples_ts": [1, 2]
            },
            {
                "build_commit": "TESTNOTACOMMIT", "cpu_info": "FakeCPU (test fixture)",
                "gpu_info": "FakeGPU (test fixture)", "backends": "CUDA",
                "model_filename": "fake-model.gguf", "model_type": "TESTM",
                "n_batch": 2048, "n_ubatch": 512, "n_threads": 8,
                "type_k": "f16", "type_v": "f16", "n_gpu_layers": 99, "n_cpu_moe": 0,
                "split_mode": "layer", "load_mode": "auto", "lazy_mode": "auto",
                "n_prompt": 0, "n_gen": 128, "n_depth": 0,
                "avg_ns": 40000000, "stddev_ns": 400000, "avg_ts": 25.0, "stddev_ts": 0.25,
                "samples_ns": [40000000], "samples_ts": [1]
            }
        ]);
        format!(
            "ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8191 MiB):\n  Device 0: FakeGPU, compute capability 7.5\n{records}"
        )
    }

    #[test]
    fn parses_fixture() {
        let rows = parse_llama_bench_json(&fixture_stdout()).unwrap();
        assert_eq!(rows.len(), 2);
        let pp: Vec<_> = rows.iter().filter(|r| r.kind == "pp").collect();
        let tg: Vec<_> = rows.iter().filter(|r| r.kind == "tg").collect();
        assert_eq!(pp.len(), 1);
        assert_eq!(tg.len(), 1);
        assert!((pp[0].avg_tps - 500.0).abs() < 1e-9);
        assert!((tg[0].avg_tps - 25.0).abs() < 1e-9);
        assert!((tg[0].stddev_tps.unwrap() - 0.25).abs() < 1e-9);
        assert_eq!(pp[0].n_prompt, Some(512));
        assert_eq!(tg[0].n_gen, Some(128));
    }

    #[test]
    fn summary_separates_pp_tg() {
        let rows = parse_llama_bench_json(&fixture_stdout()).unwrap();
        let s = bench_summary(&rows);
        assert!((s["pp_tps"].as_f64().unwrap() - 500.0).abs() < 1e-9);
        assert!((s["tg_tps"].as_f64().unwrap() - 25.0).abs() < 1e-9);
        assert_eq!(s["rows"], 2);
    }

    #[test]
    fn banner_lines_tolerated() {
        assert!(parse_llama_bench_json(&fixture_stdout()).is_ok());
    }

    #[test]
    fn no_json_raises() {
        assert!(matches!(
            parse_llama_bench_json("error: no model"),
            Err(ParseError::NoArray)
        ));
    }

    #[test]
    fn empty_array_raises() {
        assert!(matches!(
            parse_llama_bench_json("[]"),
            Err(ParseError::Empty)
        ));
    }

    #[test]
    fn missing_avg_ts_raises() {
        assert!(matches!(
            parse_llama_bench_json(r#"[{"n_prompt": 1, "n_gen": 0}]"#),
            Err(ParseError::MissingAvg(_))
        ));
    }

    #[test]
    fn timings_extracted() {
        let payload = json!({
            "timings": {
                "prompt_n": 512, "prompt_ms": 1200.0,
                "predicted_n": 128, "predicted_ms": 5000.0,
                "prompt_per_second": 426.7, "predicted_per_second": 25.6,
                "unknown_field": "ignored"
            }
        });
        let out = parse_server_response(&payload);
        assert!((out["timings"]["predicted_per_second"].as_f64().unwrap() - 25.6).abs() < 1e-9);
        assert!(out["timings"].get("unknown_field").is_none());
    }

    #[test]
    fn draft_stats_extracted() {
        let payload = json!({"draft_n_accepted": 90, "draft_n_total": 100, "draft_ratio": 0.9});
        let out = parse_server_response(&payload);
        assert_eq!(out["draft"]["draft_n_accepted"], 90);
        assert!((out["draft"]["draft_ratio"].as_f64().unwrap() - 0.9).abs() < 1e-9);
    }

    #[test]
    fn empty_payload() {
        let out = parse_server_response(&json!({}));
        assert_eq!(out["timings"], json!({}));
        assert_eq!(out["draft"], json!({}));
    }

    #[test]
    fn timing_log_lines() {
        let pp_line = "prompt eval time =    1182.00 ms /   512 tokens (    2.31 ms per token,   433.16 tokens per second)";
        let m = parse_timings_log_line(pp_line).unwrap();
        assert_eq!(m["kind"], "pp");
        assert!((m["tps"].as_f64().unwrap() - 433.16).abs() < 1e-9);
        assert_eq!(m["n_tokens"], 512);
        let tg_line = "       eval time =    5000.00 ms /   128 tokens (   39.06 ms per token,    25.60 tokens per second)";
        let m = parse_timings_log_line(tg_line).unwrap();
        assert_eq!(m["kind"], "tg");
        assert!((m["tps"].as_f64().unwrap() - 25.60).abs() < 1e-9);
    }

    #[test]
    fn timing_log_line_nomatch() {
        assert!(parse_timings_log_line("hello world").is_none());
    }

    // Fixture lines taken from the Phase D artifacts (results/phase-d/
    // dist-smoke.err and dist-resident-experts.log), trimmed to perf lines.
    #[test]
    fn completion_perf_valid() {
        let text = "0.00.000 I common_perf_print:        load time =   80204.04 ms\n\
                    0.00.001 I common_perf_print: prompt eval time =   80202.38 ms /   227 tokens (  353.31 ms per token,     2.83 tokens per second)\n\
                    0.00.002 I common_perf_print:        eval time =   22595.68 ms /    31 runs   (  728.89 ms per token,     1.37 tokens per second)\n";
        let m = parse_completion_perf(text);
        assert_eq!(m["parse_ok"], true);
        assert!((m["load_ms"].as_f64().unwrap() - 80204.04).abs() < 0.01);
        assert_eq!(m["pp_n"], 227);
        assert!((m["tg_tps"].as_f64().unwrap() - 1.37).abs() < 0.001);
        assert_eq!(m["tg_runs"], 31);
        assert_eq!(m["tg_valid"], true);
        assert_eq!(m["eos_immediate"], false);
    }

    #[test]
    fn completion_perf_immediate_eos_invalid() {
        // dist-resident-experts.log: 1 run, 0.00 ms, inf tokens/s
        let text = "0.00.000 I common_perf_print:        load time =    9984.38 ms\n\
                    0.00.001 I common_perf_print: prompt eval time =    9983.98 ms /    10 tokens (  998.40 ms per token,     1.00 tokens per second)\n\
                    0.00.002 I common_perf_print:        eval time =       0.00 ms /     1 runs   (    0.00 ms per token,      inf tokens per second)\n";
        let m = parse_completion_perf(text);
        assert_eq!(m["parse_ok"], true);
        assert_eq!(m["eos_immediate"], true);
        assert_eq!(m["tg_valid"], false);
        assert_eq!(m["tg_tps_raw"], "inf");
        assert!(m["tg_tps"].is_null());
    }

    #[test]
    fn completion_perf_no_metrics() {
        let m = parse_completion_perf("some unrelated stderr output\n");
        assert_eq!(m["parse_ok"], false);
        assert_eq!(m["tg_valid"], false);
    }
}
