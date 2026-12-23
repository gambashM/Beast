//! Beast M4: split / bounce / RTT anatomy analyzer.
//!
//! Ingests a PAIR of telemetry captures from one run - the scheduler JSONL
//! (`<base>.sched.jsonl`, M2-2) and the RPC JSONL (`<base>.rpc.jsonl`, M2-1) -
//! and reports the per-token graph anatomy that M4 attacks:
//!
//!   * `splits_per_tok`            - sched splits per decode graph pass
//!   * `transitions_per_tok`       - adjacent device changes in the split sequence
//!   * `rpc_cpu_bounces_per_tok`   - the `RPC0 <-> CPU` subset (the §2b killer)
//!   * `rpc_transfers_per_tok` - GET_TENSOR / SET_TENSOR / GRAPH_COMPUTE /
//!     GRAPH_RECOMPUTE / LOAD_TENSOR request counts
//!   * `rpc_rtt_ms_per_tok`        - RPC round-trip time per token
//!   * `rpc_rtt_pct_of_wall`       - RTT share of wall time (needs --wall-s)
//!
//! Semantics notes (honest, never fabricated):
//!   * `sched_summary.n_splits` / `splits[]` describe the LAST recorded graph
//!     pass (the native emitter keeps `last_splits`); per-token values assume
//!     one sched pass per decode token (steady state) and are reported as
//!     such in `notes`. `split_events` / `compute_submits` are run-cumulative
//!     and printed for sanity (`passes_per_tok` when --tokens is given).
//!   * Per-token normalization and RTT% require `--tokens` / `--wall-s`;
//!     missing inputs yield `null`, never zero-filled guesses.
//!   * `--compare <baseline>` resolves a baseline capture dir or prefix
//!     (`<p>.sched.jsonl` + `<p>.rpc.jsonl`, tolerating the real-world
//!     `tel.jsonl.rpc.jsonl` double-suffix naming) and prints a compact
//!     before/after delta table.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::telemetry::{self, RpcCommandStat, RpcRtt, RpcTelemetry, SchedSplit, SchedTelemetry};

/// Commands whose request counts form the per-token transfer anatomy.
const TRANSFER_CMDS: [&str; 5] = [
    "GET_TENSOR",
    "SET_TENSOR",
    "GRAPH_COMPUTE",
    "GRAPH_RECOMPUTE",
    "LOAD_TENSOR",
];

#[derive(Debug, Clone)]
pub struct AnatomyOptions {
    /// Decode tokens for the run (from -n / the timing log). None => per-tok
    /// fields are null (totals still reported).
    pub tokens: Option<i64>,
    /// Wall time of the run in seconds (from the timing log). None =>
    /// rpc_rtt_pct_of_wall is null.
    pub wall_s: Option<f64>,
    /// The RPC device name to count bounces against (default "RPC0").
    pub rpc_device: String,
}

impl Default for AnatomyOptions {
    fn default() -> Self {
        Self {
            tokens: None,
            wall_s: None,
            rpc_device: "RPC0".to_string(),
        }
    }
}

/// Count adjacent device transitions + the RPC<->CPU bounce subset in a split
/// sequence. Returns (total_transitions, rpc_cpu_bounces, directed pair counts).
pub fn analyze_splits(splits: &[SchedSplit], rpc_device: &str) -> (i64, i64, Vec<(String, i64)>) {
    let mut transitions = 0i64;
    let mut rpc_cpu = 0i64;
    let mut pairs: Vec<(String, i64)> = Vec::new();
    for w in splits.windows(2) {
        if w[0].device == w[1].device {
            continue;
        }
        transitions += 1;
        let is_rpc_cpu = (w[0].device == rpc_device && w[1].device == "CPU")
            || (w[0].device == "CPU" && w[1].device == rpc_device);
        if is_rpc_cpu {
            rpc_cpu += 1;
        }
        let key = format!("{}->{}", w[0].device, w[1].device);
        match pairs.iter_mut().find(|(k, _)| *k == key) {
            Some((_, c)) => *c += 1,
            None => pairs.push((key, 1)),
        }
    }
    (transitions, rpc_cpu, pairs)
}

fn cmd_req(commands: &[RpcCommandStat], cmd: &str) -> i64 {
    commands
        .iter()
        .find(|c| c.cmd == cmd)
        .map(|c| c.req)
        .unwrap_or(0)
}

/// Compute the anatomy report from already-ingested typed telemetry.
pub fn anatomy_from_typed(
    sched: &SchedTelemetry,
    rpc: &RpcTelemetry,
    opts: &AnatomyOptions,
) -> Value {
    let mut notes: Vec<Value> = Vec::new();
    let summary = sched.summary.as_ref();
    let n_splits = summary.map(|s| s.n_splits).unwrap_or(0);
    let splits: &[SchedSplit] = summary.map(|s| s.splits.as_slice()).unwrap_or(&[]);

    let (transitions, rpc_cpu, pairs) = analyze_splits(splits, &opts.rpc_device);

    let device_sequence: Vec<&str> = splits.iter().map(|s| s.device.as_str()).collect();

    if summary.is_none() {
        notes.push(json!(
            "no sched_summary record - split metrics unavailable (null, not zero)"
        ));
    }
    notes.push(json!(
        "splits_per_tok / transitions_per_tok / rpc_cpu_bounces_per_tok are SINGLE-GRAPH \
         (last recorded graph pass) counts, matching each other's semantics: in steady-state \
         decode one sched pass ~= one token, so they are NOT divided by --tokens. They \
         assume the last graph is representative of decode; check passes_per_tok + \
         split_events for sanity."
    ));
    notes.push(json!(
        "bounce/transition counts are DIRECTED per-graph device changes; a per-layer \
         CPU->RPC0->CPU round trip counts as 2 (the archived M2 §2b '32x bounces' \
         counted per-layer round trips, so divide directed counts by ~2 to compare)"
    ));
    notes.push(json!(
        "rpc_rtt_total_ms and the per-token transfer counts (SET_TENSOR/GET_TENSOR) are \
         RUN TOTALS normalized by --tokens: when telemetry covers startup + inference they \
         include the initial weight-load RPCs (hundreds of SET_TENSORs during model load), \
         inflating SET_TENSOR_per_tok vs the steady-state decode value"
    ));

    // RPC per-command transfer counts (run totals; per-tok when tokens known).
    let mut transfers_total = serde_json::Map::new();
    let mut transfers_per_tok = serde_json::Map::new();
    for cmd in TRANSFER_CMDS {
        let req = cmd_req(&rpc.commands, cmd);
        transfers_total.insert(cmd.to_string(), json!(req));
        transfers_per_tok.insert(
            cmd.to_string(),
            match opts.tokens {
                Some(t) if t > 0 => json!((req as f64) / (t as f64)),
                _ => Value::Null,
            },
        );
    }

    let rtt: Option<&RpcRtt> = rpc.rtt.as_ref();
    let rtt_total_ms = rtt.map(|r| (r.sum_ns as f64) / 1e6);
    let rtt_ms_per_tok = match (rtt, opts.tokens) {
        (Some(r), Some(t)) if t > 0 => Some((r.sum_ns as f64) / 1e6 / (t as f64)),
        _ => None,
    };
    let rtt_pct_of_wall = match (rtt, opts.wall_s) {
        (Some(r), Some(w)) if w > 0.0 => Some((r.sum_ns as f64) / (w * 1e9) * 100.0),
        _ => None,
    };
    if rtt_pct_of_wall.is_none() && rtt.is_some() {
        notes.push(json!(
            "rpc_rtt_pct_of_wall null: --wall-s not provided (never fabricated)"
        ));
    }

    let passes_per_tok = match (summary.map(|s| s.compute_submits), opts.tokens) {
        (Some(cs), Some(t)) if t > 0 => Some(cs as f64 / t as f64),
        _ => None,
    };

    // Per-GRAPH (steady-state per-token) structural metrics: single-graph
    // counts, NOT divided by --tokens (match splits_per_tok semantics).
    let structural = |v: i64| -> Value {
        if summary.is_some() {
            json!(v)
        } else {
            Value::Null
        }
    };

    json!({
        "rpc_device": opts.rpc_device,
        "tokens": opts.tokens,
        "wall_s": opts.wall_s,
        "splits_per_tok": if summary.is_some() { json!(n_splits) } else { Value::Null },
        "n_splits_last_graph": n_splits,
        "split_events": summary.map(|s| s.split_events),
        "compute_submits": summary.map(|s| s.compute_submits),
        "passes_per_tok": passes_per_tok,
        "transitions_per_tok": structural(transitions),
        "transitions_last_graph": transitions,
        "rpc_cpu_bounces_per_tok": structural(rpc_cpu),
        "rpc_cpu_bounces_last_graph": rpc_cpu,
        "transitions_by_pair": pairs.iter().map(|(k, c)| json!({ "pair": k, "count": c })).collect::<Vec<_>>(),
        "device_sequence": device_sequence,
        "rpc_transfers_total": Value::Object(transfers_total),
        "rpc_transfers_per_tok": Value::Object(transfers_per_tok),
        "rpc_rtt_total_ms": rtt_total_ms,
        "rpc_rtt_ms_per_tok": rtt_ms_per_tok,
        "rpc_rtt_pct_of_wall": rtt_pct_of_wall,
        "sched_present": sched.present,
        "rpc_present": rpc.present,
        "notes": notes,
    })
}

/// Load + ingest a capture pair from explicit sched/rpc paths.
pub fn anatomy_from_files(
    sched_path: &Path,
    rpc_path: &Path,
    opts: &AnatomyOptions,
) -> Result<Value, String> {
    let sched_text = std::fs::read_to_string(sched_path)
        .map_err(|e| format!("cannot read sched {}: {e}", sched_path.display()))?;
    let rpc_text = std::fs::read_to_string(rpc_path)
        .map_err(|e| format!("cannot read rpc {}: {e}", rpc_path.display()))?;
    let sched = telemetry::ingest_sched(&sched_text)?;
    let rpc = telemetry::ingest_rpc(&rpc_text)?;
    Ok(anatomy_from_typed(&sched, &rpc, opts))
}

/// Resolve a `--compare` baseline (directory or prefix) into (sched, rpc) paths.
/// Tolerates the real capture naming `<base>.rpc.jsonl` / `<base>.sched.jsonl`
/// (where `<base>` itself may end in `.jsonl`, e.g. `tel.jsonl.rpc.jsonl`).
pub fn resolve_capture_pair(baseline: &Path) -> Result<(PathBuf, PathBuf), String> {
    if baseline.is_dir() {
        let mut scheds: Vec<PathBuf> = Vec::new();
        let mut rpcs: Vec<PathBuf> = Vec::new();
        for entry in
            std::fs::read_dir(baseline).map_err(|e| format!("{}: {e}", baseline.display()))?
        {
            let p = entry.map_err(|e| e.to_string())?.path();
            let name = p
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            if name.ends_with(".sched.jsonl") {
                scheds.push(p);
            } else if name.ends_with(".rpc.jsonl") {
                rpcs.push(p);
            }
        }
        scheds.sort();
        rpcs.sort();
        if scheds.len() == 1 && rpcs.len() == 1 {
            return Ok((scheds.remove(0), rpcs.remove(0)));
        }
        return Err(format!(
            "baseline dir {} must contain exactly one *.sched.jsonl + one *.rpc.jsonl \
             (found {} sched, {} rpc)",
            baseline.display(),
            scheds.len(),
            rpcs.len()
        ));
    }
    // prefix or single file
    let s = baseline.to_string_lossy().into_owned();
    if s.ends_with(".rpc.jsonl") {
        let sched = PathBuf::from(s.replace(".rpc.jsonl", ".sched.jsonl"));
        if !sched.is_file() {
            return Err(format!(
                "baseline rpc given but sched sibling missing: {}",
                sched.display()
            ));
        }
        return Ok((sched, baseline.to_path_buf()));
    }
    if s.ends_with(".sched.jsonl") {
        let rpc = PathBuf::from(s.replace(".sched.jsonl", ".rpc.jsonl"));
        if !rpc.is_file() {
            return Err(format!(
                "baseline sched given but rpc sibling missing: {}",
                rpc.display()
            ));
        }
        return Ok((baseline.to_path_buf(), rpc));
    }
    // bare prefix
    let sched = PathBuf::from(format!("{s}.sched.jsonl"));
    let rpc = PathBuf::from(format!("{s}.rpc.jsonl"));
    if !sched.is_file() || !rpc.is_file() {
        return Err(format!(
            "baseline prefix {} resolved to missing files: {} / {}",
            baseline.display(),
            sched.display(),
            rpc.display()
        ));
    }
    Ok((sched, rpc))
}

/// Compact before/after delta table (text rows + json). Metrics: splits,
/// transitions, RPC<->CPU bounces, the 5 transfer commands, RTT ms/tok, RTT %.
pub fn compare_anatomy(baseline: &Value, current: &Value) -> Value {
    let mut rows = Vec::new();
    let mut push_row = |name: &str, b: Value, c: Value| {
        let (delta, pct) = match (b.as_f64(), c.as_f64()) {
            (Some(bv), Some(cv)) => {
                let d = cv - bv;
                let p = if bv != 0.0 {
                    d / bv.abs() * 100.0
                } else {
                    f64::NAN
                };
                (Some(d), if p.is_nan() { None } else { Some(p) })
            }
            _ => (None, None),
        };
        rows.push(json!({
            "metric": name,
            "baseline": b,
            "current": c,
            "delta": delta,
            "delta_pct": pct,
        }));
    };

    for key in [
        "splits_per_tok",
        "transitions_per_tok",
        "rpc_cpu_bounces_per_tok",
        "rpc_rtt_ms_per_tok",
        "rpc_rtt_pct_of_wall",
    ] {
        push_row(
            key,
            baseline.get(key).cloned().unwrap_or(Value::Null),
            current.get(key).cloned().unwrap_or(Value::Null),
        );
    }
    for cmd in TRANSFER_CMDS {
        let b = baseline
            .get("rpc_transfers_per_tok")
            .and_then(|v| v.get(cmd))
            .cloned()
            .unwrap_or(Value::Null);
        let c = current
            .get("rpc_transfers_per_tok")
            .and_then(|v| v.get(cmd))
            .cloned()
            .unwrap_or(Value::Null);
        // Fall back to totals when per-tok is null on either side.
        let (b, c) = if b.is_null() && c.is_null() {
            (
                baseline
                    .get("rpc_transfers_total")
                    .and_then(|v| v.get(cmd))
                    .cloned()
                    .unwrap_or(Value::Null),
                current
                    .get("rpc_transfers_total")
                    .and_then(|v| v.get(cmd))
                    .cloned()
                    .unwrap_or(Value::Null),
            )
        } else {
            (b, c)
        };
        push_row(&format!("{cmd}_per_tok"), b, c);
    }

    json!({ "compare_rows": rows })
}

/// Format the compare table as aligned text rows for stdout.
pub fn format_compare_table(cmp: &Value) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{:<28} {:>14} {:>14} {:>14} {:>9}\n",
        "metric", "baseline", "current", "delta", "d%"
    ));
    if let Some(rows) = cmp.get("compare_rows").and_then(Value::as_array) {
        for r in rows {
            let fmt = |v: &Value| -> String {
                match v.as_f64() {
                    Some(f) => format!("{:.2}", f),
                    None => "-".to_string(),
                }
            };
            let pct = match r.get("delta_pct").and_then(Value::as_f64) {
                Some(p) if p.is_finite() => format!("{:+.1}%", p),
                _ => "-".to_string(),
            };
            out.push_str(&format!(
                "{:<28} {:>14} {:>14} {:>14} {:>9}\n",
                r.get("metric").and_then(Value::as_str).unwrap_or("?"),
                fmt(r.get("baseline").unwrap_or(&Value::Null)),
                fmt(r.get("current").unwrap_or(&Value::Null)),
                fmt(r.get("delta").unwrap_or(&Value::Null)),
                pct
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sched_fixture() -> String {
        // Two decode-ish passes recorded; LAST graph = the CPU<->RPC0 bounce
        // pattern: CUDA0 layers, then 3x RPC0<->CPU bounces, then output on
        // RPC0. splits[] devices: CUDA0, CPU, RPC0, CPU, RPC0, CPU, RPC0.
        // Transitions = 6, RPC0<->CPU = 4 (CPU->RPC0 twice? count: CUDA0->CPU
        // 1, CPU->RPC0 1(rc), RPC0->CPU 1(rc), CPU->RPC0 1(rc), RPC0->CPU
        // 1(rc), CPU->RPC0 1(rc) => 6 transitions, 5 rpc-cpu... adjust below
        // in assertions instead of hardcoding here.
        r#"{"schema":1,"kind":"sched_summary","node":"WIN","ts":"x","t_us":1,"split_events":2,"n_splits":7,"n_copies":3,"n_nodes":100,"devices":["CUDA0","CPU","RPC0"],"splits":[{"backend_id":0,"device":"CUDA0","i_start":0,"i_end":10,"n_nodes":10},{"backend_id":2,"device":"CPU","i_start":10,"i_end":20,"n_nodes":10},{"backend_id":1,"device":"RPC0","i_start":20,"i_end":30,"n_nodes":10},{"backend_id":2,"device":"CPU","i_start":30,"i_end":40,"n_nodes":10},{"backend_id":1,"device":"RPC0","i_start":40,"i_end":50,"n_nodes":10},{"backend_id":2,"device":"CPU","i_start":50,"i_end":60,"n_nodes":10},{"backend_id":1,"device":"RPC0","i_start":60,"i_end":100,"n_nodes":40}],"compute_submits":8,"compute_syncs":8,"submission_ns_total":2000,"sync_wait_ns_total":500}
{"schema":1,"kind":"sched_compute","node":"WIN","ts":"x","t_us":2,"submission_ns":1000,"sync_wait_ns":250}"#
            .to_string()
    }

    fn rpc_fixture(tokens_hits: i64) -> String {
        format!(
            r#"{{"schema":1,"kind":"rpc_header","node":"WIN","run_id":1,"conn_id":1,"ts":"x","t_us":1,"endpoint":"127.0.0.1:1","detail":false}}
{{"schema":1,"kind":"rpc_summary","node":"WIN","run_id":1,"conn_id":1,"ts":"x","t_us":2,"requests":20,"responses":20,"bytes_sent":200,"bytes_recv":100,"payload_sent":0,"protocol_overhead_bytes":340,"errors":0,"connections":1,"reconnects":0,"tensor_upload_bytes":0,"tensor_download_bytes":0,"graph_compute":0,"copy_tensor":0,"load_tensor_hits":{tokens_hits},"load_tensor_misses":0,"local_bytes_loaded":0}}
{{"schema":1,"kind":"rpc_commands","node":"WIN","run_id":1,"conn_id":1,"ts":"x","t_us":3,"commands":[{{"cmd":"GET_TENSOR","req":6,"rsp":6,"req_bytes":60,"rsp_bytes":60,"errors":0}},{{"cmd":"SET_TENSOR","req":2,"rsp":2,"req_bytes":20,"rsp_bytes":20,"errors":0}},{{"cmd":"GRAPH_COMPUTE","req":3,"rsp":3,"req_bytes":30,"rsp_bytes":30,"errors":0}},{{"cmd":"GRAPH_RECOMPUTE","req":5,"rsp":5,"req_bytes":50,"rsp_bytes":50,"errors":0}},{{"cmd":"LOAD_TENSOR","req":{tokens_hits},"rsp":{tokens_hits},"req_bytes":90,"rsp_bytes":9,"errors":0}}]}}
{{"schema":1,"kind":"rpc_rtt","node":"WIN","run_id":1,"conn_id":1,"ts":"x","t_us":4,"count":20,"sum_ns":2000000000,"max_ns":200000000,"min_ns":1000000,"avg_ns":100000000,"buckets_ns":{{}}}}"#
        )
    }

    #[test]
    fn split_transition_and_bounce_counting() {
        let splits: Vec<SchedSplit> = ["CUDA0", "CPU", "RPC0", "CPU", "RPC0"]
            .iter()
            .enumerate()
            .map(|(i, d)| SchedSplit {
                backend_id: 0,
                device: d.to_string(),
                i_start: i as i64,
                i_end: i as i64 + 1,
                n_nodes: 1,
            })
            .collect();
        let (transitions, rpc_cpu, pairs) = analyze_splits(&splits, "RPC0");
        assert_eq!(transitions, 4); // every adjacent pair differs
        assert_eq!(rpc_cpu, 3); // CPU->RPC0, RPC0->CPU, CPU->RPC0
        assert!(pairs.iter().any(|(k, c)| k == "CPU->RPC0" && *c == 2));
        assert!(pairs.iter().any(|(k, c)| k == "RPC0->CPU" && *c == 1));
        assert!(pairs.iter().any(|(k, c)| k == "CUDA0->CPU" && *c == 1));
    }

    #[test]
    fn anatomy_from_fixtures() {
        let sched = telemetry::ingest_sched(&sched_fixture()).unwrap();
        let rpc = telemetry::ingest_rpc(&rpc_fixture(3)).unwrap();
        let opts = AnatomyOptions {
            tokens: Some(4),
            wall_s: Some(10.0),
            rpc_device: "RPC0".to_string(),
        };
        let v = anatomy_from_typed(&sched, &rpc, &opts);
        assert_eq!(v["splits_per_tok"], 7);
        assert_eq!(v["transitions_last_graph"], 6);
        // fixture devices: CUDA0 CPU RPC0 CPU RPC0 CPU RPC0 -> 6 transitions,
        // RPC0<->CPU pairs: CPU->RPC0 x3? count: (CUDA0,CPU)=no, (CPU,RPC0)=yes,
        // (RPC0,CPU)=yes, (CPU,RPC0)=yes, (RPC0,CPU)=yes, (CPU,RPC0)=yes => 5
        assert_eq!(v["rpc_cpu_bounces_last_graph"], 5);
        // per-graph metrics are NOT divided by --tokens (steady-state decode:
        // one graph pass ~= one token; matches splits_per_tok semantics)
        assert_eq!(v["transitions_per_tok"], 6);
        assert_eq!(v["rpc_cpu_bounces_per_tok"], 5);
        assert_eq!(v["rpc_transfers_total"]["GET_TENSOR"], 6);
        assert_eq!(v["rpc_transfers_total"]["LOAD_TENSOR"], 3);
        assert_eq!(v["rpc_transfers_per_tok"]["GET_TENSOR"], 1.5);
        assert_eq!(v["rpc_rtt_total_ms"], 2000.0);
        assert_eq!(v["rpc_rtt_ms_per_tok"], 500.0);
        assert_eq!(v["rpc_rtt_pct_of_wall"], 20.0);
        assert_eq!(v["passes_per_tok"], 2.0); // compute_submits 8 / 4 tokens
    }

    #[test]
    fn missing_tokens_yields_nulls_not_zeros() {
        let sched = telemetry::ingest_sched(&sched_fixture()).unwrap();
        let rpc = telemetry::ingest_rpc(&rpc_fixture(0)).unwrap();
        let v = anatomy_from_typed(&sched, &rpc, &AnatomyOptions::default());
        assert!(v["rpc_rtt_pct_of_wall"].is_null());
        assert!(v["rpc_rtt_ms_per_tok"].is_null());
        assert_eq!(v["rpc_transfers_per_tok"]["GET_TENSOR"], Value::Null);
        // structural per-graph metrics stand alone (no tokens needed)
        assert_eq!(v["splits_per_tok"], 7);
        assert_eq!(v["transitions_per_tok"], 6);
        assert_eq!(v["rpc_cpu_bounces_per_tok"], 5);
        assert_eq!(v["rpc_cpu_bounces_last_graph"], 5);
    }

    #[test]
    fn compare_table_deltas() {
        let base = json!({
            "splits_per_tok": 83, "transitions_per_tok": 80.0,
            "rpc_cpu_bounces_per_tok": 32.0, "rpc_rtt_ms_per_tok": 390.0,
            "rpc_rtt_pct_of_wall": 60.0,
            "rpc_transfers_per_tok": {"GET_TENSOR": 32.0, "SET_TENSOR": 32.0,
                "GRAPH_COMPUTE": 26.0, "GRAPH_RECOMPUTE": 0.0, "LOAD_TENSOR": 0.0},
            "rpc_transfers_total": {}
        });
        let curr = json!({
            "splits_per_tok": 4, "transitions_per_tok": 3.0,
            "rpc_cpu_bounces_per_tok": 0.0, "rpc_rtt_ms_per_tok": 2.0,
            "rpc_rtt_pct_of_wall": 1.0,
            "rpc_transfers_per_tok": {"GET_TENSOR": 1.0, "SET_TENSOR": 1.0,
                "GRAPH_COMPUTE": 1.0, "GRAPH_RECOMPUTE": 1.0, "LOAD_TENSOR": 0.0},
            "rpc_transfers_total": {}
        });
        let cmp = compare_anatomy(&base, &curr);
        let rows = cmp["compare_rows"].as_array().unwrap();
        let find = |m: &str| rows.iter().find(|r| r["metric"] == m).unwrap().clone();
        // NOTE: serde_json Number equality is representation-based, so compare
        // numerically via as_f64 (Float(-79.0) != NegInt(79)).
        assert_eq!(find("splits_per_tok")["delta"].as_f64(), Some(-79.0));
        assert_eq!(
            find("rpc_cpu_bounces_per_tok")["delta"].as_f64(),
            Some(-32.0)
        );
        assert!(
            (find("rpc_cpu_bounces_per_tok")["delta_pct"]
                .as_f64()
                .unwrap()
                - (-100.0))
                .abs()
                < 1e-9
        );
        let text = format_compare_table(&cmp);
        assert!(text.contains("splits_per_tok"));
        assert!(text.contains("GET_TENSOR_per_tok"));
    }

    #[test]
    fn resolve_capture_pair_prefix_and_dir() {
        let dir = std::env::temp_dir().join(format!("beast_m4_anat_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // real-world double-suffix naming
        std::fs::write(dir.join("tel.jsonl.sched.jsonl"), "{}").unwrap();
        std::fs::write(dir.join("tel.jsonl.rpc.jsonl"), "{}").unwrap();

        // bare prefix
        let (s, r) = resolve_capture_pair(&dir.join("tel.jsonl")).unwrap();
        assert!(s.ends_with("tel.jsonl.sched.jsonl"));
        assert!(r.ends_with("tel.jsonl.rpc.jsonl"));

        // rpc file -> sibling sched
        let (s2, r2) = resolve_capture_pair(&dir.join("tel.jsonl.rpc.jsonl")).unwrap();
        assert!(s2.ends_with("tel.jsonl.sched.jsonl"));
        assert_eq!(r2, dir.join("tel.jsonl.rpc.jsonl"));

        // dir with exactly one pair
        let (s3, r3) = resolve_capture_pair(&dir).unwrap();
        assert!(s3.ends_with("tel.jsonl.sched.jsonl"));
        assert!(r3.ends_with("tel.jsonl.rpc.jsonl"));

        std::fs::remove_dir_all(&dir).ok();
    }
}
