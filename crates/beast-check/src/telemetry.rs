//! Beast M2-0 telemetry integration (Rust side).
//!
//! Ingests the buffered JSONL emitted by the Beast native engine
//! (src/llama-beast-telemetry.cpp), validates phase timing and tensor
//! placement, compares numerical-correctness snapshots across backends with
//! DECLARED tolerances, and classifies native exceptions.
//!
//! Design rules (owner M2 authorization):
//!   - Missing metrics are represented as UNAVAILABLE, never fabricated.
//!   - Phase intervals are NOT assumed additive across async boundaries; only
//!     structural consistency is validated.
//!   - Cross-backend numerical comparison uses declared tolerances; bit-
//!     identical logits across different backend implementations are NOT
//!     required.
//!   - Placement expectations are derived from the pinned llama.cpp source
//!     (src/llama-model.cpp split logic), not guessed.

use std::collections::BTreeMap;

use serde_json::{json, Value};

/// Schema version emitted by the native telemetry core. Must match
/// beast::TELEMETRY_SCHEMA_VERSION in src/llama-beast-telemetry.h.
pub const SCHEMA_VERSION: i64 = 1;

/// Phases the controlled workflow is expected to produce. Anything missing is
/// reported unavailable (never synthesized).
pub const REQUIRED_PHASES: &[&str] = &[
    "model_metadata_load",
    "weight_load",
    "graph_construct_reserve",
    "prefill",
    "decode",
];

#[derive(Debug, Clone, serde::Serialize)]
pub struct PhaseRecord {
    pub name: String,
    pub duration_ns: i64,
    pub note: Option<String>,
    pub node: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct IngestedTelemetry {
    pub schema: i64,
    pub node: Option<String>,
    pub detail: Option<bool>,
    pub phases: Vec<PhaseRecord>,
    /// Detailed per-tensor placement records (present only when the engine ran
    /// with LLAMA_BEAST_TELEMETRY_DETAIL=1).
    pub placements: Vec<Value>,
    pub placement_aggregate: Option<Value>,
    pub counters: BTreeMap<String, i64>,
    pub diag: Option<Value>,
    pub unknown: Vec<Value>,
    pub line_count: usize,
    /// 0-based line indices whose schema != SCHEMA_VERSION.
    pub schema_mismatch: Vec<usize>,
}

/// Parse a telemetry JSONL string into typed records. Tolerant of unknown
/// kinds (kept in `unknown`); a malformed line is an error.
pub fn ingest(jsonl: &str) -> Result<IngestedTelemetry, String> {
    let mut out = IngestedTelemetry {
        schema: SCHEMA_VERSION,
        node: None,
        detail: None,
        phases: Vec::new(),
        placements: Vec::new(),
        placement_aggregate: None,
        counters: BTreeMap::new(),
        diag: None,
        unknown: Vec::new(),
        line_count: 0,
        schema_mismatch: Vec::new(),
    };
    for (idx, line) in jsonl.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        out.line_count += 1;
        let v: Value = serde_json::from_str(line).map_err(|e| format!("line {idx}: {e}"))?;
        let schema = v.get("schema").and_then(Value::as_i64).unwrap_or(-1);
        if schema != SCHEMA_VERSION {
            out.schema_mismatch.push(idx);
        }
        let kind = v.get("kind").and_then(Value::as_str).unwrap_or("");
        if let Some(node) = v.get("node").and_then(Value::as_str) {
            if out.node.is_none() {
                out.node = Some(node.to_string());
            }
        }
        match kind {
            "header" => {
                out.detail = v.get("detail").and_then(Value::as_bool);
            }
            "phase" => {
                let name = v
                    .get("phase")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let duration_ns = v.get("duration_ns").and_then(Value::as_i64).unwrap_or(0);
                let note = v.get("note").and_then(Value::as_str).map(str::to_string);
                let node = v
                    .get("node")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                out.phases.push(PhaseRecord {
                    name,
                    duration_ns,
                    note,
                    node,
                });
            }
            "placement" => {
                out.placements.push(v);
            }
            "placement_aggregate" => {
                out.placement_aggregate = Some(v);
            }
            "counters" => {
                if let Some(obj) = v.get("values").and_then(Value::as_object) {
                    for (k, val) in obj {
                        if let Some(n) = val.as_i64() {
                            out.counters.insert(k.clone(), n);
                        }
                    }
                }
            }
            "diag" => {
                out.diag = Some(v);
            }
            _ => {
                out.unknown.push(v);
            }
        }
    }
    Ok(out)
}

/// Phase-timing validation. Reports which required phases are present, which
/// are UNAVAILABLE (missing — never fabricated), and which present phases are
/// structurally invalid (negative duration). Additivity across async
/// boundaries is deliberately NOT checked.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PhaseValidation {
    pub present: Vec<String>,
    pub unavailable: Vec<String>,
    pub invalid: Vec<String>,
}

pub fn validate_phases(t: &IngestedTelemetry) -> PhaseValidation {
    let mut present = Vec::new();
    let mut invalid = Vec::new();
    for p in &t.phases {
        if p.duration_ns < 0 {
            invalid.push(format!(
                "{}: negative duration_ns {}",
                p.name, p.duration_ns
            ));
        } else {
            present.push(p.name.clone());
        }
    }
    let unavailable: Vec<String> = REQUIRED_PHASES
        .iter()
        .filter(|r| !present.contains(&(*r).to_string()))
        .map(|s| s.to_string())
        .collect();
    PhaseValidation {
        present,
        unavailable,
        invalid,
    }
}

// ---- placement validation (source-derived expectations) ----

/// A controlled-experiment placement expectation, derived from the pinned
/// llama.cpp split logic (src/llama-model.cpp: i_gpu_start tail anchor +
/// upper_bound over cumulative tensor_split proportions).
#[derive(Debug, Clone)]
pub struct PlacementExpectation {
    pub n_layer: i32,              // n_layer_all (repeating layers)
    pub n_gpu_layers: i32,         // -ngl
    pub ts: [f64; 2],              // tensor_split [CUDA0, RPC0] in --device order
    pub ncmoe: i32,                // -ncmoe: first N layers' MoE forced to CPU
    pub device_names: [String; 2], // e.g. ["CUDA0", "RPC0"]
}

fn normalized_splits(ts: &[f64; 2]) -> [f64; 2] {
    let sum = ts[0] + ts[1];
    if sum <= 0.0 {
        return [0.5, 1.0];
    }
    [ts[0] / sum, 1.0]
}

/// upper_bound(splits, x): index of the first element > x.
fn upper_bound(splits: &[f64; 2], x: f64) -> usize {
    let mut lo = 0;
    let mut hi = splits.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if splits[mid] > x {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Expected device for repeating layer `il` (0-based). Returns the device
/// name, or "CPU" when the layer is not offloaded.
pub fn expected_layer_device(il: i32, exp: &PlacementExpectation) -> String {
    let n_layer_all = exp.n_layer;
    let i_gpu_start = std::cmp::max(n_layer_all + 1 - exp.n_gpu_layers, 0);
    let act = std::cmp::min(exp.n_gpu_layers, n_layer_all + 1);
    if il < i_gpu_start || (il - i_gpu_start) >= act {
        return "CPU".to_string();
    }
    let x = (il - i_gpu_start) as f64 / act as f64;
    let splits = normalized_splits(&exp.ts);
    let idx = upper_bound(&splits, x);
    // idx indexes the device order; clamp to the last device (output layer x=1.0)
    let idx = std::cmp::min(idx, exp.device_names.len() - 1);
    exp.device_names[idx].clone()
}

/// Expected device for an EXPERT tensor in layer `il`: CPU when the layer is
/// within the -ncmoe override range, otherwise the layer's device.
pub fn expected_expert_device(il: i32, exp: &PlacementExpectation) -> String {
    if il >= 0 && il < exp.ncmoe {
        "CPU".to_string()
    } else {
        expected_layer_device(il, exp)
    }
}

/// Validate detailed placement records against the expectation. Returns a list
/// of mismatch descriptions (empty = consistent). Records without a recognizable
/// device field are skipped. Only checks layers within [-1, n_layer].
pub fn validate_placement(t: &IngestedTelemetry, exp: &PlacementExpectation) -> Vec<String> {
    let mut mismatches = Vec::new();
    for rec in &t.placements {
        let layer = rec.get("layer").and_then(Value::as_i64).unwrap_or(-1) as i32;
        let device = match rec.get("device").and_then(Value::as_str) {
            Some(d) => d.to_string(),
            None => continue,
        };
        let klass = rec.get("class").and_then(Value::as_str).unwrap_or("");
        let expected = if klass == "expert" {
            expected_expert_device(layer, exp)
        } else if layer >= 0 && layer <= exp.n_layer {
            expected_layer_device(layer, exp)
        } else {
            continue; // non-layer tensor (output/embedding): skip
        };
        // device name matching is by prefix (RPC device names carry an endpoint)
        let ok = device == expected
            || (expected == "CPU" && device.starts_with("CPU"))
            || device.starts_with(&expected);
        if !ok {
            mismatches.push(format!(
                "layer {layer} tensor '{}' class {klass}: device {device} != expected {expected}",
                rec.get("tensor").and_then(Value::as_str).unwrap_or("?")
            ));
        }
    }
    mismatches
}

// ---- numerical correctness comparison (declared tolerances) ----

/// Declared comparison tolerances for heterogeneous CPU/CUDA/Metal execution.
/// Bit-identical logits are NOT required; these are the declared bounds.
#[derive(Debug, Clone)]
pub struct DiagTolerances {
    /// Max absolute per-token score difference for tokens present in both top-k.
    pub score_delta_max: f64,
    /// Min fraction of top-k ids that must appear in both captures.
    pub topk_overlap_min: f64,
}

impl Default for DiagTolerances {
    fn default() -> Self {
        // Declared defaults for cross-backend comparison (documented, tunable).
        DiagTolerances {
            score_delta_max: 1e-2,
            topk_overlap_min: 0.9,
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct DiagComparison {
    pub topk_overlap: f64,
    pub max_score_delta: Option<f64>,
    pub nan_mismatch: bool,
    pub inf_mismatch: bool,
    pub eos_rank_delta: Option<i32>,
    pub greedy_match: Option<bool>,
    pub pass: bool,
}

fn topk_ids(v: &Value) -> Vec<i32> {
    v.get("topk")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|e| e.get("id").and_then(Value::as_i64).map(|x| x as i32))
                .collect()
        })
        .unwrap_or_default()
}

fn topk_scores(v: &Value) -> BTreeMap<i32, f64> {
    let mut m = BTreeMap::new();
    if let Some(a) = v.get("topk").and_then(Value::as_array) {
        for e in a {
            if let (Some(id), Some(sc)) = (
                e.get("id").and_then(Value::as_i64),
                e.get("score").and_then(Value::as_f64),
            ) {
                m.insert(id as i32, sc);
            }
        }
    }
    m
}

/// Compare two diag snapshots (each the `diag` record Value). Applies the
/// declared tolerances. `pass` is true when overlap, score deltas, NaN/Inf
/// agreement and (when both present) greedy sequences are within bounds.
pub fn compare_diag(a: &Value, b: &Value, tol: &DiagTolerances) -> DiagComparison {
    let ida = topk_ids(a);
    let idb = topk_ids(b);
    let setb: std::collections::HashSet<i32> = idb.iter().copied().collect();
    let overlap = if ida.is_empty() || idb.is_empty() {
        0.0
    } else {
        let common = ida.iter().filter(|x| setb.contains(x)).count();
        common as f64 / ida.len().max(idb.len()) as f64
    };

    let sa = topk_scores(a);
    let sb = topk_scores(b);
    let mut max_delta: Option<f64> = None;
    for (id, sc_a) in &sa {
        if let Some(sc_b) = sb.get(id) {
            let d = (sc_a - sc_b).abs();
            max_delta = Some(max_delta.map(|m| m.max(d)).unwrap_or(d));
        }
    }

    let nan_mismatch =
        a.get("has_nan").and_then(Value::as_bool) != b.get("has_nan").and_then(Value::as_bool);
    let inf_mismatch =
        a.get("has_inf").and_then(Value::as_bool) != b.get("has_inf").and_then(Value::as_bool);

    let eos_rank_delta = match (
        a.get("eos_rank").and_then(Value::as_i64),
        b.get("eos_rank").and_then(Value::as_i64),
    ) {
        (Some(x), Some(y)) => Some((x - y).abs() as i32),
        _ => None,
    };

    let greedy_match = match (
        a.get("greedy").and_then(Value::as_array),
        b.get("greedy").and_then(Value::as_array),
    ) {
        (Some(ga), Some(gb)) => Some(ga == gb),
        _ => None,
    };

    let score_ok = max_delta.map(|m| m <= tol.score_delta_max).unwrap_or(true);
    let pass = overlap >= tol.topk_overlap_min
        && score_ok
        && !nan_mismatch
        && !inf_mismatch
        && greedy_match.unwrap_or(true);

    DiagComparison {
        topk_overlap: overlap,
        max_score_delta: max_delta,
        nan_mismatch,
        inf_mismatch,
        eos_rank_delta,
        greedy_match,
        pass,
    }
}

/// Classify a native exit code for the envelope (retains the signed code).
/// Delegates to native_exc; re-exported here for telemetry consumers.
pub fn native_exception(rc: i32) -> Option<Value> {
    crate::native_exc::classify_native_exit(rc)
}

// =====================================================================
// M2-1: RPC transport telemetry ingestion + consistency validation.
//
// The RPC emitter (ggml-rpc-telemetry.cpp) writes a SEPARATE file with the
// SAME schema (kind: rpc_*), merged here on a per-run / per-node basis.
// Missing RPC data is reported as unavailable, never fabricated.
// =====================================================================

/// Wire-format protocol header sizes (must match ggml-rpc-telemetry.h).
pub const RPC_REQ_HEADER_BYTES: i64 = 9;
pub const RPC_RSP_HEADER_BYTES: i64 = 8;

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct RpcHeaderInfo {
    pub run_id: Option<i64>,
    pub conn_id: Option<i64>,
    pub node: Option<String>,
    pub endpoint: Option<String>,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct RpcSummary {
    pub node: Option<String>,
    pub run_id: Option<i64>,
    pub requests: i64,
    pub responses: i64,
    pub bytes_sent: i64,
    pub bytes_recv: i64,
    pub payload_sent: i64,
    pub protocol_overhead_bytes: i64,
    pub errors: i64,
    pub connections: i64,
    pub reconnects: i64,
    pub tensor_upload_bytes: i64,
    pub tensor_download_bytes: i64,
    pub graph_compute: i64,
    pub copy_tensor: i64,
    // Beast M3: worker-local tensor loading. Additive — absent in every M2
    // capture, so i64f() yields 0 and pre-M3 summaries parse unchanged.
    pub load_tensor_hits: i64,
    pub load_tensor_misses: i64,
    pub local_bytes_loaded: i64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct RpcCommandStat {
    pub cmd: String,
    pub req: i64,
    pub rsp: i64,
    pub req_bytes: i64,
    pub rsp_bytes: i64,
    pub errors: i64,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct RpcCache {
    pub lookups: i64,
    pub hits: i64,
    pub misses: i64,
    pub avoided_bytes: i64,
    pub transferred_bytes: i64,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct RpcRtt {
    pub count: i64,
    pub sum_ns: i64,
    pub max_ns: i64,
    pub min_ns: i64,
    pub avg_ns: i64,
    pub buckets: Value,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct RpcPhase {
    pub init_bytes: i64,
    pub inference_bytes: i64,
    pub init_requests: i64,
    pub inference_requests: i64,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct RpcTelemetry {
    /// False when no RPC file was provided/parsed (data unavailable).
    pub present: bool,
    pub node: Option<String>,
    pub header: Option<RpcHeaderInfo>,
    pub summary: Option<RpcSummary>,
    pub commands: Vec<RpcCommandStat>,
    pub cache: Option<RpcCache>,
    pub rtt: Option<RpcRtt>,
    pub phase: Option<RpcPhase>,
    pub snapshots: Vec<Value>,
    pub events: Vec<Value>,
    pub line_count: usize,
    pub schema_mismatch: Vec<usize>,
}

fn i64f(v: &Value, key: &str) -> i64 {
    v.get(key).and_then(Value::as_i64).unwrap_or(0)
}

/// Parse an RPC telemetry JSONL file into typed records. Tolerant of unknown
/// rpc kinds; a malformed line is an error.
pub fn ingest_rpc(jsonl: &str) -> Result<RpcTelemetry, String> {
    // present is set at the end: true only if at least one record parsed
    // (empty/absent RPC data is "unavailable", never fabricated as present).
    let mut out = RpcTelemetry {
        present: false,
        ..Default::default()
    };
    for (idx, line) in jsonl.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        out.line_count += 1;
        let v: Value = serde_json::from_str(line).map_err(|e| format!("rpc line {idx}: {e}"))?;
        let schema = v.get("schema").and_then(Value::as_i64).unwrap_or(-1);
        if schema != SCHEMA_VERSION {
            out.schema_mismatch.push(idx);
        }
        if out.node.is_none() {
            out.node = v.get("node").and_then(Value::as_str).map(str::to_string);
        }
        match v.get("kind").and_then(Value::as_str).unwrap_or("") {
            "rpc_header" => {
                out.header = Some(RpcHeaderInfo {
                    run_id: v.get("run_id").and_then(Value::as_i64),
                    conn_id: v.get("conn_id").and_then(Value::as_i64),
                    node: v.get("node").and_then(Value::as_str).map(str::to_string),
                    endpoint: v
                        .get("endpoint")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                });
            }
            "rpc_summary" => {
                out.summary = Some(RpcSummary {
                    node: v.get("node").and_then(Value::as_str).map(str::to_string),
                    run_id: v.get("run_id").and_then(Value::as_i64),
                    requests: i64f(&v, "requests"),
                    responses: i64f(&v, "responses"),
                    bytes_sent: i64f(&v, "bytes_sent"),
                    bytes_recv: i64f(&v, "bytes_recv"),
                    payload_sent: i64f(&v, "payload_sent"),
                    protocol_overhead_bytes: i64f(&v, "protocol_overhead_bytes"),
                    errors: i64f(&v, "errors"),
                    connections: i64f(&v, "connections"),
                    reconnects: i64f(&v, "reconnects"),
                    tensor_upload_bytes: i64f(&v, "tensor_upload_bytes"),
                    tensor_download_bytes: i64f(&v, "tensor_download_bytes"),
                    graph_compute: i64f(&v, "graph_compute"),
                    copy_tensor: i64f(&v, "copy_tensor"),
                    load_tensor_hits: i64f(&v, "load_tensor_hits"),
                    load_tensor_misses: i64f(&v, "load_tensor_misses"),
                    local_bytes_loaded: i64f(&v, "local_bytes_loaded"),
                });
            }
            "rpc_commands" => {
                if let Some(arr) = v.get("commands").and_then(Value::as_array) {
                    for c in arr {
                        out.commands.push(RpcCommandStat {
                            cmd: c
                                .get("cmd")
                                .and_then(Value::as_str)
                                .unwrap_or("?")
                                .to_string(),
                            req: i64f(c, "req"),
                            rsp: i64f(c, "rsp"),
                            req_bytes: i64f(c, "req_bytes"),
                            rsp_bytes: i64f(c, "rsp_bytes"),
                            errors: i64f(c, "errors"),
                        });
                    }
                }
            }
            "rpc_cache" => {
                out.cache = Some(RpcCache {
                    lookups: i64f(&v, "lookups"),
                    hits: i64f(&v, "hits"),
                    misses: i64f(&v, "misses"),
                    avoided_bytes: i64f(&v, "avoided_bytes"),
                    transferred_bytes: i64f(&v, "transferred_bytes"),
                });
            }
            "rpc_rtt" => {
                out.rtt = Some(RpcRtt {
                    count: i64f(&v, "count"),
                    sum_ns: i64f(&v, "sum_ns"),
                    max_ns: i64f(&v, "max_ns"),
                    min_ns: i64f(&v, "min_ns"),
                    avg_ns: i64f(&v, "avg_ns"),
                    buckets: v.get("buckets_ns").cloned().unwrap_or(Value::Null),
                });
            }
            "rpc_phase" => {
                out.phase = Some(RpcPhase {
                    init_bytes: i64f(&v, "init_bytes"),
                    inference_bytes: i64f(&v, "inference_bytes"),
                    init_requests: i64f(&v, "init_requests"),
                    inference_requests: i64f(&v, "inference_requests"),
                });
            }
            "rpc_snapshot" => out.snapshots.push(v),
            "rpc_event" => out.events.push(v),
            _ => {} // non-rpc kinds ignored here (handled by ingest())
        }
    }
    out.present = out.line_count > 0;
    Ok(out)
}

/// One consistency violation (empty vec = internally consistent).
#[derive(Debug, Clone, serde::Serialize)]
pub struct RpcConsistencyIssue {
    pub check: String,
    pub detail: String,
}

/// Validate internal consistency of the RPC counters. These are the
/// reconciliation checks the owner requires (payload vs overhead, per-command
/// vs totals, cache hits+misses vs lookups, phase split vs bytes sent).
/// Missing sections are skipped (unavailable, not fabricated).
pub fn validate_rpc_consistency(t: &RpcTelemetry) -> Vec<RpcConsistencyIssue> {
    let mut issues = Vec::new();
    let Some(s) = &t.summary else {
        issues.push(RpcConsistencyIssue {
            check: "summary_present".into(),
            detail: "no rpc_summary record".into(),
        });
        return issues;
    };

    // 1. protocol overhead == requests*9 + responses*8
    let expected_overhead = s.requests * RPC_REQ_HEADER_BYTES + s.responses * RPC_RSP_HEADER_BYTES;
    if s.protocol_overhead_bytes != expected_overhead {
        issues.push(RpcConsistencyIssue {
            check: "protocol_overhead".into(),
            detail: format!(
                "overhead {} != requests({})*{} + responses({})*{} = {}",
                s.protocol_overhead_bytes,
                s.requests,
                RPC_REQ_HEADER_BYTES,
                s.responses,
                RPC_RSP_HEADER_BYTES,
                expected_overhead
            ),
        });
    }

    // 2. bytes_sent >= protocol overhead (payload is non-negative)
    if s.bytes_sent < s.protocol_overhead_bytes {
        issues.push(RpcConsistencyIssue {
            check: "bytes_sent_ge_overhead".into(),
            detail: format!(
                "bytes_sent {} < overhead {}",
                s.bytes_sent, s.protocol_overhead_bytes
            ),
        });
    }

    // 3. per-command request/response sums == totals
    if !t.commands.is_empty() {
        let cmd_req: i64 = t.commands.iter().map(|c| c.req).sum();
        let cmd_rsp: i64 = t.commands.iter().map(|c| c.rsp).sum();
        if cmd_req != s.requests {
            issues.push(RpcConsistencyIssue {
                check: "commands_req_sum".into(),
                detail: format!("sum(cmd.req) {cmd_req} != summary.requests {}", s.requests),
            });
        }
        if cmd_rsp != s.responses {
            issues.push(RpcConsistencyIssue {
                check: "commands_rsp_sum".into(),
                detail: format!(
                    "sum(cmd.rsp) {cmd_rsp} != summary.responses {}",
                    s.responses
                ),
            });
        }
    }

    // 4. cache hits + misses == lookups
    if let Some(c) = &t.cache {
        if c.hits + c.misses != c.lookups {
            issues.push(RpcConsistencyIssue {
                check: "cache_hits_misses".into(),
                detail: format!(
                    "hits {} + misses {} != lookups {}",
                    c.hits, c.misses, c.lookups
                ),
            });
        }
    }

    // 5. phase split: init_bytes + inference_bytes == bytes_sent (all sent
    //    bytes are classified init or inference for successful requests)
    if let Some(p) = &t.phase {
        if p.init_bytes + p.inference_bytes != s.bytes_sent {
            issues.push(RpcConsistencyIssue {
                check: "phase_split_matches_bytes_sent".into(),
                detail: format!(
                    "init_bytes {} + inference_bytes {} != bytes_sent {}",
                    p.init_bytes, p.inference_bytes, s.bytes_sent
                ),
            });
        }
    }

    // 6. RTT avg == sum/count when count > 0
    if let Some(r) = &t.rtt {
        if r.count > 0 && r.avg_ns != r.sum_ns / r.count {
            issues.push(RpcConsistencyIssue {
                check: "rtt_avg".into(),
                detail: format!(
                    "avg_ns {} != sum_ns {} / count {}",
                    r.avg_ns, r.sum_ns, r.count
                ),
            });
        }
    }

    // 7. Beast M3 local-load invariants. The worker bumps load_tensor_hits and
    //    local_bytes_loaded together (bytes only on a hit), so:
    //      hits > 0  => local_bytes_loaded > 0
    //      hits == 0 => local_bytes_loaded == 0
    if s.load_tensor_hits > 0 && s.local_bytes_loaded == 0 {
        issues.push(RpcConsistencyIssue {
            check: "local_load_hits_imply_bytes".into(),
            detail: format!(
                "load_tensor_hits {} > 0 but local_bytes_loaded == 0",
                s.load_tensor_hits
            ),
        });
    }
    if s.load_tensor_hits == 0 && s.local_bytes_loaded > 0 {
        issues.push(RpcConsistencyIssue {
            check: "local_bytes_imply_hits".into(),
            detail: format!(
                "local_bytes_loaded {} > 0 but load_tensor_hits == 0",
                s.local_bytes_loaded
            ),
        });
    }

    issues
}

/// Machine-readable RPC benchmark summary (per-node), suitable for direct
/// inclusion in a results document. Missing sections are null (never 0-filled
/// to look present).
pub fn rpc_benchmark_summary(t: &RpcTelemetry) -> Value {
    json!({
        "present": t.present,
        "node": t.node.clone(),
        "run_id": t.header.as_ref().and_then(|h| h.run_id),
        "endpoint": t.header.as_ref().and_then(|h| h.endpoint.clone()),
        "summary": t.summary.clone(),
        "commands": t.commands.clone(),
        "cache": t.cache.clone(),
        "rtt": t.rtt.clone(),
        "phase": t.phase.clone(),
        "consistency_issues": validate_rpc_consistency(t),
    })
}

// =====================================================================
// M2-2: graph scheduling + execution telemetry ingestion + validation.
//
// The scheduler/execution emitter (ggml-beast-sched-telemetry.cpp) writes
// <telemetry>.sched.jsonl (same schema family, kind: sched_*), merged here.
// Missing sched data is reported unavailable, never fabricated. Structures
// are shaped for a future Beast Studio execution timeline WITHOUT modifying
// Studio (per-node timestamps preserved; no cross-machine timeline is
// synthesized here).
// =====================================================================

#[derive(Debug, Clone, serde::Serialize)]
pub struct SchedSplit {
    pub backend_id: i64,
    pub device: String,
    pub i_start: i64,
    pub i_end: i64,
    pub n_nodes: i64,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SchedSummary {
    pub node: Option<String>,
    pub split_events: i64,
    pub n_splits: i64,
    pub n_copies: i64,
    pub n_nodes: i64,
    pub devices: Vec<String>,
    pub splits: Vec<SchedSplit>,
    pub compute_submits: i64,
    pub compute_syncs: i64,
    pub submission_ns_total: i64,
    pub sync_wait_ns_total: i64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SchedCompute {
    pub submission_ns: i64,
    pub sync_wait_ns: i64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FusedOpDiag {
    pub name: String,
    pub enabled_before: bool,
    pub enabled_after: bool,
    pub device_mismatch: bool,
    pub layer: i64,
    pub requested_device: String,
    pub fused_device: String,
    pub reason: String,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SchedTelemetry {
    pub present: bool,
    pub node: Option<String>,
    pub summary: Option<SchedSummary>,
    pub computes: Vec<SchedCompute>,
    pub fused_ops: Vec<FusedOpDiag>,
    pub splits_detail: Vec<SchedSplit>,
    pub line_count: usize,
    pub schema_mismatch: Vec<usize>,
}

fn sched_split_from(v: &Value) -> SchedSplit {
    SchedSplit {
        backend_id: i64f(v, "backend_id"),
        device: v
            .get("device")
            .and_then(Value::as_str)
            .unwrap_or("?")
            .to_string(),
        i_start: i64f(v, "i_start"),
        i_end: i64f(v, "i_end"),
        n_nodes: i64f(v, "n_nodes"),
    }
}

/// Parse a scheduler/execution telemetry JSONL file into typed records.
pub fn ingest_sched(jsonl: &str) -> Result<SchedTelemetry, String> {
    let mut out = SchedTelemetry {
        present: false,
        ..Default::default()
    };
    for (idx, line) in jsonl.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        out.line_count += 1;
        let v: Value = serde_json::from_str(line).map_err(|e| format!("sched line {idx}: {e}"))?;
        let schema = v.get("schema").and_then(Value::as_i64).unwrap_or(-1);
        if schema != SCHEMA_VERSION {
            out.schema_mismatch.push(idx);
        }
        if out.node.is_none() {
            out.node = v.get("node").and_then(Value::as_str).map(str::to_string);
        }
        match v.get("kind").and_then(Value::as_str).unwrap_or("") {
            "sched_summary" => {
                let devices = v
                    .get("devices")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str())
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                let splits = v
                    .get("splits")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().map(sched_split_from).collect())
                    .unwrap_or_default();
                out.summary = Some(SchedSummary {
                    node: v.get("node").and_then(Value::as_str).map(str::to_string),
                    split_events: i64f(&v, "split_events"),
                    n_splits: i64f(&v, "n_splits"),
                    n_copies: i64f(&v, "n_copies"),
                    n_nodes: i64f(&v, "n_nodes"),
                    devices,
                    splits,
                    compute_submits: i64f(&v, "compute_submits"),
                    compute_syncs: i64f(&v, "compute_syncs"),
                    submission_ns_total: i64f(&v, "submission_ns_total"),
                    sync_wait_ns_total: i64f(&v, "sync_wait_ns_total"),
                });
            }
            "sched_split" => out.splits_detail.push(sched_split_from(&v)),
            "sched_compute" => out.computes.push(SchedCompute {
                submission_ns: i64f(&v, "submission_ns"),
                sync_wait_ns: i64f(&v, "sync_wait_ns"),
            }),
            "sched_fused_op" => out.fused_ops.push(FusedOpDiag {
                name: v
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("?")
                    .to_string(),
                enabled_before: v
                    .get("enabled_before")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                enabled_after: v
                    .get("enabled_after")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                device_mismatch: v
                    .get("device_mismatch")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                layer: i64f(&v, "layer"),
                requested_device: v
                    .get("requested_device")
                    .and_then(Value::as_str)
                    .unwrap_or("?")
                    .to_string(),
                fused_device: v
                    .get("fused_device")
                    .and_then(Value::as_str)
                    .unwrap_or("?")
                    .to_string(),
                reason: v
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("?")
                    .to_string(),
            }),
            _ => {}
        }
    }
    out.present = out.line_count > 0;
    Ok(out)
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SchedConsistencyIssue {
    pub check: String,
    pub detail: String,
}

/// Validate internal consistency of the scheduler telemetry. Missing sections
/// are skipped (unavailable, not fabricated).
pub fn validate_sched_consistency(t: &SchedTelemetry) -> Vec<SchedConsistencyIssue> {
    let mut issues = Vec::new();
    let Some(s) = &t.summary else {
        issues.push(SchedConsistencyIssue {
            check: "summary_present".into(),
            detail: "no sched_summary record".into(),
        });
        return issues;
    };

    // 1. per-split node counts sum to the graph node count
    let split_nodes: i64 = s.splits.iter().map(|sp| sp.n_nodes).sum();
    if !s.splits.is_empty() && split_nodes != s.n_nodes {
        issues.push(SchedConsistencyIssue {
            check: "split_nodes_sum".into(),
            detail: format!(
                "sum(split.n_nodes) {split_nodes} != summary.n_nodes {}",
                s.n_nodes
            ),
        });
    }

    // 2. n_splits matches the splits array length
    if !s.splits.is_empty() && s.splits.len() as i64 != s.n_splits {
        issues.push(SchedConsistencyIssue {
            check: "n_splits_matches".into(),
            detail: format!(
                "splits.len() {} != summary.n_splits {}",
                s.splits.len(),
                s.n_splits
            ),
        });
    }

    // 3. fused-op resolution invariant: a device mismatch disables the fusion
    //    (enabled_after == !device_mismatch for probes that start enabled).
    for f in &t.fused_ops {
        if f.enabled_before && f.enabled_after == f.device_mismatch {
            issues.push(SchedConsistencyIssue {
                check: "fused_op_resolution".into(),
                detail: format!(
                    "{}: enabled_before={} enabled_after={} mismatch={} inconsistent",
                    f.name, f.enabled_before, f.enabled_after, f.device_mismatch
                ),
            });
        }
    }

    // 4. submission/sync counts are non-negative and sync total >= 0
    if s.compute_submits < 0 || s.compute_syncs < 0 {
        issues.push(SchedConsistencyIssue {
            check: "compute_counts_nonneg".into(),
            detail: format!("submits {} syncs {}", s.compute_submits, s.compute_syncs),
        });
    }

    issues
}

/// Machine-readable scheduler benchmark summary (per-node), shaped for a
/// future Beast Studio execution timeline. Missing sections are null.
pub fn sched_benchmark_summary(t: &SchedTelemetry) -> Value {
    json!({
        "present": t.present,
        "node": t.node.clone(),
        "summary": t.summary.clone(),
        "fused_ops": t.fused_ops.clone(),
        "computes": t.computes.clone(),
        "splits_detail_count": t.splits_detail.len(),
        "consistency_issues": validate_sched_consistency(t),
    })
}

// =====================================================================
// M2-3: expert routing / engram / SSD-IO telemetry ingestion + analysis.
//
// The expert emitter (llama-beast-expert-telemetry) writes
// <telemetry>.expert.jsonl (same schema family, kind: expert_*), merged here.
// Missing data is reported unavailable, never fabricated. Expert-locality
// metrics are computed ONLY when MoE histograms are present (host-accessible
// router indices); otherwise flagged unavailable. Structures are Studio-ready.
// =====================================================================

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ExpertHeader {
    pub schema_version: i64,
    pub run_id: Option<i64>,
    pub mode: String,
    pub platform: String,
    pub n_layers: i64,
    pub n_experts: i64,
    pub n_experts_used: i64,
    pub is_moe: bool,
    pub engram_present: bool,
    pub mmap_total_bytes: i64,
    pub expert_tensor_bytes_est: i64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ExpertIoPhase {
    pub phase: String,
    pub duration_ns: i64,
    pub n_tokens: i64,
    pub read_ops: i64,
    pub read_bytes: i64,
    pub page_faults: i64,
    pub working_set_bytes: Option<i64>,
    pub phys_footprint_bytes: Option<i64>,
    pub major_faults: Option<i64>,
    pub minor_faults: Option<i64>,
    pub read_bytes_per_token: Option<f64>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ExpertLayer {
    pub layer_id: i64,
    pub phase: String,
    pub device: String,
    pub n_tokens: i64,
    pub n_selections: i64,
    pub unique_experts: i64,
    pub indices_host_accessible: bool,
    /// expert_id -> count for NON-ZERO experts only (compact histogram).
    pub expert_counts: BTreeMap<i64, i64>,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ExpertEngram {
    pub engram_present: bool,
    pub mapped_bytes: i64,
    pub lookup_count: i64,
    pub device: String,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ExpertSummaryRec {
    pub total_selections: i64,
    pub unique_experts_touched: i64,
    pub total_read_bytes: i64,
    pub total_page_faults: i64,
    pub engram_present: bool,
    pub indices_host_accessible_layers: i64,
    pub consistency: Value,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ExpertStep {
    pub step_idx: i64,
    pub phase: String,
    pub n_tokens: i64,
    pub read_bytes_delta: i64,
    pub page_faults_delta: i64,
    pub selected_experts: Vec<i64>,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ExpertTelemetry {
    pub present: bool,
    pub node: Option<String>,
    pub header: Option<ExpertHeader>,
    pub io_phases: Vec<ExpertIoPhase>,
    pub layers: Vec<ExpertLayer>,
    pub engram: Option<ExpertEngram>,
    pub summary: Option<ExpertSummaryRec>,
    pub steps: Vec<ExpertStep>,
    pub line_count: usize,
    pub schema_mismatch: Vec<usize>,
}

fn btree_i64_map(v: &Value, key: &str) -> BTreeMap<i64, i64> {
    let mut m = BTreeMap::new();
    if let Some(obj) = v.get(key).and_then(Value::as_object) {
        for (k, val) in obj {
            if let (Ok(id), Some(c)) = (k.parse::<i64>(), val.as_i64()) {
                if c != 0 {
                    m.insert(id, c);
                }
            }
        }
    }
    m
}

/// Parse an expert/engram/SSD-IO telemetry JSONL file into typed records.
pub fn ingest_expert(jsonl: &str) -> Result<ExpertTelemetry, String> {
    let mut out = ExpertTelemetry {
        present: false,
        ..Default::default()
    };
    for (idx, line) in jsonl.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        out.line_count += 1;
        let v: Value = serde_json::from_str(line).map_err(|e| format!("expert line {idx}: {e}"))?;
        let schema = v.get("schema").and_then(Value::as_i64).unwrap_or(-1);
        if schema != SCHEMA_VERSION {
            out.schema_mismatch.push(idx);
        }
        if out.node.is_none() {
            out.node = v.get("node").and_then(Value::as_str).map(str::to_string);
        }
        match v.get("kind").and_then(Value::as_str).unwrap_or("") {
            "expert_header" => {
                out.header = Some(ExpertHeader {
                    schema_version: i64f(&v, "schema_version"),
                    run_id: v.get("run_id").and_then(Value::as_i64),
                    mode: v
                        .get("mode")
                        .and_then(Value::as_str)
                        .unwrap_or("?")
                        .to_string(),
                    platform: v
                        .get("platform")
                        .and_then(Value::as_str)
                        .unwrap_or("?")
                        .to_string(),
                    n_layers: i64f(&v, "n_layers"),
                    n_experts: i64f(&v, "n_experts"),
                    n_experts_used: i64f(&v, "n_experts_used"),
                    is_moe: v.get("is_moe").and_then(Value::as_bool).unwrap_or(false),
                    engram_present: v
                        .get("engram_present")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    mmap_total_bytes: i64f(&v, "mmap_total_bytes"),
                    expert_tensor_bytes_est: i64f(&v, "expert_tensor_bytes_est"),
                });
            }
            "expert_io_phase" => {
                let n_tokens = i64f(&v, "n_tokens");
                let read_bytes = i64f(&v, "read_bytes");
                let phase = v
                    .get("phase")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                // read_bytes_per_token is 0 for init, else read_bytes/n_tokens
                let rbpt = if phase == "init" || n_tokens <= 0 {
                    Some(0.0)
                } else {
                    Some(read_bytes as f64 / n_tokens as f64)
                };
                out.io_phases.push(ExpertIoPhase {
                    phase,
                    duration_ns: i64f(&v, "duration_ns"),
                    n_tokens,
                    read_ops: i64f(&v, "read_ops"),
                    read_bytes,
                    page_faults: i64f(&v, "page_faults"),
                    working_set_bytes: v.get("working_set_bytes").and_then(Value::as_i64),
                    phys_footprint_bytes: v.get("phys_footprint_bytes").and_then(Value::as_i64),
                    major_faults: v.get("major_faults").and_then(Value::as_i64),
                    minor_faults: v.get("minor_faults").and_then(Value::as_i64),
                    read_bytes_per_token: rbpt,
                });
            }
            "expert_layer" => {
                out.layers.push(ExpertLayer {
                    layer_id: i64f(&v, "layer_id"),
                    phase: v
                        .get("phase")
                        .and_then(Value::as_str)
                        .unwrap_or("?")
                        .to_string(),
                    device: v
                        .get("device")
                        .and_then(Value::as_str)
                        .unwrap_or("?")
                        .to_string(),
                    n_tokens: i64f(&v, "n_tokens"),
                    n_selections: i64f(&v, "n_selections"),
                    unique_experts: i64f(&v, "unique_experts"),
                    indices_host_accessible: v
                        .get("indices_host_accessible")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    expert_counts: btree_i64_map(&v, "expert_counts"),
                });
            }
            "expert_engram" => {
                out.engram = Some(ExpertEngram {
                    engram_present: v
                        .get("engram_present")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    mapped_bytes: i64f(&v, "mapped_bytes"),
                    lookup_count: i64f(&v, "lookup_count"),
                    device: v
                        .get("device")
                        .and_then(Value::as_str)
                        .unwrap_or("?")
                        .to_string(),
                });
            }
            "expert_summary" => {
                out.summary = Some(ExpertSummaryRec {
                    total_selections: i64f(&v, "total_selections"),
                    unique_experts_touched: i64f(&v, "unique_experts_touched"),
                    total_read_bytes: i64f(&v, "total_read_bytes"),
                    total_page_faults: i64f(&v, "total_page_faults"),
                    engram_present: v
                        .get("engram_present")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    indices_host_accessible_layers: i64f(&v, "indices_host_accessible_layers"),
                    consistency: v.get("consistency").cloned().unwrap_or(Value::Null),
                });
            }
            "expert_step" => {
                out.steps.push(ExpertStep {
                    step_idx: i64f(&v, "step_idx"),
                    phase: v
                        .get("phase")
                        .and_then(Value::as_str)
                        .unwrap_or("?")
                        .to_string(),
                    n_tokens: i64f(&v, "n_tokens"),
                    read_bytes_delta: i64f(&v, "read_bytes_delta"),
                    page_faults_delta: i64f(&v, "page_faults_delta"),
                    selected_experts: v
                        .get("selected_experts")
                        .and_then(Value::as_array)
                        .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
                        .unwrap_or_default(),
                });
            }
            _ => {}
        }
    }
    out.present = out.line_count > 0;
    Ok(out)
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ExpertConsistencyIssue {
    pub check: String,
    pub detail: String,
}

/// Validate internal consistency of the expert telemetry. Missing sections are
/// skipped (unavailable, not fabricated).
pub fn validate_expert_consistency(t: &ExpertTelemetry) -> Vec<ExpertConsistencyIssue> {
    let mut issues = Vec::new();

    // 1. expert_layer: sum(expert_counts) == n_selections (when histogram present)
    for l in &t.layers {
        if !l.expert_counts.is_empty() {
            let sum: i64 = l.expert_counts.values().sum();
            if sum != l.n_selections {
                issues.push(ExpertConsistencyIssue {
                    check: "layer_selection_sum".into(),
                    detail: format!(
                        "layer {}: sum(expert_counts) {sum} != n_selections {}",
                        l.layer_id, l.n_selections
                    ),
                });
            }
            // unique_experts == number of non-zero histogram entries
            if l.unique_experts as usize != l.expert_counts.len() {
                issues.push(ExpertConsistencyIssue {
                    check: "layer_unique_experts".into(),
                    detail: format!(
                        "layer {}: unique_experts {} != histogram entries {}",
                        l.layer_id,
                        l.unique_experts,
                        l.expert_counts.len()
                    ),
                });
            }
        }
    }

    // 2. expert_io_phase: read_bytes_per_token reconciliation (init => 0)
    for p in &t.io_phases {
        if p.phase == "init" {
            if let Some(rbpt) = p.read_bytes_per_token {
                if rbpt != 0.0 {
                    issues.push(ExpertConsistencyIssue {
                        check: "init_bytes_per_token_zero".into(),
                        detail: format!("init read_bytes_per_token {rbpt} != 0"),
                    });
                }
            }
        } else if p.n_tokens > 0 {
            if let Some(rbpt) = p.read_bytes_per_token {
                let expected = p.read_bytes as f64 / p.n_tokens as f64;
                if (rbpt - expected).abs() > 1e-6 * expected.max(1.0) {
                    issues.push(ExpertConsistencyIssue {
                        check: "bytes_per_token_reconcile".into(),
                        detail: format!(
                            "{}: read_bytes_per_token {rbpt} != read_bytes/n_tokens {expected}",
                            p.phase
                        ),
                    });
                }
            }
        }
    }

    // 3. summary total_read_bytes == sum of phase read_bytes (when both present)
    if let Some(s) = &t.summary {
        let phase_bytes: i64 = t.io_phases.iter().map(|p| p.read_bytes).sum();
        if !t.io_phases.is_empty() && phase_bytes != s.total_read_bytes {
            issues.push(ExpertConsistencyIssue {
                check: "summary_read_bytes_sum".into(),
                detail: format!(
                    "sum(phase read_bytes) {phase_bytes} != summary.total_read_bytes {}",
                    s.total_read_bytes
                ),
            });
        }
    }

    // 4. header is_moe consistent with n_experts > 0
    if let Some(h) = &t.header {
        if h.is_moe != (h.n_experts > 0) {
            issues.push(ExpertConsistencyIssue {
                check: "is_moe_consistent".into(),
                detail: format!("is_moe {} but n_experts {}", h.is_moe, h.n_experts),
            });
        }
    }

    issues
}

/// One target's working-set coverage result.
#[derive(Debug, Clone, serde::Serialize)]
pub struct WorkingSetCoverage {
    /// fraction of activations covered by the target (0.8 / 0.9 / 0.95).
    pub target: f64,
    /// minimum number of experts (hot set) needed to reach the target.
    pub experts_needed: i64,
    /// experts_needed / total unique experts touched (0..1).
    pub expert_fraction: f64,
    /// estimated GB to keep the hot set resident (null when no size basis).
    pub estimated_gb: Option<f64>,
}

/// Compute working-set coverage + skew from an aggregated expert histogram
/// (expert_id -> total activation count across layers). Returns None when the
/// histogram is empty (no host-accessible indices -> locality unavailable).
pub fn expert_locality(
    counts: &BTreeMap<i64, i64>,
    bytes_per_expert: Option<f64>,
) -> Option<Value> {
    if counts.is_empty() {
        return None;
    }
    let mut sorted: Vec<i64> = counts.values().copied().collect();
    // descending
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let total: i64 = sorted.iter().sum();
    if total <= 0 {
        return None;
    }
    let total_unique = sorted.len() as i64;

    let mut coverage = Vec::new();
    for target in [0.80_f64, 0.90, 0.95] {
        let threshold = target * total as f64;
        let mut cum = 0.0_f64;
        let mut needed = 0_i64;
        for c in &sorted {
            cum += *c as f64;
            needed += 1;
            if cum >= threshold {
                break;
            }
        }
        coverage.push(WorkingSetCoverage {
            target,
            experts_needed: needed,
            expert_fraction: needed as f64 / total_unique as f64,
            estimated_gb: bytes_per_expert.map(|b| needed as f64 * b / 1e9),
        });
    }

    // skew: top-expert share + top-decile share
    let top_expert_share = sorted[0] as f64 / total as f64;
    let decile = std::cmp::max(1_i64, (total_unique as f64 * 0.10) as i64) as usize;
    let decile_sum: i64 = sorted.iter().take(decile).sum();
    let top_decile_share = decile_sum as f64 / total as f64;

    Some(json!({
        "total_activations": total,
        "unique_experts": total_unique,
        "working_set_coverage": coverage,
        "top_expert_share": top_expert_share,
        "top_decile_share": top_decile_share,
        "skew_ratio": if top_decile_share > 0.0 { top_decile_share / 0.10 } else { 0.0 },
    }))
}

/// TRUE per-(layer, expert) locality. The global-by-`expert_id` view in
/// `expert_locality` conflates layers (expert id `e` in layer 0 is a DIFFERENT
/// physical weight than id `e` in layer 1), so its "experts_needed"/GB are not
/// physical. This treats each `(layer_id, expert_id)` pair as a distinct routed
/// expert. It computes working-set coverage at 50/80/90/95% of activations
/// (experts needed, fraction of the full n_layers x n_experts pair space,
/// estimated GB), plus simulated cache-budget hit rates: pinning the N hottest
/// experts (N = budget_gb / bytes_per_expert) covers what fraction of
/// activations. `pair_counts` maps (layer_id, expert_id) to activation count.
/// `bytes_per_expert` is per PHYSICAL (layer, expert) expert (=
/// expert_tensor_bytes_est / (n_layers * n_experts)). Returns None when empty
/// (locality unavailable).
pub fn expert_locality_per_layer(
    pair_counts: &BTreeMap<(i64, i64), i64>,
    bytes_per_expert: Option<f64>,
    cache_budgets_gb: &[f64],
    n_layers: i64,
    n_experts: i64,
) -> Option<Value> {
    if pair_counts.is_empty() {
        return None;
    }
    let mut sorted: Vec<i64> = pair_counts.values().copied().collect();
    sorted.sort_unstable_by(|a, b| b.cmp(a)); // descending
    let total: i64 = sorted.iter().sum();
    if total <= 0 {
        return None;
    }
    let unique_pairs = sorted.len() as i64;
    let total_space = (n_layers.max(0).saturating_mul(n_experts.max(0))).max(1);

    // per-layer unique experts touched (out of n_experts per layer)
    let mut per_layer: BTreeMap<i64, i64> = BTreeMap::new();
    for (lid, _eid) in pair_counts.keys() {
        *per_layer.entry(*lid).or_insert(0) += 1;
    }
    let mut uniq: Vec<f64> = per_layer.values().map(|&v| v as f64).collect();
    uniq.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n_seen = uniq.len();
    let median = if n_seen == 0 {
        0.0
    } else if n_seen % 2 == 1 {
        uniq[n_seen / 2]
    } else {
        (uniq[n_seen / 2 - 1] + uniq[n_seen / 2]) / 2.0
    };
    let mean = if n_seen == 0 {
        0.0
    } else {
        uniq.iter().sum::<f64>() / n_seen as f64
    };

    // working-set coverage at 50/80/90/95%
    let mut coverage = Vec::new();
    for target in [0.50_f64, 0.80, 0.90, 0.95] {
        let threshold = target * total as f64;
        let mut cum = 0.0_f64;
        let mut needed = 0_i64;
        for c in &sorted {
            cum += *c as f64;
            needed += 1;
            if cum >= threshold {
                break;
            }
        }
        coverage.push(json!({
            "target": target,
            "experts_needed": needed,
            "expert_fraction": needed as f64 / total_space as f64,
            "estimated_gb": bytes_per_expert.map(|b| needed as f64 * b / 1e9),
        }));
    }

    // simulated cache-budget hit rates (pin the hottest experts up to budget GB)
    let mut cache_sim = Vec::new();
    for &budget_gb in cache_budgets_gb {
        let fit = match bytes_per_expert {
            Some(b) if b > 0.0 => ((budget_gb * 1e9) / b) as i64,
            _ => unique_pairs, // no size basis -> assume all touched fit
        };
        let k = (fit.clamp(0, unique_pairs)) as usize;
        let hit: i64 = sorted.iter().take(k).sum();
        cache_sim.push(json!({
            "budget_gb": budget_gb,
            "experts_fit": k as i64,
            "expert_fraction": k as f64 / total_space as f64,
            "hit_rate": hit as f64 / total as f64,
        }));
    }

    Some(json!({
        "total_activations": total,
        "unique_pairs": unique_pairs,
        "total_pair_space": total_space,
        "per_layer_unique": {
            "n_experts_per_layer": n_experts,
            "layers_seen": n_seen as i64,
            "min": per_layer.values().min().copied().unwrap_or(0),
            "median": median,
            "mean": mean,
            "max": per_layer.values().max().copied().unwrap_or(0),
        },
        "working_set_coverage": coverage,
        "cache_simulation": cache_sim,
    }))
}

/// Machine-readable expert benchmark summary (Studio-ready). Computes the
/// phase breakdown + expert-locality metrics from the ingested JSONL. Missing
/// sections / histograms are null (never fabricated).
pub fn expert_benchmark_summary(t: &ExpertTelemetry) -> Value {
    // phase breakdown
    let mut phases = json!({});
    for p in &t.io_phases {
        phases.as_object_mut().unwrap().insert(
            p.phase.clone(),
            json!({
                "read_bytes": p.read_bytes,
                "read_bytes_per_token": p.read_bytes_per_token,
                "page_faults": p.page_faults,
                "read_ops": p.read_ops,
                "n_tokens": p.n_tokens,
                "duration_ns": p.duration_ns,
            }),
        );
    }

    // aggregate expert histogram across layers (only host-accessible layers)
    let mut agg: BTreeMap<i64, i64> = BTreeMap::new();
    let mut host_accessible_layers = 0_i64;
    for l in &t.layers {
        if l.indices_host_accessible {
            host_accessible_layers += 1;
            for (id, c) in &l.expert_counts {
                *agg.entry(*id).or_insert(0) += c;
            }
        }
    }

    // bytes per expert (for estimated GB) from the header
    let bytes_per_expert = t.header.as_ref().and_then(|h| {
        if h.n_experts > 0 {
            Some(h.expert_tensor_bytes_est as f64 / h.n_experts as f64)
        } else {
            None
        }
    });

    let locality = expert_locality(&agg, bytes_per_expert);

    // TRUE per-(layer, expert) pair counts (the physical view; expert id `e`
    // in layer 0 != layer 1). bytes per PHYSICAL expert =
    // expert_tensor_bytes_est / (n_layers * n_experts).
    let mut pair_agg: BTreeMap<(i64, i64), i64> = BTreeMap::new();
    for l in &t.layers {
        if l.indices_host_accessible {
            for (id, c) in &l.expert_counts {
                *pair_agg.entry((l.layer_id, *id)).or_insert(0) += c;
            }
        }
    }
    let bytes_per_expert_layer = t.header.as_ref().and_then(|h| {
        let space = h.n_layers.max(0).saturating_mul(h.n_experts.max(0));
        if space > 0 {
            Some(h.expert_tensor_bytes_est as f64 / space as f64)
        } else {
            None
        }
    });
    let locality_per_layer = match &t.header {
        Some(h) => expert_locality_per_layer(
            &pair_agg,
            bytes_per_expert_layer,
            &[40.0, 64.0, 90.0],
            h.n_layers,
            h.n_experts,
        ),
        None => None,
    };

    json!({
        "present": t.present,
        "node": t.node.clone(),
        "is_moe": t.header.as_ref().map(|h| h.is_moe),
        "engram_present": t.header.as_ref().map(|h| h.engram_present),
        "indices_host_accessible": host_accessible_layers > 0,
        "indices_host_accessible_layers": host_accessible_layers,
        "platform": t.header.as_ref().map(|h| h.platform.clone()),
        "mode": t.header.as_ref().map(|h| h.mode.clone()),
        "n_layers": t.header.as_ref().map(|h| h.n_layers),
        "n_experts": t.header.as_ref().map(|h| h.n_experts),
        "n_experts_used": t.header.as_ref().map(|h| h.n_experts_used),
        "mmap_total_bytes": t.header.as_ref().map(|h| h.mmap_total_bytes),
        "expert_tensor_bytes_est": t.header.as_ref().map(|h| h.expert_tensor_bytes_est),
        "phase_breakdown": phases,
        "engram": t.engram.clone(),
        "summary": t.summary.clone(),
        "expert_locality": locality,
        "expert_locality_per_layer": locality_per_layer,
        "consistency_issues": validate_expert_consistency(t),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> &'static str {
        // Mirrors the native emitter's record shapes.
        r#"{"schema":1,"kind":"header","node":"WIN","ts":"2026-12-17T00:00:00Z","detail":true,"placement_total":2,"placement_detailed":2}
{"schema":1,"kind":"phase","node":"WIN","ts":"x","t_us":1,"phase":"model_metadata_load","duration_ns":1000}
{"schema":1,"kind":"phase","node":"WIN","ts":"x","t_us":2,"phase":"weight_load","duration_ns":5000}
{"schema":1,"kind":"phase","node":"WIN","ts":"x","t_us":3,"phase":"graph_construct_reserve","duration_ns":200}
{"schema":1,"kind":"phase","node":"WIN","ts":"x","t_us":4,"phase":"prefill","duration_ns":800}
{"schema":1,"kind":"phase","node":"WIN","ts":"x","t_us":5,"phase":"decode","duration_ns":900}
{"schema":1,"kind":"placement","node":"WIN","ts":"x","t_us":6,"layer":3,"tensor":"blk.3.attn_q.weight","class":"attention","quant":"Q2_K","nbytes":100,"buft":"CUDA0","device":"CUDA0","remote":false,"mapped":false,"lazy":false,"cpu_override":false}
{"schema":1,"kind":"placement","node":"WIN","ts":"x","t_us":7,"layer":3,"tensor":"blk.3.ffn_gate_exps.weight","class":"expert","quant":"IQ2_XXS","nbytes":200,"buft":"CPU","device":"CPU","remote":false,"mapped":true,"lazy":true,"cpu_override":true}
{"schema":1,"kind":"counters","values":{"rpc_transfer_bytes":4096,"rpc_transfer_calls":2}}
{"schema":1,"kind":"placement_aggregate","bytes_by_device":{"CUDA0":100,"CPU":200},"bytes_by_class":{"attention":100,"expert":200}}
{"schema":1,"kind":"diag","node":"WIN","input_tokens":[1,2,3],"topk":[{"id":10,"score":1.0},{"id":11,"score":0.5}],"eos_rank":5,"eos_score":0.1,"has_nan":false,"has_inf":false,"greedy":[10,11,12]}"#
    }

    #[test]
    fn ingest_fixture() {
        let t = ingest(fixture()).unwrap();
        assert_eq!(t.line_count, 11);
        assert_eq!(t.phases.len(), 5);
        assert_eq!(t.placements.len(), 2);
        assert_eq!(t.counters.get("rpc_transfer_bytes"), Some(&4096));
        assert!(t.placement_aggregate.is_some());
        assert!(t.diag.is_some());
        assert!(t.schema_mismatch.is_empty());
    }

    #[test]
    fn phases_all_present_no_invalid() {
        let t = ingest(fixture()).unwrap();
        let v = validate_phases(&t);
        assert!(
            v.unavailable.is_empty(),
            "unexpected unavailable: {:?}",
            v.unavailable
        );
        assert!(v.invalid.is_empty());
        assert_eq!(v.present.len(), 5);
    }

    #[test]
    fn missing_phase_is_unavailable_not_fabricated() {
        // drop the decode phase
        let jsonl: String = fixture()
            .lines()
            .filter(|l| !l.contains("\"phase\":\"decode\""))
            .collect::<Vec<_>>()
            .join("\n");
        let t2 = ingest(&jsonl).unwrap();
        let v = validate_phases(&t2);
        assert_eq!(v.unavailable, vec!["decode".to_string()]);
    }

    #[test]
    fn negative_duration_is_invalid() {
        let t = ingest(fixture()).unwrap();
        let mut t2 = t.clone();
        t2.phases[0].duration_ns = -5;
        let v = validate_phases(&t2);
        assert_eq!(v.invalid.len(), 1);
    }

    #[test]
    fn placement_expectation_matches_source_derivation() {
        // ts 1,5 / -ngl 40 / n_layer 40: CUDA layers 1-7, RPC 8-39+output.
        let exp = PlacementExpectation {
            n_layer: 40,
            n_gpu_layers: 40,
            ts: [1.0, 5.0],
            ncmoe: 35,
            device_names: ["CUDA0".into(), "RPC0".into()],
        };
        assert_eq!(expected_layer_device(0, &exp), "CPU"); // input layer
        assert_eq!(expected_layer_device(1, &exp), "CUDA0");
        assert_eq!(expected_layer_device(7, &exp), "CUDA0");
        assert_eq!(expected_layer_device(8, &exp), "RPC0");
        assert_eq!(expected_layer_device(39, &exp), "RPC0");
        // experts: < ncmoe -> CPU, else layer device
        assert_eq!(expected_expert_device(3, &exp), "CPU");
        assert_eq!(expected_expert_device(36, &exp), "RPC0");
    }

    #[test]
    fn validate_placement_fixture_consistent() {
        let exp = PlacementExpectation {
            n_layer: 40,
            n_gpu_layers: 40,
            ts: [1.0, 5.0],
            ncmoe: 35,
            device_names: ["CUDA0".into(), "RPC0".into()],
        };
        let t = ingest(fixture()).unwrap();
        // layer 3 attention on CUDA0 (expected CUDA0), layer 36 expert CPU override
        let m = validate_placement(&t, &exp);
        assert!(m.is_empty(), "unexpected mismatches: {m:?}");
    }

    #[test]
    fn validate_placement_detects_mismatch() {
        let exp = PlacementExpectation {
            n_layer: 40,
            n_gpu_layers: 40,
            ts: [1.0, 5.0],
            ncmoe: 35,
            device_names: ["CUDA0".into(), "RPC0".into()],
        };
        let mut t = ingest(fixture()).unwrap();
        // force layer 3 attention onto RPC0 (wrong for this split)
        t.placements[0]["device"] = json!("RPC0");
        let m = validate_placement(&t, &exp);
        assert_eq!(m.len(), 1);
    }

    #[test]
    fn diag_compare_within_tolerance() {
        let t = ingest(fixture()).unwrap();
        let a = t.diag.clone().unwrap();
        // b: same top-k, tiny score jitter, same greedy
        let mut b = a.clone();
        b["topk"][0]["score"] = json!(1.005);
        let cmp = compare_diag(&a, &b, &DiagTolerances::default());
        assert!(cmp.pass);
        assert!((cmp.topk_overlap - 1.0).abs() < 1e-9);
        assert!(cmp.max_score_delta.unwrap() <= 1e-2);
    }

    #[test]
    fn diag_compare_nan_mismatch_fails() {
        let t = ingest(fixture()).unwrap();
        let a = t.diag.clone().unwrap();
        let mut b = a.clone();
        b["has_nan"] = json!(true);
        let cmp = compare_diag(&a, &b, &DiagTolerances::default());
        assert!(!cmp.pass);
        assert!(cmp.nan_mismatch);
    }

    #[test]
    fn native_exception_reexport() {
        let v = native_exception(-1073741571).unwrap();
        assert_eq!(v["name"], "STATUS_STACK_OVERFLOW");
    }

    // ---- M2-1 RPC telemetry fixtures ----

    fn rpc_fixture() -> &'static str {
        // Mirrors the loopback emitter output (metadata-only run: init traffic,
        // no inference). requests = responses = 5 here for a compact fixture.
        r#"{"schema":1,"kind":"rpc_header","node":"WIN","run_id":42,"conn_id":1,"ts":"x","t_us":1,"endpoint":"127.0.0.1:1","detail":false}
{"schema":1,"kind":"rpc_summary","node":"WIN","run_id":42,"conn_id":1,"ts":"x","t_us":2,"requests":5,"responses":5,"bytes_sent":105,"bytes_recv":90,"payload_sent":60,"protocol_overhead_bytes":85,"errors":0,"connections":1,"reconnects":0,"tensor_upload_bytes":60,"tensor_download_bytes":0,"graph_compute":0,"copy_tensor":0}
{"schema":1,"kind":"rpc_commands","node":"WIN","run_id":42,"conn_id":1,"ts":"x","t_us":3,"commands":[{"cmd":"HELLO","req":1,"rsp":1,"req_bytes":25,"rsp_bytes":26,"errors":0},{"cmd":"GET_DEVICE_MEMORY","req":4,"rsp":4,"req_bytes":52,"rsp_bytes":64,"errors":0}]}
{"schema":1,"kind":"rpc_cache","node":"WIN","run_id":42,"conn_id":1,"ts":"x","t_us":4,"lookups":3,"hits":2,"misses":1,"avoided_bytes":120,"transferred_bytes":60}
{"schema":1,"kind":"rpc_rtt","node":"WIN","run_id":42,"conn_id":1,"ts":"x","t_us":5,"count":5,"sum_ns":5000,"max_ns":2000,"min_ns":500,"avg_ns":1000,"buckets_ns":{"lt_100us":0,"lt_1ms":2,"lt_10ms":3,"lt_100ms":0,"ge_100ms":0}}
{"schema":1,"kind":"rpc_phase","node":"WIN","run_id":42,"conn_id":1,"ts":"x","t_us":6,"init_bytes":105,"inference_bytes":0,"init_requests":5,"inference_requests":0}"#
    }

    #[test]
    fn rpc_ingest_fixture() {
        let t = ingest_rpc(rpc_fixture()).unwrap();
        assert!(t.present);
        assert_eq!(t.line_count, 6);
        assert_eq!(t.node.as_deref(), Some("WIN"));
        let h = t.header.as_ref().unwrap();
        assert_eq!(h.run_id, Some(42));
        assert_eq!(h.conn_id, Some(1));
        let s = t.summary.as_ref().unwrap();
        assert_eq!(s.requests, 5);
        assert_eq!(s.bytes_sent, 105);
        assert_eq!(s.protocol_overhead_bytes, 85);
        assert_eq!(t.commands.len(), 2);
        assert_eq!(t.commands[0].cmd, "HELLO");
        let c = t.cache.as_ref().unwrap();
        assert_eq!((c.hits, c.misses, c.lookups), (2, 1, 3));
        let r = t.rtt.as_ref().unwrap();
        assert_eq!(r.avg_ns, 1000);
        let p = t.phase.as_ref().unwrap();
        assert_eq!(p.init_bytes, 105);
        assert_eq!(p.inference_bytes, 0);
        assert!(t.schema_mismatch.is_empty());
    }

    #[test]
    fn rpc_consistency_passes_on_fixture() {
        let t = ingest_rpc(rpc_fixture()).unwrap();
        let issues = validate_rpc_consistency(&t);
        assert!(issues.is_empty(), "unexpected issues: {issues:?}");
    }

    #[test]
    fn rpc_consistency_detects_bad_overhead() {
        let mut t = ingest_rpc(rpc_fixture()).unwrap();
        // corrupt the overhead: 5*9 + 5*8 = 85, set it to 999
        t.summary.as_mut().unwrap().protocol_overhead_bytes = 999;
        let issues = validate_rpc_consistency(&t);
        assert!(issues.iter().any(|i| i.check == "protocol_overhead"));
    }

    #[test]
    fn rpc_consistency_detects_command_sum_mismatch() {
        let mut t = ingest_rpc(rpc_fixture()).unwrap();
        // drop a command's requests so the per-command sum != total
        t.commands[1].req = 1; // was 4; sum becomes 1+1=2 != 5
        let issues = validate_rpc_consistency(&t);
        assert!(issues.iter().any(|i| i.check == "commands_req_sum"));
    }

    #[test]
    fn rpc_consistency_detects_cache_mismatch() {
        let mut t = ingest_rpc(rpc_fixture()).unwrap();
        t.cache.as_mut().unwrap().hits = 5; // 5 + 1 != 3
        let issues = validate_rpc_consistency(&t);
        assert!(issues.iter().any(|i| i.check == "cache_hits_misses"));
    }

    #[test]
    fn rpc_consistency_detects_phase_split_mismatch() {
        let mut t = ingest_rpc(rpc_fixture()).unwrap();
        t.phase.as_mut().unwrap().inference_bytes = 50; // 105 + 50 != 105
        let issues = validate_rpc_consistency(&t);
        assert!(issues
            .iter()
            .any(|i| i.check == "phase_split_matches_bytes_sent"));
    }

    #[test]
    fn rpc_missing_data_is_unavailable_not_fabricated() {
        // empty input -> present with no summary; consistency flags it
        let t = ingest_rpc("").unwrap();
        assert!(t.summary.is_none());
        let issues = validate_rpc_consistency(&t);
        assert!(issues.iter().any(|i| i.check == "summary_present"));
        // benchmark summary marks missing sections null, not zero-filled
        let bench = rpc_benchmark_summary(&t);
        assert_eq!(bench["present"], false);
        assert!(bench["summary"].is_null());
    }

    #[test]
    fn rpc_benchmark_summary_machine_readable() {
        let t = ingest_rpc(rpc_fixture()).unwrap();
        let bench = rpc_benchmark_summary(&t);
        assert_eq!(bench["present"], true);
        assert_eq!(bench["node"], "WIN");
        assert_eq!(bench["run_id"], 42);
        assert!(bench["summary"]["requests"].as_i64() == Some(5));
        assert!(bench["consistency_issues"].as_array().unwrap().is_empty());
    }

    // ---- Beast M3: worker-local load telemetry (additive rpc_summary fields) ----

    #[test]
    fn rpc_m3_fields_default_zero_on_m2_capture() {
        // The M2 fixture carries no M3 keys; they must parse as 0 (fully
        // backward compatible) and the M3 invariants hold trivially.
        let t = ingest_rpc(rpc_fixture()).unwrap();
        let s = t.summary.as_ref().unwrap();
        assert_eq!(s.load_tensor_hits, 0);
        assert_eq!(s.load_tensor_misses, 0);
        assert_eq!(s.local_bytes_loaded, 0);
        let issues = validate_rpc_consistency(&t);
        assert!(issues.is_empty(), "M2 capture must stay clean: {issues:?}");
    }

    #[test]
    fn rpc_m3_fields_parse_when_present() {
        let jsonl = r#"{"schema":1,"kind":"rpc_header","node":"WIN","run_id":7,"conn_id":1,"ts":"x","t_us":1,"endpoint":"127.0.0.1:1","detail":false}
{"schema":1,"kind":"rpc_summary","node":"WIN","run_id":7,"conn_id":1,"ts":"x","t_us":2,"requests":2,"responses":2,"bytes_sent":34,"bytes_recv":16,"payload_sent":0,"protocol_overhead_bytes":34,"errors":0,"connections":1,"reconnects":0,"tensor_upload_bytes":0,"tensor_download_bytes":0,"graph_compute":0,"copy_tensor":0,"load_tensor_hits":3,"load_tensor_misses":1,"local_bytes_loaded":1234}"#;
        let t = ingest_rpc(jsonl).unwrap();
        let s = t.summary.as_ref().unwrap();
        assert_eq!(s.load_tensor_hits, 3);
        assert_eq!(s.load_tensor_misses, 1);
        assert_eq!(s.local_bytes_loaded, 1234);
        // hits>0 and bytes>0 => M3 invariants satisfied, capture stays clean
        let issues = validate_rpc_consistency(&t);
        assert!(issues.is_empty(), "unexpected issues: {issues:?}");
    }

    #[test]
    fn rpc_m3_hits_without_bytes_flagged() {
        let mut t = ingest_rpc(rpc_fixture()).unwrap();
        t.summary.as_mut().unwrap().load_tensor_hits = 3; // bytes stays 0
        let issues = validate_rpc_consistency(&t);
        assert!(issues
            .iter()
            .any(|i| i.check == "local_load_hits_imply_bytes"));
    }

    #[test]
    fn rpc_m3_bytes_without_hits_flagged() {
        let mut t = ingest_rpc(rpc_fixture()).unwrap();
        t.summary.as_mut().unwrap().local_bytes_loaded = 500; // hits stays 0
        let issues = validate_rpc_consistency(&t);
        assert!(issues.iter().any(|i| i.check == "local_bytes_imply_hits"));
    }

    // ---- M2-2 scheduler telemetry fixtures ----

    fn sched_fixture() -> &'static str {
        // Mirrors the loopback emitter: a 3-device split graph (CPU input,
        // CUDA0, RPC0) + the Phase D observed HC pre/post fallbacks.
        r#"{"schema":1,"kind":"sched_summary","node":"WIN","ts":"x","t_us":1,"split_events":1,"n_splits":3,"n_copies":1,"n_nodes":100,"devices":["CUDA0","RPC0","CPU"],"splits":[{"backend_id":2,"device":"CPU","i_start":0,"i_end":10,"n_nodes":10},{"backend_id":0,"device":"CUDA0","i_start":10,"i_end":40,"n_nodes":30},{"backend_id":1,"device":"RPC0","i_start":40,"i_end":100,"n_nodes":60}],"compute_submits":2,"compute_syncs":2,"submission_ns_total":2000,"sync_wait_ns_total":5000}
{"schema":1,"kind":"sched_compute","node":"WIN","ts":"x","t_us":2,"submission_ns":1000,"sync_wait_ns":2500}
{"schema":1,"kind":"sched_compute","node":"WIN","ts":"x","t_us":3,"submission_ns":1000,"sync_wait_ns":2500}
{"schema":1,"kind":"sched_fused_op","node":"WIN","ts":"x","t_us":4,"name":"fused DeepSeek V4 HC pre","enabled_before":true,"enabled_after":false,"device_mismatch":true,"layer":8,"requested_device":"RPC0","fused_device":"CUDA0","reason":"device_mismatch_missing_support"}
{"schema":1,"kind":"sched_fused_op","node":"WIN","ts":"x","t_us":5,"name":"fused DeepSeek V4 HC comb","enabled_before":true,"enabled_after":true,"device_mismatch":false,"layer":-1,"requested_device":"n/a","fused_device":"n/a","reason":"ok"}"#
    }

    #[test]
    fn sched_ingest_fixture() {
        let t = ingest_sched(sched_fixture()).unwrap();
        assert!(t.present);
        assert_eq!(t.line_count, 5);
        assert_eq!(t.node.as_deref(), Some("WIN"));
        let s = t.summary.as_ref().unwrap();
        assert_eq!(s.n_splits, 3);
        assert_eq!(s.n_nodes, 100);
        assert_eq!(s.devices, vec!["CUDA0", "RPC0", "CPU"]);
        assert_eq!(s.splits.len(), 3);
        assert_eq!(t.computes.len(), 2);
        assert_eq!(t.fused_ops.len(), 2);
        assert_eq!(t.fused_ops[0].name, "fused DeepSeek V4 HC pre");
        assert!(t.fused_ops[0].device_mismatch);
        assert_eq!(t.fused_ops[0].layer, 8);
        assert!(t.schema_mismatch.is_empty());
    }

    #[test]
    fn sched_consistency_passes_on_fixture() {
        let t = ingest_sched(sched_fixture()).unwrap();
        let issues = validate_sched_consistency(&t);
        assert!(issues.is_empty(), "unexpected issues: {issues:?}");
    }

    #[test]
    fn sched_consistency_detects_split_node_mismatch() {
        let mut t = ingest_sched(sched_fixture()).unwrap();
        // corrupt: make splits sum != n_nodes
        t.summary.as_mut().unwrap().splits[0].n_nodes = 999;
        let issues = validate_sched_consistency(&t);
        assert!(issues.iter().any(|i| i.check == "split_nodes_sum"));
    }

    #[test]
    fn sched_consistency_detects_fused_op_inconsistency() {
        let mut t = ingest_sched(sched_fixture()).unwrap();
        // HC comb: enabled_after=true but device_mismatch=true would be inconsistent;
        // set mismatch=true while enabled_after=true (invariant: after == !mismatch)
        t.fused_ops[1].device_mismatch = true; // enabled_after still true -> inconsistent
        let issues = validate_sched_consistency(&t);
        assert!(issues.iter().any(|i| i.check == "fused_op_resolution"));
    }

    #[test]
    fn sched_missing_data_is_unavailable() {
        let t = ingest_sched("").unwrap();
        assert!(!t.present);
        assert!(t.summary.is_none());
        let issues = validate_sched_consistency(&t);
        assert!(issues.iter().any(|i| i.check == "summary_present"));
        let bench = sched_benchmark_summary(&t);
        assert_eq!(bench["present"], false);
        assert!(bench["summary"].is_null());
    }

    #[test]
    fn sched_benchmark_summary_studio_ready() {
        let t = ingest_sched(sched_fixture()).unwrap();
        let bench = sched_benchmark_summary(&t);
        assert_eq!(bench["present"], true);
        assert_eq!(bench["node"], "WIN");
        // Studio-timeline-relevant fields preserved (per-node, not synthesized)
        assert!(bench["summary"]["splits"].is_array());
        assert!(bench["fused_ops"].is_array());
        assert!(bench["consistency_issues"].as_array().unwrap().is_empty());
    }

    // ---- M2-3 expert / engram / SSD-IO fixtures ----

    fn expert_fixture() -> &'static str {
        // Synthetic MoE (8 experts, top-2) + engram, host-accessible indices.
        // Histogram: e0=500 e1=300 e2..e7=25 each -> total 950.
        // Working set: 80%->2 experts, 90%->5, 95%->7 (see locality test).
        r#"{"schema":1,"kind":"expert_header","node":"WIN","schema_version":1,"run_id":7,"mode":"detailed","platform":"windows","n_layers":1,"n_experts":8,"n_experts_used":2,"is_moe":true,"engram_present":true,"mmap_total_bytes":5000000000,"expert_tensor_bytes_est":800000000}
{"schema":1,"kind":"expert_io_phase","node":"WIN","phase":"init","duration_ns":1000000,"n_tokens":0,"read_ops":5,"read_bytes":1000,"page_faults":10,"working_set_bytes":200000000}
{"schema":1,"kind":"expert_io_phase","node":"WIN","phase":"prefill","duration_ns":2000000,"n_tokens":10,"read_ops":20,"read_bytes":5000,"page_faults":50,"working_set_bytes":210000000}
{"schema":1,"kind":"expert_io_phase","node":"WIN","phase":"decode","duration_ns":3000000,"n_tokens":30,"read_ops":15,"read_bytes":3000,"page_faults":100,"working_set_bytes":220000000}
{"schema":1,"kind":"expert_layer","node":"WIN","layer_id":0,"phase":"decode","device":"CUDA0","n_tokens":30,"n_selections":950,"unique_experts":8,"indices_host_accessible":true,"expert_counts":{"0":500,"1":300,"2":25,"3":25,"4":25,"5":25,"6":25,"7":25}}
{"schema":1,"kind":"expert_engram","node":"WIN","engram_present":true,"mapped_bytes":1000000,"lookup_count":50,"device":"CPU"}
{"schema":1,"kind":"expert_summary","node":"WIN","total_selections":950,"unique_experts_touched":8,"total_read_bytes":9000,"total_page_faults":160,"engram_present":true,"indices_host_accessible_layers":1,"consistency":{}}"#
    }

    #[test]
    fn expert_ingest_fixture() {
        let t = ingest_expert(expert_fixture()).unwrap();
        assert!(t.present);
        assert_eq!(t.line_count, 7);
        let h = t.header.as_ref().unwrap();
        assert!(h.is_moe);
        assert_eq!(h.n_experts, 8);
        assert!(h.engram_present);
        assert_eq!(h.platform, "windows");
        assert_eq!(t.io_phases.len(), 3);
        assert_eq!(t.layers.len(), 1);
        assert_eq!(t.layers[0].expert_counts.get(&0), Some(&500));
        assert!(t.layers[0].indices_host_accessible);
        assert!(t.engram.as_ref().unwrap().engram_present);
        assert!(t.schema_mismatch.is_empty());
    }

    #[test]
    fn expert_consistency_passes_on_fixture() {
        let t = ingest_expert(expert_fixture()).unwrap();
        let issues = validate_expert_consistency(&t);
        assert!(issues.is_empty(), "unexpected issues: {issues:?}");
    }

    #[test]
    fn expert_locality_working_set_math() {
        // 8 experts: e0=500 e1=300 e2..e7=25 -> total 950.
        // 80% (760) -> top-2 (800); 90% (855) -> top-5 (875); 95% (902.5) -> top-7 (925).
        // bytes_per_expert = 800000000 / 8 = 100000000 (0.1 GB).
        let mut counts: BTreeMap<i64, i64> = BTreeMap::new();
        counts.insert(0, 500);
        counts.insert(1, 300);
        for i in 2..8 {
            counts.insert(i, 25);
        }
        let loc = expert_locality(&counts, Some(100000000.0)).unwrap();
        let cov = loc["working_set_coverage"].as_array().unwrap();
        assert_eq!(cov.len(), 3);
        assert_eq!(cov[0]["target"].as_f64().unwrap(), 0.80);
        assert_eq!(cov[0]["experts_needed"].as_i64().unwrap(), 2);
        assert!((cov[0]["expert_fraction"].as_f64().unwrap() - 0.25).abs() < 1e-9);
        assert!((cov[0]["estimated_gb"].as_f64().unwrap() - 0.2).abs() < 1e-9);
        assert_eq!(cov[1]["target"].as_f64().unwrap(), 0.90);
        assert_eq!(cov[1]["experts_needed"].as_i64().unwrap(), 5);
        assert!((cov[1]["estimated_gb"].as_f64().unwrap() - 0.5).abs() < 1e-9);
        assert_eq!(cov[2]["target"].as_f64().unwrap(), 0.95);
        assert_eq!(cov[2]["experts_needed"].as_i64().unwrap(), 7);
        assert!((cov[2]["estimated_gb"].as_f64().unwrap() - 0.7).abs() < 1e-9);
        // skew: top-decile of 8 experts = 1 expert (decile = max(1, 0.8) = 1)... use top expert share
        assert!((loc["top_expert_share"].as_f64().unwrap() - 500.0 / 950.0).abs() < 1e-9);
    }

    #[test]
    fn expert_locality_empty_is_none() {
        let counts: BTreeMap<i64, i64> = BTreeMap::new();
        assert!(expert_locality(&counts, Some(1.0)).is_none());
    }

    #[test]
    fn expert_locality_per_layer_math() {
        // 2 layers x 4 experts. layer0: 10,5,3,2 ; layer1: 8,8,2,2 -> total 40,
        // unique (layer,expert) pairs 8, full pair space 2*4 = 8.
        // sorted desc: [10,8,8,5,3,2,2,2]; cum: 10,18,26,31,34,36,38,40.
        // coverage 50%(20)->3, 80%(32)->5, 90%(36)->6, 95%(38)->7.
        // bytes/expert = 1 GB -> estimated_gb = needed * 1; fraction = needed/8.
        // cache [2,4,8] GB -> fit 2/4/8 -> hit 18/31/40 -> rate .45/.775/1.0.
        let mut pc: BTreeMap<(i64, i64), i64> = BTreeMap::new();
        pc.insert((0, 0), 10);
        pc.insert((0, 1), 5);
        pc.insert((0, 2), 3);
        pc.insert((0, 3), 2);
        pc.insert((1, 0), 8);
        pc.insert((1, 1), 8);
        pc.insert((1, 2), 2);
        pc.insert((1, 3), 2);
        // bytes_per_expert is in BYTES: 1 GB = 1e9 -> estimated_gb = needed * 1.
        let loc =
            expert_locality_per_layer(&pc, Some(1_000_000_000.0), &[2.0, 4.0, 8.0], 2, 4).unwrap();
        assert_eq!(loc["total_activations"].as_i64().unwrap(), 40);
        assert_eq!(loc["unique_pairs"].as_i64().unwrap(), 8);
        assert_eq!(loc["total_pair_space"].as_i64().unwrap(), 8);
        let cov = loc["working_set_coverage"].as_array().unwrap();
        assert_eq!(cov.len(), 4);
        assert_eq!(cov[0]["target"].as_f64().unwrap(), 0.50);
        assert_eq!(cov[0]["experts_needed"].as_i64().unwrap(), 3);
        assert!((cov[0]["estimated_gb"].as_f64().unwrap() - 3.0).abs() < 1e-9);
        assert!((cov[0]["expert_fraction"].as_f64().unwrap() - 3.0 / 8.0).abs() < 1e-9);
        assert_eq!(cov[1]["experts_needed"].as_i64().unwrap(), 5);
        assert_eq!(cov[2]["experts_needed"].as_i64().unwrap(), 6);
        assert_eq!(cov[3]["experts_needed"].as_i64().unwrap(), 7);
        let sim = loc["cache_simulation"].as_array().unwrap();
        assert_eq!(sim.len(), 3);
        assert_eq!(sim[0]["experts_fit"].as_i64().unwrap(), 2);
        assert!((sim[0]["hit_rate"].as_f64().unwrap() - 0.45).abs() < 1e-9);
        assert_eq!(sim[1]["experts_fit"].as_i64().unwrap(), 4);
        assert!((sim[1]["hit_rate"].as_f64().unwrap() - 0.775).abs() < 1e-9);
        assert_eq!(sim[2]["experts_fit"].as_i64().unwrap(), 8);
        assert!((sim[2]["hit_rate"].as_f64().unwrap() - 1.0).abs() < 1e-9);
        let pl = &loc["per_layer_unique"];
        assert_eq!(pl["n_experts_per_layer"].as_i64().unwrap(), 4);
        assert_eq!(pl["min"].as_i64().unwrap(), 4);
        assert_eq!(pl["max"].as_i64().unwrap(), 4);
    }

    #[test]
    fn expert_locality_per_layer_empty_is_none() {
        let pc: BTreeMap<(i64, i64), i64> = BTreeMap::new();
        assert!(expert_locality_per_layer(&pc, Some(1.0), &[40.0], 2, 4).is_none());
    }

    #[test]
    fn expert_io_phase_reconciliation() {
        let t = ingest_expert(expert_fixture()).unwrap();
        let prefill = t.io_phases.iter().find(|p| p.phase == "prefill").unwrap();
        assert!((prefill.read_bytes_per_token.unwrap() - 500.0).abs() < 1e-9); // 5000/10
        let decode = t.io_phases.iter().find(|p| p.phase == "decode").unwrap();
        assert!((decode.read_bytes_per_token.unwrap() - 100.0).abs() < 1e-9); // 3000/30
        let init = t.io_phases.iter().find(|p| p.phase == "init").unwrap();
        assert_eq!(init.read_bytes_per_token.unwrap(), 0.0); // init => 0
                                                             // summary total == sum of phase read_bytes (9000)
        assert_eq!(t.summary.as_ref().unwrap().total_read_bytes, 9000);
    }

    #[test]
    fn expert_non_moe_non_engram_graceful() {
        // non-MoE, non-Engram: is_moe=false, n_experts=0, no histograms
        let jsonl = r#"{"schema":1,"kind":"expert_header","node":"WIN","schema_version":1,"run_id":1,"mode":"aggregate","platform":"linux","n_layers":2,"n_experts":0,"n_experts_used":0,"is_moe":false,"engram_present":false,"mmap_total_bytes":1000,"expert_tensor_bytes_est":0}
{"schema":1,"kind":"expert_io_phase","node":"WIN","phase":"init","duration_ns":100,"n_tokens":0,"read_ops":1,"read_bytes":500,"page_faults":5}
{"schema":1,"kind":"expert_layer","node":"WIN","layer_id":0,"phase":"decode","device":"CPU","n_tokens":5,"n_selections":0,"unique_experts":0,"indices_host_accessible":false,"expert_counts":{}}"#;
        let t = ingest_expert(jsonl).unwrap();
        assert!(!t.header.as_ref().unwrap().is_moe);
        // consistency passes (is_moe == (n_experts>0))
        let issues = validate_expert_consistency(&t);
        assert!(issues.is_empty(), "unexpected: {issues:?}");
        // benchmark summary: locality null (no histograms), flags correct
        let bench = expert_benchmark_summary(&t);
        assert_eq!(bench["is_moe"], false);
        assert_eq!(bench["engram_present"], false);
        assert_eq!(bench["indices_host_accessible"], false);
        assert!(bench["expert_locality"].is_null());
    }

    #[test]
    fn expert_missing_data_unavailable() {
        let t = ingest_expert("").unwrap();
        assert!(!t.present);
        assert!(t.header.is_none());
        let bench = expert_benchmark_summary(&t);
        assert_eq!(bench["present"], false);
        assert!(bench["expert_locality"].is_null());
    }

    #[test]
    fn expert_benchmark_summary_studio_ready() {
        let t = ingest_expert(expert_fixture()).unwrap();
        let bench = expert_benchmark_summary(&t);
        assert_eq!(bench["present"], true);
        assert_eq!(bench["is_moe"], true);
        assert_eq!(bench["indices_host_accessible"], true);
        // phase breakdown present
        assert!(bench["phase_breakdown"]["prefill"]["read_bytes"].as_i64() == Some(5000));
        // locality computed
        assert!(bench["expert_locality"]["working_set_coverage"].is_array());
        assert!(bench["consistency_issues"].as_array().unwrap().is_empty());
    }
}
