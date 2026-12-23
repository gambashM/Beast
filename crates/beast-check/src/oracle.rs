//! N1 oracle-parity gate (`beast-check oracle`) — G1v2 parity (ADR-0005).
//!
//! Compares two diag-schema JSON captures — the frozen oracle reference
//! (e.g. artifacts/native/gate0/diag-bench.json) vs the beast-native output —
//! under the G1v2 criteria and exits non-zero on any failure.
//!
//! WHY chaos-tolerant end-to-end (ADR-0005, supersedes ADR-0004's numeric
//! gate criteria): the oracle's top-k window carries near-ties (boundary gaps
//! 1.7e-5..0.13; 176 near-tie router top-6 flips at nt=8), so ANY correct
//! non-bit-exact implementation decorrelates from a single oracle sample by
//! the documented chaos floor (inter-implementation spread 2.9-4.1 nats;
//! oracle-internal 1.2-1.3 nats across its own thread/CUDA configs). ADR-0004
//! proved the overlap >= 0.6 / delta <= 4.0 hard-fail is a near-tie roulette
//! that blocks every fast path (N2-2: numerically excellent sm_75 kernels at
//! G-1a parity ~1e-7 FAILED end-to-end purely on reorder decorrelation,
//! forcing a 35x-slower bit-exact rewrite). G1v2 splits the two questions:
//! kernel CORRECTNESS is proven hermetically per-kernel vs the spec-exact
//! scalar `quant/matmul.rs` (the strict kernel gate — separate tests), while
//! this end-to-end gate only checks the capture stays inside the CHAOS CLOUD.
//!
//! G1v2 gate (ADR-0005, 2026-12-22):
//!   - ENFORCED at nt >= min_numeric_tokens (8): window-logit cosine over
//!     shared top-k ids >= 0.985 (raised from ADR-0004's 0.97 — the cloud is
//!     tight enough that 0.985 still excludes a genuine defect), AND
//!     symmetrized KL-divergence over the shared-window softmax <= kl_max
//!     (default 1.0, calibrated: measured chaos pairs KL_sym 0.05-0.09
//!     oracle-internal / 0.436 baseline / 0.475 worst cached nt=8 pair; the
//!     threshold is >= 2x the worst chaos pair and far below defect-scale
//!     divergence). Below nt=8 these are REPORTED, not gated (nt=1's EOG-
//!     inflated numbers would false-fail).
//!   - INFORMATIONAL (computed + reported, NEVER pass-fail — the ADR-0004
//!     retirement extended): topk overlap, max score delta (the near-tie
//!     roulette), EOS rank/score, greedy tokens, greedy text.
//!   - zero NaN/Inf in BOTH outputs is ALWAYS enforced (correctness invariant,
//!     not a parity tolerance).
//!   - coherent generation (topically on-prompt) is a HUMAN-verified criterion
//!     (the engine's gate0 continuation "# Fibonacci with memoization\ndef"
//!     was verified coherent); it is not automatable here.
//!   - `--bit-exact` (debug/bisection mode, ADR-0005 §3): instead of the
//!     chaos-tolerant cloud check, require BIT-IDENTITY of the whole top-k
//!     window (same ids in the same order, same scores exactly) against the
//!     scalar reference capture — the N2-2 strict comparison used for
//!     regression bisection. Never a shipping gate.
//!
//! Reuse (one tolerance source, per PLAN.md D8): `telemetry::compare_diag`
//! supplies the raw topk-overlap fraction and max shared-id score delta
//! (its own `pass` field is ignored; the gate applies the G1 envelope here).
//!
//! Diag capture schema (gate0 diag-bench.json, LLAMA_BEAST_DIAG):
//!   {"schema":1,"kind":"diag","node":...,"input_tokens":[...],
//!    "topk":[{"id":int,"score":f64},...],"eos_rank":int,"eos_score":f64,
//!    "has_nan":bool,"has_inf":bool,"greedy":[token ids]}
//! A file may be either the direct diag JSON object or a telemetry JSONL
//! capture containing a `kind:"diag"` record; both load via `load_diag`.
//!
//! Exit codes follow the crate convention (cli.rs header): 0 pass,
//! 1 gate failure, 2 usage/IO/parse error.
//!
//! Safe Rust only (crate-wide design rule, ADR-0002): no `unsafe` here.

use std::path::Path;

use serde_json::{json, Value};

use crate::telemetry::{compare_diag, DiagTolerances};

/// Exit code: gate passed (all checks within declared tolerances).
pub const EXIT_PASS: i32 = 0;
/// Exit code: gate failed (a tolerance or contract check was violated).
pub const EXIT_FAIL: i32 = 1;
/// Exit code: usage / IO / parse error (gate could not be evaluated).
pub const EXIT_ERROR: i32 = 2;

/// G1v2 parity criteria (owner direction, 2026-12-22; ADR-0005).
///
/// Calibrated to the measured inter-implementation chaos cloud: the oracle
/// itself moves ~1.2-1.3 nats across thread/backend configs (oracle-internal
/// KL_sym 0.05-0.09), two spec-exact implementations sit 2.9-4.1 nats apart
/// (baseline nt=8 pair: delta 3.177 / overlap 0.65 / cosine 0.992659 /
/// KL_sym 0.436; worst cached nt=8 chaos pair KL_sym 0.475). G1v2 gates
/// cosine >= 0.985 + KL_sym <= 1.0 (>= 2x the worst chaos pair, far below
/// defect-scale divergence) and DEMOTES overlap/delta to informational. The
/// numeric criteria are enforced only at nt >= `min_numeric_tokens`
/// (multi-token references); the NaN/Inf-zero invariant is always enforced.
#[derive(Debug, Clone)]
pub struct ParityCriteria {
    /// Max absolute per-token score difference for tokens present in both
    /// top-k captures (G1: 4.0). G1v2: INFORMATIONAL — computed + reported,
    /// never pass-fail (the near-tie roulette; ADR-0005 §2).
    pub score_delta_max: f64,
    /// Min fraction of top-k ids that must appear in both captures (G1: 0.6).
    /// G1v2: INFORMATIONAL — computed + reported, never pass-fail.
    pub topk_overlap_min: f64,
    /// Min cosine similarity of the window-logit vector over the SHARED top-k
    /// ids (G1v2: 0.985, raised from ADR-0004's 0.97). ENFORCED at
    /// nt >= min_numeric_tokens. Computed from the two diag captures alone.
    pub cosine_min: f64,
    /// Max symmetrized KL-divergence between the ref/got softmax distributions
    /// over the SHARED top-k window (G1v2: 1.0 — the bounded-logit-drift cloud
    /// check; ADR-0005 §2). ENFORCED at nt >= min_numeric_tokens. Calibration:
    /// chaos pairs measure 0.05-0.09 (oracle-internal) / 0.436 (baseline) /
    /// 0.475 (worst cached nt=8); a defect-scale drift is multiple nats.
    pub kl_max: f64,
    /// Numeric criteria are enforced only when the reference has at least this
    /// many input tokens (G1: 8). Below it they are reported, not gated.
    pub min_numeric_tokens: usize,
    /// G1v2 debug/bisection mode (ADR-0005 §3): require BIT-IDENTITY of the
    /// whole top-k window (ids + order + scores) against the reference instead
    /// of the chaos-tolerant cloud check. Default OFF (never a shipping gate).
    pub bit_exact: bool,
}

impl Default for ParityCriteria {
    fn default() -> Self {
        ParityCriteria {
            score_delta_max: 4.0,
            topk_overlap_min: 0.6,
            cosine_min: 0.985,
            kl_max: 1.0,
            min_numeric_tokens: 8,
            bit_exact: false,
        }
    }
}

/// Load a diag record from file text. Accepts (a) a direct diag JSON object
/// (`{"schema":1,"kind":"diag",...}`, the LLAMA_BEAST_DIAG artifact shape,
/// e.g. gate0 diag-bench.json) or (b) a telemetry JSONL capture — reusing
/// `telemetry::ingest` to extract its `diag` record.
pub fn load_diag(text: &str) -> Result<Value, String> {
    let trimmed = text.trim();
    if !trimmed.is_empty() {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            if v.is_object() {
                if v.get("kind").and_then(Value::as_str) == Some("diag") {
                    return Ok(v);
                }
                // Bare diag snapshot without the kind field: accept only if it
                // actually carries the diag payload (fail-closed otherwise).
                if v.get("topk").is_some() {
                    return Ok(v);
                }
            }
        }
    }
    // Not a direct diag object: try JSONL telemetry capture ingestion.
    let ingested = crate::telemetry::ingest(text)?;
    ingested
        .diag
        .ok_or_else(|| "no kind:\"diag\" record found in file".to_string())
}

/// Exact greedy-TEXT replay comparison (byte-level). Under G1 this is
/// INFORMATIONAL (retired as a gate criterion — chaos flips near-tie tokens);
/// it is still computed and reported.
#[derive(Debug, Clone, serde::Serialize)]
pub struct TextReplay {
    /// false when no text pair was supplied (unavailable — never fabricated).
    pub present: bool,
    /// true when both texts are byte-identical.
    pub identical: bool,
    /// First diverging BYTE offset (None when identical).
    pub first_divergence_byte: Option<usize>,
    /// 1-based line of the first divergence (None when identical).
    pub first_divergence_line: Option<usize>,
    pub ref_len: Option<usize>,
    pub got_len: Option<usize>,
}

pub fn compare_text(ref_text: &str, got_text: &str) -> TextReplay {
    let identical = ref_text == got_text;
    let mut first_divergence_byte = None;
    let mut first_divergence_line = None;
    if !identical {
        let bytes_a = ref_text.as_bytes();
        let bytes_b = got_text.as_bytes();
        let n = bytes_a.len().min(bytes_b.len());
        let mut i = 0;
        while i < n && bytes_a[i] == bytes_b[i] {
            i += 1;
        }
        // If one is a prefix of the other, divergence is at the shorter end.
        first_divergence_byte = Some(i);
        first_divergence_line = Some(1 + ref_text[..i].matches('\n').count());
    }
    TextReplay {
        present: true,
        identical,
        first_divergence_byte,
        first_divergence_line,
        ref_len: Some(ref_text.len()),
        got_len: Some(got_text.len()),
    }
}

fn topk_array(v: &Value) -> Vec<Value> {
    v.get("topk")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

/// (id, score) pairs from a capture's topk array.
fn topk_pairs(v: &Value) -> Vec<(i64, f64)> {
    topk_array(v)
        .iter()
        .filter_map(|e| {
            let id = e.get("id").and_then(Value::as_i64)?;
            let sc = e.get("score").and_then(Value::as_f64)?;
            Some((id, sc))
        })
        .collect()
}

/// Window-logit cosine over the SHARED top-k ids of the two captures
/// (the quantity computable from the diag JSONs alone). None when there are
/// no shared ids or a zero-norm vector. This is the G1 cosine criterion's
/// input; measured 0.993 (nt=8) / 0.990 (nt=1) on the cached oracle pairs.
pub fn window_cosine(a: &Value, b: &Value) -> Option<f64> {
    let pa = topk_pairs(a);
    let pb = topk_pairs(b);
    let mb: std::collections::BTreeMap<i64, f64> = pb.into_iter().collect();
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut shared = 0usize;
    for (id, sa) in &pa {
        if let Some(sb) = mb.get(id) {
            dot += sa * sb;
            na += sa * sa;
            nb += sb * sb;
            shared += 1;
        }
    }
    if shared == 0 || na <= 0.0 || nb <= 0.0 {
        return None;
    }
    Some(dot / (na.sqrt() * nb.sqrt()))
}

/// Symmetrized KL-divergence between the ref/got softmax distributions over
/// the SHARED top-k window scores (the G1v2 bounded-logit-drift cloud check,
/// ADR-0005 §2). Both captures' scores are normalized over the intersection
/// of their top-k ids (max-subtracted exp for stability), then
/// KL(P_ref||P_got) + KL(P_got||P_ref). None when fewer than 2 shared ids
/// (degenerate window — fail-closed like `window_cosine`).
///
/// Calibration (measured, cached pairs, 2026-12-22): oracle-internal chaos
/// 0.053 (t1) / 0.092 (ngl1); engine-vs-oracle nt=8 baseline 0.436 (the
/// bit-exact-pack pair, delta 3.177 / cos 0.992659) and 0.475 worst cached
/// nt=8 pair (delta 4.425 / cos 0.994); the Task-1 reorder-tolerant kernel
/// diagnostics (delta 4.099 / cos 0.994058) sit inside the same cloud. A
/// defect-scale drift (garbage/wrong-scale logits) shifts the softmax mass to
/// different ids entirely — multiple nats (cf. the nt=1 cross pair at 3.006
/// from a moderate spread). Default bound 1.0 = >= 2x the worst chaos pair.
pub fn window_kl_sym(a: &Value, b: &Value) -> Option<f64> {
    let pa = topk_pairs(a);
    let pb = topk_pairs(b);
    let mb: std::collections::BTreeMap<i64, f64> = pb.into_iter().collect();
    let shared: Vec<(f64, f64)> = pa
        .iter()
        .filter_map(|(id, sa)| mb.get(id).map(|sb| (*sa, *sb)))
        .collect();
    if shared.len() < 2 {
        return None;
    }
    let softmax = |col: usize| -> Vec<f64> {
        let m = shared
            .iter()
            .map(|p| if col == 0 { p.0 } else { p.1 })
            .fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = shared
            .iter()
            .map(|p| (if col == 0 { p.0 } else { p.1 } - m).exp())
            .collect();
        let s: f64 = ex.iter().sum();
        ex.iter().map(|e| e / s).collect()
    };
    let p = softmax(0);
    let q = softmax(1);
    let kl = |p: &[f64], q: &[f64]| -> f64 {
        p.iter()
            .zip(q.iter())
            .filter(|(pi, _)| **pi > 0.0)
            .map(|(pi, qi)| pi * (pi / qi).ln())
            .sum()
    };
    Some(kl(&p, &q) + kl(&q, &p))
}

/// Bit-exact window identity (G1v2 `--bit-exact` debug mode, ADR-0005 §3):
/// the top-k id SEQUENCES must be equal and every shared-id score must be
/// bit-identical (f64 equality — the captures round-trip through JSON f64).
/// Returns Some(first-divergence description) on mismatch, None when the two
/// windows are bit-identical.
pub fn bit_exact_window_diff(a: &Value, b: &Value) -> Option<String> {
    let ta = topk_array(a);
    let tb = topk_array(b);
    if ta.len() != tb.len() {
        return Some(format!("topk length {} != {}", ta.len(), tb.len()));
    }
    for i in 0..ta.len() {
        let (ida, sa) = (ta[i].get("id"), ta[i].get("score"));
        let (idb, sb) = (tb[i].get("id"), tb[i].get("score"));
        if ida != idb {
            return Some(format!("topk[{i}] id {ida:?} != {idb:?}"));
        }
        match (sa.and_then(Value::as_f64), sb.and_then(Value::as_f64)) {
            (Some(x), Some(y)) if x == y => {}
            (x, y) => {
                return Some(format!(
                    "topk[{i}] score {x:?} != {y:?} (not bit-identical)"
                ))
            }
        }
    }
    None
}

/// Number of input tokens in a capture (0 when absent).
fn token_count(v: &Value) -> usize {
    v.get("input_tokens")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0)
}

/// First top-k array index where the token id differs, and the first index
/// where the score delta exceeds the declared tolerance (None = none found).
fn first_topk_divergence(
    a: &Value,
    b: &Value,
    tol: &DiagTolerances,
) -> (Option<usize>, Option<usize>) {
    let ta = topk_array(a);
    let tb = topk_array(b);
    let mut id_div = None;
    let mut score_div = None;
    for i in 0..ta.len().min(tb.len()) {
        let ida = ta[i].get("id").and_then(Value::as_i64);
        let idb = tb[i].get("id").and_then(Value::as_i64);
        if ida != idb {
            if id_div.is_none() {
                id_div = Some(i);
            }
            continue; // score comparison is undefined across different ids
        }
        if let (Some(sa), Some(sb)) = (
            ta[i].get("score").and_then(Value::as_f64),
            tb[i].get("score").and_then(Value::as_f64),
        ) {
            if (sa - sb).abs() > tol.score_delta_max && score_div.is_none() {
                score_div = Some(i);
            }
        }
    }
    (id_div, score_div)
}

/// First index where the greedy token sequences diverge (None when equal or
/// when either side lacks the array).
fn first_greedy_divergence(a: &Value, b: &Value) -> Option<usize> {
    let ga = a.get("greedy").and_then(Value::as_array)?;
    let gb = b.get("greedy").and_then(Value::as_array)?;
    for i in 0..ga.len().min(gb.len()) {
        if ga[i] != gb[i] {
            return Some(i);
        }
    }
    if ga.len() != gb.len() {
        return Some(ga.len().min(gb.len()));
    }
    None
}

/// Full G1v2 gate report. `text` is the optional (reference, got) text pair for
/// the informational greedy-text replay compare.
#[derive(Debug, Clone, serde::Serialize)]
pub struct OracleReport {
    pub pass: bool,
    /// Human-readable failure reasons (empty on pass).
    pub reasons: Vec<String>,
    /// G1v2 criteria used (JSON object).
    pub criteria: Value,
    /// true when the gate ran in --bit-exact debug mode (ADR-0005 §3).
    pub bit_exact: bool,
    /// Input-token count of the reference (gates the numeric criteria).
    pub nt: usize,
    /// true when the numeric criteria (cosine/KL) were ENFORCED
    /// (nt >= min_numeric_tokens); false => reported but not gated.
    pub numeric_gated: bool,
    /// Window-logit cosine over shared top-k ids (None when unavailable).
    pub cosine: Option<f64>,
    /// Symmetrized KL over the shared-window softmax (None when unavailable).
    pub kl_sym: Option<f64>,
    /// compare_diag result fields (raw overlap / score delta / flags).
    pub comparison: serde_json::Value,
    pub first_topk_id_divergence: Option<usize>,
    pub first_topk_score_divergence: Option<usize>,
    /// INFORMATIONAL under G1v2 (chaos-sensitive; never flips the gate).
    pub eos: Value,
    pub nan_inf: Value,
    pub greedy: Value,
    pub text_replay: Option<TextReplay>,
}

pub fn run_gate(
    a: &Value,
    b: &Value,
    crit: &ParityCriteria,
    text: Option<(&str, &str)>,
) -> OracleReport {
    let mut reasons: Vec<String> = Vec::new();

    let nt = token_count(a).max(token_count(b));
    let numeric_gated = nt >= crit.min_numeric_tokens;

    // Raw comparison numbers (compare_diag; its `pass` is ignored — the G1v2
    // criteria are applied here).
    let cmp = compare_diag(a, b, &DiagTolerances::default());
    let cosine = window_cosine(a, b);
    let kl_sym = window_kl_sym(a, b);

    // ALWAYS enforced: zero NaN/Inf in BOTH outputs (correctness invariant).
    for (label, v) in [("reference", a), ("got", b)] {
        if v.get("has_nan").and_then(Value::as_bool) == Some(true) {
            reasons.push(format!("{label}: has_nan=true (zero NaN required)"));
        }
        if v.get("has_inf").and_then(Value::as_bool) == Some(true) {
            reasons.push(format!("{label}: has_inf=true (zero Inf required)"));
        }
    }

    if crit.bit_exact {
        // G1v2 --bit-exact (debug/bisection, ADR-0005 §3): the reference file
        // is the scalar-reference capture; the got capture must be BIT-IDENTICAL
        // (same top-k ids, order, and scores). The chaos-tolerant cloud check
        // is replaced by this strict identity; cosine/KL are still reported.
        if let Some(diff) = bit_exact_window_diff(a, b) {
            reasons.push(format!("bit-exact violation: {diff}"));
        }
    } else if numeric_gated {
        // G1v2 chaos-tolerant end-to-end criteria — enforced only at
        // nt >= min_numeric_tokens. overlap/delta are INFORMATIONAL here
        // (demoted by ADR-0005: the near-tie top-k window is chaos roulette).
        match cosine {
            Some(c) if c < crit.cosine_min => reasons.push(format!(
                "window cosine {c:.6} < required {:.6}",
                crit.cosine_min
            )),
            None => reasons.push("window cosine unavailable (no shared top-k ids)".into()),
            _ => {}
        }
        match kl_sym {
            Some(k) if k > crit.kl_max => reasons.push(format!(
                "window KL_sym {k:.6} > bounded-drift limit {:.6} (outside the chaos cloud)",
                crit.kl_max
            )),
            None => reasons.push("window KL unavailable (fewer than 2 shared top-k ids)".into()),
            _ => {}
        }
    }

    // INFORMATIONAL under G1v2 (computed + reported, never gated): topk
    // overlap + max score delta (demoted by ADR-0005 — the near-tie top-k
    // window is chaos roulette), EOS rank/score, greedy tokens, greedy text.
    let eos_rank_ref = a.get("eos_rank").and_then(Value::as_i64);
    let eos_rank_got = b.get("eos_rank").and_then(Value::as_i64);
    let eos_score_ref = a.get("eos_score").and_then(Value::as_f64);
    let eos_score_got = b.get("eos_score").and_then(Value::as_f64);
    let eos_delta_rank = match (eos_rank_ref, eos_rank_got) {
        (Some(x), Some(y)) => Some((x - y).abs()),
        _ => None,
    };
    let eos_delta_score = match (eos_score_ref, eos_score_got) {
        (Some(x), Some(y)) => Some((x - y).abs()),
        _ => None,
    };
    let eos = json!({
        "ref_rank": eos_rank_ref,
        "got_rank": eos_rank_got,
        "rank_delta": eos_delta_rank,
        "ref_score": eos_score_ref,
        "got_score": eos_score_got,
        "score_delta": eos_delta_score,
        "informational": true,
    });

    let (id_div, score_div) = first_topk_divergence(a, b, &DiagTolerances::default());
    let greedy_div = first_greedy_divergence(a, b);
    let greedy = json!({
        "present": a.get("greedy").is_some() && b.get("greedy").is_some(),
        "exact_match": cmp.greedy_match,
        "first_divergence_index": greedy_div,
        "ref_len": a.get("greedy").and_then(Value::as_array).map(|x| x.len()),
        "got_len": b.get("greedy").and_then(Value::as_array).map(|x| x.len()),
        "informational": true,
    });
    let nan_inf = json!({
        "ref": { "has_nan": a.get("has_nan"), "has_inf": a.get("has_inf") },
        "got": { "has_nan": b.get("has_nan"), "has_inf": b.get("has_inf") },
        "zero_violation": a.get("has_nan").and_then(Value::as_bool) == Some(true)
            || a.get("has_inf").and_then(Value::as_bool) == Some(true)
            || b.get("has_nan").and_then(Value::as_bool) == Some(true)
            || b.get("has_inf").and_then(Value::as_bool) == Some(true),
    });

    let text_replay = text.map(|(ra, gb)| compare_text(ra, gb));

    OracleReport {
        pass: reasons.is_empty(),
        reasons,
        criteria: json!({
            "score_delta_max": crit.score_delta_max,
            "topk_overlap_min": crit.topk_overlap_min,
            "informational": ["score_delta_max", "topk_overlap_min"],
            "cosine_min": crit.cosine_min,
            "kl_max": crit.kl_max,
            "min_numeric_tokens": crit.min_numeric_tokens,
            "bit_exact": crit.bit_exact,
        }),
        bit_exact: crit.bit_exact,
        nt,
        numeric_gated,
        cosine,
        kl_sym,
        comparison: serde_json::to_value(&cmp).unwrap_or(Value::Null),
        first_topk_id_divergence: id_div,
        first_topk_score_divergence: score_div,
        eos,
        nan_inf,
        greedy,
        text_replay,
    }
}

/// Human-readable RAW numbers (the gate's CI-visible output).
pub fn format_report(r: &OracleReport) -> String {
    let mut out = String::new();
    let tol_score = r.criteria["score_delta_max"].as_f64().unwrap_or_default();
    let tol_overlap = r.criteria["topk_overlap_min"].as_f64().unwrap_or_default();
    let tol_cos = r.criteria["cosine_min"].as_f64().unwrap_or_default();
    let tol_kl = r.criteria["kl_max"].as_f64().unwrap_or_default();
    let min_tok = r.criteria["min_numeric_tokens"]
        .as_u64()
        .unwrap_or_default();
    let mode = if r.bit_exact {
        "G1v2 --bit-exact (debug/bisection: bit-identical top-k window required)".to_string()
    } else {
        format!(
            "G1v2 chaos-tolerant (cosine >= {tol_cos}, KL_sym <= {tol_kl}; overlap/delta informational; numeric gated at nt >= {min_tok})"
        )
    };
    out.push_str(&format!(
        "oracle: {} ({mode})\n",
        if r.pass { "PASS" } else { "FAIL" }
    ));
    out.push_str(&format!(
        "  nt             : {} (numeric criteria {})\n",
        r.nt,
        if r.numeric_gated && !r.bit_exact {
            "ENFORCED"
        } else if r.bit_exact {
            "bit-exact identity enforced"
        } else {
            "informational (nt < min)"
        }
    ));
    let ov = r.comparison.get("topk_overlap").and_then(Value::as_f64);
    let md = r.comparison.get("max_score_delta").and_then(Value::as_f64);
    out.push_str(&format!(
        "  topk_overlap   : {} (informational under G1v2; old G1 bound was >= {tol_overlap})\n",
        ov.map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "unavailable".into()),
    ));
    out.push_str(&format!(
        "  max_score_delta: {} (informational under G1v2; old G1 bound was <= {tol_score})\n",
        md.map(|v| format!("{v:.6}"))
            .unwrap_or_else(|| "unavailable".into()),
    ));
    out.push_str(&format!(
        "  window cosine  : {} (required >= {})\n",
        r.cosine
            .map(|v| format!("{v:.6}"))
            .unwrap_or_else(|| "unavailable".into()),
        tol_cos
    ));
    out.push_str(&format!(
        "  window KL_sym  : {} (required <= {} — bounded logit drift, chaos cloud)\n",
        r.kl_sym
            .map(|v| format!("{v:.6}"))
            .unwrap_or_else(|| "unavailable".into()),
        tol_kl
    ));
    out.push_str(&format!(
        "  first divergence: topk id idx {:?}, topk score idx {:?}\n",
        r.first_topk_id_divergence, r.first_topk_score_divergence
    ));
    out.push_str(&format!(
        "  eos_rank       : ref={} got={} delta={} (informational)\n  eos_score      : ref={} got={} delta={} (informational)\n",
        r.eos["ref_rank"], r.eos["got_rank"], r.eos["rank_delta"],
        r.eos["ref_score"], r.eos["got_score"], r.eos["score_delta"]
    ));
    out.push_str(&format!(
        "  nan/inf        : ref has_nan={} has_inf={}, got has_nan={} has_inf={} (zero REQUIRED)\n",
        r.nan_inf["ref"]["has_nan"],
        r.nan_inf["ref"]["has_inf"],
        r.nan_inf["got"]["has_nan"],
        r.nan_inf["got"]["has_inf"]
    ));
    out.push_str(&format!(
        "  greedy tokens  : exact_match={} first_divergence={:?} (ref_len={} got_len={}) (informational)\n",
        r.greedy["exact_match"],
        r.greedy["first_divergence_index"].as_u64(),
        r.greedy["ref_len"],
        r.greedy["got_len"]
    ));
    match &r.text_replay {
        Some(t) => out.push_str(&format!(
            "  text replay    : identical={} first_divergence_byte={:?} line={:?} (ref {} B, got {} B) (informational)\n",
            t.identical, t.first_divergence_byte, t.first_divergence_line,
            t.ref_len.map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
            t.got_len.map(|v| v.to_string()).unwrap_or_else(|| "?".into())
        )),
        None => out.push_str("  text replay    : unavailable (no --golden-text/--native-text pair)\n"),
    }
    out.push_str("  coherent gen   : HUMAN-verified criterion (not automated)\n");
    for reason in &r.reasons {
        out.push_str(&format!("  FAIL: {reason}\n"));
    }
    out
}

/// CLI options for `beast-check oracle`.
pub struct OracleArgs {
    pub reference: std::path::PathBuf,
    pub got: std::path::PathBuf,
    /// Overrides ParityCriteria::score_delta_max (INFORMATIONAL under G1v2;
    /// G1-era default 4.0, kept for report labeling).
    pub diag_tolerance: Option<f64>,
    /// Overrides ParityCriteria::topk_overlap_min (INFORMATIONAL under G1v2;
    /// G1-era default 0.6, kept for report labeling).
    pub diag_overlap: Option<f64>,
    /// Overrides ParityCriteria::cosine_min (G1v2 default 0.985).
    pub cosine_min: Option<f64>,
    /// Overrides ParityCriteria::kl_max (G1v2 default 1.0).
    pub kl_max: Option<f64>,
    /// Overrides ParityCriteria::min_numeric_tokens (G1 default 8).
    pub min_tokens: Option<usize>,
    /// G1v2 debug/bisection mode (ADR-0005 §3): require a bit-identical top-k
    /// window against the reference (the reference file is then the
    /// scalar-reference capture). Default OFF.
    pub bit_exact: bool,
    /// Golden greedy text (e.g. gate0 golden-completion.txt). Requires
    /// native_text; both present enable the (informational) text replay compare.
    pub golden_text: Option<std::path::PathBuf>,
    /// beast-native greedy text to compare against golden_text.
    pub native_text: Option<std::path::PathBuf>,
    /// Optional path for the full machine-readable report (JSON).
    pub out: Option<std::path::PathBuf>,
}

impl OracleArgs {
    /// Build the G1v2 criteria from the CLI overrides + defaults.
    fn criteria(&self) -> ParityCriteria {
        let d = ParityCriteria::default();
        ParityCriteria {
            score_delta_max: self.diag_tolerance.unwrap_or(d.score_delta_max),
            topk_overlap_min: self.diag_overlap.unwrap_or(d.topk_overlap_min),
            cosine_min: self.cosine_min.unwrap_or(d.cosine_min),
            kl_max: self.kl_max.unwrap_or(d.kl_max),
            min_numeric_tokens: self.min_tokens.unwrap_or(d.min_numeric_tokens),
            bit_exact: self.bit_exact,
        }
    }
}

fn read_diag_file(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    load_diag(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_text_file(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))
}

/// Entry point. Returns the process exit code (see EXIT_* constants).
pub fn run(args: &OracleArgs) -> i32 {
    // Flag pairing: text replay needs BOTH sides (fail-closed on partial).
    match (&args.golden_text, &args.native_text) {
        (Some(_), None) | (None, Some(_)) => {
            eprintln!("oracle: --golden-text and --native-text must be given together");
            return EXIT_ERROR;
        }
        _ => {}
    }

    let a = match read_diag_file(&args.reference) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("oracle: {e}");
            return EXIT_ERROR;
        }
    };
    let b = match read_diag_file(&args.got) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("oracle: {e}");
            return EXIT_ERROR;
        }
    };

    let crit = args.criteria();

    let text_pair = match (&args.golden_text, &args.native_text) {
        (Some(rp), Some(gp)) => match (read_text_file(rp), read_text_file(gp)) {
            (Ok(rt), Ok(gt)) => Some((rt, gt)),
            (Err(e), _) | (_, Err(e)) => {
                eprintln!("oracle: {e}");
                return EXIT_ERROR;
            }
        },
        _ => None,
    };
    let text_refs = text_pair.as_ref().map(|(x, y)| (x.as_str(), y.as_str()));

    let report = run_gate(&a, &b, &crit, text_refs);

    print!("{}", format_report(&report));

    let json = serde_json::to_value(&report).unwrap_or(Value::Null);
    match &args.out {
        Some(p) => {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).ok();
                }
            }
            match std::fs::write(p, serde_json::to_string_pretty(&json).unwrap_or_default()) {
                Ok(()) => println!("wrote {}", p.display()),
                Err(e) => eprintln!("write failed: {e}"),
            }
        }
        None => println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        ),
    }

    if report.pass {
        EXIT_PASS
    } else {
        EXIT_FAIL
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Direct diag JSON object in the gate0 diag-bench.json shape, nt=3
    /// (below the G1 min_numeric_tokens=8 → numeric criteria informational).
    fn diag_ref() -> Value {
        diag_ref_with_nt(3)
    }

    /// Diag capture with a configurable input-token count. nt>=8 enables the
    /// numeric chaos-envelope criteria; nt<8 leaves them informational.
    fn diag_ref_with_nt(nt: usize) -> Value {
        let toks: Vec<i64> = (1..=(nt as i64)).collect();
        json!({
            "schema": 1, "kind": "diag", "node": "TEST",
            "input_tokens": toks,
            "topk": [
                {"id": 10, "score": 7.0},
                {"id": 16, "score": 6.0},
                {"id": 20, "score": 5.0},
                {"id": 30, "score": 4.0},
                {"id": 40, "score": 3.0},
                {"id": 50, "score": 2.0},
                {"id": 60, "score": 1.0},
                {"id": 70, "score": 0.5},
                {"id": 80, "score": 0.2},
                {"id": 90, "score": 0.1}
            ],
            "eos_rank": -2, "eos_score": 0.0574117,
            "has_nan": false, "has_inf": false,
            "greedy": [10, 16, 20]
        })
    }

    #[test]
    fn loader_accepts_direct_diag_object() {
        let text = serde_json::to_string(&diag_ref()).unwrap();
        let v = load_diag(&text).unwrap();
        assert_eq!(v["kind"], json!("diag"));
        assert_eq!(v["topk"][0]["id"], json!(10));
    }

    #[test]
    fn loader_accepts_jsonl_capture_with_diag_record() {
        let text = format!(
            "{{\"schema\":1,\"kind\":\"header\",\"node\":\"T\",\"detail\":false}}\n{text}\n",
            text = serde_json::to_string(&diag_ref()).unwrap()
        );
        let v = load_diag(&text).unwrap();
        assert_eq!(v["kind"], json!("diag"));
    }

    #[test]
    fn loader_rejects_file_without_diag() {
        let text = "{\"schema\":1,\"kind\":\"header\",\"node\":\"T\"}";
        assert!(load_diag(text).is_err());
        assert!(load_diag("not json at all").is_err());
    }

    #[test]
    fn window_cosine_known_values() {
        // Identical vectors -> cosine 1.
        let a = diag_ref();
        let c = window_cosine(&a, &a).unwrap();
        assert!((c - 1.0).abs() < 1e-12, "self cosine {c}");
        // Orthogonal shared component: ref [10:7, 16:6], got flips 10's score
        // sign while keeping the id shared -> cosine drops below 1.
        let mut b = diag_ref();
        b["topk"][0]["score"] = json!(-7.0);
        let c2 = window_cosine(&a, &b).unwrap();
        assert!(c2 < 1.0, "sign-flip cosine {c2} should be < 1");
        // No shared ids -> None.
        let mut c_val = diag_ref();
        c_val["topk"] = json!([{"id": 999, "score": 1.0}]);
        assert!(window_cosine(&a, &c_val).is_none());
    }

    #[test]
    fn gate_passes_within_chaos_cloud_nt8() {
        // nt=8 -> numeric criteria enforced; small jitter is well inside the
        // G1v2 chaos cloud (cosine >= 0.985, KL_sym <= 1.0).
        let a = diag_ref_with_nt(8);
        let mut b = diag_ref_with_nt(8);
        b["topk"][0]["score"] = json!(7.0 + 0.5); // delta 0.5, KL negligible
        let r = run_gate(&a, &b, &ParityCriteria::default(), None);
        assert!(r.pass, "reasons: {:?}", r.reasons);
        assert!(r.numeric_gated);
        assert_eq!(r.nt, 8);
        assert!(r.cosine.unwrap() > 0.985);
    }

    #[test]
    fn gate_fails_on_kl_over_bound_nt8() {
        // Mass redistribution inside the window: ref softmax mass sits on the
        // 7.0 score; got moves it to a 9.0 on a previously-cold id. The
        // symmetrized KL explodes (chaos-cloud violation) even though overlap
        // and the (informational) delta stay moderate.
        let a = diag_ref_with_nt(8);
        let mut b = diag_ref_with_nt(8);
        b["topk"][0]["score"] = json!(6.5); // id 10: 7.0 -> 6.5
        b["topk"][9]["score"] = json!(9.0); // id 90: 0.1 -> 9.0
        let r = run_gate(&a, &b, &ParityCriteria::default(), None);
        assert!(!r.pass);
        assert!(
            r.reasons.iter().any(|s| s.contains("KL")),
            "expected a KL reason in {:?}",
            r.reasons
        );
    }

    #[test]
    fn kl_sym_known_values() {
        // identical captures -> KL 0
        let a = diag_ref_with_nt(8);
        let k = window_kl_sym(&a, &a).unwrap();
        assert!(k.abs() < 1e-12, "self KL {k}");
        // fewer than 2 shared ids -> None (fail-closed)
        let mut c_val = diag_ref_with_nt(8);
        c_val["topk"] = json!([{"id": 999, "score": 1.0}]);
        assert!(window_kl_sym(&a, &c_val).is_none());
    }

    #[test]
    fn bit_exact_window_diff_known_values() {
        let a = diag_ref_with_nt(8);
        assert!(bit_exact_window_diff(&a, &a).is_none());
        let mut b = diag_ref_with_nt(8);
        b["topk"][3]["score"] = json!(4.0000000001); // 1-ulp-class jitter
        assert!(bit_exact_window_diff(&a, &b).is_some());
        let mut c_val = diag_ref_with_nt(8);
        c_val["topk"].as_array_mut().unwrap().reverse();
        assert!(bit_exact_window_diff(&a, &c_val).is_some());
    }

    #[test]
    fn gate_bit_exact_mode() {
        // --bit-exact (debug/bisection, ADR-0005 §3): identical captures pass;
        // ANY score jitter fails (the N2-2 strict comparison).
        let crit = ParityCriteria {
            bit_exact: true,
            ..ParityCriteria::default()
        };
        let a = diag_ref_with_nt(8);
        let r = run_gate(&a, &a, &crit, None);
        assert!(r.pass, "reasons: {:?}", r.reasons);
        assert!(r.bit_exact);
        let mut b = diag_ref_with_nt(8);
        b["topk"][0]["score"] = json!(7.0 + 0.5); // well inside the G1v2 cloud,
        let r2 = run_gate(&a, &b, &crit, None); // but NOT bit-exact
        assert!(!r2.pass);
        assert!(r2.reasons.iter().any(|s| s.contains("bit-exact")));
        // and the SAME pair passes the chaos-tolerant gate (default criteria)
        let r3 = run_gate(&a, &b, &ParityCriteria::default(), None);
        assert!(r3.pass, "reasons: {:?}", r3.reasons);
    }

    #[test]
    fn gate_delta_informational_under_g1v2_nt8() {
        // ADR-0005: score delta is DEMOTED to informational — a delta of 4.2
        // (over the retired G1 bound of 4.0) still PASSES when the cloud
        // criteria hold. Uniform x1.6 score scaling keeps the window DIRECTION
        // (cosine exactly 1.0) and the KL small (~0.3), so ONLY the (now
        // informational) delta exceeds the old bound.
        let a = diag_ref_with_nt(8);
        let mut b = diag_ref_with_nt(8);
        for e in b["topk"].as_array_mut().unwrap().iter_mut() {
            let s = e["score"].as_f64().unwrap();
            e["score"] = json!(s * 1.6); // max delta 7*0.6 = 4.2 > 4.0
        }
        let r = run_gate(&a, &b, &ParityCriteria::default(), None);
        assert!(
            r.pass,
            "delta must be informational under G1v2: {:?}",
            r.reasons
        );
        assert!(
            r.comparison["max_score_delta"].as_f64().unwrap() > 4.0,
            "delta still computed + reported (over the old bound)"
        );
    }

    #[test]
    fn gate_overlap_informational_under_g1v2() {
        // ADR-0005: topk overlap is DEMOTED to informational — replacing 6 of
        // 10 ids (overlap 0.4 < the retired G1 bound 0.6) no longer hard-fails
        // when the shared-window cloud criteria hold (the near-tie roulette).
        let a = diag_ref_with_nt(8);
        let mut b = diag_ref_with_nt(8);
        for i in 0..6 {
            b["topk"][i]["id"] = json!(1000 + i as i64);
        }
        let r = run_gate(&a, &b, &ParityCriteria::default(), None);
        assert!(
            r.pass,
            "overlap must be informational under G1v2: {:?}",
            r.reasons
        );
        assert!(r.comparison["topk_overlap"].as_f64().unwrap() < 0.6);
    }

    #[test]
    fn gate_fails_on_cosine_under_nt8() {
        // Construct a pair where the shared-id cosine is low. Sign-flipping
        // several scores drives the angle up; delta also grows, so assert the
        // cosine reason is present (the criterion is wired), independent of
        // whether delta also fires.
        let a = diag_ref_with_nt(8);
        let mut b = diag_ref_with_nt(8);
        for i in 0..5 {
            let s = b["topk"][i]["score"].as_f64().unwrap();
            b["topk"][i]["score"] = json!(-s);
        }
        let r = run_gate(&a, &b, &ParityCriteria::default(), None);
        assert!(!r.pass);
        assert!(
            r.reasons.iter().any(|s| s.contains("cosine")),
            "expected a cosine reason in {:?}",
            r.reasons
        );
    }

    #[test]
    fn gate_numeric_informational_below_min_tokens() {
        // nt=3 (< 8): a huge score delta is REPORTED but does NOT gate.
        let a = diag_ref(); // nt=3
        let mut b = diag_ref();
        b["topk"][0]["score"] = json!(7.0 + 100.0); // delta 100 >> 4.0
        let r = run_gate(&a, &b, &ParityCriteria::default(), None);
        assert!(
            r.pass,
            "nt<8 numeric criteria must be informational: {:?}",
            r.reasons
        );
        assert!(!r.numeric_gated);
        assert_eq!(r.nt, 3);
    }

    #[test]
    fn gate_fails_on_nan_always() {
        // NaN/Inf zero is enforced at every nt.
        let a = diag_ref_with_nt(8);
        let mut b = diag_ref_with_nt(8);
        b["has_nan"] = json!(true);
        let r = run_gate(&a, &b, &ParityCriteria::default(), None);
        assert!(!r.pass);
        assert!(r.reasons.iter().any(|s| s.contains("has_nan")));
        assert_eq!(r.nan_inf["zero_violation"], json!(true));
    }

    #[test]
    fn gate_eos_greedy_text_informational_nt8() {
        // Under G1, EOS rank mismatch + greedy mismatch + text mismatch are
        // REPORTED but never flip the gate (chaos-sensitive).
        let a = diag_ref_with_nt(8);
        let mut b = diag_ref_with_nt(8);
        b["eos_rank"] = json!(-1); // mismatch
        b["greedy"] = json!([10, 16, 999]); // mismatch
        let r = run_gate(
            &a,
            &b,
            &ParityCriteria::default(),
            Some(("golden", "goldsn")),
        );
        assert!(r.pass, "EOS/greedy/text are informational: {:?}", r.reasons);
        assert_eq!(r.eos["informational"], json!(true));
        assert_eq!(r.greedy["informational"], json!(true));
        assert!(!r.text_replay.as_ref().unwrap().identical);
    }

    #[test]
    fn text_replay_identical_and_divergent() {
        let ok = compare_text("hello world", "hello world");
        assert!(ok.present && ok.identical);

        let bad = compare_text("hello world", "hello werld");
        assert!(!bad.identical);
        // "hello w" common; divergence at index 7 ('o' vs 'e')
        assert_eq!(bad.first_divergence_byte, Some(7));
        assert_eq!(bad.first_divergence_line, Some(1));

        // prefix divergence: one text is a prefix of the other
        let prefix = compare_text("abc\nxy", "abc\nxyz");
        assert!(!prefix.identical);
        // common prefix is 6 bytes ("abc\nxy"); divergence where 'z' would be
        assert_eq!(prefix.first_divergence_byte, Some(6));
        assert_eq!(prefix.first_divergence_line, Some(2));
    }

    #[test]
    fn run_exit_codes_with_temp_files() {
        let dir =
            std::env::temp_dir().join(format!("beast-check-oracle-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ref_path = dir.join("ref.json");
        let got_path = dir.join("got.json");
        std::fs::write(
            &ref_path,
            serde_json::to_string(&diag_ref_with_nt(8)).unwrap(),
        )
        .unwrap();

        let base = OracleArgs {
            reference: ref_path.clone(),
            got: got_path.clone(),
            diag_tolerance: None,
            diag_overlap: None,
            cosine_min: None,
            kl_max: None,
            min_tokens: None,
            bit_exact: false,
            golden_text: None,
            native_text: None,
            out: None,
        };

        // pass case: jittered-but-within-chaos-cloud capture (nt=8)
        let mut got = diag_ref_with_nt(8);
        got["topk"][0]["score"] = json!(7.5);
        std::fs::write(&got_path, serde_json::to_string(&got).unwrap()).unwrap();
        assert_eq!(run(&base), EXIT_PASS);

        // fail case: --bit-exact rejects the same jittered capture (the
        // reference file is bit-identical to itself, got is not)
        let strict = OracleArgs {
            bit_exact: true,
            ..base.clone_args()
        };
        assert_eq!(run(&strict), EXIT_FAIL);

        // fail case: cloud violation (softmax mass moved to a cold id)
        let mut got2 = diag_ref_with_nt(8);
        got2["topk"][0]["score"] = json!(6.5);
        got2["topk"][9]["score"] = json!(9.0);
        std::fs::write(&got_path, serde_json::to_string(&got2).unwrap()).unwrap();
        assert_eq!(run(&base), EXIT_FAIL);

        // error case: missing file
        std::fs::remove_file(&got_path).unwrap();
        let missing = base.clone_args();
        assert_eq!(run(&missing), EXIT_ERROR);

        // error case: half-specified text flags
        let half = OracleArgs {
            golden_text: Some(dir.join("golden.txt")),
            ..base.clone_args()
        };
        assert_eq!(run(&half), EXIT_ERROR);

        std::fs::remove_dir_all(&dir).ok();
    }

    impl OracleArgs {
        fn clone_args(&self) -> OracleArgs {
            OracleArgs {
                reference: self.reference.clone(),
                got: self.got.clone(),
                diag_tolerance: self.diag_tolerance,
                diag_overlap: self.diag_overlap,
                cosine_min: self.cosine_min,
                kl_max: self.kl_max,
                min_tokens: self.min_tokens,
                bit_exact: self.bit_exact,
                golden_text: self.golden_text.clone(),
                native_text: self.native_text.clone(),
                out: self.out.clone(),
            }
        }
    }

    #[test]
    fn format_report_mentions_all_raw_numbers() {
        let a = diag_ref_with_nt(8);
        let mut b = diag_ref_with_nt(8);
        b["topk"][0]["score"] = json!(7.5);
        let r = run_gate(&a, &b, &ParityCriteria::default(), None);
        let text = format_report(&r);
        for needle in [
            "topk_overlap",
            "max_score_delta",
            "window cosine",
            "window KL_sym",
            "informational",
            "eos_rank",
            "eos_score",
            "nan/inf",
            "greedy tokens",
            "coherent gen",
            "PASS",
        ] {
            assert!(text.contains(needle), "missing {needle} in:\n{text}");
        }
    }
}
