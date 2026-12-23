//! Metric availability schema (port of Python metrics.py). See
//! docs/research/instrumentation-schema.md.

use serde_json::{json, Map, Value};

pub fn metrics() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("prefill_throughput_tps".into(), json!({
        "status": "available", "unit": "tokens/s",
        "source": "llama-bench pp rows (avg_ts, n_gen==0); llama-server timings.prompt_per_second",
        "note": "Parsed by beast_check.parsers; verified against pinned tools/llama-bench/llama-bench.cpp get_fields() :1569-1583."
    }));
    m.insert("decode_throughput_tps".into(), json!({
        "status": "available", "unit": "tokens/s",
        "source": "llama-bench tg rows (avg_ts, n_gen>0); llama-server timings.predicted_per_second",
        "note": "Same parser; pp and tg are reported separately, never merged."
    }));
    m.insert("draft_acceptance_rate".into(), json!({
        "status": "available", "unit": "ratio / counts",
        "source": "llama-server slot stats: draft_n_accepted, draft_ratio, mean_acc_len (pinned source tools/server/server-common.cpp:166, tools/server/server-context.cpp:815-834)",
        "note": "Source-verified at the pin; the exact JSON surface (per-response vs /props vs /slots) must be confirmed against the live server in M1B before the number is trusted. Parser is defensive (None when absent)."
    }));
    m.insert("per_layer_expert_routing".into(), json!({
        "status": "unavailable", "unit": "per (layer, token): expert ids + weights", "source": null,
        "note": "No routing dump exists in the pinned llama.cpp. Strata has --dump-routing (engine/src/program/generate.cpp) but Strata is not installed and its trace format targets its own engine. Schema reserved in instrumentation-schema.md; capture requires a Beast-side patch (M2+)."
    }));
    m.insert("expert_cache_hits_misses".into(), json!({
        "status": "unavailable", "unit": "counts per window", "source": null,
        "note": "llama_moe_cache tracks state internally but no hit/miss counter exposure was found in the pinned server/engine sources (searched tools/server + src/llama-moe-cache.*). Requires a small upstream-style patch to surface counters (M2 candidate)."
    }));
    m.insert("ssd_bytes_read_per_token".into(), json!({
        "status": "unavailable", "unit": "bytes/token", "source": null,
        "note": "No per-token disk attribution in any available binary. Future: instrument the direct-I/O ring counters (llama-moe-cache.cpp has io counters internally) or OS-level per-process IO sampling (coarse, not per-token)."
    }));
    m.insert("pcie_bytes_per_token".into(), json!({
        "status": "unavailable", "unit": "bytes/token", "source": null,
        "note": "Requires NVML/Nsight-class capture (not installed; installing = owner approval). llama.cpp does not export per-token PCIe counters."
    }));
    m.insert("ethernet_bytes_per_token".into(), json!({
        "status": "unavailable", "unit": "bytes/token", "source": null,
        "note": "Requires node-level NIC counters sampled per token window (Get-NetAdapterStatistics / netstat); per-token attribution needs Beast-side transport instrumentation (M2+, two-node work)."
    }));
    m.insert("cpu_gpu_compute_overlap".into(), json!({
        "status": "unavailable", "unit": "fraction / ms per token", "source": null,
        "note": "Requires timeline capture (Nsight Systems or event timestamps around the CPU-share path). Not producible from current binaries."
    }));
    m.insert("gpu_idle_time".into(), json!({
        "status": "unavailable", "unit": "ms per token/prompt", "source": null,
        "note": "Same as cpu_gpu_compute_overlap; needs kernel/copy timeline or cudaEvent instrumentation."
    }));
    m.insert("per_layer_execution_latency".into(), json!({
        "status": "unavailable", "unit": "ms per (layer, token)", "source": null,
        "note": "ggml schedulers do not emit per-layer timings in any available build; would need graph-node level instrumentation (out of M1A scope)."
    }));
    m
}

pub fn schema_dict() -> Value {
    Value::Object(metrics())
}

pub fn available_metrics() -> Vec<String> {
    let mut v: Vec<String> = metrics()
        .into_iter()
        .filter(|(_, v)| v["status"] == "available")
        .map(|(k, _)| k)
        .collect();
    v.sort();
    v
}

pub fn unavailable_metrics() -> Vec<String> {
    let mut v: Vec<String> = metrics()
        .into_iter()
        .filter(|(_, v)| v["status"] == "unavailable")
        .map(|(k, _)| k)
        .collect();
    v.sort();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_counts() {
        assert_eq!(available_metrics().len(), 3);
        assert_eq!(unavailable_metrics().len(), 8);
        assert_eq!(metrics().len(), 11);
    }

    #[test]
    fn names_sorted_in_output() {
        let mut a = available_metrics();
        a.sort();
        let mut u = unavailable_metrics();
        u.sort();
        assert_eq!(
            a,
            [
                "decode_throughput_tps",
                "draft_acceptance_rate",
                "prefill_throughput_tps"
            ]
        );
        assert_eq!(u.len(), 8);
    }
}
