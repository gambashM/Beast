"""Metric schema for Beast result envelopes (M1A instrumentation requirement).

Ten forward-looking instrumentation metrics + the two currently-available
throughput metrics. Each metric carries:
  status:   available | unavailable
  source:   where it would come from (only for available ones)
  note:     evidence / why unavailable

Availability rules (M1A):
  - "available" means the pinned reference binaries/sources demonstrably
    produce it (source-cited), and beast-check can parse or record it.
  - Everything else is explicitly "unavailable" — never estimated, never
    silently dropped.
"""

from __future__ import annotations

# Each entry: name -> dict(status, unit, source, note)
METRICS: dict[str, dict] = {
    "prefill_throughput_tps": {
        "status": "available",
        "unit": "tokens/s",
        "source": "llama-bench pp rows (avg_ts, n_gen==0); llama-server timings.prompt_per_second",
        "note": "Parsed by beast_check.parsers; verified against pinned "
                "tools/llama-bench/llama-bench.cpp get_fields() :1569-1583.",
    },
    "decode_throughput_tps": {
        "status": "available",
        "unit": "tokens/s",
        "source": "llama-bench tg rows (avg_ts, n_gen>0); llama-server timings.predicted_per_second",
        "note": "Same parser; pp and tg are reported separately, never merged.",
    },
    "draft_acceptance_rate": {
        "status": "available",
        "unit": "ratio / counts",
        "source": "llama-server slot stats: draft_n_accepted, draft_ratio, mean_acc_len "
                  "(pinned source tools/server/server-common.cpp:166, "
                  "tools/server/server-context.cpp:815-834)",
        "note": "Source-verified at the pin; the exact JSON surface (per-response "
                "vs /props vs /slots) must be confirmed against the live server in "
                "M1B before the number is trusted. Parser is defensive (None when absent).",
    },
    "per_layer_expert_routing": {
        "status": "unavailable",
        "unit": "per (layer, token): expert ids + weights",
        "source": None,
        "note": "No routing dump exists in the pinned llama.cpp. Strata has "
                "--dump-routing (engine/src/program/generate.cpp) but Strata is not "
                "installed and its trace format targets its own engine. Schema reserved "
                "in instrumentation-schema.md; capture requires a Beast-side patch (M2+).",
    },
    "expert_cache_hits_misses": {
        "status": "unavailable",
        "unit": "counts per window",
        "source": None,
        "note": "llama_moe_cache tracks state internally but no hit/miss counter "
                "exposure was found in the pinned server/engine sources "
                "(searched tools/server + src/llama-moe-cache.*). Requires a small "
                "upstream-style patch to surface counters (M2 candidate).",
    },
    "ssd_bytes_read_per_token": {
        "status": "unavailable",
        "unit": "bytes/token",
        "source": None,
        "note": "No per-token disk attribution in any available binary. Future: "
                "instrument the direct-I/O ring counters (llama-moe-cache.cpp has "
                "io counters internally) or OS-level per-process IO sampling "
                "(coarse, not per-token).",
    },
    "pcie_bytes_per_token": {
        "status": "unavailable",
        "unit": "bytes/token",
        "source": None,
        "note": "Requires NVML/Nsight-class capture (not installed; installing = "
                "owner approval). llama.cpp does not export per-token PCIe counters.",
    },
    "ethernet_bytes_per_token": {
        "status": "unavailable",
        "unit": "bytes/token",
        "source": None,
        "note": "Requires node-level NIC counters sampled per token window "
                "(Get-NetAdapterStatistics / netstat); per-token attribution needs "
                "Beast-side transport instrumentation (M2+, two-node work).",
    },
    "cpu_gpu_compute_overlap": {
        "status": "unavailable",
        "unit": "fraction / ms per token",
        "source": None,
        "note": "Requires timeline capture (Nsight Systems or event timestamps "
                "around the CPU-share path). Not producible from current binaries.",
    },
    "gpu_idle_time": {
        "status": "unavailable",
        "unit": "ms per token/prompt",
        "source": None,
        "note": "Same as cpu_gpu_compute_overlap; needs kernel/copy timeline or "
                "cudaEvent instrumentation.",
    },
    "per_layer_execution_latency": {
        "status": "unavailable",
        "unit": "ms per (layer, token)",
        "source": None,
        "note": "ggml schedulers do not emit per-layer timings in any available "
                "build; would need graph-node level instrumentation (out of M1A scope).",
    },
}


def schema_dict() -> dict:
    return {name: dict(meta) for name, meta in METRICS.items()}


def available_metrics() -> list[str]:
    return sorted(n for n, m in METRICS.items() if m["status"] == "available")


def unavailable_metrics() -> list[str]:
    return sorted(n for n, m in METRICS.items() if m["status"] == "unavailable")