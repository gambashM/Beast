# Instrumentation schema — future metric capture (M1A)

Purpose: define the result-schema interfaces Beast will use to capture the ten
instrumentation metrics requested in the M1A review, and state today's
availability honestly. Machine-readable version: `beast-check metrics-schema`
(`tools/beast-check/beast_check/metrics.py`).

Rules:
1. A metric is **available** only if an existing binary/source demonstrably
   produces it (citation required). Everything else is **unavailable** — never
   estimated, never silently dropped.
2. Unavailable metrics keep a reserved schema slot so future capture drops
   into existing envelopes without migration.
3. Three evidence tiers are distinguished throughout Beast docs:
   - *documented* — claimed by a repo's docs/README (unverified by us);
   - *inspected* — read in source at a pinned commit (present, not run by us);
   - *experimentally verified* — executed in our environment with recorded output.

## Current availability (2026-12-17, pin 77d428cd)

| Metric | Status | Source / reason |
|---|---|---|
| prefill_throughput_tps | **available** | llama-bench pp rows (`avg_ts`, `n_gen==0`); server `timings.prompt_per_second`. Parsed by beast-check; fields verified in pinned `tools/llama-bench/llama-bench.cpp:1569–1583`. |
| decode_throughput_tps | **available** | llama-bench tg rows; server `timings.predicted_per_second`. PP and TG always reported separately. |
| draft_acceptance_rate | **available (source-verified)** | Pinned `tools/server/server-common.cpp:166` (`draft_n_accepted` in slot info JSON) and `server-context.cpp:815–834` (`draft_ratio`, `mean_acc_len` log). Exact HTTP surface (per-response vs `/props` vs `/slots`) must be confirmed against the live server in M1B before the number is trusted. |
| per_layer_expert_routing | unavailable | No routing dump in pinned llama.cpp. Strata has `--dump-routing` (inspected, not installed). Capture requires a Beast-side patch (M2+). Schema reserved below. |
| expert_cache_hits_misses | unavailable | `llama_moe_cache` keeps state internally; no counter exposure found in pinned `tools/server/` or `src/llama-moe-cache.*`. Small upstream-style patch = M2 candidate. |
| ssd_bytes_read_per_token | unavailable | No per-token disk attribution in any available binary. Future: expose the direct-I/O ring's internal counters, or coarse OS per-process IO sampling (not per-token). |
| pcie_bytes_per_token | unavailable | Needs NVML/Nsight-class capture (not installed; install = owner approval). |
| ethernet_bytes_per_token | unavailable | Needs NIC counters sampled per token window + Beast-side transport instrumentation (M2+, two-node work). |
| cpu_gpu_compute_overlap | unavailable | Needs timeline capture (Nsight Systems or event timestamps around the CPU-share path). |
| gpu_idle_time | unavailable | Same as above. |
| per_layer_execution_latency | unavailable | ggml schedulers emit no per-layer timings in any available build. |

## Reserved capture schemas (v0 sketches — frozen before first implementation)

### per_layer_expert_routing
```json
{ "token_index": 0, "layer": 0,
  "experts": [{"id": 123, "weight": 0.31}], "router_topk": 6,
  "source": "llama-cpp-patch|mtp|draft" }
```
Capture point (future): graph node after router in `llama-graph.cpp`
`build_moe_ffn`, gated behind an env flag; buffer flushed per window.

### expert_cache_hits_misses
```json
{ "window": 17, "layer": -1, "hits": 118, "misses": 2,
  "uploads_bytes": 2097152, "cpu_computed": 0, "evictions": 1 }
```
Capture point (future): `llama_moe_cache::build_lookup`/`get_experts` counters.

### ssd_bytes_read_per_token / pcie_bytes_per_token / ethernet_bytes_per_token
```json
{ "token_index": 42, "bytes": 7340032, "path": "ssd|pcie|eth",
  "window_s": 0.041 }
```
Capture: ring/transport byte counters delta'd per generated token; Ethernet
requires per-node agents reporting to the control plane.

### cpu_gpu_compute_overlap / gpu_idle_time / per_layer_execution_latency
```json
{ "token_index": 42, "gpu_busy_ms": 10.6, "cpu_expert_ms": 14.2,
  "overlap_ms": 9.8, "gpu_idle_ms": 0.4,
  "per_layer_ms": [1.1, 1.2, "..."] }
```
Capture: cudaEvent/Metal event pairs + host timestamps; per-layer via graph
node instrumentation. All three share one timeline record.

## Integration

Every beast-check run envelope already embeds `metric_availability` (this
table, machine-readable). When a metric becomes available, its status flips in
`metrics.py`, the schema above is frozen in an ADR, and the capture patch gets
an acceptance test in the milestone that introduces it.