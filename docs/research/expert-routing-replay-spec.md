# Offline expert-routing replay simulator — specification (M1A, spec only)

Status: **specification, not implementation.** No inference kernels are modified
and no speculative optimizations are implemented in M1A (project rule). This
spec exists so that when M1 produces routing traces, policy evaluation can
start immediately without touching a GPU.

Inspiration (inspected, MIT): Strata's offline tooling —
`terminal/tools/make_profile.py`, `replay_cache_policy.py`, `bench_eviction.py`
(Strata @4f07a6b1; see docs/research/strata.md §3.4) — and llama.cpp's
in-engine CRF-classed LRU (`src/llama-moe-cache.cpp:53,216`, our pin).

## 1. Goal

Answer, from a recorded routing trace alone: *which expert-cache policy and
capacity would have produced the highest hit rate / lowest streamed bytes for
this workload?* — before running a single token on hardware.

Inputs: routing traces (future capture, schema reserved in
instrumentation-schema.md), a cache-geometry description, and a policy.
Outputs: hit-rate curves vs capacity, eviction counts, simulated streamed-byte
totals, and per-policy rankings.

## 2. Trace format (v0)

One line per (layer, forward-step), matching Strata's record shape as observed
in `make_profile.py:47–58` but re-specified for Beast:

```
# header: magic STRT v1, n_layers, n_experts, top_k, expert_bytes
L <layer> <step_ts_us> <id0> <w0> <id1> <w1> ...
```

- `<id>`: expert id within the layer; `<w>`: router weight (f32).
- Steps are ordered; `step_ts_us` enables windowed analysis and token grouping.
- Binary variant (optional, later): fixed-record for multi-GB traces.

Capture prerequisite (M2+, out of scope here): a Beast patch emitting this from
`build_moe_ffn`'s router output behind an env flag. Until then the simulator
has no real input and must not be run against synthetic data while quoting
numbers as predictive.

## 3. Cache model

- Slot = one (layer, expert) triple's gate+up+down footprint
  (`expert_bytes` from header; per-class sizes if quant mixes differ).
- Capacity in slots (or bytes); optional per-layer minimum floor (llama.cpp
  uses per-layer lists; MacSeek/Strata use per-class pools — model both).
- Read model: hit → 0 bytes; miss → `expert_bytes` streamed (SSD or RAM tier
  configurable per tier simulation).

## 4. Policies to implement (each behind one interface)

1. `lru` — baseline.
2. `crf-class` — replicate pinned llama.cpp `moe_cache_lru` semantics exactly
   (frequency classes `floor(log2(CRF))`, half-life decay, victim = LRU with
   max age/2^class) so simulated vs real runs are comparable. Reference:
   `src/llama-moe-cache.cpp:53–216` at our pin.
3. `lfu-decay` — MacSeek-style decaying LFU with sampled victim selection
   (`lfu_sample` candidates) — docs/research/macseek.md §3.
4. `static-profile` — preloaded pinned set from a profile file (top
   `pin_fraction` by trace frequency), rest LRU — Strata/MacSeek static policy.
5. `adaptive-promote` — Strata-style "compulsory-miss" promotion of
   most-routed missing experts every N steps — docs/research/strata.md §3.4.

## 5. Outputs and acceptance

- Hit rate vs capacity curve (sweep 10–100% of distinct experts in trace).
- Streamed bytes total + per-window breakdown; cliff detection (the
  strata-vs-llamacpp sweep showed a cliff below ~83% residency on a slow bus —
  the simulator must reproduce cliff shapes on synthetic skewed traces).
- Determinism: same trace + policy + seed → identical output (golden-file test).
- Validation gate before any simulator number is quoted: on at least one real
  trace, simulated hit rate for the policy actually running in llama.cpp must
  match the engine's real counters within a stated tolerance (needs the
  expert_cache_hits_misses capture — currently unavailable; this gate is
  therefore deferred to M2 and blocks promotion of simulator results to
  BENCHMARKS.md until passed).

## 6. Non-goals

- No prefetch/prediction modeling in v0 (adds predictor state; defer to v1
  once the Q4_0-EMA predictor exists to measure against).
- No multi-node traffic modeling (Ethernet tier) in v0.
- No kernel changes, no runtime coupling: the simulator reads files only.

## 7. Implementation notes (when approved)

- Python 3.11+ stdlib (same constraints as beast-check) or C++ if trace sizes
  demand it; decision at implementation time.
- Lives in `tools/routing-sim/` (new dir), tests hermetic with synthetic
  Zipf-skewed traces.