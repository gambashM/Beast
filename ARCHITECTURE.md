# ARCHITECTURE — Project Beast (M0 proposal)

Status: proposal for owner review. Foundation decision: ADR-0001 (extend pinned
llama.cpp) — unchanged by the M1A Strata amendment (Strata has no multi-machine
support and cannot run on Windows; see docs/research/optimization-gap-matrix.md).
Facts cited from RESEARCH.md / docs/research/*; nothing here is implemented yet —
M0/M1A write no inference code.

## 1. System overview

Two inference peers, one control plane. Each node runs a full local inference
worker over a **layer-partitioned** slice of DeepSeek-V4.1-Flash-1214; each node
serves its own experts, engram rows and KV from its **own** RAM/NVMe. The network
carries activations at layer boundaries and control messages — never weights per
token (1 Gbps budget, HARDWARE.md §4).

```
                    ┌──────────────────────────────────────────┐
                    │  beast-control (orchestrator, Windows)   │
                    │  - partition planner (memory-aware)      │
                    │  - OpenAI-compatible API + streaming     │
                    │  - tool calling, metrics, budget ledger   │
                    └────────────┬─────────────────────────────┘
                                 │ activation hops + control (TCP, LAN)
        ┌────────────────────────┴────────────────────────┐
        │                                                 │
┌───────▼────────────────────────┐            ┌───────────▼──────────────┐
│ node-win  (192.168.50.225)     │            │ node-mac (192.168.50.193)│
│ RTX 2070 8GB: CUDA attention/  │            │ M4 Pro 16-core GPU:      │
│   dense/shared layers, KV      │            │   Metal attention/dense/ │
│ 64GB DDR5: expert arena (LRU/  │            │   shared layers, KV      │
│   LFU-class), router compute   │            │ 48GB unified: expert     │
│ SN850X NVMe: expert+engram     │            │   arena, router compute  │
│   SSD stream (F_NOCACHE ring)  │            │   external NVMe: expert/ │
│ CPU AVX2/512: MoE miss compute │            │   engram stream          │
└────────────────────────────────┘            └──────────────────────────┘
```

### Why layer partition (not row/tensor)

- Row/tensor split moves activations of width 5120×4 (hyper-connections) twice per
  layer per token and forces both nodes to hold all layers' shard fragments in
  lockstep — maximizing cross-node traffic and coupling failure domains.
- Layer split crosses the wire only at partition boundaries: with a 40-layer model
  split e.g. 20/20, one hop/token of ~41 KB (bf16, 4×5120) plus pipeline overlap.
- Each node's layer slice owns its experts locally → local SSD streaming, no
  weight traffic. This is also exactly what generic ggml-rpc `-sm layer` already
  does (docs/research/llamacpp.md §1), so M1 can validate the shape with zero code.

### Pipeline note

Layer partition gives natural pipelining: while node-win decodes layer *l*, node-mac
can decode layer *l−20*. At 20+ tok/s the per-layer budget is ~50 ms total; a
single 41 KB hop at 1 Gbps is ~0.4 ms — network is not the bottleneck if hops are
pipelined and batched. Speculative decoding multiplies tokens per forward,
amortizing both compute and hops (E/U: llama.cpp DSpark/n-gram paths).

## 2. Node-local memory model (explicit budgets)

Per-node budget table is data, computed by the partition planner and enforced by
an allocation ledger (design ported from Splash's MemoryLedger/Audit concept,
RESEARCH.md §3B). Illustrative Windows-node budget (to be measured, not assumed):

| Region | Budget (provisional) | Contents |
|---|---|---|
| OS + headroom | 8 GB | Windows, browser, dev tools |
| Dense/attention resident (VRAM) | 6.5 GB of 8 GB | assigned layers' attention, shared experts, router, norms; KV; workspace |
| Expert arena (RAM) | 24–32 GB | slot arena: gate+up+down per (layer,expert), 16 KiB-aligned in-place layout (MacSeek design) |
| Engram row cache (RAM) | 2–4 GB | hot hash rows + token-embd rows |
| I/O staging (pinned) | 1–2 GB | F_NOCACHE read ring → pinned slots → upload (extends validated llama-moe-cache ring) |
| KV + activations + misc | 4–8 GB | long-context KV (quantized `-ctk/-ctv`), spillover policy later |

Mac node mirrors with unified-memory sizing (`recommendedMaxWorkingSetSize`-style
guard, memguard equivalent) and the external-NVMe caveat (HARDWARE.md §2).

Rules:
1. Every allocation names an owner and a budget line; the ledger rejects unplanned
   growth (this is the "explicit memory budgets and allocation accounting"
   principle, made testable).
2. The planner refuses partitions that exceed budgets with the measured free
   memory of each node (extends `common/fit.cpp` behavior, E/U).
3. No component may mmap-and-pray on a decode hot path: expert/engram reads are
   explicit reads into planned buffers (the failure mode that made stock llama.cpp
   crawl on this model class — MacSeek README; our own restricted-cache test at
   18.46 TG used direct I/O, BENCHMARKS.md §2).

## 3. Expert + engram streaming (the core Beast module)

Builds on the **validated** direct-I/O ring (`src/llama-moe-cache.cpp:527,603–610`,
E&V on Windows) and extends it per MacSeek/Splash designs:

- **Slot arena**: one slot = gate+up+down of one (layer, expert), placed at
  `file offset mod 16 KiB` so every aligned read lands in place, zero-copy
  (MacSeek store design; P/A).
- **Two-phase GU-first I/O**: gate+up chunks (384 KiB) before down chunks; compute
  released for gate+up while down streams (P/A; sync via CUDA events / Metal
  events / host futures per backend).
- **Eviction**: frequency-classed LRU (llama.cpp CRF, E&V) as the default;
  MacSeek-style decaying LFU + static pinned-set from routing stats as
  experiment-flag alternatives (P/A/P&E).
- **Prediction**: layer-0 token-ID memo; Q4_0-weighted EMA next-layer predictor
  with confidence-gated prefetch (P&E — mark experimental until measured).
  Strata's variant (M1A): router look-ahead prefetch with confidence scheduling
  and page-cache-watermark gating (`STRATA_IO_PREFETCH`/`_IO_PF_GATE`,
  strata.md §3.5) — same idea, independently converged; adopt whichever measures
  better in policy replay.
- **Routing profiles + policy replay** (new in M1A, gap-matrix item 4): a
  `--dump-routing`-style trace dumper around `llama_moe_cache` stats plus an
  offline replay tool (Strata's `make_profile.py`/`replay_cache_policy.py`
  pattern). Lowest-risk, highest-information item in the backlog: placement-only,
  no kernel work, testable without oracle gates.
- **Engram**: lazy row reads via existing `TENSOR_READ_LAZY` (E/U) first; hash-row
  cache with batched fetches (MacSeek design) only if measurement demands.
  Strata v0.2.13 precedent: reader threads with per-thread file handles +
  bounded clock-evicted row cache (`ds4_engram_io.hpp`), threads pinned for
  determinism on Mac.
- **CPU+GPU concurrency** (M1A finding): Strata's doorbell protocol (two graphs
  per layer split at the router; CPU pool and GPU hits-kernel run concurrently;
  strata.md §3.3) is the reference design for making Windows DDR5 + RTX 2070
  compute simultaneously. llama.cpp's in-graph CPU share (`d8f2a2a26`) is the
  starting point; full doorbell schedule is an M3+ candidate gated on M1/M2
  measurements and on whether upstream PR #33946-class overlap lands first.
- **Correctness fallback**: every fast path has a slow-but-correct path
  (AGENTS.md style rule; MacSeek principle). Strata's EXPDEC precedent:
  aggressive decode kernels kept **bitwise identical** to the default path and
  proven by a parity bench — the standard Beast kernel work must meet.

## 4. Distributed execution

M1–M2 stay on stock ggml-rpc (`--rpc`, layer split, E&V with Qwen4). The known
limitations (docs/research/llamacpp.md §1, §7) drive the M2+ backlog, in order:

1. **Worker-local loading**: each RPC server loads its assigned tensors from local
   disk (its own copy of the shards or a node-local cache), instead of the client
   streaming everything. Removes startup wire cost and double-charged memory.
   (N/S today.)
2. **Remote expert I/O**: either (a) teach the RPC backend
   `buffer_from_host_ptr`/pinned staging so direct-I/O reads can target remote
   pinned slots, or (b) bypass generic RPC for the expert path with a small
   Beast-native node protocol (activation hops + cache-control). Decision deferred
   to an ADR after M1 measurements — (b) is likely, because generic RPC's
   graph-compute model fights per-expert async I/O.
3. **KV ownership**: KV stays with the node that computes the layer (today's
   implicit behavior). No cross-node KV migration in scope; long context is served
   by quantized KV + the partition sizing, not by moving KV.

The Windows node is a full compute peer (CUDA + CPU MoE compute + NVMe streaming),
never a proxy — mission §5 satisfied structurally: control plane and node-win are
co-located, and node-mac runs an independent worker with local storage.

M1A confirmation: no inspected engine — llama.cpp, MacSeek, Splash or Strata —
performs inference across two machines. Strata's multi-device work (layer split
+ helper expert caches + sFNX tensor split) is single-machine only
(docs/research/strata.md §4.3). Beast's two-node design remains its
differentiator; the reusable Strata pieces are node-local (expert tiers,
doorbell concurrency, profiles), which maps cleanly onto per-node Beast modules.

## 5. Speculative decoding

Ladder of increasing ambition, each step gated by measurement:

1. **n-gram/suffix** (llama.cpp `ngram-*`, E/U) — zero-weight, zero download,
   immediate. Likely strong on code/CJK per MacSeek's tier data.
2. **DSpark draft GGUF** (llama.cpp impl E/U; draft weights for 1214 not on disk,
   download requires approval) — evaluate only if (1) plateaus.
3. **MacSeek-style zero-weight drafter tiers** (P/A) — port the tier logic
   (suffix/resync/trigram/PPM/indent) as a Beast-native drafter behind the same
   acceptance interface if upstream impls underperform our workload.

0-ULP bit-exact verification is explicitly **out of scope** (H/S; Metal-specific);
Beast uses llama.cpp's standard acceptance (rejection/synth, E/U) and reports
acceptance stats (server instrumentation, E&V).

## 6. Serving plane

Reuse llama.cpp server capabilities wherever possible (RESEARCH.md §3F):
OpenAI-compatible chat/completions, resumable SSE streaming, tool calling via
JSON-schema→GBNF, prefix caching, multi-slot batching, pp/tg instrumentation.
Beast adds: partition/budget config, node health, expert-cache metrics
(hit rate, eviction, read GB/s, predictor accuracy), and later the React/TS
management UI (not before M4+).

## 7. Build & platform

- C++20, CMake, MSVC 19.50 (Windows) + Apple clang (macOS). CUDA 13.5 for sm_75.
- One codebase, two build presets (`win-cuda`, `mac-metal`); shared core compiles
  everywhere; backend-specific units isolated.
- Deterministic seeds for all tests; benchmarks record hardware state (AGENTS.md).

## 8. Testing strategy (automated, per milestone)

1. **Unit**: GGUF header/offset parsing against a fixtures file (MacSeek's
   `docs/tensors.txt` pattern); slot layout math; eviction policy simulation
   (Splash has policy-sim precedent); ledger accounting.
2. **Oracle**: logits/KL top-1 agreement vs the pinned llama.cpp reference build
   on fixed prompts (Qwen4 now; DeepSeek when loadable) — MacSeek oracle
   methodology (P/A).
3. **Integration**: two-node smoke on Qwen4 (already-proven path) after every
   patch; single-node DeepSeek load gate.
4. **Perf gates**: fixed prompt sets + recorded commands in BENCHMARKS.md;
   regression thresholds per milestone.
5. **Stress**: restricted-cache generation (validated pattern, 511 MiB test),
   long-context NIAH-style needle test at whatever context the budget allows.

## 9. What this architecture does NOT claim

- No 500 PP / 20–30 TG guarantee — see the feasibility budget in BENCHMARKS.md §4.
- No validated out-of-RAM DeepSeek inference yet (mission-known limitation);
  M1's first job is to move that from "known limitation" to "measured state".
- No kernels written in M0.