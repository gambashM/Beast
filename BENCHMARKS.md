# BENCHMARKS — recorded results, protocol, and feasibility budget

Rule (AGENTS.md): a number enters this file only with date, commit, hardware
state, exact command, and raw-output pointer. Numbers from different benchmark
configurations are never compared directly. Nothing in §4 is a measurement — it is
a budget of conditions.

## 1. Measurement protocol

Every benchmark run records:

1. Date/time, repo commit (Beast + llama.cpp pin), OS, driver.
2. What else was running (oMLX, downloads, browser) — idle-machine rule for
   perf numbers.
3. Exact command line, env vars, flags.
4. Raw output file path (kept out of git if large; hash recorded here).
5. For LLM runs: prompt set + version, tokens prompt/tokens generated, PP and TG
   as reported by `llama_perf_context` / server `print_timings_pp/tg`
   (`tools/server/server-context.cpp:750–812` in the pinned checkout).

Instruments available today (E&V/E/U per RESEARCH.md §3F): server timing fields,
`timings_per_token` request option, draft acceptance stats
(`n_draft_accepted`, `n_draft_verif_steps`), expert-cache stats via
`llama_moe_cache` (verify exposure in M1), Prometheus config in
`tools/server/bench/prometheus.yml`.

## 2. Recorded results (prior milestone, Qwen4-35B-A3B UD-Q4_K_XL)

Source: milestone handover record (mission statement §3). Raw logs from those runs
were not preserved in this repository; `C:\Beast\qwen-server-baseline.log` was
inspected on 2026-12-17 and contains only an RPC connection failure
(`Failed to connect to 192.168.50.193:50052`, `invalid device: RPC0`) — it is
**not** a performance record and must not be cited as one. Re-run all of §2 in M1
to produce citable raw outputs.

| Config | Result | Caveats |
|---|---|---|
| Synthetic distributed benchmark (long prompts) | 433.03 PP / 26.16 TG | long-prompt PP config; not comparable to short-prompt API runs |
| Standard distributed chat | 20.97 TG | short prompts; includes serving overhead |
| Hybrid expert cache | 26.92 TG | different cache config than above |
| Restricted 511 MiB expert cache + direct SSD I/O | 18.46 TG | proves out-of-RAM-class generation works on Windows |

Validated PASS (functional): distributed CUDA+Metal inference; persistent RPC
tensor cache; OpenAI chat API; hybrid MoE expert caching; Windows unbuffered async
SSD expert reads; generation under restricted expert-cache capacity.

Known failures recorded: all-layer CPU MoE caching → Windows stack overflow
0xC00000FD (hybrid local caching avoids it in the tested config); DeepSeek-V4.1-Flash
load never succeeded; truly out-of-RAM inference never validated end-to-end.

## 3. Hardware ceilings (vendor spec / to-be-measured — HARDWARE.md §4)

| Path | Ceiling | Status |
|---|---|---|
| Win NVMe SN850X seq / MT random | ~7.3 GB/s / up to spec IOPS | spec; measure M1 |
| Win DDR5 sustained | ~55–65 GB/s est. | measure M1 (AIDA-style or llama.cpp membw) |
| RTX 2070 GDDR6 / FP16 tensor | 448 GB/s / ~115 TFLOPS spec (FP16 w/ FP16 acc; lower with FP32 acc; **no BF16/FP8**) | spec |
| M4 Pro unified | ~273 GB/s spec | measure M1 |
| M4 Pro GPU bf16 | ~10–13 TFLOPS class, **no Metal 4 tensor API** | measure M1 |
| Mac external NVMe | unknown (enclosure-bound) | measure M1 — likely the Mac's weak path |
| Ethernet | 125 MB/s wire | measured link speed |

Reference point (other people's hardware, not ours): MacSeek measured 499 PP /
~25 TG on an **M5 Pro 64 GB** with internal SSD at 14–15 GB/s MT random and Metal 4
tensor API at ~31 TFLOPS. Our nodes are individually weaker and our Mac storage is
external. Their numbers bound what single-node specialization achieves; they are
not Beast targets.

## 4. Performance budget — what would need to be true

### 4.1 Decode (TG) budget, 20–30 tok/s

Decode at batch 1 is memory-system bound, not FLOP bound. Per token, each layer
reads: dense/attention weights for its layers, shared expert, router, and 6 routed
experts (+1 shared) from arena/SSD.

Estimated per-token byte traffic (order-of-magnitude, **to be replaced by GGUF
metadata measurement in M1**; basis: MacSeek SPEC.md §2 byte budget for the
same architecture at IQ1_S dense + IQ1_S/IQ2_XXS experts; our IQ2_XXS experts are
~25% larger per param than IQ1_S):

- Dense (attention+shared+router+head, Q6_K/Q5_K class): ~6 GB/token across 40
  layers → ~3 GB per node at a 20/20 layer split.
- Routed experts: 6 experts × 40 layers × ~9 MB (IQ2_XXS-class slice) ≈ 55 MB/token
  gross; with expert-arena hit rate *h*, streamed bytes ≈ 55 MB × (1−h).
- Engram: hash-row fetches, small if cached.

Time model per node (steady state, batch 1, pipeline across nodes does **not**
reduce single-stream latency — the token crosses both nodes sequentially; the win
is additive aggregate bandwidth + resident capacity):

- node-mac: 3 GB dense from unified memory at ~273 GB/s ≈ 11 ms; expert misses at
  90% hit ≈ 5.5 MB from external NVMe — enclosure-dependent (at 2 GB/s ≈ 3 ms;
  at 500 MB/s ≈ 11 ms). GPU compute overlapped.
- node-win: layers on GPU (448 GB/s, fits in 8 GB per slice) or CPU-resident MoE
  from DDR5 at ~60 GB/s — CPU-resident expert reads are ~4.5× slower than the
  Mac's unified memory per byte; this is why Windows expert placement matters and
  why the CRF/LFU arena + prediction (raise *h*) is the highest-leverage work.

**Conditions for 20–30 TG:**
1. Expert-arena hit rate ≥ ~90% sustained (MacSeek reports 96% at 41.9% residency
   on 64 GB M5; our 24–32 GB arenas are smaller → prediction/eviction quality is
   make-or-break).
2. No synchronous mmap-fault reads on the hot path (the known <2 tok/s failure
   mode for this model class in stock demand-paged configs).
3. Per-node dense reads stay in fast memory (unified/VRAM/DDR5-resident), i.e.
   partition sizing keeps each node's dense slice inside its fast tier.
4. Ethernet hops < ~1 ms/token total (41 KB × boundary count) — satisfied by
   layer split at 1 Gbps with modest layer counts per hop.
5. Speculative decoding (n-gram floor, DSpark later) supplying ≥1.2× effective
   tokens/forward on typical workloads — upside, not a requirement.

Verdict: **20 TG is plausible; 30 TG requires the Mac node to carry more of the
model than the Windows node** (bandwidth asymmetry ~4.5×), and both conditions 1–3
to hold. Unproven until M1/M2 measurements.

### 4.2 Prefill (PP) budget, 500 tok/s

Prefill is compute/dequant bound. Rough FLOPs: ~2 × active-params/token; active
≈ dense ~6–7 B + routed 8.5 B + shared 1.4 B ≈ 16 B params (estimate from
MacSeek byte budget; verify from GGUF in M1). 500 tok/s ⇒ ~16 TFLOP/s sustained
**combined**, with quantized weights (IQ2_XXS dequant overhead on CUDA/Turing and
M4 — neither has the M5's tensor-API/int8 advantages) and grouped-MoE GEMM
efficiency well below peak.

Available: RTX 2070 ~58–115 TFLOPS FP16-class peak (Turing, FP32-acc caveat);
M4 Pro GPU ~10–13 TFLOPS bf16 class; 7800X3D AVX2/AVX-512 CPU ~1–2 TFLOPS
effective for quantized matmul. But prefill on both nodes must also feed weights:
dense slices streamed/re-read per chunk.

**Conditions for 500 PP:**
1. Both GPUs simultaneously in the prefill path with efficient quantized GEMM
   (llama.cpp MMQ path on Turing for IQ2_XXS — E/U; Metal path on M4 — E/U),
   achieving ≥15–25% of combined peak *while* dequantizing IQ2.
2. Chunked prefill (4K-class chunks, MacSeek pattern) keeping activations and KV
   writes off the critical path.
3. Expert reads for prefill batches served from arena/bulk-stream, not faults
   (llama.cpp has layer-wise prefill for host MoE experts, commit 0e1a332c6 — E/U).
4. No PCIe/network stall between nodes per chunk.

Honest assessment: MacSeek needed an M5 Pro's 31-TFLOPS tensor API engine to
record 499 PP. Our combined prefill hardware is a Turing consumer GPU + M4 Pro
without tensor API. **500 PP should be treated as a stretch research target; a
realistic first-measured range is 100–250 PP, and the budget above defines what
would have to be true to beat it.** This statement is an estimate from spec-sheet
arithmetic, not a measurement.

### 4.3 Context, 128K+

KV per token: MQA single shared KV, head_dim 512 → K+V ≈ 2×512×2 B (F16) ≈ 2 KB
per layer per token before compression; DeepSeek-V4.1's compressed/sparse attention
(llama-kv-cache-dsv4/-dsa/-msa, E/U) and KV quant (`-ctk/-ctv` q4_0/q8_0) shrink
this further. 128K × 40 layers × 2 KB ≈ 10 GB at F16 uncompressed worst case —
fits only with quantized KV and/or the dsv4 compressed path; engram + expert
arenas must then shrink. Long-context TG will be lower than §4.1 numbers (MacSeek
sees ~23 vs 25 warm at 199K). Budget: declare 128K as "supported with quantized
KV, TG re-measured", not assumed equal to short-context TG.

## 5. Benchmark plan (M1 onward)

*(renumbered: the Strata comparison protocol is §6, added in M1A.)*

1. **Micro** (M1): memory bandwidth per node (read GB/s), NVMe aligned-random and
   seq MB/s per node, Ethernet iperf-class check, CPU quant-kernel throughput
   (AVX2 vs AVX-512), GPU dequant/GEMM probe for IQ2_XXS on both backends.
2. **Model gate** (M1): DeepSeek-V4.1-Flash load attempts + diagnosis matrix.
3. **Config ceiling** (M1): stock flags sweep on DeepSeek (single-node Win, then
   RPC split) — establishes the do-nothing baseline before any Beast code.
4. **Re-run §2** configs on Qwen4 to regenerate citable raw outputs.
5. **Fixed prompt sets** for PP/TG regression (short + 4K + 32K + needle),
   versioned in-repo, used by every milestone's perf gate.
6. Later milestones add: expert-cache hit-rate/throughput dashboards, spec-decode
   acceptance reporting, sustained-soak runs.

## 6. Strata comparison protocol (M1A amendment)

Purpose: answer "why is Strata faster than llama.cpp on MoE workloads?" with
Beast-grade evidence instead of inherited third-party numbers. **Not executed in
M1A** (no expensive benchmarks, no new model downloads). Runs in M1's idle
windows via the beast-check Strata adapter (ROADMAP M1 item 4).

### 6.1 Controls (apples-to-apples)

- Identical GGUF weights: the existing Qwen4-35B-A3B UD-Q4_K_XL files where
  Strata supports the architecture (verify Strata family support at run time;
  Strata's catalog is Qwen3.x/Flash-Next-centric — compatibility of UD-Q4_K_XL
  Qwen4-35B-A3B must be confirmed before any run, not assumed).
- Identical tokenized prompts: fixed versioned prompt set (BENCHMARKS §5.5);
  same tokenizer for timing attribution; unique prompt per request; prompt-cache
  counters checked per run (the pepitedata warmup-reuse trap).
- Identical context and output lengths; greedy (temp 0); thinking off.
- **Speculative decoding disabled on both engines initially** (Strata suffix
  drafter off; llama.cpp no `--spec-*`); a second pass with each engine's
  cheapest drafter on is reported separately, never mixed.
- Comparable memory budgets: same expert-cache MiB where both engines expose it
  (Strata `--expert-cache`, llama.cpp `--moe-cache-mib`); KV format matched
  (q8_0 both) or recorded as a confound.
- Cold and warm cache tests; ≥5 trials per config, rotated order; server restart
  between configs; thermal state recorded (cold vs sustained).
- Strata revision pinned (tag recorded in results); llama.cpp = our pin `77d428cd`
  **and** optionally upstream-current for the #33946/#34056 delta — reported as
  separate rows.

### 6.2 Measurements

Per run: TTFT, decode tok/s (median inter-token), end-to-end; expert-cache hit
rate + PCIe/NVMe bytes (each engine's own counters); where available: GPU idle
time and copy/kernel overlap (Nsight Systems or nvtx markers), CPU pool
utilization, disk MB/s, PCIe counters (Nsight or nvidia-smi dmon). Thermal:
clock + throttle reasons sampled during runs.

### 6.3 beast-check Strata adapter (spec)

`beast-check` (M1 harness) gains a `--strata` adapter mode:

1. Preflight: Strata install present + pinned revision recorded; Qwen GGUF
   compatibility check (family support for the local files); refuse to run if
   either fails, with a diagnostic.
2. Launch: Strata server from its run config with the control flags above
   (drafter off, matched cache/KV), health-check, then the fixed prompt set via
   the same client used for llama.cpp rows (identical request path).
3. Collect: server-reported timings + counters into the standard report schema;
   emit cold/warm/trial metadata.
4. Report: side-by-side table vs the llama.cpp pin rows from the same harness
   run; confounds column mandatory (KV format, drafter state, cache MiB, Strata
   revision).
5. Guardrails: never runs while oMLX or any download is active (same idle-window
   rule as all Beast benchmarks); bounded runtime (prompt set capped).

Acceptance for the adapter itself: passes preflight-failure paths (missing
install, incompatible GGUF) and produces a valid report on one full trial set
during an approved M1 idle window.

### 6.4 M1B execution (corrected in the M1A acceptance pass)

**Correction (D-008):** the round-1 claim "no Qwen GGUF on the Windows node"
was wrong. Qwen4-35B-A3B UD-Q4_K_XL is present and verified at HF snapshot
`3260a77d6f04ad2a5b227b1915b6a1d148140fad`
(`%USERPROFILE%\.cache\huggingface\hub\models--unsloth--Qwen4-35B-A3B-GGUF\
snapshots\3260a77d...`): shard 1 = 24,719,106,144 B, shard 2 = 11,520,258,240 B,
GGUF magic OK (size+magic level; no checksums computed). Manifest:
`tools/beast-check/manifests/qwen4-35b-a3b-ud-q4-k-xl.json`.

The execution commands now live in one place: **`docs/milestones/M1B.md`
§Run guide** (owner-run, categorized A–F by resource impact), driven by the
9-config matrix in `tools/beast-check/configs/matrix/`:

| # | Config | Gate | Dry-run state (M1A) |
|---|---|---|---|
| 01 | win-qwen (llama-bench baseline) | owner-approval | rc=0, model gate PASS |
| 02 | mac-qwen | mac-node + owner | rc=0, gate PASS (path on Mac differs) |
| 03 | dist-qwen (RPC 192.168.50.193:50052) | mac-node + owner | rc=0, gate PASS |
| 04 | hybrid expert cache (long workload) | owner-approval | rc=0, gate PASS |
| 05 | restricted 511 MiB cache, mmap | owner-approval | rc=0, gate PASS |
| 06 | restricted 511 MiB cache, direct I/O | owner-approval | rc=0, gate PASS |
| 07 | win-deepseek | 6 shards + owner | rc=0, gate correctly INCOMPLETE |
| 08 | dist-deepseek | 6 shards + mac + owner | rc=0, gate correctly INCOMPLETE |
| 09 | strata-qwen | compatible install + owner | engine unavailable + install diagnostics |

Harness safety now enforces: `--owner-approved` required for any real run
(exit 2 without); model-completeness gate refuses launch on incomplete
models (exit 4); oMLX probe is tri-state (unreachable = UNKNOWN, never pass).