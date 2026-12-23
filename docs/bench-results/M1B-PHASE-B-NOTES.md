# M1B Phase B notes — Windows-only DeepSeek baseline

Date: 2026-12-17. Owner authorization: M1B Phase B message (six shards
verified, no active downloads, C: 162,515,849,216 bytes free, oMLX running on
the Mac). Constraints honored: oMLX not stopped; no kernel changes; no model
deletion; no distributed testing.

## 1. Model state + stale-artifact discrepancy (documented, caches NOT deleted)

`beast-check verify-models` (exact sizes + GGUF magic, read-only):
**all six shards complete** (results/m1b-verify-deepseek-final.json).

However the harness reports `download_active: true`. Cause: three stale
`.incomplete` artifacts remain under
`C:\Beast\models\DeepSeek-1214\.cache\huggingface\download\UD-IQ2_XXS\`
(residue of earlier interrupted download attempts; the final shards completed
through other transfers). Evidence that no download is active: a
`Win32_Process` CommandLine scan for huggingface/hf/hfd patterns matched only
the scanning process itself; the owner independently confirmed no matching
active processes. **The discrepancy is recorded, not "fixed"** — deleting
cache artifacts is outside this authorization. Consequence: harness
`download_active` stays true on this node until an owner-approved cleanup;
benchmark rows must note I/O contention as "none observed" only with process
evidence (as here).

## 2. Pre-load checks (before any model load)

| Metric | Value | Note |
|---|---|---|
| Free physical RAM | 43.4 GB of 63.2 GB | |
| Commit charge / limit | 25.8 GB / 94.4 GB | ~68.6 GB headroom |
| Free virtual | 68.6 GB | |
| VRAM | 8192 MiB total, **1172 MiB used**, 6% util | Pre-existing usage, not ours; recorded, not acted on |
| C: free | 151.2 GB | model is ~280 GB on disk; reads are streaming |
| Downloader processes | none | see §1 |

## 3. Conservative placement decisions (attempt A)

- `-ngl 0`: no GPU layers — VRAM footprint ~0; avoids any whole-model-in-VRAM
  attempt on an 8 GB card with 1172 MiB pre-existing usage.
- Default load mode (mmap): expert/engram tensors stay file-backed; physical
  RAM grows only via reclaimable page cache. **No configuration allocates the
  whole model in physical memory.**
- `-lzm on` (lazy mode): per-layer embedding/Engram tables read on demand from
  disk instead of being resident (pinned source: `TENSOR_READ_LAZY`,
  `src/llama-model-loader.h:70`, wired for deepseek41 at
  `src/models/deepseek41.cpp:163`).
- `-c 2048 -np 1 --temp 0 -n 32 --no-warmup`: owner-specified smoke-test
  shape; single sequence; greedy; cold (no warmup pass).
- Speculative decoding: not invoked (no draft arguments anywhere).

Expected cost profile (recorded as expectation, not measurement): with
~18.8 MB per (layer, expert) slice and top-6 × 40 layers, a generation token
routes ~4.5 GB of expert data; a 200-token prefill batch approaches one full
model sweep (~288 GB) at NVMe speed. A 32-token smoke test is therefore
minutes-scale on this hardware by design.

## 4. Attempt A

Command (exact):

```
llama-completion.exe -m <shard1> -c 2048 -n 32 --temp 0 -ngl 0 -lzm on
  -f prompts\short-coding.txt --no-warmup
```

Monitor: results/m1b/monitor-attemptA.csv (2 s samples: free RAM, commit,
VRAM, GPU util, disk R/W, process CPU/threads).
Log: results/m1b/attemptA.log.

RESULT (attempt A): **SUCCESS — first DeepSeek-V4.1-Flash-1214 load and
generation on this node.** Exit 0; log `results/m1b/attemptA.log`.

| Metric | Value | Note |
|---|---|---|
| Load time | 72 241 ms | cold process, mmap + lazy |
| Prompt eval | 72 240 ms / 229 tokens | **Caveat: this build's perf print reports prompt-eval equal to load time; PP is NOT separable here — use llama-bench (bench B) for PP** |
| Decode | 23 594 ms / 31 runs → 1.31 tok/s (761 ms/token) | CPU-only mmap placement |
| Total | 96 594 ms / 260 tokens | |
| Generated output | real review text captured (see log) | truncated at `> EOF by user`: stdin redirect + interactive mode interjected; follow-up runs use `-no-cnv` |
| Graphs reused / reallocs | 30 / 1 | |

Monitoring (monitor-attemptA.csv, 54 samples @2 s):

| Metric | Observed |
|---|---|
| Free RAM | min **19 MB** (page-cache saturation), recovered to ~51 GB post-exit |
| Commit | max 62.4 GB of 94.4 GB limit |
| Disk read | mean 521 MB/s, max 952 MB/s (expert streaming; below NVMe ceiling → partial page-cache reuse) |
| Disk write | max 904 MB/s (observed; attributed to system writeback under memory pressure — recorded, not explained) |
| VRAM | baseline 1172 MiB → **max 5202 MiB during a `-ngl 0` run**, back to 1151 MiB post-exit (observed anomaly; CUDA-side allocations despite CPU-only placement; recorded verbatim) |
| Responsiveness | monitor loop and shell remained responsive throughout; process CPU accumulated 522 s over ~2.2 min wall |

Interpretation guards: 1.31 tok/s is the *conservative placement* baseline
(CPU-only, mmap, no expert cache), NOT an optimized number; do not compare
against Qwen figures (different model, different placement). The
prompt-eval-equals-load artifact means attempt A cannot source PP; bench B
does.

## 5. Follow-up measurements

### bench B (first attempt): CLI syntax failure — diagnosed, not a placement fault

`llama-bench … -c 2048 …` → `error: invalid parameter for argument: -c`
(results/m1b/benchB.err). llama-bench has no `-c` flag (flag-verification
table recorded this before the run; the command was wrong, the placement
was not). Fix: remove `-c`; placement flags unchanged. No model config
changed before diagnosis, per authorization.

### bench B2 (synthetic PP/TG, same conservative placement): SUCCESS

Command: `llama-bench -m shard1 -ngl 0 -lzm on -p 512 -n 64 -r 1 -o json`
(results/m1b/benchB2.json; monitor-benchB2.csv; 56 samples).

| Metric | Value | Note |
|---|---|---|
| PP (512 tokens) | **5.078 tok/s** (100.83 s) | synthetic; CPU-only mmap; stddev 0 (r=1) |
| TG (64 tokens) | **1.673 tok/s** (38.26 s) | warm page cache after PP test in-process |
| Model metadata (GGUF-declared) | size 300,469,616,416 B; n_params 748,494,643,824; type label "deepseek41 ?B Q8_0" | recorded verbatim from bench JSON |
| Build | commit 77d428cd1, build 13423 | the pinned reference |
| Load mode / lazy | auto (mmap) / on | as configured |
| Free RAM | min 238 MB | page-cache saturation again; recovered post-exit |
| Commit | max 64.2 GB / 94.4 GB | |
| Disk read | mean 500 MB/s, max 962 MB/s | expert streaming; sub-NVMe-ceiling → partial cache reuse |
| VRAM | max 3167 MiB (baseline 1172) | **same anomaly as attempt A**: VRAM rises above baseline despite `-ngl 0`; recorded verbatim, unexplained, follow-up item — NOT a blocker |

Interpretation guards: 5.08 PP / 1.67 TG is the **conservative-placement
floor** (no GPU layers, no expert cache, mmap+lazy), not an optimized or
comparable figure; it must never be compared against Qwen numbers or against
targets. stddev is 0 because r=1 — variance unmeasured; a repeated-trial run
is a later authorization item.

### Real-workload run: NOT executed (scope stop)

Attempt A already captured a real coding-prompt generation (32 tokens,
interactive-mode truncation noted). The authorization says STOP after
establishing the initial baseline; a clean `-no-cnv` real run is deferred to
a later authorization.

## 6. Baseline status

**Initial Windows-only DeepSeek baseline ESTABLISHED**: load succeeds
(72.2 s cold), generation produces coherent output, PP/TG measured on a small
reproducible synthetic workload, resources monitored and recorded. Tables:
docs/bench-results/M1B-TEMPLATE.md (T5 success row + T7 baseline rows).