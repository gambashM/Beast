# M1B Phase C notes — Windows acceleration baseline

Date: 2026-12-17. Authorization: M1B Phase C message (Phase B accepted at
faf420c). Constraints honored: oMLX keeps running; no distributed inference;
no kernel changes; no reference-repo modifications; no pagefile/OS/driver
changes; unrelated processes never terminated.

## 0. Placement facts (measured, not assumed)

Tensor dump via pinned gguf-py reader
(`tools/beast-check/gguf_tensor_dump.py`, output
`results/m1b/gguf-tensor-dump.json`), totals = 300,469,616,416 B (matches
bench model_size):

| Category | MB | Note |
|---|---:|---|
| attn | 5,107 | ~104–128 MB/layer across 40 layers |
| experts (routed) | 156,881 | ~4.35 GB/layer (384 experts) — the dominant weight class |
| shared | 1,332 | ~33 MB/layer |
| embedding (incl. engram tables) | 136,677 | lazy-loaded (`-lzm on`) |
| small (norms/router/hc) | 473 | |

Quant mix (per type, MB): Q5_K 135,488 (engram-dominant), IQ2_S 65,294,
IQ3_XXS 26,011, IQ1_S 17,695, IQ2_XXS 38,539, IQ2_XS 7,857, Q8_0 5,351,
Q6_K 2,151, Q2_K 1,486, F32 474, BF16 124.

Placement consequence: GPU offload of attention/dense is cheap (~150–170
MB/layer incl. shared+small); routed experts (~4.35 GB/layer) must remain
CPU-resident (`-ncmoe`) or be served through the expert cache. This shapes
every CUDA/hybrid configuration below.

VRAM budget: 8192 MiB total − 1172 MiB pre-existing usage ≈ 7020 MiB;
Phase C abort threshold 7600 MiB (monitor.ps1).

## 1. Baseline anomaly findings

### 1a. Prompt-eval time == load time (RESOLVED, source-level)

Pinned source `src/llama-context.cpp:1161-1165`:

```cpp
// get a more accurate load time, upon first eval
if (n_queued_tokens > 0 && !has_evaluated_once) {
    t_load_us = ggml_time_us() - t_start_us;
    has_evaluated_once = true;
}
```

`t_load_us` is OVERWRITTEN at the first eval. When the first eval is the
prompt batch (llama-completion with `-f`), `t_load` and `t_p_eval` measure
the same interval by construction (Phase B: 72 241.17 vs 72 240.22 ms).
Therefore Phase B's "load time" is really "time to first-token" (model load
+ lazy expert reads during first prefill), and llama-completion cannot
separate pure load from prefill. **llama-bench is the instrument for PP/TG
separation** (its pp and tg tests are separate runs). Phase B numbers are
recorded with this caveat; no retraction needed.

### 1b. VRAM rises despite -ngl 0 (V1 measured; cause under isolation)

Run V1 (`-ngl 0 -lzm on -c 512 -n 4`, tiny prompt; CSV
`anomaly-V1-ngl0.csv`): total VRAM 1090 → 1174 MiB (baseline) during load,
then a step to **3062 MiB (+1.9 GB)** in the final seconds of the run, back
to 1176 at exit. `nvidia-smi --query-compute-apps` attributed **0 MiB to the
benchmark PID** in every sample (and returned `[N/A]` used_memory in some
samples) — the allocation is real system-wide but not attributable via that
query on this WDDM setup. Phase B (longer run, `-c 2048`, 32 tokens) peaked
at 5202 MiB, so the allocation scales with run length/context, not a fixed
CUDA-context cost.

Isolation runs (all tiny-prompt, `-c 512 -n 4`, CSVs `anomaly-V*.csv`):

| Run | Variant | VRAM step observed? | CUDA in log? |
|---|---|---|---|
| V1 | `-ngl 0` default | yes: 1174 → 3062 MiB at generation onset, back to 1176 at exit | yes |
| V2 | `CUDA_VISIBLE_DEVICES=""` (no CUDA backend; log has no `ggml_cuda_init` line) | **yes: identical 1090 → 3062 step** | no |
| V3 | `-nkvo` (no KV offload; correct alias — single-dash `-no-kv-offload` is rejected by this binary) | yes: same step | yes |
| idle | no benchmark, 4 min | **no: flat 1090 MiB** | n/a |

Conclusions:
1. The +1.9 GB step is **not** caused by the benchmark process's CUDA backend
   (V2 proves it: no CUDA devices visible, step identical) and **not** KV
   offload (V3). It occurs only during benchmark execution (idle probe flat)
   and at generation onset in all variants.
2. `nvidia-smi --query-compute-apps` is **useless for attribution on this
   machine**: every one of the 21-22 resident GPU processes (explorer,
   TeamViewer, ChatGPT, steam, WindowsTerminal, …) reports `[N/A]` memory,
   before and during our runs. Per-PID attribution is therefore not possible
   with available tooling; `pmon` sampling is added in the repetition runs as
   a second attribution attempt.
3. Safety-relevant reading: with `-ngl 0` the model's weights and compute are
   **not** in VRAM (a CUDA-free process produces identical generation and the
   step is not model weights — 1.9 GB cannot hold any layer slice of this
   model). The unattributed system-wide VRAM step is recorded as an OPEN
   anomaly with this evidence; it does not change the CPU-placement
   classification of `-ngl 0` runs, but Phase B runs are only now (with V2 +
   idle evidence) classified as CPU-executed for model work.
4. Phase B's 5202 MiB peak vs V1's 3062 MiB: the step scales with run length
   /context; consistent with a system-level effect growing with duration,
   still unattributed.

### 1c. Available RAM falling to ~19 MB (Phase B) / sawtooth (V1)

V1 free-RAM curve oscillates 9.5 → 49.6 GB repeatedly with page-read bursts
(576, 427, 282 reads/s): the mmap lazy-load working set cycles through the
standby cache. "Available MBytes" counts free + standby; the 19 MB trough in
Phase B was the low point of this sawtooth under a longer run with commit at
62-64 GB. It is **filesystem-cache pressure plus private commit**, not an
unbounded leak: commit stayed under the 94.4 GB limit, the system remained
responsive (1 s sampler cadence maintained), and RAM recovered to ~50 GB
after exit. Private working-set vs mapped pages: V1 sampler recorded process
WS (column dropped by a sampling bug in V1; fixed in V2/V3 sampler via
`Get-Process -Id`). Conclusion: reclaimable-cache-dominated pressure; abort
thresholds in §5 guard against the true-exhaustion case.

### 1d. Hard page faults / responsiveness

Page-read bursts (576/s peak in V1) are the hard-fault signal for mmap'd
expert reads on this build; no responsiveness loss observed (monitor cadence
held; shells interactive throughout). Phase B recorded the same pattern at
larger scale (disk read mean 521 MB/s).

## 2. Reproducible CPU baseline repetition

Config (identical across trials): `llama-completion -m shard1 -c 2048 -n 32
--temp 0 -ngl 0 -lzm on -f prompts/short-coding.txt -no-cnv --no-warmup`.
Speculative decoding off. Cold process per trial. Timings from stderr
(common_perf_print); resources from monitor.ps1 (1 s samples).

| Trial | load→first-eval (s) | prompt eval | decode (tok/s) | total (s) | tokens |
|---|---:|---:|---:|---:|---:|
| c1 | 118.02 | 227 tok @1.92 t/s* | 1.41 (31 runs) | 140.04 | 258 |
| c2 | 115.18 | 227 tok @1.97 t/s* | 1.45 (31 runs) | 136.56 | 258 |
| c3 | 115.91 | 227 tok @1.96 t/s* | 1.43 (31 runs) | 137.65 | 258 |

\* prompt-eval column carries the §1a artifact (same interval as load); the
usable synthetic PP number comes from llama-bench (§2b), not from here.

**Variance (n=3)**: decode 1.43 ± 0.02 tok/s (mean 1.43, sample σ 0.02);
load→first-eval 116.4 ± 1.6 s. Non-zero variance measured — Phase B's
zero-stddev single trial is superseded by this distribution.

**Token counts**: prompt 227 tokens under `-no-cnv` (raw prompt file) vs 229
under Phase B's interactive/chat-template mode — the template adds 2 tokens;
recorded so cross-mode comparisons stay honest.

**Correctness / determinism**: all three trials produced the identical first
generated line ("1. **`merge_intervals` assumes sorted input but never checks
it.**") under greedy decoding — deterministic across cold processes.

**GPU attribution attempt**: `nvidia-smi pmon -c 180 -s u` lists
llama-completion (type C) but reports no per-process sm/mem on this WDDM
stack (all "-"), like `--query-compute-apps` ([N/A]). Per-GPU-process
utilization attribution is unavailable on this machine; recorded as a
tooling limitation, not as evidence of GPU execution.

### 2b. Synthetic PP/TG repetition (llama-bench)

Attempts: `rep-bench` (15 s window) aborted 18:53; `rep-bench2` (60 s window)
aborted 19:02 at ~315 MB free while progressing — both recorded as failed
attempts under the then-current thresholds (§5 revision history). `rep-bench3`
(final thresholds) completed, exit 0, 0 aborts.

`llama-bench -p 512 -n 64 -r 3 -ngl 0 -lzm on` (results/m1b/rep-bench3.json;
stddev_ts = across-repetition variance, n=3):

| Metric | Mean | Stddev (3 reps) |
|---|---:|---:|
| PP (512 tok) | 4.651 tok/s | 0.223 |
| TG (64 tok) | 1.869 tok/s | 0.195 |

Phase B single-trial values (PP 5.078 / TG 1.673) lie within these
distributions' reach but are superseded by the repeated measurements.
Monitor (96 samples): VRAM max 2918 MiB, free RAM min 260 MB, commit max
59.2 GB, aborts 0 — the final threshold set let the thrash run to completion
without sacrificing safety.

## 3. CUDA acceleration sweep

Placement math first (§0): attn+shared+small ≈ 150–180 MB/layer on GPU;
routed experts ≈ 4.35 GB/layer must stay CPU (`-ncmoe 40`). Sweep used the
smoke size `-p 256 -n 32 -r 1` (short smoke before expensive runs),
`-lzm on`, monitor with final thresholds.

| `-ngl` | PP (256 tok) | TG (32 tok) | VRAM max (MiB) | aborts | notes |
|---:|---:|---:|---:|---:|---|
| 8 | 3.108 | 1.888 | 4243 | 0 | |
| 16 | 3.203 | 1.690 | 5418 | 0 | |
| 24 | 3.185 | 1.991 | 6863 | 0 | best TG in sweep |
| 32 | — | — | 7829 | 1 | **monitor abort (VRAM > 7800 sustained)** — protection worked; 32 layers do not fit with headroom; no JSON produced |

VRAM scaling check: (5418−4243)/8 ≈ 147 MB/layer and (6863−5418)/8 ≈ 181
MB/layer — matches the tensor-dump prediction (150–180 MB/layer), so the
GPU-side footprint is attention/dense/shared as designed, not experts.

Observations (recorded, not explained yet):
- PP at `-ngl 8/16/24` (~3.1–3.2 tok/s at p256) is BELOW the `-ngl 0`
  p512 figure (4.651) — different prompt sizes, not directly comparable; the
  fair same-size/same-repetition comparison is §3b.
- TG is dominated by CPU expert streaming in all variants; GPU attention
  offload moves TG only slightly (1.69–1.99).
- The all-layer MoE-cache configuration that previously crashed on Windows
  (0xC00000FD, project history) was NOT reproduced: no configuration here
  combines all-layer CPU MoE with an unbounded cache; `-ncmoe 40` + bounded
  `--moe-cache-mib` is the tested hybrid shape (§4).

### 3b. Fair comparison vs -ngl 0 (same size, same repetitions)

`llama-bench -p 512 -n 64 -r 3` (results/m1b/fair-ngl24.json; monitor
fair-ngl24.csv: VRAM max 6441 MiB, free RAM min 318 MB, 0 aborts):

| Config | PP (512 tok) | TG (64 tok) | VRAM max |
|---|---:|---:|---:|
| `-ngl 0` (§2b) | 4.651 ± 0.223 | 1.869 ± 0.195 | 2918 MiB |
| `-ngl 24 -ncmoe 40` | **5.240 ± 0.029** | **2.191 ± 0.083** | 6441 MiB |

**Winner: `-ngl 24 -ncmoe 40 -lzm on`** — +12.7% PP and +17.2% TG over
`-ngl 0` at equal size/repetitions, with tighter variance. The §3 sweep's
low PP at ngl8–24 was a smoke-size (p256) artifact, resolved by this
same-size comparison. This configuration is the base placement for §4.

Boundary recorded: `-ngl 32` exceeds the VRAM abort threshold (7829 MiB) —
24 is the highest stable layer count on this 8 GB card with the
~1.9 GB system-level VRAM step (§1b) present.

## 4. Hybrid expert caching

Base placement `-ngl 24 -ncmoe 40 -lzm on` (winner of §3b) + `-fa on`,
fresh llama-server per run (cold prefix cache confirmed: `cache_n: 0` in every
response), one `/completion` request (short-coding prompt, 227 tokens,
n_predict 32, temperature 0), port 8091. One variable at a time.

| Run | LLAMA_MOE_CACHE_DIRECT_IO | --moe-cache-mib | prompt_ms (227 tok) | implied PP | VRAM max | aborts |
|---|---:|---:|---:|---:|---:|---:|
| hyb-control-nocache | 0 | — | 80 052 | 2.84 t/s | 6475 MiB | 0 |
| hyb-512-dio0 | 0 | 512 | 73 710 | 3.08 t/s | 6912 MiB | 0 |
| hyb-1024-dio0 | 0 | 1024 | 73 693 | 3.08 t/s | 7490 MiB | 0 |
| hyb-2048-dio0 | 0 | 2048 | 81 708 | 2.78 t/s | 7777 MiB | 0 |
| hyb-1024-dio1 | 1 | 1024 | 27 521 | 8.25 t/s | 7499 MiB | 0 |

**Generation-surface anomaly (reclassified in Phase D prep — see §4a):**
every `/completion` response returned `tokens_predicted: 1`, `content: ""`,
`stop: true`, `predicted_ms: 0.001` — EOS at token 1 under ALL five hybrid
configs, while the completion-path runs (§2, `-ngl 0`) produced coherent text
with the same prompt and temperature. (Phase D probes s4/s5 later showed the
chat endpoint's empty content is thinking-model reasoning separation, not a
decode defect; the legacy EOS-first symptom remains open.)
TG/decode comparisons are therefore NOT available from these runs; only
prefill timings are recorded, and even those carry an uncontrolled
page-cache-warming caveat (sequential runs on one machine; the last run's
27.5 s prompt is 2.7× faster than the first — plausibly cache-warmth plus
DIRECT_IO, not attributable cleanly). Probe matrix (probe-*.response.json):
s1 `-ngl 0` plain / s2 `-ngl 24 -ncmoe 40 -lzm on` (no fa) / s3 `-ngl 0 -lzm on`
— results recorded when they land. Until resolved, NO hybrid-cache
performance claim is made (per authorization: do not invent unavailable
metrics; do not claim improvements from incomparable configurations).

VRAM boundary evidence: 2048 MiB cache pushed VRAM to 7777 MiB (abort
threshold 7800) — larger caches are not viable on this 8 GB card with the
~1.9 GB system-level step present; 1024 MiB (7490) is the practical ceiling
tested.

### 4a. Server generation-surface anomalies (RECLASSIFIED post-Phase C; one symptom still open)

**Correction (Phase D preparation, probes s4/s5):** the empty-`content`
symptom on `/v1/chat/completions` is NOT a decode/detokenize defect. This
model is a THINKING model: the server correctly separates thinking tokens
into `message.reasoning_content` (probe-s4 response carries the generated
review text under `reasoning_content` while `content` is empty with
`finish=length` — 32 max_tokens were consumed by the reasoning phase).
Probe-s5 (`--reasoning off` + `reasoning_effort: none`) returned NON-EMPTY
`content`, verifying the separation hypothesis. The legacy `/completion` and
`/v1/completions` EOS-first symptom (probe s1-s3, s4-completion) remains a
SEPARATE unresolved anomaly. Root causes are not established for either;
no server patching was performed. Consequences unchanged: no server-content
correctness claims from Phase C; hybrid TG recovered from server-log eval
timings (§4b) remains timing-only. Diagnostic plan: Phase D notes §5.

Probe matrix (probe-s1/s2/s3, probe-s4*, results/m1b/):

| Probe | Config / endpoint | Outcome |
|---|---|---|
| s1 | server `-ngl 0` plain, `/completion` | EOS at token 1 (`predicted_ms` 0.001) |
| s2 | server `-ngl 24 -ncmoe 40 -lzm on` (no fa), `/completion` | EOS at token 1 |
| s3 | server `-ngl 0 -lzm on`, `/completion` | EOS at token 1 |
| s4 | server `-ngl 0`, `/v1/chat/completions` | **finish=length, 32 tokens computed (server log: eval 19 627 ms / 32 tok, 633 ms/tok) but `content` = ""** |
| s4 | server `-ngl 0`, `/v1/completions` | EOS at token 1 |
| ref | llama-completion, same model/flags | coherent text, deterministic across trials (§2) |

Isolation conclusions: the defect is in the **server's token↔text path for
this model**, independent of placement (`-ngl 0/8/16/24`), `-ncmoe`, `-lzm`
and `-fa`. The chat endpoint proves decode compute happens (32 real decode
steps, 19.6 s) while the returned content is empty; the legacy endpoints stop
at EOS. Root cause inside the pinned build not identified (source-level
debugging of the server sampling/detokenize path is out of Phase C scope and
kernel changes are forbidden). Consequences: (1) hybrid TG is recovered from
server-log eval timings via §4b (speed valid; content validity NOT claimed);
(2) no server-path content-based correctness claims are made anywhere in
Phase C; (3) recorded as a blocking defect for any future server-based
benchmarking until fixed upstream or worked around.

### 4b. Hybrid TG recovery (server-log eval timings)

`phaseC-hybrid2.ps1`: same five configs as §4, base `-ngl 24 -ncmoe 40
-lzm on -fa on`, driven through `/v1/chat/completions` (prompt 257 tokens
with template); TG = 1000 / (eval ms / tokens) from each server log's
`print_timing` line; prefill = prompt eval line. Content validity not
claimed (defect §4a). Page-cache warming across sequential runs is
uncontrolled and recorded per run.

| Run | cache MiB | DIRECT_IO | prompt 257 tok | TG (32 tok) | VRAM max | abort |
|---|---:|---:|---:|---:|---:|---|
| s4b-control-nocache | — | 0 | 2.63 t/s | 1.83 (546 ms/tok) | ~6.5 GiB | 0 |
| s4b-512-dio0 | 512 | 0 | 2.58 t/s | 1.34 (747 ms/tok) | — | 0 |
| s4b-1024-dio0 | 1024 | 0 | 2.59 t/s | 1.34 (747 ms/tok) | — | 0 |
| s4b-2048-dio0 | 2048 | 0 | — | — | 7832 MiB | **monitor abort (vram_sustained)** — server killed mid-prefill by design; 2048 MiB cache not viable at `-ngl 24` |
| s4b-1024-dio1 | 1024 | 1 | 5.84 t/s (page-cache-warm, last run) | 1.84 (544 ms/tok) | — | 0 |

Reading (recorded, not over-claimed): at this base placement the VRAM expert
cache did **not** improve TG (1.34 vs 1.83 control for the dio0 arms) —
plausible mechanisms (cache/eviction overhead interacting with `-ncmoe 40`,
where all MoE compute is CPU-side) are hypotheses, not measured causes; a
controlled cache-on/off isolation at fixed page-cache state would be needed
to attribute, and sequential single-machine runs cannot provide that state
here. The dio1 arm's PP (5.84) is confounded by page-cache warmth from the
four preceding runs and is NOT a DIRECT_IO benefit claim. No hybrid
performance improvement is claimed from this table.

## 5. Resource protection thresholds (established before benchmarking)

monitor.ps1 samples at 1 s and aborts (taskkill /T /F on the monitored
benchmark PID only) on **sustained** exhaustion (final set, see revision
history below):
- available physical RAM < 200 MB for 90 consecutive samples, OR
- committed > 92% of commit limit for 10 consecutive samples, OR
- VRAM used > 7800 MiB for 5 consecutive samples.

Revision history (three sets, all recorded):
1. `avail < 2000 MB instant` — aborted two completion trials mid-generation
   (18:34/18:36): brief sub-2 GB troughs are the NORMAL mmap page-cache
   reclaim sawtooth (§1c). Rejected.
2. `avail < 800 MB sustained 15 s` — aborted llama-bench `-r 3` twice
   (`rep-bench` 18:53, `rep-bench2` 19:02) at ~315-330 MB free RAM while the
   machine was demonstrably progressing (disk streaming 0.4-0.7 GB/s, process
   CPU accumulating, 1 s monitor cadence held). With a working set far
   larger than RAM, a low-but-stable free floor is expected streaming
   behavior, not exhaustion. Rejected as too aggressive for this workload.
3. FINAL: `avail < 200 MB sustained 90 s` OR commit > 92% sustained 10 s OR
   VRAM > 7800 MiB sustained 5 s. The true exhaustion signals on this machine
   are commit-limit proximity and VRAM saturation; free-RAM floor only aborts
   near-zero for 90 s (thrash-to-standstill). Abort events recorded with a
   reason column; both rejected-attempt CSVs retained as evidence.
Windows retains the remainder; pagefile/OS/driver untouched; unrelated
processes never terminated (taskkill targets the monitored PID's tree only).

## 6. Acceptance summary (12 items per authorization)

1. **Baseline anomaly findings** — §1: (a) prompt-eval==load resolved from
   pinned source (`llama-context.cpp:1161-1165` overwrites t_load at first
   eval); (b) VRAM step is system-level, not model weights (CUDA-hidden V2 +
   flat idle probe + unattributable compute-apps/pmon on this WDDM stack);
   (c) free-RAM sawtooth = mmap page-cache reclaim, commit bounded, system
   responsive; (d) hard-fault bursts = lazy expert reads, responsiveness held.
2. **Configurations attempted** — V1/V2/V3 + idle probe; rep-c1..c3;
   rep-bench 1/2/3; cuda ngl 8/16/24/32; fair ngl24; hybrid ×5 (§4); probes
   s1–s4; hybrid2/s4b ×5. Full list with artifacts in results/m1b/.
3. **Successful / failed** — success: rep-c1..c3, rep-bench3, cuda 8/16/24,
   fair-ngl24, hybrid prefill arms, s4b ×4. Failed/aborted: cuda ngl32 (VRAM
   abort by design), rep-bench 1/2 (superseded thresholds), s4b-2048 (VRAM
   abort by design), server content path (open defect §4a).
4. **PP/TG measurements** — §2 (TG 1.43±0.02 real prompt, n=3), §2b (PP
   4.651±0.223 / TG 1.869±0.195, n=3, -ngl 0), §3b (PP 5.240±0.029 / TG
   2.191±0.083, n=3, -ngl 24), §4b (server-path TG 1.34–1.84, content
   invalid).
5. **Model load duration** — completion path load→first-eval 115.2–118.0 s
   (cold, mmap+lazy, ctx 2048); Phase B interactive 72.2 s (ctx 2048,
   different token count/mode); server "model loaded" ~16 s then first eval
   adds prefill (load and prefill not separable on server logs either).
6. **RAM/VRAM usage** — per-run tables in §1–§4: free RAM floor 3–350 MB
   (sawtooth), commit peak 64.2/94.4 GB, VRAM 1090 baseline → 2918 (-ngl 0)
   → 6441 (-ngl 24) → 7832 (abort boundary); system step +1.9 GB (§1b).
7. **Disk activity / memory pressure** — disk read mean 500–521 MB/s during
   expert streaming (max 952–962), page-read bursts up to 576/s; pressure is
   cache-reclaim dominated, commit never near limit; responsiveness held
   (1 s monitor cadence throughout).
8. **Correctness checks** — identical greedy first line across 3 cold
   completion trials (§2); determinism holds on the completion path; server
   content path defective (§4a) → no server-content correctness claims; no
   metric invented anywhere (unavailable fields marked UNAVAILABLE).
9. **Best stable Windows-only configuration** — `llama-bench/llama-completion`
   path: `-ngl 24 -ncmoe 40 -lzm on` (PP 5.240±0.029, TG 2.191±0.083, VRAM
   6441 MiB, 0 aborts); `-ngl 0` remains the fallback when VRAM headroom is
   needed (PP 4.651±0.223, TG 1.869±0.195, VRAM 2918 MiB).
10. **Recommended initial distributed configuration** (UNTESTED, M2 planning
    only): ggml-rpc layer split; Windows node `-ngl 24 -ncmoe 40 -lzm on`;
    Mac worker `-ngl 0 -ncmoe 40 -lzm on` (Metal attention unverified for
    this arch); accept multi-minute weight streaming at load (RPC workers do
    not load models locally — known limitation); re-plan after Mac-side
    verification. Distributed inference was NOT run in Phase C.
11. **Raw artifact paths** — `tools/beast-check/results/m1b/`: inventory/
    preflight/discover/verify JSONs; anomaly-V1/V2/V3 CSVs; idle-vram-probe;
    rep-c1..3 (.log/.err/.csv/.pmon); rep-bench{,2,3}; cuda-ngl{8,16,24,32};
    fair-ngl24; hyb-*.{response.json,csv}; probe-s{1,2,3,4}.*; s4b-*;
    gguf-tensor-dump.json; monitor CSVs for every run.
12. **Git commit hash** — recorded in the Phase C completion commit (see
    project report); tree clean at commit time.