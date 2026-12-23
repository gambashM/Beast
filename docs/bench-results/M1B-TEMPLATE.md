# M1B benchmark result template

Copy one row per trial. Rules (BENCHMARKS.md §1 + M1B guide):
- Synthetic and real-coding workloads never share a comparison table.
- Cached prompt processing is NOT cold prefill: record cache state and the
  server's reused-token counters; reject rows whose prefix cache was hot when
  a cold number was intended.
- Config-hash mismatch between compared rows = do not compare.
- Unavailable metrics are written as UNAVAILABLE, never estimated.
- Strata rows: only with a compatible installation; otherwise omitted.

| date | commit | engine+rev | model rev+quant | workload | prompt tok | out tok | pp t/s | tg t/s | TTFT s | load s | ctx | cache state | host RAM alloc GB | GPU mem MB | SSD MB/s | net MB/s | trials | variance | command+env ref | notes |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|
|  |  |  |  | synthetic\|real |  |  |  |  |  |  |  | cold\|warm |  |  |  |  |  |  | results/m1b/… |  |

## Filled tables

### T1 — Windows-only Qwen (group 2)

| date | commit | engine+rev | workload | pp t/s | tg t/s | TTFT s | trials | variance | ref |
|---|---|---|---|---:|---:|---:|---:|---|---|
|  |  |  |  |  |  |  |  |  |  |

### T2 — Hybrid vs restricted cache (groups 7–8)

| date | config | DIRECT_IO | pp t/s | tg t/s | TTFT s | trials | ref |
|---|---|---|---:|---:|---:|---:|---|
|  | 04 | n/a |  |  |  |  |  |
|  | 05 | 0 |  |  |  |  |  |
|  | 06 | 1 |  |  |  |  |  |

### T3 — Mac-only (group 5) — UNVERIFIED until executed on Mac

| date | commit | engine+rev | workload | pp t/s | tg t/s | TTFT s | trials | ref |
|---|---|---|---|---:|---:|---:|---:|---|
|  |  |  |  |  |  |  |  |  |

### T4 — Distributed (groups 6, 10)

| date | commit | topology | model | load s | pp t/s | tg t/s | TTFT s | trials | ref |
|---|---|---|---|---:|---:|---:|---:|---:|---|
|  |  | CUDA+Metal RPC |  |  |  |  |  |  |  |

### T5 — DeepSeek load diagnosis (groups 9–10)

| date | config | outcome | root cause (if failed) | verbatim ref |
|---|---|---|---|---|
| 2026-12-17 | 07 (as llama-completion, conservative: -ngl 0 -lzm on -c 2048) | **SUCCESS** (load 72.2 s; 31 decode runs; real output captured) | n/a | results/m1b/attemptA.log |
| 2026-12-17 | 07 via llama-bench | first attempt CLI-syntax failure (`-c` unsupported by llama-bench); diagnosed, relaunched without `-c` → SUCCESS | invalid CLI flag (not placement) | results/m1b/benchB.err, benchB2.json |
|  | 08 | not run (distributed forbidden this pass) |  |  |

### T7 — DeepSeek conservative baseline (Windows-only, group 9)

| date | commit | placement | workload | pp t/s | tg t/s | TTFT s | load s | trials | ref |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 2026-12-17 | 77d428cd1 | -ngl 0, mmap, -lzm on, -c 2048, spec off | real short-coding, 32 tok | n/a (perf-print artifact: prompt-eval == load time) | 1.31 | n/a | 72.24 | 1 | attemptA.log |
| 2026-12-17 | 77d428cd1 | same | synthetic -p 512 -n 64 | 5.078 | 1.673 | n/a | (in bench) | 1 | benchB2.json |

Guards: conservative-placement floor; not comparable to Qwen rows or to
targets; stddev unmeasured (r=1); VRAM-above-baseline anomaly recorded
(M1B-PHASE-B-NOTES.md §5). Superseded by T8/T9 repeated measurements.

### T8 — Phase C CUDA placement sweep (smoke -p 256 -n 32 -r 1, -ncmoe 40)

| date | commit | -ngl | pp t/s | tg t/s | VRAM max MiB | aborts | ref |
|---|---|---:|---:|---:|---:|---:|---|
| 2026-12-17 | 77d428cd1 | 8 | 3.108 | 1.888 | 4243 | 0 | cuda-ngl8.json |
| 2026-12-17 | 77d428cd1 | 16 | 3.203 | 1.690 | 5418 | 0 | cuda-ngl16.json |
| 2026-12-17 | 77d428cd1 | 24 | 3.185 | 1.991 | 6863 | 0 | cuda-ngl24.json |
| 2026-12-17 | 77d428cd1 | 32 | — | — | 7829 | 1 (VRAM sustained) | cuda-ngl32.err |

### T9 — Phase C fair comparison (-p 512 -n 64 -r 3)

| date | commit | config | pp t/s ±σ | tg t/s ±σ | VRAM max | ref |
|---|---|---|---|---|---:|---|
| 2026-12-17 | 77d428cd1 | -ngl 0 -lzm on | 4.651 ± 0.223 | 1.869 ± 0.195 | 2918 | rep-bench3.json |
| 2026-12-17 | 77d428cd1 | -ngl 24 -ncmoe 40 -lzm on | 5.240 ± 0.029 | 2.191 ± 0.083 | 6441 | fair-ngl24.json |

### T10 — Phase C hybrid expert cache (server, cold prefix cache, prefill only)

| date | commit | cache MiB | DIRECT_IO | prompt_ms | implied PP | VRAM max | generation | ref |
|---|---|---:|---:|---:|---:|---:|---|---|
| 2026-12-17 | 77d428cd1 | — | 0 | 80052 | 2.84 | 6475 | EOS-first anomaly (open) | hyb-control-nocache |
| 2026-12-17 | 77d428cd1 | 512 | 0 | 73710 | 3.08 | 6912 | EOS-first anomaly (open) | hyb-512-dio0 |
| 2026-12-17 | 77d428cd1 | 1024 | 0 | 73693 | 3.08 | 7490 | EOS-first anomaly (open) | hyb-1024-dio0 |
| 2026-12-17 | 77d428cd1 | 2048 | 0 | 81708 | 2.78 | 7777 | EOS-first anomaly (open) | hyb-2048-dio0 |
| 2026-12-17 | 77d428cd1 | 1024 | 1 | 27521 | 8.25 (cache-warm confound) | 7499 | EOS-first anomaly (open) | hyb-1024-dio1 |

Guards: base `-ngl 24 -ncmoe 40 -lzm on -fa on`; sequential runs share one
machine's page cache (warming uncontrolled — last-run number not comparable);
no TG/decode claims until the EOS-first correctness anomaly is resolved
(M1B-PHASE-C-NOTES.md §4). Anomaly isolated to the server token↔text path
(§4a): chat endpoint computes 32 tokens but returns empty content; legacy
endpoints EOS-first; completion path unaffected.

### T11 — Phase C hybrid TG recovery via /v1/chat/completions (timings only)

| date | commit | cache MiB | DIRECT_IO | PP (257 tok) | TG (32 tok) | ms/tok | abort | ref |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 2026-12-17 | 77d428cd1 | — | 0 | 2.63 | 1.83 | 546 | 0 | s4b-control-nocache |
| 2026-12-17 | 77d428cd1 | 512 | 0 | 2.58 | 1.34 | 747 | 0 | s4b-512-dio0 |
| 2026-12-17 | 77d428cd1 | 1024 | 0 | 2.59 | 1.34 | 747 | 0 | s4b-1024-dio0 |
| 2026-12-17 | 77d428cd1 | 2048 | 0 | — | — | — | 1 (VRAM sustained 7832 MiB) | s4b-2048-dio0 |
| 2026-12-17 | 77d428cd1 | 1024 | 1 | 5.84 (cache-warm confound) | 1.84 | 544 | 0 | s4b-1024-dio1 |

Guard: content validity NOT claimed (see M1B-PHASE-C-NOTES.md §4a as
reclassified in Phase D: thinking-model reasoning separation verified by
probe-s5; legacy EOS-first symptom still open); cache arms show no TG
improvement at this base — recorded as observation, causes unattributed
(page-cache state uncontrolled across sequential runs).

### T6 — Hardware microbenchmarks (group 3) + Mac hardware (group 4)

| node | metric | value | method ref |
|---|---|---|---|
| win | NVMe seq write GB/s |  |  |
| win | RAM GB/s |  |  |
| win | GPU probe pp/tg |  |  |
| mac | RAM GB/s |  |  |
| mac | NVMe GB/s |  |  |