# M1B Execution Guide (owner-run) — Phase A prepared 2026-12-17

Authorized at M1B authorization (accepted commit 22f902f). Harness: Rust
release executable. This guide is copy-paste ready. **Every group that loads a
model requires owner approval and, where noted, manual oMLX shutdown.**
Stopping oMLX disconnects the coding-model backend used by this project — do
that only after reviewing this entire guide.

Conventions used below:

```powershell
# Windows PowerShell session (any directory):
$BC   = "C:\Beast\runtime\target\release\beast-check.exe"
$BIN  = "C:\Beast\llama.cpp\build-beast-cu135-fixed\bin\Release"
$RES  = "C:\Beast\runtime\tools\beast-check\results\m1b"
New-Item -ItemType Directory -Force $RES | Out-Null
$QWEN = "%USERPROFILE%\.cache\huggingface\hub\models--unsloth--Qwen4-35B-A3B-GGUF\snapshots\3260a77d6f04ad2a5b227b1915b6a1d148140fad\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
$DS   = "C:\Beast\models\DeepSeek-1214"
```

Model revisions (recorded in result tables):
- Qwen4-35B-A3B **UD-Q4_K_XL**, HF snapshot
  `3260a77d6f04ad2a5b227b1915b6a1d148140fad` (shard 1 = model entry point;
  shard 2 sibling). Verified: exact sizes + GGUF magic.
- DeepSeek-V4.1-Flash-1214 **UD-IQ2_XXS**, 6 shards, local tree manifest
  `d84dcdef7b153330554f89c54070152486b12b8f`. Status at Phase A: shards
  1–5 complete, **shard 6 downloading** — DeepSeek groups stay GATED.

Speculative decoding is **OFF** in every command below (no draft arguments are
passed anywhere; llama.cpp/llama-bench do not speculate without a draft).
Record this in every result row.

Synthetic vs real workloads:
- **Synthetic** = llama-bench `-p/-pg` fixed token counts (prompt content is
  synthetic tokens, not text).
- **Real coding** = llama-completion/llama-server with the prompt files in
  `tools/beast-check/prompts/` (short ≈200 tok, medium ≈800 tok, long ≈1.3K
  tok; extend long via `python tools/beast-check/prompts/generate_long.py`).
  Never mix the two in one comparison table.
- Cache state: cold = fresh process, no prior request; warm = second request in
  the same server process (prefix cache hot). Record which. **Cached prompt
  processing is NOT cold prefill** — check the server's reused-token counters
  (`graphs reused` / prompt-cache counters in the log) before recording a TTFT.

---

## Group 1 — Lightweight diagnostics (safe during active downloads)

No model loading; oMLX may run; download may run.

```powershell
& $BC inventory --out $RES\inventory.json
& $BC preflight --out $RES\preflight.json
& $BC discover --out $RES\discover.json
& $BC verify-models --manifest C:\Beast\runtime\tools\beast-check\manifests\qwen4-35b-a3b-ud-q4-k-xl.json `
    --dir "%USERPROFILE%\.cache\huggingface\hub\models--unsloth--Qwen4-35B-A3B-GGUF\snapshots\3260a77d6f04ad2a5b227b1915b6a1d148140fad" `
    --out $RES\verify-qwen.json
& $BC verify-models --manifest C:\Beast\runtime\tools\beast-check\manifests\deepseek-1214-ud-iq2-xxs.json `
    --dir $DS --out $RES\verify-deepseek.json
```

Expected: all exit 0 except the DeepSeek verify while shard 6 downloads —
exit 1 with `complete: false`, `download_active: true`, shard 6 `missing`.
Prerequisites: none. Resources: negligible (file stats + 4-byte magic reads).
Failure diagnostics: exit 2 = bad manifest path; exit 4 never occurs here
(verify-only); `unavailable` strings in inventory JSON mean that probe failed
on this platform (record, do not retry blindly).

## Group 2 — Windows-only Qwen inference (approved idle-download window)

oMLX keeps running (it is on the Mac). The DeepSeek download contends for
NVMe I/O: prefer a paused-download window, or record the contention in the row.

```powershell
# 2.1 baseline llama-bench (synthetic), cold + warm profiles
& $BC run --config C:\Beast\runtime\tools\beast-check\configs\matrix\01-win-qwen.json `
    --profile cold --owner-approved --model $QWEN --out $RES\01-cold.json
& $BC run --config C:\Beast\runtime\tools\beast-check\configs\matrix\01-win-qwen.json `
    --profile warm --owner-approved --model $QWEN --out $RES\01-warm.json

# 2.2 real coding workload (synthetic-vs-real separation): llama-completion
& "$BIN\llama-completion.exe" -m $QWEN -c 8192 -fa on -ngl 999 `
    -f C:\Beast\runtime\tools\beast-check\prompts\short-coding.txt `
    -n 256 --temp 0 --no-warmup 2>&1 | Tee-Object $RES\real-short-cold.log
& "$BIN\llama-completion.exe" -m $QWEN -c 8192 -fa on -ngl 999 `
    -f C:\Beast\runtime\tools\beast-check\prompts\medium-coding.txt `
    -n 256 --temp 0 --no-warmup 2>&1 | Tee-Object $RES\real-medium-cold.log
& "$BIN\llama-completion.exe" -m $QWEN -c 8192 -fa on -ngl 999 `
    -f C:\Beast\runtime\tools\beast-check\prompts\long-coding.txt `
    -n 256 --temp 0 --no-warmup 2>&1 | Tee-Object $RES\real-long-cold.log
# warm (prefix-cache hot): repeat the SAME command once more per prompt;
# llama-completion is one-prompt-per-process, so "warm" here means a second
# process run back-to-back with the OS page cache hot — record it as such.
```

Expected: llama-bench envelope JSON with `metrics.pp_tps` / `metrics.tg_tps`
(non-null) and `status: "ok"`; llama-completion logs contain
`prompt eval time = ... tokens per second` and `eval time = ... tokens per
second` lines (these are the TTFT and decode sources; record both plus the
token counts printed on the same lines). Prerequisites: `--owner-approved`
present (otherwise exit 2); Qwen manifest verify passes (exit 0). Resources:
RTX 2070 8 GB (model slices + KV), ~26 GB system RAM during load. Failure
diagnostics: exit 4 = model gate (run verify-models); exit 1 = engine error
(read `error` in envelope / stderr log); CUDA OOM = reduce `-ngl` or `-c`;
port/busy errors only apply to server configs.

## Group 3 — Windows hardware microbenchmarks (idle-download window preferred)

Disk-bound: run only with the download paused or complete.

```powershell
# 3.1 NVMe sequential + aligned-random (SN850X): PowerShell-safe measurement
#     (1 MiB writes/reads to a scratch file on the NVMe, then delete)
$scratch = "C:\Beast\runtime\tools\beast-check\results\m1b\scratch.bin"
Measure-Command { $buf = New-Object byte[] (1MB); $fs=[IO.File]::Create($scratch);
  1..2048 | ForEach-Object { $fs.Write($buf,0,$buf.Length) }; $fs.Close() } |
  Select-Object TotalSeconds | Tee-Object $RES\nvme-seq.log
Remove-Item $scratch
# 3.2 CPU AVX2 vs AVX-512 probe and GPU GEMM probe: use llama-bench with
#     -dev CPU vs -dev CUDA on a tiny synthetic run (records per-backend t/s):
& "$BIN\llama-bench.exe" -m $QWEN -p 128 -n 32 -r 3 -o json -dev CUDA  2>&1 | Tee-Object $RES\gpu-probe.json
& "$BIN\llama-bench.exe" -m $QWEN -p 128 -n 32 -r 3 -o json -dev CPU  2>&1 | Tee-Object $RES\cpu-probe.json
```

Expected: seq write GB/s = bytes/seconds (compute in the table); probes emit
llama-bench JSON rows. Resources: NVMe scratch ≈1 GiB peak; CPU probe loads
the model on CPU (RAM-heavy: allow ~30 GB). Diagnostics: CPU probe OOM =
reduce `-ngl`/`-c` or skip; never run the CPU probe while the Mac-side oMLX
benchmark is planned in the same window.

## Group 4 — macOS compilation + hardware measurements (owner, on the Mac)

**Unverified from this node** (no SSH access; Mac state not inspectable).
All Mac commands are owner-executed; record actual outputs.

```sh
# 4.1 transfer the harness repo (no remote exists): on Windows
git -C C:\Beast\runtime bundle create C:\Beast\runtime\beast.bundle --all
#   copy beast.bundle to the Mac, then on the Mac:
git clone beast.bundle Beast-runtime
# 4.2 Rust toolchain (owner approval required for installation):
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
. "$HOME/.cargo/env"
# 4.3 build the harness on macOS:
cd Beast-runtime/tools/beast-check && cargo build --release
#     (first Mac build; classify compile errors as M1B findings, do not patch
#      inference-adjacent code without review)
# 4.4 build the Mac llama.cpp reference engine (repo already on the Mac):
cd /Volumes/Work/Beast/llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
cmake --build build -j --config Release
# 4.5 Mac hardware measurements (idle machine; oMLX stopped):
./build/bin/llama-bench -m <qwen gguf path on Mac> -p 512 -n 128 -r 3 -o json \
    | tee ~/m1b-mac-bench.json
system_profiler SPNVMeDataType | tee ~/m1b-mac-nvme.txt   # model/size only
```

Expected: cargo release binary at `target/release/beast-check`; llama-bench
JSON rows; Metal backend named in rows. Diagnostics: Metal toolchain errors =
Xcode CLT missing (`xcode-select --install`, owner approval); OOM = reduce
`-ngl`; do NOT run while oMLX serves.

## Group 5 — Mac-only inference (owner; oMLX STOPPED manually first)

Prerequisites (owner checklist, in order): (1) review this whole guide;
(2) stop oMLX on the Mac; (3) confirm free RAM on the Mac (owner judgment —
the harness cannot see it); (4) run:

```sh
# synthetic
/Volumes/Work/Beast/llama.cpp/build/bin/llama-bench \
    -m <qwen gguf on Mac> -p 512 -n 128 -r 3 -o json | tee ~/m1b-mac-only.json
# real coding (cold):
/Volumes/Work/Beast/llama.cpp/build/bin/llama-completion \
    -m <qwen gguf on Mac> -c 8192 -fa on -ngl 999 \
    -f <path>/prompts/medium-coding.txt -n 256 --temp 0 --no-warmup \
    2>&1 | tee ~/m1b-mac-real-medium.log
```

Expected: JSON rows with Metal backend; completion log timing lines.
Diagnostics: slow TTFT with hot page cache is NOT cold prefill — restart the
process between cold trials; Metal shader-compile warmup on first run =
expected cold penalty, record it.

## Group 6 — Distributed CUDA/Metal inference (owner; oMLX stopped; RPC up)

Prerequisites: oMLX stopped; on the Mac:

```sh
/Volumes/Work/Beast/llama.cpp/build/bin/ggml-rpc-server -H 0.0.0.0 -p 50052 -t 8 \
    | tee ~/m1b-rpc-server.log
```

On Windows:

```powershell
& $BC run --config C:\Beast\runtime\tools\beast-check\configs\matrix\03-dist-qwen.json `
    --profile cold --owner-approved --model $QWEN --out $RES\03-cold.json
```

Expected: envelope `status: ok`; server log shows RPC devices attached;
`metrics.pp_tps/tg_tps` populated. Diagnostics: `Failed to connect to
192.168.50.193:50052` = rpc-server not up or firewall; `invalid device: RPC0`
= rpc not attached (check `--rpc` and server log); first-load weight streaming
over 1 Gbps makes TTFT enormous by design (record load time separately).

## Group 7 — Hybrid expert cache comparison (Windows; approved window)

```powershell
& $BC run --config C:\Beast\runtime\tools\beast-check\configs\matrix\04-hybrid-expert-cache.json `
    --profile cold --owner-approved --model $QWEN --out $RES\04-cold.json
```

Controls vs 01/05/06: identical except the cache flags named in each config.
Record hit-rate counters if exposed (currently unavailable — mark UNAVAILABLE
in the table, do not estimate).

## Group 8 — Restricted-cache mmap vs direct-I/O (Windows; approved window)

```powershell
& $BC run --config C:\Beast\runtime\tools\beast-check\configs\matrix\05-restricted-cache-mmap.json `
    --profile cold --owner-approved --model $QWEN --out $RES\05-cold.json
& $BC run --config C:\Beast\runtime\tools\beast-check\configs\matrix\06-restricted-cache-dio.json `
    --profile cold --owner-approved --model $QWEN --out $RES\06-cold.json
& $BC compare $RES\05-cold.json $RES\06-cold.json --out $RES\cmp-05-06.json
```

The ONLY variable is `LLAMA_MOE_CACHE_DIRECT_IO` (0 vs 1) with `-lm mmap`
retained in both (verified against pinned llama-moe-cache.cpp). Any other
difference invalidates the comparison — re-diff the two envelopes' `config`
blocks before recording.

## Group 9 — Windows-only DeepSeek (GATED: all six shards verified)

```powershell
& $BC verify-models --manifest C:\Beast\runtime\tools\beast-check\manifests\deepseek-1214-ud-iq2-xxs.json --dir $DS
# exit 0 ONLY when all six shards report complete. Then:
& $BC run --config C:\Beast\runtime\tools\beast-check\configs\matrix\07-win-deepseek.json `
    --profile cold --owner-approved --out $RES\07-cold.json
```

Expected first attempt: either `status: ok` with recorded pp/tg, or a
diagnosed failure (record verbatim stderr; the load-failure root cause is an
M1B deliverable, not a surprise). RAM budget: allow ≥40 GB free before
attempt; reduce `-c` on OOM. Never run while shard 6 is downloading.

## Group 10 — Distributed DeepSeek (GATED: group 9 success + group 6 checklist)

```powershell
# Mac rpc-server up (group 6), then:
& $BC run --config C:\Beast\runtime\tools\beast-check\configs\matrix\08-dist-deepseek.json `
    --profile cold --owner-approved --out $RES\08-cold.json
```

Expect multi-minute weight streaming at load (1 Gbps × ~280 GB is hours —
**record load time and do NOT treat it as prefill**; if load exceeds the
window, abort and record the abort as the finding).

---

## Raw result storage + comparison tables

- Raw envelopes/logs: `tools/beast-check/results/m1b/` (gitignored; hashes
  recorded in BENCHMARKS.md when cited).
- Table template + required columns: `docs/bench-results/M1B-TEMPLATE.md`.
  Required per row: date, commit, engine+revision, model revision+quant,
  workload type (synthetic|real), prompt/output token counts, pp, tg, TTFT,
  load time, context, cache state, host RAM alloc, GPU mem alloc, SSD/net
  metrics if measured, trial count + variance, exact command + env, notes.
- Comparison rules: same workload type + same cache state + same context only;
  config-hash mismatch = do not compare (the compare command warns).

## Strata (optional, BLOCKED)

No compatible installation on this node (engine 0.1.55 binary present; control
plane + models missing). Until the owner restores/installs one and confirms
Qwen4 UD-Q4_K_XL compatibility, Strata rows stay out of all tables.