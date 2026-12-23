# M1B Phase D — distributed DeepSeek baseline: owner execution guide

> **STATUS 2026-12-17**: sections 0-2 below describe the ORIGINAL ts 1,1
> smoke plan and are superseded. The authoritative controlled-experiment
> document is `CONTROLLED-EXPERIMENT.md` (candidate 1:5 selected via the
> allocation-free `llama-fit-params` estimator; owner-run probes PASSED).
> The wrapper now generates configs through `beast-check gen-run-config`
> (typed patching, validated, UTF-8 no BOM), captures native output
> independently, and is fail-closed at every step; functional validation:
> `validate-wrapper.ps1` (9 fixture-driven scenarios). Execution defects
> found by the owner run and their corrections: notes §10.

Self-contained: no coding agent required once you start. Every command below
is copy-paste ready; every artifact survives the oMLX disconnection because
it lands on disk under `tools/beast-check/results/phase-d/` (Windows) and
`/Volumes/Work/Beast/phase-d/` (Mac).

Scope restrictions honored by these scripts: no kernel modifications, no
model downloads, no Ubuntu integration, no reference-repo modification, no M2
implementation, no unapproved expensive benchmark (you are the approver).

---

## 0. Placement derivation (why these flags)

Facts from the pinned checkout (`C:\Beast\llama.cpp` @ 77d428cd) and the
Phase C tensor dump (`tools/beast-check/results/m1b/gguf-tensor-dump.json`):

- **RPC devices sit at the FRONT of the device list** ("to minimize network
  transfers", `src/llama.cpp:275-276`). With `--rpc`, device order is
  [RPC0 (Mac MTL0), CUDA0 (Windows)].
- **Offload is tail-anchored**: `i_gpu_start = n_layer_all + 1 - n_gpu_layers`
  (`src/llama-model.cpp:1964`); offloaded layers are distributed across
  devices by cumulative `tensor_split` proportions (`splits`, same file,
  ~1955-1975). With `-ngl 40 -ts 0.5,0.5`: offloaded layers split 50/50 →
  Mac gets layers ~1-20, Windows CUDA ~21-40; input layer always CPU.
- **Routed experts (~4.35 GB/layer, 157 GB total) stay on Windows CPU host
  buffers** via `-ncmoe 40` (mmap NVMe). They never cross Ethernet. Mac
  therefore computes attention/dense/shared for its layers on Metal; Windows
  CPU computes ALL expert math; Windows CUDA computes attention for its
  layers. One layer-boundary activation hop per token (~41 KB, ≈0.4 ms at
  1 Gbps) plus per-op copies for Mac layers (≈1.6-3 MB/token, ≈13-25 ms at
  line rate — acceptable against a ~456 ms/token Phase C TG, and the honest
  expectation is that distributed TG lands near, not above, single-node).
- **Engram/embedding lazy-read on Windows** via `-lzm on`
  (`TENSOR_READ_LAZY`, `src/llama-model-loader.h:70`; wired for deepseek41
  at `src/models/deepseek41.cpp:163`). The 137 GB embedding class is NOT
  transferred wholesale; only accessed rows are read, on the client disk.
- **First-run transfer budget**: Mac-resident tensors ≈ 20 layers ×
  ~150-173 MB ≈ 3.0-3.5 GB + KV ≈ 0.08 GB → ≈ 25-30 s at 1 Gbps plus hash/
  cache write (`--cache`, `LLAMA_CACHE=/Volumes/Work/Beast/cache`). Subsequent
  runs hit the Mac-side cache and skip re-transfer. **The whole 300 GB model
  is NOT transferred**; the smoke log must show ~3-4 GB, not hundreds.
- **Remote capabilities**: RPC backend exposes `host_buffer=false`,
  `buffer_from_host_ptr=false` (`ggml-rpc.cpp:2992-2993`) → NO remote pinned
  staging / remote direct I/O is assumed anywhere in this plan.
- **VRAM budgets**: Mac 48 GB unified (oMLX stopped; expect ≥40 GB free —
  verify); Windows CUDA: 20 layers ≈ 5.5-6.0 GB + ~1.9 GB system-level step
  (Phase C §1b) + 1.1 GB baseline ≈ 8.5-9.0 GB?? — MEASURED Phase C ngl24
  (24 layers) peaked 6441 MiB INCLUDING the step, so 20 layers ≈ 5.5-6.0 GB
  is inside the 8 GB card with the 7800 MiB abort threshold as guard.
- **Rejected configurations**: all-layer expert cache (previous Windows
  crash, 0xC00000FD) — not used; Mac-resident experts for ≥5 layers
  (≥21.8 GB) would consume most of unified memory and stream experts from
  the Mac's EXTERNAL NVMe per token — rejected as the initial plan.

Uncertainty register (verified by the smoke, not assumed): exact layer
device assignment, per-op copy volume, and cache-hit behavior on the second
run. The smoke verification checklist below is the authority.

---

## 1. Execution order (owner)

1. **Save and commit both OpenCode sessions** at a safe checkpoint (they will
   disconnect when oMLX stops).
2. **Windows preparation** (fast, safe any time):
   ```powershell
   cd C:\Beast\runtime\scripts\m1b-phase-d
   powershell -NoProfile -ExecutionPolicy Bypass -File prepare.ps1
   ```
   Expect: six shards verified, inventory/preflight written, RPC probe
   reported (False until step 4). STOP if verification fails.
3. **Stop oMLX on the Mac** (manual; disconnects coding sessions).
4. **Start the Mac RPC worker** (owner terminal on the Mac):
   ```sh
   bash /path/to/Beast-runtime/scripts/m1b-phase-d/start-mac-worker.sh
   ```
   (Copy the `scripts/m1b-phase-d/` folder to the Mac first, e.g. via the
   repo clone. It starts `caffeinate -i ggml-rpc-server --host 192.168.50.193
   --port 50052 --device MTL0 --cache` with `LLAMA_CACHE=/Volumes/Work/Beast/
   cache`, logs to `/Volumes/Work/Beast/phase-d/`, and runs a 5 s
   vm_stat/swap/memory_pressure logger. Ctrl+C stops both.)
5. **Verify Windows connectivity + device enumeration**:
   ```powershell
   Test-NetConnection 192.168.50.193 -Port 50052
   & C:\Beast\llama.cpp\build-beast-cu135-fixed\bin\Release\llama-completion.exe `
       -m C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf `
       --rpc 192.168.50.193:50052 --list-devices
   ```
   Expect RPC0 listed alongside CUDA0.
6. **Distributed smoke test**:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File run-distributed.ps1 -SkipBench
   ```
   Then run the **verification checklist** (section 2) BEFORE benchmarking.
7. **Controlled benchmark** (only if smoke verification passed):
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File run-distributed.ps1
   ```
   (Runs the smoke again then llama-bench p512/n64/r3 at the same placement.
   One configuration only; additional placements only if result-justified.)
8. **Stop owned processes**: `run-distributed.ps1 -Cleanup` on Windows;
   Ctrl+C in the Mac worker terminal.
9. **Restore oMLX** on the Mac (manual).
10. **Resume OpenCode** and analyze `results/phase-d/` + Mac logs.

## 2. Smoke verification checklist (gate for step 7)

From `results/phase-d/dist-smoke.err` (client log):
- [ ] `offloaded N/M layers to GPU` — N ≈ 40 (all offloadable layers).
- [ ] Per-layer `assigned to device` lines show a contiguous ~20-layer block
      on the RPC device and ~20 on CUDA0 (or the actual split the scheduler
      chose — record it verbatim).
- [ ] Routed experts (`ffn_*_exps`) NOT listed under RPC0/CUDA0 buffers
      (they are CPU/host-resident via -ncmoe 40).
From the Mac rpc log (`/Volumes/Work/Beast/phase-d/rpc-server-*.log`):
- [ ] First run: set_tensor volume ≈ 3-4 GB (NOT hundreds of GB); record
      wall time of the transfer separately from inference.
- [ ] Second run (the bench, or a repeat smoke): cache hits, ~no transfer.
From `dist-smoke.csv` (Windows monitor): VRAM max ≤ 7800 MiB; commit < 92%;
free RAM floor behavior consistent with Phase C (sawtooth OK).
From Mac monitor log: swap growth not sustained > 4 GB; unified memory
pressure not sustained critical.
From `dist-smoke.log`: coherent generated output present (greedy, 32 tokens).

If any box fails: stop, record, re-derive (section 0) — do NOT benchmark.

## 3. Abort conditions (owner-visible)

- Windows: monitor.ps1 aborts automatically (avail RAM < 200 MB 90 s /
  commit > 92% 10 s / VRAM > 7800 MiB 5 s) by taskkill of the owned PID
  tree only.
- Mac: if swap growth sustains > 4 GB or memory_pressure reports sustained
  critical/warning with swap rising, Ctrl+C the worker.
- Manual abort anywhere: `run-distributed.ps1 -Cleanup` (Windows, owned
  processes only) + Ctrl+C (Mac). Never kill unrelated processes.

## 4. Cleanup commands

Ownership model: every process the run script launches (benchmarks and its
monitors) is recorded with PID + name + start time in
`tools/beast-check/results/phase-d/owned-pids.json`. `-Cleanup` terminates
ONLY those recorded PIDs, re-verified by name and start time (PID-reuse
safe); it never enumerates processes by image name or directory. Verified
functionally: a tracked process is terminated, an untracked unrelated
process with the same image name survives.

```powershell
# Windows (tracked owned PIDs only):
powershell -NoProfile -ExecutionPolicy Bypass -File run-distributed.ps1 -Cleanup
```
```sh
# Mac: Ctrl+C in the start-mac-worker.sh terminal (trap stops the logger).
# Verify nothing owned remains:
pgrep -fl ggml-rpc-server || echo "no rpc-server running"
```

## 5. Open serving blocker (recorded, NOT root-caused)

Phase C found: llama-server `/completion` and `/v1/completions` return EOS at
token 1 for this model, while `/v1/chat/completions` computes tokens but
returned empty `content` with 32 max_tokens. Phase D adds evidence
(probe-s5): with `--reasoning off` + `reasoning_effort: none`, chat content
is NON-EMPTY — this model is a THINKING model and the server separates
reasoning tokens into `message.reasoning_content`; empty `content` with
`finish=length` is consistent with max_tokens consumed by the reasoning phase.
The legacy-endpoint EOS-first behavior remains a SEPARATE unresolved anomaly.
**Root cause is NOT established for either symptom.** Phase D uses
llama-completion/llama-bench only; no server patching.

Future diagnostic plan (not executed in Phase D):
1. Raw token IDs: server debug/verbose logging (`-lv` levels) or a
   logits/token dump path to compare chat vs completion token streams.
2. Chat template application: compare prompt_tokens (257 chat vs 227 raw)
   and template kwargs (`preserve_reasoning`, `enable_thinking`).
3. Reasoning-content parsing: inspect `reasoning_content` vs `content`
   across max_tokens budgets (8/32/128/512) to map the reasoning→answer
   transition; verify `--reasoning off|on|auto` and `--reasoning-budget`.
4. Stop reasons: finish_reason matrix across endpoints/lengths.
5. Completion endpoint behavior: legacy `/completion` vs `/v1/completions`
   vs chat on the same slot; EOS-first reproduction matrix across
   `-ngl/-ncmoe/-lzm/-fa` (Phase C probes s1-s4 as starting evidence).

## 6. Results

Filled post-execution in `docs/bench-results/M1B-PHASE-D-NOTES.md` (Windows)
and summarized there for the acceptance report.