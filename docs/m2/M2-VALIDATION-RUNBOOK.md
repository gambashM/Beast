# Unified M2 Validation Runbook (native telemetry, Windows + macOS)

Status: **prepared, NOT executed.** The native + Rust gates that do NOT need a
model (build, unit tests, allocation-free loopback) are green on Windows. The
**real-inference capture** in §2 and the **macOS build/smoke** in §1 require
owner action and (for §2) explicit approval to run model inference. This runbook
does not start any inference by itself.

It covers the full M2 telemetry stack now on `beast-m2`:

| Milestone | Emitter file (sibling of the base) | What it measures |
|---|---|---|
| M2-0 | `<base>` (the base path itself) | placement, phase timing, correctness diag |
| M2-1 | `<base>.rpc.jsonl` | RPC transport: RTT, bytes, connections, protocol overhead |
| M2-2 | `<base>.sched.jsonl` | graph scheduling: splits, sync wait, fused-op diagnostics |
| M2-3 / M2-3b | `<base>.expert.jsonl` | expert/engram/SSD-IO: init/prefill/decode OS I/O, `read_bytes_per_token` |

All emitters are enabled by ONE env var: `LLAMA_BEAST_TELEMETRY=<base>`. Each
writes `<base>.<suffix>.jsonl` (M2-0 writes `<base>` directly). Detailed mode is
opt-in via `LLAMA_BEAST_TELEMETRY_DETAIL=1` (leave it UNSET for timed/aggregate
captures). Disabled by default — with the env var unset, no files are emitted
and nothing changes.

## Pinned revision and patch history

- Upstream pin: `77d428cd108ce44220489bd8539ee296d18db498` (ADR-0001).
- Beast fork: `C:\Beast\beast-engine`, branch `beast-m2`.
- Patch history: `C:\Beast\beast-engine\BEAST-FORK.md`.
- Transfer bundle: `C:\Beast\beast-m2.bundle` — head `6cc818f36`, carrying
  `c1fb5ee2d`+`9c48d4d1e` (M2-0), `e2e6cf873` (M2-1), `16155e676` (M2-2),
  `f829f2598` (M2-3), `849d8d57b` (M2-3b), `b7955bb96` (macOS hotfix),
  `0679cac34` (llama_process hook fix), `6cc818f36` (M2-3c readback + /STACK)
  on top of the pin.

Recreate the bundle after any new Beast commit (it is a snapshot):

```powershell
git -C C:\Beast\beast-engine bundle create C:\Beast\beast-m2.bundle `
  77d428cd108ce44220489bd8539ee296d18db498..beast-m2
git -C C:\Beast\beast-engine bundle verify C:\Beast\beast-m2.bundle   # -> "is okay"
```

Constraints honored throughout: reference `llama.cpp` read-only; oMLX + its model
storage untouched; no `llama.h` / ggml-cuda edits (incremental build preserved);
observation-only instrumentation (no routing/placement/mmap/caching/prefetch/
output change; no new blocking GPU/RPC sync).

---

## §1. macOS (M4 Pro) build & smoke check

> Companion to `docs/m2/M2-1-MACOS-PREP.md` (detailed clone/build rationale).
> This section is the copy-paste procedure, updated for the M2-3b bundle head and
> the M2-3 expert/OS-I/O checks. The Mac reference checkout is
> `/Volumes/Work/Beast/llama.cpp` (pinned `77d428cd1`, read-only). Build into a
> SEPARATE directory so the reference is never modified. Do NOT stop oMLX.

### 1.1 Copy the bundle to the Mac

Transfer `C:\Beast\beast-m2.bundle` to the Mac (e.g.
`/Volumes/Work/Beast/beast-m2.bundle`) by whatever file transfer the owner uses.

### 1.2 Clone the reference into a separate Beast directory, apply the bundle

```sh
# clones the pinned reference (77d428cd1) into a NEW directory; the reference
# itself is only read, never modified.
git clone /Volumes/Work/Beast/llama.cpp /Volumes/Work/Beast/beast-engine
cd /Volumes/Work/Beast/beast-engine
git fetch /Volumes/Work/Beast/beast-m2.bundle beast-m2:beast-m2
git checkout beast-m2
git log --oneline -1        # expect: 6cc818f36 (M2-3c: readback + /STACK)
```

### 1.3 Build with the Metal backend + RPC

```sh
cd /Volumes/Work/Beast/beast-engine
cmake -S . -B build-beast-metal \
  -DGGML_METAL=ON \
  -DGGML_RPC=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CCACHE=OFF
cmake --build build-beast-metal --config Release \
  --target llama llama-bench llama-completion llama-fit-params ggml-rpc-server \
  -j "$(sysctl -n hw.ncpu)"
```

**Compile gate for the macOS OS-I/O path:** the M2-3 expert emitter samples OS
I/O under `#elif defined(__APPLE__)` using `getrusage(RUSAGE_SELF)` (major/minor
faults) + `proc_pid_rusage` (`ri_diskio_bytesread`, `ri_phys_footprint`) from
`<libproc.h>` / `<sys/resource.h>`. These are part of libSystem (no extra link).
A clean `llama` build here proves the `__APPLE__` branch compiles — that is the
primary macOS gate. (Windows `GetProcessIoCounters`/`GetProcessMemoryInfo` and
Linux `getrusage` branches are `#ifdef`-excluded on macOS.)

### 1.4 Smoke check — expert emitter writes macOS fields (allocation-free, no inference)

`llama-fit-params` is metadata-only (reads the GGUF header, fits placement; it
does NOT load weights and does NOT run inference), so it is safe and cheap. Point
`-m` at any GGUF available on the Mac (if none is present, transfer a tiny test
GGUF, or skip the emit check — the §1.3 compile gate already validates the
`__APPLE__` branch).

```sh
mkdir -p /tmp/beast-mac-smoke
LLAMA_BEAST_TELEMETRY=/tmp/beast-mac-smoke/tel.jsonl \
LLAMA_BEAST_TELEMETRY_DETAIL=1 \
./build-beast-metal/bin/llama-fit-params \
  -m /path/to/any-model.gguf \
  -ngl 40 -ncmoe 35 -c 2048 --fit-print on
```

Confirm the macOS OS-I/O fields were emitted:

```sh
grep -o '"platform":"[^"]*"'            /tmp/beast-mac-smoke/tel.jsonl.expert.jsonl | head -1
#   expect: "platform":"macos"
grep -o '"phys_footprint_bytes":[0-9]*' /tmp/beast-mac-smoke/tel.jsonl.expert.jsonl | head -1
#   expect: a number > 0 (macOS-only field from proc_pid_rusage)
grep -o '"kind":"expert_io_phase".*"phase":"init"' /tmp/beast-mac-smoke/tel.jsonl.expert.jsonl | head -1
#   expect: an init phase record with duration_ns + read_bytes
```

### 1.5 Ingest the macOS smoke file with beast-check (optional)

```sh
# build beast-check on the Mac (Rust), or copy the Windows-built binary is NOT
# portable — build it:
cargo build --release   # in the runtime repo
./target/release/beast-check telemetry \
  --file /tmp/beast-mac-smoke/tel.jsonl \
  --expert-file /tmp/beast-mac-smoke/tel.jsonl.expert.jsonl \
  --out /tmp/beast-mac-smoke/combined.json
# expect exit 0 and "consistency_issues": [] for expert
```

---

## §2. Real inference capture (unified M2 baseline)

> **REQUIRES OWNER APPROVAL to run model inference.** These commands launch a
> real distributed decode (the 300 GB DeepSeek MoE). Do NOT run them as part of
> M2-3b. The point of the capture is the **SSD `read_bytes_per_token` during
> prefill and decode** (M2-3b) plus RPC RTT/bytes (M2-1) and graph splits/sync
> wait (M2-2) in one unified summary.
>
> Use **AGGREGATE** mode (leave `LLAMA_BEAST_TELEMETRY_DETAIL` UNSET) for the
> timed baseline. DETAILED adds per-step records and per-token OS sampling —
> only for an untimed diagnostic run.
>
> Flags below are the common llama args (`common/arg.cpp`): `-p/--prompt`,
> `-n/--predict`, `-ngl`, `-c`, `-sm/--split-mode`, `-ts/--tensor-split`,
> `-ncmoe/--n-cpu-moe`, `-lzm/--lazy-mode`, `--rpc`, `-dev/--device`. Match the
> device split to the approved distributed config.

### 2a. Windows + CUDA (local RPC loopback peer — no Mac needed)

Exercises all three emitters on REAL inference (prefill + decode fire) using a
local CPU RPC server as the RPC0 peer. CUDA0 runs on the RTX 2070.

```powershell
# Terminal 1 — local RPC server (CPU device; lightweight peer, no GPU):
C:\Beast\beast-engine\build-beast-msvc\bin\Release\ggml-rpc-server.exe `
  --host 127.0.0.1 --port 50057 --device CPU

# Terminal 2 — short controlled capture (AGGREGATE; all three emitters):
$cap = "$env:TEMP\beast-m2-capture"
New-Item -ItemType Directory -Force $cap | Out-Null
$env:LLAMA_BEAST_TELEMETRY = "$cap\tel.jsonl"
# NOTE: do NOT set LLAMA_BEAST_TELEMETRY_DETAIL (aggregate / timed baseline)

C:\Beast\beast-engine\build-beast-msvc\bin\Release\llama-completion.exe `
  -m C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf `
  --rpc 127.0.0.1:50057 --device CUDA0,RPC0 `
  -sm layer -ts 1,5 -ngl 40 -ncmoe 35 -lzm on `
  -c 2048 -p "The capital of France is" -n 32

# Stop the server (Terminal 1: Ctrl-C) when the client finishes.
```

This produces `tel.jsonl` (M2-0), `tel.jsonl.rpc.jsonl` (M2-1),
`tel.jsonl.sched.jsonl` (M2-2), `tel.jsonl.expert.jsonl` (M2-3). The prompt is
prefilled (one `prefill` phase, n_tokens = prompt length), then 32 decode calls
(one accumulating `decode` phase). The `expert_io_phase` records for prefill and
decode carry `read_bytes_per_token` — the SSD read amortization M2-3b targets.

### 2b. Windows + Mac (distributed — Mac is the RPC0 peer)

Same client, but the RPC peer is the Mac (Metal). The Mac runs the Beast-built
`ggml-rpc-server` from §1.3. **Do NOT stop oMLX** — use a distinct port and the
Beast-built server binary.

```sh
# Mac (Terminal 1) — Beast RPC server on Metal, distinct port:
cd /Volumes/Work/Beast/beast-engine
LLAMA_BEAST_TELEMETRY= /Volumes/Work/Beast/beast-engine/build-beast-metal/bin/ggml-rpc-server \
  --host 0.0.0.0 --port 50058 --device Metal
```

```powershell
# Windows (Terminal 2) — client targets the Mac RPC peer:
$cap = "$env:TEMP\beast-m2-capture-winmac"
New-Item -ItemType Directory -Force $cap | Out-Null
$env:LLAMA_BEAST_TELEMETRY = "$cap\tel.jsonl"

C:\Beast\beast-engine\build-beast-msvc\bin\Release\llama-completion.exe `
  -m C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf `
  --rpc <MAC_IP>:50058 --device CUDA0,RPC0 `
  -sm layer -ts 1,5 -ngl 40 -ncmoe 35 -lzm on `
  -c 2048 -p "The capital of France is" -n 32
```

(`LLAMA_BEAST_TELEMETRY=` empty on the Mac server: the M2-1 RPC telemetry is
client-emitted — the Windows node is the measurement of record. See
M2-1-MACOS-PREP.md §6.)

### 2c. Unified M2 baseline summary (all three emitters into beast-check)

```powershell
$cap = "$env:TEMP\beast-m2-capture"   # or beast-m2-capture-winmac
C:\Beast\runtime\target\release\beast-check.exe telemetry `
  --file                 "$cap\tel.jsonl" `
  --rpc-file             "$cap\tel.jsonl.rpc.jsonl" `
  --sched-file           "$cap\tel.jsonl.sched.jsonl" `
  --expert-file          "$cap\tel.jsonl.expert.jsonl" `
  --out                  "$cap\m2-baseline.json"
# exit 0  =>  every consistency check passed (consistency_issues: [] everywhere)
```

What to read in `m2-baseline.json` (the unified M2 baseline):

- **RPC (M2-1)** — `rpc.rtt.avg_ns` (client-node round-trip latency),
  `rpc.summary.bytes_sent` / `bytes_recv`, `connections`, and the protocol
  overhead reconciliation (`requests*9 + responses*8`).
- **Scheduler (M2-2)** — `sched` splits / per-device node counts, sync-wait time,
  and fused-op diagnostics (requested vs selected backend per op).
- **Expert / SSD-IO (M2-3 / M2-3b)** — `expert.phase_breakdown`:
  - `init.read_bytes`, `init.page_faults`, `init.duration_ns` (model load),
  - **`prefill.read_bytes_per_token`** and **`decode.read_bytes_per_token`**
    (the SSD read amortization per token — the M2-3b headline metric),
  - `expert.is_moe`, `expert.engram_present`, `expert.n_experts`,
    `expert.n_experts_used`.
- **Placement (M2-0)** — `placement` / `phase` / `diag` records in the base file.

Pass criteria for a capture: `beast-check` exits **0**, and every section reports
`"consistency_issues": []`. For an inference run, expect
`expert.phase_breakdown.prefill` and `.decode` to be present with
`n_tokens > 0` and a non-zero `read_bytes_per_token` (lazy/expert weights read
from SSD or paged cache during decode).

### 2d. Optional untimed Zipf locality trace (DETAILED, separate run)

Only after an aggregate baseline is captured, a DETAILED run
(`LLAMA_BEAST_TELEMETRY_DETAIL=1`) adds per-step `expert_step` records (per-call
OS I/O deltas). Note: real MoE expert ids are device-resident
(`ggml_argsort_top_k`), so `expert_layer.expert_counts` stays empty
(`indices_host_accessible=false`) and locality is estimated, not measured — see
Limitations. The optional `BEAST_EXPERT_TRACE_READBACK` host readback of
`selected_experts` is **deferred** (it would require a blocking GPU->CPU copy on
the hot path or invasive ggml-cuda/graph changes); it is not wired in M2-3b.

---

## STOP boundary

M2-3b prepares the code, the bundle, and this runbook, then STOPS. Running any
§2 inference capture, and the §1 macOS build/smoke, require owner approval. No
M2-4 (CPU/GPU overlap) work starts until M2-3b + the validation pass are
accepted.