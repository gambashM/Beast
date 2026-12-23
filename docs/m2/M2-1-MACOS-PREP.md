# M2-1 — macOS (Metal) Beast Build Preparation

Status: **procedure prepared, NOT validated on a Mac.** The Windows build
success does NOT establish Metal compatibility. The Beast instrumentation is
platform-neutral (it uses only `ggml_time_us()` and the C++ standard library —
no Windows-specific code), but the Metal backend compilation must be confirmed
by an actual macOS build, which requires owner action on the Mac.

Constraints honored (owner directive):
- oMLX and its model storage are PRESERVED — nothing here stops oMLX.
- No resource-intensive Mac validation is performed without owner approval.
- The reference llama.cpp installation on the Mac is treated read-only.

## Pinned revision and patch history

- Upstream pin: `77d428cd108ce44220489bd8539ee296d18db498` (ADR-0001).
- Beast fork: `C:\Beast\beast-engine`, branch `beast-m2`.
- Patch history: `C:\Beast\beast-engine\BEAST-FORK.md` (M2-0 placement/phase/
  correctness telemetry + M2-1 RPC transport telemetry). All changes are
  instrumentation only; no numerical kernel altered; RPC protocol unchanged.

## Transfer artifact (created on Windows)

A verified git bundle carrying the Beast commits on top of the pinned upstream:

```
C:\Beast\beast-m2.bundle        (31 KB; head e2e6cf873; base 77d428cd1)
```

It was created with:

```powershell
git -C C:\Beast\beast-engine bundle create C:\Beast\beast-m2.bundle `
  77d428cd108ce44220489bd8539ee296d18db498..beast-m2
git bundle verify C:\Beast\beast-m2.bundle   # -> "is okay"
```

Recreate it after any new Beast commit (the bundle is a snapshot).

## Owner-executable macOS build procedure

The Mac reference checkout lives at `/Volumes/Work/Beast/llama.cpp` (pinned at
`77d428cd1`, read-only). Build the Beast engine in a SEPARATE directory so the
reference is never modified.

### 1. Copy the bundle to the Mac

Transfer `C:\Beast\beast-m2.bundle` to the Mac (e.g. to
`/Volumes/Work/Beast/beast-m2.bundle`) by whatever file transfer the owner
uses. Do NOT disturb oMLX or its model storage.

### 2. Clone the reference into a separate Beast directory (read-only source)

```sh
# clones the pinned reference (77d428cd1) into a NEW directory; the reference
# itself is only read, never modified.
git clone /Volumes/Work/Beast/llama.cpp /Volumes/Work/Beast/beast-engine
cd /Volumes/Work/Beast/beast-engine
```

### 3. Apply the Beast patch history from the bundle

```sh
git fetch /Volumes/Work/Beast/beast-m2.bundle beast-m2:beast-m2
git checkout beast-m2
git log --oneline -3   # expect: e2e6cf873 (M2-1), 9c48d4d1e + c1fb5ee2d (M2-0)
                     #           on top of 77d428cd1 (upstream pin)
```

### 4. Build with the Metal backend (separate build directory)

```sh
cd /Volumes/Work/Beast/beast-engine
cmake -S . -B build-beast-metal \
  -DGGML_METAL=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CCACHE=OFF
cmake --build build-beast-metal --config Release \
  --target llama llama-bench llama-completion llama-fit-params ggml-rpc-server
```

Executables land in `build-beast-metal/bin/` — distinct from any reference
build. `GGML_CCACHE=OFF` matches the Windows deterministic configuration
(ggml's RULE_LAUNCH_COMPILE caching does not engage for these targets; see
BEAST-FORK.md).

### 5. Smoke-check the telemetry (allocation-free, no inference)

```sh
# placement + phase telemetry via the allocation-free estimator (no weights,
# no inference). Writes /tmp/beast-tel.jsonl (+ .rpc.jsonl when --rpc used).
LLAMA_BEAST_TELEMETRY=/tmp/beast-tel.jsonl \
LLAMA_BEAST_TELEMETRY_DETAIL=1 \
./build-beast-metal/bin/llama-fit-params \
  -m /Volumes/Work/Beast/cache/<model>/...-00001-of-00006.gguf \
  -ngl 40 -ncmoe 35 -c 2048 --fit-print on
```

Confirm `/tmp/beast-tel.jsonl` contains `placement` + `phase` records. This
validates the M2-0 core on Metal WITHOUT loading weights or running inference.

### 6. RPC server (only if/when the owner runs the distributed workflow)

The Mac RPC worker for the distributed workflow is the SAME
`ggml-rpc-server` the owner already runs (BEAST-FORK.md / Phase D notes). To
use the Beast M2-1 telemetry on the Mac worker, run the Beast-built
`ggml-rpc-server` from `build-beast-metal/bin/` with
`LLAMA_BEAST_TELEMETRY` set. **Server-side telemetry is client-emitted**: the
M2-1 emitter instruments the RPC CLIENT (the Windows node measuring RPC to the
Mac). The Mac worker's own RPC-telemetry file would be produced only if the
worker process itself acts as an RPC client; for the standard client(Windows)
→ server(Mac) topology, the client-side telemetry on Windows is the measurement
of record. Do not stop oMLX to run any of this.

## What remains PENDING (owner / Mac required)

1. Actual Metal compilation of the Beast fork (Metal compatibility unverified
   from Windows).
2. Metal smoke-check of the telemetry (step 5 above).
3. Any Mac-side RPC worker run with telemetry (owner approval; do not stop
   oMLX).

These require Mac access + owner approval; they are NOT performed by the coding
session.