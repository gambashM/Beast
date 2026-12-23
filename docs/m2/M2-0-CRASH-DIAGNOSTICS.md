# M2-0 Native Crash Diagnostics Workflow (Windows)

Status: documented workflow + source-inspection checklist + a prepared
owner-approved reproduction experiment. **No root cause is claimed** for the
Phase D `STATUS_STACK_OVERFLOW` (0xC00000FD, signed -1073741571) observed in
the distributed DeepSeek path (attempt 2, run-20261217-220358, after 58.7 s
during apparent initial prompt processing). The same exit code was previously
seen in the distributed Qwen all-layer MoE-cache experiment; sharing an exit
code is **not** evidence of a shared root cause.

Hard rules (owner directive):
- Do NOT blindly increase thread stack sizes.
- Do NOT suppress exceptions.
- Do NOT attribute the crash to Metal, memory exhaustion, recursion, RPC,
  fused-op fallback, or any specific kernel without a stack trace.
- Avoid automatic enormous process-memory dumps (use minidumps; full dumps
  only by explicit owner decision).
- A full-model reproduction requires separate owner approval (large-model
  inference is not authorized by this document).

## 1. Symbol-enabled Beast development build

Build the fork with debug information and frame pointers, separate from the
reference build (see `C:\Beast\beast-engine\BEAST-FORK.md`):

```powershell
cd C:\Beast\beast-engine
cmake -S . -B build-beast-diag -G "Visual Studio 18 2026" -A x64 `
  -T "cuda=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5" `
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_NATIVE=ON `
  -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CUDA_FLAGS="-lineinfo -G"
cmake --build build-beast-diag --config Debug --target llama-completion llama-bench
```

Notes:
- `-lineinfo -G` gives CUDA line information (device code); keep `-G` only
  for the diagnostic build (it disables some optimizations and slows kernels —
  never use it for performance runs).
- Keep PDBs (`.pdb`) next to the exes; they are the symbol source for
  backtraces. Do not strip.

## 2. Faulting thread identification + exception code

When the process crashes, Windows writes the exception code. Collect it:

```powershell
# Exit code of the crashed process (signed -> hex):
#   -1073741571 == 0xC00000FD == STATUS_STACK_OVERFLOW
# The beast-check runner already records this in the envelope:
#   run.returncode (signed) + native_exception.code_hex/name.
```

`beast-check run` classifies the code (see
`crates/beast-check/src/native_exc.rs`) and stores it in the run envelope
without replacing the signed value.

## 3. Stack backtrace collection

Preferred: Windows Error Reporting LocalDumps configured for **mini** dumps
(never full by default), then analyze with cdb/WinDbg.

```powershell
# Mini-dump on crash for a specific exe (HKLM\...\Winnt\Svg=1 is global;
# prefer per-process via Image File Execution Options):
$new = New-Object Microsoft.Win32.RegistryKey
# ... HKLM\SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps\llama-completion.exe
#     DumpType = 1 (mini), DumpFolder = C:\Beast\crashes
```

Analyze with cdb (from the Windows SDK Debuggers):

```
cdb -z C:\Beast\crashes\llama-completion.exe.<pid>.mdmp -c "!analyze -v; k; ~*k; q"
```

- `!analyze -v` → faulting module + exception record + faulting thread.
- `k` → faulting thread stack.
- `~*k` → all threads' stacks (identifies which worker/faulted thread).

If cdb is unavailable, the DebugDiag/VS profiler can open the minidump. Do
NOT generate full dumps automatically; escalate to the owner first.

## 4. Thread stack reserve/commit inspection

`STATUS_STACK_OVERFLOW` means a thread exceeded its committed stack. Inspect
the effective reserve/commit of the faulting thread:

```
# In cdb, on the faulting thread:
!teb            -> CurrentStackBase / StackLimit / StackBase
ln <fault-addr> -> nearest symbol (which function/frame overflowed)
```

Windows default thread stack reserve is 1 MB. ggml/RPC worker threads created
via `std::thread` inherit the default unless explicitly sized. The RPC
dispatcher creates worker threads
(`ggml/src/ggml-rpc/ggml-rpc.cpp`, `std::thread` usage) — a concrete anchor
in the distributed path, but **not a conclusion**.

## 5. Backend + graph execution context

Correlate the crash with engine state using the M2-0 telemetry (when enabled)
and the native log:
- Last phase reached (`prefill` vs `decode` vs `graph_construct_reserve`).
- `resolve_fused_ops` decisions (HC pre/post disables) from the log.
- Device assignment per layer (placement telemetry, when
  `LLAMA_BEAST_TELEMETRY_DETAIL=1`).
- Whether the crash coincides with the first RPC weight transfer or the first
  cross-device graph execution.

## 6. Source-inspection checklist (HYPOTHESES — not conclusions)

Anchors verified to exist in the pinned revision; each is a place to LOOK,
with a stack trace required before any attribution:

1. **RPC dispatcher threads** — `ggml/src/ggml-rpc/ggml-rpc.cpp` spawns
   worker threads; check their stack usage and any recursive message handling.
2. **Graph construction / fused-op resolution** — `src/llama-context.cpp`
   (`resolve_fused_ops`, `sched_reserve`, graph build). Deep recursion in
   graph traversal or fused-op combination could overflow a worker stack.
3. **DeepSeek-V4.1 arch graph** — `src/models/deepseek41.cpp` graph build
   (the model in question); check for deep recursion in HC/engram/MoE graph
   construction.
4. **CUDA kernel launch depth** — device-side stack overflow is a different
   mechanism; the minidump's faulting module distinguishes host vs device.

Do NOT increase stack sizes or add recursion guards until a backtrace names
the overflowing function.

## 7. Prepared reproduction experiment (REQUIRES OWNER APPROVAL)

If a full-model reproduction is required (it likely is, since the crash
occurred during real prompt processing):

1. Owner approves a single monitored distributed run with the diagnostic
   build (section 1) + LocalDumps mini-dumps (section 3) + telemetry enabled
   (`LLAMA_BEAST_TELEMETRY`, `LLAMA_BEAST_TELEMETRY_DETAIL=1`).
2. The run uses the existing fail-closed wrapper
   (`scripts/m1b-phase-d/run-distributed.ps1`) so the owned PID tree is
   tracked and the monitor aborts on resource thresholds.
3. On crash: collect the minidump + backtrace + telemetry JSONL; analyze per
   sections 3-5; record findings in the Phase D notes.
4. No stack-size changes, no exception suppression, no full dumps without
   explicit owner decision.

This experiment is NOT executed by the coding session; it awaits owner
approval because it is large-model inference.