# ADR-0002: Rust-first architecture for new Beast infrastructure

- Status: **Proposed** (owner amendment received 2026-12-17; awaits owner
  approval together with M1A-R completion)
- Supersedes: nothing. Does NOT change ADR-0001 (llama.cpp inference
  foundation) — the owner amendment explicitly preserves it.
- Date: 2026-12-17

## Context

The owner wants Rust as the primary production systems language for new Beast
infrastructure while keeping llama.cpp/GGML and hardware kernels in C/C++.
ADR-0001's foundation (extend pinned llama.cpp) is unaffected: the inference
engine stays C/C++; everything Beast builds *around* it moves to Rust.
beast-check (Python, 77 tests) is the first migration candidate and the
correctness reference for the port.

Toolchain status (inspected 2026-12-17): cargo/rustc/rustup are **not
installed** on the Windows node. Installing them requires owner approval
(project rule). This ADR and the workspace design proceed; build/test/parity
execution is gated on that approval.

## Decision

1. **Language layering.**
   - Rust (new): coordinator, distributed worker management, networking and
     transport, resource scheduling, memory-budget enforcement, model
     management, API serving, telemetry, benchmark orchestration,
     platform-independent storage management.
   - C/C++ (retained): llama.cpp, GGML, model implementations, quantized CPU
     kernels, CUDA kernels, Metal kernels, backend memory/execution
     primitives. **No kernel rewrites for language consistency.**
2. **Native integration: C ABI first, CXX only if forced.**
   - llama.cpp's public API (`include/llama.h`) is a stable C API
     (`extern "C"`); a hand-written `extern "C"` binding of a narrow subset
     (model load, decode, sampling, KV management) is the lowest-risk path:
     no C++ ABI exposure, no build-system bridge, ownership expressed as
     raw pointers with documented lifetimes.
   - The `cxx` crate is **rejected for now**: it targets C++-only APIs and
     adds a C++ toolchain bridge we do not need while the C API suffices.
     Revisit only if a required API is C++-only (e.g. custom ggml backend
     registration) — that would be an ADR amendment.
   - **Copy policy:** FFI boundaries pass buffers by pointer with explicit
     ownership/lifetime contracts; tensors are never cloned across the
     boundary; no serialization in inference-critical paths. Where in-process
     embedding is not justified, prefer process-level orchestration (HTTP /
     subprocess), which has zero FFI surface — this is beast-check's current
     model and stays the default for the coordinator's first iterations.
3. **Cargo workspace: one crate now.** `crates/beast-check` (lib + bin) in a
   workspace rooted at `crates/` (or repo root — chosen: repo-root
   `Cargo.toml` workspace with `crates/beast-check`). **No empty crates for
   future subsystems** (coordinator, transport, etc.) until a subsystem's
   first real code lands; each then gets its own crate + ADR-worthy design.
4. **Dependencies (minimum necessary), licenses verified:**

   | Crate | Version policy | License (verified via `cargo metadata`, 2026-12-17) | Used for |
   |---|---|---|---|
   | clap (+ clap_builder/clap_derive/clap_lex/anstyle*/…) | 4.x | MIT OR Apache-2.0 | CLI parsing (subcommands, flags) |
   | serde + serde_derive (+ serde_core) | 1.x | MIT OR Apache-2.0 | config/manifest/envelope serialization |
   | serde_json (+ itoa/memchr/ryu) | 1.x | MIT OR Apache-2.0 (memchr: Unlicense OR MIT) | JSON I/O (envelopes, configs, llama-bench output) |
   | thiserror (+ thiserror-impl) | 1.x | MIT OR Apache-2.0 | library error types |
   | anyhow | — | MIT OR Apache-2.0 | **REMOVED in M1A-R**: error context achieved with thiserror + `anyhow`-free `Result`s; keeping an unused dep violates the minimum-dependency rule. Revisit only if application-level context chaining proves necessary. |
   | tokio | — | MIT OR Apache-2.0 | **DEFERRED**: not justified yet — orchestration is request/response and file I/O; no concurrent streams today. Add when the coordinator's async transport work begins, with its own ADR. |
   | tracing | — | MIT OR Apache-2.0 | **DEFERRED**: same reason; std eprintln + JSON logs suffice for M1A-R. |

   Transitive deps verified compatible: strsim/zmij (MIT), unicode-ident
   ((MIT OR Apache-2.0) AND Unicode-3.0), utf8parse (Apache-2.0 OR MIT),
   windows-sys/windows-link (MIT OR Apache-2.0), proc-macro2/quote/syn/heck
   (MIT OR Apache-2.0). No unsafe FFI crates, no sysinfo/ctypes-style platform
   shims in M1A-R (inventory uses documented OS commands; unavailable fields
   are marked, as in Python). SHA-256 is implemented in-crate (safe Rust,
   NIST-vector tested) to avoid a hash dependency.
5. **Safety policy:** safe Rust only in M1A-R; target **zero `unsafe` blocks**.
   Any future unsafe (FFI shims) requires: narrow scope, a justification
   comment, and an entry in this ADR's revision history. Thread-safety and
   ownership contracts documented per crate.
6. **Python's role:** beast-check Python stays in-tree as the temporary
   correctness reference until Rust functional parity is demonstrated on
   identical fixtures (parity harness compares normalized JSON outputs). After
   parity is accepted, Python beast-check is demoted to research use or
   removed by a separate decision — not silently deleted.

## Alternatives considered

- **Status quo (Python everywhere):** rejected by owner mandate; also Python
  is disallowed as a production runtime dependency.
- **C++ for new infrastructure:** rejected — owner mandate; also weak
  package/CLI ergonomics for orchestration tooling.
- **cxx crate now:** rejected (§2) — no C++-only API need yet.
- **Bindgen-generated llama.h bindings now:** rejected for M1A-R — beast-check
  needs no in-process llama.cpp; the coordinator's first iterations use
  process/HTTP orchestration. Revisit with measurements.
- **tokio/tracing now:** rejected — unjustified dependencies violate the
  minimum-dependency rule; deferred with triggers documented.

## macOS compatibility classification (accurate, per acceptance gate)

| beast-check component | Windows | macOS |
|---|---|---|
| CLI, config/manifest validation, parsers, envelopes, compare, model gate, owner gate | full | full (pure Rust + std) |
| Subprocess orchestration (runner, timeouts, cancellation) | full | full (std::process) |
| Hardware inventory | full (CIM via powershell, nvidia-smi) | **degraded**: sysctl-based fields; everything else marked `unavailable` (same contract as Python) |
| Reference-binary discovery | full (pinned build dir, PATH) | PATH + common dirs; pinned-dir constant is Windows-specific |
| Strata install discovery | full (%LOCALAPPDATA% paths) | **unavailable on mac** (installation layout differs; reported as unavailable, never guessed) |
| RAM-free / disk-free checks | full (CIM) | full (std::fs + sysctl/statvfs equivalent via `statvfs`-style call or marked unavailable if not portable) |
| oMLX/Mac probes | TCP probe (tri-state) | same |

Compile targets: `x86_64-pc-windows-msvc` (verified in M1A-R),
`aarch64-apple-darwin` / `x86_64-apple-darwin` (source-level compatible;
**untested** until a Mac build is run — classified as such, not claimed).

## Consequences

**Positive:** one production language for orchestration; strong typing for
budget/ownership contracts; single static executable (no Python runtime);
crates ecosystem for future transport/telemetry work.
**Negative/accepted:** Rust toolchain must be installed (owner approval);
build times vs Python scripts; the parity window temporarily doubles the
beast-check surface (Python kept as reference by design).
**Risks:** untested Mac builds (classified, not claimed); dependency drift
(minimum set, lockfile committed); parity divergence if Python changes during
the window (rule: Python frozen after parity harness lands).

## Revision history

- r1 (2026-12-17): initial proposal. Toolchain absent; build/parity pending
  owner approval. Zero unsafe blocks planned.
- r2 (2026-12-17, M1A-R execution): owner approved winget Rustup install;
  toolchain stable-x86_64-pc-windows-msvc (rustc 1.100.1) installed and used.
  anyhow REMOVED (unused). Cancellation limitation documented (see below).
  Safety audit: the crate contains **zero `unsafe` blocks** (`cargo clippy
  -- -D unsafe_code` clean by construction; verified by grep + clippy).
  Parity demonstrated 8/8 via tools/beast-check/parity_harness.py; test
  mapping in docs/research/parity-m1a-r.md.

## Documented limitations (r2)

1. ~~**Ctrl+C cancellation**~~ — RESOLVED in r3 (see below).
2. **macOS builds**: source-level cross-platform, but not compiled on macOS
   yet; classified "untested" until a Mac build runs (acceptance gate item).

## Revision r3 (2026-12-17, M1A-R acceptance corrections)

### Cancellation (acceptance item 1)

- **Signal handling**: the maintained `ctrlc` crate (3.5.4, MIT OR Apache-2.0)
  installs the Ctrl+C / SIGINT handler once per process; the handler requests a
  global `CancelToken` (atomic bool). Chosen over hand-rolled
  SetConsoleCtrlHandler/sigaction FFI because it is a maintained safe
  abstraction on both platforms — the crate keeps **zero unsafe in our code**.
- **Process-tree termination**:
  - Windows: `taskkill /PID <child> /T /F` — targets exactly the child PID and
    its descendant tree; unrelated processes are never touched (verified by a
    regression test that queries CIM for the descendant afterwards).
  - Unix: child spawned with `process_group(0)`; cancellation sends SIGTERM to
    the group, then SIGKILL after a bounded grace.
  - **Windows Job Objects evaluated and rejected**: `std::process::Child`
    exposes no safe raw handle, so `AssignProcessToJobObject` would require an
    unsafe `CreateProcessW` path (plus `SetInformationJobObject` for
    KILL_ON_JOB_CLOSE) for marginal benefit over `taskkill /T`. Residual gap:
    if our process crashes hard, the child tree survives (documented
    limitation). If the coordinator later needs crash-orphan protection, the
    Job-Object path is the upgrade, with its unsafe boundary documented there.
- **Envelope**: cancellation records `cancelled: true`,
  `exit_reason: "cancelled"`, status `cancelled`; captured stdout/stderr files
  are preserved (child-owned inherited handles; we never truncate).
- **Timeouts** now share the same kill path (previously taskkill-only inline).
- **Verification**: `runner::tests::cancellation_terminates_records_and_preserves_logs`
  and `runner::tests::cancellation_kills_descendant_tree` (harmless fake
  subprocesses: TEST-NET ping, no real traffic), plus the existing timeout test.

### SHA-256 (acceptance item 2)

The custom in-crate SHA-256 was **replaced by the `sha2` crate** (0.10.9,
MIT OR Apache-2.0; deps digest/cfg-if/block-buffer/crypto-common/inout/
generic-array/typenum/cpufeatures — all MIT OR Apache-2.0, verified via
`cargo metadata`). Streaming file checksums keep bounded memory (4 MiB chunks)
so a 135 GB shard can be checksummed without loading it; **no full checksums
of real models were run in this correction pass** (per instruction). NIST
vectors retained as regression tests.

### Dependencies after r3

clap, serde, serde_json, thiserror, ctrlc, sha2 (+ transitives, all
MIT/Apache-2.0-family). `Cargo.lock` committed. tokio/tracing remain deferred.