# Milestone M1A-R — Rust-first migration (persisted authorization)

> Recorded BEFORE implementation, per D-002. Source: owner's
> "Rust-First Architecture Amendment" message (received 2026-12-17), accepted
> baseline commit `24ae4b16dbd79049b613522f75d7bd52c2111e7e`.

## Mandate

Rust becomes the primary production systems language for new Beast
infrastructure (coordinator, distributed worker management, networking/
transport, resource scheduling, memory-budget enforcement, model management,
API serving, telemetry, benchmark orchestration, platform-independent storage
management). Native C/C++ and hardware-specific languages are retained for
llama.cpp/GGML, model implementations, quantized CPU kernels, CUDA kernels,
Metal kernels, and backend-specific memory/execution primitives. **No rewrite
of working inference kernels for language consistency.**

## This milestone (M1A-R) scope

1. M1A final corrections already accepted at 24ae4b1 (prerequisite — done).
2. Inspect Rust toolchain installation status.
3. ADR-0002: Rust-first architecture (incl. C ABI vs CXX evaluation).
4. Cargo workspace design, minimal initial crate structure (no empty future
   crates).
5. Migrate beast-check Python → Rust.
6. Python implementation preserved as temporary correctness reference.
7. Compatibility: existing benchmark configurations, manifests, result
   schemas.
8. Port ALL 77 test scenarios (59 original + 18 from the correction pass).
9. Functional parity Python vs Rust on identical fixtures.
10. Standalone Windows beast-check executable (debug + release), built and
    verified.
11. Verify mmap vs direct-I/O flags against pinned llama.cpp source; previous
    validated experiments used LLAMA_MOE_CACHE_DIRECT_IO=0/1 with --load-mode
    mmap retained.
12. Distinguish synthetic llama-bench workloads from real coding prompts.
13. Prepare 4K/16K/32K/64K/128K benchmark profiles WITHOUT executing them.
14. cargo fmt + clippy + test; document every unsafe block (target: zero).
15. Update ADR-0002 and ROADMAP; classify macOS compatibility accurately.

## Suggested libraries (license-verified in ADR-0002 before use)

clap, serde, serde_json, tokio (only if async justified), tracing, anyhow,
thiserror. Minimum necessary dependencies.

## Constraints

- Production runtime must not require Python. Python permitted for optional
  research/experimentation only.
- Prefer safe Rust; unsafe narrowly scoped, justified, documented.
- Explicit memory ownership and thread-safety contracts.
- No unnecessary serialization/copying into inference-critical paths.
- Reference repos unchanged; oMLX and DeepSeek download undisturbed.
- No toolchain installation without owner approval.
- No new inference kernels. No Rust-is-faster claims without benchmark
  evidence. Do not begin M1B.

## Acceptance gate

- ADR-0002 documents the Rust architecture.
- Cargo workspace established; Rust beast-check builds on Windows
  (debug + release).
- Existing functionality preserved; all migrated tests pass.
- Python/Rust fixture parity demonstrated.
- Standalone executable verified.
- macOS compatibility accurately classified.
- Reference repositories unchanged; git working tree clean.

## Status log

- 2026-12-17: toolchain inspected — cargo/rustc/rustup ABSENT on this node;
  no ~/.cargo; nothing in Program Files. Installation requires owner approval
  (constraint). All non-blocked deliverables (this file, ADR-0002, flag
  verification + config corrections, length profiles, workspace design)
  prepared; build/test/parity/executable pending toolchain approval.
- 2026-12-17: owner approved winget Rustup install. rustup 1.29.3 installed;
  stable-x86_64-pc-windows-msvc (rustc 1.100.1) set default after one
  interrupted-install repair (uninstall + reinstall).
- 2026-12-17: workspace + crate implemented; 83 tests pass; fmt/clippy clean;
  debug + release exes built; parity harness 8/8; matrix dry-run identical
  across Python and Rust (01–06 gate PASS, 07–08 gate INCOMPLETE, 09
  engine-unavailable + diagnostics). ADR-0002 r2 recorded. Awaiting owner
  acceptance report review.
- 2026-12-17 (acceptance corrections): conditionally accepted at 8366fe9.
  Corrections completed: (1) graceful cancellation with tree-kill + envelope +
  preserved logs (ctrlc + taskkill//T/ Unix process groups; Job Objects
  evaluated and rejected, ADR-0002 r3); (2) custom SHA-256 replaced by sha2
  crate (streaming, bounded memory; no full checksums of real models run);
  (3) test reconciliation with exact per-target counts (88 = 78 lib + 10 e2e;
  77 Python scenarios via 76 Rust tests + 12 additions); (4) quality gates:
  fmt --check, clippy -D warnings, test --locked, build --release --locked,
  parity 8/8; (5) M1B run guide rewritten for the Rust release executable with
  Windows-only / Mac / distributed / DeepSeek / Strata sections; Mac remains
  unverified until executed on the Mac. Python retained as optional reference.