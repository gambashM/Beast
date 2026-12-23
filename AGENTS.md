# AGENTS.md — rules for agents working in C:\Beast\runtime

These rules bind every AI agent session on this repository. They extend, never
override, the project owner's instructions.

## Repository

- Main repo: `C:\Beast\runtime` (this repo). Documentation + runtime code lives here.
- Reference checkouts live in `references/` and are **gitignored**. Never `git add`
  anything under `references/`, `models/`, or `build*/`.
- Reference repositories are **read-only**:
  - `C:\Beast\llama.cpp` (Windows) and `/Volumes/Work/Beast/llama.cpp` (macOS),
    pinned at `77d428cd108ce44220489bd8539ee296d18db498`.
  - `references/MacSeek` @ `1c9de4501292867330afb1c4035c262143ff983f`.
  - `references/splash` @ `dc47951c3e2b778f3acae00dfd598eaa1be59c1b`.
  Never commit inside them, never rebase/checkout differently, never "clean up".

## Hard prohibitions

1. Never invent an API, source file, function, config flag, or benchmark result.
   Every claim in documentation must cite a real path/function/commit or be marked
   *speculation*.
2. Never report a test/benchmark as passed unless it was actually executed, with
   the command and output recorded.
3. Do not download model weights.
4. Do not install large dependencies (toolchains, SDKs, >100 MB packages) without
   explicit owner approval.
5. Do not modify global system configuration (env vars set machine-wide, services,
   firewall, power plans) without approval.
6. Do not interrupt: oMLX on the Mac (port 8080 / its serving process), the
   in-progress DeepSeek shard download (shard 4+), or unrelated processes. Before
   any heavy benchmark, check nothing else is loading the model or saturating disk.
7. Do not implement inference kernels during M0 (and in general, do not start
   milestone work without explicit approval of the previous milestone's exit).
8. Preserve upstream licenses and attribution (see LICENSES.md). Any copied or
   derived file keeps its copyright header.

## Workflow

- **Progress document**: `PROGRESS.md` is the session-recovery document. Update it
  before ending any session that changed state.
- **Milestone gates**: M0 → M1 → … each requires explicit owner approval. ROADMAP.md
  defines scope; do not drift past the approved milestone.
- **Benchmarks**: numbers go in BENCHMARKS.md only with: date, commit, hardware
  state (what else was running), exact command line, and raw output snippet.
  Different benchmark configurations are never compared directly.
- **Decisions**: architecture decisions get an ADR in `docs/adr/` (numbered,
  immutable once accepted; supersede with a new ADR, never rewrite history).
- **Research notes**: per-repository/per-subsystem findings go in `docs/research/`
  with exact file/function/commit references. RESEARCH.md is the synthesis.
- **Classification**: every researched optimization is labeled in RESEARCH.md as
  one of: *existing & validated*, *existing but untested*, *portable with
  adaptation*, *hardware-specific*, *proposed & experimental*, *unsupported*.

## Style

- C++20, cross-platform (MSVC + Apple clang), CMake. No exceptions without an ADR.
- Correctness before optimization. Every optimization path keeps a slow-but-correct
  fallback (MacSeek's principle, adopted).
- Every new feature ships with an automated test or is explicitly marked manual-only
  with the reason.