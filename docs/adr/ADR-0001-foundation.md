# ADR-0001: Foundation — extend the pinned llama.cpp; do not rewrite, do not black-box-combine

- Status: **Proposed** (awaiting owner approval; supersedes nothing)
- Date: 2026-12-17
- Deciders: implementation engineer (author), lead architect (reviewer), owner (approver)

## Context

Beast must serve DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS (~280 GB, see HARDWARE.md §3)
across a Windows node (7800X3D, 64 GB DDR5, RTX 2070 8 GB, SN850X NVMe) and a Mac
node (M4 Pro, 48 GB unified, external NVMe) on 1 Gbps Ethernet, targeting 500+ PP
and 20–30+ TG with 128K+ context (research targets).

Inspected foundations (RESEARCH.md, docs/research/*):

1. **llama.cpp @77d428cd (MIT)** — already contains: `deepseek41` arch + Engram
   tensors + lazy engram reads; `llama_moe_cache` with CRF-classed LRU eviction and
   a validated direct-I/O expert ring (Windows F_NOCACHE → pinned slots → upload);
   DSpark/DFlash/DFlash2/n-gram speculative decoding; multi-slot continuous
   batching, prefix caching, resumable SSE, tool calling; CUDA+Metal IQ2_XXS
   kernels; auto-fit memory-aware partitioning; ggml-rpc distributed backend.
   Validated in our environment with Qwen4-35B-A3B (BENCHMARKS.md §2).
   Known gaps: workers cannot load models locally (client streams all tensors);
   RPC exposes no pinned/remote direct staging (`host_buffer=false`); no
   expert-granular SSD streaming for GPU-resident experts; DeepSeek never loaded
   successfully here.
2. **MacSeek @1c9de450 (MIT)** — best-in-class *designs* for exactly our model on
   exactly our problem shape (expert arena, GU-first I/O, eviction, prediction,
   zero-weight spec drafter). But: macOS/Metal-only, M5-tuned (tensor API absent on
   our M4 Pro), single-process, no distributed story, and it deliberately shares no
   code with ggml.
3. **Splash @dc47951c (Apache-2.0)** — best memory-governance and expert-chunk
   streaming designs, strong test infrastructure. But: Apple silicon only, **no
   DeepSeek target family at all**, DFlash2 drafts incompatible with everything
   else inspected.

## Decision

**Extend the pinned llama.cpp as Beast's execution foundation.** Concretely:

1. Track llama.cpp `77d428cd108ce44220489bd8539ee296d18db498` as the base
   (vendored or submodule — decided in M1 planning; either way the pinned commit,
   the local `C:\Beast\llama.cpp` checkout, and any Beast fork remain separate
   artifacts; the reference checkout stays untouched).
2. Beast-specific work is layered on top, in order of increasing risk:
   - **Configuration first (M1):** prove how far `--rpc` layer split + `--n-cpu-moe`
     + `--moe-cache-mib` + direct-I/O + `TENSOR_READ_LAZY` + `-fit` already get on
     DeepSeek-V4.1-Flash once shards complete. Measure before writing code.
   - **Targeted upstream-style patches (M2+):** worker-local model loading;
     expert-granular SSD streaming for GPU-resident experts; remote pinned staging
     (or a Beast-native transport replacing generic RPC for the expert path).
3. Adopt MacSeek/Splash *designs* (arena layout, GU-first I/O, eviction policies,
   memory ledger, oracle gating) as specifications for Beast modules, reimplemented
   against ggml/CUDA/Metal backends. No code copied from either without license
   headers (LICENSES.md §5).
4. Keep a llama.cpp-oracle correctness gate: logits/KL comparison against the
   reference build on Qwen4 and (once loadable) DeepSeek.

## Alternatives considered

### A. Full from-scratch runtime (MacSeek-style, cross-platform)
Rejected. MacSeek's authors — with the same model and a cleaner sheet of paper —
chose specialization over reuse and still needed years-of-effect tuning to reach
499 PP on M5 hardware. A cross-platform rewrite would have to reinvent GGUF
loading, six quant families' kernels for CUDA+Metal+AVX, sparse-attention KV
machinery, speculative decoding, and a serving stack — while Beast's differentiation
is *heterogeneous 2-node out-of-core scheduling*, not kernels. Cost/benefit is
decisively against it. (Also aligned with the mission's "do not assume a complete
rewrite is necessary.")

### B. Splash as foundation
Rejected. No DeepSeek target family (verified: zero `deepseek` references in
`runtime/model/`); Apple-silicon-only excludes the Windows node entirely — the
mission forbids reducing Windows to a proxy, and Splash cannot use it at all.
Apache-2.0 + ggml-derived kernel notices are manageable, but the platform gap is
disqualifying. Retained as a design library.

### C. MacSeek as foundation
Rejected as foundation, retained as design source. Single-model, single-Mac,
Metal-4/M5-tuned, no distributed execution, no Windows path. Its execution model
(hand-encoded command buffers, MTLBuffer arenas) is incompatible with ggml's
backend abstraction; "combining MacSeek and Splash as black boxes" is impossible
(different weight layouts, schedulers, KV systems, draft formats — see
docs/research/splash.md §7 and macseek.md §8).

### D. llama.cpp unmodified + external orchestration only
Rejected as end-state. The generic RPC limitations (no worker-local loading, no
remote pinned staging, no GPU-resident expert streaming) are architectural, not
configurable; without patching, the Windows node cannot be an active expert/compute
resource for DeepSeek, violating mission §5. But M1 starts here anyway: measure the
unmodified ceiling first so later patches are justified by data.

## Consequences

**Positive**
- Months of kernel/arch work already done and MIT-licensed; our prior validated
  results (hybrid cache, direct SSD I/O, distributed Qwen) carry over directly.
- Both machines stay first-class: CUDA node and Metal node run the same codebase.
- Upstream bug fixes and new arch support flow in by rebasing the pin.

**Negative / accepted costs**
- We inherit llama.cpp's architecture (graph scheduler, backend model) including
  its friction points (e.g., MoE cache is host-expert-centric; RPC is
  client-centric).
- Fork/upstream divergence management becomes a standing obligation.
- Performance ceiling on MacSeek-specific tricks (0-ULP verify, Metal tensor API)
  may remain below a specialized engine; accepted — correctness and both-node
  utilization come first.

**Risks**
- DeepSeek-V4.1-Flash may not load at all even configured optimally (unknown
  failure mode — RESEARCH.md §6.1). Mitigation: M1's first experiment isolates
  this before any Beast code exists.
- Upstream churn in the speculative-decode and MoE-cache areas (very active per
  git log) could conflict with Beast patches. Mitigation: pin hard, cherry-pick
  deliberately.