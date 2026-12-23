# ADR-0005: G1v2 parity gate — kernel-strict correctness + chaos-tolerant end-to-end

- Status: **Accepted** (owner direction, 2026-12-22, at N3-1 kickoff; formal owner acceptance at
  N3-1 closeout review)
- Supersedes: **ADR-0004's numeric gate criteria** (max score delta ≤ 4.0 / top-k overlap ≥ 0.6 /
  window cosine ≥ 0.97 as the *end-to-end pass-fail*) — those are demoted to reported/informational.
  ADR-0004's **chaos-envelope rationale and oracle-as-reference principle are retained and
  strengthened**. ADR-0001/0002/0003 unchanged (the oracle-gating principle is inherited).
- Date: 2026-12-22
- Deciders: implementation engineer (author), owner (directed + approver)

## Context

ADR-0004 replaced N1's hard numeric gate with the **G1 chaos envelope** because the frozen oracle is
itself numerically unstable (it moves 1.2-1.3 nats across its own thread/CUDA configs) and its
top-k window carries near-ties (boundary gaps 1.7e-5..0.13; 176 near-tie router top-6 flips at nt=8).
The envelope (delta ≤ 4.0 / overlap ≥ 0.6 / cosine ≥ 0.97) was calibrated for N1's **scalar
reference**, which happens to share the oracle's reduction order closely enough to land at overlap
0.65 / delta 3.18 / cosine 0.993.

**N2-2 proved the overlap ≥ 0.6 criterion is a near-tie roulette that blocks every fast path.** The
sm_75 dp4a dense kernels were numerically excellent — G-1a parity vs the spec-exact scalar
`quant/matmul.rs` to max_rel ~1e-7, cosine 1.0, Q6_K at **342 GB/s** — yet FAILED G1 end-to-end
(overlap **0.55-0.60**, delta **4.13**) purely from f32-accumulation reordering decorrelating the
logits from a *single* oracle sample by an amount the near-tie window amplifies into a top-k flip.
The only way to pass was a **bit-exact scalar-fold-chain rewrite** that collapsed dense effective
bandwidth 342 → **~8.5 GB/s** (35× above the ~19.6 ms/tok floor) and made the 16.45 tok/s hybrid
ceiling unachievable. A follow-up probe confirmed the mechanism precisely: with the activation
quantizer's FMA-contraction bug fixed, **pure f32-fold reordering alone still broke G1** (delta
4.099 / overlap 0.60) — i.e. the failure was the gate's sensitivity, not a kernel defect.

**The conflation:** G1 used ONE end-to-end gate for two distinct questions —
(a) *is the kernel numerically correct against the spec-exact scalar reference?* and
(b) *does engine output stay inside the oracle's chaos cloud?* A kernel can be perfect on (a) and
still flip one near-tie on (b) through no fault of its own. No implementation that does not
bit-mimic the oracle's AVX512/gather/thread dispatch (ADR-0004 §4) can guarantee (b) on a single
prompt — which would abandon the dedicated-engine design goal (ADR-0003).

## Decision

Replace G1 with **G1v2**, which splits the gate into a strict per-kernel correctness gate and a
chaos-tolerant end-to-end gate. G1v2 is the acceptance gate for **all vectorized / GPU / tensor-core
/ Metal paths**. `--bit-exact` (bit-identical-to-scalar kernels) is retained as a **debug/bisection
mode**, never a shipping requirement.

### 1. Kernel-level gate (STRICT — correctness proof, vs the spec-exact scalar reference)
Every fast kernel (CPU AVX-512, CUDA sm_75, FP16-TC, Metal) must match `quant/matmul.rs` (the
G1-validated scalar oracle port) to:
- **max relative error ≤ 1e-5** (cancellation-aware per row),
- **cosine ≥ 0.999999**,
- **zero NaN/Inf**,
- using **exact non-FMA `nearest_int` activation quantization** — `__fadd_rn(__fmul_rn(iscale, x),
  magic)`, never a contracted FMA (a 1-ulp `qs` flip on real activations is a true deviation, not
  reorder noise).

Enforced hermetically in per-format kernel tests against `matmul.rs` (no model, no oracle). This is
the automated replacement for the "spec-exactness recompute ladder" as the per-kernel correctness
proof.

### 2. End-to-end gate (CHAOS-TOLERANT — vs the frozen oracle, `replay1 nt=8`)
Against the frozen `beast-m5` oracle on the cached `nt=8` reference:
- **window cosine ≥ 0.985** over shared top-k ids (raised from ADR-0004's 0.97 — the cloud is tight
  enough that 0.985 still excludes a genuine defect while admitting reorder decorrelation),
- **zero NaN/Inf** (correctness invariant, always),
- **low KL-divergence / bounded logit drift** — within the documented chaos envelope; **NO hard fail
  on a single near-tie top-k boundary flip** (the ADR-0004 overlap ≥ 0.6 / delta ≤ 4.0 hard-fail is
  RETIRED to reported/informational, exactly as ADR-0004 retired EOS-rank/greedy-exact),
- **PLUS coherent, non-degenerating `replay2 --gen 8`** output (human-verified, topically on-prompt —
  the ADR-0004 coherence criterion, retained).

### 3. `--bit-exact` (debug/bisection mode)
Bit-identical-to-scalar kernels remain selectable behind a debug flag for regression bisection (the
N2-2 path that produced the bit-exact SHA anchor). Not a shipping gate.

## Rationale

Kernel-level strictness (vs `matmul.rs`) *proves* numerical correctness without forcing bit-mimicry
of the oracle's chaotic reduction order. End-to-end chaos tolerance (cosine + KL/drift + coherence)
*accepts* that any non-bit-exact implementation decorrelates from a single oracle sample by the
documented chaos floor (ADR-0004 §2-3). This unblocks the fast paths the roadmap depends on — CUDA
sm_75 (342 GB/s dense), FP16-TC streamed prefill (31.5 TFLOPS), Zen 4 AVX-512 VNNI routed experts,
Mac Metal — none of which can bit-mimic the oracle's dispatch (ADR-0004 §4).

## Implementation

- **`beast-check oracle`** (`ParityCriteria` / `run_gate`): end-to-end `cosine_min` → **0.985**; add
  a **KL-divergence / bounded-logit-drift** metric (reported + gated as a cloud check, not a
  per-id top-k flip); demote `topk_overlap_min` / `score_delta_max` to **informational** (computed +
  reported, never pass-fail). Add a `--bit-exact` mode flag. `telemetry.rs` `DiagTolerances` remains
  the raw-number source.
- **Kernel tests** (per dense/expert format, hermetic vs `matmul.rs`): enforce max_rel ≤ 1e-5,
  cosine ≥ 0.999999, zero NaN/Inf. The N2-2 `n22_cuda_kernels` tolerance test is tightened to these.
- The fast sm_75 dp4a+bsums pack (Q6_K 342 / Q8_0 307 / Q5_K 277 / BF16 380 / F32 410 GB/s, 0-byte
  spill) + the non-FMA `nearest_int` fix becomes the **default GPU path** under G1v2 (N3-1 Step 2);
  the bit-exact scalar pack stays behind the debug flag.

## Consequences

- Fast vectorized/GPU/TC/Metal kernels are acceptable shipping paths iff they pass the kernel-level
  gate AND the chaos-tolerant end-to-end gate. The N2-2 bit-exact collapse (342 → 8.5 GB/s) is
  reversible.
- ADR-0004's chaos-envelope principle is retained + strengthened: the oracle stays the reference;
  tolerances acknowledge its chaos rather than pretending a single sample is a fixed point.
- **Risk accepted:** a kernel passing max_rel ≤ 1e-5 vs `matmul.rs` but drifting end-to-end beyond
  cosine 0.985 / the KL bound would be caught by the end-to-end gate; a genuine defect producing
  *less* than cosine-0.985 drift would pass (mitigation: the kernel-level strictness + the
  dump-anchored per-layer recompute ladder remain the authoritative correctness proof — the
  end-to-end gate is a sanity cloud, not the proof, exactly as in ADR-0004).
- N3 carries this gate: AVX-512 VNNI routed experts + any Metal path are gated on G1v2, not on
  bit-parity with a single oracle sample.
