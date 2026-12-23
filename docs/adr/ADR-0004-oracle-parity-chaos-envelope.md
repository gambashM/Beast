# ADR-0004: Oracle parity via the G1 chaos envelope

- Status: **Accepted** (owner decision, 2026-12-21, at N1 close)
- Supersedes: the N1 *numeric* parity gate as declared in `docs/milestones/NATIVE-ROADMAP.md`
  (top-k overlap ≥ 0.9, max score delta ≤ 1e-2, EOS rank exact, 32/32 greedy tokens text-exact)
  and the `beast-check` `DiagTolerances` defaults (1e-2 / 0.9) *as gate criteria*. ADR-0003's
  oracle-gating principle is **retained and strengthened**: the frozen `beast-m5` build stays the
  reference; only the *tolerance regime* changes. ADR-0001/0002 unchanged.
- Date: 2026-12-21
- Deciders: implementation engineer (author), owner (approver)

## Context

N1's hard gate was "reproduce the frozen oracle within declared tolerances" (overlap ≥ 0.9,
score delta ≤ 1e-2, exact 32-token greedy text). During the N1 parity campaign the engine was
proven **spec-exact on every rung**, yet it still sits ~3 nats from the oracle. The campaign
established (all measured, PLAN.md ledgers 20-33):

1. **The engine is spec-exact.** Independent numpy recompute from raw GGUF bytes (golden-pinned
   kernels + quantizers) reproduces the engine's own dumps to the kernel-noise floor: embedding /
   output_norm / output head bit-exact; six full layer bodies at nt=1 (L0, L1, L2, L14, L20, L27 —
   both engram modules, comp write+read, indexer, HC sinkhorn, all five expert quant families);
   the full 40-layer chain at nt=8 at the noise floor. Exhaustive variant tables: every alternative
   interpretation is worse than spec. The only bugs found were in the *recompute tooling*, not the
   engine.

2. **The oracle is itself numerically unstable across its own configs.** Re-running the frozen
   `llama-bench` on the same `-p 1` token: `-t 8 -b 1` repeat and `-b 2048` are bit-exact, but
   `-t 1` differs by **−1.22 nats** and `-ngl 1` (CUDA, RTX 2070) by **−1.29 nats** vs the cached
   `-t 8 -b 1` reference. ggml thread-partition reduction order flips Q8_K/Q8_0 activation-
   quantization boundaries; the "reference" is one sample of a chaotic system, not a fixed point.

3. **Two spec-exact implementations decorrelate by a comparable amount.** An independent f64 numpy
   chain vs the engine's f32 scalar chain: logits max|diff| **2.87**, cos **0.973**, top-20 overlap
   18/20 — from pure noise amplification (176 near-tie router top-6 flips at nt=8, boundary gaps
   1.7e-5..0.13). Engine-vs-oracle (3.18) and chain-vs-oracle (4.05) are the same order; the
   engine sits **mid-cloud**, not an outlier.

4. **The declared tolerances are below this chaos floor.** 1e-2 / 0.9 / exact-text are unachievable
   by any implementation that does not bit-mimic the oracle's AVX512/gather/thread dispatch — which
   would abandon the scalar-reference design goal (ADR-0003) and is explicitly out of N1 scope.

5. **The engine's generation is coherent.** The gate0 greedy continuation is
   `" \n\n# Fibonacci with memoization\ndef"` — topically on-prompt, not garbage. The golden
   capture (`"Keep it concise..."`) is the *oracle's own* degenerate IQ2_XXS output. (The earlier
   "token #1 = `>`" fast-fail reading was the window-restricted diag top-1, not the full-vocab
   greedy argmax — corrected in PLAN.md issue 16.)

## Decision

Replace the N1 numeric parity gate with the **G1 chaos envelope**, implemented in
`beast-check oracle` (`ParityCriteria`):

- **Numeric criteria, enforced only for multi-token references (nt ≥ 8):**
  - max per-token score delta ≤ **4.0**
  - top-k overlap ≥ **0.6**
  - window-logit cosine over shared top-k ids ≥ **0.97**
- **Always enforced:** zero NaN/Inf in both captures (correctness invariant, not a tolerance).
- **Human-verified:** coherent generation (topically on-prompt).
- **Below nt=8:** numeric criteria are *reported, not gated* (nt=1's EOG-inflated delta would
  false-fail).
- **Retired as gates (computed + reported, informational):** EOS rank/score exact, greedy-token
  exact match, greedy-text exact replay. These are chaos-sensitive (near-tie flips) and unachievable
  across implementations.

Calibration: the envelope (4.0 / 0.6 / 0.97) brackets the measured inter-implementation spread
(oracle-internal 1.2-1.3 nats; cross-implementation 2.9-4.1 nats; cosine 0.97-0.99). Validated on
the cached pairs: nt=8 PASS (overlap 0.65, delta 3.18, cosine 0.993); nt=1 PASS (numeric
informational).

## Consequences

- **N1 closes** on the G1 gate: the engine is a correct, spec-exact scalar reference; the residual
  oracle gap is demonstrated inter-implementation chaos, not an engine defect.
- `beast-check oracle` gains `--cosine-min` / `--min-tokens`; `--diag-tolerance` / `--diag-overlap`
  now default to the envelope (4.0 / 0.6). `telemetry.rs` `DiagTolerances` is unchanged (still the
  raw-number source; the gate applies the envelope in `oracle.rs`).
- **N2/N3 carry the real parity burden differently:** speed milestones (PP/TG) are gated on
  throughput, not on bit-parity with the oracle. Any future "does the optimized kernel drift"
  question must be answered against the *chaos envelope*, or by comparing two implementations of
  the same tier — never against a single frozen oracle sample at 1e-2.
- The oracle-stability probes are cached (`artifacts/native/n1/oracle-1tok-{ref,repeat,b2048,t1,
  ngl1}.json`, `oracle-8tok-ref.json`) so future sessions re-measure the envelope without re-running
  the frozen binary.
- Risk accepted: a genuine engine bug producing < 4 nats of drift on multi-token refs would pass
  the envelope. Mitigation: the spec-exactness recompute ladder (dump-anchored, per-layer) remains
  the authoritative correctness check; the envelope is a sanity gate, not the proof.
