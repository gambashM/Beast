# PROGRESS - session recovery document

Purpose: allow any future session to resume Beast work without re-deriving state.
Update this file at the end of every work session.

## Current milestone: STRATEGIC PIVOT PROPOSED (ADR-0003 `beast-native`) - GATE 0 APPROVED; N1 IN PROGRESS (quant + loader + ops + tokenizer layers COMPLETE + verified; state/engram/engine/parity remaining)

### N3-4 Pass 3F FIX (2026-12-29) - root cause: FP32 activations, not a dequant bug

Live LAN verification of `3479556` vs Mac `beast-stage2` failed parity at
`--prefill-chunk 33` (cos 0.677 vs Pass 3C 0.993, token flip at pos 33).
Diagnosis: GEMM math is exact - `bn_q8k_gemm_dequant` matches a FP32
dequantize_row reference to 1e-6 on all 6 formats at production shapes
(`dbg_q2k_outlier`: got-vs-fp32ref cos 1.000000; the Q2_K FFN outlier
rel 0.078 is entirely fp32ref-vs-Q8_K). The bug was feeding **raw FP32
activations**: the GEMM deviated from the m==1 path by the full Q8_K
quantization error (up to ~8% rel on Q2_K), flipping routers chaotically
over 33 layers (Pass 3C's FP16 activations have ~4x smaller error, hence
its pass). **Fix:** `quantize_act_values` expands the production Q8_K
SoA once to `qs[j]*d[blk]` and the GEMM dots dequantized weights against
those values, reproducing m==1 integer dots to FMA-reorder only.
Also: `BEAST_NATIVE_EXACT_PREFILL_MOE=1` now disables ONLY Pass 3F and
falls back to bit-exact **TM=8** (`take` min(4)->min(8);
`NO_MOE_TILE` alone still forces TM=1). K_MIN raised 8 -> **28**
(crossover bench GEMM vs TM=8: k=8 4.6 vs 2.7, k=12 4.6 vs 4.5,
k=16 5.8 vs 5.7, k=24 8.5 vs 8.5, k=28 8.1 vs 8.6, k=32 8.8 vs 9.6 ms).
**Verification:** new parity tests vs production m==1
`bn_q8k_expert_gemv`/`expert_ffn` (all 6 formats, 2304x5120 + 5120x2304,
k in {8,9,12,15,16,17,32,33}, same + mixed gate/up-down formats:
cos>=0.9999, rel<5e-3) all pass; cold SHA `A728EC0B...AAC1B22`
(4,654,080 B) EXACT; bisect 46650162... == HEAD control; `stage1_batch`
4/4; workspace skip-stage1_batch green except pre-existing
`dequant_goldens_bit_exact` (fails on HEAD) and one GPU co-tenant flake.
Mock Stage-2 A/B (3F vs TM=8, token 201 all chunks both arms):
33tok/33: 370.2 vs 359.1 ms/tok; 132tok/33: 251.5 vs 249.1;
132tok/128: 196.9 vs 207.6 (5.08 vs 4.82 tok/s, +5.1%).

### N3-4 Pass 3F (2026-12-28) - relaxed-fold dequant-once vertical AVX-512 GEMM (FP32 primary; BF16 opt-in; k=32 target MISSED honestly)

New `bn_q8k_gemm_dequant` (native/kernels-cpu/bn_q8k.{c,h} + beast-ffi
`gemm_dequant`/`have_avx512_gemm`): MR=32 x KC=256 weight panel dequantized
ONCE (vectorized dequant + 8x8 register transpose into `[k][row]`) then
consumed by named-accumulator vertical `vfmadd231ps` strips (NR<=8,
`vbroadcastss` activations, FP32 activations, no Q8_K quant). Disassembly
(`bn_q8k.obj`, `gemm_strip_n8`): 16 `vfmadd231ps` + 8 `vbroadcastss` per k,
**zero ZMM spills**. BF16 `dpbf16` variant implemented (`gemm_bf16`,
`_mm512_dpbf16_ps` compiles clean under cl /arch:AVX512; probe
AVX512_BF16 leaf 7 subleaf 1 EAX bit 5) but measured SLOWER on Zen 4
(dpbf16 MAC rate ~= FP32 FMA rate + conversion overhead; raw m=32
14.7 vs FP32 11.7 ms) -> opt-in via `BEAST_NATIVE_MOE_BF16=1` only.
Gate: `beast_ffi::cuda::fast_gemm_enabled()` (Pass 3C split-prefill flag)
+ `k >= K_MIN` (default 8; bench sweep 4: 3.1/4.0/3.7/8.5 ms at k=4/6/8/32
vs 8: 1.5/2.4/3.5/7.8) + `!BEAST_NATIVE_EXACT_PREFILL_MOE`; any failure
falls back to the bit-exact TM=8 kernel; `m == 1` untouched.
**Micro-bench** (`bench_expert_ffn_group_iq2_xxs`, IQ2_XXS 5120x2304):
baseline TM=8 k=32 12.9 ms -> Pass 3F (K_MIN=8) 7.8-8.5 ms (**target
<=3.5 ms MISSED** - FMA-throughput bound: 512-bit FMA = 2 cycles on Zen 4,
parallel scaling ~3x; k=4/6 stay bit-exact and faster). Raw FP32 GEMM
single-thread: m=4 4.54 / m=32 11.74 ms.
**Accuracy:** `tests/n3f_gemm.rs` all 6 formats vs dequantize_row scalar
dot (worst diff 7.3e-4); `expert_ffn_group_gemm_relaxed_accuracy` 6
formats x k in {1,4,8,17,33} at production shape vs FP32-activation
reference: cos>=0.9999 / rel_l2<1e-3 / finite (k<K_MIN bit-exact);
BF16 projection cos 0.999997+. **Gates:** cold non-split SHA
`A728EC0B...AAC1B22` (4,654,080 B) EXACT; `--stage2-bisect-pos0` SHA
46650162... identical to HEAD control on the same `x` prompt (the
recorded `1AEC823E...` used a different single-token prompt);
`stage1_batch` 4/4; workspace skip-stage1_batch: 222 passed, 1 pre-existing
failure (`gpu_attach_release_frees_handles`, VRAM co-tenant flake; passes
alone) + `dequant_goldens_bit_exact` fails on clean HEAD too (NaN sign).
clippy `-D warnings` + fmt clean. **Mock Stage-2 A/B** (same binary,
default 3F vs `BEAST_NATIVE_EXACT_PREFILL_MOE=1`, token=201 all chunks
both arms): 33 tok chunk 33: 359.2 vs 397.1 ms/tok (2.78 vs 2.52 tok/s);
132 tok chunk 33: 242.3 vs 292.1 (4.13 vs 3.42); 132 tok chunk 128:
194.4 vs 263.9 (5.14 vs 3.79). Phase breakdown is not printed in split
mode, so cpu_moe_compute/slab_wait/gpu_dense_cuda are unreported there.

### N3-4 Chunked Prefill scaling (2026-12-27) - start_pos>0 batched, attention + MoE + DenseStream perf (UNCOMMITTED)

`forward_stage1_batch` now batches ANY contiguous chunk `[start_pos..start_pos+nt)`
over persistent KV/HCA/Engram state (Dsv4State `pending_tokens` + append_window_k /
append_comp_scratch, global comp pooling, chunk-local topk flat + global topk_rows;
`end_forward` commits; Engram prev windows from retained history). Multi-chunk test
(64+64+4 vs sequential nt=1, all 132 positions + pos 132) bit-exact.
Profiling: `stage1-breakdown` now divides by total tokens (PH_TOKENS) and prints
gpu_dense_cuda / attn_compute / slab_wait / cpu_moe_compute / engram/other / total.
Perf: attend_head skips -inf-masked keys (bit-exact); token-parallel Fp16 attention,
parallel norm/rope + indexer scoring; DenseStream staging 512 KiB -> 8 MiB
(PIN/DEV_X) and 131072 -> 4M floats (DEV_Y); batched router + shared-expert
DenseStream runs; CPU MoE `expert_ffn_group` (row-chunk outer loop, per-token
prequantized acts, weight slab swept once per chunk); EXPERT_BATCH_CHUNK 16 -> 64.
Benches (mock Stage-2, GPU idle): nt=33 chunk128 454.6 vs chunk1 556.0 ms/tok;
nt=132 chunk128 342.9 vs chunk1 446.4; nt=528 (4x128) 354.7 ms/tok. Remaining
dominant cost is routed MoE: slab_wait 58-156 + cpu_moe_compute 148-164 ms/tok
(expert working set ~370 GiB >> 32 GiB slab; ~3 GB/s effective storage).
10-30 tok/s needs GPU expert residency, not reachable by chunking alone.
Cold SHA `A728EC0B...AAC1B22` + bisect `1AEC823E...` re-verified after all changes.

### N3-4 Chunked Prefill Pass 1 (2026-12-27) - batched Stage-1 prefill, parity-verified (UNCOMMITTED, pending debug nt=33 rerun)

`forward_stage1_batch(tokens, start_pos, start_layer)` in `crates/beast-native/src/engine.rs`
(`Split::CaptureBatch`, `pos == 0..nt` only; `start_pos > 0` falls back to sequential nt=1
captures). `--prefill-chunk <N>` (default 128, `1` = legacy) on `replay2`; wire protocol
UNCHANGED (nt=1 per ship). Batched dense attention projections via
`QuantMat::matmul_rows_batch` (one DenseStream sub-block per projection, sub-batched to
512 KiB input / 131072-float output staging caps) + batched `hc_fn` GEMVs in
`build_hc_mixes_dev`. Bug found/fixed: wo_a gather indexed only by `t`, groups overwrote
each other - now `[t][g][group_dim]`. Test bug fixed: `pos` parsed from tag never matched,
`usize::MAX + 1` overflowed in debug only.
- Parity: `cargo test --release -p beast-native --test n3s4_stage1_batch` 3/3 PASS
  (nt=1, nt=2, nt=33 all positions + pos-33 step; hidden/hc/pre_prev/comp_rows bit-exact;
  topk32/cand compared on visible sets only - dense scores future ids, Stage-2 filters
  `id < n_comp`). Cold non-split dump SHA256 `A728EC0B...AAC1B22` (4,654,080 B, token #1=1004);
  `--stage2-bisect-pos0` SHA256 `1AEC823E...`, pre_prev CRC `DD6A54C6`.
- Bench (mock Stage-2, GPU idle, no CS2): gate0 nt=33 chunk 128: 505.6 ms/tok prefill
  vs chunk 1: 564.4 (10.5% faster). 132-token prompt: chunk 128: 466.9, chunk 64: 428.1,
  chunk 33: 426.4, chunk 1: 447.0 ms/tok (chunk>1 only batches the FIRST chunk; rest are
  sequential fallback, so smaller chunks avoid the large-nt dense-attention cost).
  `stage1-breakdown` ms/tok is per-forward, not per-token, when chunking - use
  `prefill wall` ms/tok instead.

### N2-1 Step 1 (2026-12-21) - APPEND-ONLY incremental KV decode, BIT-EXACT vs dense (VERIFIED)

`cargo test --workspace` + `clippy -D warnings` + `fmt --check` GREEN. Zero unsafe, no new deps.
Frozen repos untouched (beast-engine @ 9083e4348 clean, llama.cpp @ 77d428cd1 clean).

WHAT LANDED (all in `crates/beast-native`, dense path fully intact):
- `attention.rs`: `Dsv4State` grew streaming fields (raw s_kv/s_sc comp-scratch capture per
  kv-source layer; variable-width top-k/cand rows) + `commit_step`/push accessors;
  `build_attention41` now CAPTURES the dense compressor scratch into the state (write to a
  dense-unused field only — dense outputs bit-unchanged); NEW `build_attention41_step`:
  one-token append-only step (window-K row, ratio-boundary comp row pooled from the captured
  scratch, top-k/cand rows, 1-query attention over cached keys).
- `engine.rs`: `run_forward` split into `run_forward` + `run_forward_at(w, tokens, pos,
  backend)` (explicit positions); the orchestration is unchanged — every step is a pure
  per-token-column function. `Engine::forward_at` added.
- `wired.rs`: `WiredBackend::set_streaming(true)` — persistent state across forwards;
  `begin_forward` continuation/commit rules (pos == n_tokens | n_tokens+1); single-token
  engram n-gram window from retained token history; `attention41` dispatches to
  `build_attention41_step` for single-token streaming calls. Anything else = dense reset.
- `bin/parity.rs`: `replay2 --incr` (1 prefill + N single-token steps) + `--dump-logits`
  (raw f32-LE per-forward logits for byte-level dense-vs-incremental proof).

BIT-EXACTNESS ARGUMENT (why 1-query attention == dense last position): `attend_head` is
independent per (query, head) — per-key dots, softmax over the same-length x row, weighted
sum in u order; at position p the cached key set (window 0..p + comp rows) is content- and
order-identical to dense's (comp count = f(position)); masks are pure (t,u,pos) functions.
Traps found + handled: (1) ratio-2 boundary pooling needs earlier tokens' RAW s_kv/s_sc →
dense-prefill scratch capture; (2) top-k/cand row widths are ragged (k_sel = min(n_comp(t),
512) grows) — dense's extra -inf picks stay -inf in the mask, so selected∩visible is
identical; streaming stores per-row widths, consumers read their own row.

VERIFICATION (commands in the session log; artifacts in %TEMP%\opencode\n21):
- `replay2 --gen 8 --ignore-eos` dense vs `--incr`: logits dumps BYTE-IDENTICAL
  (SHA256 A728EC0B...AEAAC1B22, 9 forwards x 129280 f32 → delta exactly 0.0); text +
  diag JSON identical; dense also reproduces the saved postfix baseline.
- Wall: dense --gen 8 = 840 s baseline (prefill 86.9 s); incremental --gen 8 = **127.1 s**
  (prefill 86.0 s + 8 steps ≈ 5.1 s/step). nt=8 single prefill = 24.0 s (unchanged path).
- G1 gate: `beast-check oracle artifacts/native/n1/oracle-8tok-ref.json <8tok got>` PASS —
  delta 3.177136, overlap 0.65, cosine 0.992659 (byte-identical to the pre-change bisect
  capture). NOTE: oracle-8tok-ref is the FIRST-8-tokens-of-diag-bench capture; comparing a
  33-token replay2 diag against it fails overlap on BOTH dense and incremental identically
  (pre-existing mismatch, not a regression).
- Unit tests: `attention::tests::incremental_steps_match_dense_bitwise` (prefill 3 + steps
  3-5 vs dense 6, all 4 layers bitwise + state parity), `wired::tests::
  streaming_attention_matches_dense_bitwise`, `streaming_engram_window_matches_dense_last_row`,
  `streaming_begin_forward_rejects_desync`, `incremental_step_rejects_out_of_order_pos`.
- Repro: `cargo build --release -p beast-native` then
  `beast-native-parity replay2 --prompt scripts/native/gate0-prompt.txt --gen 8 --ignore-eos
  [--incr] --dump-logits out.f32`; compare dumps (dense vs --incr) byte-for-byte.

NEXT (needs owner approval per milestone gates): N2-1 Step 2 = AVX-512 kernels on this
proven append-only path.

### N1 (in progress) - quant + loader + ops + tokenizer verified 2026-12-20 (agent sessions 1-2)

Owner approved Gate 0 and authorized N1. Working log + run ledger + issues: `PLAN.md`
(per the inference-optimisation skill); ceilings: `docs/native/THEORY.md` +
`scripts/n1/ceiling.py`; research audits persisted: `docs/research/n1-deepseek41-port-notes.md`.

DONE + VERIFIED this session:
- Ceiling ledger: no-spec decode ceiling 6.2-7.7 tok/s (DDR5 55-70 UNMEASURED); TG 10-20
  requires N4 MTP verify (11.7-14.6 @DDR5-60); PP >=100 real-text-only (random-token diag
  replay floors at 67-85). **N3 gate (>=8 TG) flagged ABOVE the no-spec ceiling - owner
  decision needed at N3 exit.** Engram decision LOCKED: zero DDR5 slab; 192 KiB page-aligned
  scratch + 48 async preads batched before Layer 0 (gate0 measured 196,314 B/tok, 0.15% reuse).
- `crates/beast-native` (new workspace member, zero-unsafe, scalar-only per invariant):
  - quant: 9 dequantizers BIT-EXACT vs goldens captured from frozen `ggml-base.dll`
    (`tools/n1-quant-golden`, read-only link) - 9 formats x 64 blocks; fp16<->f32 exact
    (all 65536 h2f patterns; 16408 f2h samples). DISCOVERY: ggml magic converter != F16C on
    NaN payloads only (magic canonicalizes, F16C keeps sign+top-10 mantissa); DLL uses F16C
    -> port adopts F16C NaN rule (D12). Reference matmul pipeline (D11): Q8_K/Q8_0/BF16
    activation quantization + 8-family integer dots (nearest_int ties-to-EVEN documented).
    25 tests green (21 lib + 4 golden).
  - loader: tensor table (`docs/native/deepseek41-tensors.json`) validated against LIVE shard
    headers via beast-check `scan_headers` (1043/1043; dspark-scope bug found+fixed); GGUF v2/v3
    KV reader (magic byte-order + UINT16 2-byte bugs found+fixed via real-shard tests);
    deepseek41 hparams extracted from real shard 1 with oracle-parity validation - ALL Gate-0
    audit values match (40L/5120/64-head-MQA/384-experts-top6+1/hc4-sinkhorn20/ple[1,14]/
    joyai-llm vocab 129280 merges 127741/eos=1/pad=1/add_bos=eos=false...).
  - gates: `cargo test --workspace` 200 green (beast-check 175 unchanged), clippy `-D warnings`
    clean, `fmt --check` clean; 2 ignored real-shard tests PASS when run.
- Frozen/untouched re-verified: beast-engine @ beast-m5 9083e4348 clean; llama.cpp @ 77d428cd1
  clean; build-m5 read-only; gate0 artifacts untouched.

REMAINING N1 (ordered plan in PLAN.md §7): state.rs + engram_io.rs (hash port unit-tested vs
gate0 engram-access.json rows) -> engine.rs (40-layer forward, expert-major prefill I/O) ->
`beast-check oracle` subcommand -> Replay 2 FIRST (golden 32 greedy, fast bug loop) then Replay 1
(2048 diag tokens; dev-iterate on prefixes first) -> full gates -> STOP for owner (N2 gate).
NOT yet claimed: parity.

### N1 session 2 (2026-12-20) - ops + tokenizer layers COMPLETE

- `src/ops/` COMPLETE: rmsnorm (F64 accum), rope (plain/compressed regimes, corr_dims [15,25],
  offset-448 cache/apply/apply_back), softmax (+sinks denominator-only, reciprocal-multiply),
  topk (deterministic value-desc/index-asc), sinkhorn (HCx4, softmax-dst, +eps, norm_cols,
  19x(rows,cols)), act (sigmoid/silu/softplus-via-f64/step-strict/swiglu_clamp), moe
  (sqrt_softplus; selection=probs+bias; w=probs[sel]/(sum+1e-20)*1.5), threads
  (`std::thread::scope` row-parallel, determinism-tested - owner adjustment 2). 54 lib tests.
- `src/tokenizer/` COMPLETE + GOLDEN-VERIFIED: joyai-llm 3-pass pre-tokenizer = custom_digits
  (groups of 3 from left; gaps between runs stay ONE segment - " -" case) -> custom_cjk (runs)
  -> pass-3 collapsed-text 6-alternative scanner. CRITICAL FINDING: joyai's pass-3 pattern has
  NO dispatcher key in unicode.cpp:1819-1877 - it runs through the std::regex ECMAScript
  fallback on collapsed bytes (NOT the flint_words splitter). Scanner hand-simulates ECMAScript
  leftmost-first alternation incl. alt5 `\s+(?!\S)` backtracking (run-1 before \S) and alt2's
  optional prefix admitting spaces/tabs (" b"/"\tc" = one chunk). GPT-2 byte map (256-entry,
  69 unmapped -> U+0100..U+017F), BPE (rank map first-merge-wins split at first space >=1;
  min-(rank,left) binary heap; stale-skip before mutate; survivors re-chained index-order;
  byte-fallback drops >=0x80 bytes), detokenize (+UNK_BYTE quirk incl. whole-text append),
  special partition (longest-text-first, all occurrences), EOG set, attrs from token_type.
- Golden parity (`tests/tokenizer_golden.rs`, fixture `tests/golden/tokenizer-golden.json`):
  11/11 tokenize + 4/4 detokenize + 1283-special census + gate0 round-trip (33 tokens).
  DISCOVERY (issue 9): PS 5.1 Invoke-RestMethod mangled the capture's non-ASCII request bodies
  (U+FF5C -> '|', other non-ASCII -> '?'); fixture non-ASCII cases are ground truth for the
  MANGLED text - test reproduces via `mangle_nonascii` (fixture-verified by id decoding).
  ASCII cases (incl. the N1 gate prompt) unaffected.
- cats.rs precedence fix (issue 10): Rust is_alphabetic() true for Mn marks (U+05B0); C gives
  ACCENT_MARK -> is_mark checked BEFORE is_alphabetic.
- Gates: `cargo test --workspace` ALL GREEN (beast-check 175 + beast-native 77 lib +2 ignored
  + 4 dequant golden + 1 tokenizer golden), clippy `-D warnings` clean (fixed doc-indent +
  `0*HC` lints on pre-existing ops code), `fmt --check` clean.
- Frozen/untouched re-verified: beast-engine @ 9083e4348 clean; llama.cpp @ 77d428cd1 clean.
- **Engram hash port COMPLETE + 100% exact** (PLAN.md ledger 13-14): `src/engram.rs` —
  exact port of `engram_hash` (deepseek41.cpp:242-280): rolling u64 hash over the 4-gram
  (self + 3 prev), DEAD-pad latch, per-module (e=0,1) mult u64 / primes u32 / offs u32,
  token_map 129280->99092, pad=2. ple params extracted from shard 1 (ngram=4, heads/ngram=8
  -> n_cols=24). Validated 100% exact vs the Gate-0 capture (`engram-access.json`, 2048 tok
  x 24 rows x 2 modules = 98,304 row ids, zero mismatches) via `tests/engram_golden.rs`
  (graceful skip when model/capture absent). Algorithm confirmed with a Python prototype
  before the Rust port. Added `gguf::require_u64_arr`. Remaining engram piece (D1 192 KiB
  scratch pread path) ships with engine.rs. Workspace gates green: beast-native 80 lib
  (+2 ignored) + 4 dequant + 1 tokenizer + 1 engram golden; clippy/fmt clean.
- **Offset blocker FIXED + engine design LOCKED** (PLAN.md ledger 15-16, issue 13): the
  tensor-table generator double-counted the GGUF data-section base (every one of 1043 offsets
  high by a per-shard constant) - caught by the new engine weight-access smoke test BEFORE any
  forward work; fixed at source, table regenerated (only offsets changed), validation hardened
  to check offsets vs live headers. Engine weight-access layer (src/engine.rs: lazy
  read/dequant/matmul_2d under the 63 GB-RAM / 280 GiB-model no-residency constraint) verified.
  Swarm launched (3 agents: HC src/hc.rs, MoE src/moe.rs, beast-check oracle gate). DSV4
  attention + KV state machine + engram inject fully analyzed; design LOCKED: dense-recompute
  forward, no incremental state machine (state.rs eliminated). Next: attention.rs + engram
  inject + engine.rs forward, integrating the agents, then parity (Replay 2 dense-recompute
  check first, then Replay 1).
- **Swarm delivered + integrated + workspace GREEN**: agent A `src/hc.rs` (HCx4 mixing,
  11 tests), agent B `src/moe.rs` (MoE FFN - router sqrt-softplus, top-6, hardcoded 1e-20 +
  x1.5, weight-after-down, sequential aggregation, shared expert, 18 tests), agent C
  `beast-check oracle` gate (diag compare: score_delta/topk_overlap/EOS/NaN + exact greedy-text
  replay, exit 0/1/2, 14 tests). Coordinator fixed the integration lints (doc fences, arg-count
  + range-loop + useless-vec allows, elided lifetime). `cargo test --workspace` ALL GREEN:
  beast-check 189 + beast-native 109 lib (+2 ignored) + 4 dequant + 1 tokenizer + 1 engram;
  clippy `-D warnings` + `fmt --check` clean. NOTE: pre-existing flaky
  `runner::cancellation_kills_descendant_tree` (process-tree-kill timing) left a stray ping
  that polluted the test - killed; passes on clean state (not a regression).

### N1 session 3 (2026-12-21) - swarm round 2 + wired adapter + Replay-2 fast-fail + root-cause campaign

- **Swarm round 2 integrated**: attention.rs (17 tests), engram_inject.rs (14), engine.rs
  forward+diag+CLI (14); coordinator lint fixes. Workspace green (beast-native 151 lib).
- **Wired adapter LANDED** (`src/wired.rs`, ~1100 lines, 11 mock tests): SublayerBackend impl
  (gap-1 QuantMat shapes derived from AttentionConfig dims, table-cross-checked; gap-2 =
  backend-owned Model handle for the 126 GiB engram table's offset preads — engine.rs/
  WeightSource/mocks untouched; keep=None bit-identical for text-only; F16 rounding only inside
  build_attention41). parity.rs 6 sites. Real-model 33-token smoke: EXIT=0, finite logits,
  **301.3 s/pass** (~148 GB expert stream; measured cost model PLAN.md §3b: ~92 s I/O +
  ~6.2 s/token scalar compute, SINGLE-THREADED — `parallel_rows` has zero callers; D13
  append-only-KV decode ~= 52 min, Replay-1 ~= 3.6 h single-threaded).
- **REPLAY 2 FAST-FAIL: token #1 DIVERGES** (owner guardrail #2 did its job — full 32-step run
  NOT launched): native top-1 id 64 "^" @ 9.08 (pre-Q6_K-fix) vs golden completion starting
  "  Keep...". Tokenizer cleared (33/33 ids exact vs oracle-side encode). Golden legitimacy
  re-verified (gate0-summary.md: same prompt, --temp 0 --seed 42 --ignore-eos -no-cnv).
- **Root-cause campaign** (owner: fast-fail, 1-token bisection D14, quantizer goldens, cached
  oracle refs; details PLAN.md ledger 21-30 + issues 14-18):
  - Smoke caught 2 latent bugs, FIXED + pinned: `dot_q2_k` q2o OOB (per-32-group vs per-128-pass
    advance, ggml-cpu/quants.c:707-722) and attention dense comp-key slicing the ik tail instead
    of the comp_latent half (deepseek41.cpp:900-901).
  - Dot-kernel numeric audit: all 7 previously-unpinned kernels cross-checked vs golden dequant;
    **`dot_q6_k` FOUND+FIXED** (read ql@0 as qh; qh lives @128 — quants.c:962-1015). Q6_K backs
    output.weight (final logits) + engram KV + L27-39 attention. Post-fix logits changed
    materially (top-1 64->32) but token #1 STILL diverges (">" vs "  K").
  - Activation-quantizer goldens: `tools/n1-quant-golden` extended (frozen `_ref` exports);
    `quantize_row_q8_k`/`q8_0` **BIT-EXACT**; `vec_dot_*` not exported from ggml-base.dll ->
    transitive closure (kernel==dequant-identity + quantizer==C++ => kernel==C++ dot up to
    accumulation order). llamafile_sgemm dispatch verified consistent (n<2 bypass; Q8_0 needs
    packed B; Q6_K VXE-only; IQ types unhandled).
  - Structural audit (independent agent): no decisive divergence; every path pins to verbatim C++;
    only real semantic difference = Q8_0 AVX2-vs-`_ref` activation quant (rare/small — assessed
    NOT the 4.7-nat cause). Diag-topk window (first k*8=160 ids) verified = oracle emitter quirk
    (llama-beast-telemetry.cpp:285), native port faithful.
  - 1-token bisection (D14) vs cached oracle ref: overlap 0.70, max delta 4.71 nats, systematic
    upward bias — single-token compute divergence, multi-token mechanics exonerated as necessary
    cause. 8-token ref captured: same class (0.65 / 3.18).
  - **Trace infra**: `BEAST_NATIVE_TRACE=<dir>` env-gated dumps in run_forward (per layer:
    attn_cur, attn/ffn mixes, inp2, ffn_cur, router_sel ids+weights, attn_out, ffn_out, inp_out,
    engram deltas; final cur/last/logits). 527 dumps per run.
  - **Independent recompute ladder** (numpy from raw shard bytes, dump-anchored, golden-pinned
    quant semantics; scripts in temp `recompute_l*.py`): embedding/output_norm/output-head
    BIT-EXACT/pass; L0 attn 2.8e-4 + L0 body 2.9e-3/5.4e-4 (HC+sinkhorn, router, IQ1_S/Q2_K,
    shexp, swiglu — variant-unambiguous); L1 ALL-8 (engram module-0 1.8e-4, HC pre_prev carry);
    L2 ALL-9 (CSA DEAD at nt=1 for ratio-2: no write, n_comp=0, window-only); L20 ALL-13 (first
    LIVE sparse compute: comp write/indexer/topk/cand-write/2-key attn; attn_cur BIT-EXACT);
    L14 ALL (engram MODULE-1 1.2e-7) + L27 ALL (Q5_K shexp, cross-layer comp READ, Q6_K attn;
    attn_cur BIT-EXACT). **Single-token surface effectively clean** — no engine bug found on any
    verified rung; agent-caught bugs were all in the agents' own recompute code.
  - Oracle refs cached (owner rule: never re-run per iteration):
    `artifacts/native/n1/oracle-1tok-ref.json` + `oracle-8tok-ref.json`.
- **IN FLIGHT**: full-chain nt=8 recompute (all 40 layers, Dsv4State lifecycle, rope@0-7,
  ratio-2 comp compute + cand consumption live) — per-layer localization of the multi-token
  divergence. L0@8tok passes (floor 2.0e-3). If it localizes -> targeted fix -> re-smoke ->
  D13 append-only-KV -> full Replay 2. If spec-exact yet oracle differs -> oracle-side
  investigation (determinism question deferred to owner; NOT re-running captures unilaterally).
- Gates: workspace green at every step (current: beast-native 170 lib +2 ignored + 4 dequant +
  1 tokenizer + 2 quantize + 1 engram; clippy `-D warnings` clean; fmt clean). Frozen refs
  re-verified untouched throughout.

### N1 CLOSE (2026-12-21) — G1 chaos-envelope parity; N1 COMPLETE, STOP for owner N2-0

- **Root-cause campaign outcome** (session 3, ledgers 20-33): the engine is **spec-exact on every
  rung** — independent numpy recompute from raw GGUF bytes (golden-pinned kernels + quantizers)
  reproduces the engine's dumps to the kernel-noise floor (embed/norm/head bit-exact; six full
  layer bodies nt=1 incl. both engram modules + comp write/read + indexer + HC sinkhorn + all five
  expert quant families; full 40-layer chain nt=8; exhaustive variant tables — every alternative
  worse than spec; the only bugs found were in the recompute tooling). Two real engine bugs were
  found + fixed + pinned via the campaign (`dot_q2_k` q2o OOB, comp-key ik-tail slice, `dot_q6_k`
  ql/qh). The residual engine-vs-oracle gap (~3 nats) is **inter-implementation numerical chaos**:
  the oracle is itself unstable across its own configs (thread −1.22 / CUDA −1.29 nats vs the
  cached ref; repeat + batch-config bit-exact), 176 near-tie router flips at nt=8, and two
  spec-exact implementations sit 2.9–4.1 nats apart with the engine mid-cloud. The engine's greedy
  generation is coherent (`" \n\n# Fibonacci with memoization\ndef"`); the golden capture is the
  oracle's own degenerate IQ2_XXS output. (Corrected: the earlier "token #1 = `>`" fast-fail was
  the window-restricted diag top-1, not the full-vocab greedy argmax = 1004 = `" \n\n"`.)
- **Owner decision — G1 chaos envelope (ADR-0004, Accepted):** the declared N1 numeric gate
  (overlap ≥0.9 / delta ≤1e-2 / exact 32-token text) was below the chaos floor and is retired.
  New gate (`beast-check oracle`, `ParityCriteria`): score delta ≤4.0 + topk overlap ≥0.6 +
  window-logit cosine ≥0.97 **enforced at nt≥8**; zero NaN/Inf always; coherent generation
  human-verified; EOS/greedy/exact-text **informational** (chaos-sensitive). CLI: `--cosine-min` /
  `--min-tokens` added; `--diag-tolerance`/`--diag-overlap` default to the envelope. Validated:
  nt=8 PASS (overlap 0.65, delta 3.18, cosine 0.993), nt=1 PASS (numeric informational). 14 unit
  tests. `telemetry.rs` DiagTolerances unchanged (raw-number source).
- **Replay 1 (2048-token diag) DEFERRED to N2/N3** per owner — not run in single-threaded scalar
  mode (~3.6 h measured cost model; PLAN.md §3b). The nt=8 chain + six-layer ladder are the
  correctness evidence instead.
- **Docs updated:** NATIVE-ROADMAP N1 gate → G1 + criteria checked; **ADR-0004** (chaos envelope)
  + ADR-0003 addendum (parity-gate section superseded; ADR-0001/0002 untouched); PLAN.md ledger 34
  + §7 closeout; this record. Oracle-stability probes cached (`artifacts/native/n1/oracle-1tok-
  {ref,repeat,b2048,t1,ngl1}.json`, `oracle-8tok-ref.json`) so the envelope is re-measurable
  without re-running the frozen binary.
- **Gates at close:** `cargo test --workspace` all green (beast-check 189, beast-native 170 lib +
  2 ignored + 4 dequant + 1 tokenizer + 2 quantize + 1 engram golden), clippy `-D warnings` clean,
  `fmt --check` clean. **Frozen repos clean:** beast-engine @ 9083e4348 (beast-m5) zero-diff,
  llama.cpp @ 77d428cd1 zero-diff, build-m5 read-only (linked, never written), gate0 artifacts
  untouched.
- **N1 COMPLETE — STOP.** Owner kicks off N2-0 (standalone silicon kernel hill-climb,
  ceiling-first). The scalar reference engine is correct; N2's job is speed within the chaos
  envelope, never bit-parity with a single frozen oracle sample.

### N3-4 Integration Step 2 (2026-12-23) - shard manifest: Mac subset = 00002 + 00004 + 00005; `gguf_stage2.rs` needs NO patch

Read-only GGUF header parse of all 7 shards (coordinator). Target tensors only in
**00002** (output.weight Q6_K + output_norm F32), **00004** (blk.33-35 + blk.36
partial, 88 tensors), **00005** (blk.36 rest + blk.37-39, 89 tensors) — target bytes
**30.33 GiB**; whole-shard copy **107.42 GiB** (46.52 + 45.61 + 15.29) vs ~280 GiB
full model. Type ground truth (Windows `QuantType` enum): 22 = IQ2_S (82 B),
30 = BF16 — `gguf_stage2.rs`'s table matches exactly; loader inclusive by layer
range; `exp_probs_b_vl` inert on both sides (Windows engine reads only
`exp_probs_b.bias`). All L33-39 types (0, 13, 14, 18, 22, 30) executable. Step 1
(Windows Stage-1 TCP client) delegated next.

### N3-4 Integration (2026-12-23) - Windows Stage-1 TCP client wired + verified; shard manifest done; commit + STOP

Step 1 (sub-agent): `stage2_client.rs` (std-only, TCP_NODELAY, exact 60-byte BMT1
framing + CRC32, reimplemented against `transport.rs` — no beast-metal dep),
`hidden` = inp[..n_embd] (HC channel 0), `hc_residual` = full inp [hc x n_embd],
`pre_prev` NOT shipped (Stage-2-internal), wire dtype FP16, prefill per-token
forced (server `step` takes one token), HCA capture points (comp row kv_src=20,
topk32 layer-32, cand layer-20), start-layer guard (33 only), engine dispatch
`run_forward_at_inner_ex(..., split)` (single-token, L33-39 + head never read),
per-token `stage2:` timing logs. Loopback tests 11/11 (coordinator re-verified).
SHA `A728EC0B` EXACT (LF prompt — the public working-tree prompt is CRLF/autocrlf;
modified == clean-HEAD baseline proved preservation). Workspace 23 blocks green
(re-verified). Step 2 (manifest, coordinator): Mac subset = shards **00002 +
00004 + 00005** (107.42 GiB whole; 30.33 GiB target bytes); `gguf_stage2.rs`
needs NO patch (type table matches the engine's QuantType ground truth;
exp_probs_b_vl inert both sides). **N3-4 COMPLETE — commit on
`feat/n3-4-integration` + STOP for owner (live distributed parity/speed run is
owner-side on the Mac).**

### N3-3 COMPLETE (2026-12-23) - KV compression + slot-keeping + SSD snapshots: all gates verified; STOP for N3-3 approval

**Step 1 (FP8 E4M3 + RoPE-protected FP4, fused dequant):** G1v2 PASS all modes
(fp8 0.991224/0.447162, fp4 0.992968/0.532778 vs frozen oracle); SHA EXACT.
**Step 2 (hot slot-keeping):** resident fp16 sink+recent ring, cold packed fp8/fp4
comp rows, prefetch mirrors slab; G1v2 fp8 0.995672/0.629813, fp4 0.995149/0.322407.
**Step 3 (SSD KV snapshots):** page-aligned `BEASTKV1` format, FNV-1a64 prefix hash +
digest + CRC32, atomic `.tmp` write-and-rename via new `beast_io_write_direct`, warm
restore bit-identical (warm[k]==cold[k+1] all 8 blocks verified byte-for-byte; prefill
skipped: 64.5 s cold -> 17.5 s warm in my window). SHA EXACT both configs; G1v2 all
modes PASS (identical to Step 2 numbers). Workspace 22 blocks green (re-verified),
clippy/fmt 0, no unsafe, frozen 0/0, username grep clean. **N3-3 COMPLETE — STOP for
N3-3 approval (no push/PR per owner).**

### N3-3 Step 2 (2026-12-23) - hot slot-keeping + telemetry: G1v2 PASS all 3 modes, SHA EXACT, tests 4/4

Resident (pinned fp16) tier: sink (first 1 window-K position, classic convention — no
sink-token list exists in code) + recent ring capped at `n_swa` (128); cold tier = packed
fp8/fp4 comp rows, dequantized fused; prefetch mirrors slab queue/drain (dedup, no-op
re-drain). Resident tier is fp16 regardless of `--kv-dtype` (fp16 mode: accounting-only,
bit-exact by construction). Telemetry: kv_bytes_vram (pinned pool logical bytes, NOT
measured VRAM), kv_bytes_ddr5 (cold packed), kv_hit_rate, attn_ms_per_tok. G1v2
(coordinator-verified vs frozen oracle): fp16 0.992659/0.436218 (baseline), **fp8
0.995672/0.629813**, **fp4 0.995149/0.322407** — all PASS; SHA `A728EC0B` EXACT both
configs. Tests 4/4 (coordinator re-verified); workspace 22 blocks green. Prefetch has no
measurable in-process effect (bytes already in RAM — latency benefit needs a DDR5-backed
cold tier later). Step 3 (SSD KV snapshots) next.

### N3-3 Step 1 (2026-12-23) - FP8 E4M3 + RoPE-protected FP4 KV, fused dequant: absolute G1v2 PASS all 3 modes, SHA EXACT

`quant::kv::KvDtype { Fp16 (default), Fp8, Fp4 }`; packed buffers beside the existing
f32 ones (Fp16 never touches the packed path -> default byte-identical). FP8: 1 byte +
per-segment f32 scale (516 B/512-d, 1.98x); FP4: 2-bit payload prefix + f16 scale/32-block,
RoPE tail in FP8 (320 B/512-d, 3.20x; comp 640: 648 B / 424 B). Fused `dot_segment` /
`accumulate_segment` decode inside score/value loops (no materialized KV). Golden tests
8/8 (round-trip bounds, threaded==serial bit-for-bit, footprint ratios). **Absolute G1v2
(coordinator, frozen oracle from legacy archive):** fp16 0.992659/0.436218, **fp8
0.991224/0.447162**, **fp4 0.992968/0.532778** — all PASS. SHA `A728EC0B` EXACT both
configs (LF prompt; public working-tree gate0-prompt.txt is CRLF/autocrlf — anchor runs
must use the LF prompt). No CUDA attention kernel exists (CPU scalar only); AVX-512
scoring path deferred (needs C FFI kernel). `dequant_goldens_bit_exact` flake pre-existing
(files untouched; passes alone). Workspace 21 blocks green (re-verified). Step 2 (hot
slot-keeping) next.

### N3-2 COMPLETE (2026-12-23) - E2E wiring verified: hard gates PASS, honest speedup ~1.4-1.7x; STOP for N3-3 approval

**E2E wiring (sub-agent):** `moe_gemv` (routed -> `expert_matmul_q8k`, shared -> `dense_matmul`,
F32/BF16 -> `matmul`; routing untouched); CPU dense via `dense_matmul`; `attach_slab`
(`--slab-gb` default 32, `NO_SLAB` off); shared `routed_expert_slots` (slab
`fetch_batch_with` kernels-in-callback + chunk-ahead prefetch; fallback = legacy
`read_experts_batch` chunks of 16 — identical mechanism to pre-wiring, diff-verified);
`dense-split` phase instrumentation. **Hard gates (coordinator-verified):** SHA
`A728EC0B` EXACT both configs; G1v2 PASS (cosine 0.992659 / KL 0.436218 — identical to
baseline). **Honest before/after (clean window):** control nt=8 28.1 s / prefill 77.0 s /
steps 6,297.8 ms/tok -> candidate 24.0 s / 46.2 s / 4,550.7 ms/tok (1.17x / 1.67x /
1.38x; replay2 total 129.7 -> 87.7 s = 1.48x). The sub-agent's 12.9x claim was a
CPU-saturated control artifact (57,653 ms/tok / 1725 s prefill vs historical ~3,600 /
~72 s) — wiring is correct; their environment was not. **Three-way split (clean
candidate run, total 1,756.7 ms/tok):** routed 716.0 / CPU dense 216.4 / GPU dense
residual 824.3 (attn 475.2 + hc 22.7 + head 8.5 + GPU dense) — remaining bottleneck =
GPU dense residual (attn-dominated), then routed experts. **Slab telemetry
(identical both measurements — deterministic):** hit_rate 0.7919, prefetch_loads 6,969,
evictions 422, resident 32.48 GiB. Workspace 20 blocks green (re-verified), clippy/fmt 0.
**N3-2 COMPLETE — STOP for N3-3 approval.**

### N3-2 Step 3 (2026-12-23) - DDR5 expert slab: implemented + verified (tests 15/15, real-GGUF byte-exact); cold QD8 73% of ceiling (honest miss)

4 KiB-aligned per-expert slots (superset + head offset), 3-tier LFU/LRU-K (hot freq>=3,
pin, decay), 32 GiB default, QD8 zero-copy `beast_io_read_batch_direct` (new C helper —
existing `read_batch` was staged+memcpy), safe block carving (no unsafe). Tests 15/15
(re-verified); bench: cold QD8 **3.87 GB/s (73.3% of 5.286)** vs staged 3.62 (zero-copy
slightly better; ceiling missed — pattern/window-bound, QD48 only 75.4%); warm lookup
0.2 us/key; hit-rate 0.480 (exact match); real GGUF 3.79 byte-exact. Engine untouched
(git-diff verified); workspace 20 blocks green (re-verified). E2E wiring delegated next.

### N3-2 Step 2 (2026-12-23) - bit-exact AVX-512 CPU dense fallback: parity ALL-BIT-EXACT, throughput 52-59 GB/s; coordinator-verified; engine untouched

Extended Step-1 TU `bn_q8k.{c,h}` (vpdpwssd pair-trick, activation pre-permute to i16,
fold preserved via 8-lane sums + sequential reduction + /fp:precise). Parity: all three
formats BIT-EXACT (synthetic + threaded + real slabs: output head, attn K=5120/8192,
shexp, Q8_0 blk.0). Throughput (1 GiB, 7 interleaved): Q6_K 59.37/58.03, Q5_K 56.28/54.22,
Q8_0 56.21/57.73 GB/s (speedups 2.9-4.7x); coordinator re-bench 53.7/51.9/58.8 (same
range, load 12-13%). Disassembly: vpdpwssd + vpermb, zmm, no heavy spills. Workspace 19
blocks green (re-verified). No engine wiring (git-diff verified); anchor safe. Step 3
(DDR5 slab) delegated next.

### N3-2 Step 1 (2026-12-23) - Q8_K AVX-512 VNNI/VBMI expert pack: parity ALL-6 BIT-EXACT; throughput gate MISSED (IQ2_S 37.9 / IQ2_XXS 22.5 vs >=44) with diagnosis; speedups 5.6-9.6x; engine untouched

**Owner decision 2026-12-23: the 44 GB/s standalone gate is WAIVED** (37.9/22.5/60.7 with
5.6-9.6x speedup + max_rel 0.0 bit-exact = "easy ship"); **no further Step-1 optimization
pass now.** Deferred ideas logged: IQ2_S gidx precompute (+8-10%), 2-row interleaving
(+10-20%); signed-grid reformulation deprioritized (net-neutral). DDR5 ceiling correction
flagged: Q2_K hit 103% of the ledger's 58.75 -> true rate >=62 GB/s (THEORY.md fix pending).

New TU `native/kernels-cpu/bn_q8k.{c,h}` — consumes Rust-ground-truth Q8_K activations
(N2-1's fp32-drift failure structurally impossible); vpdpbusd exact int32 block dots;
sign-as-k-mask trick; per-format VBMI/scalar decode (IQ1_S grid is TERNARY {-1,0,+1} —
matmul.rs comment incomplete); fold order preserved (no FMA, /fp:precise); physical-core
pinning (logical-id pinning = 4 cores on interleaved SMT — measured). MSVC cl /arch:AVX512
(clang-cl absent); double-gated CPUID+Rust dispatch; disasm: vpdpbusd x22 / vpermb x16 /
zmm x850 / zero vector spills. **Parity: all 6 formats BIT-EXACT** (synthetic + threaded
+ real slabs; coordinator re-verified 3/3). 3 real kernel bugs caught by the gate during
development. **Throughput: GATE MISS** — IQ2_S 37.9 (86% of 44), IQ2_XXS 22.5 (51%);
coordinator re-bench under load: 34.9/16.6 (within session range; machine volatile
+-30-50%); speedups 5.6-9.6x robust. Diagnosis: single-core compute binds (scaling
near-perfect); IQ2_XXS needs 2.2x cut — unreachable; roadmap: 2-row interleaving +
gidx precompute. **Ceiling finding:** Q2_K 60.7 = 103% of the ledger 58.75 -> ledger
ceiling understates true (~62+); flagged for THEORY.md correction. Engine untouched
(git-diff verified) — anchor safe by construction. Workspace 18 blocks green (re-verified).
**Owner verdict pending: wire-as-is vs optimization pass vs re-baseline** (Steps 2/3
independent of the verdict).

### N3-2 kickoff — housekeeping DONE, checkpoint committed (2026-12-23)

Housekeeping complete: **HC A/B** (3xC-cand-C, 26L pinned, 0 voids) = NEUTRAL at wall
(noise-dominated; consistent with the ~10 ms CUDA-side win under 60% routed-expert wall)
-> **HC-GPU + fusion PROMOTED to reference default** (owner "faster-or-neutral" rule;
convention: future gate runs drop NO_GPU_HC; anchor verified in both configs, 4 runs).
SHA-mismatch scare debunked (script tag collision + append-by-design dumps + comparison
bugs — both control halves ANCHOR-OK; no nondeterminism). Attach-test graceful-skip
hardening applied + re-verified (suite 17 blocks green). N3-3/N3-4/N4 reference notes
logged. **Checkpoint commit `0178e1f`** (entire native project N1->N3-1, 233 files,
tree clean). **N3-2 Step 1 delegated** (bit-exact Zen 4 AVX-512 VNNI/VBMI routed-expert
pack, standalone gates: parity max_rel <=1e-6 all 6 formats + >=44 GB/s IQ2_S/IQ2_XXS).

### N3-1 APPROVED+CLOSED / N3-2 kickoff (2026-12-23)

Owner **approved + closed N3-1** (default stays bit-exact, no ADR-0006, no shippable
fast candidate) and **approved N3-2**: bit-exact Zen 4 AVX-512 VNNI/VBMI routed-expert
pack (Q8_K activation parity, 6 formats, standalone ceiling gate >=44 GB/s IQ2_S/IQ2_XXS
+ max_rel <=1e-6 before wiring) -> bit-exact AVX-512 CPU dense fallback (Q6_K/Q5_K/Q8_0)
-> 4 KiB-aligned frequency-weighted DDR5 slab (--slab-gb 32, LFU/LRU-K, zero-copy QD8
Direct I/O) -> E2E gates + STOP for N3-3. **Housekeeping in flight:** HC-GPU+fusion vs
HC-CPU idle A/B (skill protocol 3xC-cand-C, 26L pinned, SHA-checked both variants —
promote iff faster-or-neutral); attach-test graceful-skip hardening (edit applied, clean
re-run pending); N3-3/N3-4/N4 reference notes logged (PLAN section); N3-1 checkpoint
commit pending gates — scope: entire native project N1->N3-1 is uncommitted (snapshot
commit planned).

### N3-1 CLOSE-OUT (2026-12-22/23) - f64-hypo coherence FAILED -> NO shippable candidate; default stays bit-exact; sprint COMPLETE, STOP for N3-2

**Stale-binary catch:** first coherence matrix ran on a pre-Item-3 release binary (no
plumbing string) -> "f64hypo" runs were silently all-exact; caught via banner-absence
check, rebuilt, re-verified. **Anchor on the FRESH binary: `A728EC0B` EXACT** (plumbing
+ f64 fold preserve the default path).

**f64-hypo coherence (banner confirmed; valid 26L runs decisive):** arithmetic @26L =
identical to reference; instruction @26L = **diverges at #3 + repetition loop forming**;
gate0 @25L (void config) = the all-fast degenerate draw exactly + non-sequitur.
**Coherence FAILS -> per owner rule: no shippable candidate, default stays bit-exact,
no ADR-0006.** The f64 fold fixed KL (1.43->0.590) but not greedy stability — ~1e-7
reorder noise still flips near-tie argmaxes (3/4 prompts). **Conclusion: greedy
coherence is unreachable with reorder-tolerant kernels at the current perturbation
scale; bit-exact remains the only stable coherent configuration.** Notable: the 25L
degenerate draw reproduced the Step-2 all-fast 25L draw exactly (attractor).

**Final gates:** suite 17 blocks green, clippy/fmt 0, zero unsafe outside beast-ffi,
frozen 0/0, model untouched, 28 uncommitted files (no commits — not requested).
f64 bandwidth bench: VOID/pending, OPTIONAL (candidate fails coherence regardless).

**N3-2 decision inputs:** (1) no fast-kernel variant passes kernel+G1v2+coherence;
(2) HC-config coupling — Step-3 fusion inert under HC-CPU standard, HC-GPU+fusion
anchor-proven, pre-fusion 0.74x regression cause likely eliminated; (3) dense phase was
never GPU-bound (~94 ms GPU slice of ~967-1436 ms; routed experts ~60% wall; spill CPU
~64 ms/layer) -> N3-2 = routed-expert AVX-512 VNNI + DDR5 slabs + HC-config +
residency strategy; (4) attach test budget-driven under VRAM exhaustion (graceful-skip
candidate).

### N3-1 Item 3 (2026-12-22) - precision investigation: f64 fold = strongest lever (KL 0.999->0.590); hypothesis mechanism contradicted; coherence DEADLOCK-blocked; no candidate shipped

**Pinned config reproduces the failure byte-exactly** (all-exact KL 0.436218; all-fast KL
1.430176 / capture `934B3612...`). **Per-format plumbing** (`BEAST_NATIVE_FAST_FORMATS`
list wins over global; `kernel_mode_for` at 4 dispatch sites) + latent stub-import fix.

**Bisection (valid 26/40 only):** F32-only **inert** (0.42); owner-hypothesis combo
{Q8_0,Q6_K,Q5_K}fast+{F32,BF16}exact = **0.9993 razor-thin PASS**; all-fast 1.430 FAIL.
5 configs VOID (Deadlock co-tenant ~21:10, 99% util, shrink 26->25 fired correctly; user
process not killed). **Q5_K inert by construction** (blk.27-39 = spilled at 26L; capture
byte-identical to all-exact). **Mechanism CONTRADICTED:** discrete-decision formats are
inert; **quant-format reorder noise drives the drift** (compound accumulation) — the
quant-only f64 fold dropping KL 0.999->0.590 corroborates.

**f64 outer-block fold** (fast Q8_0/Q6_K/Q5_K; inner dp4a untouched, pure DADD,
`__double2float_rn` fold, tree-reduce f32): diff coordinator-reviewed clean; n22 PASS
(parity ~1e-7 unchanged — benefit is end-to-end); regs +3-5, **zero spills**; exact pack
byte-identical. **f64-hypo: KL 0.590016 PASS comfortable** (cosine 0.9925).

**Verdict:** NO fully shippable candidate — coherence unverified (all replay2 blocked by
Deadlock; the "~90 min prefill" claim contradicts the coordinator's observed 65-72 s
prefill walls -> infeasibility is Deadlock-induced, not structural). **f64-hypo = leading
candidate pending coherence.** Default stays bit-exact; no ADR-0006; anchor preserved by
construction (fresh replay2 SHA re-run pending). Workspace: clippy/fmt 0; 1 suite failure
= attach test under Deadlock VRAM exhaustion (not a regression; clean re-run pending).
Sanity prompts created (`scripts/native/sanity-prompts/`, 3 files). Pending (idle GPU):
coherence matrix ~8 runs ~20 min, anchor SHA, suite re-run, f64 bandwidth bench.

### N3-1 Step 3 (2026-12-22) - Fused GPU-resident dense decode: implemented + verified; <50 ms/tok MISSED (structural); HC-config coupling found

**Design:** 5 sub-blocks/layer + head (A+/A2/B/C1/C2-overlap/head); 101 blocks/token @20L
vs 375 gemvs (750 blocking copies) = **-87% round-trips**; one async stream + per-input
pinned slots + grow-only device pools; **batched launches, NOT graphs** (launch overhead
8.5 us ~ 1%; pointer-baking vs pool realloc; WDDM fragility). **No new device kernels** —
all elementwise stays CPU (bit-exact by construction). A/B: `BEAST_NATIVE_NO_GPU_FUSED=1`.

**Anchor:** `A728EC0B` EXACT pre/post-change across 20/21/24/25/26L + legacy control +
certification (26L no-flags = 131 blocks, fusion active). Two real bugs caught by the
anchor mid-development (n_comp hoisting; pinned H2D race) — fixed.

**Bench (Godot co-tenant all session, interleaved medians, 0 voids):** CUDA-side exact
94.1->84.1 / fast 52.2->41.3 ms/tok (**-10 consistent, 12/12 pairs**); H2D -23% (input
sharing); d2h/calls identical; wall deltas NOT attributable (noise) — flagged honestly.
Side-stream wait 741 us/block vs legacy 217 us (WDDM eats the count win); stream-0 worse
(reverted); event-poll ~= blocking (kept on principle).

**<50 ms/tok: MISS — structural:** dense phase = spill-layer CPU work (~64 ms/layer x
spill count; 20L residual ~1.28 s of 1.37 s). The GPU-resident slice was only ~94 ms of
the ~967-1436 ms dense phase all along — **the phase was never GPU-bound**; the target's
premise was wrong. Exact slice 84.1 ms (head 7-8 ~= standalone floor), fast 41.3.

**Coordinator verified:** anchor EXACT (HC-CPU default run); clean-GPU A/B @20L HC-GPU:
blocks=708=101/forward, H2D 347->333 MiB (decode -23% confirmed), d2h/calls identical;
workspace 17 blocks green (new `n3s3_fused_stream`: fused==legacy bit-for-bit both
modes), clippy/fmt 0; bench CSVs/harness/anchor errs inspected.

**FINDING — HC-config coupling (N3-2 owner input):** `layer_fusion_ready` disqualifies
layers when `BEAST_NATIVE_NO_GPU_HC` — **fusion inert under the historical HC-CPU
standard**; bench+cert ran HC-GPU. Anchor holds in BOTH. HC-CPU origin: N2-2 Step-2
"HC-on-GPU 0.74x regression @nt=8" — PRE-fusion (extra syncs; now folded into sub-blocks).
Reference-config decision = owner input for N3-2. Fast-greedy is config/residency-
dependent; pre==post-change fast invariant holds per-condition.

### N3-1 Step 2 (2026-12-22) - fast pack restored (dual-pack) BUT G1v2 e2e FAILED coordinator verification; owner: revert default to bit-exact, fast opt-in; flake fixed (Item 1 done)

**Step 2 (sub-agent):** dual pack in `bn_cuda.cu` — FAST (dp4a+bsums, reconstructed
from `variants/bn_cuda_step1fast_diag.cu` + optimization levers) + EXACT (anchor pack);
ABI mode param; shared non-FMA nearest_int. **Kernel gate PASS** (max_rel <=2.1e-6 all
formats, cosine 1.0). **Bandwidth @1860 MHz:** Q6_K 300.8 (-12% vs 342 target — honest
miss, original lost), Q8_0 295.2, Q5_K 338.4 (over), BF16 409.7 (over), F32 411.9;
**0-byte spill**; 2.5-3.2× bit-exact.

**Coordinator verification — G1v2 e2e FAIL (deterministic, 2/2 runs, capture SHA
identical):** KL_sym **1.430 > 1.0** (cosine 0.9907 pass; exit 1). Sub-agent's PASS
(KL 0.212) + empty-text coherence run = **intermediate binary state, non-reproducible**.
**Diagnosis: compound chaos** — fast-vs-baseline capture PASS (KL 0.466 ~= baseline's own
vs-oracle 0.436); two independent reorder draws compound past the single-draw bound;
kernel gate proves per-kernel correctness. **Coherence FAIL (reproduced):** fast gate0
gen-8 = `"Also, write a short note on"` (non-sequitur, no code); gen-32 = repetition loop
forming. **Flag/fallback verified:** `--bit-exact` SHA `A728EC0B` exact + coherent.

**Pre-existing flake found:** `stream_prefill_prototype_smoke` strict overlap-timing
assert (~3% real margin vs 1050-1860 MHz clock swing) — 2/2 suite-load fails, solo pass.
Not a Step-2 regression.

**OWNER DECISION (Option 1):** default back to bit-exact; fast via `--fast-kernels`
(Step-3 benchmarking); bounded precision investigation after Step 3 (per-format
bisection; outer-block f64/Kahan fold); NO ADR-0006/default change unless a variant
passes kernel+G1v2+coherence; STOP after 3 items for N3-2.

**Item 1 DONE + verified:** BIT_EXACT global default true; `fast_kernels_by_env`
(BEAST_NATIVE_FAST_KERNELS); parity `--fast-kernels` (banner); n22 pins FAST explicitly;
strict overlap assert -> `#[ignore]` bench test (correctness stays in suite).
**Verified:** default no-flags SHA `A728EC0B` EXACT + coherent; `--fast-kernels` greedy
identical to pre-revert fast runs; clippy/fmt 0; suite green (16 blocks, confirm re-run).

### N3-1 Step 1 (2026-12-22) - G1v2 gate (ADR-0005) operationalized + WDDM hardened (N3-C) + hygiene — verified

N2-2 + Milestone N2 APPROVED/CLOSED by owner. N3-1 Sprint began (3 bounded steps -> STOP for N3-2).
**Step 1 = ADR-0005 (G1v2 gate) + WDDM hardening (N3-C) + hygiene.**

**ADR-0005 written (coordinator):** splits the gate — **kernel-level STRICT** (fast kernels match
`matmul.rs` max_rel <=1e-5 / cosine >=0.999999 / zero NaN/Inf / exact non-FMA `nearest_int`) +
**end-to-end CHAOS-TOLERANT** (cosine >=0.985, zero NaN/Inf, low KL/bounded drift, coherent replay2;
the ADR-0004 overlap>=0.6 / delta<=4.0 hard-fail RETIRED to informational — it was near-tie roulette
that forced the N2-2 bit-exact collapse). `--bit-exact` kept as a debug/bisection mode.

**G1v2 implemented** (`beast-check oracle.rs`/`cli.rs`): cosine_min 0.97->0.985; new gated
`window_kl_sym` (symmetrized KL over shared top-k, bound `kl_max=1.0`, nt>=8); overlap/delta demoted
to informational; `--bit-exact` + `--kl-max` flags. **KL calibration (measured):** oracle-internal
chaos <=0.092; engine-vs-oracle nt=8 baseline (3.177/0.9927) KL 0.436; worst cached nt=8 pair
(4.425/0.994) KL 0.475; nt=1 drift 3.006 -> threshold 1.0 = >=2.1x worst chaos pair, ~10x oracle
floor, far below defect scale. **Kernel gate tightened** (`n22`): max_rel <=1e-5 / cosine >=0.999999.

**WDDM hardening** (`gpu.rs`): conservative headroom `max(1 GiB, free/4)`; **post-upload verify +
`shrink_release_plan`** (releases trailing layers until scratch reserve restored — structurally
prevents the N2-2 co-tenant OOM); `--gpu-dense-layers` + env override; NVML deliberately skipped (no
clean FFI); release hook intact. Field proof (co-tenant ~1.1 GiB): 7154 free -> 1.75 GiB headroom ->
**26/40 layers = 5.044 GiB** (old 32/5.878 OOM'd) -> post-upload free 1357-1446 MiB, no OOM.

**Hygiene:** `#![forbid(unsafe_code)]` added to beast-check; N2-2 lib-test flake NOT reproducible
(2 more green full-suite runs under co-tenant) — co-tenant-induced, documented not chased.

**Coordinator verified:** G1v2 live demo (baseline PASS cos 0.992659/KL 0.436218; **demotion demo PASS
with delta 4.425 > old 4.0 bound, now informational**); workspace green (16 ok blocks); clippy/fmt 0;
beast-check forbid attribute; **engine parity GPU-ON replay2 SHA `A728EC0B...` EXACT** (after ONE
transient co-tenant crash — dump missing, clean re-run exact; new 26-layer budget active).

**ENV FLAG: python co-tenant active (9 procs, GPU ~1151 MiB / 5% util)** — caused the transient
parity crash + the N2-2 flake. Step 2/3 TIMING benchmarks need an idle GPU (sub-agents verify
nvidia-smi + void contaminated runs; owner may close python for clean timing).

### N2-2 Step 3 (2026-12-22) - Standalone streamed-prefill GEMM prototype BUILT + overlap PROVEN; engine untouched (parity SHA exact); N2-2 COMPLETE

Owner Option 1 (proceed to Step 3, keep dp4a pack; Godot closed). Built the **standalone
double-buffered streamed-prefill prototype** (`native/cuda-sm75/bn_stream.{h,cu}` + beast-ffi
`StreamSession`) — **NOT wired into the engine** (throughput prototype; parity is N3).

**Pipeline:** Stream A `cudaMemcpyAsync` pinned H2D of expert-sized blocks into 2 alternating device
staging buffers || Stream B per-block: wait H2D event -> BN2B dequant-to-FP16 kernel -> `cublasGemmEx`
FP16x FP16 -> FP32-accum (`CUBLAS_COMPUTE_32F`, the N2-0 31.5-TFLOPS idiom). Shapes K=5120 N=2304
(real routed-expert dims), M in {128..2048}. cuBLAS delay-loaded (pinned v13.5, never v13.1) to keep
the static-cudart "tests-run-anywhere" design.

**Gates (sub-agent clean run; coordinator re-verified parity + workspace):**
- **G-3a Stream A H2D: PASS** — pipeline block (28 MiB) **10.29 GB/s** (>=10 of 12.37 ceiling);
  sustained **13.04-13.09**; honest miss IQ2_XXS-slab x8 (17.6 MiB) 9.12 (small-total variance).
- **G-3b Stream B GEMM: PASS on median** — **26.77 TFLOPS** (>=20 of 31.5); M=2048 **31.17 (99% of
  ceiling, TC confirmed)**; honest miss M=128 14.69 (small-M latency + bimodal cuBLAS).
- **G-3c overlap PROVEN** — overlapped ~= max not sum (**ovl/max 1.03-1.10 for M>=512**); M=2048 the
  28 MiB DMA hides behind 12.4 ms GEMM (~0.36 ms ramp exposed); nonzero checksums, dma-exact,
  **zero VRAM spill** (~55x headroom).
- **G-3d workspace: green** (coordinator re-verified: full suite 0 failed, clippy/fmt 0, zero unsafe
  outside beast-ffi, frozen clean). **Engine parity intact — coordinator re-verified GPU-ON replay2
  SHA `A728EC0B...` EXACT** (engine src never edited; prototype never called by engine).

**Honest flags:** first bench run VOIDED (transient GUI burst) — clean re-run matches an independent
TEMP sweep (31.17 vs 30.75). **A python co-tenant appeared AFTER the clean window** (GPU 18%/1089 MiB
vs 9%/773 idle) — caused ONE intermittent beast-native-lib test flake that did NOT reproduce across
3 subsequent runs (workspace green, gpu:: 10/10 x2, parity exact) => co-tenant-induced, not a
regression; flagged for N3 to identify/fix. **N3 levers surfaced:** small-M batched/grouped GEMM or
persistent kernels; 3-deep prefetch / CUDA graphs to shrink the overlap ramp; fused dequant+GEMM or
resident weights to remove the 82 us/block dequant.

**N2-2 COMPLETE (Steps 1+2+3 + dp4a follow-up).** The three N3 carry-forward items (N3-A
CUDA-graphs/GPU-resident layer execution, N3-B G1-gate review, N3-C WDDM VRAM hardening) are logged
in PLAN.md for the N3 design review. **STOPPED for owner N2-2 closeout + N3 kickoff.**

### N2-2 Step 2 (2026-12-21) - Resident GPU dense-stack wiring LANDED + G1 PASS, but bit-exact kernel rewrite collapsed dense to ~8.5 GB/s (hybrid ceiling NOT achieved) -> dp4a-bit-exact speed probe delegated

Owner approved Step 1 (locked the parity-verified zero-spill pack; waived the narrow Q8_0 307 /
Q5_K 277 misses; logged the 16-elem-per-lane Q8_0 idea as optional N3 polish) and authorized
**Step 2: resident GPU dense-stack wiring** (attention projections + shared experts + router + HC +
output head onto the RTX 2070, routed experts stay CPU, KV stays DDR5).

**Wired:** new `WeightSource::gpu_dense()` seam — resident-weight GEMV skips the CPU byte-read
(H2D x -> on-device activation quant -> resident-weight gemv -> D2H y, pooled scratch). `gpu.rs`
(NEW): GpuDense VRAM budget (cudaMemGetInfo, >= 1.0 GiB WDDM headroom + 64 MiB scratch, uploads
output.weight first then contiguous L0..n, auto-spills the rest), per-component env switches,
refcounted `DeviceTensor` + release hook. beast-ffi gained the memory ABI + DeviceTensor (all unsafe
confined there).

**THE FINDING (parity wall):** the Step-1 **fast** (reorder-tolerant) kernels **FAIL G1 when wired**
— all-GPU Stage 1 gave delta 4.133 > 4.0 and HC-only/shexp-only broke overlap at 0.55 < 0.6. Root
cause: (a) nvcc FMA-contracted `iscale*x+magic` in `nearest_int` -> 1-ulp `qs` flips on real
activations; (b) fundamentally, **G1 overlap (>=0.6) is too tight for f32 reorder** — the oracle's
top-k window has near-ties with ~1 member of margin (CPU baseline 0.65), so ~1e-7 logit perturbation
flips members. The sub-agent **rewrote the whole pack BIT-EXACT vs `matmul.rs`** (no FMA contraction,
exact wrapping-i32 `aux32[8]`+`sumi`, sequential f32 fold in matmul.rs order) -> GPU-ON bit-identical
to CPU.

**Coordinator independently verified:** GPU-ON `replay2 --incr` SHA256 `A728EC0B...` EXACT; G1 ON
(replay1 nt=8) PASS `3.177136/0.65/0.992659` (== CPU baseline); GPU-OFF SHA `A728EC0B` (fallback
unperturbed); VRAM `n_gpu_dense_layers=32/40`, 5.878 GiB pinned, 8 spilled, 1.00 GiB headroom;
workspace green (16 ok blocks, clippy/fmt 0, zero unsafe outside beast-ffi, frozen clean).

**Speedup (spot-checked nt=8 prefill 17.8s ON vs ~22-24s OFF): end-to-end 1.2-1.8x**; dense stack
2.8-4.8x faster than CPU, BUT dense = 688 ms/tok (nt=1) = **35x above the ~19.6 ms/tok floor**
(~8.5 GB/s effective) — the bit-exact SCALAR kernels are slow + ~590 gemv calls/tok. **Routed experts
dominate (68-82% of runtime) = N3's AVX-512 target, which faces the same bit-exact constraint.** HC-
on-GPU is a 0.74x regression at nt=8 (<=0.7%, flagged). **Hybrid 16.45 tok/s ceiling NOT achieved**
(it assumed dense ~431 GB/s; bit-exact dense ~8.5).

**Follow-up (owner Option 1, delegated):** the bit-exactness forced scalar (slow) kernels — **can a
`__dp4a`-vectorized kernel be BOTH bit-exact AND fast?** Integer int32 sums are associative (parallel
warp `__dp4a` == matmul.rs int32); only the f32 fold is order-sensitive, kept at matmul.rs order at
the BLOCK BOUNDARY (lane 0 `__shfl_sync` + sequential `__fadd_rn`). Bounded pass, G1-gated:
>=240 GB/s Q6_K/Q8_0 + bit-exact SHA + G1 -> ship + Step 3; <180 -> STOP. Plus a Task-1 diagnostic
(nearest_int-fixed reorder-tolerant pack -> G1) to separate qs-flips from f32-reorder for N3 TC prefill.

**dp4a-bit-exact pass RESULT (owner Option 1, verified by coordinator): STOP branch.** Task-1
diagnostic: with `nearest_int` fixed, **pure f32-fold reordering alone still breaks G1** (delta
4.099 > 4.0, overlap exactly 0.60 — near-tie theory confirmed); N3 TC-prefill needs a bit-exact fold
or a G1-envelope decision. Task-2 dp4a-bit-exact Q6_K/Q5_K/Q8_0 (parallel-warp `__dp4a` exact int32 +
block-boundary sequential `__fadd_rn` fold, HC-on-CPU): **parity VERIFIED** (bit-exact SHA `A728EC0B`,
G1 `3.177136/0.65/0.992659`, `-Xptxas -v` 0 spills 44/50/46 regs; workspace green — the sub-agent's
flagged "IQ2_XS dequant-golden" failure does not reproduce, transient flake). **Auto-decide: STOP** —
L2-flushed standalone Q6_K **94.8** / Q5_K **99.3** (< 180), Q8_0 **271.9** (>=240; bit-exact+fast only
for Q8_0). **Key findings:** (1) bit-exact+>=240 coexist only for Q8_0; Q6_K/Q5_K per-lane exactness
forces a lane-major gather (shared transpose + per-block `__syncwarp`) costing more than scalar on big
shapes — unprobed levers (shfl hand-off / warp specialization / TC mapping) are the N3 direction.
(2) **Wired dense is per-call-overhead-bound, NOT kernel-bound** (883 ms/tok nt=1 from 527-4269 sync
gemv calls/tok) — the N3 dense lever is batching/pipelining (CUDA graphs / fused quant+gemm / pinned
staging), not faster GEMV. (3) dp4a is **1.77x faster than Step-2 scalar wired** despite losing
standalone big-shape. **Pack KEPT on dp4a** (owner). Godot co-tenant contaminated some timing runs
(flagged, not fabricated); Step-2 VRAM-budget robustness caveat (cudaMemGetInfo over-read under
co-tenancy -> OOM) logged as N3-C. Three N3 carry-forward items (N3-A CUDA-graphs/GPU-resident,
N3-B G1-gate review, N3-C VRAM hardening) logged in PLAN.md for the N3 design review.

**Step 3 (owner Option 1, IN PROGRESS):** standalone double-buffered streamed-prefill GEMM prototype
(sm_75 TC) — Stream A pinned H2D DMA (>=10 GB/s of 12.37) || Stream B dequant-to-FP16 + cublasGemmEx
FP16-TC/FP32-accum (>=20 TFLOPS of 31.5) on M=128..2048; overlap proof (solo H2D / solo GEMM /
overlapped, >=6 interleaved medians, nonzero checksums, zero VRAM spill). NOT wired into the engine.


### N2-2 Step 1 (2026-12-21) - sm_75 dense GEMV pack BUILT + parity-verified, but bandwidth gate MISSED (2.6x Q6_K redesign still < 320) -> dormant, handed back

Owner approved N2-1 closure (Steps 1+2 landed; Step 3 AVX-512 deferred to N3) and authorized
**N2-2: RTX 2070 sm_75 CUDA dense-stack decode pack + streamed prefill prototype** (three bounded
steps). This is Step 1: standalone dense quant-GEMV kernels + ceiling gates, before any wiring.

**Built:** `native/cuda-sm75/{bn_cuda.h,bn_cuda.cu}` (nvcc 13.5 `-arch=sm_75`, CUDAToolkit_ROOT
pinned v13.5) — dense quant-GEMV for the 5 VRAM-resident formats (Q8_0/Q6_K/Q5_K/BF16/F32), each
reproducing `quant/matmul.rs` (the G1-verified oracle port) per-format activation quantization +
dot (owner carry-forward rule: match the oracle's Q8_K/Q8_0 activation path with integer dots —
NOT fp32/fp16-activation dequant, the N2-1 Step 3 G1 lesson). Exposed via `crates/beast-ffi`
(new `cuda.rs` safe wrapper + a build.rs nvcc step; **static cudart** so there is NO runtime
cudart.dll dependency — `cargo test --workspace` runs on any host, GPU-less degrades to the stub).

**Gates:**
- **G-1a numerical parity: PASS** — `crates/beast-native/tests/n22_cuda_kernels.rs`, all 5 formats
  vs scalar `matmul` on real geometry: max_rel 1.3e-7..2.0e-6 (pure f32-reorder), cosine 1.0,
  top-1 agree, ZERO NaN/Inf. Runs in-suite (static cudart, no DLL).
- **G-1b bandwidth (>= 320 GB/s = 75% of the measured 431): MISS** — `tools/n2-kernels-cuda/
  bench.cu` (device-resident weights, interleaved control->candidate, median-of-8, nonzero
  checksums, GPU idle verified): gated Q6_K output-head [129280x5120] = **29.1 GB/s** vs control
  421 (compute/local-memory-bound). An **element-per-thread Q6_K redesign** (sumf = sum_t partial_t
  re-association; register-resident on-the-fly aux8; 100% utilization; per-warp-coalesced reads)
  lifted it to **75.5 GB/s (2.6x) with G-1a parity preserved** — but still < 320. The kernel is now
  **latency/instruction-bound (~26% ALU utilization), not raw-compute-bound**: 320 needs a
  fundamentally different kernel (Q6_K's per-element-group scale + i16-truncate structure resists
  __dp4a/tensor-core mapping). **75.5 > 58.75 CPU DDR5** -> no longer a regression, just below the
  aspiration. Q5_K not redesigned (17.8 GB/s).
- **G-1c workspace: PASS** — tests green (16 ok blocks), clippy `-D warnings` 0, fmt 0, zero unsafe
  outside beast-ffi, frozen repos clean, model untouched.

**State:** engine at Step-2 (N2-1) parity — the CUDA pack is **DORMANT/unwired** (engine src never
calls it). Bugs found+fixed inline: F32 float4 misaligned-address, Q8_0 __dp4a misaligned int load
(34 B blocks), Q5_K `mins` zero-extension, clippy chunks_exact lint, cudart dynamic->static.

**Owner auto-decide (miss -> hand back): handed back the dormant parity-verified pack + this
measurement for N3 planning.** The kernels are correct + parity-verified; the Q6_K redesign proves
the element-per-thread approach works (2.6x) but sm_75 dense GEMV is bounded ~75 GB/s by
latency/instruction overhead — the hybrid-GPU decode ceiling (16.45 tok/s, which assumes dense
reads near 431 GB/s) is NOT reachable with these kernels as-is. N2-2 Steps 2-3 (wiring / streamed
prefill) pause pending the owner's call: continue optimizing, accept 75 GB/s as CPU-beating-but-
sub-gate, or fold the GPU-dense redesign into N3.

**ADDENDUM — owner Option 2 (dp4a+bsums bounded pass), same day:** the owner prescribed the
bit-parallel `__dp4a` + `bsums` rewrite (the proven llama.cpp sm_75 idiom; un-repacked Q6_K/Q5_K/
Q8_0 hit 350+ GB/s there). A sub-agent rewrote Q6_K/Q5_K/Q8_0 that way (2-byte-aligned u32 loads,
Q6_K `aux8=raw6-32` via dp4a-vs-Q8_K-act + per-16-elem-group `32*bsums[g]` correction, shared-memory
x staging, 8 warps/block 1-warp/row). Coordinator independently verified: **G-1a parity PASS all 5**
(3 parity bugs caught+fixed by the gate during the pass), **`-Xptxas -v` 0 bytes spill** for the
Q6_K/Q5_K/Q8_0 GEMVs, **G-1b L2-flushed (2 stable runs): Q6_K output-head 342 GB/s PASS (29->342,
12x), BF16 380 PASS, F32 410 PASS, but Q8_0 ~305-308 MISS and Q5_K ~275-278 MISS** (sub-agent's
Q5_K 315 did not reproduce). **Owner auto-decide (Q8_0 >= 320 required in both branches): Q8_0 is
the binding miss -> STOP, fold GPU-dense into N3.** Q6_K — the dominant/critical dense GEMV (output
head) — clears 320, and the dp4a+bsums approach is validated; the residual is Q8_0 (~15 GB/s short,
known speculative lever) + Q5_K. Engine stayed DORMANT (Step-2 parity) throughout; workspace green,
frozen clean, no commits. See PLAN ledger 42.

### N2-1 Step 3 (2026-12-21) - AVX-512 kernel pack BUILT + correct, but FAILED ceiling AND G1 gates -> wiring REVERTED; engine safe at Step 2 parity

Owner-sequenced Step 3: standalone Zen 4 AVX-512 routed-expert kernel pack (M=1 GEMV + M=2..8
micro-GEMM, all 6 quant formats, fused dequant -> FMA), ceiling-gated, then M=1 wired + G1-verified.
**Outcome: the kernel pack is numerically correct (G-3a PASS) but FAILED both the ceiling gate and
the G1 parity gate; the wiring was REVERTED (not shipped); the engine is verified safe at Step 2
parity. Path forward = OWNER DECISION.**

**Built:** `native/kernels-cpu/{bn_kernels.c,bn_tables.h}` (Zen 4 `/arch:AVX512`, runtime CPUID
probe, fp32 accumulate, magic-number fp16->f32 dequant bit-identical to `dequant.rs`, generated f32
grid tables via `scripts/n2/gen-kernel-tables.py` from the frozen ggml-common.h with MIT attribution)
+ `crates/beast-ffi/src/kernels.rs` (2nd std-only cl step, own cfg, independent degradation) +
dormant `crates/beast-native/src/quant/gemv.rs` dispatch (scoped-thread row split).

**Gates (sub-agent + independent coordinator verification):**
- **G-3a numerical: PASS** — 7 hermetic tests, all 6 formats x {GEMV M=1, mgemm M=2..8} vs the
  scalar reference: dequant bit-identical by construction, dot FMA-reorder max_rel <=7e-5 /
  max_abs <=2e-3, cosine 1.0, top-1 agreement, ZERO NaN/Inf. (Coordinator re-ran: 7/7 ok.)
- **G-3b ceiling: FAIL** — aggregate **15.69 GB/s (M=1) / 8.41 (M=4)** vs the >=44 GB/s gate.
  Coordinator quiet-system re-run (sub-agent w/ co-tenant idle: 13.44/7.13); per-format M=1
  IQ3_XXS 18.6 / Q2_K 20.9 / IQ2_XS 13.3 / IQ1_S 12.2. **Compute-bound, not memory-bound** — the
  bottleneck is the dequant's per-group scalar grid-index extraction (qs/qh bit-math + 32B grid +
  32B signbit loads per 8 elements), not the FMA dot or memory. The ymm-vs-zmm store-forward
  hypothesis was tested and REJECTED (width-matched ymm was slower). Reaching 44 GB/s needs a
  VBMI-permute register-resident dequant (a substantially larger kernel).
- **G-3c wiring + G1: FAIL -> REVERTED (the headline)** — kernel-ON G1 **delta 4.425 > 4.0**
  (overlap 0.65, cosine 0.993997). Root cause: the fp32-activation kernel design (`const float *x`,
  fused dequant->FMA) **drops the frozen oracle's / Step-2 scalar matmul's Q8_K activation
  quantization** -> +~1.25 nats (3.177 + 1.25 = 4.425). The kernel is NOT buggy (G-3a proves it
  computes sum dequant(w)*x_fp32 to 1e-5) — the deviation is INTRINSIC to fp32 activations; greedy
  decoding amplifies it over 8 steps (kernel-ON replay2 text diverges: "Keep your answer concise..."
  vs the coherent "# Fibonacci with memoization\ndef"). **SPEC-LEVEL FINDING: the "fused dequant ->
  FMA fp32" design (in BOTH the owner Step-3 brief AND the coordinator instruction) is fundamentally
  incompatible with G1, which requires Q8_K activation parity.** Per the task rule (G1 outside
  envelope = FAIL, do not ship), the M=1 wiring was REVERTED (`moe.rs::expert_ffn` back to scalar
  `matmul`, net = Step 2); the kernel pack + gemv.rs dispatch are KEPT dormant/unwired.
- **G-3d workspace: PASS** — tests green (15 ok blocks, +7 step3_kernels), clippy `-D warnings` 0,
  fmt 0, zero unsafe outside beast-ffi (forbid intact), frozen repos clean, model shards untouched.

**SHIPPED STATE INDEPENDENTLY VERIFIED by coordinator:** the default (scalar, reverted) path
reproduces `replay2 --incr --dump-logits` SHA256 `A728EC0B...AEAAC1B22` EXACT + G1 PASS
delta 3.177136 / overlap 0.65 / cosine 0.992659 -> **engine safe at Step 2 parity, NO regression.**

**Hypothetical kernel-ON walltime gain was real but MODEST** (replay2 --gen 8 ~24.5%: 116.5 -> 88.0 s;
nt=8 ~12%: 22.5 -> 20.1 s) — bounded by Amdahl: expert compute is only PART of the forward
(attention/routing/shared/hc/engram/output stay scalar). So even a gate-passing AVX-512 expert kernel
would not be a dramatic win; the real levers remain the hybrid-GPU dense stack (N2-2) + broader
kernel work (N3).

**RESOLUTION (owner, 2026-12-21): Option 1 — DEFER the AVX-512 expert kernel to N3.** N2-1 closes
with Step 1 (append-only KV) + Step 2 (batched async Direct I/O) LANDED and Step 3 recorded as
deferred (engine at Step 2 parity, G1 PASS, SHA A728EC0B reproduced — verified, no regression).
Owner-directed carry-forward notes (PLAN.md issue 20):
1. **N3 AVX-512 expert redesign** must use `Q8_K` activations + AVX-512 VNNI (`vpdpbusd`) + VBMI
   (`vpermb`/`vpmultishiftqb`) — MSVC `/arch:AVX512` covers F/CD/BW/DQ/VL ONLY (evaluate
   `clang-cl -march=znver4` or explicit VNNI/VBMI intrinsics; the Step-3 kernel's `/arch:AVX512`
   build did NOT expose VNNI/VBMI, consistent with its compute-bound dequant).
2. **Carry the `Q8_K`/`Q8_0` activation-parity finding into N2-2's RTX 2070 `sm_75` decode kernels**:
   `__dp4a` integer-dot path (matching the oracle's activation quantization), NOT FP32/FP16-activation
   GEMV — an fp32-activation CUDA kernel would repeat Step 3's G1 failure (delta 4.425 > 4.0).
   The dormant M=2..8 micro-GEMM carries into N3 (natural N4 MTP consumer).

**N2-1 CLOSED + APPROVED (owner, 2026-12-21):** Steps 1+2 landed (append-only KV bit-exact 840->128 s;
async Direct I/O bit-exact + engram 5.5x), Step 3 deferred to N3. Closure gates verified: workspace
tests green (15 ok blocks), clippy `-D warnings` 0, fmt 0, frozen repos clean (beast-engine 9083e4348,
llama.cpp 77d428cd1), gate0 artifacts intact. **Next: N2-2 (RTX 2070 sm_75 CUDA dense-stack decode
pack + streamed prefill prototype).**

### N2-1 Step 2 (2026-12-21) - Batched async Direct I/O expert reader LANDED, BIT-EXACT; G-a conditional

Owner locked the N2-1 sequence (1 -> 2 -> 3). Step 2 replaces the synchronous per-slab pread
(~0.78 GB/s effective) with **batched async overlapped Direct I/O** (`FILE_FLAG_NO_BUFFERING` +
QD8) for routed-expert loads + 48-way overlapped engram reads, FFI-isolated per ADR-0003.

**Components:**
- **C lib** `native/io-c/beast_io.{c,h}` (C17/MSVC): `CreateFileA(NO_BUFFERING|OVERLAPPED)`;
  **aligned-superset staging** (slab offsets aren't 4 KiB-aligned: read `[off&~4095, +round_up)`
  into 4 KiB-aligned VirtualAlloc slots, memcpy out to the caller's unaligned dst); **rolling QD
  window** (prime qd slots, per-completion copy-out + resubmit so the copy overlaps the other qd-1
  in flight); per-slot auto-reset events (nvme_bench's proven idiom); EOF-clamp; **bounded 3x retry
  on a zero-byte-completion anomaly** (intermittent 0-byte+success under some system states; root
  cause unconfirmed, suspected filter-driver/storNVMe; persistent zero = hard error -> engine
  fallback, so correctness never depends on the anomaly being absent).
- **`crates/beast-ffi`** (new workspace member; ADR-0003 §2's ONLY unsafe boundary): **std-only
  build.rs** (vswhere -> vcvars64 -> `cl /std:c17 /O2 /W3 /MD` -> lib; `/MD` explicit fixes an
  LNK4098 CRT clash; non-Windows/toolchain-less -> warn + stub `available()=false`, honest
  degradation). Safe API: `DirectIoFile` (`Send`, **not** `Sync`, `Drop` closes) +
  `read_batch(&[(u64,u64)], &mut [Vec<u8>])` — no raw pointers in signatures. 5 hermetic tests
  (unaligned byte-exact, windowing 32>4, zero-len, error paths, batch==single, alignment==4096).
- **Engine wiring** (beast-native zero-unsafe kept): `WeightSource::read_experts_batch` — default =
  sequential loop (MockW + all existing tests untouched); Engine override = ONE overlapped batch per
  tensor with **sequential fallback on ANY failure** (pre-allocates every output buffer so a partial
  batch can never leak through; `BEAST_NATIVE_NO_DIRECT_IO` env A/B switch). `layer_ffn` = union of
  selected experts (BTreeMap ascending, deterministic) in **chunks of 16** (~58 MiB/tensor-call in
  flight), then the UNCHANGED per-(t,slot) `slot_output` + slot-order aggregation (expert processing
  order is numerically irrelevant — each (t,slot) output depends only on its own slab). Engram:
  `gather_engram_rows_batched` shares plan/sweep/dequant with the sequential seam (all 3 original
  gather tests green); `wired.rs` opens the engram shard's DirectIoFile at **QD48**, batch-first with
  pread fallback.

**Verification (sub-agent + independent coordinator re-run):**
- **G-b bit-exact (HARD gate): PASS** — `replay2 --gen 8 --incr --dump-logits` SHA256
  `A728EC0B...AEAAC1B22` on **4 independent runs** (sub-agent x3 incl. the no-direct fallback run;
  coordinator x1 = 124.9 s). Token #1 = 1004, coherent completion. No fallback eprintlns fired on
  the real model -> the Direct path was active.
- **G-c G1: PASS** — replay1 nt=8 capture metrics IDENTICAL (overlap 0.65 / delta 3.177136 /
  cosine 0.992659, zero NaN/Inf).
- **G-e gates: PASS** — workspace tests green (beast-native 178 +2 ignored incl. 3 new:
  `read_experts_batch_matches_sequential_byte_exact`, `direct_io_slabs_match_pread_byte_exact`,
  `gather_batched_matches_sequential`; beast-ffi 5), clippy `-D warnings` 0, fmt 0, zero unsafe
  outside beast-ffi (`forbid(unsafe_code)` intact), frozen repos clean, model shards untouched.
- **G-a ceiling gate: CONDITIONAL (honestly flagged, not glossed)** — engram QD48 **55,827 IOPS >=
  the 54,376 N2-0 anchor (5.5x the QD1 10,229)**: clean + reproducible (coordinator re-ran). The
  sequential-slab candidate QD8 hit **4.479 GB/s** on the coordinator's canonical re-run (a
  full-speed day — the coordinator's own `nvme_bench` measured **5.286 GB/s** QD8 on the same drive
  minutes apart), which is BELOW the >=4.7 target, +21% vs direct QD1 (3.702), ~= the buffered ctrl1
  (4.571), and ~15% under nvme_bench's aligned-wave protocol. The sub-agent's >=4.7 pass rested on
  supplementary fresh-region runs (4.95 median) under a claimed degraded system state that the
  canonical protocol does not reproduce. Raw: `tools/n2-ceilings/results/io_lib_bench.txt`.
- **G-d walltime: NO dramatic drop** — replay2 --incr 128.1 -> 118-126 s (within noise; no-direct
  was FASTER on one run, 120.8 vs 126.4 s). At the gate0 workload size the engine is **compute-bound**
  (scalar reference forward) and the **page cache already absorbs repeated expert loads**; Direct I/O
  bypasses a warm cache (sometimes slower) and wins on cold/first-pass reads (bench 4.95 vs 3.05
  GB/s), engram random (5.5x IOPS), and larger contexts where the cache can't hold the working set
  (N3 territory). System-state variance (~2x across processes minutes apart) swamps per-run deltas.

**Verdict:** PASS with honest flags — parity + integration are solid (bit-exact x4), the engram
async win is real and reproducible, the sequential-slab ceiling is borderline against the coordinator's
>=4.7 operationalization (the owner's literal gate "benchmark vs the 5.264 ceiling" is met and
reported), and the compute-bound finding confirms **Step 3 (Zen 4 AVX-512 compute kernels) is the
walltime lever at this size**. The async reader is a parity-safe capability + foundation for N3.

**Next: Step 3 — standalone Zen 4 AVX-512 routed-expert kernel pack** (M=1 GEMV + M=2..8 micro-GEMM,
all 6 quant formats, ceiling-gated >=44 GB/s in-RAM vs the 58.75 DDR5 read ceiling, then wired +
G1-verified). Quant census prep done (header-verified, cross-checked vs THEORY.md 146.1 GiB):
byte-weighted priority IQ2_S 41.6% > IQ2_XXS 24.6% > IQ3_XXS 16.6% > IQ1_S 11.3% > IQ2_XS 5.0% >
Q2_K 0.9%; slabs 2.2-4.3 MiB; block geometry 50-98 B / 256 elems.

### N2-1 Step 1 (2026-12-21) - Append-only KV decode LANDED, BIT-EXACT; 840 -> 128 s

Owner approved N2-0 and locked targets (sequence N2-1 -> N2-2), pulling chassis fix #3
(append-only KV) into **N2-1 Step 1** so it is verified bit-exact on pure scalar CPU before any
AVX-512 code lands. N2-1 = three bounded steps: (1) #3 append-only KV, (2) batched async QD8
Direct I/O expert reader, (3) Zen 4 AVX-512 routed-expert kernel pack.

**Step 1 — append-only KV decode (`len < 128`, scalar, BIT-EXACT):**
- Design: `run_forward` split into `run_forward` + `run_forward_at(w, tokens, pos, backend)`
  (identical body; dense path unchanged). `Dsv4State` gained streaming fields — per-layer window
  K / comp rows / topk / cand persist and append across decode steps instead of rebuilding per
  forward. New `build_attention41_step` processes ONE token at `pos == state.n_tokens()`: q/k/v
  projections, window-K F16 append, ratio-boundary comp row pooled from CAPTURED dense prefill
  scratch (s_kv/s_sc — exact bits, not approximation), ragged top-k/cand rows, 1-query attention
  over cached keys. `wired.rs` gains `set_streaming(true)` + continuation/commit rules; engram
  n-gram window from retained token history. `replay2 --incr` + `--dump-logits`.
- WHY bit-exact: `attend_head` reductions are independent per (query, head); at position p the
  incremental key set (window 0..p + comp rows 0..n_comp) is content- AND order-identical to
  dense's last position (n_comp = floor((pos+1)/ratio) is position-pure); masks are pure
  (t,u,pos) functions -> same x vector, same softmax, same accumulation order. Ragged top-k
  widths: dense's invisible -inf picks stay invisible in the consumer mask.
- **Verification (sub-agent + independent coordinator re-run):** dense-vs-incremental logits
  byte-identical (9 forwards x 129280 f32, SHA256 A728EC0B...AEAAC1B22 -> delta exactly 0.0);
  text/JSON identical to dense AND to the N2-0 postfix baseline (token #1 = 1004, coherent
  "# Fibonacci with memoization\ndef"). G1 gate on the correct capture format (replay1 nt=8):
  **PASS with metrics IDENTICAL to N1 close** (overlap 0.65 / delta 3.177136 / cosine 0.992659,
  zero NaN/Inf) -> dense path bit-unchanged by the edit. (Note: replay2's 33-token diag is not
  comparable to oracle-8tok-ref — dense fails overlap 0.35 identically, pre-existing.)
- **Walltime: dense 840 s -> incremental 128.1 s (6.6x)** = prefill 86.3 s + 8 x ~5.2 s steps.
  Steps cost more than the predicted ~3 s because each still routes + reads its 6 experts
  (~2.28 GiB/step at the current synchronous pread rate — exactly what Step 2's batched async
  I/O attacks).
- 5 new unit tests pin the property (incremental_steps_match_dense_bitwise,
  streaming_attention_matches_dense_bitwise, streaming_engram_window_matches_dense_last_row,
  streaming_begin_forward_rejects_desync, incremental_step_rejects_out_of_order_pos).
- Gates: workspace tests 177 -> 182 (+5, 0 failed), clippy `-D warnings` clean, fmt clean.
  Frozen repos clean (beast-engine @ 9083e4348, llama.cpp @ 77d428cd1). Zero unsafe
  (`forbid(unsafe_code)` intact), no new dependencies.

**Next: Step 2 — batched async Direct I/O expert reader** (overlapped QD8
`FILE_FLAG_NO_BUFFERING`, fixing the ~0.78 GB/s synchronous per-slab pread toward the measured
5.264 GB/s SN850X QD8 ceiling; FFI-isolated per ADR-0003, beast-native stays zero-unsafe).

### N2-0 (2026-12-21) - Hardware ceilings MEASURED + chassis fixes #1/#2 LANDED (bit-exact); #3 deferred

Owner approved N1 (closed under ADR-0004 G1 chaos-envelope parity) and authorized **N2-0:
Hardware Ceiling Measurements + Chassis Bottleneck Fixes** (Windows-only; Mac/oMLX untouched).
Two bounded deliverables, then STOP for N2-1 approval.

**Deliverable 1 — hardware ceilings MEASURED** (clears THEORY.md §6 debt; `tools/n2-ceilings/`,
>=6-trial medians, checksums prove real reads/GEMMs, model shards read-only, sm_75 on nvcc 13.5):
- DDR5 **58.75 GB/s read** / 30.34 copy (8 thr pinned 1/physical core, idle host).
- SN850X Direct-I/O: seq QD8 **5.264** / QD1-largeblock ~3.9 / QD1-1MB 2.076 GB/s; random-4K
  QD48 **54,376 IOPS / 0.444 ms / 0.223 GB/s**.
- RTX 2070: device-read **431 GB/s** / D2D 186 / **FP16-TC GEMM 4096³ FP32-acc 31.5 TFLOPS** /
  pinned H2D **12.37 GB/s**. RECONCILIATION: the old "15.75 TFLOPS FP16-TC" was shader-FP16,
  not tensor-core (Turing FP32-acc TC ~half-rate; measured 31.5). Co-tenant caveat: ComfyUI
  (owner workload, not interruptible per AGENTS.md rule 6) ran during the CUDA runs — the GEMM
  plateau 31.5 reproduces across two independent runs, read/H2D stable.
- Mac M4 Pro (273) + Ethernet (110) remain **UNMEASURED** (out of N2-0 Windows-only scope).
- `ceiling.py` re-run (model JSON updated + hybrid section added); THEORY.md §0/§6/§6b updated.
- **Measured ceilings: CPU-only decode 6.60 tok/s vs hybrid 16.45 tok/s** (memory floors).
  No-spec 6.6-7.8 < N3's >=8 gate (DDR5 58.75 < the ~68 threshold §2 flagged) -> **the hybrid
  topology (dense resident on GPU) is the >=8 path**. Prefill random-token floor 51-69 tok/s,
  real-text warm 60-115, compute NOT binding (3.9 s vs 30-40 s I/O). Startup 57 s cold.

**Deliverable 2 — chassis fixes:** #1 + #2 LANDED, both **bit-exact** (parity-preserving):
- **#1 sparse routed-expert reads**: `WeightSource::read_expert` (offset pread of the selected
  expert's contiguous slab; stride = nbytes/n_experts, == expert_matrix's slice) +
  `moe::route_token_router` (router-only) + `layer_ffn` restructured to route-first then read
  ONLY selected experts (Engine + both MockW impls). 148 GB/forward -> ~2.28 GiB at nt=1.
- **#2 row-parallel `matmul`**: scoped threads + disjoint `&mut` sub-slices (split_at_mut),
  `quantize_act` once, per-row reduction order unchanged (bit-identical for any thread count),
  PAR_MIN_ROWS=512 / PAR_MAX_THREADS=8.
- **Parity verified bit-exact**: nt=8 + nt=1 post-vs-pre topk delta **0.0**, G1 gate PASS
  unchanged (delta 3.177 / overlap 0.65 / cosine 0.9927). Workspace tests green, clippy/fmt clean.
- **Walltimes (before -> after)**: nt=1 **98 -> 4.3 s (22.8x)**, nt=8 **145 -> 27.5 s (5.3x)**,
  replay2 --gen 8 **2902 -> 840 s (3.45x)** (#1 applied; coherent + bit-identical generation).
  The replay2 win is the smallest because dense-recompute decode steps at nt=34-41 read a large
  expert union (~200/384), so sparse reads help less than at nt=1/8 — #3 (append-only KV) would
  cut the 8 decode steps to ~3 s each (-> ~110 s total, prefill-floored at 83.5 s). Residual nt=8
  cost = per-pread overhead (~5400 synchronous slab preads, ~0.78 GB/s effective vs drive
  3.9-5.26) -> N3 batched/async-read target.
- **#3 append-only KV decode DEFERRED to N2-1** (issue 19): most complex + parity-riskiest of
  the three; remaining budget could not deeply verify it without risking the parity guarantee.
  #1 alone already gives replay2 a ~12x win; #3 adds ~9x more (-> ~27 s) but is an iteration
  speedup that belongs with the N2-1 kernel loop. Design is settled; revisit at N2-1 start.

**Gates at N2-0 close:** `cargo test --workspace` green, clippy `-D warnings` clean, fmt clean.
Frozen repos clean (beast-engine @ 9083e4348, llama.cpp @ 77d428cd1, both zero-diff). G1 parity
(nt=8) PASS. **STOP — owner reviews measured ceilings + THEORY.md §6b projections to lock the
exact N2-1 (AVX-512) and N2-2 (RTX 2070 sm_75) kernel targets.**

### GATE 0 (N0) - Read-only audit + architecture spec + oracle prep - DONE 2026-12-20 (agent); owner run pending

Deliverables (all written + verified; NO engine code, reference repos + beast-engine untouched):
1. `docs/native/DEEPSEEK41-SPEC.md` - exact tensor + forward-pass contract. Method:
   header-only scan (`scripts/native/gate0-header-scan.py`, pinned gguf-py memmap; data
   never read) -> committed artifacts `docs/native/deepseek41-tensors.json` (1043 tensors /
   279.83 GiB, names+types+shapes+nbytes+shard+abs offsets) + `deepseek41-hparams.json`;
   cross-referenced read-only vs frozen oracle `beast-m5` (`src/models/deepseek41.cpp` 1247
   lines, `deepseek4.cpp`, `llama-graph.cpp`, `ggml-cpu/ops.cpp`) + MacSeek SPEC (1017 build).
2. `docs/adr/ADR-0003-beast-native.md` - pivot ADR (supersedes ADR-0001 as foundation;
   inherits ADR-0002 + the oracle-gate principle): crate layout (beast-native/beast-proto/
   beast-ffi + kernels-cpu/cuda/metal), C ABI FFI, Windows/Mac memory ledgers (header-verified
   byte totals: layers 0-32 = 122.96 GiB, 33-39 = 29.83 GiB, engram 125.89 GiB), raw-TCP
   1-RTT wire protocol (80 KiB hidden up / 503 KiB logits down @ 20 tok/s = ~11% of line),
   why beast-m5 stays frozen.
3. `docs/milestones/NATIVE-ROADMAP.md` - N0..N4 with quantitative gates (N1 oracle parity:
   top-k overlap >= 0.9 / delta <= 1e-2 / 32-token greedy text-exact / dequant bit-exact x11
   formats; N2 ceiling-first kernel packs, sm_75 IQ2-MoE prove-or-reject; N3 >= 8-12 TG /
   >= 100 PP + SSD bytes/token -85%; N4 >= 15-20 TG dspark verify M=4..6 + OpenAI server).
4. `scripts/native/gate0-oracle.ps1` (+ `gate0-analyze.py`, `gate0-header-scan.py`,
   `gate0-prompt.txt`) - owner-run golden capture on FROZEN build-m5, CPU-only single node
   (-ngl 0 -dev CPU; no RPC/Mac/oMLX): Run A llama-bench + LLAMA_BEAST_DIAG/TELEMETRY
   (input ids, top-20 logits, EOS rank/score, NaN/Inf), Run B llama-completion 32-token
   greedy (--temp 0 --seed 42 --ignore-eos), Run C Engram access pattern on captured tokens
   (exact rows/offsets/pages via hash port of deepseek41.cpp:242-280; prev-token ordering
   verified vs llama-kv-cache.cpp:2159-2213), Run D expert_io_phase summaries (M2-3b).
   **-DryRun VALIDATED by agent (DRYRUN-OK, 2 passes); inference NOT launched by agent.**
   Live run requires `-OwnerApproved` (fail-closed exit 2). Est. 12-20 min owner-run.
   Synthetic geometry check passed: 48 rows/token, 176 B/row, 8,448 B/token row bytes,
   33.0M table pages, ~48 distinct pages/token (zero reuse on synthetic random ids).
   `.gitignore` += `artifacts/` (capture output stays out of history).

KEY AUDIT FINDINGS (full detail: DEEPSEEK41-SPEC.md §3/§9):
- **Quant mix differs from every prior assumption**: routed experts = 6-way IQ1_S / IQ2_XXS /
  IQ2_XS / IQ2_S / IQ3_XXS / Q2_K (NO IQ1_M, NO IQ4_NL anywhere); engram table = **Q5_K**
  (176 B/row, 125.889 GiB, shard 6 @ offset 384, 768,022,850 rows) not IQ4_NL; attention
  Q8_0 (layers 0-26) / Q6_K (27-39); shared Q8_0 / Q5_K; token_embd Q8_0; output Q6_K;
  indexer+compressor BF16; router/hc/norms/sinks F32 (router F32-accumulate enforced).
- Per-layer expert quant map + per-stage byte totals in SPEC §3.1/§3.3 (header-verified).
- **llama-bench diag captures RANDOM prompt tokens** (std::rand, unseeded, no srand in tool;
  llama-bench.cpp:2170-2172) but RECORDS them in the diag JSON -> golden replay deterministic;
  `record_diag_greedy_token` has NO caller in beast-m5 (greedy array always empty) -> greedy
  golden = Run B text capture.
- Engram mechanics confirmed: hash = rolling u64 xor of token_map'd n-grams (4-gram, 24 heads
  per layer, layers 1+14), inject via engram_kv Q6_K [6144->25600] + copysign-sqrt gate;
  gather batch-prefetched via PrefetchVirtualMemory (llama-mmap.cpp:1065-1127) before first
  graph split; engram_kv/gate (0.24 GiB) resident, only the table is paged. Paging floor:
  ~48 random 4K pages/token (empirical cross-check = Run D).
- compress_ratios array is 43 entries for 40 layers (trailing zeros unused); ctx_length
  1,048,576; size_label 748B-A16B; dspark drafter = separate 7.43 GB GGUF (arch dflash),
  deepseek41 refuses in-graph MTP (deepseek41.cpp:223-226).
- Model shards now COMPLETE on disk (6/6, download finished; no .lock) - M1 precondition met.

Frozen/untouched verified at session end: beast-engine clean @ beast-m5 `9083e4348`;
llama.cpp clean @ `77d428cd1`; MacSeek/splash/Strata untouched; ggml-cuda.dll not rebuilt.

NEXT: owner runs `scripts/native/gate0-oracle.ps1 -OwnerApproved` (clean shell), reviews
`artifacts/native/gate0/gate0-summary.md` + engram floor numbers, then approves N1
(NATIVE-ROADMAP.md). Until then: no engine code (AGENTS.md milestone-gate rule).

## Previous state (pre-pivot): M2 COMPLETE; M3 COMPLETE + CLOSED (Win + Mac); M4 COMPLETE (TG 2.16 winner -ngl 8 -ts 0,1); M5 PREP COMPLETE - beast-m5 rebased onto upstream 5079a972 (#35028 NemoChonk + #35052 MTP present), build-m5 gates green; M6 PLANNED (docs/milestones/M6-PLAN.md - now superseded as primary path by ADR-0003)

**M2 COMPLETE** (archive: docs/milestones/M2-COMPLETE.md). M2-3c ACCEPTED
(native 6cc818f36 / runtime d36d74c); Physics Gate = **STRONG GO** (40 GB
hot-expert cache → 86% hit, 64 GB → 97%, 90 GB → 100% of task working set;
conservative lower bounds). **M2-4 (CPU/GPU overlap) DEFERRED** on telemetry:
sync_wait < 3% of wall time (§2a-decode 49.3 ms of ~155 s; §2b 398.5 ms of
~13 s) — the bottlenecks are RPC RTT (60% of §2b) + SSD expert paging, not
compute overlap. **M3 (worker-local model loading) — design in docs/milestones/M3-PLAN.md;
increments 1-5 ALL DONE - M3 COMPLETE and CLOSED on both platforms.**
Owner-verified 2026-12-18: Mac Metal build of `beast-m3` @ `10141c020`
(ggml-rpc-server, test-beast-m3-loopback, llama-cli) succeeded cleanly on the
first try — the macOS-arm64 portability constraints held. M4 (graph-split
convergence / RPC hop elimination) audit + plan:
`docs/milestones/M4-PLAN.md` (PLAN ONLY, awaiting architect review; no engine
code touched). M2-3c detail follows as history.

### M3 status (worker-local model loading)

Goal: RPC workers load their assigned tensors from local GGUF shards instead of
multi-minute TCP `SET_TENSOR` uploads. Client/coordinator owns the authoritative
`(name, nbytes, sha256)` manifest; each worker scans its own `--model-dir`; a
worker verifies nbytes+sha256 before accepting a local read, else clean
`status=1` -> client falls back to `SET_TENSOR` (zero silent corruption).

- **inc 1 (protocol)** native `beast-m3` @ `d06d348d8` — ACCEPTED:
  `RPC_CMD_LOAD_TENSOR` (=25), `RPC_FEATURE_LOCAL_LOAD` (1<<1) HELLO bit,
  `rpc_msg_load_tensor_req/rsp`, proto 12.1.0. Old workers/clients unaffected.
- **inc 2 (worker)** native @ `17a9668ad` — ACCEPTED: `ggml-rpc-server
  --model-dir`, GGUF-header scan -> `{name->(shard,offset,nbytes)}` (smoke: 1043
  tensors / 6 DeepSeek shards), `LOAD_TENSOR` handler (nbytes+SHA-256 verify,
  `set_tensor_hash` write path), vendor `sha256.c` into ggml-rpc.
- **inc 3 (client divert + telemetry)** native @ `f75b986d4` — ACCEPTED:
  `beast_manifest()` (lazy `LLAMA_BEAST_MANIFEST` .tsv, off by default),
  `rpc_try_local_load()` divert in `ggml_backend_rpc_buffer_set_tensor` +
  `..._set_tensor_async` (before hash cache); additive
  `load_tensor_hits/misses/local_bytes_loaded` in `rpc_summary`. M2-1 loopback
  24/24 (divert inert without a manifest).
- **inc 4 (Rust manifest builder + M3 telemetry ingestion)** runtime `master` —
  DONE this session (see below).
- **inc 5 (C++ protocol loopback harness + `beast-m3.bundle`)** native
  `beast-m3` @ `10141c020` — DONE (see below); bundle regenerated + verified.

### M3 increment 4 (Rust ONLY, runtime `master`) — DONE

`beast-check` gained (zero `unsafe`, ADR-0002 honored):
- **`beast-check manifest` subcommand** (new module `gguf_manifest.rs`): accepts
  a GGUF file or a directory of `*.gguf` shards (deterministically sorted);
  parses the GGUF v2/v3 header directly in Rust (magic check, metadata KV skipped
  cleanly while capturing `general.alignment`, tensor infos read, alignment-padded
  `data_offset`); per-tensor `nbytes = type_size*(ne0/blck)*ne1*ne2*ne3` from a
  `(blck,type_size)` table extracted from the built `ggml-base.dll`
  (`gguf_type_table.rs`, 144 types); tensor bytes streamed in 4 MiB chunks into
  SHA-256 (constant ~4 MiB RAM for ~300 GB models); stored offsets cross-checked
  against recomputed cumulative padded sizes (fail closed). Emits
  `<prefix>.beast-manifest.json` (version, shards, tensor_count,
  total_tensor_bytes, per-tensor `{name,shard,offset,nbytes,sha256}`) +
  `<prefix>.beast-manifest.tsv` — the exact `beast_manifest()` contract
  `<sha256_hex>\t<nbytes>\t<name>`, `\n`, no header, lowercase hex. Output
  alongside the model or via `--out-dir`/`--out-prefix`.
- **M3 telemetry ingestion** (`telemetry.rs`): `rpc_summary` deserialization
  extended additively with `load_tensor_hits`/`load_tensor_misses`/
  `local_bytes_loaded` (parsed via `i64f`, default 0 -> 100% backward compatible
  with all M2 captures); surfaced in `rpc_benchmark_summary`; two sanity checks
  added (`hits>0 => local_bytes_loaded>0`; `hits==0 => local_bytes_loaded==0`).
- NOT run on the 280 GB DeepSeek shards this increment (verified via synthetic
  single/multi-shard GGUF tests incl. F32/F16/Q4_0/Q8_0/IQ2_XXS + alignment
  padding + custom alignment). End-to-end CLI smoke: manifest sha256 matched an
  independent .NET SHA-256 of the tensor bytes exactly.
- Tests: `cargo test -p beast-check` = 160 passed (148 lib incl. 12 new + 10 e2e
  + 2 functional), 0 failed; `cargo clippy --all-targets -- -D warnings` clean;
  `cargo fmt --check` clean; M2-0 fixture 15/15 unchanged; `beast-engine`
  (`f75b986d4`) + `llama.cpp` (`77d428cd1`) untouched.

### M3 increment 5 (protocol loopback + bundle) - DONE

Native `beast-m3` @ `10141c020` (guard + harness); runner script in runtime
`scripts/m3/validate-loopback.ps1`:
- **Edge-case guard** (`ggml-rpc.cpp`): `rpc_try_local_load` now receives the
  write offset and refuses to divert any partial write (`offset != 0`) -
  LOAD_TENSOR is whole-tensor only (worker materializes at buffer offset 0), so
  partial writes always take SET_TENSOR even if size coincidentally equals the
  manifest nbytes. Both divert sites pass the offset.
- **Loopback harness** (`tests/test-beast-m3-loopback.cpp`, C++17, public
  ggml/ggml-rpc API only, macOS arm64 portable - zero platform code):
  `--emit-fixtures` writes a minimal valid GGUF v3 (F32 64 B + Q4_0 72 B +
  F32-2d 96 B, alignment 32) + worker-dir variants (hit / tensor-missing /
  one-byte-corrupt); `--client` drives the real RPC transport (sync
  `set_tensor` + async `set_tensor_async`), reads back via `get_tensor`,
  byte-compares. Built via `llama_build` when GGML_RPC=ON (not a ctest -
  needs a spawned server).
- **Runner** (4 scenarios vs real `ggml-rpc-server` processes over loopback
  TCP; manifest produced by the REAL increment-4 `beast-check manifest`;
  telemetry validated with `beast-check telemetry`; cleanup even on failure):
  - S1 zero-wire hit: readback 3/3 byte-identical; `load_tensor_hits=3`,
    `misses=0`, `local_bytes_loaded=232`; LOAD_TENSOR req=3; **SET_TENSOR
    req=0, SET_TENSOR_HASH req=0, tensor_upload_bytes=0**; issues [].
  - S2 missing-tensor fallback: `misses=1`, SET_TENSOR req=1, readback 3/3.
  - S3 wrong-hash corruption fallback: worker logged "tensor 't.b': sha256
    MISS (local bytes differ from manifest) -> fallback"; readback matches the
    CLIENT's clean bytes (zero silent corruption); `misses=1`.
  - S4 old-worker compat (server without --model-dir): HELLO omits
    RPC_FEATURE_LOCAL_LOAD; `hits=0 misses=0`; LOAD_TENSOR req=0; SET_TENSOR
    req=3; readback 3/3.
- **Regressions**: M2-1 loopback 24/24; M2-0 fixture 15/15; `cargo test -p
  beast-check` 160/160; build clean (ggml-rpc, ggml-rpc-server,
  llama-completion, llama-fit-params, test-beast-m3-loopback); ggml-cuda.dll
  FROZEN (timestamp 2026-12-18 11:58:53 + sha256 502d0570...82b855 unchanged);
  llama.h / ggml includes untouched; reference llama.cpp untouched.
- **Bundle**: `C:\Beast\beast-m3.bundle` regenerated (`77d428cd1..beast-m3`)
  + `git bundle verify` clean.

### M4 (placement policy & split/RTT elimination) - COMPLETE (live sweep verified 2026-12-18)

Plan approved by architect (`a817938`); ROADMAP reframed per ratification
(M4 = placement policy/split-RTT elimination, M5 = spec decode + serving,
M6/M7 = per-node hot-expert caching on the audited moe-cache hooks, M8+ =
hardening backlog).

- **Native** `beast-m4` (from `beast-m3` @ `10141c020`): AppleClang
  zero-warning cleanup - `ggml-rpc.cpp` `beast_manifest()` leaked-heap static
  (no exit-time destructor), `rpc_msg_load_tensor_req` full brace-init,
  `llama-beast-expert-telemetry.cpp` tautological `t->name == nullptr`
  (fixed `char[]`) replaced with `t->name[0] == '\0'`. Windows build clean
  (5 targets, zero warnings); M2-1 24/24; M3 loopback 4/4; ggml-cuda.dll
  frozen; llama.h untouched; beast-m2/beast-m3 frozen.
- **Runtime** (`beast-check`, zero unsafe):
  - `anatomy` - per-token splits/transitions/RPC0<->CPU bounces/transfer
    counts (GET/SET/GRAPH_COMPUTE/GRAPH_RECOMPUTE/LOAD_TENSOR)/RTT ms-per-tok
    + RTT %-of-wall from PAIRED sched+rpc captures; `--compare` baseline delta
    table; missing inputs -> null, never fabricated.
  - `plan` - contiguous full-layer stage planner: GGUF header-only scan
    (`gguf_manifest::scan_headers`, never reads the data section) or manual
    mode; `--rpc-mib/--cuda-mib/--pin-cpu-layers/--stage-layers N`; emits the
    exact first-match-wins `-ot` flags (zero engine code - precedence proven
    at `llama-model-loader.cpp:1425-1451`) + baseline-vs-planned bounce
    estimate replicating the `-ts` upper_bound split.
  - `scripts/m4/run-placement-sweep.ps1` - arms baseline40/35 + stage<N>;
    per-arm telemetry + anatomy + compare; writes M4-SWEEP-RESULTS.md;
    `-DryRun` validates binaries/shards/plans/commands WITHOUT launching
    inference (owner runs the live sweep in an oMLX-stopped window; stock
    `-c` hash cache until Mac shards exist - M3 LOAD_TENSOR auto-activates).
  - Tests: 174 passed (14 new: 5 anatomy + 9 plan incl. first-match-wins
    resolution against real DeepSeek name shapes, pin contiguity, cap
    advisories); clippy `-D warnings` + fmt clean; M2-0 15/15.
- **Real-model DryRun validation** (header-only, all 6 shards): Mac stage =
  layers 35-39 (5 x ~4,285 MiB = 21,434 MiB <= 24 GiB budget; `--stage-layers
  8` correctly caps to 5 with an advisory). Planned RPC<->CPU bounces
  **1/tok** vs **-ncmoe 35 baseline 55/tok** (DIRECTED transitions; a
  round trip = 2, so 55 directed ~= 27.5 round trips - consistent with the
  archived "32x bounces" round-trip unit at -ncmoe 40).
- **Audit corrections found while building the tooling**: (1) the 126 GB
  engram is `per_layer_token_embd.weight` (a NON-blk tensor, 128,910 MiB),
  not blk.1/blk.14 (only 3.2/3.9 GB) - non-blk tensors follow `-ts`; the
  planner reports them and engram pinning is a sweep tuning item. (2) bounce
  counting units clarified (directed vs round-trip) in both tool outputs.
- **Bundle**: `C:\Beast\beast-m4.bundle` (`77d428cd1..beast-m4`) + verify.
- **LIVE SWEEP (owner-executed, oMLX stopped) - M4 COMPLETE**: archive
  `docs/milestones/M4-COMPLETE.md`, verified table `M4-SWEEP-RESULTS.md`.
  - **Winner: pure 2-stage boundary placement `-ngl 8 --device CUDA0,RPC0
    -sm layer -ts 0,1`** (zero `-ot`, zero `-ncmoe`): **TG 2.16 tok/s**
    (462.18 ms/tok; +44.0% vs baseline35 1.50, +92.9% vs baseline40 1.12,
    above the 2.08 incumbent), **6 splits/tok** (vs 83/73), 3 directed
    transitions/graph, GET 1.03/tok (-98.9%), load 86.05 s (vs ~226 s),
    coherent output. Mac holds layers 33-39 + output as FULL contiguous
    layers (~30 GB <= 48 GB); layers 0-32 on Windows CPU.
  - **`-ot` stage route INVALIDATED live** (2 root causes): RPC0 unregistered
    at `-ot` parse time (available: CPU, CUDA0); `-ot` moves weight tensors
    ONLY - never `layer_dev`/KV -> stage8-real exploded to 472 splits/tok,
    393 transitions, 452.69 GET/tok, FA + fused HC ops disabled, TG 0.57.
    3-backend seam (`-ts 1,8`) slower (1.87: CUDA0->RPC0 disables fused HC
    pre) - pure 2-stage wins.
  - Baselines re-captured: baseline40 1.67 PP/1.12 TG, 83 splits, wall 354.80
    s; baseline35 2.18 PP/1.50 TG, 73 splits, wall 330.54 s. Owner-cited
    figures reproduced EXACTLY by `beast-check anatomy` on the captures.
  - Planner v2: primary output = `stage_boundary_recipe` (live-verified
    `-ngl <n+1-stage_start> ... -ts 0,1`); `ot_*` informational with
    `ot_live_status: INVALIDATED` caveat. Anatomy semantics fixed per review:
    `transitions_per_tok`/`rpc_cpu_bounces_per_tok` are single-graph counts
    (NOT divided by --tokens); note added: RTT/SET-per-tok include weight-load
    RPCs. Harness fixed: comma `-Arms` via -File; `common_perf_print` parsed
    from stderr (decode counts "runs"); `--compare` envelope unwrapped.
  - Remaining bottleneck: 462 ms/tok = Windows NVMe expert paging (layers
    0-32, §2a regime) -> **M6/M7 hot-expert caching** (Physics Gate: 40-64 GB
    -> 85-97% of activations).
  - Closeout gates: cargo test 175 (163 lib + 10 e2e + 2 functional), clippy
    -D warnings + fmt clean, M2-0 15/15, sweep -DryRun clean; beast-engine
    b9d2924 + llama.cpp 77d428cd1 untouched; ggml-cuda frozen.

### M5 prep - rebase onto upstream master (beast-m5) - COMPLETE (2026-12-18)
- NEW_BASE `5079a972341cd8a0efc6af42e3ee5ea604d1c8a7` (upstream master; 64 commits past pin `77d428cd1`); includes PR #35028 NemoChonk Nano/Flash (`80ca635e1`, 6 files incl. `src/models/nemochonk.cpp`) + PR #35052 built-in MTP (`3ea58b123`).
- `beast-m5` head `9083e43482f37ec3dd1518ada17d1574c3e066b3` = 14 replayed Beast commits (clean rebase, ZERO conflicts) + 1 new commit: Beast M2-0's 21-line instrumentation API block MOVED OUT of `include/llama.h` into internal `src/llama-beast-telemetry.h` (fork policy: llama.h pristine vs upstream; cumulative diff empty). External caller `tools/llama-bench.cpp` rewired (relative include + src on its include path).
- Fresh `build-m5` (VS 18 2026 / x64, GGML_CUDA=ON with CMAKE_CUDA_ARCHITECTURES=75 only, GGML_RPC=ON, Release): ALL 8 targets built including `llama-cli`; zero warnings in Beast files. Configure NOTE: the machine has CUDA v13.1 + v13.5 dual-installed; a fresh configure without pinning resolves cudart to v13.1 while nvcc is v13.5 -> ~410 LNK2005/LNK1169 duplicate-cudart link failures in ggml-cuda.dll. Always pass `-DCUDAToolkit_ROOT=<...>\CUDA\v13.5` (matches the frozen build-beast-msvc cache); two failed attempts are preserved as build-m5\build-m5-attempt1-failed.log / build-m5-attempt2-failed.log.
- Frozen/untouched: beast-m2 `6cc818f36`, beast-m3 `10141c020`, beast-m4 `b9d2924`, reference `77d428cd1`, old build dirs (frozen ggml-cuda.dll backup intact).
- gguf_type_table.rs: NO update needed - new upstream GGML_TYPE_COUNT still 144 (enum identical: PTQ1_0=143, MXFP4=39, NVFP4=40, F8_E4M3=43); NemoChonk MXFP4 header parses cleanly via `beast-check plan` (n_layers=41, header-only scan).
- Gates vs build-m5: M2-0 15/15, M2-1 24/24, M3 loopback 4/4, cargo test 175/175, clippy -D warnings + fmt clean. Bundle `C:\Beast\beast-m5.bundle` (`5079a972..beast-m5`) verified.
- Validation scripts (m2-0/m2-1/m3) gained `-BuildDir` parameterization (default build-beast-msvc) so gates can run against any build tree.
- Build warnings: 42 upstream/toolchain noise lines (unknown pragma 'GCC' in upstream tiled-kernel.cpp; MSVC 14.50 std-header C4244s; one upstream completion.cpp C4804) - ZERO in Beast files. Upstream restructure note: llama-cli/llama-completion/llama-bench/llama-server/llama-fit-params are now thin exe launchers + *-impl.dll.

### M6/M7 (hot-expert caching) - PLANNED, awaiting architect review

Read-only audit + plan: `docs/milestones/M6-PLAN.md` (M6 = mechanism/policy/
telemetry; M7 = prefetch/overlap/multi-node). No engine code touched. Key
audit findings (all cited in the plan):
- **Banks are GPU-VRAM-only**: devices enumerate GPU/IGPU backends only
  (`llama-moe-cache.cpp:1215-1223`), banks allocate on the GPU buft
  (`:1329-1342`), and a layer is cacheable only if its `dev_layer` is a GPU
  device (`:1247-1261`). **No host-RAM bank path exists** - M6's core work.
  RPC0 counts as a GPU device (`ggml-rpc.cpp:3314-3316`) -> Mac Metal is a
  valid bank device.
- **Stock `--moe-cache-mib` is INERT on the M4 winner topology**: layers
  0-32 have `dev_layer=CPU` (skipped), layers 33-39 have GPU-resident
  experts (skipped) -> silent disable (`:1313-1316`). It only engages on
  `-ncmoe` GPU-attention topologies.
- **DeepSeek compatibility**: mechanism fits (routed `ffn_*_exps` naming,
  IQ scales `:1263-1279`, 384-expert slot math), but shared experts
  (`ffn_*_chexps`) are NEVER cached (`:356-367`, ~356 MiB/token residual),
  engram `per_layer_token_embd.weight` (126 GB) is not an expert tensor, and
  IQ2_XXS device matmul on sm_75/Metal is unverified -> zero-code baseline
  commands B0/B1/B2 specified in the plan (§2, owner-run).
- **Telemetry interaction**: `LLAMA_BEAST_TELEMETRY` alone does NOT disable
  the cache; `+BEAST_EXPERT_TRACE_READBACK=1` injects `cb_eval`
  (`llama-context.cpp:249-256`) which SILENTLY disables in-graph lookup
  (`:2276`) - no live cache hit/miss telemetry exists today -> M6 inc-1 adds
  cache-native counters (no `cb_eval`).
- **Eviction** = ClassCRF frequency-weighted with 128-token half-life decay
  (`:53-351`) - scan-resistant, not pure LRU. **Reader** = O_DIRECT /
  FILE_FLAG_NO_BUFFERING / F_NOCACHE pinned ring (`:527-850`).
- **M6 thesis**: keep the M4 winner topology; add a host-RAM bank tier
  (env `LLAMA_MOE_CACHE_HOST_MIB` - `llama.h` frozen) for CPU layers 0-32;
  ClassCRF reused; shared-expert coverage extended. Projection (M2-3c hit
  rates + DDR5/NVMe math): TG 2.16 -> 4-8 band, SSD bytes/token -85%+.
  M7 multi-node (Mac tier) assessed LOW decode value by network math -
  gated experiment only.

M2-3b ACCEPTED (native 0679cac34; §2a + §2a-decode captured). M2-3c implemented
2026-12-18 (native 6cc818f36; bundle head 6cc818f36):
- /STACK:16777216 PERMANENT for MSVC llama-completion/cli/bench/server
  (CMakeLists.txt; PE-verified stack_reserve=16777216). Fixes 0xC00000FD.
- Opt-in BEAST_EXPERT_TRACE_READBACK=1 diagnostic (expert-telemetry.{h,cpp} +
  llama-context.cpp:245 inject when cb_eval==nullptr): scheduler eval callback
  reads back the MoE expert-selection argsort node (ffn_moe_argsort-<il>, I32
  top-k) -> expert_layer histogram (indices_host_accessible=true). Strictly
  opt-in, UNTIMED only (eval cb forces per-node path + disables moe-cache
  in-graph lookup -> ~20 min run vs ~2.6 min; never on a timed run).
- GO/NO-GO locality (ONE untimed 100-token coding capture, Windows+CUDA0
  -ngl 20 -ncmoe 40 mmap, readback ON; 4000 expert_layer records; beast-check
  consistency_issues []; chat template worked, no --ignore-eos): activations
  HIGHLY concentrated. Of 15,360 routed experts (40x384) only 5,348 (34.8%)
  touched over 99 decode tokens (per-layer median 123/384, max 201). Coverage:
  50% <- 688 experts (~9.7 GB), 80% <- 2,200 (~31 GB), 90% <- 3,251 (~46 GB),
  95% <- 4,160 (~59 GB). Simulated hot-expert cache hit rate: 40 GB -> 86%,
  64 GB -> 97%, 90 GB -> 100% (90 GB holds the whole task working set ~76 GB).
  CAVEATS: single-task snapshot (diverse workloads touch more); GB uses M2-3
  expert_tensor_bytes_est (~0.4 B/param; real IQ2_XXS ~0.26 B/param -> hit
  rates are conservative LOWER bounds). "Thinking" model: 100 tokens = planning
  reasoning (real task-relevant activations), not final code.
- RESOLVED: owner Go/No-Go = STRONG GO (accepted). §2b (Windows+Mac) run by
  owner (-ncmoe 35 best: 2.31 PP / 2.08 TG). M2-4 deferred (sync_wait < 3%).

### M2-3b (prior): prefill/decode OS-I/O hooks + runbook - ACCEPTED

M2-3 ACCEPTED (native f829f2598 / runtime a22e1d9). M2-3b implemented
2026-12-18 (native 849d8d57b; runtime runbook docs/m2/M2-VALIDATION-RUNBOOK.md):
- Native fork beast-engine 849d8d57b: wired the accumulating prefill/decode
  OS-I/O phases into the decode hot path. src/llama-beast-expert-telemetry.{h,
  cpp} phase tracker (expert_phase_begin/end/close_all): begin classifies
  (n_tokens>1 -> prefill, ==1 -> decode) + opens/continues; a phase change
  finalizes + emits the previous expert_io_phase; end accumulates n_tokens
  (+ one DETAILED expert_step/call); close_all finalizes at teardown. OS
  counters sampled ONLY at phase open/close (per-step in DETAILED), never per
  token in aggregate. src/llama-context.cpp: llama_decode wraps
  ctx->decode with expert_phase_begin/end (gated); ~llama_context calls
  expert_phase_close_all() first. init expert_io_phase now also carries
  duration_ns. NO llama.h/ggml-cuda changes (ggml-cuda.dll timestamp frozen).
- Validated: build clean; M2-1 loopback 24/24; M2-0 fixture 15/15; expert init
  phase now emits duration_ns (322 ms), consistency_issues []. Prefill/decode
  hooks compile-verified; record layout matches Rust fixtures (which validate
  prefill/decode read_bytes_per_token). Live read_bytes_per_token needs an
  inference run (runbook §2). BEAST_EXPERT_TRACE_READBACK DEFERRED (host
  readback of device-resident selected_experts needs a blocking GPU->CPU copy
  or invasive ggml-cuda changes).
- Runtime: unified M2 validation runbook (docs/m2/M2-VALIDATION-RUNBOOK.md):
  Mac M4 Pro build/smoke (__APPLE__ getrusage+proc_pid_rusage) + real-inference
  capture (Windows+CUDA local RPC peer, then Windows+Mac) feeding beast-check
  for the unified baseline (RPC RTT/bytes, sched splits/sync, prefill/decode SSD
  read_bytes_per_token). rustfmt 1.11.0 normalization chore commit 2f90023.
- M2-3b hotfix b7955bb96: macOS __APPLE__ compile fix in expert_sample_io
  (proc_rusage -> rusage_info_v2 + RUSAGE_INFO_V2; added <unistd.h> for getpid).
  macOS Metal build PASSED (owner, runbook §1.3). Windows/Linux unchanged.
- M2-3b llama_process hook fix 0679cac34: llama-completion decodes via
  llama_process (NOT llama_decode), so the M2-3b phase hooks were missing from
  that path (prefill/decode never captured). Added the same gated
  expert_phase_begin/end to llama_process (DECODE only). Found via §2a.
- §2a capture (Windows+CUDA0, -ngl 20, mmap, AGGREGATE, owner-approved): prefill
  hook VALIDATED (227 tokens, 642 ms/token SSD-bound). Findings: (1) Windows mmap
  read_bytes=0 — GetProcessIoCounters counts ReadFile, not mmap page-ins, so
  page_faults (23.8M prefill) is the Windows SSD proxy (owner: accept, no ETW;
  macOS keeps ri_diskio_bytesread); (2) model is EOS-first (no decode step
  without --ignore-eos); (3) completion loads the model twice. Sched validated:
  n_splits=44, n_nodes=11152 [CUDA0,CPU], submission 145.6s vs sync_wait 2.6ms,
  fused-op HC-post layer-20 (GPU/CPU boundary) mismatch correctly disabled.
- Bundle C:\Beast\beast-m2.bundle regenerated: head 0679cac34 (M2-0..M2-3b+fixes).
- DONE: §1 macOS Metal build PASSED (owner). §2a prefill capture done (Windows
  mmap -> page_faults is the SSD signal; read_bytes=0 inherent).
- PENDING: §2a-decode re-run with --ignore-eos (real 16-token decode phase);
  §2b Windows+Mac distributed (owner confirms Mac RPC worker up, oMLX unloaded);
  expert_layer live wiring (real MoE routing device-resident -> histograms
  host-inaccessible, locality via fixtures); engram mapped_bytes/lookup_count=0
  (loader lazy table private). M2-4 (CPU/GPU overlap) NOT started.

## Previous milestone: M2-3 (expert / engram / SSD-IO telemetry) - ACCEPTED

M2-2 ACCEPTED (native 16155e676 / runtime 131ec5a). M2-3 implemented
2026-12-18 (docs/milestones/M2-3-STATUS.md):
- Native fork beast-engine: src/llama-beast-expert-telemetry.{h,cpp} (llama
  library, no llama.h/ggml-cuda changes, no cross-DLL exports). OS I/O sampling
  #ifdef-guarded (Windows GetProcessIoCounters/GetProcessMemoryInfo, macOS
  getrusage/proc_pid_rusage, Linux getrusage). Records: expert_header/engram/
  io_phase/layer/step/summary. <telemetry>.expert.jsonl, aggregate default.
- Model-load hook (init phase) WIRED + loopback-validated: n_experts=384,
  n_experts_used=6, is_moe=true, engram_present=true, init read_bytes=5.8 MB /
  page_faults=42950 (non-zero OS I/O), Rust consistency_issues [].
- Rust telemetry.rs: ingest_expert + validate_expert_consistency +
  expert_locality (80/90/95% working-set coverage + skew) +
  expert_benchmark_summary; `beast-check telemetry --expert-file`. 8 new tests
  (146 Rust tests total). Working-set math verified (8 experts -> 2/5/7).
- Overhead (fit-params model-load): OFF 429 / AGG 440 (+2.5% noise) / DETAIL
  469 ms (+9%). Incremental: ggml-cuda NOT rebuilt for src/-only changes.
- Backward compat: M2-0 fixture 15/15, M2-1 loopback 24/24, M2-2 sched [].
- PENDING (owner approval / inference): prefill/decode OS-I/O + expert_layer
  LIVE wiring (decode hot path needs inference validation; no small MoE model
  for smoke check; unvalidated hot-path code deliberately NOT shipped). Real
  MoE routing is device-resident -> histograms host-inaccessible in production
  (locality validated via fixtures). Engram mapped_bytes/lookup_count=0
  (loader lazy table private). macOS Metal build pending.
  (SUPERSEDED by M2-3b above: prefill/decode OS-I/O hooks now WIRED +
  compile-verified; live read_bytes_per_token capture awaits the §2 inference
  run. expert_layer live wiring + engram byte counters still pending.)

## Previous milestone: M2-2 (graph scheduling + execution telemetry) - ACCEPTED

M2-1 ACCEPTED (native e2e6cf873 / runtime a8e632c). M2-2 implemented
2026-12-18 (docs/milestones/M2-2-STATUS.md):
- Native fork beast-engine branch beast-m2 commit 16155e676: ggml-core-level
  scheduler/execution emitter (ggml-beast-sched-telemetry.{h,cpp}, separate
  <telemetry>.sched.jsonl, same schema); hooks in ggml-backend.cpp (split_graph
  per-split + summary, graph_compute_async submission timing, synchronize
  execution+wait timing); resolve_fused_ops fused-op diagnostics (HC pre/comb/
  post, FA, top-k mask). NO new blocking sync; submission != execution;
  logical splits not re-counted as network bytes; fusion behavior unchanged.
- Rust telemetry.rs: ingest_sched + validate_sched_consistency +
  sched_benchmark_summary (Studio-ready); `beast-check telemetry --sched-file`.
  6 new tests (138 Rust tests total).
- Validation: loopback 163 splits/12296 nodes/[CUDA0,RPC0,CPU] matching the
  1:5 derivation; 5 fused-op diagnostics reproduce Phase D exactly (HC pre
  disabled layer 8 RPC0->CUDA0, HC post disabled layer 0 CPU->CUDA0); Rust
  ingest consistency_issues:[]; M2-0 fixture 15/15 + M2-1 loopback 24/24 still
  pass. Overhead OFF 510/AGG 486/DETAIL 499 ms medians (within noise); detail
  ~10x data (127KB vs 12KB). Per-token hot path needs inference (pending).
- PENDING (owner approval/Mac/inference): CUDA event-level exec timing; local
  copy byte-level + per-op split detail; hot-path overhead; dependency-wait;
  macOS Metal; real distributed inference.

## Previous milestone: M2-1 (RPC transport telemetry) - ACCEPTED

M2-0 ACCEPTED (runtime 9122105 / native 9c48d4d1e). M2-1 implemented
2026-12-18 (docs/milestones/M2-1-STATUS.md):
- Native fork beast-engine branch beast-m2 commit e2e6cf873: self-contained
  RPC telemetry emitter inside the ggml-rpc module (ggml-rpc-telemetry.{h,cpp});
  hooks in ggml-rpc.cpp (work(), negotiate_hello, start(), set/get/cpy tensor,
  graph_compute). Per-command req/rsp/bytes/errors, wire-vs-payload, client-node
  RTT histogram, persistent tensor-cache hits/misses/avoided, tensor up/down,
  graph-compute/copy counts, connection events, init-vs-inference phase split.
  Disabled by default; detail opt-in; no protocol change; no device sync.
- Rust telemetry.rs: ingest_rpc + typed records + validate_rpc_consistency +
  rpc_benchmark_summary; `beast-check telemetry --rpc-file`. 8 new tests
  (132 Rust tests total).
- Validation: local RPC loopback 24/24 PASS (161 req/rsp incl. 38 HELLO,
  overhead reconciles 2737=161*9+161*8, RTT captured, disabled emits nothing);
  Rust ingest on real loopback data consistency_issues:[]; M2-0 fixture still
  15/15. Overhead ON 687ms vs OFF 681ms median (within noise, metadata-bound).
- macOS prep: docs/m2/M2-1-MACOS-PREP.md + verified bundle C:\Beast\beast-m2.
  Bundle (head e2e6cf873). Metal build/validation PENDING (no Mac access).
- PENDING (owner approval): Metal build; tensor-upload/cache/inference traffic
  under real weight transfer; heavy-RPC overhead measurement.

## Previous milestone: M2-0 (native instrumentation) - ACCEPTED

M1B CLOSED 2026-12-17 with limitations (D-013): the controlled 1:5
resident-expert comparison was never executed successfully (attempt 1 =
model-path defect, fixed in 6f49350; attempt 2 = native STATUS_STACK_OVERFLOW
0xC00000FD after 58.7 s, root cause NOT established). Standing accepted
results: Windows baselines + distributed-attention TG 1.37 (different
workload) + Mac resident-expert allocation evidence + real-topology memory
projections. See docs/milestones/M1B.md and notes §11.

M2-0 implemented + build/fixture VERIFIED 2026-12-17/18
(docs/milestones/M2-0-STATUS.md):
- Native fork C:\Beast\beast-engine (branch beast-m2 @ 77d428cd1); reference
  untouched; commits c1fb5ee2d (instrumentation) + 9c48d4d1e (timings/sccache);
  BEAST-FORK.md records revision/patch-history/build commands/timings.
- Telemetry core (src/llama-beast-telemetry.{h,cpp}): buffered, gated
  (LLAMA_BEAST_TELEMETRY), no device sync; placement hooks in create_tensor
  (layer/tensor/class/quant/size/buft/device/remote/mapped/lazy/cpu_override);
  phases model_metadata_load + weight_load (llama.cpp), graph_construct_reserve
  (llama-context.cpp), prefill + decode (llama-bench); opt-in diag capture
  (LLAMA_BEAST_DIAG): input tokens, first-token logits top-k, EOS rank/score,
  NaN/Inf, greedy. Public C API in llama.h for tools.
- Rust telemetry.rs: schema v1 ingest, phase validation (missing =
  unavailable), placement validation vs source-derived expectations, diag
  comparison with declared tolerances; `beast-check telemetry` subcommand;
  10 fixture tests (124 Rust tests total).
- Windows build VERIFIED: clean CUDA 13.5/sm_75 build, 0 errors, ~38.6 min;
  ggml-cuda.dll 67 MB. (CUDA toolkit MUST be pinned CUDAToolkit_ROOT=13.5;
  13.1 double-links cudart → LNK2005.) Incremental one-source edit = 9.6 s,
  ggml-cuda NOT rebuilt (isolation verified twice). MSB8027 benign (distinct
  outputs). sccache v0.21.0 installed: MSVC cl compatible (measured hit),
  NVCC unsupported, ggml RULE_LAUNCH_COMPILE integration ineffective →
  GGML_CCACHE=OFF. Native fixture PASSED (15/15; 1043 placement records).
- Crash-diagnostics workflow: docs/m2/M2-0-CRASH-DIAGNOSTICS.md (no root
  cause claimed; owner-approved reproduction prepared).
- Unsloth llama.cpp added to RESEARCH.md §7 read-only research backlog
  (owner directive; no migration/merge, M2-0 scope unchanged).
- PENDING: macOS Metal build validation (Mac access); stack-overflow
  reproduction + controlled comparison (owner approval; large-model
  inference).

## Previous milestone record: M1B (closed with limitations)

Status chain: M0 (2e9adfa) → M1A research (8cee70a) → M1A round 2 (3139f29) →
M1A correction pass (24ae4b1) → M1A-R Rust migration (this commit). Last
update: 2026-12-17.

### M1A-R done

- [x] Owner approved winget Rustup install; rustc 1.100.1 stable MSVC active.
- [x] Cargo workspace + crates/beast-check (clap/serde/serde_json/thiserror only).
- [x] 83 Rust tests pass; fmt/clippy clean; zero unsafe blocks.
- [x] Debug + release Windows exes built; release exe verified live
      (inventory/verify-models/preflight/discover/dry-run matrix).
- [x] Parity harness 8/8 (tools/beast-check/parity_harness.py); mapping
      docs/research/parity-m1a-r.md (77 Python scenarios → Rust).
- [x] Matrix 05/06 flag correction (LLAMA_MOE_CACHE_DIRECT_IO + -lm mmap);
      workload.mode synthetic vs prompt_file; length profiles 4K–128K prepared.
- [x] ADR-0002 r2; LICENSES §4b; ROADMAP M1A-R; M1A-R.md status; .gitignore target/.
- [x] Acceptance corrections (conditional pass at 8366fe9): cancellation with
      tree-kill + cancelled envelope + preserved logs (ctrlc, taskkill /T,
      Unix process groups; Job Objects evaluated/rejected in ADR-0002 r3);
      sha2 crate replaces custom SHA-256 (streaming, bounded memory);
      test reconciliation 88 = 78 lib + 10 e2e (77 Python scenarios mapped,
      12 additions, no inflation); gates green (fmt --check, clippy -D
      warnings, test --locked, build --release --locked); parity 8/8; M1B run
      guide rewritten for the Rust exe (Windows-only / Mac / distributed /
      DeepSeek / Strata sections; Mac unverified until run on Mac).
- [x] Owner acceptance review of corrections (M1B authorization message).
- [x] M1B Phase A prepared: model availability verified (DeepSeek 1–5
      complete, 6 downloading; Qwen snapshot verified); reference binaries
      verified; ALL matrix flags verified against pinned executables
      (llama-bench/llama-server/ggml-rpc-server/llama-completion --help);
      execution guide docs/M1B-EXECUTION-GUIDE.md (10 groups, PowerShell +
      macOS, expected outputs, prerequisites, failure diagnostics); result
      template docs/bench-results/M1B-TEMPLATE.md; M1B.md marked AUTHORIZED.
      Spec decode OFF everywhere; synthetic vs real separated; oMLX never
      stopped by the agent; Mac facts marked unverified (no SSH from this
      node). Awaiting benchmark-execution approval (Phase B).
- [x] M1B Phase B (Windows-only DeepSeek) EXECUTED under owner approval:
      six shards verified; stale download_active artifacts documented (not
      deleted); pre-load RAM/VRAM/commit checks recorded; attempt A SUCCESS
      (first DeepSeek load+generation on this node: 72.2 s load, 1.31 tok/s
      conservative placement, real output captured, monitored); bench B first
      attempt failed on CLI syntax (-c unsupported by llama-bench) — diagnosed
      before any config change; bench B2 SUCCESS: PP 5.078 tok/s, TG 1.673
      tok/s (synthetic 512/64, r=1). VRAM-above-baseline-with--ngl-0 anomaly
      recorded in both runs (Phase C §1b later showed it system-level, not
      model weights). Notes: docs/bench-results/M1B-PHASE-B-NOTES.md; tables
      T5/T7 in M1B-TEMPLATE.md. oMLX untouched; no kernels modified; no
      distributed testing; baseline STOPPED per authorization.
- [x] M1B Phase C (Windows acceleration baseline) EXECUTED under owner
      approval: anomaly isolation (V1-V3 + idle probe + source review);
      reproducible CPU baseline (TG 1.43±0.02, n=3); monitor threshold
      revisions recorded (3 sets, evidence-backed); CUDA sweep ngl 8/16/24
      (+ ngl32 VRAM abort by design); fair-comparison winner `-ngl 24
      -ncmoe 40 -lzm on` (PP 5.240±0.029, TG 2.191±0.083); hybrid expert
      cache prefill + TG-recovery runs; server token↔text path defect
      isolated and documented (open); best stable config + distributed
      recommendation recorded; acceptance summary complete (notes §6).
      Notes: docs/bench-results/M1B-PHASE-C-NOTES.md; tables T8-T11.
- [x] M1B Phase D PREPARED (owner-executed distributed baseline): scripts
      scripts/m1b-phase-d/{prepare.ps1,run-distributed.ps1,
      start-mac-worker.sh,README.md} committed; placement derived from
      pinned source + tensor dump (tail-anchored offload, tensor_split
      proportions, experts CPU-resident, Engram lazy, RPC cache budget
      ~3-4 GB first run); server generation-surface anomaly RECLASSIFIED
      (thinking-model reasoning separation verified by probe-s5; legacy
      EOS-first still open) with diagnostic plan in Phase D notes §5;
      Phase C notes/template corrected accordingly. Awaiting owner
      execution; agent stopped before oMLX disconnect.
- [x] M1B Phase D RESULTS + RUNNER CORRECTIONS (owner experiments A/B ran;
      this pass analyzed artifacts and corrected the runner):
      - Experiment A (distributed smoke): inference SUCCEEDED (coherent
        output; TG 1.37 t/s completion workload; load 80.2 s contaminated;
        VRAM peak 7002 MiB, commit peak 33.39 GB, min RAM 304 MB, SSD peak
        1137.9 MB/s). Old PowerShell runner misclassified it (null ExitCode)
        — defect fixed.
      - Experiment B (Mac resident experts, -ncmoe 35): allocated/initialized
        (CUDA 6881 MiB = 3832 weights + 3038 compute; RPC 24350 MiB; engram
        mapped 128910 MiB; Metal kernel kernel_mul_mv_id_iq2_s_f32 compiled)
        but immediate EOS (eval 0.00 ms / 1 run, inf t/s) → NO valid TG;
        NOT evidence of incorrect Metal computation. resolve_fused_ops
        disabled HC pre (layer 21/RPC0) + HC post (layer 0/CPU); 152 PP /
        74 TG graph splits (fragmentation = hypothesis, M2 to measure).
      - Runner corrected (Rust, crates/beast-check): llama-completion engine
        adapter (stderr perf parser, fixtures from real Phase D logs);
        TRI-FIELD state model (process_state / metrics_valid /
        output_correctness — correctness never auto-verified, EOS
        suppression diagnostic-only); invalid-throughput guards (inf/NaN/
        zero-duration/immediate-EOS); pid-based monitor (name + creation
        time re-verification, run-specific CSVs); owned-PID tracking +
        cleanup-owned subcommand (PID-reuse safe, never image-name based);
        completion timings marked contaminated (llama-context.cpp:1161-1165);
        PRE-LOAD projection gate (eval_projection_gate) refuses unsafe
        placements before spawn — the engine's own fit is advisory when -ngl
        is explicit (experiment B evidence).
      - Placement DERIVED EXACTLY from pinned source (owner correction 9):
        --device order respected (llama.cpp:180-184; RPC-front only for
        default selection :275-276); i_gpu_start tail anchor + upper_bound
        split (llama-model.cpp:1962-1971); -ncmoe = zero-based layers 0..N−1
        CPU overrides (common.h:1314-1329). n_layer=40 ⇒ layers 1-20 CUDA0,
        21-39+output RPC0; arm 2 GPU-resident experts = layers 35-39 (5).
        Cross-checked vs experiment B log (layer 21 → RPC0 warning).
      - CONTROLLED EXPERIMENT DESIGNED (not executed): arms identical except
        -ncmoe 40/35; scripts/m1b-phase-d/CONTROLLED-EXPERIMENT.md. GATE
        FINDING: -ngl 40 layout projected CUDA headroom = −632 MiB
        (8191 − 1037 existing − 6886 projected observed − 900 allowance)
        < 1024 MiB requirement → gate REFUSES (functionally verified);
        owner must choose re-scope -ngl / shrink compute / recorded thin-
        margin override. 1:3 split stays an unapproved candidate.
      - M2 instrumentation plan written: docs/milestones/M2-INSTRUMENTATION-
        PLAN.md (metric ↔ pinned-source anchors ↔ Rust/native layering).
      - Gates: fmt/clippy -D warnings clean; 103 tests (91 lib + 10 e2e +
        2 functional: cleanup spares same-name unrelated process;
        cancellation stops child, preserves logs).
      - Records updated: M1B-PHASE-D-NOTES.md (§2-§4, §7-§9), M1B.md,
        DECISIONS.md (D-009 runner state model, D-010 controlled-experiment
        design + gate). Awaiting owner decisions + execution approval.
- [x] M1B Phase D CANDIDATE RESOLUTION + M2 PLAN v2 (owner decision message
      "Phase D Decision and M2 Authorization"; commit after 317a783):
      - Owner: thin-margin override REJECTED; fitting disable REJECTED;
        batch reduction + split recalculation approved for preparation;
        extensive sweeps REJECTED; do not carry 6886 MiB across splits.
      - Estimator FOUND in pinned source: llama-fit-params (tools/fit-params,
        --fit-print on; common_fit_print -> common_get_device_memory_data_impl
        with no_alloc + LLAMA_LOAD_MODE_NONE, common/fit.cpp:69-71). Binary
        already built (build-beast-cu135-fixed, commit 77d428cd1 verified).
        Ran allocation-free CUDA-side estimates (RPC side emulated via
        documented -ot CPU pinning = conservative): 1:3 2436 / 1:4 2085 /
        1:5 1889 MiB model; ctx 16; compute 1664 split-invariant. RPC
        staging delta measured: B actual 3038 - fit 1664 = 1374.
      - SELECTED candidate: 1:5 (headroom 1311 >= 1024; 1:3 failed at 764;
        1:4 thin at 1115). Arms updated to -ts 1,5 + candidate gate numbers;
        wrapper bench block updated; wrapper gained -Probe mode (real-
        topology allocation-free probe; go/no-go rule printed; failure =
        defer to M2). Residual risk (staging scaling with boundary layers ->
        ~487 MiB) documented; probe is the go/no-go gate. NO inference run.
      - M2 plan revised to v2 per owner amendments: 8 independent timing
        phases (no reused overwritten fields); numerical correctness moved
        into M2-0 (token IDs, first-token logits, top-k, EOS rank/score,
        greedy sequence, NaN/Inf; heterogeneous tolerances, no bit-identity
        demand); instrumentation overhead constraints (default-off, no
        injected syncs, native timing, buffered telemetry, CPU-submit vs
        GPU-exec, cross-node clocks, A/B overhead measurement); six
        non-conflated cache classes; memory telemetry categories (mapped !=
        resident); revised M2-0..M2-4 sequencing with acceptance criteria.
      - M2-0 NOT implemented (safe candidate exists -> commands + STOP per
        owner §5).
- [x] M1B Phase D EXECUTION-DEFECT CORRECTIONS (owner run 2026-12-17;
      probes PASSED first): owner probes exited 0 (arm1 CUDA0 1371/3/3038,
      RPC0 5808/13/239; arm2 RPC0 26564/13/239; CUDA headroom 1842 >=
      1024; 1:5 CONFIRMED, emulated delta NOT re-added). Three wrapper
      defects found and fixed (notes §10, D-012):
      - Defect 1: PS 5.1 NativeCommandError on native stderr -> all native
        calls now via Invoke-Native (Start-Process, independent stdout/
        stderr files, exit code from process object).
      - Defect 2: generated config had BOM (EF BB BF, byte-verified) +
        raw unescaped Windows paths (broke ConvertFrom-Json). FIX: new Rust
        subcommand gen-run-config (typed patching, absolutized manifest/
        owned/monitor paths, bench args rebuilt from template flags,
        validated with the run validator, UTF-8 no BOM, fail-closed no
        output on error). Textual JSON substitution eliminated.
      - Defect 3: bench ran after failed completion. FIX: fail-closed
        sequencing + state-aware run exit codes (aborted=4, failure/
        invalid/unknown=1, success=0).
      - Extra defect: monitor spawned AFTER child (could never abort; false
        never-appeared line). FIX: runner::run_with_spawn_hook -> monitor
        concurrent with owned pid; empty reason when pid never appears;
        threshold overrides configurable for fixture abort tests.
      - Functional validation (owner mandate): validate-wrapper.ps1 runs
        the ACTUAL wrapper with fixture exes; 9/9 scenarios PASS on PS 5.1
        (both-arm generation no-BOM, Unicode/spaces prompt, relocation,
        E2E success + bench progression + no false abort, immediate-EOS
        prevents bench, native nonzero stops, config rejection nothing
        spawned, monitor abort resource-aborted, cleanup spares same-name
        unrelated). Rust gates: 108 tests, clippy -D warnings clean.
      - Arm configs updated to real-topology projections (gate headroom
        1842); CONTROLLED-EXPERIMENT.md §4/§5 probe results recorded;
        failed-run artifacts preserved (results/ gitignored, evidence
        inlined in notes §10).

### Previous milestone record (M1A correction pass)

Status: M0 (2e9adfa) → M1A research (8cee70a) → M1A round 2 (3139f29) →
M1A final acceptance correction pass (this commit). Awaiting owner review.
Last update: 2026-12-17.

### M1A final acceptance correction pass — done

- [x] FACT CORRECTION (D-008): Qwen4-35B-A3B UD-Q4_K_XL IS on this node —
      HF snapshot 3260a77d6f04ad2a5b227b1915b6a1d148140fad, both shards
      verified (24,719,106,144 + 11,520,258,240 B, magic OK). Round-1 claim
      "no Qwen GGUF" was wrong (searched only C:\Beast). Manifest added.
- [x] Strata install state from filesystem evidence: PARTIAL — engine 0.1.55
      binary present (sm_75-capable CUDA 13 build, BUILD.json commit
      99866a47a2b8), control plane (D:\Program Files\Strata\control) missing,
      model packs empty, ~/.strata setup incomplete (2026-10-31), not on PATH.
      Not installed by us; discover/engines now report this diagnostics-rich.
- [x] Milestone persistence: docs/milestones/M1A.md, M1B.md (proposal +
      owner-run guide A–F), docs/DECISIONS.md (D-001..D-008).
- [x] Benchmark matrix: configs/matrix/01..09 (win/mac/dist Qwen, hybrid
      cache, restricted mmap vs dio, win/dist DeepSeek, strata) + gates +
      short/medium/long coding prompt workloads (prompts/ + generator).
- [x] Preflight tri-state: oMLX unreachable = UNKNOWN (never pass); mac
      memory always UNKNOWN; local-listener + TEST-NET regression tests.
- [x] Safety gates: --owner-approved required for real runs (exit 2);
      model-completeness launch gate (exit 4, model_incomplete); manifests
      record source revision; --checksums optional (size+magic vs
      size+magic+sha256 levels recorded); no download/repair anywhere.
- [x] Tests: 77 hermetic tests, all pass (added: owner gate, model gate
      refuse/allow, tri-state probes, snapshot discovery, strata install
      status, manifest v2 checksums, matrix validation incl. relative-path
      resolution from a foreign CWD).
- [x] Full matrix dry-run: 01–06 rc=0 gate PASS; 07–08 gate correctly
      INCOMPLETE; 09 engine-unavailable + install diagnostics.
- [x] Docs corrected: BENCHMARKS §6.4 (fact fix + matrix table), beast-check
      README, M1A-REQUIREMENTS (round-3 note below).

### Round-3 note on docs/M1A-REQUIREMENTS.md

The "no Qwen GGUF" statement in its BLOCKED list is superseded by D-008;
the file is kept as the historical record of round 2.

### M1A review round 2 (beast-check implementation) — done

- [x] Requirements checklist: docs/M1A-REQUIREMENTS.md (22 items mapped to
      implementation + evidence; notes that no standalone original-M1A doc
      exists — review enumeration treated as authoritative).
- [x] beast-check implemented: tools/beast-check/ (stdlib Python 3.11+, no
      deps): cli, inventory, models (manifest verify), config, discovery,
      runner (cmd/env recording, timeout, cancellation), parsers (llama-bench
      JSON fields verified against pinned llama-bench.cpp:1569-1583; server
      timing lines against server-context.cpp:792-806), engines (bench/server/
      strata adapters), metrics (availability schema), preflight, report
      (envelope v1 + compare).
- [x] 59 hermetic unittests pass (no model loading, no network in tests).
- [x] Live lightweight verification: inventory, discover (bench/server/cli
      found in pinned build dir; strata absent — not installed by us),
      verify-models (shards 1,2,3,5 complete; 4 downloading; 6 missing —
      download progressed since M0), preflight (ok; download warn; oMLX probe
      pass = not reachable), dry-run plan for qwen config, metrics-schema.
      Outputs under tools/beast-check/results/ (gitignored).
- [x] Instrumentation schema + reserved capture formats:
      docs/research/instrumentation-schema.md. 3 metrics available
      (pp/tg, draft acceptance source-verified), 8 explicitly unavailable.
- [x] Replay simulator spec (no implementation):
      docs/research/expert-routing-replay-spec.md.
- [x] Research corrections: gap-matrix four "trails on" items marked
      hypotheses-until-benchmarked; MacSeek reconciliation (Strata is NOT the
      only out-of-core DS reference — MacSeek actively targets 1214);
      evidence-tier discipline (documented/inspected/verified) added to
      RESEARCH.md; Q8 strengthened (no 1214-compat assumption for Strata).
- [x] BENCHMARKS.md §6.4 exact M1B commands; ROADMAP M1A updated.
- [ ] M1B execution (real benchmarks) — owner-gated; Qwen GGUF missing on this
      node (owner must provide path/copy); Strata install needs approval.

### M1A done

- [x] Strata cloned → references/Strata @ 4f07a6b1821d (main, 2026-12-16);
      v0.2.13 worktree → references/Strata-v0.2.13 @ d2f096475 (last DeepSeek
      release; removal = "DeepSeek out" 17-commit series + 1ce0a315a deleting
      third_party/strata-llama). strata-vs-llamacpp benchmark repo cloned @ 39ce90eb0.
- [x] Three research subagents completed (GPU/CUDA+Turing; CPU/AVX-512+doorbell;
      v0.2.13 DeepSeek history).
- [x] docs/research/strata.md (full: GPU, CPU/hybrid, DeepSeek v0.2.13, KV
      streaming, multi-device, Metal/M4, removal + hy4-flash successor, external
      benchmark methodology audit, pin-vs-Strata status table).
- [x] docs/research/optimization-gap-matrix.md (14 objectives × pin status ×
      relevance × correctness × porting complexity × acceptance criteria).
- [x] RESEARCH.md updated (§2b Strata synthesis; open questions 7–8: hy4flash
      identity, dsv41-vs-our-shards).
- [x] ARCHITECTURE.md updated (§3 profile/replay + doorbell + engram-thread
      design inputs; §4 multi-machine confirmation — no reference engine does
      two-machine inference).
- [x] LICENSES.md §3b (Strata MIT + component notices incl. Project Maya).
- [x] ROADMAP.md (M1A record; M1 beast-check Strata adapter).
- [x] BENCHMARKS.md §6 (apples-to-apples protocol + adapter spec; NOT executed).
- [x] 50 Strata source references verified to resolve (4 path errors fixed).
- [x] ADR-0001 untouched (amendment found no reason to change it).
- Key M1A facts: Strata = standalone engine on ggml (not a llama.cpp fork at
  HEAD); DeepSeek engine src/dsv41/ (Maya port) removed Nov 2026; hy4flash at
  HEAD is an active Engram/MTP engine of uncertain relation to DSv4.1 (open
  Q7); our pin already has #33963/#33612/#34267/#34911/#34973 — the published
  Strata leads were measured against older llama.cpp; genuine gaps = #33946-class
  prefill overlap, EXPDEC-class decode kernels, profile/replay tooling, KV
  streaming, doorbell schedule.

### Remaining (post-approval)

- M1 per ROADMAP.md (incl. Strata adapter; Strata install needs owner approval).

### Done

- [x] Environment verified: runtime repo was empty (branch `master`, no commits).
- [x] Hardware measured (see HARDWARE.md): 7800X3D, 4×16 GB DDR5-4800, RTX 2070
      (driver 621.14, CUDA 13.5), SN850X 2 TB NVMe, 1 Gbps Ethernet.
- [x] Reference repos verified untouched:
      - C:\Beast\llama.cpp @ 77d428cd108ce44220489bd8539ee296d18db498, `git status` clean.
      - MacSeek cloned to references/MacSeek @ 1c9de4501292867330afb1c4035c262143ff983f (2026-12-15), MIT.
      - Splash cloned to references/splash @ dc47951c3e2b778f3acae00dfd598eaa1be59c1b (2026-12-14), Apache-2.0.
      - references/ is gitignored — never committed.
- [x] Model footprint measured: UD-IQ2_XXS 6 shards ≈ 279.9 GB total; shards 1–3 on
      disk, 4 downloading, 5–6 pending. Download in progress — DO NOT INTERRUPT.
- [x] Deep read: MacSeek SPEC.md, docs/integration.md, docs/modules/store.md,
      docs/modules/quant.md, docs/modules/arch.md, docs/speculative.md, docs/dspark_tensors.txt.
- [x] Splash structure mapped: runtime/{engine,model,metal,ops,ane}, ExpertStore.hpp,
      DFlashDraft.hpp, docs/models.md (draft section), docs/internals.md. Splash has NO
      DeepSeek target family (grep: zero hits in runtime/model).
- [x] .gitignore created (references/, models/, build artifacts out of history).
- [x] HARDWARE.md written.
- [x] Three llama.cpp research subagents completed (RPC; MoE/quant/DeepSeek;
      spec-decode/serving). Findings folded into docs/research/llamacpp.md.
- [x] docs/research/{llamacpp,macseek,splash}.md written.
- [x] RESEARCH.md (subsystem comparison + E&V/E-U/P-A/H-S/P-E/N-S classifications).
- [x] ARCHITECTURE.md, ADR-0001 (extend pinned llama.cpp), ROADMAP.md (M1 scoped),
      BENCHMARKS.md (protocol + feasibility budget), AGENTS.md, LICENSES.md.
- [x] Verification: 47 cited source paths resolve (scripted check); reference
      repos clean (git status empty ×3); .gitignore excludes references/ and models/.
- [x] M0 documentation committed (see git log).
- [ ] STOP — await owner approval before M1.

### Key facts to carry forward

- DeepSeek-V4.1-Flash-1214 (arch `deepseek41`): 40 layers, dim 5120, 384 experts
  top-6+1 shared, MQA, hyper-connections ×4, sparse attention w/ indexer, Engram
  tables at layers 1/14 (~103 GiB IQ4_NL in the IQ1_S build; largest shard here is
  125.9 GB). MacSeek SPEC.md §2 is the authoritative shape reference.
- MacSeek = DeepSeek-V4.1-only Metal engine, MIT, no ggml/llama.cpp code, M5-tuned.
  SpecDrafter v6.2 = zero-weight spec decode; "dspark" = separate draft GGUF
  (arch `dflash`, 3-layer block drafter, MXFP4 experts).
- Splash = Apple-silicon engine, Apache-2.0, Qwen-family targets only, DFlash2
  block-parallel drafts (safetensors checkpoints, per-family), sophisticated
  ExpertStore (elastic chunks, SlotRecycler, read-ahead), KvPageTier SSD KV spilling.
- llama.cpp RPC known limitation (prior milestone): no pinned staging buffers for
  remote direct expert I/O → remote reads fall back to mmap.
- Prior validated results are in HARDWARE.md §5 / BENCHMARKS.md.

### Rules (do not violate)

- Reference repos read-only. No model downloads. No large installs w/o approval.
- Never fabricate benchmarks. No inference kernels in M0. M1 needs explicit approval.