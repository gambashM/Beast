# beast-native N1 engine design — the implementation contract

Status: DESIGN LOCKED 2026-12-20. Every item cites the frozen oracle
(`beast-engine` @ 9083e4348) or the verified port-notes
(`docs/research/n1-deepseek41-port-notes.md`). This is the blueprint for
`crates/beast-native` `attention.rs` + `engine.rs` forward + engram inject;
the parity process is the owner's guardrail set (N1 resume directive).

Foundations already built + verified (green): quant (bit-exact + D11 matmul
pipeline), loader (table↔shards, hparams, lazy weight access), ops
(rmsnorm/rope/softmax+sinks/topk/sinkhorn/act/moe/threads), tokenizer (golden
parity), engram hash (100% exact vs gate0), HC×4 (`hc.rs`), MoE (`moe.rs`),
`beast-check oracle` gate. Design below is dense-recompute (no incremental KV
state machine) per port-notes §3/§5.

## 1. Dense-recompute architecture (no state machine)

Every forward value is a pure function of the token sequence:
- **Prefill** (Replay 1): `forward(tokens[0..2048])` → per-position logits.
- **Decode** (Replay 2): step t = `forward(tokens[0..t])` → argmax of the last
  position → append. Dense recompute; max len 65 << 128 so no ring wrap.
- Gather path == dense path (same keys+mask, sorted order — deepseek41.cpp:832),
  so N1 implements the dense path only (deepseek41.cpp:898-924).
- Pruning: N1 computes densely; equivalent for single-full-prefill final logits
  (port-notes §5.5). No pruning.

## 2. DSV4 cross-layer routing (deepseek41.cpp:44-82, derived)

`kv_source_layers=[2,8,14,20]`, `indexer.source_layers=[2,8,14,20,24,28,32,36]`,
`compress_ratios` (40 used of 43): L0-1=0, L2-19=2 (CSA), L20-39=1 (HCA).
Per-layer `kv_src[il]`/`topk_src[il]` = the LAST source layer at or below il
(the `last_kv`/`last_idx` carry in the loop). Resulting tables:

| layers | ratio | kv_src (comp-KV source) | topk_src (indexer source) |
|---|---|---|---|
| 0-1   | 0 | -1 (window only) | -1 |
| 2-7   | 2 | 2  | 2  |
| 8-13  | 2 | 8  | 8  |
| 14-19 | 2 | 14 | 14 |
| 20-23 | 1 | 20 | 20 |
| 24-27 | 1 | 20 | 24 |
| 28-31 | 1 | 20 | 28 |
| 32-35 | 1 | 20 | 32 |
| 36-39 | 1 | 20 | 36 |

- **Source layers** (`kv_src[il]==il`): 2, 8, 14, 20 produce comp rows from
  their own window K. **Consumers** read their source's comp rows.
- **Indexer sources** (`topk_src[il]==il`): 2, 8, 14, 20, 24, 28, 32, 36 produce
  top-k selections; consumers read theirs.
- **cand_src=20**, block_size=8, topk_blocks=2048 (LLAMA_INDEXER_CANDIDATE_*).
  Level-1 (pick blocks) at L20; level-2 (score inside blocks) at consumers
  24/28/32/36 (share L20's ratio 1 — deepseek41.cpp:77-81).
- `indexer_top_k=512`, `indexer_n_head=32`, `indexer_head_size=128` (hparams).

## 3. State architecture (dense, per-forward locals)

For a sequence of `nt` tokens, the forward holds (per the layers that need them):
- **Window K**: per layer, `K[p] = rope(norm(wkv·x[p]))` [n_embd_head=512, nt],
  MQA (n_head_kv=1). Attention at p sees window `max(0,p-127)..p` (n_swa=128,
  mask-enforced). **F16 storage**: K is stored via `f32_to_fp16`→`fp16_to_f32`
  before the attention dot (guardrail 1; mirrors `-ctk f16`, D4).
- **Comp rows** (ratio!=0 layers): group g covers tokens `[g·ratio, g·ratio+ratio)`.
  Fires at `(pos+1)%ratio==0` (llama-kv-cache-dsv4.cpp:541). Row = pool of the
  group's SOURCE-layer window-K rows: `v/s = get_rows(src, read_idxs)` → reshape
  `[512, ratio, n_blocks]` → per-channel softmax(s) → `Σ v·softmax` → rmsnorm
  (comp_norm) → comp latent [512]; index key `ik = rope(norm(indexer_attn_k·comp),
  write_pos, 128-64)`; comp row = concat `[comp_latent(512, roped@write_pos) |
  ik(128, roped)]` = 640-d (deepseek41.cpp:649-668). `write_pos = pos+1-ratio`.
  ratio==1 (HCA): score=0 → pooling identity (comp row = source row, roped).
- **Indexer** (deepseek41.cpp:700-791): `iq = rope(indexer_attn_q_b·qr, pos,
  128-64)`; `iw = indexer_proj·cur / sqrt(128·32)` (= /64); score =
  `Σ_h relu(iq_h·k_t)·iw_h + mask`, visibility `t < (pos+1)//ratio`; top-512.
- **Cand blocks** (L20): pad comp rows to `n_blk·8` with -inf, pool-1d MAX
  kernel 8, add cand_pin (newest block +1e30), top-2048 blocks. Consumers
  24/28/32/36 mask scores to selected blocks, then top-512.
- **Engram history**: last 3 token ids per position (engram hash `prev` window).

Dense layout choice: comp rows + window K computed for ALL positions up front
(per source layer), so consumers index them directly. No persist planes /
snapshots / ring (those are incremental-decode mechanics; dense recompute
reproduces them — port-notes §3).

## 4. Module breakdown

- `attention.rs` — `build_attention41` port (deepseek41.cpp:577-947):
  q/kv projection+rope@448, comp-row build+read (cross-layer via §2 tables),
  indexer + cand blocks, dense attention (window ∪ selected comp rows,
  denominator-only sinks, kq_scale=512^-0.5), inverse-rope (rope_ext_back),
  wo_a/wo_b output projection. Pure over (activations, weights, state slices).
- engram inject — `build_engram` (deepseek41.cpp:540-575): `kv = engram_kv·rows`
  [25600, nt]; key = first 4×5120, value = last 5120; `dot = Σ_j
  rmsnorm(x)_j·rmsnorm(key)_j·egate_j / sqrt(5120)`;
  `gate = sigmoid(copysign(sqrt(max(|dot|,1e-6)), dot))` (sign(0)=+1); ×keep;
  `x += repeat(value→[5120,4,nt]) ⊗ gate`. rows from engram hash (§ verified) +
  D1 sparse preads (192 KiB page-aligned scratch, 48 rows/token).
- `engine.rs` forward — orchestration (deepseek41.cpp:949-1247):
  embed → repeat to hc=4 → per layer [engram inject (L1,14) → hc_mixes(attn) →
  hc_pre(copy-0 at L0) → attn_norm → attention → hc_post → hc_mixes(ffn) →
  hc_pre → ffn_norm → moe_ffn + shared → hc_post → cvec] → final hc_pre →
  output_norm → output head (Q6_K) → logits. Integrates `hc.rs` + `moe.rs`.
- diag emit — diag-schema JSON (input_tokens, per-token top-20, eos_rank/score,
  has_nan/has_inf, greedy ids) for `beast-check oracle`.

## 5. F16 KV rounding (guardrail 1)

Window K AND comp-row KV stored F16 in the oracle (`-ctk f16`). Before every
attention/comp dot product, route K (and comp latent/key) through
`f32_to_fp16 → fp16_to_f32` (quant::fp16, F16C NaN rule, golden-tested) so the
dot products see the same rounded values as the oracle. Hadamard k_rot is OFF
with -ctk f16 (llama-kv-cache.cpp:303-320) — no rotation.

## 6. Parity process (owner guardrails)

1. **Replay 2 fast-fail**: single 33-token forward on gate0-prompt.txt → check
   generated token #1 == golden-completion.txt[0] BEFORE all 32 steps.
2. **Timing check**: measure the 33-token pass wall time. 32 dense-recompute
   passes over lengths 33..64 ≈ 1552 token-passes. If 1 pass > 30-45 s, add a
   minimal **append-only KV buffer** (no ring wrap / pruning; max len 65 < 128)
   for the decode loop instead of 20+ min per debug iteration.
3. **Replay 2 full**: 32-step greedy → `beast-check oracle --golden-text
   gate0/golden-completion.txt --native-text <out>` → exact text match.
4. **Replay 1** ONLY after Replay 2 passes: 2048-token forward → `beast-check
   oracle artifacts/native/gate0/diag-bench.json <out>` (score_delta ≤1e-2,
   topk_overlap ≥0.9, EOS rank/score, zero NaN/Inf).
5. N1 closeout: confirm THEORY.md hybrid-decode row + wire-payload audit
   (PRESENT — verified), full workspace gates, report, STOP for N2.

## 7. Parity hazards (port-notes §5)

- Tie order (MoE top-6 / indexer top-k): deterministic value-desc/index-asc in
  ops; exact-tie divergence measure-zero for F32. If greedy diverges: check
  top-2 margin first.
- Activation quantization (Q8_K/Q8_0/BF16) reproduced via quant::matmul (D11).
- Reduction-order residuals ~1e-6 (sequential vs SIMD lanes) — tolerances absorb.
- F16 KV rounding via D12 fp16 (golden-tested).