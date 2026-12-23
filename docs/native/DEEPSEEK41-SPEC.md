# DEEPSEEK41-SPEC — Exact model & tensor contract for `DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS`

- Status: **GATE 0 audit deliverable** (read-only; no engine code).
- Date: 2026-12-20.
- Method: header-only GGUF scan of the 6 local shards (`scripts/native/gate0-header-scan.py`,
  pinned `C:\Beast\llama.cpp` `gguf-py` GGUFReader, np.memmap — tensor **data never read**),
  cross-referenced read-only against the frozen oracle `beast-m5` @ `9083e4348`
  (`src/models/deepseek41.cpp`, `src/models/deepseek4.cpp`, `src/llama-graph.cpp`,
  `src/llama-hparams.h`, `ggml/src/ggml-cpu/ops.cpp`) and `references/MacSeek/SPEC.md`
  @ `1c9de450` (documents the sibling `DeepSeek-V4.1-Flash-1017 UD-IQ1_S` build).
- Machine-readable artifacts (committed):
  - `docs/native/deepseek41-tensors.json` — all 1043 tensors: name, type, shape (ggml order),
    nbytes, shard, absolute byte offset. **Authoritative tensor table.**
  - `docs/native/deepseek41-hparams.json` — full scalar + array hyperparameters.
- Every number below is traceable to those artifacts or a cited file:line. Anything not
  verified is marked *speculation*.

---

## 1. Model identity (GGUF metadata, shard 1)

| Key | Value |
|---|---|
| general.name / architecture | `DeepSeek-V4.1-Flash-1214` / `deepseek41` |
| general.version / size_label | `1214` / **`748B-A16B`** |
| GGUF version / quantization_version / file_type | 3 / 2 / 7 (file_type is the *declared* splitter type; the real mix is §3) |
| general.alignment | absent in shard 1 (per-shard; splitter default 32 — see *speculation* note below) |
| quantized_by | Unsloth; imatrix: `unsloth_calibration_DeepSeek-V4.1-Flash-1214.txt`, 590 entries / 560 chunks |
| split.count / no | 6 / 0 (metadata shard carries `split.tensors.count = 1043`) |
| context_length | **1,048,576** |
| tokenizer | gpt2 byte-level BPE, pre-tokenizer `joyai-llm`, vocab 129,280, merges 127,741, bos=0, **eos=1, padding=1**, add_bos/add_eos = false |
| dspark (embedded metadata) | block_size 5, expert_count 128, expert_used_count 3, markov_rank 256, noise_token_id 128799, target_layers [37,38,39]; the *drafter weights* are the separate 7.43 GB `dspark-...-Q8_0.gguf` (arch `dflash`) |

Shard inventory (header scan):

| Shard | Tensor bytes | Tensors | Content |
|---|---|---|---|
| 00001-of-00006 | ~0 (metadata only) | 0 | all KV metadata + tokenizer |
| 00002-of-00006 | 46.53 GiB | 385 | layers 0..~13 |
| 00003-of-00006 | 46.52 GiB | 312 | layers ~14..~24 |
| 00004-of-00006 | 45.61 GiB | 256 | layers ~25..~34 |
| 00005-of-00006 | 15.29 GiB | 89 | layers ~35..39 + output/token_embd |
| 00006-of-00006 | 125.89 GiB | **1** | `per_layer_token_embd.weight` (Engram table), data at absolute offset **384** |
| total | **279.83 GiB** | 1043 | |

*Speculation (flagged):* shard-1 `general.alignment` was not captured by the scan; the
runtime splitter default (32) is assumed for N1 offset math until `beast-check manifest`
or a loader dump confirms it. Offsets in `deepseek41-tensors.json` are computed from the
readers' own accounting and are authoritative regardless.

## 2. Architecture constants (from `deepseek41-hparams.json`; loader: `deepseek41.cpp:23-128`, `deepseek4.cpp:12-72`)

| Constant | Value | Notes |
|---|---|---|
| n_layer | 40 | `compress_ratios` array is 43 long; entries 40..42 (=0) unused by the main graph |
| n_embd | 5120 | |
| n_embd_out (hc_dim) | 20480 | = hc_mult × n_embd |
| vocab | 129,280 | |
| hc_mult | 4 | hyper-connections; sinkhorn_iterations 20; hc_eps ≈ 1e-6 (9.999999974752427e-07) |
| norm_rms_eps | ≈1e-20 (9.999999682655225e-21) | `deepseek41.attention.layer_norm_rms_epsilon` |
| n_head / kv | 64 / **1** (MQA) | head_dim 512 (`key_length`=`value_length`=512); rope dims = **last 64** (`rope.dimension_count`=64, interleaved pairs) |
| q_lora_rank | 1280 | `attn_q_a` [5120→1280], `attn_q_b` [1280→32768=64×512] |
| o_groups / o_lora | 8 / 1024 | `attn_output_a` block-diagonal [4096, 8192] (stored 2-D; logical {4096,1024,8}, `TENSOR_ALLOW_RESHAPE` `deepseek41.cpp:176`), `attn_output_b` [8192→5120] |
| sliding window | 128 | `n_swa`; SWA type STANDARD, pattern 0 (`deepseek4.cpp:60-61`) |
| RoPE (ratio-0 layers 0,1) | freq_base 10000, no YaRN | |
| RoPE (ratio>0 layers 2..39) | freq_base 160000 (`compress_rope_freq_base`), YaRN factor 16, original ctx 65536, beta_fast 32, beta_slow 1 | `deepseek41.cpp:598-605` |
| compress_ratios | 0: layers 0,1 · 2: layers 2..19 · 1: layers 20..39 | |
| kv_source_layers | [2, 8, 14, 20] | layer L reads compressed KV of nearest source ≤ L (`deepseek41.cpp:44-66`) |
| indexer source_layers | [2, 8, 14, 20, 24, 28, 32, 36] | others reuse the nearest index source's top-k |
| indexer | 32 heads × 128 dims, top_k **512**; candidate: source layer 20, block 8, top-2048 blocks | |
| experts | **384 routed, top-6** + **1 shared**; expert_inter 2304 | |
| gating | `expert_gating_func` = 4 = **SQRT_SOFTPLUS** (loader *requires* it, `deepseek4.cpp:56-59`); `expert_weights_norm`=true, `expert_weights_scale`=**1.5** | router in F32 (`deepseek41.cpp:206-207`) |
| swiglu clamps | routed **and** shared: limit **10.0 on all 40 layers** (per-layer arrays, all 10) | semantics `ops.cpp:3758-3762`: `gate=min(g,10); up=clamp(u,±10); y=silu(gate)*up` |
| Engram (PLE) | layers **[1, 14]**; ngram_size 4; heads_per_ngram 8 → **24 hash heads per engram layer** (48 total); head_dim 256 (`embedding_length_per_layer_input`); 48 buckets ≈ 16,000,057..16,000,889 (primes); pad_token_id 2; token_map 129,280 → compressed vocab **99,092** (only 67 identity entries; many special tokens fold onto low ids) | |
| hash_layer_count | 0 | |
| MTP | **none in-graph**: `deepseek41.cpp:223-226` throws for `LLM_GRAPH_TYPE_DECODER_MTP`; speculation is the *separate* dspark GGUF (`--spec-type draft-dspark`) | N4 input |

## 3. Quant mix — the actual census (authoritative: `deepseek41-tensors.json`)

Type indices → names from pinned `ggml.h:219-249`. Bytes by type:

| Type | Bytes | n | Where |
|---|---|---|---|
| IQ2_S (22) | 60.81 GiB | 45 | routed gate/up layers 25-39; routed down layers 10-19, 35-39 |
| IQ2_XXS (16) | 35.89 GiB | 33 | routed gate/up layers 10-24; routed down layers 2-4 |
| IQ3_XXS (18) | 24.22 GiB | 15 | routed down layers 20-34 |
| IQ1_S (19) | 16.48 GiB | 20 | routed gate/up layers 0-9 |
| IQ2_XS (17) | 7.32 GiB | 6 | routed down layers 1, 5-9 |
| Q2_K (10) | 1.38 GiB | 1 | routed down layer 0 |
| Q5_K (13) | 126.18 GiB | 40 | **Engram table 125.889 GiB** + shared gate/up/down layers 27-39 (0.294 GiB) |
| Q8_0 (8) | 4.98 GiB | 217 | attention layers 0-26 (5×27); shared layers 0-26 (3×27); `token_embd.weight` |
| Q6_K (14) | 2.00 GiB | 68 | attention layers 27-39 (5×13); `output.weight`; `blk.{1,14}.engram_kv.weight` (123.047 MiB each) |
| BF16 (30) | 0.12 GiB | 27 | indexer (`attn_k`×4, `attn_q_b`×8, `proj`×8) + compressor (`kv`×4, `gate`×3) |
| F32 (0) | 0.44 GiB | 571 | all norms, sinks, hc_* (240), router (`ffn_gate_inp`×40, `exp_probs_b`×40, `exp_probs_b_vl`×40), `engram_gate`×2, `output_norm` |

**No F16, no IQ4_NL, no IQ1_M, no Q4_K/Q5_K-attn anywhere.** (The task brief's
"IQ2_XXS / IQ1_M" assumption and MacSeek's 1017 "IQ4_NL engram / IQ1_S experts" mix are
both wrong for *this* build — see §9.)

### 3.1 Per-layer expert quant map (gate/up · down)

| Layers | gate/up | down | layer experts GiB |
|---|---|---|---|
| 0 | IQ1_S (844 MiB ea) | **Q2_K** (1418) | 3.03 |
| 1 | IQ1_S | IQ2_XS (1249) | 2.87 |
| 2-4 | IQ1_S | IQ2_XXS (1114) | 2.74 |
| 5-9 | IQ1_S | IQ2_XS | 2.87 |
| 10-19 | IQ2_XXS (1114) | IQ2_S (1384) | 3.53 |
| 20-24 | IQ2_XXS | IQ3_XXS (1654) | 3.79 |
| 25-34 | IQ2_S (1384) | IQ3_XXS | 4.32 |
| 35-39 | IQ2_S | IQ2_S | 4.05 |

Shapes: gate/up `[5120, 2304, 384]`, down `[2304, 5120, 384]` (expert = outermost dim,
each expert's matrix contiguous — same convention as MacSeek SPEC §3).

### 3.2 Dense tensor contract (per layer L, from `deepseek41.cpp:166-219`)

| Tensor | Shape (ggml) | Quant (layers) | Size |
|---|---|---|---|
| `blk.L.attn_norm.weight` | [5120] | F32 | 0.020 MiB |
| `blk.L.attn_sinks.weight` | [64] | F32 | 256 B |
| `blk.L.attn_q_a.weight` | [5120, 1280] | Q8_0 (0-26) / Q6_K (27-39) | 6.64 / 5.13 MiB |
| `blk.L.attn_q_a_norm.weight` | [1280] | F32 | 0.005 MiB |
| `blk.L.attn_q_b.weight` | [1280, 32768] | Q8_0 / Q6_K | 42.5 / 32.8 MiB |
| `blk.L.attn_kv.weight` | [5120, 512] | Q8_0 / Q6_K | 2.66 / 2.05 MiB |
| `blk.L.attn_kv_a_norm.weight` | [512] | F32 | 0.002 MiB |
| `blk.L.attn_output_a.weight` | [4096, 8192] | Q8_0 / Q6_K | 34.0 / 26.25 MiB |
| `blk.L.attn_output_b.weight` | [8192, 5120] | Q8_0 / Q6_K | 42.5 / 32.8 MiB |
| `blk.L.hc_attn_fn.weight` | [20480, 24] | F32 | 1.875 MiB |
| `blk.L.hc_attn_base.weight` | [24] | F32 | 96 B |
| `blk.L.hc_attn_scale.weight` | [3] | F32 | 12 B |
| `blk.L.hc_ffn_{fn,base,scale}.weight` | same as hc_attn_* | F32 | 1.875 MiB + 96 B + 12 B |
| `blk.L.attn_compressor_kv.weight` (L∈{2,8,14,20}) | [5120, 512] | BF16 | 5.0 MiB |
| `blk.L.attn_compressor_norm.weight` (L∈{2,8,14,20}) | [512] | F32 | 0.002 MiB |
| `blk.L.attn_compressor_gate.weight` (L∈{2,8,14}, ratio 2) | [5120, 512] | BF16 | 5.0 MiB |
| `blk.L.indexer.attn_k.weight` (L∈{2,8,14,20}) | [512, 128] | BF16 | 0.125 MiB |
| `blk.L.indexer.k_norm.weight` (L∈{2,8,14,20}) | [128] | F32 | 512 B |
| `blk.L.indexer.attn_q_b.weight` (L∈{2,8,14,20,24,28,32,36}) | [1280, 4096] | BF16 | 10.0 MiB |
| `blk.L.indexer.proj.weight` (same 8 layers) | [5120, 32] | BF16 | 0.312 MiB |
| `blk.L.engram_kv.weight` (L∈{1,14}) | [6144, 25600] | Q6_K | 123.047 MiB |
| `blk.L.engram_gate.weight` (L∈{1,14}) | [5120, 4] | F32 | 0.078 MiB |
| `blk.L.ffn_gate_inp.weight` | [5120, 384] | **F32** (F32-accumulate enforced) | 7.5 MiB |
| `blk.L.exp_probs_b.bias` / `exp_probs_b_vl.bias` | [384] | F32 | 1.5 KiB ea |
| `blk.L.ffn_norm.weight` | [5120] | F32 | 0.020 MiB |
| `blk.L.ffn_{gate,up,down}_exps.weight` | §3.1 | §3.1 | 2.74-4.32 GiB |
| `blk.L.ffn_{gate,up}_shexp.weight` | [5120, 2304] | Q8_0 (0-26) / Q5_K (27-39) | 11.95 / 7.73 MiB |
| `blk.L.ffn_down_shexp.weight` | [2304, 5120] | Q8_0 / Q5_K | 11.95 / 7.73 MiB |

Non-layer tensors: `token_embd.weight` Q8_0 [5120, 129280] 670.7 MiB; `output_norm.weight`
F32 [5120]; `output.weight` Q6_K [5120, 129280] 517.8 MiB; `per_layer_token_embd.weight`
Q5_K [256, 768022850] **125.889 GiB = 135,172,021,600 B, exactly 176.00 B/row** (Q5_K,
256 elems = 8×32-elem blocks × 22 B), shard 6, abs offset 384, `TENSOR_READ_LAZY`
(`deepseek41.cpp:150-164`).

Naming note: the shared expert tensors are `blk.L.ffn_{gate,up,down}_shexp.weight` in the GGUF;
`ffn_*_chexps` is the llama.cpp `-ncmoe` regex naming (`common.h:1310-1312`, covers
`_(ch|)exps`) — same tensors. beast-native ledger/spec use the GGUF names.

### 3.3 Stage byte totals (blk.* tensors only; engram table separate)

| Stage | Routed experts | Dense | Total |
|---|---|---|---|
| layers 0-32 (Windows) | 117.20 GiB | 5.75 GiB | **122.96 GiB** |
| layers 33-39 (Mac) | 28.91 GiB | 0.92 GiB | **29.83 GiB** |
| output head + token_embd | — | — | 1.16 GiB |
| Engram table (shard 6) | — | — | 125.89 GiB |

Dense per-layer range: 133.6 MiB (plain layer) → 319.0 MiB (layer 14: + engram_kv 123 MiB
+ indexer q_b/proj + compressor). Full per-layer table: `deepseek41-tensors.json`.

## 4. Forward pass (normative; oracle = `beast-m5` `deepseek41.cpp`, 1247 lines)

Per-token stream `h ∈ R^{4×5120}` (4 hc copies). Line cites are `deepseek41.cpp` unless noted.

```
h        = repeat_4d(token_embd[tok], 4 copies)            # :1040
pre_prev = ∅  (layer 0 attn collapses with identity: view of h copy 0)   # :1164-1166
for L in 0..39:
  # --- Engram injection (ONLY layers 1 and 14; BEFORE the block) ---    # :1141-1145
  if L in {1,14}: h = engram(h, rows[L])                  # build_engram :540-575 (§5)
  # --- attention sublayer ---
  (attn_pre, attn_post, attn_comb) = hc_mixes(h, hc_attn_*)              # deepseek4.cpp:401-455 (§4.1)
  x = hc_pre(h, pre_prev)          # L=0: h[0] copy, no mix              # :1165
  x = rmsnorm(x, attn_norm)                                                 # :1168
  x = attention41(x, L)                                     # :577-947 (§4.2)
  h = hc_post(x, h, attn_post, attn_comb)        # out[i]=post[i]*x+Σ_j comb[j,i]*h[j]  # :1173, deepseek4.cpp:457-492
  # --- ffn sublayer ---
  (ffn_pre, ffn_post, ffn_comb) = hc_mixes(h, hc_ffn_*)                     # :1177
  pre_prev = ffn_pre
  x = hc_pre(h, attn_pre)            # NOTE: FFN uses the LAGGED attn pre-mix (matches MacSeek SPEC §3)  # :1180
  x = rmsnorm(x, ffn_norm)                                                # :1187
  logits = x · ffn_gate_inp          # F32 accumulate                     # :1190, :206-207
  probs  = sqrt(softplus(logits))                       # llama-graph.cpp:2496-2499
  sel    = top6(probs + exp_probs_b)                    # llama-graph.cpp:2508-2511, 2552 (bias NOT in weights)
  w      = probs[sel] / (Σ+1e-20) * 1.5                 # llama-graph.cpp:2586-2604 (deepseek41 1e-20 branch)
  y      = Σ_e w_e · down_e( swiglu_clamp(gate_e x ⊙ up_e x, 10) )        # :2689-2693 → ops.cpp:3758-3762
  y_sh   = down_sh( swiglu_clamp(gate_sh x ⊙ up_sh x, 10) )               # :1213-1218, :2270-2274
  h      = hc_post(y + y_sh, h, ffn_post, ffn_comb)                       # :1220-1223
logits = output( rmsnorm( hc_pre(h, pre_prev) ))        # no hc_head: collapse with LAST FFN pre-mix  # :1235-1245
```

### 4.1 hc_mixes (deepseek4.cpp:401-455) — exact ops

`flat = reshape(h, [20480, nt])`; `flat_norm = rmsnorm(flat, 1e-20)`;
`mixes = hc_fn[20480→24] · flat_norm` (F32 matvec). With `s=hc_scale[3]`, `b=hc_base[24]`:

- `pre[j]  = sigmoid(mix[j]·s0 + b[j]) + eps`, j∈0..3
- `post[i] = 2·sigmoid(mix[4+i]·s1 + b[4+i])`, i∈0..3
- `comb[j][k] = mix[8+4j+k]·s2 + b[8+4j+k]` → reshape [4,4,nt] → **sinkhorn**: softmax over
  dst (rows), +eps, col-normalize (÷(colsum+eps)), then 19× (row-normalize, col-normalize),
  each with +eps in denominators (`build_hc_sinkhorn` deepseek4.cpp:352-387; iters=20).

`hc_pre(x, w) = Σ_j w[j]·x[j]`. `hc_post(x, res, post, comb)[i] = post[i]·x + Σ_j comb[j][i]·res[j]`.

### 4.2 attention41 (deepseek41.cpp:577-947)

1. `qr = rmsnorm(wq_a·x, q_a_norm)`; `q = reshape(wq_b·qr → [64, 512])`; RoPE on **last 64**
   dims (`rope_ext` + `rope_set_offset(448)`); per-layer RoPE params by compress ratio (§2).
2. `kv = rmsnorm(wkv·x, kv_norm)` [512]; RoPE last 64. Window ring: 128 rows/layer (raw K cache;
   quantized K caches store the Hadamard-rotated window — `k_rot`/`llama_mul_mat_hadamard`, :815-820).
3. **Compressor** (kv_src layers 2,8,14,20): `state_kv = comp_wkv·x`; `state_score = comp_wgate·x`
   (only ratio 2 → layers 2,8,14; ratio 1 → zero score, :635). Groups of `ratio` consecutive
   tokens pooled by per-channel softmax(score) over the group; `comp = rmsnorm(pooled, comp_norm)`;
   RoPE at `group_index*ratio` with the compressed table; `ik = rmsnorm(indexer.attn_k·comp, k_norm)`
   + RoPE; cached row = `concat(comp[512], ik[128])` = 640 dims (:633-680).
4. **Indexer top-k** (indexer-src layers 2,8,14,20,24,28,32,36): `iq = rope(indexer.wq_b·qr → [32,128])`;
   `iw = indexer.proj·x / sqrt(128·32)`; `score[t] = Σ_h relu(iq_h·ik_t)·iw_h` + visibility mask
   (position t visible iff `t < (query_pos+1)//ratio`, :740-752); layer 20 additionally picks
   **candidate blocks** (block-of-8 max score, newest block pinned +1e30, top-2048, :755-764);
   layers 24-36 mask scores to the source's candidate blocks (:765-788); `top_k = top512(score)` (:790).
5. **Attention**: keys = window(128) ∪ compressed rows of the read layer (`get_comp_read_layer`),
   per-query mask = window-mask ⊕ top-k visibility (invisible top-k rows = -inf); softmax includes
   per-head **sink logit** `attn_sinks[h]` in the denominator only; `kq_scale = 512^-0.5`; K==V (MQA).
   Two execution paths: sparse-gather FA (sorted top-k rows; decode nt≤32 / prefill nt==n_stream, :833-897)
   vs dense-masked over [window | all compressed rows] with `n_kv_max = min(raw,128)+512` (:898-925).
   `LLAMA_DSV41_SPARSE=0` forces the dense path (:14, :953-954).
6. Output: inverse-RoPE last 64 (:932-936); reshape [64,512] → 8 groups × 8 heads;
   `wo_a` block-diagonal (group g reads heads 8g..8g+7 → rows g·1024..+1023) → [8192] → `wo_b` → [5120] (:938-944).
7. **KV pruning (llama.cpp-specific)**: after the last kv_src (layer 20), layers 21-39 execute on a
   sliced row window (`keep_window = n_swa + n_rs_seq`, :976-1135). Memory optimization; numerically
   equivalent for visible tokens. beast-native N1 must reproduce *visible-token* equivalence, not the
   slicing mechanics.

## 5. Engram mechanics (the 126 GiB table)

**Hash** (`engram_hash`, deepseek41.cpp:242-280; reference `engram.py` NgramHashState):
per engram layer e ∈ {0→L1, 1→L14}, per token at absolute position pos:

```
toks[0] = token_map[tok];  toks[s] = token_map[tok[pos-s]]  (s=1..3)
  — pos-s < 0 or dead token → pad = token_map[2] = 2;  once blocked, ALL longer shifts are pad
mult = ple.layer_multipliers[e*4 .. e*4+3]        (u64)
primes/offs = ple.head_{vocab_sizes,offsets}[e*24 .. e*24+23]
rolling = toks[0]*mult[0]                         (u64 wrap-around)
for o in 1..3:
    rolling ^= toks[o]*mult[o]
    for h in 0..7:  col = (o-1)*8 + h
        row[e][col] = rolling % primes[col] + offs[col]      # int32
```

Max row = 752,021,961 + 16,000,889 = **768,022,850** = table rows exactly.

**Gather** (:1001-1016, :363-383): both layers' id vectors are computed in `set_input` and
**batch-prefetched** (`llama_prefetch_rows` → Windows `PrefetchVirtualMemory` over merged page
ranges, `llama-mmap.cpp:1065-1127`) so the lazy table gets one batched readahead before the first
gather; the `ggml_get_rows` gathers sit right after the token embedding and share the first graph
split ("the table stays on the host"). Rows reshape to `[24×256=6144, nt]`.

**Injection** (`build_engram`, :540-575), at the START of layers 1 and 14 (before the block):

```
kv    = engram_kv[6144→25600] · rows                 # 25600 = 5120*(hc+1): key[4×5120] + value[5120]
key   = kv rows 0..4*5120-1 viewed [5120, 4];  value = next 5120
dot   = Σ_j rmsnorm(x)_j · rmsnorm(key)_j · engram_gate_j        / sqrt(5120)     (F32)
gate  = sigmoid( copysign( sqrt( max(|dot|, 1e-6) ), dot ) )      # sign(0)=+1
x     = x + value ⊗ gate   (value broadcast over the 4 hc copies)
```

(Identical algebra to MacSeek SPEC §3: `rsqrt(mean x²)·rsqrt(mean key²)` folded into the two rmsnorms.)
Embedding/image tokens hash DEAD and get gate 0 via `engram_keep` (:385-393) — text-only runs never hit this.

**Access pattern & paging floor (computed, not guessed):**

- Lookups/token: 2 layers × 24 rows = **48 rows/token** × 176 B = **8,448 B/token** of row bytes.
- Rows are uniform-random over 768.0M rows = 126 GiB = **33.55M 4-KiB pages**; a 176-B row lands
  in a distinct page with probability ≈ 1 − (175/4096) per sibling access. Between-token page
  reuse exists only when an n-gram repeats (diverse text: rare; measured exactly by
  `scripts/native/gate0-engram-rows.py` on the captured golden tokens).
- **Floor estimate: ~48 random page references/token** ⇒ ~192 KiB/token at 4-KiB granularity
  (prefill: batched `PrefetchVirtualMemory`; decode: per-token). Whether this binds depends on
  fault latency and cache-manager read granularity — the Gate-0 oracle script measures the real
  decode-phase `page_faults`/`read_bytes` (M2-3b hooks) and the exact per-token offsets from the
  hash, so N1/N3 size the engram row cache / prefetch tier from data.
  *Speculation (flagged):* NVMe cache-manager read granularity > 4 KiB would raise SSD bytes above
  the page-granularity floor; the empirical capture bounds it.

## 6. Kernel-design consequences (AVX-512 / sm_75 / Metal)

1. **Six routed-expert quant formats, not two**: IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, Q2_K —
   each needs a dequant→FMA path (IQ2-family: 2-bit + grid/ksigns tables; Q2_K: super-block K-quant).
   The brief's "IQ2_XXS/IQ1_M" pair covers only 12.7% of expert bytes (IQ2_XXS 35.9 of 146.1 GiB...
   actually IQ2_S is the single largest at 60.8 GiB). **IQ2_S and IQ3_XXS are mandatory**; IQ1_M does
   not exist in this build.
2. **Engram = Q5_K rows (176 B)**: decode does `get_rows` gathers + a [6144→25600] GEMV per engram
   layer per token — Q5_K dequant on gathered rows, not a streaming scan. Engram table is
   host-resident/lazy on Windows in every planned topology (126 GiB cannot fit anywhere).
3. **Attention Q8_0/Q6_K + BF16 indexer/compressor + F32 router/hc/norms**: sm_75 has FP16 tensor
   cores only (no BF16/FP8 hardware, HARDWARE.md §1) — BF16 indexer matmuls need FP32/FP16-upcast
   paths; Q8_0/Q6_K GEMV/GEMM need proven sm_75 kernels (llama.cpp CUDA IQ/Q-kernel coverage for
   `mul_mat_id` on Turing is *unverified* — carried over from M6-PLAN §1.6 gap 3).
4. **Router is F32-enforced** (`prec_policy GGML_PREC_F32`, deepseek41.cpp:207): [5120→384] F32
   GEMV + sqrt/softplus/top-6 per token per layer — keep F32, it is 7.5 MiB/layer, cheap.
5. **HC mixes are F32 [20480→24] matvec ×2/layer + 20-iteration sinkhorn on [4,4]** — small but
   on the critical path twice per layer; sinkhorn is sequential (20 iters) — fuse it.
6. **Engram gate uses copysign/sqrt/sigmoid on a per-token scalar** — trivial elementwise. The real
   per-token cost at layers 1/14 is the `engram_kv` Q6_K GEMV [6144→25600] ×2 layers: 123.047 MiB
   read per token per layer = **246 MiB/token total**. `engram_kv`/`engram_gate` (0.24 GiB combined)
   are dense per-layer tensors that stay resident on whichever node owns layers 1/14 (Windows in
   every planned topology); only the 126 GiB *table* is paged. At DDR5 55-65 GB/s the resident
   engram_kv reads cost ~4 ms/token — inside budget but visible; keep them pinned/resident, never
   streamed. (Cross-check: MacSeek SPEC §2's 5.91 GiB/token dense figure for the 1017 build omits
   engram_kv; our dense/token ≈ 7.7 GiB incl. it — see ADR-0003 ledger.)
7. **MQA kv_heads=1**: KV cache is tiny per token (512 K + 512 V... K==V latent: 512 dims) —
   window 128 rows × 40 layers + compressed caches (sources 2,8,14,20) + index keys. State is
   GPU/Mac-resident; not a bandwidth problem.
8. **1M context** (`context_length`): N1-N3 gate at 2K-4K ctx; long-ctx (compressed KV at 200K+,
   YaRN tables) is a later scope item — the compress-ratio machinery (2 groups→1, then 1:1) must be
   in the N1 state design even if untested at depth.

## 7. KV / state geometry (for N1; `llama-kv-cache-dsv4.h`, ISWA-based)

- Raw/SWA token cache: window 128 rows/layer, K-only latent 512 (K==V), optional Hadamard rotation
  for quantized caches.
- Compressed block caches: 4 sources (layers 2,8,14 ratio 2; layer 20 ratio 1), storage-only;
  visibility/block planning in `llama_kv_cache_dsv4_context` (csa/hca plans, `n_rs_seq`).
- Index keys: 128-dim per compressed position for the 4 kv sources; candidate-block plan from layer 20.
- Per-token stream state: hc copies [4×5120] F32 + `pre_prev` [4] + engram token history (last 3 ids).

## 8. Diffs vs MacSeek 1017 UD-IQ1_S (same arch `deepseek41`, different build)

| Item | MacSeek 1017 | Ours 1214 |
|---|---|---|
| experts | IQ1_S (gate/up 34L, down 20L) + IQ2_XXS mix | **IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/Q2_K** 6-way mix (§3.1) |
| attention | Q6_K (0-26) / Q5_K (27-39) | **Q8_0 (0-26) / Q6_K (27-39)** |
| shared | Q6_K/Q8_0 (14-26) | **Q8_0 (0-26) / Q5_K (27-39)** |
| engram table | IQ4_NL, 144 B/row, 103 GiB | **Q5_K, 176 B/row, 125.89 GiB** |
| engram_kv | Q6_K [6144, 25600] | same shape/type |
| token_embd / output | Q6_K / Q6_K | **Q8_0** / Q6_K |
| ctx | 200K target | metadata 1,048,576 |

Forward-pass algebra matches (HC/sinkhorn, lagged FFN pre-mix, sqrt-softplus+1.5 routing, swiglu
clamp ±10/10, engram gate) — MacSeek SPEC §3 remains a valid *cross-check*, but **the oracle for
numerics is `beast-m5`, not MacSeek** (different quant mix ⇒ different rounding; parity is
tolerance-based, §N1).

## 9. Surprises / corrections to the brief

1. **No IQ1_M anywhere**; engram is **Q5_K**, not IQ4_NL. The "IQ2_XXS/IQ1_M dequant pack" scope
   is wrong; the pack must cover 6 expert formats (§6.1).
2. **`compress_ratios` array is 43 entries** for 40 layers (trailing zeros unused); the loader
   accepts it (`deepseek4.cpp:48-54`). N1 parsers must not assume len == n_layer.
3. **llama-bench diag captures RANDOM prompt tokens** (`std::rand() % n_vocab`,
   `llama-bench.cpp:2170-2172`, no `srand` anywhere in the tool). The diag JSON records the exact
   captured ids, so golden replay is deterministic regardless of CRT rand behavior — but the
   "golden prompt" for logits is a random-token batch, NOT a text prompt. The text-prompt golden
   artifact comes from `llama-completion` (Run 2 of the Gate-0 script).
4. **`record_diag_greedy_token` has no caller in beast-m5** — the diag `greedy` array is always
   empty from frozen binaries; the 32-token greedy golden is the llama-completion text capture
   (token ids are not emitted by any frozen tool; N1 parity uses text + top-k logits + EOS rank).
5. **Engram prefetch is real and batched** (`PrefetchVirtualMemory` over all ubatch rows before the
   first gather) — N3's engram tier must beat/augment this, not rediscover it.
6. `exp_probs_b_vl.bias` (vision router bias) exists per layer; text-only runs never use it
   (`deepseek41.cpp:1193-1197`). Ignored for beast-native text scope (flagged, not deleted).
7. dspark drafter metadata is embedded in the main GGUF but drafter **weights** are the separate
   7.43 GB `dflash` GGUF; `deepseek41` explicitly refuses in-graph MTP graphs. N4 "MTP" = dspark
   draft + verify, matching the frozen engine's `--spec-type draft-dspark` path.
