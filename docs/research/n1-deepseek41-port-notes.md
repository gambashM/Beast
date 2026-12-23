# N1 port notes — exact oracle math for the beast-native forward pass

Condensed from four read-only audits of the frozen oracle (`beast-engine` @
`9083e4348`, branch `beast-m5`), 2026-12-20. Every item cites file:line in
that tree. This is the implementation contract for `crates/beast-native`
(ops/tokenizer/forward). Marked items are verified; anything else is NOT
verified until the parity tests say so.

## 1. RoPE / YaRN (audit 1)

- Rope type: `LLAMA_ROPE_TYPE_NORM` (= GGML_ROPE_TYPE_NORMAL, consecutive
  pairs) for deepseek4/41 — arch-table lookup, NOT metadata
  (`src/llama-model.cpp:3413-3501`, assigned `:1841`).
- Per-layer regime (`src/models/deepseek41.cpp:598-605`):
  - ratio==0 (layers 0,1): base=10000 (`rope.freq_base`), freq_scale=1.0,
    ext_factor=0, attn_factor=1.0, betas 0, n_ctx_orig 0.
  - ratio>0 (layers 2..39): base=160000 (`compress_rope_freq_base`),
    freq_scale=1/16=0.0625 (`rope.scaling.factor`=16 → `llama-model.cpp:1757-1762`),
    ext_factor=1.0 (metadata has NO ext key → yarn default `llama-context.cpp:325-327`),
    attn_factor=`dsv4_rope_attn_factor` = 1/(1+0.1·ln(16)) (`models.h:1361-1367`)
    which CANCELS ggml's mscale (`ggml-cpu/ops.cpp:6359`) → effective mscale 1.0,
    betas 32/1, n_ctx_orig 65536.
- Freq table (`ggml-cpu/ops.cpp:6341-6379, 6533-6536, 6561-6589`):
  `theta_scale = base^(-2/n_dims)` (n_dims=64);
  corr_dims via `ggml_rope_yarn_corr_dims` (`ggml.c:4527-4539`, truncate=true):
  `corr_dim = n_dims·ln(ctx/(beta·2π))/(2·ln base)`; start=floor→15, end=ceil→25
  for the compressed regime (arith derived; recompute in-port and unit-test).
  Per pair j (i0=2j): `te=θ; ti=fs·te; ramp=(1-clamp01((j-start)/max(0.001,end-start)))·ext;
  θ_eff=ti·(1-ramp)+te·ramp; mscale=attn·(1+0.1·ln(1/fs)); cos[j]=cos(θ_eff)·mscale;
  sin[j]=sin(θ_eff)·mscale·(back?-1:+1); θ*=theta_scale`. ext==0 → θ_eff=ti, mscale=attn.
- Application (`ops.cpp:6452-6469, 6596-6598, 6611-6624`): NORMAL type, pairs
  (2j, 2j+1) within window [n_offs, n_offs+64); `ggml_rope_set_offset(t,448)`
  (`ggml.c:4584-4595`, params[15]); rotation `dst0=x0·c-x1·s, dst1=x0·s+x1·c`;
  everything outside the window copied verbatim. Inverse = same with sin negated
  (`ROPE_BACK`, `ops.cpp:6658-6682`).
- Compressed-row rope positions: `state_write_pos = pos+1-ratio = group_index·ratio`
  (first token of the group) — `llama-kv-cache-dsv4.cpp:541-549`; used at
  `deepseek41.cpp:664-665` for comp latent + index keys (n_nope=448 for comp,
  n_idx_embd-64 for ik).
- GOTCHA: ggml builds the theta cache to the FULL row width (512) but only the
  first n_dims=64 are used; offset does NOT shift theta.

## 2. Tokenizer — joyai-llm + GPT-2 BPE (audit 2)

- Pipeline: UTF-8→codepoints (invalid→U+FFFD) → special-token literal partition
  (parse_special=true) → 3-pass pre-tokenize → GPT-2 byte encode per chunk →
  BPE merges → id resolve. NO NFC (`llama-vocab.cpp:736-738`).
- Pre-tokenizer (`llama-vocab.cpp:339-348`, shared with deepseek3/hunyuan/hy_v4),
  sequential offset-refinement (`unicode.cpp:2102-2311`):
  1. `\p{N}{1,3}` → custom digits splitter (`unicode.cpp:1179-1221`): digit runs
     split 3-from-left, remainder last; non-digit prefix flushed as its own chunk.
  2. CJK `[一-龥぀-ゟ゠-ヿ]+` → custom splitter (`unicode.cpp:1305-1349`):
     is_cjk = 0x4E00-0x9FA5 || 0x3040-0x309F || 0x30A0-0x30FF; each maximal run
     = one chunk.
  3. Main pattern → NO custom handler → std::regex ECMAScript on COLLAPSED text
     (`unicode.cpp:2161-2188, 2222-2266`): codepoints <128 kept; ≥128 → 1 category
     byte (N→0xD1, Lt/Lm/Lo→0xD2, P→0xD3, M→0xD4, S→0xD5, Lu→0xD6, Ll→0xD7,
     other→0xD0; non-ASCII whitespace→0x0B NOT 0x85). `\p{X}` rewritten to char
     classes of those bytes + ASCII ranges (`unicode.cpp:2114-2145`). Leftmost-
     first; GAPS BETWEEN MATCHES BECOME CHUNKS (`unicode.cpp:894-929`).
     Alternatives: (1) ASCII-punct+[A-Za-z]+; (2) [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+;
     (3) ` ?[\p{P}\p{S}]+[\r\n]*`; (4) `\s*[\r\n]+`; (5) `\s+(?!\S)`; (6) `\s+`.
     RUST PORT: the `regex` crate has NO lookahead — hand-write a leftmost-first
     scanner for these 6 alternatives over the collapsed representation, or add
     fancy-regex. This is the highest-fidelity-risk item.
- Byte encode (`unicode.cpp:155-174, 210-222`): GPT-2 map — identity 0x21-0x7E,
  0xA1-0xAC, 0xAE-0xFF; the 69 unmapped bytes → U+0100.. in ascending byte order
  (0x20→Ġ U+0120, 0x0A→U+010A, ...).
- BPE (`llama-vocab.cpp:702-877`): rank map from merges, split at FIRST space at
  index ≥1 (`:2310-2333`); duplicate pairs → FIRST occurrence wins. Per chunk:
  symbols = UTF-8 chars; global priority queue, comparator = lowest rank, tie →
  smallest left index (`:255-283`) = HF-tokenizers-style min-(rank,pos); stale
  entries skipped by size check. Id resolve: vocab map (duplicate strings →
  LAST/highest id wins, `:2927-2934`); miss → per-raw-byte fallback, multi-byte
  byte-level chars SILENTLY DROPPED (`:855-871`, quirk — replicate).
- Special tokens: attr CONTROL|USER_DEFINED|UNKNOWN (`token_type` metadata;
  default NORMAL if absent), literal substring match, longest-text-first
  (`:3488-3503, 3718-3834`); LSTRIP/RSTRIP not set for joyai. add_bos=false →
  no BOS/EOS appended even with add_special=true (`:669-685, 3960-3989`).
- Detokenize (`:4278-4397, 4145-4272`): no clean_spaces (joyai), no space
  prefix; NORMAL tokens → `llama_decode_text` (`:3861-3880`): each codepoint →
  inverse byte map → raw byte; unmapped codepoint → literal
  `"[UNK_BYTE_0x..."` marker (appends WHOLE token text — upstream quirk `:3875`).
  CONTROL/UNKNOWN render "" unless special=true.
- `-f` path: file read whole, EXACTLY ONE trailing '\n' popped
  (`common/arg.cpp:1840-1851`); -no-cnv → prompt verbatim, no template
  (`tools/completion/completion.cpp:272-275`).
- Greedy `--temp 0`: pure argmax, strict `>`, first max wins, NO RNG
  (`llama-sampler.cpp:1054-1061, 1114-1121`; chain → greedy
  `common/sampling.cpp:410-415`). `--ignore-eos`: -INFINITY bias copied onto ALL
  EOG ids (`common/common.cpp:1826-1839`) — EOS BANNED, generation continues.
  EOG set = `special_eog_ids` (`llama-vocab.cpp:3320-3410`: eos/eot/eom + FIM
  pad/rep/sep + text-matched ends) — READ THIS RANGE when implementing the
  bias set for Replay 2.
- Metadata keys: tokens/merges required; scores/token_type optional (len ≥
  vocab); bos/eos/eot/eom/padding ids optional (gpt2 defaults bos=eos=11);
  add_bos/add_eos optional.

## 3. DSV4 KV state machine (audit 3)

- Window: K-ONLY cache (K==V, 512-dim RoPE'd wkv output), storage type = `-ctk`
  (F16 in the oracle replay), ISWA ring capacity pad(min(n_ctx, n_swa+n_ubatch),
  256) per stream; the 128 limit is MASK-only (`is_masked_swa`: mask iff
  p1-p0 ≥ n_swa, `llama-hparams.h:580-591`). Mask ∈ {0, -inf}, F16 when
  flash_attn else F32 (`llama-graph.cpp:1050-1069`).
- n_rs_seq = 0 default → keep_window = 128 (`deepseek41.cpp:986`).
- Compressed rows: 640-dim = [comp_latent 512 roped | index_key 128 roped]
  (`deepseek41.cpp:663-668`). CSA ratio 2 (sources 2,8,14), HCA ratio 1 (source
  20). Firing: `(pos+1) % ratio == 0` (`llama-kv-cache-dsv4.cpp:541`); row id =
  pos/ratio; write_pos = pos+1-ratio. Persist plane: row pos % state_size per
  token (`:525-539`). Read: per completed block, `ratio` source rows
  (`:561-564`) — current-ubatch tokens from scratch columns, older from persist
  planes. get_comp_read_layer(il) = dsv41_kv_src[il] (single-device).
- Compressor pooling (`deepseek41.cpp:649-660`): v/s = get_rows(src, read_idxs)
  → reshape [512, ratio, n_blocks] → permute → `comp = Σ_axis0(v · softmax(s))`
  (softmax over the RATIO/group dim, per channel) → permute back → rmsnorm
  (comp_norm). Ratio 1: score = 0-fill → pooling = identity.
- Indexer (`deepseek41.cpp:700-791`): visibility `n_visible[i] = (pos+1)/ratio`,
  row j visible iff `j < n_visible` (i.e. t < (p+1)//ratio); score =
  `Σ_h relu(iq_h·k_t)·iw_h + mask` with `iw = proj(x)/sqrt(128·32)` = /64
  (SINGLE scale, `:715`); level-1 at layer 20: pad rows to n_blk·8 with -inf,
  pool-1d MAX kernel 8, add cand_pin (newest block +1e30, `:395-408`), top_k
  min(2048, n_blk); level-2 consumers 24-36: mask scores to selected blocks;
  final top-512 (`:790`). `ggml_top_k`: indices only, order UNSPECIFIED
  (deliberate swap, `ops.cpp:8913-8916`); gather path re-sorts ASC for
  determinism (`deepseek41.cpp:837-844`). MoE `argsort_top_k`: std::sort DESC,
  UNSTABLE — ties unspecified (parity hazard, documented).
- Attention: gather path iff `sparse && fa && masks F16 && (decode nt≤32 ||
  nt==n_stream)` (`:833-834`); keys = window ∪ selected comp rows (sorted),
  mask = raw ⊕ selected-row visibility (-inf for invisible picks); dense path:
  all comp rows + top-k mask (`build_top_k_mask` = set_rows(0 at ids) + kq_mask,
  `llama-graph.cpp:3746-3770`), n_kv_max = min(raw,128)+512 (CUDA hint only,
  CPU ignores). Sinks: denominator-only per-head logit:
  `out = Σ exp(x-M)v / (Σ exp(x-M) + exp(sink-M))`, M = max(max x, sink)
  (`ops.cpp:6052-6068, 9130-9146`). kq_scale = 512^-0.5. Hadamard k_rot: ONLY
  for quantized K caches — OFF with -ctk f16 (`llama-kv-cache.cpp:303-320`).
- Pruning: from layer 21 (after last kv_src 20), rows older than
  output_pos-128+1 are sliced/-inf'd; PLE layers 1,14 ≤ 20 so pruning IS
  enabled. For a SINGLE full prefill, dense all-rows computation reproduces the
  final-position logits within fp noise (pruned cols are already -inf; caveat
  `deepseek41.cpp:470-471`: only MULTI-batch runs are batch-size sensitive).
  → N1 computes all rows densely; no pruning.
- Prefill assembly: -b 2048 -ub 2048 → ONE ubatch, n_stream=1, comp plans not
  chunked; kq_mask [n_kv, 2048, 1, 1], n_kv = 2048 at last token.
- Per decode step deltas: window K row (all 40 layers); compressor persist
  write (sources 2,8,14,20); comp row write iff group completes (odd p for
  ratio 2); layer-20 candidate plan recomputed in-graph (not persistent);
  engram needs last 3 token ids per seq.
- Minimal N1 state/seq: window K ring (≥128 rows × 512 × F16 × 40 layers),
  CSA rows p/2 (640) + HCA rows p (640) for sources {2,8,14}/{20}, compressor
  persist 2×512 (csa) + 1×512 (hca) per source, recent 3 token ids, candidate
  block ids (layer 20), engram hash state.

## 4. Op-level reference math (audit 4)

- rms_norm (`ops.cpp:4256-4319`): squares summed in DOUBLE (ggml_float), mean
  = sum/n (f32), scale = 1/sqrtf(mean+eps) (f32), y = x·scale. build_norm =
  rms_norm then SEPARATE mul(weight) (+add(bias)) (`llama-graph.cpp:2049-2082`).
  eps = 1e-20 (metadata f_norm_rms_eps).
- soft_max (`ops.cpp:5969-6097`): wp = x·scale (+slope·mask); M = max; y =
  expf(x-M); S = Σ; y *= 1/S. Sinks variant: M = max(max_row, sink), S +=
  expf(sink-M) (denominator only). Scalar tail uses libm expf; SIMD uses
  ggml_v_expf (not bit-identical — tolerance absorbs).
- Unary: sigmoid 1/(1+expf(-x)); silu x/(1+expf(-x)); swiglu = silu(src0=gate)·
  src1(up) (`vec.cpp:536-549`); softplus = x>20 ? x : log1pf(expf(x))
  (`ggml-impl.h:133`); step = x>0 ? 1 : 0 STRICT (`unary-ops.cpp:15-17`);
  clamp MIN(MAX(x,mn),mx); scale_bias = s·x+b; sum_rows over dim 0.
- swiglu_clamp (`ops.cpp:3716-3773`): gate=min(g,limit); up=clamp(u,±limit);
  y = gate/(1+expf(-gate))·up. Limits: swiglu_clamp_exp/shexp = 10 (metadata).
- MoE chain (`llama-graph.cpp:2439-2858` + `deepseek41.cpp:1190-1221`):
  logits = F32 mul_mat (router; prec set_acc F32 at `deepseek41.cpp:207` —
  weights are F32 anyway); probs = sqrt(softplus(logits)); selection = probs +
  bias (router_bias_on_logits=false); top-6 argsort_top_k; weights = UNBIASED
  probs[sel]; deepseek41 branch: sum = Σ·1.0 + 1e-20 (HARDCODED,
  `llama-graph.cpp:2586-2588`); w /= sum; w *= 1.5 (metadata scale); expert:
  gate/up mul_mat_id FULL per-expert matmul; swiglu_clamp(10); down; weight
  applied AFTER down (`:2820-2822`); aggregation = sequential adds e0+e1+...
  (`:2836-2849`, order matters for F32 reproducibility). Shared: build_ffn
  PAR + swiglu_clamp_shexp, NO weight scaling; y = moe + shared
  (`deepseek41.cpp:1220`).
- Quantized matmul (CPU reference, `ggml-cpu.c:1750-1831` + traits
  `:308-408`): src1 (F32/BF16) QUANTIZED to vec_dot_type before the dot:
  Q2_K/Q5_K/Q6_K/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ1_S → Q8_K (256-blk: amax
  search SIGNED max, iscale=-127/max, qs=MIN(127, nearest_int(iscale·x)),
  bsums per 16, d=1/iscale f32; `ggml-quants.c:2883-2920`); Q8_0 → Q8_0
  (32-blk: d=fp16(amax/127), qs=roundf(x·(1/d)); `:273-296`); BF16 → activations
  ROUNDED TO BF16 (RNE+quiet-NaN, `ggml-impl.h:726-739`); F32 → pure.
  Dots: int32 sub-block aux + f32 sums[8] accumulators + sequential final sum
  (q2_K: pure int isum + dall·isum - dmin·summs; q5_K/q6_K: aux8 expansion +
  scale unpack utmp dance; iq2_*: bsum int32 + final ×0.125 (iq3_xxs ×0.25);
  iq1_s: sumi + 0.125·sumi1 via bsums; q8_0: sumi·(dw·da) per 32-blk) —
  PORTED + unit-tested in `crates/beast-native/src/quant/matmul.rs` with
  file:line citations in that file's header.
- nearest_int = magic (f+12582912, bits trick) → ties-to-EVEN at .5
  (`ggml-quants.c:630-635`) — NOT half-away. Q8_0 uses roundf (half away from
  zero) instead. Both ported.
- get_rows on quantized src0 = exact dequantize_row (no re-quant,
  `ops.cpp:5416-5458`) → engram gather uses the dequant module directly.
- HC (`deepseek4.cpp:315-492`): affine = mul+add; pre = Σ_h x_h·w_h (h asc);
  post: out_dst = x·post_dst + Σ_src res_src·comb[src,dst] (src asc);
  sinkhorn: softmax over dst (dim 0), +eps, col-norm (÷(colsum+eps)), then
  (iters-1)× (row-norm, col-norm), eps in every denominator; mixes: flat =
  rmsnorm(reshape h [20480,nt]), mixes = hc_fn·flat (F32), pre = sigmoid(affine)
  +eps, post = 2·sigmoid(affine), comb = affine → sinkhorn. Fused ≡ unfused.
- Engram inject (`deepseek41.cpp:540-575`): kv = engram_kv·rows [25600, nt];
  key = first 4×5120, value = last 5120; dot = Σ_j rmsnorm(x)_j·rmsnorm(key)_j·
  egate_j / sqrt(5120); gate = sigmoid(copysign(sqrt(max(|dot|,1e-6)), dot))
  (sign(0)=+1 via step); ×keep; x += value⊗gate (broadcast over 4 hc copies).
- Output head: build_lora_mm(output Q6_K) → F32 logits, no bias;
  `llama_get_logits` = last ubatch's output rows; single-batch prefill →
  final token's logits (`llama-context.cpp:1389-1410`, bench capture
  `llama-bench.cpp:2192-2198`).
- fp16 converters: DLL uses F16C on x86 (`simd-mappings.h:63-67`); ggml-impl.h
  magic method matches EXHAUSTIVELY for f16→f32 (0/65536) and for f32→f16 on
  all non-NaN (magic canonicalizes NaN payload, F16C keeps sign+top-10 mantissa
  — 70/16408 NaN-only mismatches measured). beast-native fp16.rs adopts:
  magic for h2f, F16C NaN rule for f2h. Goldens: tests/golden/.

## 5. Parity-hazard register (for the replay tests)

1. MoE top-6 / indexer top-k tie order UNSPECIFIED in ggml (unstable sorts) —
   my ports use deterministic tie-break (value desc, index asc); exact-tie
   divergence possible but measure-zero for F32 activations. If greedy
   diverges: compare top-2 margin at the divergence point FIRST
   (methodology.md: "a top-2 tie of 0.016 nats is not a bug").
2. Activation quantization (Q8_K/Q8_0/BF16) is REPRODUCED (not avoided) —
   the dominant oracle-vs-pure-F32 difference; my matmul ports do it.
3. Reduction-order residuals: bf16/f32 dot sequential vs oracle SIMD lanes
   (~1e-6 rel); softmax expf vs ggml_v_expf; rms_norm double-accum reproduced.
   Declared tolerances (1e-2 / 0.9 overlap) absorb these.
4. KV window stored F16 (D4) — mirrors oracle -ctk f16 exactly (f32_to_fp16
   F16C rule ported + golden-tested).
5. Pruning: N1 computes densely; equivalent for single-full-prefill final
   logits (audit 3 §6). Multi-ubatch prefill parity NOT required for the
   golden replays (Run A = single 2048 batch; Run B = 33-token prefill +
   32 decode steps).
