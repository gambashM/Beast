# Research note: llama.cpp (pinned Beast checkout)

- Repo: https://github.com/ggml-org/llama.cpp
- Pinned commit: `77d428cd108ce44220489bd8539ee296d18db498`
  ("gglm-cpu: Add POWER9 VSX path for ggml_vec_dot_f16_f32 (#34788)", 2026-12-17)
- Local checkouts: `C:\Beast\llama.cpp` (Windows, clean tree), `/Volumes/Work/Beast/llama.cpp` (macOS).
- License: MIT (ggml authors).
- Structural note: this checkout has been heavily reorganized vs older llama.cpp
  docs: spec-decode core lives in `common/speculative.cpp` (not
  `src/llama-speculative*`), the server slot lives in `tools/server/server-context.cpp`
  (no `server-slot.cpp`), RPC lives in `ggml/src/ggml-rpc/` (no top-level `rpc/`).

## 1. Distributed / RPC

All in `ggml/src/ggml-rpc/ggml-rpc.cpp` (~3 300 lines) + `transport.cpp/.h` +
`tools/rpc/rpc-server.cpp`. Public API `ggml/include/ggml-rpc.h`
(`RPC_PROTO_MAJOR_VERSION 12`).

- **Architecture**: `rpc_server` (ggml-rpc.cpp:1618) wraps real local backends
  (CUDA/Metal/etc.) and executes graph computes; `rpc_dispatcher` (:663) is the
  client side, one thread + `message_queue` per endpoint, async futures via
  `std::promise`. Protocol: `enum rpc_cmd` (:58, 24 commands), packed
  `struct rpc_tensor` (:37) serializing ggml_tensor with remote buffer pointers.
- **Worker-side model loading: DOES NOT EXIST.** The client (`llama-server`) loads
  the GGUF locally and streams every tensor to the server with
  `RPC_CMD_SET_TENSOR` (`rpc_server::set_tensor` :2128). Servers may cache tensors
  to disk keyed by FNV-1a hash (`set_tensor_hash` :2190, `rpc_set_tensor_from_cache`
  :1036) so restarts skip re-transfer — but hashing is ~1 GB/s (:1026 comment) and
  the cache is weights-only. **Consequence: first load pushes the whole model over
  the wire, and each node's memory is charged twice for shared layers.**
- Layer assignment: standard machinery only — `--rpc` (common/arg.cpp:2697) →
  `add_rpc_devices()` (:1194) → RPC devices registered as GPU-type devices
  (:2978, hardcoded with TODO) → `-ngl`, `-ts`, `-ot`, and `-sm tensor` (commit
  a46709b68). `src/llama.cpp:230–285` inserts RPC devices at the FRONT of
  `model->devices` "to minimize network transfers". No `RPC_LAYERS`, no `-dg`.
- **Pinned staging limitation (confirms our prior finding)**: RPC device caps at
  ggml-rpc.cpp:2992–2993 — `host_buffer=false`, `buffer_from_host_ptr=false`.
  `ggml_backend_dev_buffer_from_host_ptr` (ggml/src/ggml-backend.cpp:1042) exists
  but RPC doesn't implement it, so **remote direct/pinned I/O is impossible
  through generic RPC**; remote expert reads fall back to mmap on the server.
- Transport: TCP default; RDMA optional (`GGML_RPC_RDMA`, ON by default in
  `ggml/src/ggml-rpc/CMakeLists.txt:25`; Apple variant `transport-apple.cpp`),
  caps negotiation `socket_t::get_caps/update_caps` (transport.cpp:858/896),
  graceful TCP fallback (6122b566b). Irrelevant at 1 Gbps but RDMA path exists.
- Security: "proof-of-concept… never run on an open network"
  (`tools/rpc/README.md`, rpc-server.cpp:212). Fine on our LAN, but no auth.
- Server side has **no RPC-specific code**; RPC is just another backend.
- Recent activity (since 2026-06): op-support negotiation (`SUPPORTS_OP`),
  graph/alloc cache correctness fixes, rdma_cm for IB/iWARP (8ebee8b13),
  loading-time improvements (cf92c1323), NCCL multi-node TP (71efc559a).

## 2. MoE expert cache (`src/llama-moe-cache.{h,cpp}`, docs/moe-cache.md)

- Class `llama_moe_cache` (llama-moe-cache.h:53); per-layer
  `llama_moe_cache_layer` holds `up/gate/down/gate_up` expert banks.
- Graph integration: `llm_graph_context::build_moe_ffn` (src/llama-graph.cpp:2390,
  2432); cached path uses `ggml_mul_mat_id_ext(..., moe_cache->get_experts(w, il))`
  (:2013–2016); two-pass build with host-resident expert reads (:2611–2788).
- **Eviction**: `struct moe_cache_lru` (llama-moe-cache.cpp:53) — one LRU list per
  frequency class; CRF = expert use-count decayed with half-life N tokens, kept
  across evictions; class = `floor(log2(CRF))`; `victim()` (:216) = empty slot or
  LRU-with-max-age/2^class. This is a *frequency-classed LRU* — comparable idea
  space to MacSeek's decaying LFU, different mechanism.
- **Direct I/O expert ring**: when unpinned host experts exceed ~1.2× available
  RAM, host experts are read from the mmap'd model files with O_DIRECT
  (POSIX) / `F_NOCACHE` (Windows, llama-moe-cache.cpp:603–606 via
  `fcntl(f->file_id(), F_NOCACHE, 1)`) into a ring of **pinned slots**, each slot
  uploaded as soon as its read completes (:527 comment; env
  `LLAMA_MOE_CACHE_DIRECT_IO`, :1631). API: `upload_experts()`/`flush_uploads()`.
  **This is the validated "Windows unbuffered asynchronous SSD expert reads" path
  from our prior milestone.**
- Limits: direct-I/O ring serves **host-resident (CPU-computed) experts only**.
  There is **no expert-granular SSD streaming for GPU-resident layers** — GPU
  layers' experts come from whole-tensor mmap/upload. Row-granular lazy reads exist
  only for embedding-class tensors: `TENSOR_READ_LAZY` (src/llama-model-loader.h:70,
  "requires mmap for now"), `lazy_read` struct (:88, "keep PLE / engrams embd
  tensors on disk"), used by `src/models/deepseek41.cpp:163`,
  `src/models/hy-v4-flash.cpp:236`, `src/models/gemma4.cpp:66`.
- CPU/GPU split flags: `--cpu-moe/-cmoe` (common/arg.cpp:2777),
  `--n-cpu-moe/-ncmoe` (:2784), `--n-cpu-ffn` (:2817), `--moe-cache-mib` (:2794),
  `--moe-cache-cpu-share` (:2804), draft variants `--spec-draft-cpu-moe/-n-cpu-moe`
  (:4268–4275). Historical `--moe-cache-fit` was folded into generic `--fit`.
- **Auto-partitioning**: `common/fit.cpp` — `common_fit_params()` picks
  n_gpu_layers/context/MoE-CPU-share from measured free device memory with
  per-device margins (:717–831 MoE CPU-share auto logic); flags `-fit`,
  `-fitt/--fit-target`, `-fitc`, `-fitp` (arg.cpp:2906–2959).

## 3. DeepSeek V4.1 / Engram support

- Archs (src/llama-arch.cpp:89–94): `LLM_ARCH_DEEPSEEK`, `DEEPSEEK2`,
  `DEEPSEEK2OCR`, `DEEPSEEK32`, `DEEPSEEK4`, **`DEEPSEEK41`**; model files
  `src/models/deepseek{,2,2ocr,32,4,41}.cpp` plus `hy-v4-flash.cpp`.
- Engram: KV keys `LLM_KV_ENGRAM_PAD_TOKEN_ID`, `LLM_KV_ENGRAM_TOKEN_MAP`
  (llama-arch.cpp:387–388); tensors `LLM_TENSOR_ENGRAM_KV/GATE/KV_B/LOOKUP_NORM/
  PRE_GAMMA/HC_SCALE` (llama-arch.cpp:936–941); model members
  `engram_kv/gate/kv_b/lookup_norm/pre_gamma/hc_scale`, `engram_token_map`,
  `engram_multipliers` (src/llama-model.h:605–611, 846–848);
  `hparams.engram_pad_id` (src/llama-hparams.h:408). Conversion:
  `conversion/deepseek41.py` (Engram tables ~200 GB BF16 → e4m3 rows + e8m0
  scales). `src/llama-quant.cpp:311` keeps `engram_gate.weight` unquantized.
- KV cache variants exist for this attention family: `src/llama-kv-cache-dsv4.cpp`,
  `-dsa`, `-dsa-iswa`, `-iswa`, `-msa`; hybrid memory
  `src/llama-memory-hybrid{,-iswa,-idx}.cpp` (the `-idx` variant's comment at
  :418 addresses spec-dec rejected drafts avoiding O(n_ctx) rebuilds).
- Recent commits: `efa8709c5` deepseek41 PP opt, `445d5f041` indexer candidate
  mask memory cut, `522d6fdd4` quantized indexer K in place, `ea40a3a1e` Metal fuse
  DeepSeek-V4/V4.1 + GLM MoE routing, `74bca3950` DSV4.1 flash,
  `e4a2ac751` fused hyper-connection pre/post weights.
- **Known limitation (ours)**: DeepSeek-V4.1-Flash-1214 has never loaded
  successfully in our environment. Whether that is memory, the still-downloading
  shards, a converter/metadata issue, or a backend gap is **unresolved** — M1
  first task.

## 4. Quantization

- Full type list in `ggml/include/ggml.h:218–265`: includes IQ2_XXS, IQ1_S, IQ1_M,
  IQ4_NL, Q2_K…Q8_0, MXFP4, NVFP4, F8_E4M3, PTQ1_0/TQ1_0/TQ2_0, Q1_0/Q2_0.
  `GGML_TYPE_COUNT = 144`.
- IQ2_XXS kernels: CUDA (`ggml/src/ggml-cuda/dequantize.cuh:282`, used by
  `mmq.cu`/`mmvq.cu`; opt commit 27b93cbd1), Metal
  (`ggml/src/ggml-metal/kernels/dequantize.h` via `iq2xxs_grid`), CPU repack
  (`ggml/src/ggml-cpu/repack.cpp`, `--repack/-nr` arg.cpp:2448), Vulkan/OpenCL,
  Hexagon.
- **"UD" is not a quant type**: unsloth UD GGUFs are mixes of standard types;
  nothing special needed beyond per-tensor type support. Our
  UD-IQ2_XXS build = IQ2_XXS experts + Q5_K/Q6_K attention + IQ4_NL-class engram
  (exact mix to be confirmed from GGUF metadata when shards complete).

## 5. Speculative decoding (common/speculative.{h,cpp}, src/models/)

- Engine: `common_speculative` (speculative.h), `common_speculative_init()` (:111),
  `common_speculative_accept()` (:96/125). Impl classes in speculative.cpp:
  `draft_simple` (:221), `draft_eagle3` (:517), **`draft_dflash` (:985)**,
  **`draft_dspark` (:1419**, extends dflash), **`draft_dflash2` (:1688)**,
  `draft_lilicorr` (:1851), `draft_mtp` (:1982), plus n-gram impls
  `ngram_simple/ngram_map_k/ngram_mod/ngram_cache` (:2515–2614, sources
  `common/ngram-{mod,map,cache}.cpp`).
- Model classes: `src/models/{dflash,dflash2,dspark,eagle3,lilicorr}.cpp`.
- Draft loading: `common_model_load(params.speculative.draft.mparams…)`
  (speculative.cpp:3320); draft may share compute buffers with target
  (commit d316259b1).
- Acceptance: `common_sampler_sample_and_accept_n[_rejection]`
  (common/sampling.h:86–92); server wiring `server_sample_and_accept_synth` /
  `server_accept_replay` (tools/server/server-context.cpp:5003–5011), rollback via
  state checkpoint (:5019–5051), stats `n_draft_accepted`/`n_draft_verif_steps`
  (:5073–5074).
- CLI: `--spec-type`, `--spec-draft-hf/-hfd` (arg.cpp:4121),
  `--spec-draft-n-max/-min/-n-ubatch` (:4286–4303), `-ctkd/-ctvd` (:4236/4249),
  `--spec-draft-device` (:4384), `--spec-draft-n-gpu-layers` (:4391);
  sidecar draft auto-resolution in arg.cpp:356–700 (**dspark outranks dflash**,
  :575). Docs: `docs/speculative.md`.
- **DSpark here = a real draft-model architecture with its own GGUF**, matching
  MacSeek's `dspark-…-Q8_0.gguf` (arch `dflash`). Compatibility between llama.cpp's
  DSpark implementation and a dspark draft GGUF for *our* 1214 quant mix is
  **untested** (no draft GGUF on disk; MacSeek's is for 1017).
- DFlash2 in llama.cpp (`src/models/dflash2.cpp`, commit 6d44fea7e "qwen4: fix
  Dflash2 support") targets the Qwen-family DFlash2 lineage — same lineage as
  Splash's drafts, different implementation; checkpoint-format compatibility
  between the two is unverified.

## 6. Server / serving (tools/server/)

- Files: `server.cpp`, `server-context.{h,cpp}` (slot :271, context :1050),
  `server-slot-sched.{h,cpp}`, `server-task.{h,cpp}`, `server-queue.{h,cpp}`,
  `server-stream.{h,cpp}`, `server-tools.{h,cpp}`, `server-chat.cpp`,
  `server-schema.cpp`, `server-http.{h,cpp}`, `server-mcp.{h,cpp}`,
  `server-realtime.{h,cpp}`, `server-models-sched.cpp`.
- **Continuous batching: YES** — multi-slot parallel decoding (`-np/--parallel`
  arg.cpp:2561; `params.n_parallel` server-context.cpp:1552–1586; unified KV
  `kv_unified` :1522/1549).
- **Prefix caching: YES** — `slot.prompt.tokens.get_common_prefix()`
  (server-context.cpp:4177) + context shift via `seq_rm` + state checkpoints
  (:3877, :3931–4044); `--no-context-shift` arg.cpp:1763.
- KV quant: `-ctk/-ctv` (arg.cpp:2463/2476), draft `-ctkd/-ctvd`.
- Streaming: resumable SSE with ring-buffer replay (`struct stream_session`,
  server-stream.h, 4 MiB cap), `--sse-ping-interval`.
- Tool calling: `server-tools.{h,cpp}`, JSON-Schema→GBNF via
  `common/json-schema-to-grammar.{h,cpp}` + `common/llguidance.cpp`, grammar
  trigger sampling, `parallel_tool_calls`.
- Long context: `--rope-scaling {none,linear,yarn}` + YaRN args (arg.cpp:2360–2422).
- Timing instrumentation: `server_slot::print_timings_{pp,tg}()`
  (server-context.cpp:750–812) via `llama_perf_context`; bench harnesses in
  `tools/server/bench/` (k6 speed-bench, prometheus.yml) and pytest suite in
  `tools/server/tests/`.
- **Absent**: `--params` runtime model-config flag; `--defrag-thold`.

## 7. Gaps that matter for Beast (see RESEARCH.md for classifications)

1. Workers don't load models locally; weights stream over the wire at startup.
2. No pinned/direct staging across RPC (`host_buffer=false`) → remote expert
   direct-I/O impossible via generic RPC (our prior milestone's conclusion, now
   confirmed in source).
3. No expert-granular SSD streaming for GPU-resident experts (only host-expert
   direct-I/O ring + embedding lazy-read).
4. DeepSeek-V4.1-Flash never loaded successfully here (open question).
5. DSpark/DFlash2 untested on our hardware/models.