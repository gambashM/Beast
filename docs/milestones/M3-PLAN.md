# M3 Implementation Plan — Worker-Local Model Loading

**Status: DESIGN ONLY.** No engine code written. Awaiting architect review.
`beast-engine` was read-only for this plan. Target repo for implementation:
`C:\Beast\beast-engine` (`beast-m2`), on top of `6cc818f36`.

## Context — why M3 (from the accepted M2 telemetry)

- **§2b (Win+Mac, `-ncmoe 40`)**: RPC RTT was **60% of the run** (7.86 s); the
  initial weight upload over TCP `SET_TENSOR` was observed at **3 m 46 s**
  (`-ncmoe 32`). The Mac worker receives tensors byte-by-byte over the LAN.
- **§2b (Win+Mac, `-ncmoe 35`)**: **2.31 PP / 2.08 TG (+52% PP / +34% TG)** —
  keeping 5 layers' routed experts GPU-resident on the Mac (Metal) beat putting
  all experts on CPU. Placement/residency is a first-order lever.
- **83 splits/token**, incl. **32× `RPC0 ↔ CPU` 4-node bounces** — per-token
  expert routing crosses the device boundary.
- Both Mac and Windows hold the **same GGUF shards locally**
  (`/Volumes/Work/Beast/models/...`, `C:\Beast\models\...`). A worker should
  therefore **load its assigned tensors from its own disk**, not receive them
  over the wire.

**M3 goal (vertical slice):** a worker (`ggml-rpc-server`) loads the tensors
assigned to it **directly from local GGUF shards**, with integrity verification
and clean fallback to RPC transfer — eliminating the multi-minute upload and
making tensor *placement* free to optimize for compute locality (the M4/M5
lever).

---

## 1. Audit — the existing MoE cache (`src/llama-moe-cache.cpp`, ~3200 lines)

**What it is.** Caches **expert weight tensors** (`ffn_gate_exps`, `ffn_up_exps`,
`ffn_down_exps`/`ffn_gate_up_exps`) from CPU memory into per-GPU **device
buffers ("banks")**. It does **NOT** cache activations, routing decisions, or
lookup results — the router output (selected expert ids) is always recomputed.
Granularity: **per (layer, expert)**; one "slot" = one expert of one layer;
slots are shared across the layers of a **group** (layers on the same device
with the same expert layout share banks + LRU).
(`llama-moe-cache.h:49-52`, `llama-moe-cache.cpp:356-367`, `:1032-1064`.)

**Core structures.** `moe_cache_lru` — ClassCRF LRU: 8 frequency classes,
CRF = uses decayed with a 128-token half-life, class = `floor(log2(CRF))`,
victim = empty slot or oldest/max-age-per-class (`:53-351`, `plan()` `:250-350`).
`group` (device id, `ref` expert tensors, `layers`, `banks`, `n_slots`, `lru`,
`host`, `dev`{...carry}) `:1033-1064`. `layer` (`slot_map`, `cpu_map`,
`cpu_acc` = the fractional **"carry"** keeping the CPU share exact, `:1066-1077`).
`host_part` — a CPU backend+threadpool that computes misses concurrently while
the device computes the rest (`serve()` `:1969-2008`, `:1124-1161`).

**When it triggers / disables (complete).**
- Built only when `cparams.moe_cache_size > 0` (`llama-context.cpp:660-661`);
  **mandatory** if experts live in non-host CPU buffers (else load throws,
  `:662-663`).
- Hard-throws: no GPU backend (`:1222`), `LLAMA_SPLIT_MODE_TENSOR` (`:1225`),
  non-MoE (`n_expert==0 || n_expert_used==0`, `:1228`), budget too small
  (`:1399`, `:1415`).
- Per-layer: cached only if **all** its experts are CPU weights
  (`llama_moe_cache_is_cpu_weight`, `:397-407`); no cacheable layers → silently
  disabled (`:1313-1316`); group budget < `n_expert` slots → group uncached
  (`:1399-1406`).
- **In-graph lookup** (`lookup_in_graph`, `:2273-2279`) requires:
  `grp.dev.ok && cparams.cb_eval == nullptr && n_tokens ∈ [1, max_in_graph=8]
  && min(n_tokens*n_expert_used, n_expert) <= n_slots && (!borrowed ||
  build_has_banks) && (carry==nullptr || host_threads_spare)`. Off entirely if
  `LLAMA_MOE_CACHE_TRACE` set, Hadamard-folded experts, or
  `LLAMA_MOE_CACHE_IN_GRAPH=0` (`:1383-1387`).
- **Host-side slot-map path** (ubatches 1..32): `get_slot_map` returns nullptr
  (cache skipped) when `n_tokens > max_batch=32` ("large batches use most
  experts ... would evict the experts used in generation", `:2289-2290`) or
  selected experts exceed slots.
- `-ncmoe` is implemented as tensor-buft overrides
  (`blk\.N\.ffn_(up|down|gate_up|gate)_(ch|)exps`, `common/fit.cpp:607-612`) →
  experts land in CPU buffers → exactly the "host experts" this cache consumes.
- mmap/lazy: `moe_cache_reader` (`:527-850`) reads mmap'd experts with
  **O_DIRECT / `FILE_FLAG_NO_BUFFERING` (Windows) / `F_NOCACHE` (macOS)** into
  pinned ring slots; `moe_cache_pins` (`:852-1001`) page-locks mmap'd weights.

**Why this matters for M6-M7 (build WITH it, don't reinvent).** The cache is
already a per-(layer, expert) device-resident expert store with an LRU/CRF
policy, a CPU miss-compute path, and an offline policy simulator
(`LLAMA_MOE_CACHE_TRACE` "MCT1", `:1668-1704`). Clean extension points:
`bindings`/`get_experts(_all)`/`get_scales` (the swap-in point `build_lora_mm_id`
already uses, `:2339-2390`); two-pass slot lookup `slots`/`slots_miss`/`host_ids`
(`llama_moe_cache_lookup`, header `:25-37`); `copy()`'s fill loop already
coalesces consecutive experts→slots into one upload (`:2514-2547`) — the natural
place for "prefetch hot experts"; and the borrow machinery for compute-buffer
residency. **M3 needs none of this** (it is about *loading*, not caching), but
M6-M7 (hot-expert cache, the Physics-Gate-straightforward 40-64 GB cache) should
extend these hooks rather than fork the cache.

**Directly relevant precedent:** `moe_cache_reader` (`:527-850`) is a *working*
implementation of **direct-I/O reads from a local GGUF file into a device
buffer on the machine holding the file**, already per-file offset-mapped via
`llama_model::mapping` (`llama-model.h:1004-1009`). M3's worker-side read is the
same I/O pattern.

---

## 2. M3 vertical slice — worker-local model loading

### 2.1 Current path (what we're replacing)
Tensors assigned to the RPC device get the RPC buffer type; every write becomes
a wire transfer: `load_all_data` → `ggml_backend_tensor_set` →
`ggml_backend_rpc_buffer_set_tensor` (`ggml-rpc.cpp:1089-1104`) →
`send(RPC_CMD_SET_TENSOR, ...)`. Worker side: `rpc_server::set_tensor`
(`:2145-2196`) streams 16 MiB chunks from the socket into the ALLOC_BUFFER'd
device buffer. **There is already a local-file short-circuit**: the hash cache —
`set_tensor_hash` (`:2244-2270`) — where, on a `cache_dir/<fnv-hash>` **hit**,
the *server writes the tensor from its own disk file with zero wire transfer*.
M3 generalizes this from "hash-keyed cache file" to "named tensor in a local
GGUF shard."

### 2.2 Design — manifest + `LOAD_TENSOR` op + worker-local shard read

**Protocol additions** (all inside `ggml/src/ggml-rpc/` + `ggml-rpc.h`; respect
`static_assert(RPC_CMD_HELLO == 14)` at `ggml-rpc.cpp:89` — **append new ops
after the existing ones, before `RPC_CMD_NONE`**; bump the minor protocol
version, `ggml-rpc.h:9-11`):
1. **New HELLO flag bit** `RPC_DISPATCHER_FLAGS_WORKER_LOCAL_MODEL = 1 << 1`
   (alongside the existing `SEND_TENSOR_HASH = 1 << 0`, `:135-137`). The server
   sets it when started with a local model dir / manifest. The client reads it
   from `rpc_msg_hello_rsp::flags` (`:139-145`) during `negotiate_hello`
   (`:589-626`).
2. **New op `RPC_CMD_LOAD_TENSOR`.**
   - Request: `{ rpc_tensor tensor (carries `name[GGML_MAX_NAME]`, type, ne/nb),
     uint64 offset, uint64 size, uint64 hash, uint8 flags }`.
   - Response: `{ uint8 status /* 0=hit, 1=miss */, uint64 hash_read }`.

**Manifest.** A manifest maps each tensor the worker should serve locally:
`{ tensor_name, shard_file (basename), byte_offset, byte_size, hash }`.
- **Authority: client/orchestrator-built** (recommended). The client already
  knows the placement (which tensors go to the RPC device, via `dev_layer`/
  buft assignment) and has the shards locally to compute `offset`/`size`/`hash`
  from `weights_map` (`llama-model-loader.h:135`: name → {file, idx, offs}).
  This avoids the worker re-deriving the duplicate-name/override rules
  (`llama-model-loader.cpp:726-742`) and carries the hash authoritatively.
- Delivery: a new `RPC_CMD_SET_MANIFEST` op (or fold into connection setup)
  sends the worker its assigned-tensor manifest once, before weight loading.
- **Worker resolution:** the worker was started with `--model-dir <shard dir>`
  (same shard basenames). It parses each local shard with
  `gguf_init_from_file(no_alloc)` + `gguf_get_first_tensor/next` +
  `gguf_get_data_offset + gguf_get_tensor_offset` (the same primitives the
  loader uses, `llama-model-loader.cpp:726-742`) to build a local
  name→(offset,size) map, then serves `LOAD_TENSOR` by name. (Alternative —
  worker re-derives the whole manifest from `--model-dir` with no client push —
  is possible but must mirror the override rules; the client-pushed manifest is
  simpler + carries hashes. **Decision for review.**)

**Load flow (per tensor assigned to the worker):**
1. Client `ggml_backend_rpc_buffer_set_tensor` (`:1089`): if the dispatcher
   advertises `WORKER_LOCAL_MODEL` **and** a manifest covers this tensor →
   send `LOAD_TENSOR{name, offset, size, hash}` instead of `SET_TENSOR`.
2. Worker: resolve `name` in its local shard map. If present:
   - verify `byte_size` matches;
   - read `byte_size` bytes from the shard at `offset` (reuse the
     `moe_cache_reader` direct-I/O pattern, or a plain pread into a staging
     buffer);
   - verify `hash` of the bytes read;
   - on match: `ggml_backend_tensor_set` into the already-ALLOC_BUFFER'd device
     buffer (**identical write path to `set_tensor_hash`, `:2267`**) → reply
     **hit**;
   - on any mismatch/absence: reply **miss** (write nothing).
3. Client: on **hit**, continue (zero wire bytes for this tensor). On **miss**,
   **fall back to today's `SET_TENSOR`** (send the bytes) — automatic, since the
   client still has the tensor locally.

**Integrity & fallback (zero silent corruption).** Verify **name + size + hash**
on the worker before writing; any doubt → miss → client re-sends over the wire.
The existing digest is **FNV-1a-64** (`fnv_hash`, `:383-391`) — fine as a cache
key but **weak for corruption/adversarial checks**. **Design decision for
review:** use a stronger per-tensor digest for `LOAD_TENSOR` (e.g. 128-bit
xxhash3, or SHA-256 over the tensor bytes) computed by the client from its
local shard and compared by the worker. Recommend ≥128-bit.

### 2.3 How M3 bridges into M4/M5 (splits / bounces)
M3 removes the *cost* of putting a tensor on a given machine (the worker reads
it from local disk regardless of which host holds the file). That **decouples
placement from upload cost**:
- Today, placement is constrained by "the file is on machine A, so tensors on A
  are cheap and on B cost a wire upload" — which is why experts end up crossing
  the boundary (32× `RPC0 ↔ CPU` bounces/token, 83 splits/token).
- With M3, **both** machines can cheaply own **any** shard's tensors. M4/M5 can
  then place each layer's attention **and** its routed experts on the *same*
  device (the one computing that layer), so per-token expert routing stays
  device-local and the `RPC0 ↔ CPU` bounces disappear.
- Concretely: M3's manifest is the *mechanism* ("worker W owns tensors T and
  loads them locally"); M4/M5 supply the *policy* (choose T per worker to
  minimize cross-device edges). The `-ncmoe 35` result (+52% PP from 5
  GPU-resident expert layers on the Mac) is the early evidence that
  co-locating experts with their compute wins.

**M3 in scope (vertical slice):** manifest + `LOAD_TENSOR` + worker-local read +
hash/size verify + SET_TENSOR fallback, proven end-to-end on a loopback and a
single Mac worker. **M3 out of scope:** the placement *policy* (M4/M5), the
hot-expert *cache* policy (M6/M7 — build on the audited moe-cache hooks).

---

## 3. Scope & safety

**Exact file touch list (implementation):**
- `ggml/src/ggml-rpc/ggml-rpc.cpp` — new `LOAD_TENSOR` (+ optional
  `SET_MANIFEST`) op handling in `rpc_serve_client` / `rpc_server::set_tensor`
  sibling; client-side divert in `ggml_backend_rpc_buffer_set_tensor`
  (`:1089`) + async variant (`:1335`); HELLO flag bit.
- `ggml/include/ggml-rpc.h` — protocol version bump + any shared structs.
- `tools/rpc/rpc-server.cpp` — accept `--model-dir` / manifest path; pass to the
  server (it currently only configures devices/host/port/`-c` cache, `:226-236`).
- Beast-side manifest builder (new small module, or orchestrator-side) — derives
  the per-worker manifest from `weights_map` + computes hashes.

**Hard constraints (preserved):**
- **No `llama.h` change** (`llama_model_set_tensor_data_t`, `llama.h:534-542`, is
  public API — do not extend; the divert lives below the loader, in ggml-rpc).
- **No ggml-cuda change** → Windows incremental build stays ~20 s
  (ggml-cuda.dll untouched). All edits are in ggml-rpc (CPU/host code) + tools.
- **Protocol discipline:** new ops appended after index 14 (`static_assert
  RPC_CMD_HELLO == 14`); minor-version bump; an **old worker** (no
  `WORKER_LOCAL_MODEL` flag) → client never sends `LOAD_TENSOR` → today's
  `SET_TENSOR` path (backward compatible).
- **Observation-only fallback:** every miss falls back to the existing wire path;
  no silent corruption (name+size+hash verified before any device write).

**macOS Metal portability:** the design is platform-neutral — local GGUF reads
(pread / `moe_cache_reader`'s `F_NOCACHE` path already handles macOS, `:602-606`)
+ `ggml_backend_tensor_set` into whatever device buffer the worker allocated
(Metal on Mac). No CUDA-specific code. The Mac worker writes into its Metal
buffer exactly as the hash cache does today.

---

## 4. Validation plan

**Loopback (Windows, no Mac):** run `ggml-rpc-server --model-dir
C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS` locally; drive with the M2-1/M2-3
loopback client (`--rpc 127.0.0.1:PORT --device CUDA0,RPC0`). Assert:
- worker serves `LOAD_TENSOR` **hits** for its assigned tensors with **zero
  wire bytes** for them (compare `bytes_sent`/`bytes_recv` in the M2-1 RPC
  telemetry vs the no-local-model baseline);
- **correctness**: generated output is byte-identical to the `SET_TENSOR` path
  (same model, same seed);
- **fallback**: delete/rename one local shard tensor → client falls back to
  `SET_TENSOR` for it (hit/miss counts reconcile);
- **integrity**: corrupt one byte in a staged read → hash mismatch → miss →
  fallback (no silent corruption).
- Metric: weight-load wall time (target: the 3 m 46 s upload → near-local-read).

**Mac validation (owner, after architect review):** Mac worker
`ggml-rpc-server --model-dir /Volumes/Work/Beast/models/...` (Metal), Windows
client `--device CUDA0,RPC0`. Same assertions + the M2 telemetry reconciliation
(`consistency_issues: []`). Do **not** stop oMLX; distinct port; Beast-built
server binary only.

**Gates:** `beast-check` RPC/sched/expert `consistency_issues: []`; M2-1
loopback 24/24 + M2-0 fixture 15/15 still pass (no regression); Rust tests +
clippy clean (manifest/telemetry tooling is Rust-side if added).

---

## 5. Open questions / risks (for architect review)
1. **Digest strength** for `LOAD_TENSOR` integrity: keep FNV-1a-64 (weak) vs
   128-bit xxhash vs SHA-256. Recommend ≥128-bit.
2. **Manifest authority**: client-pushed (recommended, carries hashes) vs
   worker re-derives from `--model-dir` (must mirror override rules).
3. **Shard availability on the worker**: confirms both hosts hold byte-identical
   shards (same offsets). If not, the manifest's offset/size must be validated
   per-worker (worker re-derives offsets from its own shards).
4. **Protocol version skew**: old worker / new client must degrade to
   `SET_TENSOR` (flag-gated) — confirm the HELLO flag negotiation.
5. The **3 m 46 s** upload figure is taken as given (not re-reproduced this
   plan); baseline it in the loopback before/after.
6. Interaction with the **MoE cache**: when `moe_cache_size > 0`, experts are
   also read via `moe_cache_reader`/copy-callback at graph time — ensure M3's
   load-time path and the cache's runtime path don't double-read or conflict
   (they target different tensors: M3 = initial placement; cache = runtime
   residency). Flag for implementation review.

## 6. Out of scope (preview, NOT designed here)
- **M4/M5**: placement *policy* to co-locate attention+experts per device
  (eliminate the 83 splits/token + 32× bounces) — uses M3's mechanism.
- **M6/M7**: hot-expert *cache* policy (the Physics-Gate 40-64 GB cache) —
  builds on the audited `llama-moe-cache.cpp` hooks (`get_experts`/`get_scales`
  swap-in, two-pass slot lookup, `copy()` fill-loop prefetch, `MCT1` simulator),
  not a reinvention.