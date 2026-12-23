# Research note: Splash

- Repo: https://github.com/incoai/splash
- Commit inspected: `dc47951c3e2b778f3acae00dfd598eaa1be59c1b` (2026-12-14,
  "Add the 1.8.2 release notes and name oQh in the README")
- License: Apache-2.0 (`LICENSE`). Third-party material in `THIRD_PARTY_NOTICES`:
  ggml quant tables/kernels (MIT), oMLX prefill schedule (Apache-2.0), Looped Qwen
  (MIT), FITQ spec constants (CC BY 4.0), HumanEvalPack benchmark prompts (MIT).
- Platform: Apple silicon only (Metal + optional Neural Engine). macOS 26.4+.
- Scope: serving engine for a curated family list — Qwen4-35B-A3B, Qwen3.8-27B,
  Qwen3.6-35B-A3B, Qwen3.5-122B-A10B/Ornith, Qwen3.8-Flash-Next, Flint,
  Inkling-2-Mini (+oQh checkpoints). **No DeepSeek target family** — verified by
  grep for `deepseek` across `runtime/model/` (zero hits).

## 1. Layout (pinned commit)

- `runtime/engine/` — process/scheduling core: `Engine.cpp/.hpp`,
  `MemoryPlan.cpp/.hpp`, `StreamedMemoryPlan.cpp/.hpp`, `MemoryGovernor.cpp/.hpp`,
  `MemoryLedger.cpp/.hpp`, `MemoryAudit.cpp/.hpp`, `KvPool.cpp/.hpp`,
  `KvPageTier.cpp/.hpp`, `KvCache.cpp/.hpp`, `WriteBehind.cpp/.hpp`,
  `Scheduler.cpp/.hpp`, `WeightResidency.cpp/.hpp`, `Cache.cpp/.hpp`,
  `CacheDirectory.cpp/.hpp` (SSD cache), `Protocol.cpp/.hpp`, `FdTransport.cpp/.hpp`.
- `runtime/model/` — model implementations: `Qwen4Loop/Qwen4Steps/Qwen4Exp*`,
  `Qwen3_8`, `Qwen3_6Moe`, `Flint`, `Inkling2Loop*`, `GgufTarget/GgufFile/
  GgufPreparation`, `ExpertStore.cpp/.hpp`, `ExpertChunkLayout.hpp`,
  `SlotRecycler.cpp/.hpp`, `SsdReaders.cpp/.hpp`, `SpilledKvReads.cpp/.hpp`,
  `DFlashDraft.cpp/.hpp`, `DraftCheckpoint.cpp/.hpp`, `DraftContextPlan.cpp/.hpp`,
  `VerifyBudget.cpp/.hpp`, `LookupProposals.cpp/.hpp`, `WeightStore`, `ModelSizing`.
- `runtime/metal/` — Metal backend, `DeviceCapabilities.cpp/.hpp`, `CommandGraph`,
  `Residency`, `abi/` (incl. `QuantTables.h` with ggml-derived IQ/MXFP4 grids),
  `kernels/` (GGUF dequant follows ggml Metal `dequantize.h`/`mul_mm.metal`).
- `runtime/ane/` — Neural Engine prefill handoff (`Handoff.mm`, `Program.mm`).
- `server/` — OpenAI/Anthropic-compatible HTTP API; `docs/` — api.md, models.md,
  server.md, internals.md (~4 500 lines), performance.md, validate.md.
- `dev/tests/engine/` — very large C++/Metal test suite (memory governor, ledger,
  KV tiers, expert routing, draft tests, spill tests) + `dev/benchmarks/`.

## 2. Expert streaming (`runtime/model/ExpertStore.hpp` header docblock — read it;
it is the best single prose description found in any of the three repos)

- Routed experts "stay in their source files and are read into slots when a step
  routes them (`--expert-memory`)". Kernels address experts through a GPU address
  table (`ops::BlockMoeWeights`, `metal::AddressTable`), so resident and streamed
  experts run identical kernels.
- Slots are grouped by expert *size* (same gate/up/down formats+shapes) into
  `ops::ExpertChunks`: a floor chunk plus ~1 GiB **elastic chunks** that grow/shrink
  with memory pressure (`releaseAboveFloor` / `growTowardCap`); cold experts evicted
  to make room; kernels see only live chunks.
- `SlotRecycler` recycles slots across blocks for streamed sizes with adaptive
  replacement; single-block sizes stay fully resident.
- Loads run as host steps interleaved with GPU steps: claim slot → stage rows →
  GPU repack (`moe_expert_load`) → **read-ahead** of next block's likely experts
  weighted by routing scores, in pieces of `kAheadPieceBytes`, into places freed by
  the current round. Consecutive-expert file runs are read straight from the file
  with `F_NOCACHE`, page-widened, repacked from row offset.
- Related: `SsdReaders.cpp/.hpp`, `SpilledKvReads.cpp/.hpp`, `KvPageTier` +
  `KvPool` (KV pages tiered to SSD, `--max-cache-disk` up to 32 GiB,
  `--persistent-cache`), `WriteBehind.cpp` (SSD write-behind cache).

## 3. Memory governance

`MemoryGovernor` / `MemoryLedger` / `MemoryAudit` / `MemoryPlan` /
`StreamedMemoryPlan` implement explicit, audited memory accounting: a ledger of
allocations, an audit pass, planned vs streamed residency, elastic give-back under
pressure, thermal state input (`ThermalState.mm`). CLI surface: `--max-memory`,
`--kv-format {int8,bf16,nvfp4}`, `--state-format`, `--activations`,
`--disable-ane`, `--max-cache-disk`, `--persistent-cache`, `--idle-release`.
This is the closest existing implementation of the "explicit memory budgets and
allocation accounting" principle in the mission statement.

## 4. DFlash2 speculative decoding

- Every supported model decodes with a **per-family trained DFlash2 draft**
  (`docs/models.md` §Drafts): checkpoints are safetensors + `config.json`
  (`dflash_config.target_layer_ids` ≤ 8 target layers read, mask token, selector
  rank 256 / 16 candidates, 2048-token sliding window, block ≥ 8 rows, causal or
  block-visible attention). Family → draft mapping in `families.FAMILIES`;
  e.g. `incoai/Qwen4-35B-A3B-DFlash2` (successor to RadixArk's
  `RadixArk/Qwen4-35B-A3B-Dflash2`).
- Engine side: `DFlashDraft.cpp/.hpp` (ring KV per draft layer),
  `DraftCheckpoint`, `DraftContextPlan` (`addContextRebuild`), `VerifyBudget`,
  `LookupProposals` (lookup/n-gram style proposals), draft selector kernels.
- DFlash2 is a *different lineage* from llama.cpp's DFlash/DSpark implementations
  and from MacSeek's "dspark" draft GGUF (arch `dflash`, block 5, MXFP4 experts).
  All three are "block drafters reading target activations", but the checkpoint
  formats, kernels and acceptance plumbing are **not interchangeable**.
  Verified: Splash drafts are safetensors for its family list; llama.cpp has its
  own `src/models/dflash2.cpp` + `dspark.cpp` and `--spec-type` plumbing; nothing
  in either repo consumes the other's draft format.

## 5. Published performance (vendor claims, M5 Pro / M3-class, not ours)

From README: Qwen3.6-35B-A3B decode 210 tok/s, prefill 32K 2 011 tok/s, cached
TTFT 123 ms; Qwen3.8-Flash-Next decode 95 tok/s etc. These are single-Mac,
in-RAM-class models with trained drafts. **Not achievable with DeepSeek-V4.1-Flash
out-of-core on our hardware** and must not be quoted as Beast targets.

## 6. Relevance to Beast — classification

| Splash element | Classification for Beast |
|---|---|
| ExpertStore elastic-chunk slot streaming + address table | Portable with adaptation (design; impl is Metal/Apple-only) |
| Routing-score-weighted read-ahead | Portable with adaptation |
| MemoryGovernor/Ledger/Audit explicit budgeting | Portable with adaptation (strong candidate for Beast's allocator accounting design) |
| KvPageTier SSD KV spilling + WriteBehind | Portable with adaptation (matters only past ~64K ctx on our boxes) |
| DFlash2 draft engine | Hardware-specific + family-specific; llama.cpp's DSpark path is our starting point instead |
| Metal kernels / ANE prefill | Hardware-specific (Apple silicon only) |
| Server API surface (OpenAI+Anthropic, resumable SSE, tools) | Reference for our server requirements; llama.cpp server already covers most |
| Test-suite structure (fake memory, engine sim tests, property tests) | Portable with adaptation (process/tooling ideas) |

## 7. Compatibility caution

Splash and MacSeek cannot be combined as black boxes: different weight
representations (Splash repacks GGUF/MLX/AWQ/etc. into its own chunk/slot layout;
MacSeek reads raw GGUF block rows), different schedulers, different KV systems,
different draft formats, and neither runs on Windows/CUDA. Splash also has no
DeepSeek target. Splash is a **design library** for Beast, not a component.