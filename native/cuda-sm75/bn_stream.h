/* beast-native N2-2 Step 3 — STANDALONE double-buffered streamed-prefill
 * GEMM prototype on RTX 2070 (sm_75).
 *
 * THROUGHPUT PROTOTYPE ONLY — the engine NEVER calls this (engine.rs /
 * moe.rs / forward untouched; the engine stays at its Step-2 GPU-dense
 * state). Proves: Stream A (pinned H2D DMA of expert-sized quantized
 * weight blocks) overlaps Stream B (on-GPU dequant-to-FP16 + cublasGemmEx
 * FP16-TC / FP32-accumulate) so the pipeline time ~= max(H2D, GEMM), not
 * the sum. NOT a parity gate: the dequant here is a simple throughput
 * kernel, NOT the bit-exact pack of bn_cuda.cu (the bit-exact-vs-reorder
 * question is an N3 concern, already logged by the owner).
 *
 * cuBLAS is DELAY-LOADED (LoadLibraryExA + GetProcAddress): the CUDA v13.5
 * toolkit ships ONLY the cublas IMPORT lib (no cublas_static), so linking
 * cublas.lib would put a hard cublas64_13.dll dependency in every binary
 * that links beast-ffi (breaking `cargo test --workspace` on GPU-less /
 * toolkit-less hosts, which the static-cudart design deliberately supports).
 * Load order (mirrors build.rs's pinned-v13.5 policy — never v13.1):
 *   1. C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64\cublas64_13.dll
 *   2. %CUDAToolkit_ROOT%\bin\x64\cublas64_13.dll (only if ROOT contains v13.5)
 *   3. plain "cublas64_13.dll" (PATH search)
 * If none loads, bn_stream_available() == false and every entry point
 * returns -1 with a message (honest degradation, MacSeek principle).
 *
 * Prototype quantized block format "BN2B" (documented, synthetic — NOT a
 * real GGUF format; the real routed-expert slab is IQ2_XXS [5120,2304] =
 * 2,304,000 B/expert, docs/native/deepseek41-tensors.json):
 *   per 32-element quant block, 10 bytes, little-endian:
 *     [0..2)  fp16 scale `d` (finite normal, exponent forced to 15 -> 2^0)
 *     [2..10) 8 bytes = 32 x 2-bit codes; byte t holds elements 4t..4t+3,
 *             element 4t+r at bits [2r, 2r+2); code c -> q = (c ^ 2) - 2
 *             (0->0, 1->+1, 2->-2, 3->-1); dequantized value = d * q (fp16).
 *   A FULL expert slab [N=2304, K=5120] row-major in BN2B is
 *   (K/32)*N*10 = 3,686,400 B ~= 3.52 MiB — the same order as the real
 *   2.2 MiB IQ2_XXS slab (the spec's "expert-sized weight block" range
 *   2.2-4.3 MiB). block_bytes passed to the session MUST equal
 *   (k/32)*n*10 exactly (the dequant kernel's only contract).
 *
 * GEMM shape per block: C[M,N] = X[M,K] * W[N,K]^T (fp16 inputs, fp32
 * accumulate): cublasGemmEx(transa=CUBLAS_OP_T, transb=CUBLAS_OP_N,
 * m=N, n=M, k=K, A=W16 ld=K, B=X16 ld=K, C ld=N, CUDA_R_16F/CUDA_R_32F,
 * CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) — the N2-0 cuda_bench.cu
 * pattern that measured the 31.5 TFLOPS FP16-TC ceiling (FP16 inputs +
 * COMPUTE_32F engage Tensor Cores on sm_75 with default math; no math-mode
 * override needed — verified by achieved TFLOPS >> the 7.46 TFLOPS FP32
 * CUDA-core peak of the 2070).
 *
 * Ownership: the session owns ALL its device/pinned allocations (freed by
 * bn_stream_session_destroy; no pointer ever leaves the lib except via the
 * caller-owned trial out-structs / bench out-arrays). Streams/events/handle
 * are session-private. All entries error-checked; bn_stream_last_error
 * returns a thread-local message.
 */
#ifndef BN_STREAM_H
#define BN_STREAM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque session: one (M,K,N, n_blocks, block_bytes) pipeline configuration
 * with all buffers/streams/events/cublas state. Single-threaded by design
 * (the engine's GPU work is one-at-a-time by policy). */
typedef struct bn_stream_session bn_stream_session;

/* One interleaved trial: the four timed segments back-to-back (each timed
 * with CUDA events; cudaStreamSynchronize only OUTSIDE the timed region):
 *   h2d_ms     — SOLO Stream A: n_blocks pinned H2D memcpys (block_bytes
 *                each) into the 2 alternating device staging buffers.
 *   dequant_ms — SOLO Stream B: n_blocks BN2B dequant kernels (wq_all ->
 *                the 2 fp16 weight buffers), no GEMM (breakdown only).
 *   gemm_ms    — SOLO Stream B: n_blocks x (dequant + cublasGemmEx), the
 *                real Stream-B workload.
 *   overlap_ms — the double-buffered 2-stream pipeline over all blocks.
 * Checksums (taken after the overlap run, outside the timed region):
 *   gemm_checksum  — sum |C| over the LAST block's fp32 output (GPU
 *                    reduction -> host); nonzero + finite proves the GEMM
 *                    consumed real dequantized data.
 *   dma_bytes_exact — 1 iff the last staging buffer's bytes are BYTE-IDENTICAL
 *                    to the pinned host block that was DMA'd (proves the
 *                    H2D moved the real bytes). */
typedef struct bn_stream_trial {
    double h2d_ms;
    double dequant_ms;
    double gemm_ms;
    double overlap_ms;
    double gemm_checksum;
    int    dma_bytes_exact; /* 0/1 */
} bn_stream_trial;

/* Create a session for the streamed-prefill pipeline.
 *   m          — prefill batch rows (activation matrix X is [m,k] fp16).
 *   k, n       — expert matmul dims (the DeepSeek-4.1 routed-expert shape
 *                is k=5120, n=2304).
 *   n_blocks   — expert weight blocks streamed per run (1..64).
 *   block_bytes — quantized bytes per block; MUST be (k/32)*n*10 (BN2B
 *                full-slab size).
 * Validates geometry + sm_75 device + cublas DLL load; allocates all device
 * buffers (2 staging + full-resident quant source + 2 fp16 weight + X +
 * 2 fp32 C slots + checksum partials) and pinned host blocks (LCG-filled,
 * distinct per block), pre-uploads X, zeroes C. Returns 0/-1. */
int bn_stream_session_create(int m, int k, int n, int n_blocks, size_t block_bytes,
                             bn_stream_session **out);

/* Run ONE interleaved trial (h2d solo -> dequant solo -> gemm solo ->
 * overlap) and fill `trial` (caller-owned). Checksums are taken after the
 * overlap run's stream syncs (outside every timed region). 0/-1. */
int bn_stream_session_run_trial(bn_stream_session *s, bn_stream_trial *trial);

/* Total device bytes allocated by this session (staging + resident quant +
 * fp16 weights + X + C slots + partials). cublas's own internal workspace
 * is NOT counted (query free_vram around a run for the true delta). */
uint64_t bn_stream_session_vram_bytes(const bn_stream_session *s);

/* cuBLAS version the session's handle reports (major*100+minor, e.g.
 * 131100 = 13.1.1... cuBLAS 13.x); 0 if unavailable. Bench provenance. */
int bn_stream_session_cublas_version(const bn_stream_session *s);

/* Sync + free everything + destroy streams/events/handle. The cublas DLL
 * stays loaded process-wide (loaded once). NULL-safe. */
void bn_stream_session_destroy(bn_stream_session *s);

/* Pure pinned H2D DMA bench (G-3a): per trial, DMA `total_bytes` from a
 * pinned host buffer into 2 ALTERNATING device staging buffers of
 * `block_bytes` each, in ceil(total/block) chunks (last chunk = remainder;
 * total need NOT be a multiple). Same alternating-2-buffer pattern as the
 * pipeline's solo-H2D mode. `ms_out`/`gbps_out` are caller-owned arrays of
 * length `trials` (trial 0 is the cold trial — the caller drops it);
 * `exact_out` (optional) receives 1 iff a post-run D2H of the last-written
 * staging buffer is byte-identical to its pinned source. 0/-1. */
int bn_h2d_bench(size_t block_bytes, size_t total_bytes, int trials,
                 double *ms_out, double *gbps_out, int *exact_out);

/* 1 if an sm_75 device is present AND the cublas64_13 DLL loaded AND all
 * five cublas symbols resolved; 0 otherwise. Cheap after the first call
 * (cached). */
int bn_stream_available(void);

/* ---- Pass 3C: fast batched GEMM for m > 1 dense projections ---- */
typedef struct bn_fast_gemm bn_fast_gemm;
int bn_fast_gemm_available(void);
int bn_fast_gemm_create(bn_fast_gemm **out);
void bn_fast_gemm_destroy(bn_fast_gemm *g);
/* fmt: 0=F32, 1=Q8_0, 2=Q5_K, 3=Q6_K, 4=BF16 (BN_CUDA_FMT_* ids).
 * dev_w: resident quantized weights [n_out][n_in]; dev_x: f32 [m][n_in];
 * dev_y: f32 [m][n_out] (token-major). Async on `stream`. */
int bn_fast_gemm_run(bn_fast_gemm *g, int fmt, const void *dev_w, const float *dev_x,
                     float *dev_y, size_t n_out, size_t n_in, int m, cudaStream_t stream);

/* Thread-local last-error message (never NULL). */
const char *bn_stream_last_error(void);

/* Build stamp for bench provenance. */
const char *bn_stream_version(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BN_STREAM_H */
