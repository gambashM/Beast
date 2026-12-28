/* beast-native N3-1 Step 2 — RTX 2070 sm_75 dense quant-GEMV kernel pack
 * (DUAL: fast default + bit-exact debug; G1v2, ADR-0005).
 *
 * Narrow C ABI (ADR-0003 §3: buffers by pointer + explicit length + ownership
 * docs). One GEMV entry point covers the five DENSE weight formats the
 * VRAM-resident stack uses (routed IQ experts stay CPU-side — N2-1 Step 3):
 *
 *   fmt: 0=F32  1=Q8_0  2=Q5_K  3=Q6_K  4=BF16
 *        (keyed by GGUF type index in the Rust wrapper: 0/8/13/14/30)
 *   mode: BN_CUDA_MODE_FAST (default shipping path) | BN_CUDA_MODE_EXACT
 *        (--bit-exact debug/bisection mode, ADR-0005 §3)
 *
 * Parity contract (G1v2, ADR-0005): BOTH packs reproduce the frozen
 * oracle's activation quantization (the non-FMA nearest_int quantizer) and
 * the dot structure of crates/beast-native/src/quant/matmul.rs (the
 * G1-verified scalar reference), at different strictness:
 *
 *   MODE FAST (default): the dp4a+bsums pack — exact-int32 per-group/block
 *     sums (__dp4a; int addition is associative) + a REORDERED/parallel f32
 *     block fold (plain ops, FMA contraction allowed, warp tree-reduce).
 *     NOT bit-exact; gated by the G1v2 kernel gate (max_rel <= 1e-5 /
 *     cosine >= 0.999999 / zero NaN/Inf vs matmul.rs — measured ~1e-7) and
 *     the chaos-tolerant end-to-end gate. ~342 GB/s Q6_K class.
 *
 *   MODE EXACT (debug): the N2-2 Step-2 bit-exact pack — the SAME exact
 *     integer decompositions plus EXACTLY matmul.rs's f32 op sequence
 *     (explicit __fmul_rn/__fadd_rn/__fsub_rn, sequential per-block folds
 *     in matmul.rs order):
 *     - F32  : act used as f32;  s = fadd(fmul(w,x), s) sequential (matmul.rs:728-736)
 *     - BF16 : act rounded to bf16 (RNE); w,bf16->f32; seq f32 dot  (matmul.rs:737-744)
 *     - Q8_0 : act quantize_row_q8_0 (32-blk, fp16 d); per-blk int8
 *              sumi; sumf = fadd(sumf, fmul((float)sumi, fmul(dw,da)))
 *                                                          (matmul.rs:152-171,700-712)
 *     - Q5_K : act quantize_row_q8_K (256-blk); wrapping-i32 aux32[8] +
 *              sumi = sum bsums*mins; sums[l] += d*(aux32[l] as f32);
 *              sumf -= dmin*(sumi as f32); seq sums[0..8) fold
 *                                          (matmul.rs:111-149,318-404)
 *     - Q6_K : act quantize_row_q8_K; wrapping-i32 aux32[8];
 *              sums[l] += d*(aux32[l] as f32); seq fold (matmul.rs:407-478)
 *     Bit-identical to matmul.rs and the source of the A728EC0B... logits
 *     anchor; ~8.5 GB/s dense (the pre-G1v2 shipping path).
 *
 * Ownership: caller owns w/x/y; the lib reads w/x and writes y, never
 * retains pointers. Stream-aware (cudaStream_t; 0 = default). All launches
 * error-checked; bn_cuda_last_error returns a thread-local message.
 *
 * Built by crates/beast-ffi/build.rs with nvcc 13.5 -arch=sm_75
 * (CUDAToolkit_ROOT pinned v13.5). Scalar fallback: the Rust side uses
 * quant/matmul.rs whenever the device/lib is unavailable.
 */
#ifndef BN_CUDA_H
#define BN_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Dense GEMV format ids (stable ABI; the Rust CudaFmt enum maps GGUF index
 * -> this id: F32=0, Q8_0=8->1, Q5_K=13->2, Q6_K=14->3, BF16=30->4). */
#define BN_CUDA_FMT_F32  0
#define BN_CUDA_FMT_Q8_0 1
#define BN_CUDA_FMT_Q5_K 2
#define BN_CUDA_FMT_Q6_K 3
#define BN_CUDA_FMT_BF16 4

/* Kernel mode ids (G1v2, ADR-0005): the fast reorder-tolerant dp4a+bsums
 * pack is the DEFAULT shipping path; the bit-exact scalar-fold pack is the
 * --bit-exact debug/bisection mode (it reproduces the A728EC0B... anchor). */
#define BN_CUDA_MODE_FAST  0
#define BN_CUDA_MODE_EXACT 1

/* Opaque CUDA stream handle (cudaStream_t). NULL/0 = default stream. */
typedef void *bn_cuda_stream;

/* One-token dense GEMV: y[n_out] = dot(W row r, quant(x)) for r in 0..n_out.
 *
 *   w      : quantized weight matrix, row-major [n_out, n_in], packed in the
 *            format's block layout. w_len must equal
 *            n_out * (n_in / block_elems) * block_bytes for fmt.
 *   x      : f32 activations [n_in] (rmsnorm-bounded). Quantized on-GPU per
 *            fmt (shared pre-pass: Q8_0 32-blk / Q8_K 256-blk / bf16 RNE /
 *            f32 passthrough, non-FMA nearest_int). n_in must be a multiple
 *            of the fmt block_elems.
 *   y      : f32 output [n_out] (caller-owned).
 *   mode   : BN_CUDA_MODE_FAST (default) or BN_CUDA_MODE_EXACT.
 *   stream : CUDA stream (NULL = default).
 *
 * Returns 0 on success, -1 on error (bad fmt/mode/pointer/shape/launch); see
 * bn_cuda_last_error. */
int bn_cuda_gemv(int fmt, const void *dev_w, size_t w_len, const float *host_x,
                 float *host_y, size_t n_out, size_t n_in, int mode, bn_cuda_stream stream);

/* Host-weight convenience: `host_w` is the quantized weight matrix on the
 * HOST (row-major [n_out, n_in], packed per fmt); uploaded to VRAM per call.
 * For the standalone parity gate + simple callers; the engine uploads
 * once at init and uses bn_cuda_gemv_dev (device-resident weights). */
int bn_cuda_gemv_host(int fmt, const uint8_t *host_w, size_t w_len, const float *host_x,
                      float *host_y, size_t n_out, size_t n_in, int mode, bn_cuda_stream stream);

/* Quantize host f32 activations x[n_in] into a caller-owned DEVICE buffer
 * dev_act (cudaMalloc'd by the caller). Size by fmt: F32/BF16 -> n_in*4 B;
 * Q8_0 -> (n_in/32)*34 B; Q5_K/Q6_K -> (n_in/256)*292 B. Pair with
 * bn_cuda_gemv_dev for device-resident benches. Returns 0/-1. */
int bn_cuda_quant_act(int fmt, const float *host_x, void *dev_act, size_t n_in,
                      bn_cuda_stream stream);

/* Device-pointer GEMV: y[n_out] (device) = dot(dev_w row r, dev_act[n_in]).
 * dev_act must be pre-quantized via bn_cuda_quant_act (raw f32 for F32/BF16).
 * No host<->device copies in the timed path — the bandwidth-gate entry.
 * mode: BN_CUDA_MODE_FAST (default) or BN_CUDA_MODE_EXACT. */
int bn_cuda_gemv_dev(int fmt, const void *dev_w, const void *dev_act, void *dev_y,
                     size_t n_out, size_t n_in, int mode, bn_cuda_stream stream);

/* Pass 3A multi-vec GEMV (EXACT only): dev_act holds `m` pre-quantized
 * activations laid out contiguously ([m][act_bytes], act_bytes from
 * bn_cuda_quant_act_bytes); dev_y is [m][n_out] token-major. The weight
 * row/block is loaded once and dotted against all m tokens. Returns 0/-1. */
int bn_cuda_gemv_multi_dev(int fmt, const void *dev_w, const void *dev_act, void *dev_y,
                           size_t n_out, size_t n_in, int m, int mode, bn_cuda_stream stream);

/* ---- N2-2 Step 2: device-resident weight plumbing ---------------------
 *
 * The Step-2 engine uploads each dense weight ONCE at init (alloc + h2d)
 * and reuses it for every token via bn_cuda_gemv_dev; activations round-trip
 * through caller-owned scratch buffers (the Rust wrapper in beast-ffi owns
 * the pooling + serialization). All entries are error-checked; see
 * bn_cuda_last_error. Ownership: bn_cuda_alloc'd pointers are freed ONLY by
 * bn_cuda_free (the lib never retains or frees caller pointers). */

/* cudaMemGetInfo: ACTUAL free/total device bytes (WDDM: free reflects the
 * dedicated segment minus current usage). Returns 0/-1. */
int bn_cuda_mem_get_info(uint64_t *free_b, uint64_t *total_b);

/* Raw device allocation / release (cudaMalloc / cudaFree). */
int bn_cuda_alloc(void **dev, size_t len);
int bn_cuda_free(void *dev);

/* Synchronous host<->device copies (cudaMemcpy; the default stream
 * serializes them with the quant/gemv launches). */
int bn_cuda_h2d(void *dev, const void *host, size_t len);
int bn_cuda_d2h(void *host, const void *dev, size_t len);

/* ---- N3-1 Step 3: fused dense sub-block plumbing -----------------------
 *
 * The Step-3 engine path groups each layer's dense GEMVs into CONTIGUOUS
 * sub-blocks between CPU boundaries: ONE H2D at sub-block entry, batched
 * async quant/GEMV launches on ONE non-blocking stream (bn_cuda_quant_act_dev
 * and bn_cuda_gemv_dev are already stream-aware and enqueue WITHOUT
 * synchronizing), ONE D2H + stream sync at exit. The per-call synchronous
 * round-trips were the dominant per-token overhead (measured ~220 us of
 * d2h-sync per gemv call on WDDM); this path removes every intermediate
 * sync. All entries are error-checked; see bn_cuda_last_error. */

/* Create/destroy/sync a NON-BLOCKING stream (cudaStreamNonBlocking: it never
 * synchronizes with the legacy default stream — the Step-2 pooled-scratch
 * path keeps using stream 0 and shares NOTHING with these buffers except the
 * read-only resident weights). */
int bn_cuda_stream_create(bn_cuda_stream *out);
int bn_cuda_stream_destroy(bn_cuda_stream s);
int bn_cuda_stream_sync(bn_cuda_stream s);

/* Completion event for the fetch spin-poll (the WDDM blocking-sync
 * round-trip is ~10x the user-space query-poll latency; the poll cuts the
 * per-sub-block wait without changing any numerics). query: 1 = complete,
 * 0 = pending (cudaErrorNotReady), -1 = driver error. */
int bn_cuda_event_create(uint64_t *out);
int bn_cuda_event_record(uint64_t ev, bn_cuda_stream s);
int bn_cuda_event_query(uint64_t ev);
int bn_cuda_event_destroy(uint64_t ev);

/* Async copies ON `stream` (cudaMemcpyAsync). The `host` side should be
 * PINNED (bn_cuda_alloc_pinned) for true async DMA; a pageable host pointer
 * still works but the runtime stages it internally. */
int bn_cuda_h2d_async(void *dev, const void *host, size_t len, bn_cuda_stream s);
int bn_cuda_d2h_async(void *host, const void *dev, size_t len, bn_cuda_stream s);

/* Pinned host memory (cudaMallocHost / cudaFreeHost). bn_cuda_alloc_pinned
 * returns NULL on failure (last error set); bn_cuda_free_pinned(NULL) is a
 * no-op success. */
void *bn_cuda_alloc_pinned(size_t len);
int bn_cuda_free_pinned(void *p);

/* Quantized-activation byte size for fmt (F32/BF16 -> n_in*4; Q8_0 ->
 * (n_in/32)*34; Q5_K/Q6_K -> (n_in/256)*292). 0 on bad fmt. */
size_t bn_cuda_quant_act_bytes(int fmt, size_t n_in);

/* Device-source activation quantization: dev_act = quant(dev_x), same
 * kernels + parity contract as bn_cuda_quant_act but NO internal mallocs
 * (the caller supplies both device buffers, sized by
 * bn_cuda_quant_act_bytes / n_in*4). Enqueued on `stream`; the caller must
 * synchronize before reading dev_act (the Step-2 wrapper syncs via the
 * final D2H copy). Returns 0/-1. */
int bn_cuda_quant_act_dev(int fmt, const float *dev_x, void *dev_act, size_t n_in,
                          bn_cuda_stream stream);

/* Thread-local last-error message (never NULL). */
const char *bn_cuda_last_error(void);

/* Runtime device probe: 1 if a compute-capable sm_75 (major==7, minor==5)
 * device is present and initializable, else 0. Cheap; safe to call often. */
int bn_cuda_have_device(void);

/* Library version string (build stamp), for bench provenance. */
const char *bn_cuda_version(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BN_CUDA_H */
