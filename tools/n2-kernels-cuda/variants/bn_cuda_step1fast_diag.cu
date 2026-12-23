/* beast-native N2-2 dp4a-speed probe — TASK 1 DIAGNOSTIC VARIANT (NOT SHIPPED).
 *
 * RECONSTRUCTION of the lost Step-1 "fast" pack (source overwritten by the
 * Step-2 bit-exact rewrite; uncommitted): 4-way bit-parallel __dp4a on
 * 2-byte-aligned u32 loads + the llama.cpp vecdotq.cuh correction idioms
 * (Q6_K aux8=raw6-32 via dp4a + 0xE0E0E0E0 second dp4a; Q5_K qs4+16*qh via
 * two dp4a; bsums-style corrections), with the f32 block-sum fold
 * REORDERED/parallel (NOT matmul.rs order) — plus the ONLY fix applied vs
 * the original Step-1 pack: nearest_int's magic add is non-contracted
 * (__fadd_rn(__fmul_rn(iscale, x), magic) semantics; the quant kernels are
 * the Step-2 ones, which already carry that fix).
 *
 * PURPOSE: isolate whether pure f32-fold REORDERING (~1e-7) still breaks
 * the G1 overlap gate once the nvcc FMA-contracted nearest_int qs-flips are
 * gone (Step-2 evidence: overlap 0.55 with BOTH effects present). Run ONCE
 * via replay1 nt=8 + beast-check oracle; numbers logged, pack reverted.
 *
 * Built by crates/beast-ffi/build.rs: nvcc 13.5 -arch=sm_75.
 * See bn_cuda.h for the ABI + ownership contract.
 */
#include "bn_cuda.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>

/* ------------------------------------------------------------------ */
/* thread-local last error                                             */
/* ------------------------------------------------------------------ */
static thread_local char g_last_err[256] = {0};
static void set_err(const char *msg) { std::strncpy(g_last_err, msg, sizeof(g_last_err) - 1); g_last_err[sizeof(g_last_err) - 1] = 0; }
const char *bn_cuda_last_error(void) { return g_last_err[0] ? g_last_err : "ok"; }
const char *bn_cuda_version(void) { return "n2-2-step1fast-DIAG-reorder-ni-fix sm_75 nvcc13.5"; }

#define CUDA_CHECK(call)                                                              \
    do {                                                                               \
        cudaError_t _e = (call);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::snprintf(g_last_err, sizeof(g_last_err), "%s: %s", #call,            \
                          cudaGetErrorString(_e));                                     \
            return -1;                                                                 \
        }                                                                              \
    } while (0)

/* ------------------------------------------------------------------ */
/* device probe                                                        */
/* ------------------------------------------------------------------ */
int bn_cuda_have_device(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) { cached = 0; return 0; }
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { cached = 0; return 0; }
    /* sm_75 = major 7, minor 5 (Turing). Accept any device; the build is
     * sm_75-only so a non-sm_75 device simply cannot run these kernels. */
    cached = (p.major == 7 && p.minor == 5) ? 1 : 0;
    if (!cached) std::snprintf(g_last_err, sizeof(g_last_err),
                               "device 0 is sm_%d%d, kernels built for sm_75", p.major, p.minor);
    return cached;
}

/* ------------------------------------------------------------------ */
/* bit-exact ports of matmul.rs / fp16.rs helpers                     */
/* ------------------------------------------------------------------ */
__device__ __forceinline__ float bits_to_f32(unsigned int u) { return __uint_as_float(u); }
__device__ __forceinline__ unsigned int f32_to_bits(float f) { return __float_as_uint(f); }

/* ggml nearest_int (magic number), matmul.rs:85-90.
 * N2-2 Step 2 BIT-EXACTNESS: the magic add MUST stay a separate rounded
 * add — nvcc's default FMA contraction would fuse a caller's `a * b`
 * product into `fma(a, b, magic)` (one rounding) while the Rust reference
 * emits mul.rn + add.rn (two roundings); near a .5 boundary that flips
 * nearest_int by 1 (caught on real L27 wo_a activations: qs[6] 41 vs 42).
 * __fadd_rn forces the unfused sequence. */
__device__ __forceinline__ int nearest_int(float f) {
    float val = __fadd_rn(f, 12582912.0f);
    unsigned int i = f32_to_bits(val);
    return (int)((i & 0x007fffffu) - 0x00400000u); /* wrapping_sub on u32 -> i32 */
}

/* ggml_compute_fp32_to_bf16 RNE + quiet NaN, matmul.rs:94-101 */
__device__ __forceinline__ unsigned short f32_to_bf16_bits(float f) {
    unsigned int i = f32_to_bits(f);
    if ((i & 0x7fffffffu) > 0x7f800000u) return (unsigned short)(((i >> 16) | 64u) & 0xffffu);
    return (unsigned short)(((i + 0x7fffu + ((i >> 16) & 1u)) >> 16) & 0xffffu);
}
__device__ __forceinline__ float bf16_bits_to_f32(unsigned short b) {
    return bits_to_f32(((unsigned int)b) << 16);
}

/* fp16 -> f32 (magic-number, fp16.rs:29-51). h = fp16 bits. */
__device__ __forceinline__ float fp16_to_f32(unsigned short h) {
    unsigned int w = ((unsigned int)h) << 16;
    unsigned int sign = w & 0x80000000u;
    unsigned int two_w = w + w;
    const unsigned int exp_offset = 0xE0u << 23;
    float exp_scale = bits_to_f32(0x07800000u); /* 2^-112 */
    float normalized_value = bits_to_f32(((two_w >> 4) + exp_offset)) * exp_scale;
    const unsigned int magic_mask = 126u << 23;
    float magic_bias = 0.5f;
    float denormalized_value = bits_to_f32(((two_w >> 17) | magic_mask) ) - magic_bias;
    const unsigned int denormalized_cutoff = 1u << 27;
    unsigned int result = sign | (two_w < denormalized_cutoff ? f32_to_bits(denormalized_value)
                                                               : f32_to_bits(normalized_value));
    return bits_to_f32(result);
}

/* f32 -> fp16 bits (magic-number + F16C NaN, fp16.rs:65-98) */
__device__ __forceinline__ unsigned short f32_to_fp16(float f) {
    unsigned int w = f32_to_bits(f);
    if ((w & 0x7fffffffu) > 0x7f800000u) { /* NaN: F16C semantics */
        unsigned int sign = w & 0x80000000u;
        unsigned int mant = (w >> 13) & 0x3ffu;
        return (unsigned short)((((sign >> 16) | 0x7e00u) | mant) & 0xffffu);
    }
    float scale_to_inf = bits_to_f32(0x77800000u);
    float scale_to_zero = bits_to_f32(0x08800000u);
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;
    unsigned int shl1_w = w + w;
    unsigned int sign = w & 0x80000000u;
    unsigned int bias = shl1_w & 0xff000000u;
    if (bias < 0x71000000u) bias = 0x71000000u;
    base = bits_to_f32((bias >> 1) + 0x07800000u) + base;
    unsigned int bits = f32_to_bits(base);
    unsigned int exp_bits = (bits >> 13) & 0x00007c00u;
    unsigned int mantissa_bits = bits & 0x00000fffu;
    unsigned int nonsign = exp_bits + mantissa_bits;
    return (unsigned short)((((sign >> 16) | (shl1_w > 0xff000000u ? 0x7e00u : nonsign)) & 0xffffu));
}

/* ------------------------------------------------------------------ */
/* block structs (mirror matmul.rs Q8_0Block / Q8KBlock layouts)      */
/* ------------------------------------------------------------------ */
struct DevQ8_0Block { unsigned short d; signed char qs[32]; };      /* 34 B */
struct DevQ8KBlock { float d; signed char qs[256]; short bsums[16]; }; /* 4 + 256 + 32 = 292 B */

/* ------------------------------------------------------------------ */
/* activation quantization pre-pass kernels                           */
/*   x: host f32 [n_in] copied to dev_x; these write dev_act.         */
/* ------------------------------------------------------------------ */

/* BF16: round x to bf16, store as f32 (dot reads f32). F32: passthrough. */
__global__ void k_quant_bf16(const float *x, float *act, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) act[i] = bf16_bits_to_f32(f32_to_bf16_bits(x[i]));
}
__global__ void k_quant_f32(const float *x, float *act, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) act[i] = x[i];
}

/* Q8_0: one thread per 32-block (matmul.rs:152-171). */
__global__ void k_quant_q8_0(const float *x, DevQ8_0Block *act, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float *xb = x + b * 32;
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) { float a = fabsf(xb[j]); amax = amax > a ? amax : a; }
    float d = amax / 127.0f;
    float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    DevQ8_0Block blk;
    blk.d = f32_to_fp16(d);
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        /* roundf = half away from zero; CUDA roundf matches Rust f32::round */
        float v = roundf(xb[j] * id);
        int q = (int)v;
        if (q > 127) q = 127; if (q < -128) q = -128;
        blk.qs[j] = (signed char)q;
    }
    act[b] = blk;
}

/* Q8_K: one thread per 256-block (matmul.rs:111-149). */
__global__ void k_quant_q8_k(const float *x, DevQ8KBlock *act, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float *xb = x + b * 256;
    float max = 0.0f, amax = 0.0f;
    for (int j = 0; j < 256; ++j) { float a = fabsf(xb[j]); if (a > amax) { amax = a; max = xb[j]; } }
    DevQ8KBlock blk;
    if (amax == 0.0f) {
        blk.d = 0.0f;
        for (int j = 0; j < 256; ++j) blk.qs[j] = 0;
        for (int j = 0; j < 16; ++j) blk.bsums[j] = 0;
        act[b] = blk;
        return;
    }
    float iscale = -127.0f / max;
    for (int j = 0; j < 256; ++j) {
        int q = nearest_int(iscale * xb[j]);
        if (q > 127) q = 127;
        blk.qs[j] = (signed char)q;
    }
    for (int j = 0; j < 16; ++j) {
        int sum = 0;
        for (int l = 0; l < 16; ++l) sum += (int)blk.qs[j * 16 + l];
        blk.bsums[j] = (short)sum;
    }
    blk.d = 1.0f / iscale;
    act[b] = blk;
}

/* ------------------------------------------------------------------ */
/* DIAG (Step-1 style): FAST GEMV kernel pack — REORDERED f32 folds.  */
/*                                                                     */
/* Integer paths: 4-way bit-parallel __dp4a (exact int32 per group/   */
/* block — int add is associative). f32 paths: PLAIN ops (FMA         */
/* contraction allowed), per-lane accumulation + warp tree-reduce —   */
/* NOT matmul.rs order. This is the Step-1 "fast" pack reconstruction */
/* (plus the nearest_int fix already in the quant kernels): the G1    */
/* diagnostic measures whether f32 reorder ALONE breaks the overlap   */
/* gate. NOT bit-exact; NOT shipped.                                  */
/*                                                                     */
/* Alignment: the 34 B Q8_0 / 210 B Q6_K / 176 B Q5_K block strides    */
/* leave 4-byte loads misaligned for odd blocks — qs/ql/qh loads use   */
/* 2-byte-aligned uint16-pair u32 loads (load_u32_u16); the 176 B      */
/* Q5_K stride keeps d/dmin/scales12 4-aligned (direct u32).            */
/* ------------------------------------------------------------------ */

/* 2-byte-aligned 32-bit load: two uint16 -> uint32 (LE). */
__device__ __forceinline__ unsigned int load_u32_u16(const unsigned char *p) {
    const unsigned short *h = (const unsigned short *)p;
    return (unsigned int)h[0] | ((unsigned int)h[1] << 16);
}

/* Q5_K scale/mins unpack (matmul.rs:277-315, quants.c:847-852): 12     */
/* packed bytes -> 16 bytes (0..7 scales, 8..15 mins). Returns byte     */
/* `idx` (0..15) via predicated selects — NO local-memory array.        */
__device__ __forceinline__ unsigned int unpack_k_scale_byte(const unsigned char *s12, int idx) {
    const unsigned int KMASK1 = 0x3f3f3f3fu, KMASK2 = 0x0f0f0f0fu, KMASK3 = 0x03030303u;
    const unsigned int u0 = (unsigned int)s12[0] | ((unsigned int)s12[1] << 8) | ((unsigned int)s12[2] << 16) | ((unsigned int)s12[3] << 24);
    const unsigned int u1 = (unsigned int)s12[4] | ((unsigned int)s12[5] << 8) | ((unsigned int)s12[6] << 16) | ((unsigned int)s12[7] << 24);
    const unsigned int u2 = (unsigned int)s12[8] | ((unsigned int)s12[9] << 8) | ((unsigned int)s12[10] << 16) | ((unsigned int)s12[11] << 24);
    const unsigned int u3 = ((u2 >> 4) & KMASK2) | (((u1 >> 6) & KMASK3) << 4);
    const unsigned int ua = u1 & KMASK1;
    const unsigned int v1 = (u2 & KMASK2) | (((u0 >> 6) & KMASK3) << 4);
    const unsigned int v0 = u0 & KMASK1;
    /* bytes 0..3 = v0, 4..7 = v1, 8..11 = ua, 12..15 = u3 */
    const int w = idx >> 2;
    unsigned int word = (w == 0) ? v0 : (w == 1) ? v1 : (w == 2) ? ua : u3;
    return (word >> (8 * (idx & 3))) & 0xffu;
}

/* ---- DIAG (Step-1 style): F32 / BF16 fast = parallel f32 re-association ----
 * Four independent accumulators (float4 weight loads), plain +/* ops (nvcc
 * FMA contraction ALLOWED — this is the fast pack), tree-combined at the
 * end. Reordered vs matmul.rs:728-744's strict sequential chain — that is
 * the perturbation source this diagnostic measures. */
__global__ void k_gemv_f32_fast(const float *w, const float *x, float *y, size_t n_out, size_t n_in) {
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_out) return;
    const float *wr = w + r * n_in;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    size_t j = 0;
    const size_t n4 = n_in & ~(size_t)3;
    for (; j + 4 <= n4; j += 4) {
        const float4 wv = *(const float4 *)(wr + j);
        a0 += wv.x * x[j];
        a1 += wv.y * x[j + 1];
        a2 += wv.z * x[j + 2];
        a3 += wv.w * x[j + 3];
    }
    for (; j < n_in; ++j) a0 += wr[j] * x[j];
    y[r] = (a0 + a1) + (a2 + a3);
}

__global__ void k_gemv_bf16_fast(const unsigned short *w, const float *x, float *y, size_t n_out, size_t n_in) {
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_out) return;
    const unsigned short *wr = w + r * n_in;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    size_t j = 0;
    const size_t n4 = n_in & ~(size_t)3;
    for (; j + 4 <= n4; j += 4) {
        const uint2 wv = *(const uint2 *)(wr + j); /* 4 bf16 (8 B) */
        a0 += bf16_bits_to_f32((unsigned short)(wv.x & 0xffffu)) * x[j];
        a1 += bf16_bits_to_f32((unsigned short)(wv.x >> 16)) * x[j + 1];
        a2 += bf16_bits_to_f32((unsigned short)(wv.y & 0xffffu)) * x[j + 2];
        a3 += bf16_bits_to_f32((unsigned short)(wv.y >> 16)) * x[j + 3];
    }
    for (; j < n_in; ++j) a0 += bf16_bits_to_f32(wr[j]) * x[j];
    y[r] = (a0 + a1) + (a2 + a3);
}

/* ---- DIAG (Step-1 style): Q8_0 fast — warp/row, 1 lane per 32-blk, dp4a ----
 * Each lane reduces its block's 32 products with 8 __dp4a (exact int32 sumi
 * — int add is associative), forms the f32 block term with PLAIN ops
 * (FMA-allowed), accumulates per-lane across block iterations, then a
 * warp tree-reduce. The per-block fold ORDER differs from matmul.rs:700-712
 * (lane-parallel + tree) — the reorder perturbation this diagnostic wants. */
/* Padded Q8_0 activation block for shared staging (qs 4-aligned). */
struct DevQ8_0ActPadded { unsigned short d; unsigned short pad; signed char qs[32]; }; /* 36 B */

template <int ROWS>
__global__ void k_gemv_q8_0_fast(const DevQ8_0Block *w, const DevQ8_0Block *act, float *y,
                                 size_t n_out, size_t n_blk) {
    extern __shared__ unsigned char sh_raw[];
    const unsigned int pad = (16u - ((unsigned int)(uintptr_t)sh_raw & 15u)) & 15u;
    DevQ8_0ActPadded *sh_act = (DevQ8_0ActPadded *)(sh_raw + pad);
    const int tid = threadIdx.x, nthreads = blockDim.x;
    for (size_t b = tid; b < n_blk; b += nthreads) {
        DevQ8_0ActPadded p;
        p.d = act[b].d;
        p.pad = 0;
        #pragma unroll
        for (int k = 0; k < 32; ++k) p.qs[k] = act[b].qs[k];
        sh_act[b] = p;
    }
    __syncthreads();

    const int lane = tid & 31;
    const size_t r = (size_t)blockIdx.x * ROWS + (tid >> 5);
    if (r >= n_out) return;
    const DevQ8_0Block *wr = w + r * n_blk;

    float acc = 0.0f;
    for (size_t b = lane; b < n_blk; b += 32) {
        int sumi = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const unsigned int wv = load_u32_u16((const unsigned char *)(wr[b].qs + 4 * k));
            const unsigned int av = *(const unsigned int *)(sh_act[b].qs + 4 * k);
            sumi = __dp4a((int)wv, (int)av, sumi);
        }
        const float dw = fp16_to_f32(wr[b].d);
        const float da = fp16_to_f32(sh_act[b].d);
        acc += (float)sumi * (dw * da); /* plain ops — fast pack */
    }
    /* warp tree-reduce (reordered fold) */
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[r] = acc;
}

/* ---- DIAG (Step-1 style): Q6_K fast — warp/row, 2 lanes per 16-elem group ----
 * Lane t owns scale group j = t&15, half h = t>>4 (elements p0 = 16j+8h ..
 * p0+8). Per matmul.rs:426-438 the element's ql byte is (p>>7)*64 +
 * ((p>>5)&1)*32 + (p&31) and the qh byte 128 + (p>>7)*32 + (p&31), with the
 * nibble half / 2-bit field selected by c = (p>>5)&3 — and p0 is 8-aligned,
 * so a lane's 8 elements read CONTIGUOUS ql/qh byte runs with constant c
 * (2-byte-aligned u32 loads; the 210 B stride flips 4-alignment per block).
 * raw6 bytes (0..63) via nibble/2-bit extract; the dot is dp4a(raw6, q8) +
 * dp4a(0xE0E0E0E0, q8) (the llama.cpp vecdotq.cuh "vil|vih + -32 second
 * dp4a" idiom: Σ q·(v-32), exact int32), times the group's i8 scale (exact
 * i32). The f32 fold is REORDERED: per-lane plain-op accumulation across
 * blocks + warp tree-reduce (vs matmul.rs's per-lane sequential sums[8] +
 * final sequential fold) — the perturbation source under test. */
template <int ROWS>
__global__ void k_gemv_q6_k_fast(const unsigned char *w, const DevQ8KBlock *act, float *y,
                                 size_t n_out, size_t n_blk) {
    extern __shared__ unsigned char sh_raw[];
    const unsigned int pad = (16u - ((unsigned int)(uintptr_t)sh_raw & 15u)) & 15u;
    const DevQ8KBlock *sh_act = (const DevQ8KBlock *)(sh_raw + pad);
    const int tid = threadIdx.x, nthreads = blockDim.x;
    { /* Cooperative staging of the activation row (shared by all ROWS rows). */
        const unsigned int *gsrc = (const unsigned int *)act;
        unsigned int *s = (unsigned int *)(sh_raw + pad);
        const size_t n_u32 = (size_t)n_blk * (sizeof(DevQ8KBlock) / 4); /* 73 */
        for (size_t i = tid; i < n_u32; i += nthreads) s[i] = gsrc[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const size_t r = (size_t)blockIdx.x * ROWS + (tid >> 5);
    if (r >= n_out) return;
    const unsigned char *wr = w + r * n_blk * 210;

    const int j = lane & 15;  /* scale group (elements 16j..16j+16) */
    const int h = lane >> 4;  /* half: elements 16j+8h .. 16j+8h+8 */
    const int p0 = (j << 4) + (h << 3);
    /* loop-invariant decode geometry (matmul.rs:426-438): */
    const int j2 = p0 >> 7;                  /* 0..1 */
    const int c = (p0 >> 5) & 3;             /* constant over the 8-element run */
    const int ql_off = (j2 << 6) + ((c & 1) << 5) + (p0 & 31);
    const int qh_off = 128 + (j2 << 5) + (p0 & 31);
    const unsigned int nib_shift = (unsigned int)((c >> 1) << 2); /* 0 or 4: high nibble */

    float acc = 0.0f;
    for (size_t blk = 0; blk < n_blk; ++blk) {
        const unsigned char *wb = wr + blk * 210;
        const DevQ8KBlock &ab = sh_act[blk];
        /* 8 contiguous ql bytes (same nibble half) + 8 contiguous qh bytes
         * (same 2-bit field 2c..2c+1) -> raw6 bytes v0..v7 (0..63). */
        const unsigned int W0 = load_u32_u16(wb + ql_off);
        const unsigned int W1 = load_u32_u16(wb + ql_off + 4);
        const unsigned int G0 = load_u32_u16(wb + qh_off);
        const unsigned int G1 = load_u32_u16(wb + qh_off + 4);
        const unsigned int v0 = ((W0 >> nib_shift) & 0x0F0F0F0Fu) | ((G0 >> (2 * c)) & 0x03030303u) << 4;
        const unsigned int v1 = ((W1 >> nib_shift) & 0x0F0F0F0Fu) | ((G1 >> (2 * c)) & 0x03030303u) << 4;
        const unsigned int q0 = *(const unsigned int *)(ab.qs + p0);
        const unsigned int q1 = *(const unsigned int *)(ab.qs + p0 + 4);
        /* Σ q·(v-32) over the 8 elements: main dp4a + 0xE0E0E0E0 (-32) dp4a */
        int s = __dp4a((int)v0, (int)q0, 0);
        s = __dp4a((int)0xE0E0E0E0u, (int)q0, s);
        s = __dp4a((int)v1, (int)q1, s);
        s = __dp4a((int)0xE0E0E0E0u, (int)q1, s);
        const int scale = (int)(signed char)wb[192 + j];
        const int contrib = scale * s; /* exact i32 (|s| <= 8*127*32, |scale| <= 128) */
        const float d = fp16_to_f32(*(const unsigned short *)(wb + 208)) * ab.d; /* plain */
        acc += d * (float)contrib; /* plain — REORDERED fold */
    }
    /* warp tree-reduce (reordered) */
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[r] = acc;
}

/* ---- DIAG (Step-1 style): Q5_K fast — warp/row, 4 lanes per 32-elem group ----
 * Lane t owns group j = t&7 (elements 32j..32j+32), quarter qq = t>>3
 * (elements p0 = 32j+8qq .. +8). Per matmul.rs:330-348 the element's q4
 * byte is 48 + (p>>6)*32 + (p&31), the hm byte 16 + (p&31), nibble half
 * (p>>5)&1, hm bit (p>>6)*2 + ((p>>5)&1) — p0 8-aligned => a lane's 8
 * elements read CONTIGUOUS q4/hm byte runs with constant _j/c (the 176 B
 * stride keeps 4-alignment: direct u32 loads). aux8 = qs4 + 16*qh-bit
 * (0..31, NO -32 correction — the min term lives in sumi) via two dp4a
 * (exact int32); scale from the unpacked 12-byte field (exact i32).
 * sumi = Σ_{j<16} bsums[j]*mins[j>>1] runs lane-parallel (lane j<16 takes
 * term j) with a REORDERED f32 fold (per-lane plain accumulation + tree)
 * — vs matmul.rs's sequential sumi/sumf; that reordering is the
 * perturbation source under test. */
template <int ROWS>
__global__ void k_gemv_q5_k_fast(const unsigned char *w, const DevQ8KBlock *act, float *y,
                                 size_t n_out, size_t n_blk) {
    extern __shared__ unsigned char sh_raw[];
    const unsigned int pad = (16u - ((unsigned int)(uintptr_t)sh_raw & 15u)) & 15u;
    const DevQ8KBlock *sh_act = (const DevQ8KBlock *)(sh_raw + pad);
    const int tid = threadIdx.x, nthreads = blockDim.x;
    { /* Cooperative staging of the activation row (shared by all ROWS rows). */
        const unsigned int *gsrc = (const unsigned int *)act;
        unsigned int *s = (unsigned int *)(sh_raw + pad);
        const size_t n_u32 = (size_t)n_blk * (sizeof(DevQ8KBlock) / 4);
        for (size_t i = tid; i < n_u32; i += nthreads) s[i] = gsrc[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const size_t r = (size_t)blockIdx.x * ROWS + (tid >> 5);
    if (r >= n_out) return;
    const unsigned char *wr = w + r * n_blk * 176;

    const int j = lane & 7;   /* group (elements 32j..32j+32) */
    const int qq = lane >> 3; /* quarter: elements 32j+8qq .. +8 */
    const int p0 = (j << 5) + (qq << 3);
    /* loop-invariant decode geometry (matmul.rs:330-348): */
    const int _j = j >> 1;          /* p>>6, constant over the run */
    const int c = j & 1;            /* nibble half (p>>5)&1 */
    const int q4_off = 48 + (_j << 5) + (qq << 3);
    const int hm_off = 16 + (qq << 3);

    float acc = 0.0f;  /* main term */
    float accm = 0.0f; /* sumi/min term (lane j<16 only) */
    for (size_t blk = 0; blk < n_blk; ++blk) {
        const unsigned char *wb = wr + blk * 176;
        const DevQ8KBlock &ab = sh_act[blk];
        const unsigned int W0 = *(const unsigned int *)(wb + q4_off);
        const unsigned int W1 = *(const unsigned int *)(wb + q4_off + 4);
        const unsigned int Q0 = *(const unsigned int *)(wb + hm_off);
        const unsigned int Q1 = *(const unsigned int *)(wb + hm_off + 4);
        const unsigned int v0 = ((W0 >> (4 * c)) & 0x0F0F0F0Fu) | (((Q0 >> j) & 0x01010101u) << 4);
        const unsigned int v1 = ((W1 >> (4 * c)) & 0x0F0F0F0Fu) | (((Q1 >> j) & 0x01010101u) << 4);
        const unsigned int q0 = *(const unsigned int *)(ab.qs + p0);
        const unsigned int q1 = *(const unsigned int *)(ab.qs + p0 + 4);
        int s = __dp4a((int)v0, (int)q0, 0);
        s = __dp4a((int)v1, (int)q1, s); /* exact int32 (aux8 0..31, no -32) */
        const int scale = (int)unpack_k_scale_byte(wb + 4, j);
        const int contrib = scale * s; /* exact i32 (|s| <= 8*127*31, scale <= 63) */
        const float d = fp16_to_f32((unsigned short)(*(const unsigned int *)wb)) * ab.d; /* plain */
        acc += d * (float)contrib; /* plain — REORDERED fold */
        /* sumi term (matmul.rs:350-353, 397-398), lane-parallel + reordered */
        if (lane < 16) {
            const int minsV = (int)unpack_k_scale_byte(wb + 4, 8 + (lane >> 1));
            const int part = (int)ab.bsums[lane] * minsV;
            const float dmin = fp16_to_f32((unsigned short)(*(const unsigned int *)wb >> 16)) * ab.d;
            accm += dmin * (float)part; /* plain */
        }
    }
    float tot = acc - accm;
    /* warp tree-reduce (reordered) */
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, o);
    if (lane == 0) y[r] = tot;
}
/* ------------------------------------------------------------------ */
/* host: activation quantization                                       */
/* ------------------------------------------------------------------ */
static size_t quant_act_bytes(int fmt, size_t n_in) {
    switch (fmt) {
        case BN_CUDA_FMT_F32:  return n_in * sizeof(float);
        case BN_CUDA_FMT_BF16: return n_in * sizeof(float);
        case BN_CUDA_FMT_Q8_0: return (n_in / 32) * sizeof(DevQ8_0Block);
        case BN_CUDA_FMT_Q5_K:
        case BN_CUDA_FMT_Q6_K: return (n_in / 256) * sizeof(DevQ8KBlock);
        default: return 0;
    }
}

int bn_cuda_quant_act(int fmt, const float *host_x, void *dev_act, size_t n_in,
                      bn_cuda_stream stream) {
    if (!host_x || !dev_act) { set_err("quant_act: null ptr"); return -1; }
    float *dx = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, n_in * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dx, host_x, n_in * sizeof(float), cudaMemcpyHostToDevice));
    const int T = 256;
    auto grid = [&](size_t work) { return (unsigned int)((work + T - 1) / T); };
    cudaStream_t s = (cudaStream_t)stream;
    switch (fmt) {
        case BN_CUDA_FMT_F32:  k_quant_f32<<<grid(n_in), T, 0, s>>>(dx, (float *)dev_act, n_in); break;
        case BN_CUDA_FMT_BF16: k_quant_bf16<<<grid(n_in), T, 0, s>>>(dx, (float *)dev_act, n_in); break;
        case BN_CUDA_FMT_Q8_0: k_quant_q8_0<<<grid(n_in / 32), T, 0, s>>>(dx, (DevQ8_0Block *)dev_act, n_in / 32); break;
        case BN_CUDA_FMT_Q5_K:
        case BN_CUDA_FMT_Q6_K: k_quant_q8_k<<<grid(n_in / 256), T, 0, s>>>(dx, (DevQ8KBlock *)dev_act, n_in / 256); break;
        default: cudaFree(dx); set_err("quant_act: bad fmt"); return -1;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaFree(dx);
    return 0;
}

/* ------------------------------------------------------------------ */
/* host: device-pointer GEMV (bench + Step 2 use this)                 */
/* ------------------------------------------------------------------ */
int bn_cuda_gemv_dev(int fmt, const void *dev_w, const void *dev_act, void *dev_y,
                     size_t n_out, size_t n_in, bn_cuda_stream stream) {
    if (!dev_w || !dev_act || !dev_y) { set_err("gemv_dev: null ptr"); return -1; }
    const int ROWS = 8;      /* quant-GEMV: warps per block (1 warp/row) */
    cudaStream_t s = (cudaStream_t)stream;
    size_t n_blk;
    switch (fmt) {
        case BN_CUDA_FMT_F32: {
            /* DIAG fast: 4-accumulator parallel f32 (reordered) */
            unsigned grid = (unsigned)((n_out + 127) / 128);
            k_gemv_f32_fast<<<grid, 128, 0, s>>>((const float *)dev_w, (const float *)dev_act, (float *)dev_y, n_out, n_in);
            break;
        }
        case BN_CUDA_FMT_BF16: {
            unsigned grid = (unsigned)((n_out + 127) / 128);
            k_gemv_bf16_fast<<<grid, 128, 0, s>>>((const unsigned short *)dev_w, (const float *)dev_act, (float *)dev_y, n_out, n_in);
            break;
        }
        case BN_CUDA_FMT_Q8_0: {
            /* DIAG fast: 1 lane/block dp4a + tree fold. */
            n_blk = n_in / 32;
            size_t shmem = n_blk * sizeof(DevQ8_0ActPadded) + 16;
            if (shmem > 48u * 1024u) { set_err("gemv_dev: n_in too large for shared act staging (48 KiB)"); return -1; }
            unsigned grid = (unsigned)((n_out + ROWS - 1) / ROWS);
            k_gemv_q8_0_fast<ROWS><<<grid, ROWS * 32, shmem, s>>>((const DevQ8_0Block *)dev_w, (const DevQ8_0Block *)dev_act, (float *)dev_y, n_out, n_blk);
            break;
        }
        case BN_CUDA_FMT_Q5_K: {
            n_blk = n_in / 256;
            size_t shmem = n_blk * sizeof(DevQ8KBlock) + 16;
            if (shmem > 48u * 1024u) { set_err("gemv_dev: n_in too large for shared act staging (48 KiB)"); return -1; }
            unsigned grid = (unsigned)((n_out + ROWS - 1) / ROWS);
            k_gemv_q5_k_fast<ROWS><<<grid, ROWS * 32, shmem, s>>>((const unsigned char *)dev_w, (const DevQ8KBlock *)dev_act, (float *)dev_y, n_out, n_blk);
            break;
        }
        case BN_CUDA_FMT_Q6_K: {
            n_blk = n_in / 256;
            size_t shmem = n_blk * sizeof(DevQ8KBlock) + 16;
            if (shmem > 48u * 1024u) { set_err("gemv_dev: n_in too large for shared act staging (48 KiB)"); return -1; }
            unsigned grid = (unsigned)((n_out + ROWS - 1) / ROWS);
            k_gemv_q6_k_fast<ROWS><<<grid, ROWS * 32, shmem, s>>>((const unsigned char *)dev_w, (const DevQ8KBlock *)dev_act, (float *)dev_y, n_out, n_blk);
            break;
        }
        default: set_err("gemv_dev: bad fmt"); return -1;
    }
    CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* ------------------------------------------------------------------ */
/* host convenience: device weights + host x/y                         */
/* ------------------------------------------------------------------ */
int bn_cuda_gemv(int fmt, const void *dev_w, size_t w_len, const float *host_x,
                 float *host_y, size_t n_out, size_t n_in, bn_cuda_stream stream) {
    (void)w_len;
    if (!dev_w || !host_x || !host_y) { set_err("gemv: null ptr"); return -1; }
    size_t ab = quant_act_bytes(fmt, n_in);
    if (ab == 0) { set_err("gemv: bad fmt"); return -1; }
    void *dev_act = nullptr;
    CUDA_CHECK(cudaMalloc(&dev_act, ab));
    if (bn_cuda_quant_act(fmt, host_x, dev_act, n_in, stream) != 0) { cudaFree(dev_act); return -1; }
    float *dev_y = nullptr;
    CUDA_CHECK(cudaMalloc(&dev_y, n_out * sizeof(float)));
    int rc = bn_cuda_gemv_dev(fmt, dev_w, dev_act, dev_y, n_out, n_in, stream);
    if (rc == 0) {
        CUDA_CHECK(cudaMemcpy(host_y, dev_y, n_out * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)stream));
    }
    cudaFree(dev_y);
    cudaFree(dev_act);
    return rc;
}

/* ------------------------------------------------------------------ */
/* N2-2 Step 2: memory plumbing (alloc/free/copies/mem-info)          */
/* ------------------------------------------------------------------ */

int bn_cuda_mem_get_info(uint64_t *free_b, uint64_t *total_b) {
    if (!free_b || !total_b) { set_err("mem_get_info: null ptr"); return -1; }
    CUDA_CHECK(cudaMemGetInfo(free_b, total_b));
    return 0;
}

int bn_cuda_alloc(void **dev, size_t len) {
    if (!dev) { set_err("alloc: null ptr"); return -1; }
    *dev = nullptr;
    if (len == 0) { set_err("alloc: zero len"); return -1; }
    CUDA_CHECK(cudaMalloc(dev, len));
    return 0;
}

int bn_cuda_free(void *dev) {
    if (!dev) { set_err("free: null ptr"); return -1; }
    CUDA_CHECK(cudaFree(dev));
    return 0;
}

int bn_cuda_h2d(void *dev, const void *host, size_t len) {
    if (!dev || !host) { set_err("h2d: null ptr"); return -1; }
    CUDA_CHECK(cudaMemcpy(dev, host, len, cudaMemcpyHostToDevice));
    return 0;
}

int bn_cuda_d2h(void *host, const void *dev, size_t len) {
    if (!host || !dev) { set_err("d2h: null ptr"); return -1; }
    /* Synchronous D2H: also drains the default stream's prior launches
     * (quant + gemv), so the caller sees completed outputs in `host`. */
    CUDA_CHECK(cudaMemcpy(host, dev, len, cudaMemcpyDeviceToHost));
    return 0;
}

size_t bn_cuda_quant_act_bytes(int fmt, size_t n_in) {
    return quant_act_bytes(fmt, n_in);
}

int bn_cuda_quant_act_dev(int fmt, const float *dev_x, void *dev_act, size_t n_in,
                          bn_cuda_stream stream) {
    if (!dev_x || !dev_act) { set_err("quant_act_dev: null ptr"); return -1; }
    const int T = 256;
    auto grid = [&](size_t work) { return (unsigned int)((work + T - 1) / T); };
    cudaStream_t s = (cudaStream_t)stream;
    switch (fmt) {
        case BN_CUDA_FMT_F32:  k_quant_f32<<<grid(n_in), T, 0, s>>>(dev_x, (float *)dev_act, n_in); break;
        case BN_CUDA_FMT_BF16: k_quant_bf16<<<grid(n_in), T, 0, s>>>(dev_x, (float *)dev_act, n_in); break;
        case BN_CUDA_FMT_Q8_0: k_quant_q8_0<<<grid(n_in / 32), T, 0, s>>>(dev_x, (DevQ8_0Block *)dev_act, n_in / 32); break;
        case BN_CUDA_FMT_Q5_K:
        case BN_CUDA_FMT_Q6_K: k_quant_q8_k<<<grid(n_in / 256), T, 0, s>>>(dev_x, (DevQ8KBlock *)dev_act, n_in / 256); break;
        default: set_err("quant_act_dev: bad fmt"); return -1;
    }
    CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* ------------------------------------------------------------------ */
/* host convenience: HOST weight bytes + host x/y (uploads w each      */
/* call). For the G-1a parity test + simple callers; Step 2's engine   */
/* uses the device-resident weight handle (bn_cuda_gemv_dev) so the    */
/* upload is amortized to init.                                        */
/* ------------------------------------------------------------------ */
int bn_cuda_gemv_host(int fmt, const uint8_t *host_w, size_t w_len, const float *host_x,
                      float *host_y, size_t n_out, size_t n_in, bn_cuda_stream stream) {
    if (!host_w || !host_x || !host_y) { set_err("gemv_host: null ptr"); return -1; }
    void *dev_w = nullptr;
    CUDA_CHECK(cudaMalloc(&dev_w, w_len));
    CUDA_CHECK(cudaMemcpy(dev_w, host_w, w_len, cudaMemcpyHostToDevice));
    int rc = bn_cuda_gemv(fmt, dev_w, w_len, host_x, host_y, n_out, n_in, stream);
    cudaFree(dev_w);
    return rc;
}
