/* beast-native N3-1 Step 2 — DUAL-PACK sm_75 dense GEMV library (G1v2, ADR-0005).
 *
 * TWO kernel packs share one C ABI + one activation-quantization pre-pass
 * (which carries the non-FMA nearest_int fix — the single quantizer both
 * packs use):
 *
 *   MODE FAST  (BN_CUDA_MODE_FAST — the DEFAULT shipping path, G1v2):
 *     the N2-2 Step-1 dp4a+bsums pack RECONSTRUCTED in
 *     tools/n2-kernels-cuda/variants/bn_cuda_step1fast_diag.cu: 4-way
 *     bit-parallel __dp4a exact-int32 block sums + a REORDERED/parallel f32
 *     fold (per-lane plain-op accumulation + warp tree-reduce; nvcc FMA
 *     contraction allowed on the f32 path). NOT bit-exact vs matmul.rs —
 *     it is bounded by the G1v2 KERNEL gate (max_rel <= 1e-5 / cosine >=
 *     0.999999 / zero NaN/Inf vs quant/matmul.rs; measured ~1e-7) and the
 *     chaos-tolerant end-to-end gate (ADR-0005). ~342 GB/s Q6_K class.
 *
 *   MODE EXACT (BN_CUDA_MODE_EXACT — the --bit-exact debug/bisection mode,
 *     ADR-0005 §3): the N2-2 Step-2 BIT-EXACT dp4a pack (below), bit-exact
 *     vs crates/beast-native/src/
 *     quant/matmul.rs (the G1-verified scalar oracle port) and the source of
 *     the A728EC0B... logits anchor:
 *   - Integer: int32 addition is 100% associative, so a parallel-warp dp4a
 *     yields the BIT-IDENTICAL exact int32 block sums of matmul.rs
 *     (Q6_K aux32[l] incl. the raw6-32 offset via the 0xE0E00000 second
 *     dp4a; Q5_K aux32[l] + the bsums*mins sumi; Q8_0 sumi). The i16
 *     truncation of matmul.rs's aux16 is the identity (|q8*aux8| <= 4064).
 *   - f32: EXACTLY matmul.rs's op sequence with explicit __fmul_rn/
 *     __fadd_rn/__fsub_rn (no FMA contraction): Q6_K/Q5_K per-lane
 *     sequential sums[l] folds across blocks + final sequential sums[0..8)
 *     fold (+ Q5_K lane-0 sumf -= dmin*sumi per block); Q8_0 lane-0
 *     sequential per-block fold in block order (owner spec).
 *   - fp16 d/dmin: __half2float (F16C cvt) — bit-identical to the magic
 *     converter fp16.rs:fp16_to_f32 for ALL non-NaN patterns (golden
 *     crosscheck 0/65536, fp16.rs:60-62); NaN fp16 scales are unreachable
 *     (the quantizers write finite scales; every gated path bounds d to
 *     finite; a NaN d would NaN the output and trip the zero-NaN gate).
 * F32/BF16 GEMV + the activation-quantization pre-pass kernels: the EXACT
 * mode keeps the Step-2 bit-exact sequential kernels (dp4a does not apply);
 * the FAST mode uses the 4-accumulator parallel re-association variants.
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
const char *bn_cuda_version(void) { return "n3-1-fast-default(dp4a+bsums)+bitexact-debug sm_75 nvcc13.5"; }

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

/* fp16 BITS -> f32 via F16C (cvt.f32.f16) — the dp4a pack's d/dmin decode.
 * Bit-identical to the magic converter fp16.rs:fp16_to_f32 for ALL non-NaN
 * patterns (golden crosscheck 0/65536, fp16.rs:60-62); NaN fp16 scales are
 * unreachable on gated paths (quantizers write finite scales; a NaN d would
 * NaN the output and trip the zero-NaN gate).
 * NOTE: takes the RAW BITS and reinterprets — __half2float(u16) would
 * IMPLICITLY convert the integer VALUE through __half(float) (u16 -> float
 * -> __half is a legal single-user-conversion), not reinterpret the bits
 * (0x3800 would become 14336.0 instead of 0.5). Caught by
 * cuda_gemv_bitexact_real_shapes_and_weights. */
__device__ __forceinline__ float h2f_bits(unsigned short bits) {
    return __half2float(__ushort_as_half(bits));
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
/* N2-2 dp4a-speed probe: BIT-EXACT dp4a GEMV kernel pack.            */
/*                                                                     */
/* Q6_K/Q5_K/Q8_0 (below): integer path 4-way bit-parallel __dp4a     */
/* (int32 addition is associative => the parallel-warp dp4a sums are   */
/* BIT-IDENTICAL to matmul.rs's exact int32 aux32/sumi; Q6_K's raw6-32 */
/* offset via the 0xE0E00000 second dp4a, Q5_K's min term via the      */
/* bsums*mins sumi). f32 path: EXACTLY matmul.rs's op sequence with    */
/* explicit __fmul_rn/__fadd_rn/__fsub_rn (no FMA contraction), folded */
/* SEQUENTIALLY at the block boundary (owner spec): Q6_K/Q5_K per-lane */
/* sequential sums[l] folds + final sequential sums[0..8) fold         */
/* (+ Q5_K lane-0 sumf -= dmin*sumi); Q8_0 lane-0 sequential per-block */
/* shfl fold in block order. The integer dp4a is parallel; only the    */
/* per-block f32 fold is sequential — the parity-preserving boundary.  */
/* F32/BF16 (above): unchanged Step-2 bit-exact sequential kernels     */
/* (dp4a does not apply).                                              */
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

/* N3-1 Step-2 alignment-aware u32 load (the original Step-1 pack's lever
 * for the 210 B / 34 B strides): those strides are 2 mod 4, so a block's
 * 2-byte-aligned payload address is 4-aligned on ALTERNATE blocks (even
 * blocks of a 4-aligned row base — the output-head geometry). When the
 * address is 4-aligned, ONE LDG.32 replaces the u16 pair (half the load
 * instructions); the branch is warp-uniform (the address is). */
__device__ __forceinline__ unsigned int load_u32_align(const unsigned char *p) {
    if (((uintptr_t)p & 3u) == 0u) {
        return *(const unsigned int *)p;
    }
    return load_u32_u16(p);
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

/* ---- F32 / BF16: one thread per row, exact sequential dot ---------
 * N2-2 Step 2 perf: weights load as float4 / uint2 (16 B / 8 B aligned:
 * row stride n_in*elt with n_in % 4 == 0 and the cudaMalloc base is
 * 256-aligned) — 4x fewer weight-load instructions, which is what the
 * latency-bound one-thread-per-row chain needs. The f32 ADD sequence is
 * UNCHANGED (strict j order, __fmul_rn/__fadd_rn) -> still bit-exact vs
 * matmul.rs. Activations load as scalars (small; L1/L2-cached; every row
 * reads the same x[j]). Tail (n_in % 4) stays scalar. */
__global__ void k_gemv_f32_exact(const float *w, const float *x, float *y, size_t n_out, size_t n_in) {
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_out) return;
    const float *wr = w + r * n_in;
    float acc = 0.0f;
    size_t j = 0;
    const size_t n4 = n_in & ~(size_t)3;
    for (; j < n4; j += 4) {
        const float4 wv = *(const float4 *)(wr + j);
        acc = __fadd_rn(acc, __fmul_rn(wv.x, x[j]));
        acc = __fadd_rn(acc, __fmul_rn(wv.y, x[j + 1]));
        acc = __fadd_rn(acc, __fmul_rn(wv.z, x[j + 2]));
        acc = __fadd_rn(acc, __fmul_rn(wv.w, x[j + 3]));
    }
    for (; j < n_in; ++j) {
        acc = __fadd_rn(acc, __fmul_rn(wr[j], x[j]));
    }
    y[r] = acc;
}

__global__ void k_gemv_bf16_exact(const unsigned short *w, const float *x, float *y, size_t n_out, size_t n_in) {
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_out) return;
    const unsigned short *wr = w + r * n_in;
    float acc = 0.0f;
    size_t j = 0;
    const size_t n4 = n_in & ~(size_t)3;
    for (; j < n4; j += 4) {
        const uint2 wv = *(const uint2 *)(wr + j); /* 4 bf16 (8 B) */
        acc = __fadd_rn(acc, __fmul_rn(bf16_bits_to_f32((unsigned short)(wv.x & 0xffffu)), x[j]));
        acc = __fadd_rn(acc, __fmul_rn(bf16_bits_to_f32((unsigned short)(wv.x >> 16)), x[j + 1]));
        acc = __fadd_rn(acc, __fmul_rn(bf16_bits_to_f32((unsigned short)(wv.y & 0xffffu)), x[j + 2]));
        acc = __fadd_rn(acc, __fmul_rn(bf16_bits_to_f32((unsigned short)(wv.y >> 16)), x[j + 3]));
    }
    for (; j < n_in; ++j) {
        acc = __fadd_rn(acc, __fmul_rn(bf16_bits_to_f32(wr[j]), x[j]));
    }
    y[r] = acc;
}

/* ---- Q8_0: BIT-EXACT dp4a — warp/row; 1 lane per 32-blk (owner spec) ----
 * Each lane reduces its block's 32 products with 8 __dp4a — int32 addition
 * is associative, so the sumi is BIT-IDENTICAL to matmul.rs:703-706 — then
 * forms the per-block f32 term with matmul.rs:709's exact ops:
 * term = __fmul_rn((float)sumi, __fmul_rn(dw, da)). The fold is the owner's
 * block-boundary spec: lane k's term is pulled with __shfl_sync and folded
 * SEQUENTIALLY in exact block order with __fadd_rn (all lanes execute the
 * chain redundantly — SIMT; lane 0's value is authoritative). Tail
 * iterations fold only the valid terms. fp16 d via __half2float (F16C ==
 * magic converter for all non-NaN patterns; d is finite on every gated
 * path — see file header). */
/* Padded Q8_0 activation block for shared staging (qs 4-aligned). */
struct DevQ8_0ActPadded { unsigned short d; unsigned short pad; signed char qs[32]; }; /* 36 B */

template <int ROWS>
__global__ void __launch_bounds__(ROWS * 32, 6) k_gemv_q8_0_dp4a(const DevQ8_0Block *w, const DevQ8_0Block *act, float *y,
                                 size_t n_out, size_t n_blk) {
    extern __shared__ unsigned char sh_raw[];
    /* Round the (not spec-guaranteed) shared base up to 16 B; the host
     * allocates +16 B of slack. */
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
    if (r >= n_out) return; /* r is warp-uniform: the warp exits as a whole */
    const DevQ8_0Block *wr = w + r * n_blk;

    /* Coalesced warp/row: 8 lanes per 32-element block (4 blocks per
     * warp per iteration). The previous lane-per-block layout made
     * every load touch 32 cache lines for 4 useful bytes (sector
     * misses). Each lane loads a 4-byte qs chunk (coalesced into one
     * cache line per block), dp4a's it, then XOR-shuffles within its
     * 8-lane group (offsets 1, 2, 4 stay inside the group). Int
     * addition is associative, so sumi stays bit-exact. */
    const int sub = lane & 7;      /* 4-byte chunk within the block (8 chunks) */
    const int grp = lane >> 3;     /* block index within the iteration (4 blocks) */
    /* Per-block terms staged in shared (indexed by block); lane 0
     * folds them sequentially in block order — the exact
     * matmul.rs:709 fold. One __syncwarp for the whole row. */
    float *sh_terms = (float *)(sh_raw + pad + n_blk * sizeof(DevQ8_0ActPadded));
    for (size_t b0 = 0; b0 < n_blk; b0 += 4) {
        const size_t b = b0 + (size_t)grp;
        /* All lanes execute the shuffles (mask convergence); invalid
         * blocks contribute a zero partial. */
        int part = 0;
        if (b < n_blk) {
            const unsigned int wv = load_u32_align((const unsigned char *)(wr[b].qs + 4 * sub));
            const unsigned int av = *(const unsigned int *)(sh_act[b].qs + 4 * sub);
            part = __dp4a((int)wv, (int)av, 0);
        }
        part += __shfl_xor_sync(0xffffffffu, part, 1);
        part += __shfl_xor_sync(0xffffffffu, part, 2);
        part += __shfl_xor_sync(0xffffffffu, part, 4);
        if (b < n_blk && sub == 0) {
            sh_terms[(tid >> 5) * n_blk + b] = __fmul_rn((float)part, __fmul_rn(h2f_bits(wr[b].d), h2f_bits(sh_act[b].d)));
        }
    }
    __syncwarp();
    if (lane == 0) {
        float acc = 0.0f;
        for (size_t b = 0; b < n_blk; ++b) {
            acc = __fadd_rn(acc, sh_terms[(tid >> 5) * n_blk + b]);
        }
        y[r] = acc;
    }
}

/* ---- Q6_K: BIT-EXACT dp4a — warp/row; unpack+transpose, then per-group dp4a ----
 * matmul.rs:407-478 target, per block: aux32[l] = Σ_j scale[j]·(q8[16j+l]·
 * aux8[16j+l] + q8[16j+8+l]·aux8[16j+8+l]) (exact i32; the aux16 i16
 * truncation is the identity, |q8·aux8| ≤ 127·32), then sums[l] +=
 * d·(float)aux32[l] per lane, sequential over blocks, final sequential
 * sums[0..8) fold.
 *
 * PHASE 1 (all 32 lanes): lane t unpacks elements 8t..8t+8. Per
 * matmul.rs:426-438 the element's ql byte is (p>>7)*64 + ((p>>5)&1)*32 +
 * (p&31) and the qh byte 128 + (p>>7)*32 + (p&31), nibble half ((p>>5)&2),
 * qh 2-bit field 2·((p>>5)&3) — p0 = 8t is 8-aligned, so the run has
 * CONSTANT decode geometry and reads CONTIGUOUS ql/qh byte runs (2-byte-
 * aligned u32 loads; the 210 B stride flips 4-alignment per block). raw6
 * bytes (0..63) are written TRANSPOSED into lane-major shared rows
 * (sh_vt[l][m] = raw6[8m+l], sh_q8t[l][m] = q8[8m+l], 36 B stride: 4-aligned
 * rows, de-conflicted pair reads).
 *
 * PHASE 2 (lane = 8s + l; l = aux32 index, s = group subset): the group-j
 * pair (16j+l, 16j+8+l) is rows l, slots 2j/2j+1 — one LDS.U16 each — and
 * dp4a(v16, q16) + dp4a(0xE0E00000, q16) computes Σ q·(v-32) EXACTLY
 * (the llama.cpp vecdotq.cuh -32 idiom); × the i8 scale (exact IMAD)
 * accumulates into acc_i. A stride-8 segmented reduce (int add — order-free)
 * assembles aux32[l] on lanes 0..7.
 *
 * FOLD (the parity boundary): EXACTLY matmul.rs:468-477 — d =
 * __fmul_rn(h2f(wb.d), act.d); lane l<8: sums_l = __fadd_rn(sums_l,
 * __fmul_rn(d, (float)aux32[l])) sequential over blocks; final
 * res = Σ sums[0..8) sequential via __shfl_sync + __fadd_rn. No FMA
 * contraction anywhere on the f32 path. */
/* Lane-major transpose row stride (36 B: 4-aligned rows, conflict-free U16). */
#define BN_VT_STRIDE 36

template <int ROWS>
__global__ void __launch_bounds__(ROWS * 32, 6) k_gemv_q6_k_dp4a(const unsigned char *w, const DevQ8KBlock *act, float *y,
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
    if (r >= n_out) return; /* r is warp-uniform: the warp exits as a whole */
    const unsigned char *wr = w + r * n_blk * 210;
    /* lane-major transpose buffers — PER-WARP slots (the 8 warps of a CTA
     * process 8 DIFFERENT rows: a shared single buffer races — caught
     * 2026-12-22 by the n_out>1 bit-exact tests; the n_out=1 crafted
     * probes saw one active warp and missed it). Layout: [raw act][8 warps
     * x (vt+q8t)]. */
    const int warp = tid >> 5;
    unsigned char *sh_vt = sh_raw + pad + n_blk * sizeof(DevQ8KBlock)
                           + (size_t)warp * (2 * 8 * BN_VT_STRIDE);
    unsigned char *sh_q8t = sh_vt + 8 * BN_VT_STRIDE;

    /* phase-1 loop-invariant decode geometry (matmul.rs:426-438) */
    const int j2 = lane >> 4;                  /* (8t)>>7 */
    const int c32 = (lane >> 2) & 3;           /* ((8t)>>5)&3 — constant over the run */
    const int ll0 = (lane & 3) << 3;           /* (8t)&31 */
    const int ql_off = (j2 << 6) + ((c32 & 1) << 5) + ll0;
    const int qh_off = 128 + (j2 << 5) + ll0;
    const unsigned int nib_shift = (unsigned int)((c32 >> 1) << 2); /* 0 or 4 */
    const unsigned int bp = (unsigned int)(c32 << 1);               /* qh 2-bit field */

    const int l = lane & 7;  /* aux32 index (phase 2) */
    const int s = lane >> 3; /* group subset: j = s, s+4, s+8, s+12 */

    float sums_l = 0.0f; /* valid on lanes 0..7 */
    for (size_t blk = 0; blk < n_blk; ++blk) {
        const unsigned char *wb = wr + blk * 210;
        const DevQ8KBlock &ab = sh_act[blk];
        /* ---- phase 1: unpack + transpose this block ---- */
        {
            const unsigned int W0 = load_u32_align(wb + ql_off);
            const unsigned int W1 = load_u32_align(wb + ql_off + 4);
            const unsigned int Q0 = load_u32_align(wb + qh_off);
            const unsigned int Q1 = load_u32_align(wb + qh_off + 4);
            const unsigned int v0 = ((W0 >> nib_shift) & 0x0F0F0F0Fu) |
                                    (((Q0 >> bp) & 0x03030303u) << 4);
            const unsigned int v1 = ((W1 >> nib_shift) & 0x0F0F0F0Fu) |
                                    (((Q1 >> bp) & 0x03030303u) << 4);
            const unsigned int q0 = *(const unsigned int *)(ab.qs + (lane << 3));
            const unsigned int q1 = *(const unsigned int *)(ab.qs + (lane << 3) + 4);
            unsigned char *rv = sh_vt + lane; /* slot `lane` within each row e */
            unsigned char *rq = sh_q8t + lane;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                rv[e * BN_VT_STRIDE] = (unsigned char)(v0 >> (8 * e));
                rq[e * BN_VT_STRIDE] = (unsigned char)(q0 >> (8 * e));
                rv[(e + 4) * BN_VT_STRIDE] = (unsigned char)(v1 >> (8 * e));
                rq[(e + 4) * BN_VT_STRIDE] = (unsigned char)(q1 >> (8 * e));
            }
        }
        __syncwarp();
        /* ---- phase 2: per-group dp4a + exact reduce ---- */
        int acc_i = 0;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int j = s + (g << 2);
            const unsigned int v16 = *(const unsigned short *)(sh_vt + l * BN_VT_STRIDE + 2 * j);
            const unsigned int q16 = *(const unsigned short *)(sh_q8t + l * BN_VT_STRIDE + 2 * j);
            int sp = __dp4a((int)v16, (int)q16, 0);          /* Σ q·v (exact) */
            /* += -32·Σq (exact). The pair occupies q16 BYTES 0,1 (u16 load,
             * zero-extended), so the -32 (0xE0 signed) bytes go at 0,1:
             * 0x0000E0E0 little-endian. (0xE0E00000 would multiply the
             * zero bytes 2,3 — a silent no-op; caught 2026-12-22 by the
             * crafted single-block probes during this pass.) */
            sp = __dp4a((int)0x0000E0E0u, (int)q16, sp);
            const int scale = (int)(signed char)wb[192 + j];
            acc_i += scale * sp; /* exact i32 IMAD (no overflow: ≤ 16 groups × 128×8064) */
        }
        /* stride-8 segmented reduce: lanes l, l+8, l+16, l+24 (exact) */
        acc_i += __shfl_down_sync(0xffffffffu, acc_i, 8);
        acc_i += __shfl_down_sync(0xffffffffu, acc_i, 16);
        /* exact f32 fold (matmul.rs:468-472) */
        const float d = __fmul_rn(h2f_bits(*(const unsigned short *)(wb + 208)), ab.d);
        if (lane < 8) {
            sums_l = __fadd_rn(sums_l, __fmul_rn(d, (float)acc_i));
        }
    }
    /* NOTE (2026-12-22 speed probe): a double-buffered prefetch of the next
     * block's weight words across the __syncwarp was tried and REVERTED —
     * no gain on Q6_K (94.0/78.7 vs 94.8 GB/s clean, co-tenant-contaminated
     * runs) and it left an unexplained Q8_0 gated-shape delta (207 vs 272
     * GB/s with identical Q8_0 source). The per-block LDG->syncwarp->LDS
     * chain is NOT the dominant wall; see the pass report. */
    /* final: sumf = 0; sumf += sums[0..8) SEQUENTIALLY (matmul.rs:474-477) */
    float res = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float v = __shfl_sync(0xffffffffu, sums_l, k);
        res = __fadd_rn(res, v);
    }
    if (lane == 0) y[r] = res;
}

/* ---- Q5_K: BIT-EXACT dp4a — warp/row; unpack+transpose, then per-group quad dp4a ----
 * matmul.rs:318-404 target, per block: aux32[l] = Σ_{j<8} scale[j]·Σ_{m<4}
 * q8[32j+8m+l]·aux8[32j+8m+l] (exact i32; |q8·aux8| ≤ 127·31, the aux16
 * i16 truncation is the identity), sums[l] += d·(float)aux32[l] per lane
 * sequential over blocks; sumi = Σ_{j<16} bsums[j]·mins[j>>1] (exact int,
 * :350-353); lane 0: sumf -= dmin·(float)sumi per block (:397-398); final
 * sequential sums[0..8) fold (:400-403).
 *
 * PHASE 1: identical geometry to Q6_K (lane t unpacks elements 8t..8t+8):
 * per matmul.rs:330-348 the q4 byte is 48 + (p>>6)*32 + (p&31) (nibble half
 * (p>>5)&1) and the hm byte 16 + (p&31) (bit 2·(p>>6) + ((p>>5)&1)) — the
 * 8-element run has constant geometry and contiguous q4/hm byte runs; the
 * 176 B stride keeps 4-alignment (direct u32 loads). aux8 = qs4 + 16·qh-bit
 * (0..31 — NO -32 correction; the min term lives in sumi). Transposed into
 * the same lane-major 36 B-stride rows.
 *
 * PHASE 2 (lane = 8s + l): group j's 32 elements are rounds 4j..4j+4, so a
 * lane's 4 products are ONE LDS.U32 quad + ONE dp4a (4 useful bytes — Q5_K
 * is dp4a-native: 4 elements per group per lane), × the unpacked scale
 * (exact IMAD). Stride-8 reduce assembles aux32[l] on lanes 0..7.
 *
 * FOLD: EXACTLY matmul.rs:391-403 with __fmul_rn/__fadd_rn/__fsub_rn. */
template <int ROWS>
__global__ void __launch_bounds__(ROWS * 32, 6) k_gemv_q5_k_dp4a(const unsigned char *w, const DevQ8KBlock *act, float *y,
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
    if (r >= n_out) return; /* r is warp-uniform: the warp exits as a whole */
    const unsigned char *wr = w + r * n_blk * 176;
    /* PER-WARP transpose slots (see Q6_K: a shared buffer races across the
     * CTA's 8 row-warps). Layout: [raw act][8 warps x (vt+q8t)]. */
    const int warp = tid >> 5;
    unsigned char *sh_vt = sh_raw + pad + n_blk * sizeof(DevQ8KBlock)
                           + (size_t)warp * (2 * 8 * BN_VT_STRIDE);
    unsigned char *sh_q8t = sh_vt + 8 * BN_VT_STRIDE;

    /* phase-1 loop-invariant decode geometry (matmul.rs:330-348) */
    const int _j = lane >> 3;            /* (8t)>>6 — constant over the run */
    const int c = (lane >> 2) & 1;       /* (p>>5)&1 — nibble half */
    const int ll0 = (lane & 3) << 3;     /* (8t)&31 */
    const int q4_off = 48 + (_j << 5) + ll0;
    const int hm_off = 16 + ll0;
    const unsigned int bp = (unsigned int)((_j << 1) + c); /* hm bit 2*_j + c */

    const int l = lane & 7;  /* aux32 index (phase 2) */
    const int s = lane >> 3; /* group subset: j = s, s+4 */

    float sums_l = 0.0f; /* valid on lanes 0..7 */
    float sumf = 0.0f;   /* valid on lane 0 */
    for (size_t blk = 0; blk < n_blk; ++blk) {
        const unsigned char *wb = wr + blk * 176;
        const DevQ8KBlock &ab = sh_act[blk];
        /* ---- phase 1: unpack + transpose this block ---- */
        {
            const unsigned int W0 = *(const unsigned int *)(wb + q4_off);
            const unsigned int W1 = *(const unsigned int *)(wb + q4_off + 4);
            const unsigned int Q0 = *(const unsigned int *)(wb + hm_off);
            const unsigned int Q1 = *(const unsigned int *)(wb + hm_off + 4);
            const unsigned int v0 = ((W0 >> (4 * c)) & 0x0F0F0F0Fu) |
                                    (((Q0 >> bp) & 0x01010101u) << 4);
            const unsigned int v1 = ((W1 >> (4 * c)) & 0x0F0F0F0Fu) |
                                    (((Q1 >> bp) & 0x01010101u) << 4);
            const unsigned int q0 = *(const unsigned int *)(ab.qs + (lane << 3));
            const unsigned int q1 = *(const unsigned int *)(ab.qs + (lane << 3) + 4);
            unsigned char *rv = sh_vt + lane;
            unsigned char *rq = sh_q8t + lane;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                rv[e * BN_VT_STRIDE] = (unsigned char)(v0 >> (8 * e));
                rq[e * BN_VT_STRIDE] = (unsigned char)(q0 >> (8 * e));
                rv[(e + 4) * BN_VT_STRIDE] = (unsigned char)(v1 >> (8 * e));
                rq[(e + 4) * BN_VT_STRIDE] = (unsigned char)(q1 >> (8 * e));
            }
        }
        __syncwarp();
        /* ---- phase 2: per-group quad dp4a + exact reduce ---- */
        int acc_i = 0;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int j = s + (g << 2);
            const unsigned int v32 = *(const unsigned int *)(sh_vt + l * BN_VT_STRIDE + 4 * j);
            const unsigned int q32 = *(const unsigned int *)(sh_q8t + l * BN_VT_STRIDE + 4 * j);
            const int sp = __dp4a((int)v32, (int)q32, 0); /* Σ q·aux8 (exact; aux8 0..31) */
            /* scales are the UNPACKED bytes 0..8 of the 12-byte field
             * (matmul.rs:349 unpack_k_scales — the utmp dance, NOT the raw
             * wb[4..12] bytes) */
            const int scale = (int)unpack_k_scale_byte(wb + 4, j);
            acc_i += scale * sp; /* exact i32 (|sp| <= 4*127*31, scale <= 63) */
        }
        /* stride-8 segmented reduce (exact) */
        acc_i += __shfl_down_sync(0xffffffffu, acc_i, 8);
        acc_i += __shfl_down_sync(0xffffffffu, acc_i, 16);
        /* sumi = sum_{j<16} bsums[j] * mins[j>>1] (exact int; matmul.rs:350-353) */
        int mpart = 0;
        if (lane < 16) {
            const int minsV = (int)unpack_k_scale_byte(wb + 4, 8 + (lane >> 1));
            mpart = (int)ab.bsums[lane] * minsV;
        }
        int sumi = mpart;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sumi += __shfl_down_sync(0xffffffffu, sumi, o);
        /* d / dmin (176 B stride: wb+0 is 4-aligned) */
        const unsigned int dd = *(const unsigned int *)wb;
        const float d = __fmul_rn(h2f_bits((unsigned short)dd), ab.d);
        const float dmin = __fmul_rn(h2f_bits((unsigned short)(dd >> 16)), ab.d);
        if (lane < 8) {
            sums_l = __fadd_rn(sums_l, __fmul_rn(d, (float)acc_i));
        }
        if (lane == 0) {
            /* sumf -= dmin * (sumi as f32) (matmul.rs:398) */
            sumf = __fsub_rn(sumf, __fmul_rn(dmin, (float)sumi));
        }
    }
    /* final: sumf += sums[0..8) SEQUENTIALLY (matmul.rs:400-403) */
    float res = sumf; /* lane 0 */
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float v = __shfl_sync(0xffffffffu, sums_l, k);
        res = __fadd_rn(res, v);
    }
    if (lane == 0) y[r] = res;
}
/* ------------------------------------------------------------------ */
/* Pass 3A: MULTI-VEC EXACT GEMV (m > 1, EXACT pack only).
 * Same per-token math/order as the M=1 kernels above (per-token
 * sequential f32 folds; int32 dp4a partials are associative), but the
 * weight row/block is loaded ONCE and dotted against m tokens.
 * Activations are pre-quantized into a contiguous [m][act_bytes]
 * staging area; outputs are [m][n_out] (token-major). m <= MMAX
 * (host picks the tile from the 48 KiB shared budget). FAST mode
 * falls back to per-token launches in the Rust DenseStream. */

__global__ void k_gemv_f32_multi_exact(const float *w, const float *x, float *y,
                                       size_t n_out, size_t n_in, int m) {
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_out) return;
    const float *wr = w + r * n_in;
    float acc[16];
    for (int t = 0; t < m; ++t) acc[t] = 0.0f;
    size_t j = 0;
    const size_t n4 = n_in & ~(size_t)3;
    for (; j < n4; j += 4) {
        const float4 wv = *(const float4 *)(wr + j);
        for (int t = 0; t < m; ++t) {
            const float *xt = x + (size_t)t * n_in + j;
            acc[t] = __fadd_rn(acc[t], __fmul_rn(wv.x, xt[0]));
            acc[t] = __fadd_rn(acc[t], __fmul_rn(wv.y, xt[1]));
            acc[t] = __fadd_rn(acc[t], __fmul_rn(wv.z, xt[2]));
            acc[t] = __fadd_rn(acc[t], __fmul_rn(wv.w, xt[3]));
        }
    }
    for (; j < n_in; ++j) {
        for (int t = 0; t < m; ++t) {
            acc[t] = __fadd_rn(acc[t], __fmul_rn(wr[j], x[(size_t)t * n_in + j]));
        }
    }
    for (int t = 0; t < m; ++t) y[(size_t)t * n_out + r] = acc[t];
}

__global__ void k_gemv_bf16_multi_exact(const unsigned short *w, const float *x, float *y,
                                        size_t n_out, size_t n_in, int m) {
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_out) return;
    const unsigned short *wr = w + r * n_in;
    float acc[16];
    for (int t = 0; t < m; ++t) acc[t] = 0.0f;
    size_t j = 0;
    const size_t n4 = n_in & ~(size_t)3;
    for (; j < n4; j += 4) {
        const uint2 wv = *(const uint2 *)(wr + j);
        for (int t = 0; t < m; ++t) {
            const float *xt = x + (size_t)t * n_in + j;
            acc[t] = __fadd_rn(acc[t], __fmul_rn(bf16_bits_to_f32((unsigned short)(wv.x & 0xffffu)), xt[0]));
            acc[t] = __fadd_rn(acc[t], __fmul_rn(bf16_bits_to_f32((unsigned short)(wv.x >> 16)), xt[1]));
            acc[t] = __fadd_rn(acc[t], __fmul_rn(bf16_bits_to_f32((unsigned short)(wv.y & 0xffffu)), xt[2]));
            acc[t] = __fadd_rn(acc[t], __fmul_rn(bf16_bits_to_f32((unsigned short)(wv.y >> 16)), xt[3]));
        }
    }
    for (; j < n_in; ++j) {
        for (int t = 0; t < m; ++t) {
            acc[t] = __fadd_rn(acc[t], __fmul_rn(bf16_bits_to_f32(wr[j]), x[(size_t)t * n_in + j]));
        }
    }
    for (int t = 0; t < m; ++t) y[(size_t)t * n_out + r] = acc[t];
}

template <int ROWS, int MMAX>
__global__ void __launch_bounds__(ROWS * 32, 6) k_gemv_q8_0_multi_dp4a(
    const DevQ8_0Block *w, const DevQ8_0Block *act, float *y,
    size_t n_out, size_t n_blk, int m) {
    extern __shared__ unsigned char sh_raw[];
    const unsigned int pad = (16u - ((unsigned int)(uintptr_t)sh_raw & 15u)) & 15u;
    DevQ8_0ActPadded *sh_act = (DevQ8_0ActPadded *)(sh_raw + pad);
    const int tid = threadIdx.x, nthreads = blockDim.x;
    for (size_t idx = (size_t)tid; idx < (size_t)m * n_blk; idx += (size_t)nthreads) {
        const size_t t = idx / n_blk, b = idx % n_blk;
        DevQ8_0ActPadded p;
        p.d = act[t * n_blk + b].d;
        p.pad = 0;
        #pragma unroll
        for (int k = 0; k < 32; ++k) p.qs[k] = act[t * n_blk + b].qs[k];
        sh_act[idx] = p;
    }
    __syncthreads();
    const int lane = tid & 31;
    const size_t r = (size_t)blockIdx.x * ROWS + (tid >> 5);
    if (r >= n_out) return;
    const DevQ8_0Block *wr = w + r * n_blk;
    const int sub = lane & 7;
    const int grp = lane >> 3;
    float *sh_terms = (float *)(sh_raw + pad + (size_t)MMAX * n_blk * sizeof(DevQ8_0ActPadded));
    for (size_t b0 = 0; b0 < n_blk; b0 += 4) {
        const size_t b = b0 + (size_t)grp;
        if (b < n_blk) {
            const unsigned int wv = load_u32_align((const unsigned char *)(wr[b].qs + 4 * sub));
            for (int t = 0; t < m; ++t) {
                const unsigned int av = *(const unsigned int *)(sh_act[t * n_blk + b].qs + 4 * sub);
                int part = __dp4a((int)wv, (int)av, 0);
                part += __shfl_xor_sync(0xffffffffu, part, 1);
                part += __shfl_xor_sync(0xffffffffu, part, 2);
                part += __shfl_xor_sync(0xffffffffu, part, 4);
                if (sub == 0) {
                    sh_terms[((size_t)t * ROWS + (tid >> 5)) * n_blk + b] =
                        __fmul_rn((float)part, __fmul_rn(h2f_bits(wr[b].d), h2f_bits(sh_act[t * n_blk + b].d)));
                }
            }
        }
    }
    __syncwarp();
    if (lane == 0) {
        for (int t = 0; t < m; ++t) {
            float acc = 0.0f;
            for (size_t b = 0; b < n_blk; ++b) {
                acc = __fadd_rn(acc, sh_terms[((size_t)t * ROWS + (tid >> 5)) * n_blk + b]);
            }
            y[(size_t)t * n_out + r] = acc;
        }
    }
}

template <int ROWS, int MMAX>
__global__ void __launch_bounds__(ROWS * 32, 6) k_gemv_q6_k_multi_dp4a(
    const unsigned char *w, const DevQ8KBlock *act, float *y,
    size_t n_out, size_t n_blk, int m) {
    extern __shared__ unsigned char sh_raw[];
    const unsigned int pad = (16u - ((unsigned int)(uintptr_t)sh_raw & 15u)) & 15u;
    DevQ8KBlock *sh_act = (DevQ8KBlock *)(sh_raw + pad);
    const int tid = threadIdx.x, nthreads = blockDim.x;
    {
        const unsigned int *gsrc = (const unsigned int *)act;
        unsigned int *s = (unsigned int *)(sh_raw + pad);
        const size_t n_u32 = (size_t)m * n_blk * (sizeof(DevQ8KBlock) / 4);
        for (size_t i = (size_t)tid; i < n_u32; i += (size_t)nthreads) s[i] = gsrc[i];
    }
    __syncthreads();
    const int lane = tid & 31;
    const size_t r = (size_t)blockIdx.x * ROWS + (tid >> 5);
    if (r >= n_out) return;
    const unsigned char *wr = w + r * n_blk * 210;
    const int warp = tid >> 5;
    unsigned char *sh_vt = sh_raw + pad + (size_t)MMAX * n_blk * sizeof(DevQ8KBlock)
                           + (size_t)warp * (2 * 8 * BN_VT_STRIDE);
    unsigned char *sh_q8t = sh_vt + 8 * BN_VT_STRIDE;
    const int j2 = lane >> 4;
    const int c32 = (lane >> 2) & 3;
    const int ll0 = (lane & 3) << 3;
    const int ql_off = (j2 << 6) + ((c32 & 1) << 5) + ll0;
    const int qh_off = 128 + (j2 << 5) + ll0;
    const unsigned int nib_shift = (unsigned int)((c32 >> 1) << 2);
    const unsigned int bp = (unsigned int)(c32 << 1);
    const int l = lane & 7;
    const int s = lane >> 3;
    float sums_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (size_t blk = 0; blk < n_blk; ++blk) {
        const unsigned char *wb = wr + blk * 210;
        /* phase 1: weight unpack -> sh_vt (token-independent, once) */
        {
            const unsigned int W0 = load_u32_align(wb + ql_off);
            const unsigned int W1 = load_u32_align(wb + ql_off + 4);
            const unsigned int Q0 = load_u32_align(wb + qh_off);
            const unsigned int Q1 = load_u32_align(wb + qh_off + 4);
            const unsigned int v0 = ((W0 >> nib_shift) & 0x0F0F0F0Fu) |
                                    (((Q0 >> bp) & 0x03030303u) << 4);
            const unsigned int v1 = ((W1 >> nib_shift) & 0x0F0F0F0Fu) |
                                    (((Q1 >> bp) & 0x03030303u) << 4);
            unsigned char *rv = sh_vt + lane;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                rv[e * BN_VT_STRIDE] = (unsigned char)(v0 >> (8 * e));
                rv[(e + 4) * BN_VT_STRIDE] = (unsigned char)(v1 >> (8 * e));
            }
        }
        __syncwarp();
        for (int t = 0; t < m; ++t) {
            const DevQ8KBlock &ab = sh_act[t * n_blk + blk];
            /* per-token act transpose -> sh_q8t */
            {
                const unsigned int q0 = *(const unsigned int *)(ab.qs + (lane << 3));
                const unsigned int q1 = *(const unsigned int *)(ab.qs + (lane << 3) + 4);
                unsigned char *rq = sh_q8t + lane;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    rq[e * BN_VT_STRIDE] = (unsigned char)(q0 >> (8 * e));
                    rq[(e + 4) * BN_VT_STRIDE] = (unsigned char)(q1 >> (8 * e));
                }
            }
            __syncwarp();
            int acc_i = 0;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int j = s + (g << 2);
                const unsigned int v16 = *(const unsigned short *)(sh_vt + l * BN_VT_STRIDE + 2 * j);
                const unsigned int q16 = *(const unsigned short *)(sh_q8t + l * BN_VT_STRIDE + 2 * j);
                int sp = __dp4a((int)v16, (int)q16, 0);
                sp = __dp4a((int)0x0000E0E0u, (int)q16, sp);
                const int scale = (int)(signed char)wb[192 + j];
                acc_i += scale * sp;
            }
            acc_i += __shfl_down_sync(0xffffffffu, acc_i, 8);
            acc_i += __shfl_down_sync(0xffffffffu, acc_i, 16);
            const float d = __fmul_rn(h2f_bits(*(const unsigned short *)(wb + 208)), ab.d);
            if (lane < 8) {
                sums_l[t] = __fadd_rn(sums_l[t], __fmul_rn(d, (float)acc_i));
            }
        }
    }
    for (int t = 0; t < m; ++t) {
        float res = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = __shfl_sync(0xffffffffu, sums_l[t], k);
            res = __fadd_rn(res, v);
        }
        if (lane == 0) y[(size_t)t * n_out + r] = res;
    }
}

template <int ROWS, int MMAX>
__global__ void __launch_bounds__(ROWS * 32, 6) k_gemv_q5_k_multi_dp4a(
    const unsigned char *w, const DevQ8KBlock *act, float *y,
    size_t n_out, size_t n_blk, int m) {
    extern __shared__ unsigned char sh_raw[];
    const unsigned int pad = (16u - ((unsigned int)(uintptr_t)sh_raw & 15u)) & 15u;
    DevQ8KBlock *sh_act = (DevQ8KBlock *)(sh_raw + pad);
    const int tid = threadIdx.x, nthreads = blockDim.x;
    {
        const unsigned int *gsrc = (const unsigned int *)act;
        unsigned int *s = (unsigned int *)(sh_raw + pad);
        const size_t n_u32 = (size_t)m * n_blk * (sizeof(DevQ8KBlock) / 4);
        for (size_t i = (size_t)tid; i < n_u32; i += (size_t)nthreads) s[i] = gsrc[i];
    }
    __syncthreads();
    const int lane = tid & 31;
    const size_t r = (size_t)blockIdx.x * ROWS + (tid >> 5);
    if (r >= n_out) return;
    const unsigned char *wr = w + r * n_blk * 176;
    const int warp = tid >> 5;
    unsigned char *sh_vt = sh_raw + pad + (size_t)MMAX * n_blk * sizeof(DevQ8KBlock)
                           + (size_t)warp * (2 * 8 * BN_VT_STRIDE);
    unsigned char *sh_q8t = sh_vt + 8 * BN_VT_STRIDE;
    const int _j = lane >> 3;
    const int c = (lane >> 2) & 1;
    const int ll0 = (lane & 3) << 3;
    const int q4_off = 48 + (_j << 5) + ll0;
    const int hm_off = 16 + ll0;
    const unsigned int bp = (unsigned int)((_j << 1) + c);
    const int l = lane & 7;
    const int s = lane >> 3;
    float sums_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (size_t blk = 0; blk < n_blk; ++blk) {
        const unsigned char *wb = wr + blk * 176;
        {
            const unsigned int W0 = *(const unsigned int *)(wb + q4_off);
            const unsigned int W1 = *(const unsigned int *)(wb + q4_off + 4);
            const unsigned int Q0 = *(const unsigned int *)(wb + hm_off);
            const unsigned int Q1 = *(const unsigned int *)(wb + hm_off + 4);
            const unsigned int v0 = ((W0 >> (4 * c)) & 0x0F0F0F0Fu) |
                                    (((Q0 >> bp) & 0x01010101u) << 4);
            const unsigned int v1 = ((W1 >> (4 * c)) & 0x0F0F0F0Fu) |
                                    (((Q1 >> bp) & 0x01010101u) << 4);
            unsigned char *rv = sh_vt + lane;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                rv[e * BN_VT_STRIDE] = (unsigned char)(v0 >> (8 * e));
                rv[(e + 4) * BN_VT_STRIDE] = (unsigned char)(v1 >> (8 * e));
            }
        }
        __syncwarp();
        for (int t = 0; t < m; ++t) {
            const DevQ8KBlock &ab = sh_act[t * n_blk + blk];
            {
                const unsigned int q0 = *(const unsigned int *)(ab.qs + (lane << 3));
                const unsigned int q1 = *(const unsigned int *)(ab.qs + (lane << 3) + 4);
                unsigned char *rq = sh_q8t + lane;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    rq[e * BN_VT_STRIDE] = (unsigned char)(q0 >> (8 * e));
                    rq[(e + 4) * BN_VT_STRIDE] = (unsigned char)(q1 >> (8 * e));
                }
            }
            __syncwarp();
            int acc_i = 0;
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int j = s + (g << 2);
                const unsigned int v32 = *(const unsigned int *)(sh_vt + l * BN_VT_STRIDE + 4 * j);
                const unsigned int q32 = *(const unsigned int *)(sh_q8t + l * BN_VT_STRIDE + 4 * j);
                const int sp = __dp4a((int)v32, (int)q32, 0);
                const int scale = (int)unpack_k_scale_byte(wb + 4, j);
                acc_i += scale * sp;
            }
            acc_i += __shfl_down_sync(0xffffffffu, acc_i, 8);
            acc_i += __shfl_down_sync(0xffffffffu, acc_i, 16);
            int mpart = 0;
            if (lane < 16) {
                const int minsV = (int)unpack_k_scale_byte(wb + 4, 8 + (lane >> 1));
                mpart = (int)ab.bsums[lane] * minsV;
            }
            int sumi = mpart;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sumi += __shfl_down_sync(0xffffffffu, sumi, o);
            const unsigned int dd = *(const unsigned int *)wb;
            const float d = __fmul_rn(h2f_bits((unsigned short)dd), ab.d);
            const float dmin = __fmul_rn(h2f_bits((unsigned short)(dd >> 16)), ab.d);
            if (lane < 8) {
                sums_l[t] = __fadd_rn(sums_l[t], __fmul_rn(d, (float)acc_i));
            }
            if (lane == 0) {
                sumf[t] = __fsub_rn(sumf[t], __fmul_rn(dmin, (float)sumi));
            }
        }
    }
    for (int t = 0; t < m; ++t) {
        float res = sumf[t];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = __shfl_sync(0xffffffffu, sums_l[t], k);
            res = __fadd_rn(res, v);
        }
        if (lane == 0) y[(size_t)t * n_out + r] = res;
    }
}

/* ------------------------------------------------------------------ */
/* N3-1 Step 2 (G1v2 DEFAULT): FAST dp4a+bsums GEMV kernel pack.       */
/*                                                                     */
/* Reconstruction of the N2-2 Step-1 fast pack (source of the 342 GB/s  */
/* Q6_K output-head measurement; recovered in                           */
/* tools/n2-kernels-cuda/variants/bn_cuda_step1fast_diag.cu). Integer  */
/* paths are the SAME exact-int32 dp4a decompositions as the EXACT pack */
/* (int addition is associative => the per-group/block sums are exact); */
/* the f32 block fold is REORDERED/parallel (per-lane plain-op          */
/* accumulation across blocks + warp tree-reduce; nvcc FMA contraction  */
/* ALLOWED) — that reordering is the bounded perturbation the G1v2       */
/* kernel gate (max_rel <= 1e-5 / cosine >= 0.999999 / zero NaN/Inf vs */
/* matmul.rs; measured ~1e-7) and the chaos-tolerant end-to-end gate    */
/* (ADR-0005) accept. NOT bit-exact: the bit-identical A728EC0B... logit */
/* anchor is the BN_CUDA_MODE_EXACT pack's output only.                */
/*                                                                     */
/* Layout (identical to the reconstruction): ROWS=8 warps/block, 1      */
/* warp/row; Q8_0 1 lane/32-blk; Q6_K 2 lanes per 16-elem scale group   */
/* (paired-sub lane mapping); Q5_K 4 lanes per 32-elem group; the       */
/* 34 B / 210 B strides use 2-byte-aligned uint16-pair u32 loads        */
/* (load_u32_u16), the 176 B Q5_K stride keeps direct u32 loads.        */
/* Activation staging: shared-memory row (same as the EXACT pack).      */
/*                                                                     */
/* N3-1 Step-2 follow-up (owner spec, 2026-12-22): Q8_0/Q6_K/Q5_K      */
/* carry an f64 OUTER per-block fold — every per-block f32 term (the    */
/* inner __dp4a + decode UNCHANGED) accumulates in double; the lane     */
/* total folds f64 -> f32 with explicit rounding (__double2float_rn);   */
/* the cross-lane tree-reduce stays f32 (unchanged fold level). Pure    */
/* DADD accumulation — no FMA contraction possible. F32/BF16 fast       */
/* kernels are UNCHANGED (no block structure to fold).                  */
/* ------------------------------------------------------------------ */

/* ---- F32 / BF16 fast: WARP per row, 4-accumulator parallel
 * re-association (float4 / uint2 weight loads; plain +/* ops — FMA
 * contraction allowed), warp tree-reduce. Reordered vs matmul.rs:728-744's
 * sequential chain — the accepted perturbation source.
 * N3-1 Step-2 perf: the reconstruction's one-thread-per-row form measured
 * only ~110-125 GB/s (n_out=4096/8192 rows cannot fill 30 SMs); the
 * original Step-1 pack's 380/410 GB/s needs one warp per row (the control
 * kernel's thread density). Lane-strided float4/uint2 + tree-reduce.
 * Requires n_in % 4 == 0 for the aligned row base (every production dense
 * geometry qualifies); the tail-safe scalar-row fallback below covers the
 * rest. */
__global__ void k_gemv_f32_fast_warp(const float *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                     size_t n_out, size_t n_in) {
    const int lane = threadIdx.x & 31;
    const size_t r = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= n_out) return;
    const float4 *wr = (const float4 *)(w + r * n_in);
    const float4 *xr = (const float4 *)x;
    const size_t n4 = n_in >> 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (size_t j = lane; j < n4; j += 32) {
        const float4 wv = wr[j];
        const float4 xv = xr[j];
        a0 += wv.x * xv.x;
        a1 += wv.y * xv.y;
        a2 += wv.z * xv.z;
        a3 += wv.w * xv.w;
    }
    float acc = (a0 + a1) + (a2 + a3);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[r] = acc;
}

__global__ void k_gemv_bf16_fast_warp(const unsigned short *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                      size_t n_out, size_t n_in) {
    const int lane = threadIdx.x & 31;
    const size_t r = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= n_out) return;
    /* uint4 (16 B = 8 bf16) per lane step + TWO float4 activation loads
     * (the 8-scalar-x form measured 186 GB/s — LSU-issue-bound; the F32
     * warp kernel's 2xLDG.128 pattern is the proven shape). n_in % 8 == 0
     * keeps the row base 16-B aligned (dispatch-gated). */
    const uint4 *wr = (const uint4 *)(w + r * n_in);
    const float4 *xr = (const float4 *)x;
    const size_t n8 = n_in >> 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (size_t j = lane; j < n8; j += 32) {
        const uint4 wv = wr[j];
        const float4 xa = xr[2 * j];
        const float4 xb = xr[2 * j + 1];
        a0 += bf16_bits_to_f32((unsigned short)(wv.x & 0xffffu)) * xa.x;
        a1 += bf16_bits_to_f32((unsigned short)(wv.x >> 16)) * xa.y;
        a2 += bf16_bits_to_f32((unsigned short)(wv.y & 0xffffu)) * xa.z;
        a3 += bf16_bits_to_f32((unsigned short)(wv.y >> 16)) * xa.w;
        a0 += bf16_bits_to_f32((unsigned short)(wv.z & 0xffffu)) * xb.x;
        a1 += bf16_bits_to_f32((unsigned short)(wv.z >> 16)) * xb.y;
        a2 += bf16_bits_to_f32((unsigned short)(wv.w & 0xffffu)) * xb.z;
        a3 += bf16_bits_to_f32((unsigned short)(wv.w >> 16)) * xb.w;
    }
    float acc = (a0 + a1) + (a2 + a3);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[r] = acc;
}

/* tail-safe fallback (n_in % 4 != 0): one thread per row, 4 accumulators */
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

/* ---- Q8_0 fast: warp/row, 1 lane per 32-blk, 8 __dp4a per block
 * (exact int32 sumi), plain-op f32 block term, per-lane accumulation +
 * warp tree-reduce (reordered fold). Lanes past n_blk contribute 0.
 * N3-1 Step-2 perf: the per-block work is a helper so the main loop runs
 * TWO independent blocks per iteration (2x unroll: the u16-pair weight
 * loads' latency hides behind the second block's dp4a chain). */
__device__ __forceinline__ float q80_block_term(const DevQ8_0Block *wblk,
                                                const DevQ8_0ActPadded &abl) {
    int sumi = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        /* 34 B stride: qs loads are 2-byte-aligned; alignment-aware (odd
         * blocks take the single-LDG.32 path) */
        const unsigned int wv = load_u32_align((const unsigned char *)(wblk->qs + 4 * k));
        const unsigned int av = *(const unsigned int *)(abl.qs + 4 * k);
        sumi = __dp4a((int)wv, (int)av, sumi);
    }
    const float dw = h2f_bits(wblk->d);
    const float da = h2f_bits(abl.d);
    return (float)sumi * (dw * da); /* plain ops — fast pack */
}

template <int ROWS>
__global__ void __launch_bounds__(ROWS * 32, 6) k_gemv_q8_0_fast(const DevQ8_0Block *__restrict__ w, const DevQ8_0Block *__restrict__ act, float *__restrict__ y,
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
    if (r >= n_out) return; /* r is warp-uniform: the warp exits as a whole */
    const DevQ8_0Block *wr = w + r * n_blk;

    /* N3-1 Step-2 follow-up (owner spec): the OUTER per-block f32 term is
     * accumulated in f64 — the inner __dp4a loop + the per-block decode
     * (q80_block_term) are UNCHANGED. The lane total folds f64 -> f32 with
     * explicit rounding (__double2float_rn); the cross-lane tree-reduce stays
     * f32 (the unchanged fold level). No FMA contraction is possible here:
     * the double accumulation is a pure DADD (no double multiply to fuse). */
    double acc = 0.0;
    size_t b = lane;
    for (; b + 32 < n_blk; b += 64) {
        acc += (double)q80_block_term(&wr[b], sh_act[b]);
        acc += (double)q80_block_term(&wr[b + 32], sh_act[b + 32]);
    }
    if (b < n_blk) acc += (double)q80_block_term(&wr[b], sh_act[b]);
    float accf = __double2float_rn(acc);
    /* warp tree-reduce (reordered fold, f32 — unchanged) */
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) accf += __shfl_down_sync(0xffffffffu, accf, o);
    if (lane == 0) y[r] = accf;
}

/* ---- Q6_K fast: warp/row, 2 lanes per 16-elem scale group.
 * Lane t owns scale group j = t&15, half h = t>>4 (elements
 * p0 = 16j+8h .. p0+8). Per matmul.rs:426-438 the element's ql byte is
 * (p>>7)*64 + ((p>>5)&1)*32 + (p&31) and the qh byte 128 + (p>>7)*32 +
 * (p&31), nibble half / 2-bit field selected by c = (p>>5)&3 — p0 is
 * 8-aligned, so a lane's 8 elements read CONTIGUOUS ql/qh byte runs with
 * constant c (2-byte-aligned u32 loads; the 210 B stride flips 4-alignment
 * per block). raw6 bytes (0..63) via nibble/2-bit extract; the dot is
 * dp4a(raw6, q8) + dp4a(0xE0E0E0E0, q8) (the llama.cpp vecdotq.cuh
 * "vil|vih + -32 second dp4a" idiom: sum q*(v-32), exact int32), times the
 * group's i8 scale (exact i32). The f32 fold is REORDERED: per-lane
 * plain-op accumulation across blocks + warp tree-reduce (vs matmul.rs's
 * per-lane sequential sums[8] + final sequential fold). */
template <int ROWS>
__global__ void __launch_bounds__(ROWS * 32, 6) k_gemv_q6_k_fast(const unsigned char *__restrict__ w, const DevQ8KBlock *__restrict__ act, float *__restrict__ y,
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
    if (r >= n_out) return; /* r is warp-uniform: the warp exits as a whole */
    const unsigned char *wr = w + r * n_blk * 210;

    const int j = lane & 15; /* scale group (elements 16j..16j+16) */
    const int h = lane >> 4; /* half: elements 16j+8h .. 16j+8h+8 */
    const int p0 = (j << 4) + (h << 3);
    /* loop-invariant decode geometry (matmul.rs:426-438): */
    const int j2 = p0 >> 7;              /* 0..1 */
    const int c = (p0 >> 5) & 3;         /* constant over the 8-element run */
    const int ql_off = (j2 << 6) + ((c & 1) << 5) + (p0 & 31);
    const int qh_off = 128 + (j2 << 5) + (p0 & 31);
    const unsigned int nib_shift = (unsigned int)((c >> 1) << 2); /* 0 or 4: high nibble */
    const unsigned int bp = (unsigned int)(2 * c);                /* qh 2-bit field */

    /* N3-1 Step-2 follow-up (owner spec): f64 OUTER per-block fold — the
     * per-block f32 terms (plain-op decode, REORDERED) are accumulated in
     * double; the lane total folds f64 -> f32 with explicit rounding
     * (__double2float_rn); the cross-lane tree-reduce stays f32. Pure DADD
     * accumulation — no FMA contraction possible. */
    double acc = 0.0;
    size_t blk = 0;
    /* N3-1 Step-2 perf: TWO independent blocks per iteration (2x unroll —
     * the 2-byte-aligned u16-pair weight loads' latency hides behind the
     * second block's decode + dp4a chain). */
    for (; blk + 1 < n_blk; blk += 2) {
        const unsigned char *wbA = wr + blk * 210;
        const unsigned char *wbB = wbA + 210;
        const DevQ8KBlock &abA = sh_act[blk];
        const DevQ8KBlock &abB = sh_act[blk + 1];
        /* 8 contiguous ql bytes (same nibble half) + 8 contiguous qh bytes
         * (same 2-bit field) -> raw6 bytes v0..v7 (0..63), per block.
         * Alignment-aware u32 loads (210 B stride: alternate blocks are
         * 4-aligned -> single LDG.32). */
        const unsigned int W0A = load_u32_align(wbA + ql_off);
        const unsigned int W1A = load_u32_align(wbA + ql_off + 4);
        const unsigned int G0A = load_u32_align(wbA + qh_off);
        const unsigned int G1A = load_u32_align(wbA + qh_off + 4);
        const unsigned int W0B = load_u32_align(wbB + ql_off);
        const unsigned int W1B = load_u32_align(wbB + ql_off + 4);
        const unsigned int G0B = load_u32_align(wbB + qh_off);
        const unsigned int G1B = load_u32_align(wbB + qh_off + 4);
        const unsigned int v0A = ((W0A >> nib_shift) & 0x0F0F0F0Fu) | ((G0A >> bp) & 0x03030303u) << 4;
        const unsigned int v1A = ((W1A >> nib_shift) & 0x0F0F0F0Fu) | ((G1A >> bp) & 0x03030303u) << 4;
        const unsigned int v0B = ((W0B >> nib_shift) & 0x0F0F0F0Fu) | ((G0B >> bp) & 0x03030303u) << 4;
        const unsigned int v1B = ((W1B >> nib_shift) & 0x0F0F0F0Fu) | ((G1B >> bp) & 0x03030303u) << 4;
        const unsigned int q0A = *(const unsigned int *)(abA.qs + p0);
        const unsigned int q1A = *(const unsigned int *)(abA.qs + p0 + 4);
        const unsigned int q0B = *(const unsigned int *)(abB.qs + p0);
        const unsigned int q1B = *(const unsigned int *)(abB.qs + p0 + 4);
        /* sum q*(v-32) over the 8 elements: main dp4a + 0xE0E0E0E0 (-32) dp4a */
        int sA = __dp4a((int)v0A, (int)q0A, 0);
        sA = __dp4a((int)0xE0E0E0E0u, (int)q0A, sA);
        sA = __dp4a((int)v1A, (int)q1A, sA);
        sA = __dp4a((int)0xE0E0E0E0u, (int)q1A, sA);
        int sB = __dp4a((int)v0B, (int)q0B, 0);
        sB = __dp4a((int)0xE0E0E0E0u, (int)q0B, sB);
        sB = __dp4a((int)v1B, (int)q1B, sB);
        sB = __dp4a((int)0xE0E0E0E0u, (int)q1B, sB);
        const int scA = (int)(signed char)wbA[192 + j];
        const int scB = (int)(signed char)wbB[192 + j];
        const float dA = h2f_bits(*(const unsigned short *)(wbA + 208)) * abA.d;
        const float dB = h2f_bits(*(const unsigned short *)(wbB + 208)) * abB.d;
        acc += (double)(dA * (float)(scA * sA)); /* plain per-block term — REORDERED */
        acc += (double)(dB * (float)(scB * sB));
    }
    if (blk < n_blk) {
        const unsigned char *wb = wr + blk * 210;
        const DevQ8KBlock &ab = sh_act[blk];
        const unsigned int W0 = load_u32_align(wb + ql_off);
        const unsigned int W1 = load_u32_align(wb + ql_off + 4);
        const unsigned int G0 = load_u32_align(wb + qh_off);
        const unsigned int G1 = load_u32_align(wb + qh_off + 4);
        const unsigned int v0 = ((W0 >> nib_shift) & 0x0F0F0F0Fu) | ((G0 >> bp) & 0x03030303u) << 4;
        const unsigned int v1 = ((W1 >> nib_shift) & 0x0F0F0F0Fu) | ((G1 >> bp) & 0x03030303u) << 4;
        const unsigned int q0 = *(const unsigned int *)(ab.qs + p0);
        const unsigned int q1 = *(const unsigned int *)(ab.qs + p0 + 4);
        int s = __dp4a((int)v0, (int)q0, 0);
        s = __dp4a((int)0xE0E0E0E0u, (int)q0, s);
        s = __dp4a((int)v1, (int)q1, s);
        s = __dp4a((int)0xE0E0E0E0u, (int)q1, s);
        const int scale = (int)(signed char)wb[192 + j];
        const float d = h2f_bits(*(const unsigned short *)(wb + 208)) * ab.d;
        acc += (double)(d * (float)(scale * s));
    }
    float accf = __double2float_rn(acc); /* outer fold f64 -> f32, explicit rounding */
    /* warp tree-reduce (reordered, f32 — unchanged) */
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) accf += __shfl_down_sync(0xffffffffu, accf, o);
    if (lane == 0) y[r] = accf;
}

/* ---- Q5_K fast: warp/row, 4 lanes per 32-elem group.
 * Lane t owns group j = t&7 (elements 32j..32j+32), quarter qq = t>>3
 * (elements p0 = 32j+8qq .. +8). Per matmul.rs:330-348 the element's q4
 * byte is 48 + (p>>6)*32 + (p&31), the hm byte 16 + (p&31), nibble half
 * (p>>5)&1, hm bit (p>>6)*2 + ((p>>5)&1) — p0 8-aligned => a lane's 8
 * elements read CONTIGUOUS q4/hm byte runs with constant _j/c (the 176 B
 * stride keeps 4-alignment: direct u32 loads). aux8 = qs4 + 16*qh-bit
 * (0..31, NO -32 correction — the min term lives in sumi) via two dp4a
 * (exact int32); scale from the unpacked 12-byte field (exact i32).
 * sumi = sum_{j<16} bsums[j]*mins[j>>1] runs lane-parallel (lane j<16
 * takes term j) with a REORDERED f32 fold (per-lane plain accumulation +
 * tree) — vs matmul.rs's sequential sumi/sumf. */
/* One block's two lane terms (main d*contrib; the lane<16 sumi/min term).
 * N3-1 Step-2 perf: extracted so the main loop runs TWO independent blocks
 * per iteration; the 12-byte scale/mins field is UNIFORM across the warp
 * (same wb+4) — 3 aligned u32 loads + the utmp unpack once per block
 * (L1 broadcast), then shift-only byte extracts. Bytes: 0..3=v0, 4..7=v1,
 * 8..11=ua, 12..15=u3. (The reconstruction's per-byte
 * unpack_k_scale_byte x2 cost 24 scalar LDG.U8 per lane per block.) */
__device__ __forceinline__ void q5k_block_terms(const unsigned char *wb, const DevQ8KBlock &ab,
                                                int q4_off, int hm_off, int c, int j, int p0,
                                                int lane, float &t_main, float &t_min) {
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
    const unsigned int su0 = *(const unsigned int *)(wb + 4);
    const unsigned int su1 = *(const unsigned int *)(wb + 8);
    const unsigned int su2 = *(const unsigned int *)(wb + 12);
    const unsigned int KMASK1 = 0x3f3f3f3fu, KMASK2 = 0x0f0f0f0fu, KMASK3 = 0x03030303u;
    const unsigned int w_v0 = su0 & KMASK1;
    const unsigned int w_v1 = (su2 & KMASK2) | (((su0 >> 6) & KMASK3) << 4);
    const unsigned int w_ua = su1 & KMASK1;
    const unsigned int w_u3 = ((su2 >> 4) & KMASK2) | (((su1 >> 6) & KMASK3) << 4);
    /* scale byte j (0..7): v0 for j<4, v1 for j>=4 */
    const int scale = (j < 4) ? (int)((w_v0 >> (8 * j)) & 0xffu)
                              : (int)((w_v1 >> (8 * (j - 4))) & 0xffu);
    const int contrib = scale * s; /* exact i32 (|s| <= 8*127*31, scale <= 63) */
    const unsigned int dd = *(const unsigned int *)wb;
    const float d = h2f_bits((unsigned short)dd) * ab.d; /* plain */
    t_main = d * (float)contrib;
    /* sumi term (matmul.rs:350-353, 397-398), lane-parallel; mins byte
     * 8+(lane>>1) (8..15): ua for idx<12, u3 for idx>=12 */
    if (lane < 16) {
        const int midx = 8 + (lane >> 1);
        const unsigned int mword = (midx < 12) ? w_ua : w_u3;
        const int minsV = (int)((mword >> (8 * (midx & 3))) & 0xffu);
        const int part = (int)ab.bsums[lane] * minsV;
        const float dmin = h2f_bits((unsigned short)(dd >> 16)) * ab.d;
        t_min = dmin * (float)part; /* plain */
    } else {
        t_min = 0.0f;
    }
}

template <int ROWS>
__global__ void k_gemv_q5_k_fast(const unsigned char *__restrict__ w, const DevQ8KBlock *__restrict__ act, float *__restrict__ y,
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
    if (r >= n_out) return; /* r is warp-uniform: the warp exits as a whole */
    const unsigned char *wr = w + r * n_blk * 176;

    const int j = lane & 7;   /* group (elements 32j..32j+32) */
    const int qq = lane >> 3; /* quarter: elements 32j+8qq .. +8 */
    const int p0 = (j << 5) + (qq << 3);
    /* loop-invariant decode geometry (matmul.rs:330-348): */
    const int _j = j >> 1;      /* p>>6, constant over the run */
    const int c = j & 1;        /* nibble half (p>>5)&1 */
    const int q4_off = 48 + (_j << 5) + (qq << 3);
    const int hm_off = 16 + (qq << 3);

    /* N3-1 Step-2 follow-up (owner spec): f64 OUTER per-block fold — the
     * per-block f32 terms (q5k_block_terms, UNCHANGED) accumulate in double;
     * the lane total (main - min) folds f64 -> f32 with explicit rounding
     * (__double2float_rn); the cross-lane tree-reduce stays f32. Pure DADD
     * accumulation — no FMA contraction possible. */
    double acc = 0.0;  /* main term */
    double accm = 0.0; /* sumi/min term (lane j<16 only) */
    size_t blk = 0;
    for (; blk + 1 < n_blk; blk += 2) {
        float mA, nA, mB, nB;
        q5k_block_terms(wr + blk * 176, sh_act[blk], q4_off, hm_off, c, j, p0, lane, mA, nA);
        q5k_block_terms(wr + (blk + 1) * 176, sh_act[blk + 1], q4_off, hm_off, c, j, p0, lane, mB, nB);
        acc += (double)mA;
        acc += (double)mB;
        accm += (double)nA;
        accm += (double)nB;
    }
    if (blk < n_blk) {
        float mA, nA;
        q5k_block_terms(wr + blk * 176, sh_act[blk], q4_off, hm_off, c, j, p0, lane, mA, nA);
        acc += (double)mA;
        accm += (double)nA;
    }
    float tot = __double2float_rn(acc - accm); /* outer fold f64 -> f32, explicit rounding */
    /* warp tree-reduce (reordered, f32 — unchanged) */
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
/* host: device-pointer GEMV (bench + engine use this)                 */
/*                                                                     */
/* mode: BN_CUDA_MODE_FAST (default, G1v2 reorder-tolerant dp4a+bsums) */
/*   or BN_CUDA_MODE_EXACT (the --bit-exact debug/bisection pack,       */
/*   ADR-0005 §3). Both packs share the activation pre-pass.           */
/* ------------------------------------------------------------------ */
static int gemv_dev_impl(int fmt, const void *dev_w, const void *dev_act, void *dev_y,
                         size_t n_out, size_t n_in, int mode, cudaStream_t s) {
    const int ROWS = 8;      /* quant-GEMV: warps per block (1 warp/row) */
    size_t n_blk;
    switch (fmt) {
        case BN_CUDA_FMT_F32: {
            if (mode == BN_CUDA_MODE_EXACT) {
                /* exact: one thread per row, sequential __fadd_rn(__fmul_rn) */
                unsigned grid = (unsigned)((n_out + 127) / 128);
                k_gemv_f32_exact<<<grid, 128, 0, s>>>((const float *)dev_w, (const float *)dev_act, (float *)dev_y, n_out, n_in);
            } else if (n_in % 4 == 0) {
                /* fast: warp/row, lane-strided float4 (aligned row base) */
                unsigned grid = (unsigned)((n_out + ROWS - 1) / ROWS);
                k_gemv_f32_fast_warp<<<grid, ROWS * 32, 0, s>>>((const float *)dev_w, (const float *)dev_act, (float *)dev_y, n_out, n_in);
            } else {
                unsigned grid = (unsigned)((n_out + 127) / 128);
                k_gemv_f32_fast<<<grid, 128, 0, s>>>((const float *)dev_w, (const float *)dev_act, (float *)dev_y, n_out, n_in);
            }
            break;
        }
        case BN_CUDA_FMT_BF16: {
            if (mode == BN_CUDA_MODE_EXACT) {
                unsigned grid = (unsigned)((n_out + 127) / 128);
                k_gemv_bf16_exact<<<grid, 128, 0, s>>>((const unsigned short *)dev_w, (const float *)dev_act, (float *)dev_y, n_out, n_in);
            } else if (n_in % 8 == 0) {
                unsigned grid = (unsigned)((n_out + ROWS - 1) / ROWS);
                k_gemv_bf16_fast_warp<<<grid, ROWS * 32, 0, s>>>((const unsigned short *)dev_w, (const float *)dev_act, (float *)dev_y, n_out, n_in);
            } else if (n_in % 4 == 0) {
                unsigned grid = (unsigned)((n_out + 127) / 128);
                k_gemv_bf16_fast<<<grid, 128, 0, s>>>((const unsigned short *)dev_w, (const float *)dev_act, (float *)dev_y, n_out, n_in);
            } else {
                /* n_in % 4 != 0: no aligned vector row base — the exact
                 * kernel's scalar-tail structure handles any n_in (correct,
                 * if slower); never silently skip the launch. */
                unsigned grid = (unsigned)((n_out + 127) / 128);
                k_gemv_bf16_exact<<<grid, 128, 0, s>>>((const unsigned short *)dev_w, (const float *)dev_act, (float *)dev_y, n_out, n_in);
            }
            break;
        }
        case BN_CUDA_FMT_Q8_0: {
            n_blk = n_in / 32;
            /* + ROWS*n_blk floats: per-warp per-block term staging. */
            size_t shmem = n_blk * sizeof(DevQ8_0ActPadded) + (size_t)ROWS * n_blk * sizeof(float) + 16;
            if (shmem > 48u * 1024u) { set_err("gemv_dev: n_in too large for shared act staging (48 KiB)"); return -1; }
            unsigned grid = (unsigned)((n_out + ROWS - 1) / ROWS);
            if (mode == BN_CUDA_MODE_EXACT) {
                /* bit-exact dp4a: 1 lane/32-blk, lane-0 sequential shfl fold */
                k_gemv_q8_0_dp4a<ROWS><<<grid, ROWS * 32, shmem, s>>>((const DevQ8_0Block *)dev_w, (const DevQ8_0Block *)dev_act, (float *)dev_y, n_out, n_blk);
            } else {
                /* fast: 1 lane/32-blk dp4a + tree fold */
                k_gemv_q8_0_fast<ROWS><<<grid, ROWS * 32, shmem, s>>>((const DevQ8_0Block *)dev_w, (const DevQ8_0Block *)dev_act, (float *)dev_y, n_out, n_blk);
            }
            break;
        }
        case BN_CUDA_FMT_Q5_K: {
            n_blk = n_in / 256;
            unsigned grid = (unsigned)((n_out + ROWS - 1) / ROWS);
            if (mode == BN_CUDA_MODE_EXACT) {
                /* raw act staging + PER-WARP transpose rows (8 warps x 2 x 8 x 36 B) */
                size_t shmem = n_blk * sizeof(DevQ8KBlock) + (size_t)ROWS * 2 * 8 * BN_VT_STRIDE + 16;
                if (shmem > 48u * 1024u) { set_err("gemv_dev: n_in too large for shared act staging (48 KiB)"); return -1; }
                k_gemv_q5_k_dp4a<ROWS><<<grid, ROWS * 32, shmem, s>>>((const unsigned char *)dev_w, (const DevQ8KBlock *)dev_act, (float *)dev_y, n_out, n_blk);
            } else {
                size_t shmem = n_blk * sizeof(DevQ8KBlock) + 16;
                if (shmem > 48u * 1024u) { set_err("gemv_dev: n_in too large for shared act staging (48 KiB)"); return -1; }
                k_gemv_q5_k_fast<ROWS><<<grid, ROWS * 32, shmem, s>>>((const unsigned char *)dev_w, (const DevQ8KBlock *)dev_act, (float *)dev_y, n_out, n_blk);
            }
            break;
        }
        case BN_CUDA_FMT_Q6_K: {
            n_blk = n_in / 256;
            unsigned grid = (unsigned)((n_out + ROWS - 1) / ROWS);
            if (mode == BN_CUDA_MODE_EXACT) {
                size_t shmem = n_blk * sizeof(DevQ8KBlock) + (size_t)ROWS * 2 * 8 * BN_VT_STRIDE + 16;
                if (shmem > 48u * 1024u) { set_err("gemv_dev: n_in too large for shared act staging (48 KiB)"); return -1; }
                k_gemv_q6_k_dp4a<ROWS><<<grid, ROWS * 32, shmem, s>>>((const unsigned char *)dev_w, (const DevQ8KBlock *)dev_act, (float *)dev_y, n_out, n_blk);
            } else {
                size_t shmem = n_blk * sizeof(DevQ8KBlock) + 16;
                if (shmem > 48u * 1024u) { set_err("gemv_dev: n_in too large for shared act staging (48 KiB)"); return -1; }
                k_gemv_q6_k_fast<ROWS><<<grid, ROWS * 32, shmem, s>>>((const unsigned char *)dev_w, (const DevQ8KBlock *)dev_act, (float *)dev_y, n_out, n_blk);
            }
            break;
        }
        default: set_err("gemv_dev: bad fmt"); return -1;
    }
    CUDA_CHECK(cudaGetLastError());
    return 0;
}

static int gemv_multi_dev_impl(int fmt, const void *dev_w, const void *dev_act, void *dev_y,
                               size_t n_out, size_t n_in, int m, int mode, cudaStream_t s) {
    if (mode != BN_CUDA_MODE_EXACT) { set_err("gemv_multi_dev: EXACT only"); return -1; }
    if (m < 1 || m > 16) { set_err("gemv_multi_dev: m out of range"); return -1; }
    const int ROWS = 8;
    size_t n_blk;
    switch (fmt) {
        case BN_CUDA_FMT_F32: {
            unsigned grid = (unsigned)((n_out + 127) / 128);
            k_gemv_f32_multi_exact<<<grid, 128, 0, s>>>((const float *)dev_w, (const float *)dev_act, (float *)dev_y, n_out, n_in, m);
            break;
        }
        case BN_CUDA_FMT_BF16: {
            unsigned grid = (unsigned)((n_out + 127) / 128);
            k_gemv_bf16_multi_exact<<<grid, 128, 0, s>>>((const unsigned short *)dev_w, (const float *)dev_act, (float *)dev_y, n_out, n_in, m);
            break;
        }
        case BN_CUDA_FMT_Q8_0: {
            n_blk = n_in / 32;
            size_t tile = (m <= 2) ? 2 : 4;
            size_t shmem = (size_t)tile * n_blk * sizeof(DevQ8_0ActPadded)
                           + (size_t)tile * ROWS * n_blk * sizeof(float) + 16;
            if (shmem > 48u * 1024u) { set_err("gemv_multi_dev: Q8_0 shared budget"); return -1; }
            unsigned grid = (unsigned)((n_out + ROWS - 1) / ROWS);
            if (m <= 2) {
                k_gemv_q8_0_multi_dp4a<ROWS, 2><<<grid, ROWS * 32, shmem, s>>>((const DevQ8_0Block *)dev_w, (const DevQ8_0Block *)dev_act, (float *)dev_y, n_out, n_blk, m);
            } else {
                k_gemv_q8_0_multi_dp4a<ROWS, 4><<<grid, ROWS * 32, shmem, s>>>((const DevQ8_0Block *)dev_w, (const DevQ8_0Block *)dev_act, (float *)dev_y, n_out, n_blk, m);
            }
            break;
        }
        case BN_CUDA_FMT_Q6_K:
        case BN_CUDA_FMT_Q5_K: {
            n_blk = n_in / 256;
            size_t tile = (m <= 2) ? 2 : 4;
            size_t shmem = (size_t)tile * n_blk * sizeof(DevQ8KBlock)
                           + (size_t)ROWS * 2 * 8 * BN_VT_STRIDE + 16;
            if (shmem > 48u * 1024u) { set_err("gemv_multi_dev: K shared budget"); return -1; }
            unsigned grid = (unsigned)((n_out + ROWS - 1) / ROWS);
            if (fmt == BN_CUDA_FMT_Q6_K) {
                if (m <= 2) {
                    k_gemv_q6_k_multi_dp4a<ROWS, 2><<<grid, ROWS * 32, shmem, s>>>((const unsigned char *)dev_w, (const DevQ8KBlock *)dev_act, (float *)dev_y, n_out, n_blk, m);
                } else {
                    k_gemv_q6_k_multi_dp4a<ROWS, 4><<<grid, ROWS * 32, shmem, s>>>((const unsigned char *)dev_w, (const DevQ8KBlock *)dev_act, (float *)dev_y, n_out, n_blk, m);
                }
            } else {
                if (m <= 2) {
                    k_gemv_q5_k_multi_dp4a<ROWS, 2><<<grid, ROWS * 32, shmem, s>>>((const unsigned char *)dev_w, (const DevQ8KBlock *)dev_act, (float *)dev_y, n_out, n_blk, m);
                } else {
                    k_gemv_q5_k_multi_dp4a<ROWS, 4><<<grid, ROWS * 32, shmem, s>>>((const unsigned char *)dev_w, (const DevQ8KBlock *)dev_act, (float *)dev_y, n_out, n_blk, m);
                }
            }
            break;
        }
        default: set_err("gemv_multi_dev: bad fmt"); return -1;
    }
    CUDA_CHECK(cudaGetLastError());
    return 0;
}

int bn_cuda_gemv_multi_dev(int fmt, const void *dev_w, const void *dev_act, void *dev_y,
                           size_t n_out, size_t n_in, int m, int mode, bn_cuda_stream stream) {
    if (!dev_w || !dev_act || !dev_y) { set_err("gemv_multi_dev: null ptr"); return -1; }
    if (mode != BN_CUDA_MODE_FAST && mode != BN_CUDA_MODE_EXACT) { set_err("gemv_multi_dev: bad mode"); return -1; }
    return gemv_multi_dev_impl(fmt, dev_w, dev_act, dev_y, n_out, n_in, m, mode, (cudaStream_t)stream);
}

int bn_cuda_gemv_dev(int fmt, const void *dev_w, const void *dev_act, void *dev_y,
                     size_t n_out, size_t n_in, int mode, bn_cuda_stream stream) {
    if (!dev_w || !dev_act || !dev_y) { set_err("gemv_dev: null ptr"); return -1; }
    if (mode != BN_CUDA_MODE_FAST && mode != BN_CUDA_MODE_EXACT) { set_err("gemv_dev: bad mode"); return -1; }
    return gemv_dev_impl(fmt, dev_w, dev_act, dev_y, n_out, n_in, mode, (cudaStream_t)stream);
}

/* ------------------------------------------------------------------ */
/* host convenience: device weights + host x/y                         */
/* ------------------------------------------------------------------ */
int bn_cuda_gemv(int fmt, const void *dev_w, size_t w_len, const float *host_x,
                 float *host_y, size_t n_out, size_t n_in, int mode, bn_cuda_stream stream) {
    (void)w_len;
    if (!dev_w || !host_x || !host_y) { set_err("gemv: null ptr"); return -1; }
    if (mode != BN_CUDA_MODE_FAST && mode != BN_CUDA_MODE_EXACT) { set_err("gemv: bad mode"); return -1; }
    size_t ab = quant_act_bytes(fmt, n_in);
    if (ab == 0) { set_err("gemv: bad fmt"); return -1; }
    void *dev_act = nullptr;
    CUDA_CHECK(cudaMalloc(&dev_act, ab));
    if (bn_cuda_quant_act(fmt, host_x, dev_act, n_in, stream) != 0) { cudaFree(dev_act); return -1; }
    float *dev_y = nullptr;
    CUDA_CHECK(cudaMalloc(&dev_y, n_out * sizeof(float)));
    int rc = gemv_dev_impl(fmt, dev_w, dev_act, dev_y, n_out, n_in, mode, (cudaStream_t)stream);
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

/* ------------------------------------------------------------------ */
/* N3-1 Step 3: fused dense sub-block plumbing (stream / async copies / */
/* pinned host pool). See bn_cuda.h for the contract.                  */
/* ------------------------------------------------------------------ */

int bn_cuda_stream_create(bn_cuda_stream *out) {
    if (!out) { set_err("stream_create: null ptr"); return -1; }
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    *out = (bn_cuda_stream)s;
    return 0;
}

int bn_cuda_stream_destroy(bn_cuda_stream s) {
    if (!s) return 0;
    CUDA_CHECK(cudaStreamDestroy((cudaStream_t)s));
    return 0;
}

int bn_cuda_stream_sync(bn_cuda_stream s) {
    CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)s));
    return 0;
}

int bn_cuda_event_create(uint64_t *out) {
    if (!out) { set_err("event_create: null ptr"); return -1; }
    cudaEvent_t ev = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    *out = (uint64_t)(size_t)ev;
    return 0;
}

int bn_cuda_event_record(uint64_t ev, bn_cuda_stream s) {
    if (!ev) { set_err("event_record: null ev"); return -1; }
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)(size_t)ev, (cudaStream_t)s));
    return 0;
}

int bn_cuda_event_query(uint64_t ev) {
    if (!ev) { set_err("event_query: null ev"); return -1; }
    cudaError_t e = cudaEventQuery((cudaEvent_t)(size_t)ev);
    if (e == cudaSuccess) return 1;
    if (e == cudaErrorNotReady) return 0;
    std::snprintf(g_last_err, sizeof(g_last_err), "cudaEventQuery: %s",
                  cudaGetErrorString(e));
    return -1;
}

int bn_cuda_event_destroy(uint64_t ev) {
    if (!ev) return 0;
    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)(size_t)ev));
    return 0;
}

int bn_cuda_h2d_async(void *dev, const void *host, size_t len, bn_cuda_stream s) {
    if (!dev || !host) { set_err("h2d_async: null ptr"); return -1; }
    CUDA_CHECK(cudaMemcpyAsync(dev, host, len, cudaMemcpyHostToDevice, (cudaStream_t)s));
    return 0;
}

int bn_cuda_d2h_async(void *host, const void *dev, size_t len, bn_cuda_stream s) {
    if (!host || !dev) { set_err("d2h_async: null ptr"); return -1; }
    CUDA_CHECK(cudaMemcpyAsync(host, dev, len, cudaMemcpyDeviceToHost, (cudaStream_t)s));
    return 0;
}

void *bn_cuda_alloc_pinned(size_t len) {
    if (len == 0) { set_err("alloc_pinned: zero len"); return nullptr; }
    void *p = nullptr;
    cudaError_t e = cudaMallocHost(&p, len);
    if (e != cudaSuccess) {
        std::snprintf(g_last_err, sizeof(g_last_err), "cudaMallocHost(%zu): %s",
                      len, cudaGetErrorString(e));
        return nullptr;
    }
    return p;
}

int bn_cuda_free_pinned(void *p) {
    if (!p) return 0;
    CUDA_CHECK(cudaFreeHost(p));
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
                      float *host_y, size_t n_out, size_t n_in, int mode, bn_cuda_stream stream) {
    if (!host_w || !host_x || !host_y) { set_err("gemv_host: null ptr"); return -1; }
    if (mode != BN_CUDA_MODE_FAST && mode != BN_CUDA_MODE_EXACT) { set_err("gemv_host: bad mode"); return -1; }
    void *dev_w = nullptr;
    CUDA_CHECK(cudaMalloc(&dev_w, w_len));
    CUDA_CHECK(cudaMemcpy(dev_w, host_w, w_len, cudaMemcpyHostToDevice));
    int rc = bn_cuda_gemv(fmt, dev_w, w_len, host_x, host_y, n_out, n_in, mode, stream);
    cudaFree(dev_w);
    return rc;
}
