/* bn_kernels.c — N2-1 Step 3: Zen 4 AVX-512 routed-expert kernel pack.
 *
 * Fused on-the-fly dequant -> FMA for the 6 routed-expert quant formats.
 * The dequant stage mirrors crates/beast-native/src/quant/dequant.rs ONE-FOR-ONE
 * (same generated grid tables, same magic-number fp16->f32, same float op
 * order) so dequantized weights are bit-identical to the scalar reference; the
 * dot stage accumulates with AVX-512 FMA (reordering vs the scalar dot is the
 * expected, tolerance-absorbed shift — G-3a / G1 envelope).
 *
 * Blocks are dequantized into a 256-float L1-resident stack buffer and the dot
 * is streamed from it — "on the fly" in the sense that never materializes the
 * full slab (one 256-element super-block at a time). Register-resident dequant
 * (VBMI permute) is a possible later optimization, not required for correctness.
 *
 * Single-threaded per call; the Rust side dispatches row-chunks across the 8
 * physical cores. No global mutable state except the thread-local error string.
 *
 * Copyright (c) the beast-runtime authors; MIT license (see LICENSES.md).
 */
#include "bn_kernels.h"
#include "bn_tables.h"

#include <immintrin.h>
#include <string.h>

/* ------------------------------------------------------------------ error */

static _Thread_local char t_err[256];

static void set_err(const char *msg) {
    size_t i = 0;
    for (; msg[i] != '\0' && i < sizeof(t_err) - 1; i++) {
        t_err[i] = msg[i];
    }
    t_err[i] = '\0';
}

const char *bn_cpu_last_error(void) {
    if (t_err[0] == '\0') {
        return "no error";
    }
    return t_err;
}

/* ------------------------------------------------------------------- cpu */

int bn_cpu_have_avx512(void) {
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) {
        return 0;
    }
    __cpuid(info, 1);
    /* OSXSAVE (ECX[27]) + AVX (ECX[28]) must be present for XGETBV to be valid */
    if ((info[2] & (1 << 27)) == 0) return 0;
    if ((info[2] & (1 << 28)) == 0) return 0;
    /* OS must enable the AVX-512 state: XCR0 bits 1,2 (SSE/AVX), 5 (opmask),
     * 6 (ZMM_Hi256), 7 (Hi16_ZMM). 0xE6 = bits 1,2,5,6,7. */
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ull) != 0xE6ull) return 0;
    __cpuidex(info, 7, 0);
    unsigned int ebx = (unsigned int)info[1];
    /* Bit positions per the frozen reference's cpu-feats.cpp (ggml-cpu/arch/x86):
     * F=16, DQ=17, CD=28, BW=30, VL=31. Zen 4 sets all of them. */
    if ((ebx & (1u << 16)) == 0) return 0; /* AVX512F  */
    if ((ebx & (1u << 17)) == 0) return 0; /* AVX512DQ */
    if ((ebx & (1u << 30)) == 0) return 0; /* AVX512BW */
    if ((ebx & (1u << 31)) == 0) return 0; /* AVX512VL */
    return 1;
}

int bn_cpu_block_bytes(int fmt) {
    switch (fmt) {
        case BN_FMT_Q2_K:    return 84;
        case BN_FMT_IQ2_XXS: return 66;
        case BN_FMT_IQ2_XS:  return 74;
        case BN_FMT_IQ3_XXS: return 98;
        case BN_FMT_IQ1_S:   return 50;
        case BN_FMT_IQ2_S:   return 82;
        default:             return 0;
    }
}

/* --------------------------------------------------------------- helpers */

static inline uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float bits_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* Magic-number fp16->f32, bit-identical to dequant.rs::fp16_to_f32 (which is
 * itself verified bit-exact vs the frozen ggml golden for all 65536 patterns).
 * Pure integer + two single-op float steps — no special ISA, no FMA contraction. */
static inline float bn_fp16_to_f32(uint16_t h) {
    uint32_t w = (uint32_t)h << 16;
    uint32_t sign = w & 0x80000000u;
    uint32_t two_w = w + w; /* uint32 wraps mod 2^32 (defined) == Rust wrapping_add */
    uint32_t exp_offset = 0xE0u << 23;
    float exp_scale = bits_f32(0x07800000u); /* 2^-112 */
    float normalized = bits_f32((two_w >> 4) + exp_offset) * exp_scale;
    uint32_t magic_mask = 126u << 23;
    float denormalized = bits_f32((two_w >> 17) | magic_mask) - 0.5f;
    uint32_t result = sign | ((two_w < (1u << 27)) ? f32_bits(denormalized)
                                                    : f32_bits(normalized));
    return bits_f32(result);
}

static inline uint16_t ld16(const uint8_t *p) {
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}
static inline uint32_t ld32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

/* Apply an 8-lane sign byte to 8 dequantized f32 magnitudes via XOR of the
 * sign bit (bit-identical to multiplying by ±1.0; see bn_kernels.h note).
 * `signs` is the raw sign byte (bit j = sign of lane j, KMASK_IQ2XS[j]==1<<j). */
static inline void store8_signed(float *out, __m256 mag, unsigned signs) {
    __m256i sb = _mm256_loadu_si256((const __m256i *)&bn_signbit_i32[signs * 8]);
    __m256 res = _mm256_castsi256_ps(
        _mm256_xor_si256(_mm256_castps_si256(mag), sb));
    _mm256_storeu_ps(out, res);
}

static inline float hsum512(__m512 v) {
    return _mm512_reduce_add_ps(v);
}

/* ------------------------------------------------------- block dequantizers
 * Each writes 256 f32 (one QK_K super-block) to `out`, mirroring the matching
 * dequant.rs function. Grid values come from the generated f32 tables (exact
 * small-integer values == grid_byte(entry,j) as f32); signs via XOR-signbit.
 * Float op order matches dequant.rs (left-assoc, no FMA contraction under
 * /fp:precise) so the dequantized weights are bit-identical. */

/* dequant.rs iq2_xxs (block 66 B): d fp16 @0, qs u16[32] @2. */
static inline void deq_iq2_xxs(const uint8_t *blk, float *out) {
    float d = bn_fp16_to_f32(ld16(blk));
    const uint8_t *qs = blk + 2;
    size_t o = 0;
    for (int ib32 = 0; ib32 < 8; ib32++) {
        const uint8_t *b = qs + 8 * ib32; /* 8 bytes */
        uint32_t aux32_1 = ld32(b + 4);
        float db = d * (0.5f + (float)(aux32_1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            unsigned gidx = b[l];
            unsigned signs = bn_ksigns_iq2xs[(aux32_1 >> (7 * l)) & 127];
            __m256 gv = _mm256_loadu_ps(&bn_iq2xxs_grid_f32[gidx * 8]);
            store8_signed(out + o, _mm256_mul_ps(gv, _mm256_set1_ps(db)), signs);
            o += 8;
        }
    }
}

/* dequant.rs iq2_xs (block 74 B): d @0, qs u16[32] @2, scales u8[8] @66. */
static inline void deq_iq2_xs(const uint8_t *blk, float *out) {
    float d = bn_fp16_to_f32(ld16(blk));
    const uint8_t *qs = blk + 2;
    const uint8_t *sc = blk + 66;
    size_t o = 0;
    for (int ib32 = 0; ib32 < 8; ib32++) {
        float db0 = d * (0.5f + (float)(sc[ib32] & 0xF)) * 0.25f;
        float db1 = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            uint16_t v = ld16(qs + 2 * (4 * ib32 + l));
            unsigned gidx = v & 511u;
            unsigned signs = bn_ksigns_iq2xs[v >> 9];
            float db = (l < 2) ? db0 : db1;
            __m256 gv = _mm256_loadu_ps(&bn_iq2xs_grid_f32[gidx * 8]);
            store8_signed(out + o, _mm256_mul_ps(gv, _mm256_set1_ps(db)), signs);
            o += 8;
        }
    }
}

/* dequant.rs iq2_s (block 82 B): d @0, qs u8[64] @2, qh u8[8] @66, scales @74. */
static inline void deq_iq2_s(const uint8_t *blk, float *out) {
    float d = bn_fp16_to_f32(ld16(blk));
    const uint8_t *qs = blk + 2;   /* [0..32] grid idx, [32..64] signs */
    const uint8_t *qh = blk + 66;
    const uint8_t *sc = blk + 74;
    size_t o = 0;
    for (int ib32 = 0; ib32 < 8; ib32++) {
        float db0 = d * (0.5f + (float)(sc[ib32] & 0xF)) * 0.25f;
        float db1 = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
        const uint8_t *signs = qs + 32;
        for (int l = 0; l < 4; l++) {
            /* C promotes qh u8 to int before << (dequant.rs comment); widen. */
            unsigned gidx = (unsigned)qs[4 * ib32 + l]
                          | ((((unsigned)qh[ib32]) << (8 - 2 * l)) & 0x300u);
            unsigned sg = signs[4 * ib32 + l];
            float db = (l < 2) ? db0 : db1;
            __m256 gv = _mm256_loadu_ps(&bn_iq2s_grid_f32[gidx * 8]);
            store8_signed(out + o, _mm256_mul_ps(gv, _mm256_set1_ps(db)), sg);
            o += 8;
        }
    }
}

/* dequant.rs iq3_xxs (block 98 B): d @0, qs u8[96] @2 (scales_and_signs=qs+64). */
static inline void deq_iq3_xxs(const uint8_t *blk, float *out) {
    float d = bn_fp16_to_f32(ld16(blk));
    const uint8_t *qs = blk + 2;
    const uint8_t *ss = qs + 64; /* scales_and_signs: 32 bytes */
    size_t o = 0;
    for (int ib32 = 0; ib32 < 8; ib32++) {
        uint32_t aux32 = ld32(ss + 4 * ib32);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; l++) {
            unsigned signs = bn_ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            unsigned g1 = qs[8 * ib32 + 2 * l];
            unsigned g2 = qs[8 * ib32 + 2 * l + 1];
            __m128 gv1 = _mm_loadu_ps(&bn_iq3xxs_grid_f32[g1 * 4]);
            __m128 gv2 = _mm_loadu_ps(&bn_iq3xxs_grid_f32[g2 * 4]);
            __m256 gv = _mm256_insertf128_ps(_mm256_castps128_ps256(gv1), gv2, 1);
            store8_signed(out + o, _mm256_mul_ps(gv, _mm256_set1_ps(db)), signs);
            o += 8;
        }
    }
}

/* dequant.rs iq1_s (block 50 B): d @0, qs u8[32] @2, qh u16[8] @34.
 * Signed grid + per-group delta; NO sign byte (sign is in the grid value). */
static inline void deq_iq1_s(const uint8_t *blk, float *out) {
    float d = bn_fp16_to_f32(ld16(blk));
    const uint8_t *qs = blk + 2;
    const uint8_t *qh = blk + 34;
    const float IQ1S_DELTA = 0.125f;
    size_t o = 0;
    for (int ib = 0; ib < 8; ib++) {
        uint16_t qhv = ld16(qh + 2 * ib);
        float dl = d * (float)(2 * ((qhv >> 12) & 7) + 1);
        float delta = (qhv & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
        __m256 dv = _mm256_set1_ps(delta);
        __m256 dlv = _mm256_set1_ps(dl);
        for (int l = 0; l < 4; l++) {
            unsigned gidx = (unsigned)qs[4 * ib + l]
                          | (((unsigned)((qhv >> (3 * l)) & 7)) << 8);
            __m256 gv = _mm256_loadu_ps(&bn_iq1s_grid_f32[gidx * 8]);
            /* out = dl * (grid_signed + delta)  (dequant.rs: dl * (gb + delta)) */
            __m256 res = _mm256_mul_ps(_mm256_add_ps(gv, dv), dlv);
            _mm256_storeu_ps(out + o, res);
            o += 8;
        }
    }
}

/* dequant.rs q2_k (block 84 B): scales u8[16] @0, qs u8[64] @16, d @80, dmin @82.
 * out = dl*q2 - ml (separate mul+sub, bit-identical; no grid table). */
static inline void deq_q2_k(const uint8_t *blk, float *out) {
    float d = bn_fp16_to_f32(ld16(blk + 80));
    float dmin = bn_fp16_to_f32(ld16(blk + 82));
    const uint8_t *scales = blk;      /* [16] */
    const uint8_t *qs = blk + 16;     /* [64] */
    size_t o = 0;
    int is = 0;
    const __m512i three = _mm512_set1_epi32(3);
    for (int pass = 0; pass < 2; pass++) {
        const uint8_t *q = qs + pass * 32;
        unsigned shift = 0;
        __m512i shifv = _mm512_set1_epi32((int)shift);
        for (int j = 0; j < 4; j++) {
            for (int half = 0; half < 2; half++) {
                unsigned sc = scales[is++];
                float dl = d * (float)(sc & 0xF);
                float ml = dmin * (float)(sc >> 4);
                __m128i qb = _mm_loadu_si128((const __m128i *)(q + half * 16));
                __m512i v = _mm512_cvtepu8_epi32(qb);
                v = _mm512_and_si512(_mm512_srlv_epi32(v, shifv), three);
                __m512 vf = _mm512_cvtepi32_ps(v);
                __m512 res = _mm512_sub_ps(_mm512_mul_ps(vf, _mm512_set1_ps(dl)),
                                           _mm512_set1_ps(ml));
                _mm512_storeu_ps(out + o, res);
                o += 16;
            }
            shift += 2;
            shifv = _mm512_set1_epi32((int)shift);
        }
    }
}

/* ------------------------------------------------------------- row drivers
 * GEMV (M=1): one x vector, n_out output rows; 4 zmm accumulators per row for
 * ILP. mgemm (M=2..8): the weight block is dequantized ONCE and shared across
 * the m rows; MVAL is a compile-time constant so the m*4 accumulators stay in
 * registers (MVAL=8 spills to L1 — dormant, correctness-only). Both stream the
 * slab row-by-row (slab fits L3; x is small and reused). */

#define BN_GEMV_ROWS(FNAME, DEQ, BB)                                              \
    static void FNAME(const uint8_t *w, const float *x, float *y,                 \
                      size_t n_out, size_t nblk) {                                \
        const size_t rb = (BB) * nblk;                                            \
        float tmp[256];                                                           \
        for (size_t r = 0; r < n_out; r++) {                                      \
            const uint8_t *wrow = w + r * rb;                                     \
            __m512 acc[4];                                                        \
            for (int k = 0; k < 4; k++) acc[k] = _mm512_setzero_ps();             \
            for (size_t blk = 0; blk < nblk; blk++) {                             \
                DEQ(wrow + blk * (BB), tmp);                                      \
                const float *xb = x + blk * 256;                                  \
                for (int i = 0; i < 16; i++)                                      \
                    acc[i & 3] = _mm512_fmadd_ps(_mm512_loadu_ps(tmp + i * 16),   \
                                                 _mm512_loadu_ps(xb + i * 16),    \
                                                 acc[i & 3]);                     \
            }                                                                     \
            y[r] = hsum512(_mm512_add_ps(_mm512_add_ps(acc[0], acc[1]),           \
                                         _mm512_add_ps(acc[2], acc[3])));         \
        }                                                                         \
    }

#define BN_MGEMM_ROWS(FNAME, DEQ, BB, MVAL)                                       \
    static void FNAME(const uint8_t *w, const float *x, size_t ld_x, float *y,    \
                      size_t n_out, size_t nblk) {                                \
        const size_t rb = (BB) * nblk;                                            \
        float tmp[256];                                                           \
        for (size_t r = 0; r < n_out; r++) {                                      \
            const uint8_t *wrow = w + r * rb;                                     \
            __m512 acc[MVAL][4];                                                  \
            for (int mm = 0; mm < MVAL; mm++)                                     \
                for (int k = 0; k < 4; k++) acc[mm][k] = _mm512_setzero_ps();     \
            for (size_t blk = 0; blk < nblk; blk++) {                             \
                DEQ(wrow + blk * (BB), tmp);                                      \
                for (int mm = 0; mm < MVAL; mm++) {                               \
                    const float *xm = x + (size_t)mm * ld_x + blk * 256;          \
                    for (int i = 0; i < 16; i++)                                  \
                        acc[mm][i & 3] =                                          \
                            _mm512_fmadd_ps(_mm512_loadu_ps(tmp + i * 16),        \
                                            _mm512_loadu_ps(xm + i * 16),         \
                                            acc[mm][i & 3]);                      \
                }                                                                 \
            }                                                                     \
            for (int mm = 0; mm < MVAL; mm++)                                     \
                y[(size_t)mm * n_out + r] =                                       \
                    hsum512(_mm512_add_ps(_mm512_add_ps(acc[mm][0], acc[mm][1]),  \
                                          _mm512_add_ps(acc[mm][2], acc[mm][3])));\
        }                                                                         \
    }

BN_GEMV_ROWS(gemv_q2_k,    deq_q2_k,    84)
BN_GEMV_ROWS(gemv_iq2_xxs, deq_iq2_xxs, 66)
BN_GEMV_ROWS(gemv_iq2_xs,  deq_iq2_xs,  74)
BN_GEMV_ROWS(gemv_iq3_xxs, deq_iq3_xxs, 98)
BN_GEMV_ROWS(gemv_iq1_s,   deq_iq1_s,   50)
BN_GEMV_ROWS(gemv_iq2_s,   deq_iq2_s,   82)

#define BN_MGEMM_ALL(FNBASE, DEQ, BB)            \
    BN_MGEMM_ROWS(FNBASE##_m2, DEQ, BB, 2)       \
    BN_MGEMM_ROWS(FNBASE##_m3, DEQ, BB, 3)       \
    BN_MGEMM_ROWS(FNBASE##_m4, DEQ, BB, 4)       \
    BN_MGEMM_ROWS(FNBASE##_m5, DEQ, BB, 5)       \
    BN_MGEMM_ROWS(FNBASE##_m6, DEQ, BB, 6)       \
    BN_MGEMM_ROWS(FNBASE##_m7, DEQ, BB, 7)       \
    BN_MGEMM_ROWS(FNBASE##_m8, DEQ, BB, 8)

BN_MGEMM_ALL(mg_q2_k,    deq_q2_k,    84)
BN_MGEMM_ALL(mg_iq2_xxs, deq_iq2_xxs, 66)
BN_MGEMM_ALL(mg_iq2_xs,  deq_iq2_xs,  74)
BN_MGEMM_ALL(mg_iq3_xxs, deq_iq3_xxs, 98)
BN_MGEMM_ALL(mg_iq1_s,   deq_iq1_s,   50)
BN_MGEMM_ALL(mg_iq2_s,   deq_iq2_s,   82)

/* ------------------------------------------------------------- validation */

static int validate(const uint8_t *w, size_t w_len, const float *x,
                    const float *y, size_t ld_x, size_t m, size_t n_out,
                    size_t n_in, int bb, int is_mgemm) {
    if (bb == 0) { set_err("unsupported quant fmt"); return 0; }
    if (!w || !x || !y) { set_err("null buffer"); return 0; }
    if (n_in == 0 || (n_in % 256) != 0) { set_err("n_in must be a positive multiple of 256"); return 0; }
    if (n_out == 0) { set_err("n_out must be > 0"); return 0; }
    if (is_mgemm && (m < 2 || m > 8)) { set_err("mgemm m must be 2..8"); return 0; }
    if (is_mgemm && ld_x < n_in) { set_err("ld_x < n_in"); return 0; }
    size_t nblk = n_in / 256;
    size_t row_bytes = nblk * (size_t)bb;
    if (w_len != n_out * row_bytes) { set_err("w_len != n_out * row_bytes"); return 0; }
    return 1;
}

/* ----------------------------------------------------------- public entry */

int bn_cpu_expert_gemv(int fmt, const uint8_t *w, size_t w_len,
                       const float *x, float *y, size_t n_out, size_t n_in) {
    t_err[0] = '\0';
    int bb = bn_cpu_block_bytes(fmt);
    if (!validate(w, w_len, x, y, n_in, 1, n_out, n_in, bb, 0)) return -1;
    size_t nblk = n_in / 256;
    switch (fmt) {
        case BN_FMT_Q2_K:    gemv_q2_k(w, x, y, n_out, nblk); break;
        case BN_FMT_IQ2_XXS: gemv_iq2_xxs(w, x, y, n_out, nblk); break;
        case BN_FMT_IQ2_XS:  gemv_iq2_xs(w, x, y, n_out, nblk); break;
        case BN_FMT_IQ3_XXS: gemv_iq3_xxs(w, x, y, n_out, nblk); break;
        case BN_FMT_IQ1_S:   gemv_iq1_s(w, x, y, n_out, nblk); break;
        case BN_FMT_IQ2_S:   gemv_iq2_s(w, x, y, n_out, nblk); break;
        default: set_err("unreachable fmt"); return -1;
    }
    return 0;
}

int bn_cpu_expert_mgemm(int fmt, const uint8_t *w, size_t w_len,
                        const float *x, size_t ld_x, float *y,
                        size_t m, size_t n_out, size_t n_in) {
    t_err[0] = '\0';
    int bb = bn_cpu_block_bytes(fmt);
    if (!validate(w, w_len, x, y, ld_x, m, n_out, n_in, bb, 1)) return -1;
    size_t nblk = n_in / 256;
    switch (fmt) {
        case BN_FMT_Q2_K:
            if (m == 2) mg_q2_k_m2(w, x, ld_x, y, n_out, nblk);
            else if (m == 3) mg_q2_k_m3(w, x, ld_x, y, n_out, nblk);
            else if (m == 4) mg_q2_k_m4(w, x, ld_x, y, n_out, nblk);
            else if (m == 5) mg_q2_k_m5(w, x, ld_x, y, n_out, nblk);
            else if (m == 6) mg_q2_k_m6(w, x, ld_x, y, n_out, nblk);
            else if (m == 7) mg_q2_k_m7(w, x, ld_x, y, n_out, nblk);
            else mg_q2_k_m8(w, x, ld_x, y, n_out, nblk);
            break;
        case BN_FMT_IQ2_XXS:
            if (m == 2) mg_iq2_xxs_m2(w, x, ld_x, y, n_out, nblk);
            else if (m == 3) mg_iq2_xxs_m3(w, x, ld_x, y, n_out, nblk);
            else if (m == 4) mg_iq2_xxs_m4(w, x, ld_x, y, n_out, nblk);
            else if (m == 5) mg_iq2_xxs_m5(w, x, ld_x, y, n_out, nblk);
            else if (m == 6) mg_iq2_xxs_m6(w, x, ld_x, y, n_out, nblk);
            else if (m == 7) mg_iq2_xxs_m7(w, x, ld_x, y, n_out, nblk);
            else mg_iq2_xxs_m8(w, x, ld_x, y, n_out, nblk);
            break;
        case BN_FMT_IQ2_XS:
            if (m == 2) mg_iq2_xs_m2(w, x, ld_x, y, n_out, nblk);
            else if (m == 3) mg_iq2_xs_m3(w, x, ld_x, y, n_out, nblk);
            else if (m == 4) mg_iq2_xs_m4(w, x, ld_x, y, n_out, nblk);
            else if (m == 5) mg_iq2_xs_m5(w, x, ld_x, y, n_out, nblk);
            else if (m == 6) mg_iq2_xs_m6(w, x, ld_x, y, n_out, nblk);
            else if (m == 7) mg_iq2_xs_m7(w, x, ld_x, y, n_out, nblk);
            else mg_iq2_xs_m8(w, x, ld_x, y, n_out, nblk);
            break;
        case BN_FMT_IQ3_XXS:
            if (m == 2) mg_iq3_xxs_m2(w, x, ld_x, y, n_out, nblk);
            else if (m == 3) mg_iq3_xxs_m3(w, x, ld_x, y, n_out, nblk);
            else if (m == 4) mg_iq3_xxs_m4(w, x, ld_x, y, n_out, nblk);
            else if (m == 5) mg_iq3_xxs_m5(w, x, ld_x, y, n_out, nblk);
            else if (m == 6) mg_iq3_xxs_m6(w, x, ld_x, y, n_out, nblk);
            else if (m == 7) mg_iq3_xxs_m7(w, x, ld_x, y, n_out, nblk);
            else mg_iq3_xxs_m8(w, x, ld_x, y, n_out, nblk);
            break;
        case BN_FMT_IQ1_S:
            if (m == 2) mg_iq1_s_m2(w, x, ld_x, y, n_out, nblk);
            else if (m == 3) mg_iq1_s_m3(w, x, ld_x, y, n_out, nblk);
            else if (m == 4) mg_iq1_s_m4(w, x, ld_x, y, n_out, nblk);
            else if (m == 5) mg_iq1_s_m5(w, x, ld_x, y, n_out, nblk);
            else if (m == 6) mg_iq1_s_m6(w, x, ld_x, y, n_out, nblk);
            else if (m == 7) mg_iq1_s_m7(w, x, ld_x, y, n_out, nblk);
            else mg_iq1_s_m8(w, x, ld_x, y, n_out, nblk);
            break;
        case BN_FMT_IQ2_S:
            if (m == 2) mg_iq2_s_m2(w, x, ld_x, y, n_out, nblk);
            else if (m == 3) mg_iq2_s_m3(w, x, ld_x, y, n_out, nblk);
            else if (m == 4) mg_iq2_s_m4(w, x, ld_x, y, n_out, nblk);
            else if (m == 5) mg_iq2_s_m5(w, x, ld_x, y, n_out, nblk);
            else if (m == 6) mg_iq2_s_m6(w, x, ld_x, y, n_out, nblk);
            else if (m == 7) mg_iq2_s_m7(w, x, ld_x, y, n_out, nblk);
            else mg_iq2_s_m8(w, x, ld_x, y, n_out, nblk);
            break;
        default: set_err("unreachable fmt"); return -1;
    }
    return 0;
}