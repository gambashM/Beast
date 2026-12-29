/* bn_q8k.c — N3-2 Step 1: Zen 4 AVX-512 VNNI/VBMI routed-expert kernel pack,
 * Q8_K-activation integer-dot design. BIT-EXACT vs crates/beast-native/src/
 * quant/matmul.rs (the scalar ground truth); see bn_q8k.h for the contract.
 *
 * Design (per 256-element super-block; full write-up in the N3-2 Step-1
 * report §1). The scalar reference computes, per block, an EXACT int32
 * partial (per-format group/scale/sign structure) and folds it into the f32
 * row sum sequentially. This pack reproduces the int32 partials exactly:
 *
 *   - VPDPBUSD (u8 x i8 -> i32, 4 products/lane): grid-byte (u8, <= 62) x
 *     sign-adjusted-activation (i8). The sign adjustment exploits that 8
 *     contiguous sign bytes ARE a 64-bit k-mask: bit 8t+j of the sign word =
 *     bit j of sign byte t = the sign of element 8t+j, so one unmasked
 *     negate + `_mm512_mask_blend_epi8(k, q8, neg)` (MSVC orientation:
 *     k ? neg : q8 — empirically verified) negates exactly the signed
 *     elements with ZERO expansion ops.
 *   - VPMULTISHIFTQB (VBMI): per-byte 8-bit WINDOW extraction from one qword
 *     value (verified semantics 2026-12-23: result byte p = (data_qword >>
 *     (shift_byte[p] & 63)) & 0xFF). Used for the 7-bit sign-index fields
 *     packed inside the IQ2_XXS/IQ2_XS/IQ3_XXS aux words (one instruction
 *     extracts all 8 fields of a chunk). Q2_K's PER-BYTE 2-bit extraction
 *     is NOT this instruction (it would replicate one qword's low byte) —
 *     it uses VPSRLVW on u16 lanes: (byte >> s) & 3 == (u16 >> s) & 0x0303
 *     for even s in {0,2,4,6}.
 *   - VPERMB pair + bit-6 blend: the 128-byte ksigns table lookup (two
 *     64-byte halves; index >= 64 selects the high half, vpermb's index&63
 *     makes idx-64 == idx&63 exact).
 *   - VPERMD/VPERMT2D: per-chunk scale/ls lane patterns expand a 16-lane
 *     value vector to the 16-lane dpbusd multiplier in one op.
 *   - VPDPWSSD (i16 x i16 -> i32, 2 products/lane): IQ1_S — its grid is
 *     TERNARY {-1, 0, +1} (~42% of bytes are 0), so a sign-only trick would
 *     be wrong; the raw grid bytes are sign-extended (VPMOVSXWB) and dotted
 *     exactly.
 *
 *   Integer partials are order-free (exact; per-format bounds ~1e5..6e7 <<
 *   2^31 — the same bounds the scalar i32 accumulations rely on), so lane
 *   partials accumulate in any integer order and reduce once per block. The
 *   F32 fold is NOT reordered: per block the pack forms exactly the scalar's
 *   `d * (float)partial` (Q2_K: `dall*isum - dminf*summs`; IQ1_S:
 *   `(float)sumi + 0.125f*(float)sumi1`) with explicit mul/add — no FMA
 *   contraction under /fp:precise — and adds it to the row sum sequentially.
 *   Bit-identical to matmul.rs.
 *
 * Compiled with cl /O2 /arch:AVX512 (emits zmm + vpdpbusd/vpdpwssd/vpermb/
 * vpmultishiftqb — disassembly-verified); the Rust side gates use behind
 * bn_q8k_have_vbmi_vnni() and falls back to scalar otherwise.
 *
 * Copyright (c) the beast-runtime authors; MIT license (see LICENSES.md).
 */
#include "bn_q8k.h"
#include "bn_kernels.h" /* BN_FMT_* format indices (same frozen GGUF indices) */
#include "bn_q8k_tables.h"
#include "bn_tables.h" /* f32 grid tables + bn_signbit_i32 (Pass 3F dequant) */

#include <immintrin.h>
#include <stdlib.h>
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

const char *bn_q8k_last_error(void) {
    if (t_err[0] == '\0') {
        return "no error";
    }
    return t_err;
}

/* ------------------------------------------------------------------- cpu */

int bn_q8k_have_vbmi_vnni(void) {
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) {
        return 0;
    }
    __cpuid(info, 1);
    /* OSXSAVE (ECX[27]) + AVX (ECX[28]) must be present for XGETBV */
    if ((info[2] & (1 << 27)) == 0) return 0;
    if ((info[2] & (1 << 28)) == 0) return 0;
    /* OS must enable ZMM state: XCR0 bits 1,2 (SSE/AVX), 5 (opmask),
     * 6 (ZMM_Hi256), 7 (Hi16_ZMM). 0xE6 = bits 1,2,5,6,7. */
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ull) != 0xE6ull) return 0;
    __cpuidex(info, 7, 0);
    unsigned int ebx = (unsigned int)info[1];
    unsigned int ecx = (unsigned int)info[2];
    /* Bit positions per the frozen reference's cpu-feats.cpp (ggml-cpu/arch/
     * x86): F=EBX[16], DQ=EBX[17], BW=EBX[30], VL=EBX[31];
     * VBMI=ECX[1], VNNI=ECX[11] (cpu-feats.cpp:79-80). */
    if ((ebx & (1u << 16)) == 0) return 0; /* AVX512F    */
    if ((ebx & (1u << 17)) == 0) return 0; /* AVX512DQ   */
    if ((ecx & (1u << 1)) == 0) return 0;  /* AVX512VBMI */
    if ((ecx & (1u << 11)) == 0) return 0; /* AVX512VNNI */
    if ((ebx & (1u << 30)) == 0) return 0; /* AVX512BW   */
    if ((ebx & (1u << 31)) == 0) return 0; /* AVX512VL   */
    return 1;
}

int bn_q8k_block_bytes(int fmt) {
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

#ifdef _WIN32
#include <windows.h>
#include <stdlib.h>
/* Pin the calling thread to ONE logical processor of the `worker_index`-th
 * PHYSICAL core (topology queried at call time: this host is
 * interleaved-SMT — logical (2i, 2i+1) = core i — so pinning worker i to
 * logical i would put 8 workers on 4 cores, halving throughput; measured).
 * Falls back to logical (worker_index mod count) if the query fails. */
int bn_q8k_pin_self(int worker_index) {
    if (worker_index < 0) return 0;
    DWORD count = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (count == 0) return 0;
    unsigned chosen = (unsigned)(worker_index % (int)count);
    /* one representative (lowest-numbered) logical processor per core */
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION stack_buf[64];
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION *buf = NULL;
    int used_heap = 0;
    DWORD len = 0;
    GetLogicalProcessorInformation(NULL, &len); /* size query */
    if (len > 0 && len <= (DWORD)sizeof(stack_buf)) {
        buf = stack_buf;
    } else if (len > 0) {
        buf = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION *)malloc(len);
        used_heap = 1;
    }
    if (buf && GetLogicalProcessorInformation(buf, &len)) {
        unsigned rep[64];
        unsigned nrep = 0;
        for (DWORD i = 0; i < len / sizeof(*buf) && nrep < 64; i++) {
            if (buf[i].Relationship == RelationProcessorCore) {
                unsigned long long m = buf[i].ProcessorMask;
                if (m) {
                    unsigned long bit;
                    _BitScanForward64(&bit, m);
                    rep[nrep++] = (unsigned)bit;
                }
            }
        }
        if ((unsigned)worker_index < nrep) chosen = rep[worker_index];
    }
    if (used_heap) free(buf);
    return SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)(1ull << chosen)) ? 1 : 0;
}
#else
int bn_q8k_pin_self(int worker_index) {
    (void)worker_index;
    return 0;
}
#endif

/* --------------------------------------------------------------- helpers */

static inline uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float bits_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* Magic-number fp16->f32 — identical to bn_kernels.c::bn_fp16_to_f32 (itself
 * bit-identical to dequant.rs::fp16_to_f32, golden-verified for all 65536
 * patterns). Pure integer + two single-op float steps — no FMA contraction. */
static inline float bn_fp16_to_f32(uint16_t h) {
    uint32_t w = (uint32_t)h << 16;
    uint32_t sign = w & 0x80000000u;
    uint32_t two_w = w + w; /* uint32 wraps mod 2^32 == Rust wrapping_add */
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

/* ksigns (128 B) split into two 64-byte halves for the vpermb pair lookup.
 * Index bit 6 selects: vpermb uses index&63, and for idx >= 64, idx-64 ==
 * idx&63, so the blend is exact. */
static inline __m512i ksigns_lo(void) { return _mm512_loadu_si512(bn_q8k_ksigns); }
static inline __m512i ksigns_hi(void) { return _mm512_loadu_si512(bn_q8k_ksigns + 64); }

/* Map 8 sign INDICES (bytes 0..7 of `idx`, values 0..127) to 8 ksigns BYTES
 * (bytes 0..7 of the result) via the two vpermb halves + bit-6 blend. */
static inline __m512i ksigns_lookup8(__m512i idx, __m512i t1, __m512i t2) {
    __m512i a = _mm512_permutexvar_epi8(idx, t1);
    __m512i b = _mm512_permutexvar_epi8(idx, t2);
    __mmask64 hi = _mm512_test_epi8_mask(idx, _mm512_set1_epi8(0x40));
    return _mm512_mask_blend_epi8(hi, a, b);
}

/* vpmultishiftqb shift patterns (FIRST operand = per-byte shifts, SECOND =
 * data; result byte t = (data_qword >> (shift_byte_t & 63)) & 0xFF). The
 * patterns are stored as int64 qwords REPLICATED x8 (64 bytes): each qword's
 * bytes carry the shift sequence, little-endian.
 *   k_shift7:   qword bytes 0..7 = 00 07 0e 15 00 00 00 00 — the four 7-bit
 *               sign-index fields at bits 0/7/14/21 of a qword's LOW u32
 *               (IQ2_XXS aux word; the high u32's fields are gathered from
 *               the second qword via k_gather8).
 *   k_shift7hi: qword bytes 0..7 = 00 07 0e 15 20 27 2e 35 — extracts the
 *               fields of BOTH u32 halves of one qword (IQ3_XXS: the two aux
 *               words are contiguous 8 bytes), result bytes 0..7 = 8 indices.
 *   k_shiftxs:  qword bytes 0..7 = 09 19 29 39 00 00 00 00 — the 7-bit sign
 *               fields at bits 9/25/41/57 of a qword holding four u16
 *               (IQ2_XS: sign idx = v>>9 per u16). */
#define K_SHIFT7_Q    0x00000000150e0700LL
#define K_SHIFT7HI_Q  0x352e2720150e0700LL
#define K_SHIFTXS_Q   0x0000000039291909LL
static _Alignas(64) const int64_t k_shift7[8] = {
    K_SHIFT7_Q, K_SHIFT7_Q, K_SHIFT7_Q, K_SHIFT7_Q,
    K_SHIFT7_Q, K_SHIFT7_Q, K_SHIFT7_Q, K_SHIFT7_Q,
};
static _Alignas(64) const int64_t k_shift7hi[8] = {
    K_SHIFT7HI_Q, K_SHIFT7HI_Q, K_SHIFT7HI_Q, K_SHIFT7HI_Q,
    K_SHIFT7HI_Q, K_SHIFT7HI_Q, K_SHIFT7HI_Q, K_SHIFT7HI_Q,
};
static _Alignas(64) const int64_t k_shiftxs[8] = {
    K_SHIFTXS_Q, K_SHIFTXS_Q, K_SHIFTXS_Q, K_SHIFTXS_Q,
    K_SHIFTXS_Q, K_SHIFTXS_Q, K_SHIFTXS_Q, K_SHIFTXS_Q,
};

/* gather pattern: result bytes 0..3 = qword0 bytes 0..3, bytes 4..7 = qword1
 * bytes 0..3 (the 8 sign indices of one 64-element chunk, group order). */
static _Alignas(64) const int8_t k_gather8[64] = {
    0, 1, 2, 3, 8, 9, 10, 11, 0, 0, 0, 0, 0, 0, 0, 0,
};

/* vpermd index patterns.
 * k_ilv:     interleave two 8-lane vectors a/b into [a0,b0,a1,b1,...,a7,b7]
 *            (vpermt2d: idx >= 16 selects from the second source).
 * k_c0..k_c3: chunk-c expansion of [v0,v1,v2,v3] (source lanes 4c..4c+4) to
 *            [v0x4, v1x4, v2x4, v3x4] — 4 CONSECUTIVE lanes share one value
 *            (a 16-element scale group = 4 dpbusd lanes; IQ2_S/IQ2_XS [ls1,
 *            ls2,ls1,ls2] and Q2_K [sc x4]).
 * k_p0..k_p3: chunk-c expansion of the 8 per-ib32 ls values to [ls(2c)x8,
 *            ls(2c+1)x8] (IQ2_XXS/IQ3_XXS/IQ1_S per-ib32 ls).
 * k_s0..k_s3: Q2_K chunk-c scale expansion [sc(8p+j)x4] (source lanes 8p..8p+4,
 *            p = c>>1 — k_s0..k_s3 encode p=0,0,1,1 via lanes 0..3,4..7,
 *            8..11,12..15).
 * k_dup:     duplicate the low 256 bits (Q2_K: the two 128-element passes
 *            re-read the SAME 32 qs bytes). */
static _Alignas(64) const int32_t k_ilv[16] = {
    0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23,
};
static _Alignas(64) const int32_t k_c0[16] = { 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3 };
static _Alignas(64) const int32_t k_c1[16] = { 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7 };
static _Alignas(64) const int32_t k_c2[16] = { 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11 };
static _Alignas(64) const int32_t k_c3[16] = { 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15 };
static _Alignas(64) const int32_t k_p0[16] = { 0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1 };
static _Alignas(64) const int32_t k_p1[16] = { 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3 };
static _Alignas(64) const int32_t k_p2[16] = { 4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5 };
static _Alignas(64) const int32_t k_p3[16] = { 6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7 };
static _Alignas(64) const int32_t k_dup[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7 };

/* Q2_K 2-bit-extraction shift vectors for VPSRLVW (per-WORD variable shift;
 * the 64-byte operand is 32 u16 lanes): chunk c of a pass has its first 32
 * elements (u16 lanes 0..15) at shift 4*(c&1) and its last 32 (lanes 16..31)
 * at +2. (byte >> s) & 3 for even s == (u16 >> s) & 0x0303 per u16 (the
 * 2-bit fields of both bytes stay in place for s in {0,2,4,6}) — VPMULTISHIFTQB
 * is the WRONG tool here: it extracts 8-bit windows of ONE qword value
 * (result byte p = (data_qword >> shift_p) & 0xFF), not per-byte data. */
#define K_SRLV_A 0x0000000000000000LL, 0x0000000000000000LL, \
                 0x0000000000000000LL, 0x0000000000000000LL, \
                 0x0002000200020002LL, 0x0002000200020002LL, \
                 0x0002000200020002LL, 0x0002000200020002LL
#define K_SRLV_B 0x0004000400040004LL, 0x0004000400040004LL, \
                 0x0004000400040004LL, 0x0004000400040004LL, \
                 0x0006000600060006LL, 0x0006000600060006LL, \
                 0x0006000600060006LL, 0x0006000600060006LL
static _Alignas(64) const int64_t k_q2k_s0[8] = { K_SRLV_A };
static _Alignas(64) const int64_t k_q2k_s1[8] = { K_SRLV_B };

/* ------------------------------------------------------- per-block kernels
 * Each returns the block's f32 contribution to the row sum, formed with the
 * scalar reference's EXACT float op sequence (driver: sumf += contribution,
 * sequentially per block). `aq` = 256 activation bytes (i8), `ab` = 16
 * activation bsums (i16; only IQ1_S/Q2_K read them), `ad` = activation d. */

/* ---- IQ2_S (block 82 B): d fp16 @0, qs u8[64] @2 (grid idx [0..32], signs
 * [32..64]), qh u8[8] @66, scales u8[8] @74.
 * Scalar (matmul.rs dot_iq2_s): per ib32: ls1/ls2 from scale nibbles; per
 * group (ib32,l): gidx = qs[4ib+l] | ((qh[ib] << (8-2l)) & 0x300); sumi +=
 * q8 * grid_byte * sign(sg bit j); bsum += ls1*sumi1 + ls2*sumi2; per block
 * sumf += (dw*ad) * bsum. Final 0.125*sumf. */
static inline float q8k_blk_iq2_s(const uint8_t *wb, float ad, const int8_t *aq,
                                  const int16_t *ab) {
    (void)ab;
    const uint8_t *qs = wb + 2;
    const uint8_t *qh = wb + 66;
    const uint8_t *sc = wb + 74;
    /* 16-lane [ls1_0, ls2_0, ..., ls1_7, ls2_7]; lsv[c] = vpermd ->
     * [ls1(2c), ls2(2c), ls1(2c+1), ls2(2c+1)] x4 (lanes 4c..4c+4). */
    __m512i sc16 = _mm512_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)sc));
    __m512i lo = _mm512_and_si512(sc16, _mm512_set1_epi32(15));
    __m512i hi = _mm512_and_si512(_mm512_srli_epi32(sc16, 4), _mm512_set1_epi32(15));
    __m512i ls1 = _mm512_add_epi32(_mm512_slli_epi32(lo, 1), _mm512_set1_epi32(1));
    __m512i ls2 = _mm512_add_epi32(_mm512_slli_epi32(hi, 1), _mm512_set1_epi32(1));
    __m512i lsv16 = _mm512_permutex2var_epi32(
        ls1, _mm512_loadu_si512(k_ilv), ls2);

    __m512i laneacc = _mm512_setzero_si512();
    /* FULL UNROLL + batched qs load: the chunk's 8 grid-idx bytes are
     * CONTIGUOUS (qs[8c..8c+8)) -> ONE u64 load + byte extraction replaces 8
     * byte loads (-28 loads/block; the grid loads dominate the load ports).
     * All four chunks' load->pack->dpbusd chains share one basic block so
     * the scheduler overlaps them. */
#define IQ2_S_CHUNK(C, KC)                                                                   \
    do {                                                                                      \
        uint64_t sw;                                                                          \
        memcpy(&sw, qs + 32 + 8 * (C), 8);                                                    \
        __m512i q8c = _mm512_loadu_si512(aq + 64 * (C));                                      \
        __m512i adj = _mm512_mask_blend_epi8((__mmask64)sw, q8c,                              \
                                             _mm512_sub_epi8(_mm512_setzero_si512(), q8c));   \
        uint64_t Q;                                                                           \
        memcpy(&Q, qs + 8 * (C), 8);                                                          \
        unsigned q0 = (unsigned)qh[2 * (C) + 0], q1 = (unsigned)qh[2 * (C) + 1];              \
        uint64_t g0 = bn_q8k_iq2s_grid[(Q & 0xFFu) | ((q0 << 8) & 0x300u)];                   \
        uint64_t g1 = bn_q8k_iq2s_grid[((Q >> 8) & 0xFFu) | ((q0 << 6) & 0x300u)];            \
        uint64_t g2 = bn_q8k_iq2s_grid[((Q >> 16) & 0xFFu) | ((q0 << 4) & 0x300u)];           \
        uint64_t g3 = bn_q8k_iq2s_grid[((Q >> 24) & 0xFFu) | ((q0 << 2) & 0x300u)];           \
        uint64_t g4 = bn_q8k_iq2s_grid[((Q >> 32) & 0xFFu) | ((q1 << 8) & 0x300u)];           \
        uint64_t g5 = bn_q8k_iq2s_grid[((Q >> 40) & 0xFFu) | ((q1 << 6) & 0x300u)];           \
        uint64_t g6 = bn_q8k_iq2s_grid[((Q >> 48) & 0xFFu) | ((q1 << 4) & 0x300u)];           \
        uint64_t g7 = bn_q8k_iq2s_grid[((Q >> 56) & 0xFFu) | ((q1 << 2) & 0x300u)];           \
        __m512i u = _mm512_inserti64x4(                                                       \
            _mm512_castsi256_si512(_mm256_set_epi64x((long long)g3, (long long)g2,            \
                                                     (long long)g1, (long long)g0)),          \
            _mm256_set_epi64x((long long)g7, (long long)g6, (long long)g5, (long long)g4),    \
            1);                                                                               \
        __m512i R = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, adj);                      \
        __m512i lsv = _mm512_permutexvar_epi32(_mm512_loadu_si512(KC), lsv16);                \
        laneacc = _mm512_add_epi32(laneacc, _mm512_mullo_epi32(R, lsv));                      \
    } while (0)

    IQ2_S_CHUNK(0, k_c0);
    IQ2_S_CHUNK(1, k_c1);
    IQ2_S_CHUNK(2, k_c2);
    IQ2_S_CHUNK(3, k_c3);
#undef IQ2_S_CHUNK
    int32_t bsum = _mm512_reduce_add_epi32(laneacc);
    float dw = bn_fp16_to_f32(ld16(wb));
    float d = dw * ad; /* scalar: `let d = dw * y[i].d;` */
    return d * (float)bsum; /* scalar: `sumf += d * bsum as f32;` */
}

/* ---- IQ2_XXS (block 66 B): d fp16 @0, qs u16[32] @2 (per ib32: 4 grid-idx
 * bytes + aux u32: bits 0..27 = four 7-bit ksigns indices, bits 28..31 = ls-1).
 * Scalar (dot_iq2_xxs): per ib32: ls = 2*(aux>>28)+1; per l: grid =
 * GRID[qs byte], signs = ksigns[(aux>>7l)&127]; sumi += grid*q8*sign; bsum +=
 * sumi*ls; per block sumf += (dw*ad)*bsum. Final 0.125. */
static inline float q8k_blk_iq2_xxs(const uint8_t *wb, float ad, const int8_t *aq,
                                    const int16_t *ab) {
    (void)ab;
    const uint8_t *qs = wb + 2;
    /* 8 per-ib32 ls values (aux32_1[ib] @ qs+8ib+4; 4-byte loads — the block
     * is only 66 B and a wider load at the last chunk would over-read). */
    int32_t ls[8];
    for (int ib = 0; ib < 8; ib++) {
        ls[ib] = 2 * (int32_t)(ld32(qs + 8 * ib + 4) >> 28) + 1;
    }

    __m512i laneacc = _mm512_setzero_si512();
    /* FULL UNROLL (literal chunk index): all four chunks' grid-load ->
     * pack -> dpbusd chains live in ONE basic block, so the scheduler can
     * overlap them (the rolled loop serialized ~4 x 12-15 cyc of load+pack
     * latency per block; measured). Constants also fold the offset ALU. */
#define XXS_CHUNK(C)                                                                        \
    do {                                                                                       \
        uint32_t aux0 = ld32(qs + 16 * (C) + 4);                                              \
        uint32_t aux1 = ld32(qs + 16 * (C) + 12);                                             \
        uint64_t sw = (uint64_t)bn_q8k_ksigns[aux0 & 127]                                     \
                    | ((uint64_t)bn_q8k_ksigns[(aux0 >> 7) & 127] << 8)                       \
                    | ((uint64_t)bn_q8k_ksigns[(aux0 >> 14) & 127] << 16)                     \
                    | ((uint64_t)bn_q8k_ksigns[(aux0 >> 21) & 127] << 24)                     \
                    | ((uint64_t)bn_q8k_ksigns[aux1 & 127] << 32)                             \
                    | ((uint64_t)bn_q8k_ksigns[(aux1 >> 7) & 127] << 40)                      \
                    | ((uint64_t)bn_q8k_ksigns[(aux1 >> 14) & 127] << 48)                     \
                    | ((uint64_t)bn_q8k_ksigns[(aux1 >> 21) & 127] << 56);                    \
        __m512i q8c = _mm512_loadu_si512(aq + 64 * (C));                                      \
        __m512i adj = _mm512_mask_blend_epi8((__mmask64)sw, q8c,                              \
                                             _mm512_sub_epi8(_mm512_setzero_si512(), q8c));   \
        uint64_t g0 = bn_q8k_iq2xxs_grid[qs[16 * (C) + 0]];                                   \
        uint64_t g1 = bn_q8k_iq2xxs_grid[qs[16 * (C) + 1]];                                   \
        uint64_t g2 = bn_q8k_iq2xxs_grid[qs[16 * (C) + 2]];                                   \
        uint64_t g3 = bn_q8k_iq2xxs_grid[qs[16 * (C) + 3]];                                   \
        uint64_t g4 = bn_q8k_iq2xxs_grid[qs[16 * (C) + 8]];                                   \
        uint64_t g5 = bn_q8k_iq2xxs_grid[qs[16 * (C) + 9]];                                   \
        uint64_t g6 = bn_q8k_iq2xxs_grid[qs[16 * (C) + 10]];                                  \
        uint64_t g7 = bn_q8k_iq2xxs_grid[qs[16 * (C) + 11]];                                  \
        __m512i u = _mm512_inserti64x4(                                                       \
            _mm512_castsi256_si512(_mm256_set_epi64x((long long)g3, (long long)g2,            \
                                                     (long long)g1, (long long)g0)),          \
            _mm256_set_epi64x((long long)g7, (long long)g6, (long long)g5, (long long)g4),    \
            1);                                                                               \
        __m512i R = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, adj);                      \
        __m512i lsv = _mm512_mask_mov_epi32(                                                  \
            _mm512_set1_epi32(ls[2 * (C)]), 0x000000000000FF00ull,                            \
            _mm512_set1_epi32(ls[2 * (C) + 1]));                                              \
        laneacc = _mm512_add_epi32(laneacc, _mm512_mullo_epi32(R, lsv));                      \
    } while (0)

    XXS_CHUNK(0);
    XXS_CHUNK(1);
    XXS_CHUNK(2);
    XXS_CHUNK(3);
#undef XXS_CHUNK
    int32_t bsum = _mm512_reduce_add_epi32(laneacc);
    float dw = bn_fp16_to_f32(ld16(wb));
    float d = dw * ad;
    return d * (float)bsum;
}

/* ---- IQ2_XS (block 74 B): d @0, qs u16[32] @2, scales u8[8] @66.
 * Scalar (dot_iq2_xs): per ib32: ls1/ls2 from scale nibbles; per l: v = qs
 * u16; grid = GRID[v & 511], signs = ksigns[v >> 9]; sumi (l<2: *ls1, l>=2:
 * *ls2). Per block sumf += (dw*ad)*bsum. Final 0.125. */
static inline float q8k_blk_iq2_xs(const uint8_t *wb, float ad, const int8_t *aq,
                                   const int16_t *ab) {
    (void)ab;
    const uint8_t *qs = wb + 2;
    const uint8_t *sc = wb + 66;
    /* same [ls1,ls2]x4 lane pattern as IQ2_S */
    __m512i sc16 = _mm512_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)sc));
    __m512i lo = _mm512_and_si512(sc16, _mm512_set1_epi32(15));
    __m512i hi = _mm512_and_si512(_mm512_srli_epi32(sc16, 4), _mm512_set1_epi32(15));
    __m512i ls1 = _mm512_add_epi32(_mm512_slli_epi32(lo, 1), _mm512_set1_epi32(1));
    __m512i ls2 = _mm512_add_epi32(_mm512_slli_epi32(hi, 1), _mm512_set1_epi32(1));
    __m512i lsv16 = _mm512_permutex2var_epi32(
        ls1, _mm512_loadu_si512(k_ilv), ls2);
    static const int32_t *const kcx[4] = { k_c0, k_c1, k_c2, k_c3 };

    __m512i shiftxs = _mm512_loadu_si512(k_shiftxs);
    __m512i mask7f = _mm512_set1_epi8(0x7f);
    __m512i gather8 = _mm512_loadu_si512(k_gather8);
    __m512i t1 = ksigns_lo(), t2 = ksigns_hi();

    __m512i laneacc = _mm512_setzero_si512();
    for (int c = 0; c < 4; c++) {
        /* 8 qs u16 (16 B) @ qs+16c: sign idx = v>>9 (bits 9/25/41/57 of the
         * two qwords), grid idx = v & 511 (scalar u16 loads below) */
        __m512i V = _mm512_zextsi128_si512(_mm_loadu_si128((const __m128i *)(qs + 16 * c)));
        __m512i F = _mm512_and_si512(
            _mm512_multishift_epi64_epi8(shiftxs, V), mask7f);
        __m512i IDX = _mm512_permutexvar_epi8(gather8, F);
        __m512i SB = ksigns_lookup8(IDX, t1, t2);
        uint64_t sw = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(SB));
        __m512i q8c = _mm512_loadu_si512(aq + 64 * c);
        __m512i adj = _mm512_mask_blend_epi8((__mmask64)sw, q8c,
                                             _mm512_sub_epi8(_mm512_setzero_si512(), q8c));
        const uint8_t *q = qs + 16 * c;
        uint64_t g0 = bn_q8k_iq2xs_grid[ld16(q + 0) & 511u];
        uint64_t g1 = bn_q8k_iq2xs_grid[ld16(q + 2) & 511u];
        uint64_t g2 = bn_q8k_iq2xs_grid[ld16(q + 4) & 511u];
        uint64_t g3 = bn_q8k_iq2xs_grid[ld16(q + 6) & 511u];
        uint64_t g4 = bn_q8k_iq2xs_grid[ld16(q + 8) & 511u];
        uint64_t g5 = bn_q8k_iq2xs_grid[ld16(q + 10) & 511u];
        uint64_t g6 = bn_q8k_iq2xs_grid[ld16(q + 12) & 511u];
        uint64_t g7 = bn_q8k_iq2xs_grid[ld16(q + 14) & 511u];
        /* two INDEPENDENT 4-deep insert chains + one insert: an 8-deep
         * setr_epi64 chain serializes on the zmm dependency (measured
         * ~80 cyc/block for IQ2_S before the split) */
        __m512i u = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set_epi64x((long long)g3, (long long)g2,
                                                     (long long)g1, (long long)g0)),
            _mm256_set_epi64x((long long)g7, (long long)g6, (long long)g5, (long long)g4),
            1);
        __m512i R = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, adj);
        __m512i lsv = _mm512_permutexvar_epi32(_mm512_loadu_si512(kcx[c]), lsv16);
        laneacc = _mm512_add_epi32(laneacc, _mm512_mullo_epi32(R, lsv));
    }
    int32_t bsum = _mm512_reduce_add_epi32(laneacc);
    float dw = bn_fp16_to_f32(ld16(wb));
    float d = dw * ad;
    return d * (float)bsum;
}

/* ---- IQ3_XXS (block 98 B): d @0, qs u8[96] @2 (scales_and_signs = qs+64,
 * 32 B: per ib32 aux u32: bits 0..27 = four 7-bit ksigns indices, bits
 * 28..31 = ls-1). Grid entries are u32 (4 values each).
 * Scalar (dot_iq3_xxs): per ib32: ls; per l: g1 = GRID[qs[8ib+2l]], g2 =
 * GRID[qs[8ib+2l+1]], signs = ksigns[(aux>>7l)&127]; sumi interleaves g1 (4
 * elems) + g2 (4 elems); bsum += sumi*ls. Per block sumf += (dw*ad)*bsum.
 * Final 0.25. */
static inline float q8k_blk_iq3_xxs(const uint8_t *wb, float ad, const int8_t *aq,
                                    const int16_t *ab) {
    (void)ab;
    const uint8_t *qs = wb + 2;
    const uint8_t *ss = qs + 64;
    int32_t ls8[8];
    for (int ib = 0; ib < 8; ib++) {
        ls8[ib] = 2 * (int32_t)(ld32(ss + 4 * ib) >> 28) + 1;
    }
    __m512i ls8z;
    {
        int32_t tmp[16] = { 0 };
        memcpy(tmp, ls8, 8 * sizeof(int32_t));
        ls8z = _mm512_loadu_si512(tmp);
    }
    static const int32_t *const kpx[4] = { k_p0, k_p1, k_p2, k_p3 };
    __m512i shift7hi = _mm512_loadu_si512(k_shift7hi);
    __m512i mask7f = _mm512_set1_epi8(0x7f);
    __m512i t1 = ksigns_lo(), t2 = ksigns_hi();

    __m512i laneacc = _mm512_setzero_si512();
    for (int c = 0; c < 4; c++) {
        /* grid operand: 16 contiguous idx bytes qs[16c..16c+16] -> vpmovzxbd
         * -> ONE vpgatherdd (16 x u32 entries = the 64-byte u8 operand; the
         * gathered i32 lanes ARE the u8 bytes in element order) */
        __m512i IDX16 = _mm512_cvtepu8_epi32(
            _mm_loadu_si128((const __m128i *)(qs + 16 * c)));
        __m512i u = _mm512_i32gather_epi32(IDX16, (const void *)bn_q8k_iq3xxs_grid, 4);
        /* sign indices: the chunk's two aux u32 are CONTIGUOUS 8 B @ ss+8c —
         * one qword; k_shift7hi extracts both u32 halves' fields in ONE
         * vpmultishiftqb (result bytes 0..7 = the 8 sign indices) */
        __m512i Y = _mm512_castsi128_si512(
            _mm_loadl_epi64((const __m128i *)(ss + 8 * c)));
        __m512i F = _mm512_and_si512(
            _mm512_multishift_epi64_epi8(shift7hi, Y), mask7f);
        __m512i SB = ksigns_lookup8(F, t1, t2);
        uint64_t sw = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(SB));
        __m512i q8c = _mm512_loadu_si512(aq + 64 * c);
        __m512i adj = _mm512_mask_blend_epi8((__mmask64)sw, q8c,
                                             _mm512_sub_epi8(_mm512_setzero_si512(), q8c));
        __m512i R = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, adj);
        __m512i lsv = _mm512_permutexvar_epi32(_mm512_loadu_si512(kpx[c]), ls8z);
        laneacc = _mm512_add_epi32(laneacc, _mm512_mullo_epi32(R, lsv));
    }
    int32_t bsum = _mm512_reduce_add_epi32(laneacc);
    float dw = bn_fp16_to_f32(ld16(wb));
    float d = dw * ad;
    return d * (float)bsum;
}

/* ---- IQ1_S (block 50 B): d @0, qs u8[32] @2, qh u16[8] @34.
 * Grid is TERNARY {-1,0,+1} -> VPDPWSSD on sign-extended raw grid bytes
 * (exact for the zero case; ~42% of grid bytes are 0).
 * Scalar (dot_iq1_s): per ib: ls = 2*((qhv>>12)&7)+1, delta = bit15 ? -1 :
 * +1; per l: gidx = qs[4ib+l] | (((qhv>>3l)&7) << 8); lsum += q8*grid_i8;
 * sumi += ls*lsum; sumi1 += ls*delta*(bsums[2ib] + bsums[2ib+1]). Per block:
 * sumf += (dw*ad) * ((float)sumi + 0.125f*(float)sumi1). No final scale. */
static inline float q8k_blk_iq1_s(const uint8_t *wb, float ad, const int8_t *aq,
                                  const int16_t *ab) {
    const uint8_t *qs = wb + 2;
    const uint8_t *qh = wb + 34;
    __m512i laneacc = _mm512_setzero_si512();
    int32_t sumi1 = 0;
    for (int ib = 0; ib < 8; ib++) {
        uint16_t qhv = ld16(qh + 2 * ib);
        int32_t ls = 2 * (int32_t)((qhv >> 12) & 7) + 1;
        int32_t delta = (qhv & 0x8000u) ? -1 : 1;
        sumi1 += ls * delta * ((int32_t)ab[2 * ib] + (int32_t)ab[2 * ib + 1]);
        unsigned t = (unsigned)qhv << 8; /* hi_l = (t >> 3l) & 0x700 */
        uint64_t e0 = bn_q8k_iq1s_grid[qs[4 * ib + 0] | (t & 0x700u)];
        uint64_t e1 = bn_q8k_iq1s_grid[qs[4 * ib + 1] | ((t >> 3) & 0x700u)];
        uint64_t e2 = bn_q8k_iq1s_grid[qs[4 * ib + 2] | ((t >> 6) & 0x700u)];
        uint64_t e3 = bn_q8k_iq1s_grid[qs[4 * ib + 3] | ((t >> 9) & 0x700u)];
        __m256i y = _mm256_set_epi64x((long long)e3, (long long)e2,
                                      (long long)e1, (long long)e0);
        __m512i g16 = _mm512_cvtepi8_epi16(y); /* ternary bytes -> i16 */
        __m512i q16 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(
            (const __m256i *)(aq + 32 * ib)));
        __m512i R = _mm512_dpwssd_epi32(_mm512_setzero_si512(), g16, q16);
        laneacc = _mm512_add_epi32(laneacc,
                                   _mm512_mullo_epi32(R, _mm512_set1_epi32(ls)));
    }
    int32_t sumi = _mm512_reduce_add_epi32(laneacc);
    float dw = bn_fp16_to_f32(ld16(wb));
    /* scalar: sumf += dw * y[i].d * (sumi as f32 + 0.125 * sumi1 as f32) */
    float t = (float)sumi + 0.125f * (float)sumi1;
    return (dw * ad) * t;
}

/* ---- Q2_K (block 84 B): scales u8[16] @0, qs u8[64] @16, d @80, dmin @82.
 * Scalar (dot_q2_k): summs = Σ_j bsums[j]*(sc[j]>>4); two 128-elem passes
 * over the SAME 32 qs bytes at shifts 0,2,4,6 (4 j x 2 halves of 16); per
 * half: isum += (sc&0xF) * Σ q8*val2bit. Per block: sumf += dall*isum -
 * dminf*summs with dall = ad*dw, dminf = ad*dmin.
 *
 * Chunk c (elements 64c..64c+64) of pass p = c>>1: first 32 elements at
 * shift 4*(c&1), last 32 at +2; the per-byte 2-bit values come from ONE
 * VPSRLVW on u16 lanes ((byte >> s) & 3 == (u16 >> s) & 0x0303 for even s).
 * Lane L's scale = sc[4c + 2*(L>>3) + ((L>>2)&1)] & 0xF ->
 * lsv[c] = vpermd(sc&15, k_c{c}). */
static inline float q8k_blk_q2_k(const uint8_t *wb, float ad, const int8_t *aq,
                                 const int16_t *ab) {
    const uint8_t *scales = wb;
    const uint8_t *qs = wb + 16;
    __m512i sc16 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)scales));
    /* summs = Σ bsums[j] * (sc[j]>>4) — exact i32 (|summs| <= 16*2032*15) */
    __m512i b32 = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)ab));
    __m512i min32 = _mm512_srli_epi32(sc16, 4);
    int32_t summs = _mm512_reduce_add_epi32(_mm512_mullo_epi32(b32, min32));
    __m512i scv = _mm512_and_si512(sc16, _mm512_set1_epi32(15));
    /* lane L of chunk c has scale sc[4c + 2*(L>>3) + ((L>>2)&1)] & 0xF
     * (pass p = c>>1, j = 2*(c&1) + (L>>3), h = (L>>2)&1; base = 8p+4cc =
     * 4c) -> lsv[c] = vpermd(scv, k_c{c}) — the SAME [v0x4..v3x4] pattern
     * as IQ2_S/IQ2_XS. */
    static const int32_t *const kcx[4] = { k_c0, k_c1, k_c2, k_c3 };
    __m512i mask0303 = _mm512_set1_epi16(0x0303);
    __m512i dupidx = _mm512_loadu_si512(k_dup);
    __m512i shift_a = _mm512_loadu_si512(k_q2k_s0);
    __m512i shift_b = _mm512_loadu_si512(k_q2k_s1);

    __m512i laneacc = _mm512_setzero_si512();
    for (int pass = 0; pass < 2; pass++) {
        /* the pass's 32 qs bytes (dupidx references lanes 0..7 = the low
         * 256 bits; castsi256 leaves the high 256 untouched but unreferenced) */
        __m512i P = _mm512_castsi256_si512(
            _mm256_loadu_si256((const __m256i *)(qs + 32 * pass)));
        __m512i Pdup = _mm512_permutexvar_epi32(dupidx, P);
        for (int cc = 0; cc < 2; cc++) {
            int c = pass * 2 + cc;
            /* per-byte 2-bit extraction: (byte >> s) & 3 == (u16 >> s) &
             * 0x0303 for even s (see k_q2k_s* comment) */
            __m512i u = _mm512_and_si512(
                _mm512_srlv_epi16(Pdup, cc == 0 ? shift_a : shift_b),
                mask0303);
            __m512i q8c = _mm512_loadu_si512(aq + 64 * c);
            __m512i R = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, q8c);
            __m512i lsv = _mm512_permutexvar_epi32(_mm512_loadu_si512(kcx[c]), scv);
            laneacc = _mm512_add_epi32(laneacc, _mm512_mullo_epi32(R, lsv));
        }
    }
    int32_t isum = _mm512_reduce_add_epi32(laneacc);
    float dw = bn_fp16_to_f32(ld16(wb + 80));
    float dmin = bn_fp16_to_f32(ld16(wb + 82));
    /* scalar: dall = y[i].d * dw; dminf = y[i].d * dmin;
     *         sumf += dall * isum as f32 - dminf * summs as f32; */
    float dall = ad * dw;
    float dminf = ad * dmin;
    return dall * (float)isum - dminf * (float)summs;
}

static int validate(const uint8_t *w, size_t w_len, const float *ad,
                    const int8_t *aq, const int16_t *ab, float *y,
                    size_t n_out, size_t n_in, int bb);

/* --------------------------------------------------------- Pass 3B: TM=4 multi-token block kernels
 * Same per-block int32 partials / f32 fold as the M=1 kernels above, but
 * the WEIGHT decode (ls/scales, grid u64s, sign word, scale vector) is
 * computed ONCE per block and dotted against TM=4 activations in
 * registers. Per-token laneacc / sumi1 / summs accumulators keep each
 * token's integer partials and sequential f32 fold identical to M=1
 * (bit-exact). The driver folds blocks sequentially into sumf[TM]. */

#define MULTI_TM 8

static inline void q8k_blk_iq2_xxs_multi(const uint8_t *wb, const float *ads,
                                         const int8_t *const aqs[MULTI_TM], const int16_t *const abs_[MULTI_TM],
                                         float out[MULTI_TM], int m) {
    (void)abs_;
    const uint8_t *qs = wb + 2;
    int32_t ls[8];
    for (int ib = 0; ib < 8; ib++) {
        ls[ib] = 2 * (int32_t)(ld32(qs + 8 * ib + 4) >> 28) + 1;
    }
    __m512i laneacc[MULTI_TM];
    for (int t = 0; t < m; t++) laneacc[t] = _mm512_setzero_si512();
    for (int C = 0; C < 4; C++) {
        uint32_t aux0 = ld32(qs + 16 * C + 4);
        uint32_t aux1 = ld32(qs + 16 * C + 12);
        uint64_t sw = (uint64_t)bn_q8k_ksigns[aux0 & 127]
                    | ((uint64_t)bn_q8k_ksigns[(aux0 >> 7) & 127] << 8)
                    | ((uint64_t)bn_q8k_ksigns[(aux0 >> 14) & 127] << 16)
                    | ((uint64_t)bn_q8k_ksigns[(aux0 >> 21) & 127] << 24)
                    | ((uint64_t)bn_q8k_ksigns[aux1 & 127] << 32)
                    | ((uint64_t)bn_q8k_ksigns[(aux1 >> 7) & 127] << 40)
                    | ((uint64_t)bn_q8k_ksigns[(aux1 >> 14) & 127] << 48)
                    | ((uint64_t)bn_q8k_ksigns[(aux1 >> 21) & 127] << 56);
        uint64_t g0 = bn_q8k_iq2xxs_grid[qs[16 * C + 0]];
        uint64_t g1 = bn_q8k_iq2xxs_grid[qs[16 * C + 1]];
        uint64_t g2 = bn_q8k_iq2xxs_grid[qs[16 * C + 2]];
        uint64_t g3 = bn_q8k_iq2xxs_grid[qs[16 * C + 3]];
        uint64_t g4 = bn_q8k_iq2xxs_grid[qs[16 * C + 8]];
        uint64_t g5 = bn_q8k_iq2xxs_grid[qs[16 * C + 9]];
        uint64_t g6 = bn_q8k_iq2xxs_grid[qs[16 * C + 10]];
        uint64_t g7 = bn_q8k_iq2xxs_grid[qs[16 * C + 11]];
        __m512i u = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set_epi64x((long long)g3, (long long)g2,
                                                      (long long)g1, (long long)g0)),
            _mm256_set_epi64x((long long)g7, (long long)g6, (long long)g5, (long long)g4),
            1);
        __m512i lsv = _mm512_mask_mov_epi32(
            _mm512_set1_epi32(ls[2 * C]), 0x000000000000FF00ull,
            _mm512_set1_epi32(ls[2 * C + 1]));
        for (int t = 0; t < m; t++) {
            __m512i q8c = _mm512_loadu_si512(aqs[t] + 64 * C);
            __m512i adj = _mm512_mask_blend_epi8((__mmask64)sw, q8c,
                                                 _mm512_sub_epi8(_mm512_setzero_si512(), q8c));
            __m512i R = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, adj);
            laneacc[t] = _mm512_add_epi32(laneacc[t], _mm512_mullo_epi32(R, lsv));
        }
    }
    float dw = bn_fp16_to_f32(ld16(wb));
    for (int t = 0; t < m; t++) {
        int32_t bsum = _mm512_reduce_add_epi32(laneacc[t]);
        float d = dw * ads[t];
        out[t] = d * (float)bsum;
    }
}

static inline void q8k_blk_iq2_s_multi(const uint8_t *wb, const float *ads,
                                       const int8_t *const aqs[MULTI_TM], const int16_t *const abs_[MULTI_TM],
                                       float out[MULTI_TM], int m) {
    (void)abs_;
    const uint8_t *qs = wb + 2;
    const uint8_t *qh = wb + 66;
    const uint8_t *sc = wb + 74;
    __m512i sc16 = _mm512_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)sc));
    __m512i lo = _mm512_and_si512(sc16, _mm512_set1_epi32(15));
    __m512i hi = _mm512_and_si512(_mm512_srli_epi32(sc16, 4), _mm512_set1_epi32(15));
    __m512i ls1 = _mm512_add_epi32(_mm512_slli_epi32(lo, 1), _mm512_set1_epi32(1));
    __m512i ls2 = _mm512_add_epi32(_mm512_slli_epi32(hi, 1), _mm512_set1_epi32(1));
    __m512i lsv16 = _mm512_permutex2var_epi32(ls1, _mm512_loadu_si512(k_ilv), ls2);
    __m512i laneacc[MULTI_TM];
    for (int t = 0; t < m; t++) laneacc[t] = _mm512_setzero_si512();
    static const int32_t *const kcx[4] = { k_c0, k_c1, k_c2, k_c3 };
    for (int C = 0; C < 4; C++) {
        uint64_t sw;
        memcpy(&sw, qs + 32 + 8 * C, 8);
        uint64_t Q;
        memcpy(&Q, qs + 8 * C, 8);
        unsigned q0 = (unsigned)qh[2 * C + 0], q1 = (unsigned)qh[2 * C + 1];
        uint64_t g0 = bn_q8k_iq2s_grid[(Q & 0xFFu) | ((q0 << 8) & 0x300u)];
        uint64_t g1 = bn_q8k_iq2s_grid[((Q >> 8) & 0xFFu) | ((q0 << 6) & 0x300u)];
        uint64_t g2 = bn_q8k_iq2s_grid[((Q >> 16) & 0xFFu) | ((q0 << 4) & 0x300u)];
        uint64_t g3 = bn_q8k_iq2s_grid[((Q >> 24) & 0xFFu) | ((q0 << 2) & 0x300u)];
        uint64_t g4 = bn_q8k_iq2s_grid[((Q >> 32) & 0xFFu) | ((q1 << 8) & 0x300u)];
        uint64_t g5 = bn_q8k_iq2s_grid[((Q >> 40) & 0xFFu) | ((q1 << 6) & 0x300u)];
        uint64_t g6 = bn_q8k_iq2s_grid[((Q >> 48) & 0xFFu) | ((q1 << 4) & 0x300u)];
        uint64_t g7 = bn_q8k_iq2s_grid[((Q >> 56) & 0xFFu) | ((q1 << 2) & 0x300u)];
        __m512i u = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set_epi64x((long long)g3, (long long)g2,
                                                      (long long)g1, (long long)g0)),
            _mm256_set_epi64x((long long)g7, (long long)g6, (long long)g5, (long long)g4),
            1);
        __m512i lsv = _mm512_permutexvar_epi32(_mm512_loadu_si512(kcx[C]), lsv16);
        for (int t = 0; t < m; t++) {
            __m512i q8c = _mm512_loadu_si512(aqs[t] + 64 * C);
            __m512i adj = _mm512_mask_blend_epi8((__mmask64)sw, q8c,
                                                 _mm512_sub_epi8(_mm512_setzero_si512(), q8c));
            __m512i R = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, adj);
            laneacc[t] = _mm512_add_epi32(laneacc[t], _mm512_mullo_epi32(R, lsv));
        }
    }
    float dw = bn_fp16_to_f32(ld16(wb));
    for (int t = 0; t < m; t++) {
        int32_t bsum = _mm512_reduce_add_epi32(laneacc[t]);
        float d = dw * ads[t];
        out[t] = d * (float)bsum;
    }
}

static inline void q8k_blk_iq3_xxs_multi(const uint8_t *wb, const float *ads,
                                         const int8_t *const aqs[MULTI_TM], const int16_t *const abs_[MULTI_TM],
                                         float out[MULTI_TM], int m) {
    (void)abs_;
    const uint8_t *qs = wb + 2;
    const uint8_t *ss = qs + 64;
    int32_t ls8[8];
    for (int ib = 0; ib < 8; ib++) {
        ls8[ib] = 2 * (int32_t)(ld32(ss + 4 * ib) >> 28) + 1;
    }
    __m512i ls8z;
    {
        int32_t tmp[16] = { 0 };
        memcpy(tmp, ls8, 8 * sizeof(int32_t));
        ls8z = _mm512_loadu_si512(tmp);
    }
    static const int32_t *const kpx[4] = { k_p0, k_p1, k_p2, k_p3 };
    __m512i shift7hi = _mm512_loadu_si512(k_shift7hi);
    __m512i mask7f = _mm512_set1_epi8(0x7f);
    __m512i t1 = ksigns_lo(), t2 = ksigns_hi();
    __m512i laneacc[MULTI_TM];
    for (int t = 0; t < m; t++) laneacc[t] = _mm512_setzero_si512();
    for (int c = 0; c < 4; c++) {
        __m512i IDX16 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(qs + 16 * c)));
        __m512i u = _mm512_i32gather_epi32(IDX16, (const void *)bn_q8k_iq3xxs_grid, 4);
        __m512i Y = _mm512_castsi128_si512(_mm_loadl_epi64((const __m128i *)(ss + 8 * c)));
        __m512i F = _mm512_and_si512(_mm512_multishift_epi64_epi8(shift7hi, Y), mask7f);
        __m512i SB = ksigns_lookup8(F, t1, t2);
        uint64_t sw = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(SB));
        __m512i lsv = _mm512_permutexvar_epi32(_mm512_loadu_si512(kpx[c]), ls8z);
        for (int t = 0; t < m; t++) {
            __m512i q8c = _mm512_loadu_si512(aqs[t] + 64 * c);
            __m512i adj = _mm512_mask_blend_epi8((__mmask64)sw, q8c,
                                                 _mm512_sub_epi8(_mm512_setzero_si512(), q8c));
            __m512i R = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, adj);
            laneacc[t] = _mm512_add_epi32(laneacc[t], _mm512_mullo_epi32(R, lsv));
        }
    }
    float dw = bn_fp16_to_f32(ld16(wb));
    for (int t = 0; t < m; t++) {
        int32_t bsum = _mm512_reduce_add_epi32(laneacc[t]);
        float d = dw * ads[t];
        out[t] = d * (float)bsum;
    }
}

static inline void q8k_blk_iq2_xs_multi(const uint8_t *wb, const float *ads,
                                        const int8_t *const aqs[MULTI_TM], const int16_t *const abs_[MULTI_TM],
                                        float out[MULTI_TM], int m) {
    (void)abs_;
    const uint8_t *qs = wb + 2;
    const uint8_t *sc = wb + 66;
    __m512i sc16 = _mm512_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)sc));
    __m512i lo = _mm512_and_si512(sc16, _mm512_set1_epi32(15));
    __m512i hi = _mm512_and_si512(_mm512_srli_epi32(sc16, 4), _mm512_set1_epi32(15));
    __m512i ls1 = _mm512_add_epi32(_mm512_slli_epi32(lo, 1), _mm512_set1_epi32(1));
    __m512i ls2 = _mm512_add_epi32(_mm512_slli_epi32(hi, 1), _mm512_set1_epi32(1));
    __m512i lsv16 = _mm512_permutex2var_epi32(ls1, _mm512_loadu_si512(k_ilv), ls2);
    static const int32_t *const kcx[4] = { k_c0, k_c1, k_c2, k_c3 };
    __m512i shiftxs = _mm512_loadu_si512(k_shiftxs);
    __m512i mask7f = _mm512_set1_epi8(0x7f);
    __m512i gather8 = _mm512_loadu_si512(k_gather8);
    __m512i t1 = ksigns_lo(), t2 = ksigns_hi();
    __m512i laneacc[MULTI_TM];
    for (int t = 0; t < m; t++) laneacc[t] = _mm512_setzero_si512();
    for (int c = 0; c < 4; c++) {
        __m512i V = _mm512_zextsi128_si512(_mm_loadu_si128((const __m128i *)(qs + 16 * c)));
        __m512i F = _mm512_and_si512(_mm512_multishift_epi64_epi8(shiftxs, V), mask7f);
        __m512i IDX = _mm512_permutexvar_epi8(gather8, F);
        __m512i SB = ksigns_lookup8(IDX, t1, t2);
        uint64_t sw = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(SB));
        const uint8_t *q = qs + 16 * c;
        uint64_t g0 = bn_q8k_iq2xs_grid[ld16(q + 0) & 511u];
        uint64_t g1 = bn_q8k_iq2xs_grid[ld16(q + 2) & 511u];
        uint64_t g2 = bn_q8k_iq2xs_grid[ld16(q + 4) & 511u];
        uint64_t g3 = bn_q8k_iq2xs_grid[ld16(q + 6) & 511u];
        uint64_t g4 = bn_q8k_iq2xs_grid[ld16(q + 8) & 511u];
        uint64_t g5 = bn_q8k_iq2xs_grid[ld16(q + 10) & 511u];
        uint64_t g6 = bn_q8k_iq2xs_grid[ld16(q + 12) & 511u];
        uint64_t g7 = bn_q8k_iq2xs_grid[ld16(q + 14) & 511u];
        __m512i u = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set_epi64x((long long)g3, (long long)g2,
                                                      (long long)g1, (long long)g0)),
            _mm256_set_epi64x((long long)g7, (long long)g6, (long long)g5, (long long)g4),
            1);
        __m512i lsv = _mm512_permutexvar_epi32(_mm512_loadu_si512(kcx[c]), lsv16);
        for (int t = 0; t < m; t++) {
            __m512i q8c = _mm512_loadu_si512(aqs[t] + 64 * c);
            __m512i adj = _mm512_mask_blend_epi8((__mmask64)sw, q8c,
                                                 _mm512_sub_epi8(_mm512_setzero_si512(), q8c));
            __m512i R = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, adj);
            laneacc[t] = _mm512_add_epi32(laneacc[t], _mm512_mullo_epi32(R, lsv));
        }
    }
    float dw = bn_fp16_to_f32(ld16(wb));
    for (int t = 0; t < m; t++) {
        int32_t bsum = _mm512_reduce_add_epi32(laneacc[t]);
        float d = dw * ads[t];
        out[t] = d * (float)bsum;
    }
}

static inline void q8k_blk_iq1_s_multi(const uint8_t *wb, const float *ads,
                                       const int8_t *const aqs[MULTI_TM], const int16_t *const abs_[MULTI_TM],
                                       float out[MULTI_TM], int m) {
    const uint8_t *qs = wb + 2;
    const uint8_t *qh = wb + 34;
    __m512i laneacc[MULTI_TM];
    int32_t sumi1[MULTI_TM] = { 0, 0, 0, 0 };
    for (int t = 0; t < m; t++) laneacc[t] = _mm512_setzero_si512();
    for (int ib = 0; ib < 8; ib++) {
        uint16_t qhv = ld16(qh + 2 * ib);
        int32_t ls = 2 * (int32_t)((qhv >> 12) & 7) + 1;
        int32_t delta = (qhv & 0x8000u) ? -1 : 1;
        unsigned t_ = (unsigned)qhv << 8;
        uint64_t e0 = bn_q8k_iq1s_grid[qs[4 * ib + 0] | (t_ & 0x700u)];
        uint64_t e1 = bn_q8k_iq1s_grid[qs[4 * ib + 1] | ((t_ >> 3) & 0x700u)];
        uint64_t e2 = bn_q8k_iq1s_grid[qs[4 * ib + 2] | ((t_ >> 6) & 0x700u)];
        uint64_t e3 = bn_q8k_iq1s_grid[qs[4 * ib + 3] | ((t_ >> 9) & 0x700u)];
        __m256i y = _mm256_set_epi64x((long long)e3, (long long)e2,
                                      (long long)e1, (long long)e0);
        __m512i g16 = _mm512_cvtepi8_epi16(y);
        for (int t = 0; t < m; t++) {
            sumi1[t] += ls * delta * ((int32_t)abs_[t][2 * ib]
                                      + (int32_t)abs_[t][2 * ib + 1]);
            __m512i q16 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(
                (const __m256i *)(aqs[t] + 32 * ib)));
            __m512i R = _mm512_dpwssd_epi32(_mm512_setzero_si512(), g16, q16);
            laneacc[t] = _mm512_add_epi32(
                laneacc[t], _mm512_mullo_epi32(R, _mm512_set1_epi32(ls)));
        }
    }
    float dw = bn_fp16_to_f32(ld16(wb));
    for (int t = 0; t < m; t++) {
        int32_t sumi = _mm512_reduce_add_epi32(laneacc[t]);
        float tv = (float)sumi + 0.125f * (float)sumi1[t];
        out[t] = (dw * ads[t]) * tv;
    }
}

static inline void q8k_blk_q2_k_multi(const uint8_t *wb, const float *ads,
                                      const int8_t *const aqs[MULTI_TM], const int16_t *const abs_[MULTI_TM],
                                      float out[MULTI_TM], int m) {
    const uint8_t *scales = wb;
    const uint8_t *qs = wb + 16;
    __m512i sc16 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)scales));
    __m512i min32 = _mm512_srli_epi32(sc16, 4);
    __m512i scv = _mm512_and_si512(sc16, _mm512_set1_epi32(15));
    static const int32_t *const kcx[4] = { k_c0, k_c1, k_c2, k_c3 };
    __m512i mask0303 = _mm512_set1_epi16(0x0303);
    __m512i dupidx = _mm512_loadu_si512(k_dup);
    __m512i shift_a = _mm512_loadu_si512(k_q2k_s0);
    __m512i shift_b = _mm512_loadu_si512(k_q2k_s1);
    int32_t summs[MULTI_TM] = { 0, 0, 0, 0 };
    for (int t = 0; t < m; t++) {
        __m512i b32 = _mm512_cvtepi16_epi32(
            _mm256_loadu_si256((const __m256i *)abs_[t]));
        summs[t] = _mm512_reduce_add_epi32(_mm512_mullo_epi32(b32, min32));
    }
    __m512i laneacc[MULTI_TM];
    for (int t = 0; t < m; t++) laneacc[t] = _mm512_setzero_si512();
    for (int pass = 0; pass < 2; pass++) {
        __m512i P = _mm512_castsi256_si512(
            _mm256_loadu_si256((const __m256i *)(qs + 32 * pass)));
        __m512i Pdup = _mm512_permutexvar_epi32(dupidx, P);
        for (int cc = 0; cc < 2; cc++) {
            int c = pass * 2 + cc;
            __m512i u = _mm512_and_si512(
                _mm512_srlv_epi16(Pdup, cc == 0 ? shift_a : shift_b), mask0303);
            __m512i lsv = _mm512_permutexvar_epi32(_mm512_loadu_si512(kcx[c]), scv);
            for (int t = 0; t < m; t++) {
                __m512i q8c = _mm512_loadu_si512(aqs[t] + 64 * c);
                __m512i R = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, q8c);
                laneacc[t] = _mm512_add_epi32(
                    laneacc[t], _mm512_mullo_epi32(R, lsv));
            }
        }
    }
    float dw = bn_fp16_to_f32(ld16(wb + 80));
    float dmin = bn_fp16_to_f32(ld16(wb + 82));
    for (int t = 0; t < m; t++) {
        int32_t isum = _mm512_reduce_add_epi32(laneacc[t]);
        float dall = ads[t] * dw;
        float dminf = ads[t] * dmin;
        out[t] = dall * (float)isum - dminf * (float)summs[t];
    }
}

/* Multi kernels expect token-major activation layouts: ad[t*nblk + blk],
 * aq[t*nblk*256 + blk*256], ab[t*nblk*16 + blk*16]. The macro below
 * wraps BLK with a stride-aware adapter. */
#define BN_Q8K_GEMV_ROWS_MULTI_STRIDED(FNAME, BLK, BB, FINAL)                          \
    static void FNAME(const uint8_t *w, const float *ad, const int8_t *aq,            \
                      const int16_t *ab, float *y, size_t n_out, size_t nblk,         \
                      int m) {                                                        \
        const size_t rb = (BB) * nblk;                                                 \
        for (size_t r = 0; r < n_out; r++) {                                           \
            const uint8_t *wrow = w + r * rb;                                          \
            float sumf[MULTI_TM] = { 0.0f, 0.0f, 0.0f, 0.0f };                          \
            float blk_out[MULTI_TM];                                                   \
            for (size_t blk = 0; blk < nblk; blk++) {                                  \
                float ads[MULTI_TM];                                                   \
                const int8_t *aqs[MULTI_TM];                                           \
                const int16_t *abs_[MULTI_TM];                                         \
                for (int t = 0; t < m; t++) {                                          \
                    ads[t] = ad[t * nblk + blk];                                       \
                    aqs[t] = aq + (size_t)t * nblk * 256 + blk * 256;                  \
                    abs_[t] = ab + (size_t)t * nblk * 16 + blk * 16;                   \
                }                                                                       \
                BLK(wrow + blk * (BB), ads, aqs, abs_, blk_out, m);                       \
                for (int t = 0; t < m; t++) sumf[t] += blk_out[t];                     \
            }                                                                          \
            for (int t = 0; t < m; t++) y[t * n_out + r] = (FINAL) * sumf[t];          \
        }                                                                              \
    }

/* ============================================================ Step 2 dense
 * Q6_K / Q5_K (Q8_K activations) + Q8_0 (Q8_0 activations).
 *
 * Core trick (Q6_K/Q5_K): matmul.rs folds each 16-element group (Q6_K) /
 * 32-element group (Q5_K) into an 8-lane aux32[l], l = position mod 8,
 * weighted by that group's scale, then sums[l] += d*aux32[l] per block.
 * A dpwssd lane sums TWO adjacent i16 products, so both operands are
 * byte-permuted (vpermb, pair pattern [0,8,1,9,...]) so adjacent pairs are
 * (pos l, pos l+8) of the same group: the pair sum is exactly the two
 * aux32[l] contributions of that group, one dpwssd + one scale multiply.
 * The activation is pre-permuted once per call into i16 (act_perm) and
 * reused for every row; weights are decoded on the fly. All integer work
 * is exact (products <= 127*32, aux32 <= ~8e6 << 2^31), and the f32 fold
 * keeps an 8-lane sums vector accumulated in block order, reduced
 * sequentially at the end — bit-identical to matmul.rs. Q6_K values are
 * raw6-32 (subtract 32 after nibble/2-bit assembly); Q5_K values are
 * nibble + 16*qh_bit (0..31, no offset). Q8_0 is a plain 32-byte dpwssd
 * pair-sum + reduce per block. */
#define BN_FMT_Q5_K 13
#define BN_FMT_Q6_K 14
#define BN_FMT_Q8_0 8

/* Pair-permutation index for 32 bytes: output [0,8,1,9,...,7,15,
 * 16,24,17,25,...,23,31] (two 16-element groups, pairs (l, l+8)). */
static _Alignas(32) const int8_t k_pair_perm[32] = {
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
    16, 24, 17, 25, 18, 26, 19, 27, 20, 28, 21, 29, 22, 30, 23, 31,
};


/* MSVC immintrin has no _mm256_{slli,srli}_epi8: byte shifts via epi16
 * shifts masked to the low byte of each 16-bit lane (pre-mask kills the
 * neighbouring byte for right shifts). */
static inline __m256i shl8(__m256i v, int k) {
    return _mm256_and_si256(_mm256_slli_epi16(v, k), _mm256_set1_epi8((char)0xff));
}
static inline __m256i shr8(__m256i v, int k) {
    __m256i m = _mm256_set1_epi8((char)0xff);
    return _mm256_and_si256(_mm256_srli_epi16(_mm256_and_si256(v, m), k), m);
}

/* Build the permuted i16 activation for one Q8_K block set: perm[i16
 * index] is pair-ordered (group g at perm+16g, order [l, l+8]). */
static void build_act_perm(const int8_t *aq, int16_t *perm, size_t nblk) {
    __m256i idx = _mm256_loadu_si256((const __m256i *)k_pair_perm);
    for (size_t b = 0; b < nblk; b++) {
        for (int c = 0; c < 8; c++) {
            __m256i v = _mm256_permutexvar_epi8(
                idx, _mm256_loadu_si256((const __m256i *)(aq + b * 256 + c * 32)));
            _mm256_storeu_si256((__m256i *)(perm + b * 256 + c * 32),
                                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v)));
            _mm256_storeu_si256((__m256i *)(perm + b * 256 + c * 32 + 16),
                                _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1)));
        }
    }
}

/* One Q6_K super-block -> aux32[8] (i32 lanes). scales are i8 @ wb+192. */
static inline __m512i dense_blk_q6k_aux32(const uint8_t *wb,
                                          const int16_t *act_perm) {
    __m256i idx = _mm256_loadu_si256((const __m256i *)k_pair_perm);
    __m256i m15 = _mm256_set1_epi8(0x0f);
    __m256i m3 = _mm256_set1_epi8(0x03);
    __m256i c32 = _mm256_set1_epi8(32);
    __m512i aux32 = _mm512_setzero_si512();
    for (int seg = 0; seg < 2; seg++) {
        __m512i ql = _mm512_loadu_si512(wb + seg * 64);
        __m256i ql_lo = _mm512_castsi512_si256(ql);
        __m256i ql_hi = _mm512_extracti32x8_epi32(ql, 1);
        __m256i qh = _mm256_loadu_si256((const __m256i *)(wb + 128 + seg * 32));
        /* A0..A3: 32-byte aux vectors for positions 0..31, 32..63, 64..95,
         * 96..127 of the 128-element chunk (scalar decode loop order). */
        __m256i A0 = _mm256_or_si256(_mm256_and_si256(ql_lo, m15),
                                     shl8(_mm256_and_si256(qh, m3), 4));
        __m256i A1 = _mm256_or_si256(_mm256_and_si256(ql_hi, m15),
                                     shl8(
                                         _mm256_and_si256(shr8(qh, 2), m3), 4));
        __m256i A2 = _mm256_or_si256(_mm256_and_si256(shr8(ql_lo, 4), m15),
                                     shl8(
                                         _mm256_and_si256(shr8(qh, 4), m3), 4));
        __m256i A3 = _mm256_or_si256(_mm256_and_si256(shr8(ql_hi, 4), m15),
                                     shl8(
                                         _mm256_and_si256(shr8(qh, 6), m3), 4));
        __m256i As[4] = { A0, A1, A2, A3 };
        for (int a = 0; a < 4; a++) {
            __m256i p = _mm256_permutexvar_epi8(
                idx, _mm256_sub_epi8(As[a], c32)); /* raw6-32, sign-extended below */
            for (int h = 0; h < 2; h++) {
                int grp = seg * 8 + a * 2 + h;
                __m256i g = _mm256_cvtepi8_epi16(
                    h == 0 ? _mm256_castsi256_si128(p) : _mm256_extracti128_si256(p, 1));
                __m256i act = _mm256_loadu_si256((const __m256i *)(act_perm + grp * 16));
                __m256i R = _mm256_dpwssd_epi32(_mm256_setzero_si256(), g, act);
                /* dpwssd lane l = term_l + term_{l+8} of this group */
                __m256i scaled = _mm256_mullo_epi32(
                    R, _mm256_set1_epi32((int32_t)(int8_t)wb[192 + grp]));
                aux32 = _mm512_add_epi32(
                    aux32, _mm512_castsi256_si512(scaled));
            }
        }
    }
    return aux32;
}

/* Q5_K scale/min unpack: matmul.rs unpack_k_scales (utmp dance), exact. */
static inline void unpack_k_scales_dense(const uint8_t *s12, uint8_t scales[8],
                                         uint8_t mins[8]) {
    const uint32_t KM1 = 0x3f3f3f3fu, KM2 = 0x0f0f0f0fu, KM3 = 0x03030303u;
    uint32_t ut[4];
    ut[0] = ld32(s12);
    ut[1] = ld32(s12 + 4);
    ut[2] = ld32(s12 + 8);
    ut[3] = ((ut[2] >> 4) & KM2) | (((ut[1] >> 6) & KM3) << 4);
    uint32_t uaux = ut[1] & KM1;
    ut[1] = (ut[2] & KM2) | (((ut[0] >> 6) & KM3) << 4);
    ut[2] = uaux;
    ut[0] &= KM1;
    uint8_t bytes[16];
    for (int i = 0; i < 4; i++) {
        bytes[4 * i + 0] = (uint8_t)ut[i];
        bytes[4 * i + 1] = (uint8_t)(ut[i] >> 8);
        bytes[4 * i + 2] = (uint8_t)(ut[i] >> 16);
        bytes[4 * i + 3] = (uint8_t)(ut[i] >> 24);
    }
    for (int i = 0; i < 8; i++) {
        scales[i] = bytes[i];
        mins[i] = bytes[8 + i];
    }
}

/* One Q5_K super-block -> aux32[8] (i32 lanes), given unpacked scales. */
static inline __m512i dense_blk_q5k_aux32(const uint8_t *wb,
                                          const int16_t *act_perm,
                                          const uint8_t *scales) {
    __m256i idx = _mm256_loadu_si256((const __m256i *)k_pair_perm);
    __m256i m15 = _mm256_set1_epi8(0x0f);
    __m512i aux32 = _mm512_setzero_si512();
    for (int seg = 0; seg < 4; seg++) {
        __m256i q4 = _mm256_loadu_si256((const __m256i *)(wb + 48 + seg * 32));
        /* qh does NOT advance per seg (scalar: hm[l] fixed, m cycles) */
        __m256i qh = _mm256_loadu_si256((const __m256i *)(wb + 16));
        int s = 2 * seg;
        __m256i lo = _mm256_or_si256(
            _mm256_and_si256(q4, m15),
            shl8(_mm256_and_si256(shr8(qh, s), _mm256_set1_epi8(1)), 4));
        __m256i hi = _mm256_or_si256(
            _mm256_and_si256(shr8(q4, 4), m15),
            shl8(_mm256_and_si256(shr8(qh, s + 1), _mm256_set1_epi8(1)), 4));
        __m256i halves[2] = { lo, hi };
        for (int h = 0; h < 2; h++) {
            int grp = seg * 2 + h;
            __m256i p = _mm256_permutexvar_epi8(idx, halves[h]);
            for (int k = 0; k < 2; k++) {
                __m256i g = _mm256_cvtepi8_epi16(
                    k == 0 ? _mm256_castsi256_si128(p) : _mm256_extracti128_si256(p, 1));
                __m256i act = _mm256_loadu_si256((const __m256i *)(act_perm + grp * 32 + k * 16));
                __m256i R = _mm256_dpwssd_epi32(_mm256_setzero_si256(), g, act);
                __m256i scaled = _mm256_mullo_epi32(
                    R, _mm256_set1_epi32((int32_t)scales[grp]));
                aux32 = _mm512_add_epi32(aux32, _mm512_castsi256_si512(scaled));
            }
        }
    }
    return aux32;
}

static void dense_rows_q6k(const uint8_t *w, const float *act_d,
                           const int16_t *act_perm, float *y,
                           size_t n_out, size_t nblk) {
    const size_t rb = 210 * nblk;
    for (size_t r = 0; r < n_out; r++) {
        const uint8_t *wrow = w + r * rb;
        __m512 sums = _mm512_setzero_ps();
        for (size_t blk = 0; blk < nblk; blk++) {
            const uint8_t *wb = wrow + blk * 210;
            float d = bn_fp16_to_f32(ld16(wb + 208)) * act_d[blk];
            __m512i a32 = dense_blk_q6k_aux32(wb, act_perm + blk * 256);
            sums = _mm512_add_ps(sums, _mm512_mul_ps(
                _mm512_cvtepi32_ps(a32), _mm512_set1_ps(d)));
        }
        float sv[8];
        _mm512_storeu_ps(sv, sums);
        float sumf = 0.0f;
        for (int l = 0; l < 8; l++) sumf += sv[l];
        y[r] = sumf;
    }
}

static void dense_rows_q5k(const uint8_t *w, const float *act_d,
                           const int16_t *act_perm, const int16_t *act_bsums,
                           float *y, size_t n_out, size_t nblk) {
    const size_t rb = 176 * nblk;
    for (size_t r = 0; r < n_out; r++) {
        const uint8_t *wrow = w + r * rb;
        __m512 sums = _mm512_setzero_ps();
        float sumf = 0.0f;
        for (size_t blk = 0; blk < nblk; blk++) {
            const uint8_t *wb = wrow + blk * 176;
            uint8_t scales[8], mins[8];
            unpack_k_scales_dense(wb + 4, scales, mins);
            int32_t sumi = 0;
            const int16_t *ab = act_bsums + blk * 16;
            for (int j = 0; j < 16; j++) sumi += (int32_t)ab[j] * (int32_t)mins[j / 2];
            float d = bn_fp16_to_f32(ld16(wb)) * act_d[blk];
            __m512i a32 = dense_blk_q5k_aux32(wb, act_perm + blk * 256, scales);
            sums = _mm512_add_ps(sums, _mm512_mul_ps(
                _mm512_cvtepi32_ps(a32), _mm512_set1_ps(d)));
            float dmin = bn_fp16_to_f32(ld16(wb + 2)) * act_d[blk];
            sumf -= dmin * (float)sumi;
        }
        float sv[8];
        _mm512_storeu_ps(sv, sums);
        for (int l = 0; l < 8; l++) sumf += sv[l];
        y[r] = sumf;
    }
}

static inline float dense_blk_q8_0(const uint8_t *wb, uint16_t act_d_bits,
                                   const int8_t *aq) {
    __m256i w = _mm256_loadu_si256((const __m256i *)(wb + 2));
    __m256i a = _mm256_loadu_si256((const __m256i *)aq);
    __m256i R = _mm256_add_epi32(
        _mm256_dpwssd_epi32(_mm256_setzero_si256(),
                            _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w)),
                            _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a))),
        _mm256_dpwssd_epi32(_mm256_setzero_si256(),
                            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1)),
                            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a, 1))));
    int32_t sumi = _mm512_reduce_add_epi32(_mm512_castsi256_si512(R));
    float dw = bn_fp16_to_f32(ld16(wb));
    float da = bn_fp16_to_f32(act_d_bits);
    return (float)sumi * (dw * da);
}

static void dense_rows_q8_0(const uint8_t *w, const uint16_t *act_d,
                            const int8_t *act_qs, float *y,
                            size_t n_out, size_t nblk32) {
    const size_t rb = 34 * nblk32;
    for (size_t r = 0; r < n_out; r++) {
        const uint8_t *wrow = w + r * rb;
        float sumf = 0.0f;
        for (size_t blk = 0; blk < nblk32; blk++) {
            sumf += dense_blk_q8_0(wrow + blk * 34, act_d[blk],
                                   act_qs + blk * 32);
        }
        y[r] = sumf;
    }
}

int bn_q8k_dense_gemv(int fmt, const uint8_t *w, size_t w_len,
                      const float *act_d, const int8_t *act_qs,
                      const int16_t *act_bsums, float *y,
                      size_t n_out, size_t n_in) {
    t_err[0] = '\0';
    int bb = (fmt == BN_FMT_Q6_K) ? 210 : (fmt == BN_FMT_Q5_K) ? 176 : 0;
    if (!validate(w, w_len, act_d, act_qs, act_bsums, y, n_out, n_in, bb))
        return -1;
    size_t nblk = n_in / 256;
    int16_t *perm = (int16_t *)malloc(nblk * 256 * sizeof(int16_t));
    if (!perm) { set_err("act perm scratch allocation failed"); return -1; }
    build_act_perm(act_qs, perm, nblk);
    if (fmt == BN_FMT_Q6_K) {
        dense_rows_q6k(w, act_d, perm, y, n_out, nblk);
    } else {
        dense_rows_q5k(w, act_d, perm, act_bsums, y, n_out, nblk);
    }
    free(perm);
    return 0;
}

int bn_q8k_dense_gemv_q8_0(const uint8_t *w, size_t w_len,
                           const uint16_t *act_d, const int8_t *act_qs,
                           float *y, size_t n_out, size_t n_in) {
    t_err[0] = '\0';
    if (!w || !act_d || !act_qs || !y) { set_err("null buffer"); return -1; }
    if (n_in == 0 || (n_in % 32) != 0) {
        set_err("n_in must be a positive multiple of 32"); return -1;
    }
    if (n_out == 0) { set_err("n_out must be > 0"); return -1; }
    if (w_len != n_out * (n_in / 32) * 34) {
        set_err("w_len != n_out * (n_in/32) * 34"); return -1;
    }
    dense_rows_q8_0(w, act_d, act_qs, y, n_out, n_in / 32);
    return 0;
}

/* ------------------------------------------------------------- row drivers
 * Per-row: sequential block fold (the scalar's order). Formats whose scalar
 * code has a final `0.125*`/`0.25*` scale get it; IQ1_S/Q2_K fold entirely
 * per block (FINAL = 1.0f would be a no-op multiply — use the plain driver
 * to keep the output literally `sumf`). */

#define BN_Q8K_GEMV_ROWS(FNAME, BLK, BB, FINAL)                                   \
    static void FNAME(const uint8_t *w, const float *ad, const int8_t *aq,       \
                      const int16_t *ab, float *y, size_t n_out, size_t nblk) {  \
        const size_t rb = (BB) * nblk;                                            \
        for (size_t r = 0; r < n_out; r++) {                                      \
            const uint8_t *wrow = w + r * rb;                                     \
            float sumf = 0.0f;                                                    \
            for (size_t blk = 0; blk < nblk; blk++)                               \
                sumf += BLK(wrow + blk * (BB), ad[blk], aq + blk * 256,           \
                            ab + blk * 16);                                       \
            y[r] = (FINAL) * sumf;                                                \
        }                                                                         \
    }

#define BN_Q8K_GEMV_ROWS_PLAIN(FNAME, BLK, BB)                                    \
    static void FNAME(const uint8_t *w, const float *ad, const int8_t *aq,       \
                      const int16_t *ab, float *y, size_t n_out, size_t nblk) {  \
        const size_t rb = (BB) * nblk;                                            \
        for (size_t r = 0; r < n_out; r++) {                                      \
            const uint8_t *wrow = w + r * rb;                                     \
            float sumf = 0.0f;                                                    \
            for (size_t blk = 0; blk < nblk; blk++)                               \
                sumf += BLK(wrow + blk * (BB), ad[blk], aq + blk * 256,           \
                            ab + blk * 16);                                       \
            y[r] = sumf;                                                          \
        }                                                                         \
    }

BN_Q8K_GEMV_ROWS(gemv_iq2_s,    q8k_blk_iq2_s,    82, 0.125f)
BN_Q8K_GEMV_ROWS(gemv_iq2_xxs,  q8k_blk_iq2_xxs,  66, 0.125f)
BN_Q8K_GEMV_ROWS(gemv_iq2_xs,   q8k_blk_iq2_xs,   74, 0.125f)
BN_Q8K_GEMV_ROWS(gemv_iq3_xxs,  q8k_blk_iq3_xxs,  98, 0.25f)
BN_Q8K_GEMV_ROWS_PLAIN(gemv_iq1_s, q8k_blk_iq1_s, 50)
BN_Q8K_GEMV_ROWS_PLAIN(gemv_q2_k,  q8k_blk_q2_k,  84)

/* ------------------------------------------------------------- validation */

static int validate(const uint8_t *w, size_t w_len, const float *ad,
                    const int8_t *aq, const int16_t *ab, float *y,
                    size_t n_out, size_t n_in, int bb) {
    if (bb == 0) { set_err("unsupported quant fmt"); return 0; }
    if (!w || !ad || !aq || !ab || !y) { set_err("null buffer"); return 0; }
    if (n_in == 0 || (n_in % 256) != 0) {
        set_err("n_in must be a positive multiple of 256"); return 0;
    }
    if (n_out == 0) { set_err("n_out must be > 0"); return 0; }
    size_t nblk = n_in / 256;
    size_t row_bytes = nblk * (size_t)bb;
    if (w_len != n_out * row_bytes) { set_err("w_len != n_out * row_bytes"); return 0; }
    return 1;
}

BN_Q8K_GEMV_ROWS_MULTI_STRIDED(gemv_multi_iq2_s,    q8k_blk_iq2_s_multi,    82, 0.125f)
BN_Q8K_GEMV_ROWS_MULTI_STRIDED(gemv_multi_iq2_xxs,  q8k_blk_iq2_xxs_multi,  66, 0.125f)
BN_Q8K_GEMV_ROWS_MULTI_STRIDED(gemv_multi_iq2_xs,   q8k_blk_iq2_xs_multi,   74, 0.125f)
BN_Q8K_GEMV_ROWS_MULTI_STRIDED(gemv_multi_iq3_xxs,  q8k_blk_iq3_xxs_multi,  98, 0.25f)
BN_Q8K_GEMV_ROWS_MULTI_STRIDED(gemv_multi_iq1_s,    q8k_blk_iq1_s_multi,    50, 1.0f)
BN_Q8K_GEMV_ROWS_MULTI_STRIDED(gemv_multi_q2_k,     q8k_blk_q2_k_multi,     84, 1.0f)

/* ------------------------------------------------ Pass 3F dequant-once GEMM
 * Relaxed-fold, FP32 activations (no Q8_K activation quantization).
 * MR=32 rows x KC=256 (one super-block) weight panel, dequantized ONCE
 * into panel[k*MR + r] (row-contiguous per k), then consumed by a
 * vertical AVX-512 vfmadd231ps micro-kernel over NR<=8 token strips:
 * one __m512 accumulator per (token, 16-row half), activation broadcast
 * via vbroadcastss. No horizontal reductions inside the K loop; the
 * panel (32 KiB) is L1/L2-resident for all NR tokens. Dequantization
 * mirrors dequant.rs one-for-one (same grid tables, fp16->f32, op
 * order) into a 256-float row temp, then transposes into the panel.
 * Numerics are relaxed (FMA reorder vs the bit-exact TM=8 path).
 * BF16 probe: `_mm512_dpbf16_ps` (3-arg __m512bh form) compiles cleanly
 * under cl /arch:AVX512 (verified 2026-12-28); the FP32 path below is
 * shipped as primary because BF16 activation rounding risks the
 * cos>=0.9999 / rel_l2<1e-3 gate on the down projection. */

/* Pass 3F vectorized dequantizers: mirror bn_kernels.c (f32 grid tables,
 * signbit XOR) into a 256-float row buffer. Grid values are exact small
 * integers as f32, so this is bit-identical to dequant.rs for the weight
 * values (relaxed only in the downstream FMA accumulation). */
static inline void gemm_store8_signed(float *out, __m256 mag, unsigned signs) {
    __m256i sb = _mm256_loadu_si256((const __m256i *)&bn_signbit_i32[signs * 8]);
    _mm256_storeu_ps(out, _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(mag), sb)));
}

static inline void deq_gemm_iq2_xxs(const uint8_t *blk, float *out) {
    float d = bn_fp16_to_f32(ld16(blk));
    const uint8_t *qs = blk + 2;
    size_t o = 0;
    for (int ib32 = 0; ib32 < 8; ib32++) {
        const uint8_t *b = qs + 8 * ib32;
        uint32_t aux = ld32(b + 4);
        float db = d * (0.5f + (float)(aux >> 28)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            __m256 gv = _mm256_loadu_ps(&bn_iq2xxs_grid_f32[b[l] * 8]);
            gemm_store8_signed(out + o, _mm256_mul_ps(gv, _mm256_set1_ps(db)),
                               bn_ksigns_iq2xs[(aux >> (7 * l)) & 127]);
            o += 8;
        }
    }
}

static inline void deq_gemm_iq2_xs(const uint8_t *blk, float *out) {
    float d = bn_fp16_to_f32(ld16(blk));
    const uint8_t *qs = blk + 2;
    const uint8_t *sc = blk + 66;
    size_t o = 0;
    for (int ib32 = 0; ib32 < 8; ib32++) {
        float db0 = d * (0.5f + (float)(sc[ib32] & 0xF)) * 0.25f;
        float db1 = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            uint16_t v = ld16(qs + 2 * (4 * ib32 + l));
            __m256 gv = _mm256_loadu_ps(&bn_iq2xs_grid_f32[(v & 511u) * 8]);
            gemm_store8_signed(out + o, _mm256_mul_ps(gv, _mm256_set1_ps((l < 2) ? db0 : db1)),
                               bn_ksigns_iq2xs[v >> 9]);
            o += 8;
        }
    }
}

static inline void deq_gemm_iq2_s(const uint8_t *blk, float *out) {
    float d = bn_fp16_to_f32(ld16(blk));
    const uint8_t *qs = blk + 2;
    const uint8_t *qh = blk + 66;
    const uint8_t *sc = blk + 74;
    size_t o = 0;
    for (int ib32 = 0; ib32 < 8; ib32++) {
        float db0 = d * (0.5f + (float)(sc[ib32] & 0xF)) * 0.25f;
        float db1 = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
        const uint8_t *signs = qs + 32;
        for (int l = 0; l < 4; l++) {
            unsigned gidx = (unsigned)qs[4 * ib32 + l]
                          | ((((unsigned)qh[ib32]) << (8 - 2 * l)) & 0x300u);
            __m256 gv = _mm256_loadu_ps(&bn_iq2s_grid_f32[gidx * 8]);
            gemm_store8_signed(out + o, _mm256_mul_ps(gv, _mm256_set1_ps((l < 2) ? db0 : db1)),
                               signs[4 * ib32 + l]);
            o += 8;
        }
    }
}

static inline void deq_gemm_iq3_xxs(const uint8_t *blk, float *out) {
    float d = bn_fp16_to_f32(ld16(blk));
    const uint8_t *qs = blk + 2;
    const uint8_t *ss = qs + 64;
    size_t o = 0;
    for (int ib32 = 0; ib32 < 8; ib32++) {
        uint32_t aux = ld32(ss + 4 * ib32);
        float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; l++) {
            __m128 gv1 = _mm_loadu_ps(&bn_iq3xxs_grid_f32[qs[8 * ib32 + 2 * l] * 4]);
            __m128 gv2 = _mm_loadu_ps(&bn_iq3xxs_grid_f32[qs[8 * ib32 + 2 * l + 1] * 4]);
            __m256 gv = _mm256_insertf128_ps(_mm256_castps128_ps256(gv1), gv2, 1);
            gemm_store8_signed(out + o, _mm256_mul_ps(gv, _mm256_set1_ps(db)),
                               bn_ksigns_iq2xs[(aux >> (7 * l)) & 127]);
            o += 8;
        }
    }
}

static inline void deq_gemm_iq1_s(const uint8_t *blk, float *out) {
    float d = bn_fp16_to_f32(ld16(blk));
    const uint8_t *qs = blk + 2;
    const uint8_t *qh = blk + 34;
    size_t o = 0;
    for (int ib = 0; ib < 8; ib++) {
        uint16_t qhv = ld16(qh + 2 * ib);
        float dl = d * (float)(2 * ((qhv >> 12) & 7) + 1);
        float delta = (qhv & 0x8000u) ? -0.125f : 0.125f;
        __m256 dv = _mm256_set1_ps(delta);
        __m256 dlv = _mm256_set1_ps(dl);
        for (int l = 0; l < 4; l++) {
            unsigned gidx = (unsigned)qs[4 * ib + l] | ((((unsigned)((qhv >> (3 * l)) & 7)) << 8));
            __m256 gv = _mm256_loadu_ps(&bn_iq1s_grid_f32[gidx * 8]);
            _mm256_storeu_ps(out + o, _mm256_mul_ps(_mm256_add_ps(gv, dv), dlv));
            o += 8;
        }
    }
}

static inline void deq_gemm_q2_k(const uint8_t *blk, float *out) {
    float d = bn_fp16_to_f32(ld16(blk + 80));
    float dmin = bn_fp16_to_f32(ld16(blk + 82));
    const uint8_t *scales = blk;
    const uint8_t *qs = blk + 16;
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
                _mm512_storeu_ps(out + o, _mm512_sub_ps(_mm512_mul_ps(vf, _mm512_set1_ps(dl)),
                                                         _mm512_set1_ps(ml)));
                o += 16;
            }
            shift += 2;
            shifv = _mm512_set1_epi32((int)shift);
        }
    }
}

static inline void deq_gemm_block(int fmt, const uint8_t *blk, float *out) {
    switch (fmt) {
        case BN_FMT_IQ2_XXS: deq_gemm_iq2_xxs(blk, out); break;
        case BN_FMT_IQ2_XS:  deq_gemm_iq2_xs(blk, out); break;
        case BN_FMT_IQ2_S:   deq_gemm_iq2_s(blk, out); break;
        case BN_FMT_IQ3_XXS: deq_gemm_iq3_xxs(blk, out); break;
        case BN_FMT_IQ1_S:   deq_gemm_iq1_s(blk, out); break;
        case BN_FMT_Q2_K:    deq_gemm_q2_k(blk, out); break;
        default: break;
    }
}

#define BN_GEMM_MR 32
#define BN_GEMM_KC 256
#define BN_GEMM_NR 8


/* Token-strip microkernels, one per strip size 1..8: named __m512
 * accumulators (no array indexing) so the K loop keeps all 2*n
 * accumulators + 2 weight vectors in registers — zero ZMM spills.
 * Activation base pointers are precomputed outside the K loop.
 * When `accum` != 0, accumulators are seeded from the current y values
 * (multi-block n_in: this is block blk>0's partial); else zeroed. */

static void gemm_strip_n1(const float *panel, const float *acts, float *y,
                       size_t r0, int t0, size_t n_in, size_t n_out,
                       int accum, size_t k0) {
    __m512 a00, a01;
    a00 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0) : _mm512_setzero_ps();
    a01 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16) : _mm512_setzero_ps();
    const float *x0 = acts + (size_t)(t0 + 0) * n_in + k0;
    for (size_t k = 0; k < BN_GEMM_KC; k++) {
        __m512 w0 = _mm512_loadu_ps(panel + k * BN_GEMM_MR);
        __m512 w1 = _mm512_loadu_ps(panel + k * BN_GEMM_MR + 16);
        a00 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w0, a00);
        a01 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w1, a01);
    }
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0, a00);
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16, a01);
}

static void gemm_strip_n2(const float *panel, const float *acts, float *y,
                       size_t r0, int t0, size_t n_in, size_t n_out,
                       int accum, size_t k0) {
    __m512 a00, a01;
    __m512 a10, a11;
    a00 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0) : _mm512_setzero_ps();
    a01 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16) : _mm512_setzero_ps();
    a10 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0) : _mm512_setzero_ps();
    a11 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16) : _mm512_setzero_ps();
    const float *x0 = acts + (size_t)(t0 + 0) * n_in + k0;
    const float *x1 = acts + (size_t)(t0 + 1) * n_in + k0;
    for (size_t k = 0; k < BN_GEMM_KC; k++) {
        __m512 w0 = _mm512_loadu_ps(panel + k * BN_GEMM_MR);
        __m512 w1 = _mm512_loadu_ps(panel + k * BN_GEMM_MR + 16);
        a00 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w0, a00);
        a01 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w1, a01);
        a10 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w0, a10);
        a11 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w1, a11);
    }
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0, a00);
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16, a01);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0, a10);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16, a11);
}

static void gemm_strip_n3(const float *panel, const float *acts, float *y,
                       size_t r0, int t0, size_t n_in, size_t n_out,
                       int accum, size_t k0) {
    __m512 a00, a01;
    __m512 a10, a11;
    __m512 a20, a21;
    a00 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0) : _mm512_setzero_ps();
    a01 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16) : _mm512_setzero_ps();
    a10 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0) : _mm512_setzero_ps();
    a11 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16) : _mm512_setzero_ps();
    a20 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 2) * n_out + r0) : _mm512_setzero_ps();
    a21 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 2) * n_out + r0 + 16) : _mm512_setzero_ps();
    const float *x0 = acts + (size_t)(t0 + 0) * n_in + k0;
    const float *x1 = acts + (size_t)(t0 + 1) * n_in + k0;
    const float *x2 = acts + (size_t)(t0 + 2) * n_in + k0;
    for (size_t k = 0; k < BN_GEMM_KC; k++) {
        __m512 w0 = _mm512_loadu_ps(panel + k * BN_GEMM_MR);
        __m512 w1 = _mm512_loadu_ps(panel + k * BN_GEMM_MR + 16);
        a00 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w0, a00);
        a01 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w1, a01);
        a10 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w0, a10);
        a11 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w1, a11);
        a20 = _mm512_fmadd_ps(_mm512_set1_ps(x2[k]), w0, a20);
        a21 = _mm512_fmadd_ps(_mm512_set1_ps(x2[k]), w1, a21);
    }
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0, a00);
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16, a01);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0, a10);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16, a11);
    _mm512_storeu_ps(y + (size_t)(t0 + 2) * n_out + r0, a20);
    _mm512_storeu_ps(y + (size_t)(t0 + 2) * n_out + r0 + 16, a21);
}

static void gemm_strip_n4(const float *panel, const float *acts, float *y,
                       size_t r0, int t0, size_t n_in, size_t n_out,
                       int accum, size_t k0) {
    __m512 a00, a01;
    __m512 a10, a11;
    __m512 a20, a21;
    __m512 a30, a31;
    a00 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0) : _mm512_setzero_ps();
    a01 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16) : _mm512_setzero_ps();
    a10 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0) : _mm512_setzero_ps();
    a11 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16) : _mm512_setzero_ps();
    a20 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 2) * n_out + r0) : _mm512_setzero_ps();
    a21 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 2) * n_out + r0 + 16) : _mm512_setzero_ps();
    a30 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 3) * n_out + r0) : _mm512_setzero_ps();
    a31 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 3) * n_out + r0 + 16) : _mm512_setzero_ps();
    const float *x0 = acts + (size_t)(t0 + 0) * n_in + k0;
    const float *x1 = acts + (size_t)(t0 + 1) * n_in + k0;
    const float *x2 = acts + (size_t)(t0 + 2) * n_in + k0;
    const float *x3 = acts + (size_t)(t0 + 3) * n_in + k0;
    for (size_t k = 0; k < BN_GEMM_KC; k++) {
        __m512 w0 = _mm512_loadu_ps(panel + k * BN_GEMM_MR);
        __m512 w1 = _mm512_loadu_ps(panel + k * BN_GEMM_MR + 16);
        a00 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w0, a00);
        a01 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w1, a01);
        a10 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w0, a10);
        a11 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w1, a11);
        a20 = _mm512_fmadd_ps(_mm512_set1_ps(x2[k]), w0, a20);
        a21 = _mm512_fmadd_ps(_mm512_set1_ps(x2[k]), w1, a21);
        a30 = _mm512_fmadd_ps(_mm512_set1_ps(x3[k]), w0, a30);
        a31 = _mm512_fmadd_ps(_mm512_set1_ps(x3[k]), w1, a31);
    }
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0, a00);
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16, a01);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0, a10);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16, a11);
    _mm512_storeu_ps(y + (size_t)(t0 + 2) * n_out + r0, a20);
    _mm512_storeu_ps(y + (size_t)(t0 + 2) * n_out + r0 + 16, a21);
    _mm512_storeu_ps(y + (size_t)(t0 + 3) * n_out + r0, a30);
    _mm512_storeu_ps(y + (size_t)(t0 + 3) * n_out + r0 + 16, a31);
}

static void gemm_strip_n5(const float *panel, const float *acts, float *y,
                       size_t r0, int t0, size_t n_in, size_t n_out,
                       int accum, size_t k0) {
    __m512 a00, a01;
    __m512 a10, a11;
    __m512 a20, a21;
    __m512 a30, a31;
    __m512 a40, a41;
    a00 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0) : _mm512_setzero_ps();
    a01 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16) : _mm512_setzero_ps();
    a10 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0) : _mm512_setzero_ps();
    a11 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16) : _mm512_setzero_ps();
    a20 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 2) * n_out + r0) : _mm512_setzero_ps();
    a21 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 2) * n_out + r0 + 16) : _mm512_setzero_ps();
    a30 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 3) * n_out + r0) : _mm512_setzero_ps();
    a31 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 3) * n_out + r0 + 16) : _mm512_setzero_ps();
    a40 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 4) * n_out + r0) : _mm512_setzero_ps();
    a41 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 4) * n_out + r0 + 16) : _mm512_setzero_ps();
    const float *x0 = acts + (size_t)(t0 + 0) * n_in + k0;
    const float *x1 = acts + (size_t)(t0 + 1) * n_in + k0;
    const float *x2 = acts + (size_t)(t0 + 2) * n_in + k0;
    const float *x3 = acts + (size_t)(t0 + 3) * n_in + k0;
    const float *x4 = acts + (size_t)(t0 + 4) * n_in + k0;
    for (size_t k = 0; k < BN_GEMM_KC; k++) {
        __m512 w0 = _mm512_loadu_ps(panel + k * BN_GEMM_MR);
        __m512 w1 = _mm512_loadu_ps(panel + k * BN_GEMM_MR + 16);
        a00 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w0, a00);
        a01 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w1, a01);
        a10 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w0, a10);
        a11 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w1, a11);
        a20 = _mm512_fmadd_ps(_mm512_set1_ps(x2[k]), w0, a20);
        a21 = _mm512_fmadd_ps(_mm512_set1_ps(x2[k]), w1, a21);
        a30 = _mm512_fmadd_ps(_mm512_set1_ps(x3[k]), w0, a30);
        a31 = _mm512_fmadd_ps(_mm512_set1_ps(x3[k]), w1, a31);
        a40 = _mm512_fmadd_ps(_mm512_set1_ps(x4[k]), w0, a40);
        a41 = _mm512_fmadd_ps(_mm512_set1_ps(x4[k]), w1, a41);
    }
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0, a00);
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16, a01);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0, a10);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16, a11);
    _mm512_storeu_ps(y + (size_t)(t0 + 2) * n_out + r0, a20);
    _mm512_storeu_ps(y + (size_t)(t0 + 2) * n_out + r0 + 16, a21);
    _mm512_storeu_ps(y + (size_t)(t0 + 3) * n_out + r0, a30);
    _mm512_storeu_ps(y + (size_t)(t0 + 3) * n_out + r0 + 16, a31);
    _mm512_storeu_ps(y + (size_t)(t0 + 4) * n_out + r0, a40);
    _mm512_storeu_ps(y + (size_t)(t0 + 4) * n_out + r0 + 16, a41);
}

static void gemm_strip_n6(const float *panel, const float *acts, float *y,
                       size_t r0, int t0, size_t n_in, size_t n_out,
                       int accum, size_t k0) {
    __m512 a00, a01;
    __m512 a10, a11;
    __m512 a20, a21;
    __m512 a30, a31;
    __m512 a40, a41;
    __m512 a50, a51;
    a00 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0) : _mm512_setzero_ps();
    a01 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16) : _mm512_setzero_ps();
    a10 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0) : _mm512_setzero_ps();
    a11 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16) : _mm512_setzero_ps();
    a20 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 2) * n_out + r0) : _mm512_setzero_ps();
    a21 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 2) * n_out + r0 + 16) : _mm512_setzero_ps();
    a30 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 3) * n_out + r0) : _mm512_setzero_ps();
    a31 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 3) * n_out + r0 + 16) : _mm512_setzero_ps();
    a40 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 4) * n_out + r0) : _mm512_setzero_ps();
    a41 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 4) * n_out + r0 + 16) : _mm512_setzero_ps();
    a50 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 5) * n_out + r0) : _mm512_setzero_ps();
    a51 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 5) * n_out + r0 + 16) : _mm512_setzero_ps();
    const float *x0 = acts + (size_t)(t0 + 0) * n_in + k0;
    const float *x1 = acts + (size_t)(t0 + 1) * n_in + k0;
    const float *x2 = acts + (size_t)(t0 + 2) * n_in + k0;
    const float *x3 = acts + (size_t)(t0 + 3) * n_in + k0;
    const float *x4 = acts + (size_t)(t0 + 4) * n_in + k0;
    const float *x5 = acts + (size_t)(t0 + 5) * n_in + k0;
    for (size_t k = 0; k < BN_GEMM_KC; k++) {
        __m512 w0 = _mm512_loadu_ps(panel + k * BN_GEMM_MR);
        __m512 w1 = _mm512_loadu_ps(panel + k * BN_GEMM_MR + 16);
        a00 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w0, a00);
        a01 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w1, a01);
        a10 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w0, a10);
        a11 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w1, a11);
        a20 = _mm512_fmadd_ps(_mm512_set1_ps(x2[k]), w0, a20);
        a21 = _mm512_fmadd_ps(_mm512_set1_ps(x2[k]), w1, a21);
        a30 = _mm512_fmadd_ps(_mm512_set1_ps(x3[k]), w0, a30);
        a31 = _mm512_fmadd_ps(_mm512_set1_ps(x3[k]), w1, a31);
        a40 = _mm512_fmadd_ps(_mm512_set1_ps(x4[k]), w0, a40);
        a41 = _mm512_fmadd_ps(_mm512_set1_ps(x4[k]), w1, a41);
        a50 = _mm512_fmadd_ps(_mm512_set1_ps(x5[k]), w0, a50);
        a51 = _mm512_fmadd_ps(_mm512_set1_ps(x5[k]), w1, a51);
    }
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0, a00);
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16, a01);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0, a10);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16, a11);
    _mm512_storeu_ps(y + (size_t)(t0 + 2) * n_out + r0, a20);
    _mm512_storeu_ps(y + (size_t)(t0 + 2) * n_out + r0 + 16, a21);
    _mm512_storeu_ps(y + (size_t)(t0 + 3) * n_out + r0, a30);
    _mm512_storeu_ps(y + (size_t)(t0 + 3) * n_out + r0 + 16, a31);
    _mm512_storeu_ps(y + (size_t)(t0 + 4) * n_out + r0, a40);
    _mm512_storeu_ps(y + (size_t)(t0 + 4) * n_out + r0 + 16, a41);
    _mm512_storeu_ps(y + (size_t)(t0 + 5) * n_out + r0, a50);
    _mm512_storeu_ps(y + (size_t)(t0 + 5) * n_out + r0 + 16, a51);
}

static void gemm_strip_n7(const float *panel, const float *acts, float *y,
                       size_t r0, int t0, size_t n_in, size_t n_out,
                       int accum, size_t k0) {
    __m512 a00, a01;
    __m512 a10, a11;
    __m512 a20, a21;
    __m512 a30, a31;
    __m512 a40, a41;
    __m512 a50, a51;
    __m512 a60, a61;
    a00 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0) : _mm512_setzero_ps();
    a01 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16) : _mm512_setzero_ps();
    a10 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0) : _mm512_setzero_ps();
    a11 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16) : _mm512_setzero_ps();
    a20 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 2) * n_out + r0) : _mm512_setzero_ps();
    a21 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 2) * n_out + r0 + 16) : _mm512_setzero_ps();
    a30 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 3) * n_out + r0) : _mm512_setzero_ps();
    a31 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 3) * n_out + r0 + 16) : _mm512_setzero_ps();
    a40 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 4) * n_out + r0) : _mm512_setzero_ps();
    a41 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 4) * n_out + r0 + 16) : _mm512_setzero_ps();
    a50 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 5) * n_out + r0) : _mm512_setzero_ps();
    a51 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 5) * n_out + r0 + 16) : _mm512_setzero_ps();
    a60 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 6) * n_out + r0) : _mm512_setzero_ps();
    a61 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 6) * n_out + r0 + 16) : _mm512_setzero_ps();
    const float *x0 = acts + (size_t)(t0 + 0) * n_in + k0;
    const float *x1 = acts + (size_t)(t0 + 1) * n_in + k0;
    const float *x2 = acts + (size_t)(t0 + 2) * n_in + k0;
    const float *x3 = acts + (size_t)(t0 + 3) * n_in + k0;
    const float *x4 = acts + (size_t)(t0 + 4) * n_in + k0;
    const float *x5 = acts + (size_t)(t0 + 5) * n_in + k0;
    const float *x6 = acts + (size_t)(t0 + 6) * n_in + k0;
    for (size_t k = 0; k < BN_GEMM_KC; k++) {
        __m512 w0 = _mm512_loadu_ps(panel + k * BN_GEMM_MR);
        __m512 w1 = _mm512_loadu_ps(panel + k * BN_GEMM_MR + 16);
        a00 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w0, a00);
        a01 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w1, a01);
        a10 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w0, a10);
        a11 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w1, a11);
        a20 = _mm512_fmadd_ps(_mm512_set1_ps(x2[k]), w0, a20);
        a21 = _mm512_fmadd_ps(_mm512_set1_ps(x2[k]), w1, a21);
        a30 = _mm512_fmadd_ps(_mm512_set1_ps(x3[k]), w0, a30);
        a31 = _mm512_fmadd_ps(_mm512_set1_ps(x3[k]), w1, a31);
        a40 = _mm512_fmadd_ps(_mm512_set1_ps(x4[k]), w0, a40);
        a41 = _mm512_fmadd_ps(_mm512_set1_ps(x4[k]), w1, a41);
        a50 = _mm512_fmadd_ps(_mm512_set1_ps(x5[k]), w0, a50);
        a51 = _mm512_fmadd_ps(_mm512_set1_ps(x5[k]), w1, a51);
        a60 = _mm512_fmadd_ps(_mm512_set1_ps(x6[k]), w0, a60);
        a61 = _mm512_fmadd_ps(_mm512_set1_ps(x6[k]), w1, a61);
    }
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0, a00);
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16, a01);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0, a10);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16, a11);
    _mm512_storeu_ps(y + (size_t)(t0 + 2) * n_out + r0, a20);
    _mm512_storeu_ps(y + (size_t)(t0 + 2) * n_out + r0 + 16, a21);
    _mm512_storeu_ps(y + (size_t)(t0 + 3) * n_out + r0, a30);
    _mm512_storeu_ps(y + (size_t)(t0 + 3) * n_out + r0 + 16, a31);
    _mm512_storeu_ps(y + (size_t)(t0 + 4) * n_out + r0, a40);
    _mm512_storeu_ps(y + (size_t)(t0 + 4) * n_out + r0 + 16, a41);
    _mm512_storeu_ps(y + (size_t)(t0 + 5) * n_out + r0, a50);
    _mm512_storeu_ps(y + (size_t)(t0 + 5) * n_out + r0 + 16, a51);
    _mm512_storeu_ps(y + (size_t)(t0 + 6) * n_out + r0, a60);
    _mm512_storeu_ps(y + (size_t)(t0 + 6) * n_out + r0 + 16, a61);
}

static void gemm_strip_n8(const float *panel, const float *acts, float *y,
                       size_t r0, int t0, size_t n_in, size_t n_out,
                       int accum, size_t k0) {
    __m512 a00, a01;
    __m512 a10, a11;
    __m512 a20, a21;
    __m512 a30, a31;
    __m512 a40, a41;
    __m512 a50, a51;
    __m512 a60, a61;
    __m512 a70, a71;
    a00 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0) : _mm512_setzero_ps();
    a01 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16) : _mm512_setzero_ps();
    a10 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0) : _mm512_setzero_ps();
    a11 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16) : _mm512_setzero_ps();
    a20 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 2) * n_out + r0) : _mm512_setzero_ps();
    a21 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 2) * n_out + r0 + 16) : _mm512_setzero_ps();
    a30 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 3) * n_out + r0) : _mm512_setzero_ps();
    a31 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 3) * n_out + r0 + 16) : _mm512_setzero_ps();
    a40 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 4) * n_out + r0) : _mm512_setzero_ps();
    a41 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 4) * n_out + r0 + 16) : _mm512_setzero_ps();
    a50 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 5) * n_out + r0) : _mm512_setzero_ps();
    a51 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 5) * n_out + r0 + 16) : _mm512_setzero_ps();
    a60 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 6) * n_out + r0) : _mm512_setzero_ps();
    a61 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 6) * n_out + r0 + 16) : _mm512_setzero_ps();
    a70 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 7) * n_out + r0) : _mm512_setzero_ps();
    a71 = accum ? _mm512_loadu_ps(y + (size_t)(t0 + 7) * n_out + r0 + 16) : _mm512_setzero_ps();
    const float *x0 = acts + (size_t)(t0 + 0) * n_in + k0;
    const float *x1 = acts + (size_t)(t0 + 1) * n_in + k0;
    const float *x2 = acts + (size_t)(t0 + 2) * n_in + k0;
    const float *x3 = acts + (size_t)(t0 + 3) * n_in + k0;
    const float *x4 = acts + (size_t)(t0 + 4) * n_in + k0;
    const float *x5 = acts + (size_t)(t0 + 5) * n_in + k0;
    const float *x6 = acts + (size_t)(t0 + 6) * n_in + k0;
    const float *x7 = acts + (size_t)(t0 + 7) * n_in + k0;
    for (size_t k = 0; k < BN_GEMM_KC; k++) {
        __m512 w0 = _mm512_loadu_ps(panel + k * BN_GEMM_MR);
        __m512 w1 = _mm512_loadu_ps(panel + k * BN_GEMM_MR + 16);
        a00 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w0, a00);
        a01 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w1, a01);
        a10 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w0, a10);
        a11 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w1, a11);
        a20 = _mm512_fmadd_ps(_mm512_set1_ps(x2[k]), w0, a20);
        a21 = _mm512_fmadd_ps(_mm512_set1_ps(x2[k]), w1, a21);
        a30 = _mm512_fmadd_ps(_mm512_set1_ps(x3[k]), w0, a30);
        a31 = _mm512_fmadd_ps(_mm512_set1_ps(x3[k]), w1, a31);
        a40 = _mm512_fmadd_ps(_mm512_set1_ps(x4[k]), w0, a40);
        a41 = _mm512_fmadd_ps(_mm512_set1_ps(x4[k]), w1, a41);
        a50 = _mm512_fmadd_ps(_mm512_set1_ps(x5[k]), w0, a50);
        a51 = _mm512_fmadd_ps(_mm512_set1_ps(x5[k]), w1, a51);
        a60 = _mm512_fmadd_ps(_mm512_set1_ps(x6[k]), w0, a60);
        a61 = _mm512_fmadd_ps(_mm512_set1_ps(x6[k]), w1, a61);
        a70 = _mm512_fmadd_ps(_mm512_set1_ps(x7[k]), w0, a70);
        a71 = _mm512_fmadd_ps(_mm512_set1_ps(x7[k]), w1, a71);
    }
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0, a00);
    _mm512_storeu_ps(y + (size_t)(t0 + 0) * n_out + r0 + 16, a01);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0, a10);
    _mm512_storeu_ps(y + (size_t)(t0 + 1) * n_out + r0 + 16, a11);
    _mm512_storeu_ps(y + (size_t)(t0 + 2) * n_out + r0, a20);
    _mm512_storeu_ps(y + (size_t)(t0 + 2) * n_out + r0 + 16, a21);
    _mm512_storeu_ps(y + (size_t)(t0 + 3) * n_out + r0, a30);
    _mm512_storeu_ps(y + (size_t)(t0 + 3) * n_out + r0 + 16, a31);
    _mm512_storeu_ps(y + (size_t)(t0 + 4) * n_out + r0, a40);
    _mm512_storeu_ps(y + (size_t)(t0 + 4) * n_out + r0 + 16, a41);
    _mm512_storeu_ps(y + (size_t)(t0 + 5) * n_out + r0, a50);
    _mm512_storeu_ps(y + (size_t)(t0 + 5) * n_out + r0 + 16, a51);
    _mm512_storeu_ps(y + (size_t)(t0 + 6) * n_out + r0, a60);
    _mm512_storeu_ps(y + (size_t)(t0 + 6) * n_out + r0 + 16, a61);
    _mm512_storeu_ps(y + (size_t)(t0 + 7) * n_out + r0, a70);
    _mm512_storeu_ps(y + (size_t)(t0 + 7) * n_out + r0 + 16, a71);
}

/* ------------------------------------------------ Pass 3F BF16 dpbf16 GEMM
 * Weights dequantized (vectorized deq_gemm_*) into row-major BF16 pairs
 * w_bf16[row][k/2] (uint32: low=bf16(k), high=bf16(k+1)); activations
 * packed once into act_panel[k/2][token] uint32 pairs. Microkernel:
 * acc[t] (__m512, one per token) over rows; per (row, k-pair): one
 * activation vector load, one weight-pair broadcast, NR dpbf16.
 * AVX512_BF16 probe: leaf 7 subleaf 1 EAX bit 5. FP32 path remains the
 * fallback (BEAST_NATIVE_MOE_FP32=1 forces it). */

int bn_q8k_have_avx512_bf16(void) {
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return 0;
    __cpuid(info, 1);
    if ((info[2] & (1 << 27)) == 0) return 0;
    if ((info[2] & (1 << 28)) == 0) return 0;
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ull) != 0xE6ull) return 0;
    __cpuidex(info, 7, 0);
    if ((info[1] & (1u << 16)) == 0) return 0; /* AVX512F */
    __cpuidex(info, 7, 1);
    if ((info[0] & (1u << 5)) == 0) return 0; /* AVX512_BF16 */
    return 1;
}

/* Transpose 4 rows x 8 cols (v[0..3], each 8 uint32) in place: after
 * the call v[i] = [row0..row3][col i] in low 128, [row0..row3][col i+4]
 * in high 128 (per-128-lane 4x4 shuffle transpose). */
/* Shuffle two __m128i via the _mm_shuffle_ps bit-permutation (identical
 * 32-bit lane permutation; MSVC _mm_shuffle_epi32 is single-vector). */
#define BF16_SHUF2(a, b, imm) \
    _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), imm))

/* Transpose 4 rows x 8 cols (v[0..3], each 8 uint32) in place: after
 * the call v[i] = [row0..row3][col i] in low 128, [row0..row3][col i+4]
 * in high 128. */
static inline void bf16_transpose4(__m256i *v) {
    __m128i alo = _mm256_castsi256_si128(v[0]), ahi = _mm256_extracti128_si256(v[0], 1);
    __m128i blo = _mm256_castsi256_si128(v[1]), bhi = _mm256_extracti128_si256(v[1], 1);
    __m128i clo = _mm256_castsi256_si128(v[2]), chi = _mm256_extracti128_si256(v[2], 1);
    __m128i dlo = _mm256_castsi256_si128(v[3]), dhi = _mm256_extracti128_si256(v[3], 1);
    __m128i e0 = BF16_SHUF2(alo, blo, _MM_SHUFFLE(1, 0, 1, 0));
    __m128i e1 = BF16_SHUF2(clo, dlo, _MM_SHUFFLE(1, 0, 1, 0));
    __m128i e2 = BF16_SHUF2(alo, blo, _MM_SHUFFLE(3, 2, 3, 2));
    __m128i e3 = BF16_SHUF2(clo, dlo, _MM_SHUFFLE(3, 2, 3, 2));
    __m128i oa0 = BF16_SHUF2(e0, e1, _MM_SHUFFLE(2, 0, 2, 0));
    __m128i oa1 = BF16_SHUF2(e0, e1, _MM_SHUFFLE(3, 1, 3, 1));
    __m128i oa2 = BF16_SHUF2(e2, e3, _MM_SHUFFLE(2, 0, 2, 0));
    __m128i oa3 = BF16_SHUF2(e2, e3, _MM_SHUFFLE(3, 1, 3, 1));
    __m128i f0 = BF16_SHUF2(ahi, bhi, _MM_SHUFFLE(1, 0, 1, 0));
    __m128i f1 = BF16_SHUF2(chi, dhi, _MM_SHUFFLE(1, 0, 1, 0));
    __m128i f2 = BF16_SHUF2(ahi, bhi, _MM_SHUFFLE(3, 2, 3, 2));
    __m128i f3 = BF16_SHUF2(chi, dhi, _MM_SHUFFLE(3, 2, 3, 2));
    __m128i ob0 = BF16_SHUF2(f0, f1, _MM_SHUFFLE(2, 0, 2, 0));
    __m128i ob1 = BF16_SHUF2(f0, f1, _MM_SHUFFLE(3, 1, 3, 1));
    __m128i ob2 = BF16_SHUF2(f2, f3, _MM_SHUFFLE(2, 0, 2, 0));
    __m128i ob3 = BF16_SHUF2(f2, f3, _MM_SHUFFLE(3, 1, 3, 1));
    v[0] = _mm256_insertf128_si256(_mm256_castsi128_si256(oa0), ob0, 1);
    v[1] = _mm256_insertf128_si256(_mm256_castsi128_si256(oa1), ob1, 1);
    v[2] = _mm256_insertf128_si256(_mm256_castsi128_si256(oa2), ob2, 1);
    v[3] = _mm256_insertf128_si256(_mm256_castsi128_si256(oa3), ob3, 1);
}

/* Transpose 8x8 uint32 block in place (v[0..7], 8 uint32 each):
 * v[i] -> [row0..row7][col i] for i in 0..7. */
static inline void bf16_transpose8(__m256i *v) {
    bf16_transpose4(v);
    bf16_transpose4(v + 4);
    __m256i tmp[8];
    for (int i = 0; i < 4; i++) {
        tmp[i] = _mm256_insertf128_si256(
            _mm256_castsi128_si256(_mm256_castsi256_si128(v[i])),
            _mm256_castsi256_si128(v[4 + i]), 1);
        tmp[4 + i] = _mm256_insertf128_si256(
            _mm256_castsi128_si256(_mm256_extracti128_si256(v[i], 1)),
            _mm256_extracti128_si256(v[4 + i], 1), 1);
    }
    for (int i = 0; i < 8; i++) v[i] = tmp[i];
}

/* Pack acts [m][n_in] FP32 into act_panel[k/2][token] uint32 BF16 pairs. */
static void bf16_pack_acts(const float *acts, uint32_t *panel, size_t n_in, int m, size_t stride) {
    size_t np = n_in / 2;
    /* Row-major pairs first: tmp[t][np]. */
    uint32_t *rowpairs = (uint32_t *)malloc((size_t)m * np * sizeof(uint32_t));
    if (!rowpairs) return;
    for (int t = 0; t < m; t++) {
        uint32_t *dst = rowpairs + (size_t)t * np;
        for (size_t base = 0; base < n_in; base += 16) {
            __m256bh bh = _mm512_cvtneps_pbh(_mm512_loadu_ps(acts + (size_t)t * n_in + base));
            memcpy(dst + base / 2, &bh, sizeof(bh));
        }
    }
    /* Transpose [m][np] -> [np][m] in 8x8 blocks; m and np multiples
     * of 8 for all real shapes (n_in multiple of 256); tail handled
     * scalar-ly below for safety. */
    size_t t_full = (size_t)m & ~(size_t)7;
    size_t j_full = np & ~(size_t)7;
    for (size_t t = 0; t + 8 <= t_full; t += 8) {
        for (size_t j = 0; j + 8 <= j_full; j += 8) {
            __m256i v[8];
            for (int i = 0; i < 8; i++) {
                v[i] = _mm256_loadu_si256((const __m256i *)(rowpairs + (size_t)(t + i) * np + j));
            }
            bf16_transpose8(v);
            for (int i = 0; i < 8; i++) {
                _mm256_storeu_si256((__m256i *)(panel + (j + i) * stride + t), v[i]);
            }
        }
    }
    /* Remaining rows/cols: scalar transpose of the rest. */
    for (size_t tt = 0; tt < (size_t)m; tt++) {
        for (size_t jj = 0; jj < np; jj++) {
            if (tt < t_full && jj < j_full) continue;
            panel[jj * stride + tt] = rowpairs[tt * np + jj];
        }
    }
    free(rowpairs);
}

/* Dequantize one row (n_in elements) into BF16 pairs w_bf16[row][*]. */
static void bf16_dequant_row(int fmt, const uint8_t *wrow, uint32_t *dst,
                             size_t n_in, size_t rb, int bb) {
    float tmp[BN_GEMM_KC];
    for (size_t blk = 0; blk < n_in / BN_GEMM_KC; blk++) {
        deq_gemm_block(fmt, wrow + blk * (size_t)bb, tmp);
        for (size_t base = 0; base < BN_GEMM_KC; base += 16) {
            __m256bh bh = _mm512_cvtneps_pbh(_mm512_loadu_ps(tmp + base));
            memcpy(dst + blk * (BN_GEMM_KC / 2) + base / 2, &bh, sizeof(bh));
        }
    }
    (void)rb;
}

#define BN_BF16_NR 16

/* One row x one token strip of BN_BF16_NR tokens. 256-bit dpbf16
 * (throughput 1/cycle on Zen 4 vs 4 for the 512-bit form): two
 * __m256 accumulators (low/high token halves), each split into 4
 * independent chains over k-pairs to hide the 4-cycle latency. */
static void bf16_gemm_row_strip(const uint32_t *wrow, const uint32_t *act_panel,
                                float *y, size_t r, int t0, int strip_n,
                                size_t n_in, size_t n_out, size_t stride) {
    __m256 acc[2][4];
    for (int h = 0; h < 2; h++) {
        for (int c = 0; c < 4; c++) acc[h][c] = _mm256_setzero_ps();
    }
    size_t np = n_in / 2;
    for (size_t j = 0; j < np; j++) {
        __m256i act_lo = _mm256_loadu_si256((const __m256i *)(act_panel + j * stride + t0));
        __m256i act_hi = _mm256_loadu_si256((const __m256i *)(act_panel + j * stride + t0 + 8));
        __m256i wv = _mm256_set1_epi32((int32_t)wrow[j]);
        int c = (int)(j & 3);
        acc[0][c] = _mm256_dpbf16_ps(acc[0][c], act_lo, wv);
        acc[1][c] = _mm256_dpbf16_ps(acc[1][c], act_hi, wv);
    }
    __m256 lo = _mm256_add_ps(_mm256_add_ps(acc[0][0], acc[0][1]),
                              _mm256_add_ps(acc[0][2], acc[0][3]));
    __m256 hi = _mm256_add_ps(_mm256_add_ps(acc[1][0], acc[1][1]),
                              _mm256_add_ps(acc[1][2], acc[1][3]));
    float out[BN_BF16_NR];
    _mm256_storeu_ps(out, lo);
    _mm256_storeu_ps(out + 8, hi);
    for (int t = 0; t < strip_n; t++) {
        y[(size_t)(t0 + t) * n_out + r] = out[t];
    }
}

int bn_q8k_gemm_bf16(int fmt, const uint8_t *w, size_t w_len,
                     const float *acts, float *y,
                     size_t n_out, size_t n_in, int m) {
    t_err[0] = '\0';
    int bb = bn_q8k_block_bytes(fmt);
    if (bb == 0) { set_err("gemm_bf16: unsupported quant fmt"); return -1; }
    if (!w || !acts || !y) { set_err("gemm_bf16: null buffer"); return -1; }
    if (m < 1) { set_err("gemm_bf16: m must be >= 1"); return -1; }
    if (n_in == 0 || (n_in % BN_GEMM_KC) != 0) { set_err("gemm_bf16: n_in must be a multiple of 256"); return -1; }
    if (n_out == 0) { set_err("gemm_bf16: n_out must be > 0"); return -1; }
    size_t nblk = n_in / BN_GEMM_KC;
    if (w_len != n_out * nblk * (size_t)bb) { set_err("gemm_bf16: w_len mismatch"); return -1; }
    size_t np = n_in / 2;
    size_t stride = ((size_t)m + BN_BF16_NR - 1) & ~(size_t)(BN_BF16_NR - 1);
    uint32_t *w_bf16 = (uint32_t *)malloc(n_out * np * sizeof(uint32_t));
    uint32_t *act_panel = (uint32_t *)calloc(np * stride, sizeof(uint32_t));
    if (!w_bf16 || !act_panel) {
        set_err("gemm_bf16: alloc failed");
        free(w_bf16); free(act_panel);
        return -1;
    }
    size_t rb = nblk * (size_t)bb;
    for (size_t r = 0; r < n_out; r++) {
        bf16_dequant_row(fmt, w + r * rb, w_bf16 + r * np, n_in, rb, bb);
    }
    bf16_pack_acts(acts, act_panel, n_in, m, stride);
    for (size_t r = 0; r < n_out; r++) {
        for (int t0 = 0; t0 < m; t0 += BN_BF16_NR) {
            int strip_n = (m - t0 < BN_BF16_NR) ? (m - t0) : BN_BF16_NR;
            bf16_gemm_row_strip(w_bf16 + r * np, act_panel, y, r, t0, strip_n, n_in, n_out, stride);
        }
    }
    free(w_bf16);
    free(act_panel);
    return 0;
}

/* Dequantize one MR x KC panel into panel[k*MR + r]: vectorized dequant
 * into 8-row tmp groups, then an 8x8 register transpose per k-block
 * (_mm256_transpose_ps on the two 4-row groups + permute2f128 lane
 * combine). No per-element strided stores. */
/* Transpose the 4x8 matrix in a0..a3 (each 8 floats) in place:
 * after the call, a_i holds [row0..row3][col i] split as low 128 =
 * cols 0..3 of vector i, high 128 = cols 4..7 (per 128-bit lane). */
static inline void gemm_transpose256(__m256 *a, __m256 *b, __m256 *c, __m256 *d) {
    __m128 alo = _mm256_castps256_ps128(*a), ahi = _mm256_extractf128_ps(*a, 1);
    __m128 blo = _mm256_castps256_ps128(*b), bhi = _mm256_extractf128_ps(*b, 1);
    __m128 clo = _mm256_castps256_ps128(*c), chi = _mm256_extractf128_ps(*c, 1);
    __m128 dlo = _mm256_castps256_ps128(*d), dhi = _mm256_extractf128_ps(*d, 1);
    __m128 t0 = _mm_shuffle_ps(alo, blo, _MM_SHUFFLE(1, 0, 1, 0));
    __m128 t1 = _mm_shuffle_ps(clo, dlo, _MM_SHUFFLE(1, 0, 1, 0));
    __m128 t2 = _mm_shuffle_ps(alo, blo, _MM_SHUFFLE(3, 2, 3, 2));
    __m128 t3 = _mm_shuffle_ps(clo, dlo, _MM_SHUFFLE(3, 2, 3, 2));
    __m128 oa0 = _mm_shuffle_ps(t0, t1, _MM_SHUFFLE(2, 0, 2, 0));
    __m128 oa1 = _mm_shuffle_ps(t0, t1, _MM_SHUFFLE(3, 1, 3, 1));
    __m128 oa2 = _mm_shuffle_ps(t2, t3, _MM_SHUFFLE(2, 0, 2, 0));
    __m128 oa3 = _mm_shuffle_ps(t2, t3, _MM_SHUFFLE(3, 1, 3, 1));
    __m128 u0 = _mm_shuffle_ps(ahi, bhi, _MM_SHUFFLE(1, 0, 1, 0));
    __m128 u1 = _mm_shuffle_ps(chi, dhi, _MM_SHUFFLE(1, 0, 1, 0));
    __m128 u2 = _mm_shuffle_ps(ahi, bhi, _MM_SHUFFLE(3, 2, 3, 2));
    __m128 u3 = _mm_shuffle_ps(chi, dhi, _MM_SHUFFLE(3, 2, 3, 2));
    __m128 ob0 = _mm_shuffle_ps(u0, u1, _MM_SHUFFLE(2, 0, 2, 0));
    __m128 ob1 = _mm_shuffle_ps(u0, u1, _MM_SHUFFLE(3, 1, 3, 1));
    __m128 ob2 = _mm_shuffle_ps(u2, u3, _MM_SHUFFLE(2, 0, 2, 0));
    __m128 ob3 = _mm_shuffle_ps(u2, u3, _MM_SHUFFLE(3, 1, 3, 1));
    *a = _mm256_insertf128_ps(_mm256_castps128_ps256(oa0), ob0, 1);
    *b = _mm256_insertf128_ps(_mm256_castps128_ps256(oa1), ob1, 1);
    *c = _mm256_insertf128_ps(_mm256_castps128_ps256(oa2), ob2, 1);
    *d = _mm256_insertf128_ps(_mm256_castps128_ps256(oa3), ob3, 1);
}

static void gemm_build_panel(int fmt, const uint8_t *w, size_t r0, size_t blk,
                             float *panel, size_t rb, int bb) {
    float tmp8[8][BN_GEMM_KC];
    for (size_t r_base = 0; r_base < BN_GEMM_MR; r_base += 8) {
        for (size_t i = 0; i < 8; i++) {
            deq_gemm_block(fmt, w + (r0 + r_base + i) * rb + blk * (size_t)bb, tmp8[i]);
        }
        for (size_t k_base = 0; k_base < BN_GEMM_KC; k_base += 8) {
            __m256 a0 = _mm256_loadu_ps(tmp8[0] + k_base);
            __m256 a1 = _mm256_loadu_ps(tmp8[1] + k_base);
            __m256 a2 = _mm256_loadu_ps(tmp8[2] + k_base);
            __m256 a3 = _mm256_loadu_ps(tmp8[3] + k_base);
            __m256 b0 = _mm256_loadu_ps(tmp8[4] + k_base);
            __m256 b1 = _mm256_loadu_ps(tmp8[5] + k_base);
            __m256 b2 = _mm256_loadu_ps(tmp8[6] + k_base);
            __m256 b3 = _mm256_loadu_ps(tmp8[7] + k_base);
            gemm_transpose256(&a0, &a1, &a2, &a3);
            gemm_transpose256(&b0, &b1, &b2, &b3);
            _mm256_storeu_ps(panel + (k_base + 0) * BN_GEMM_MR + r_base,
                             _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_castps256_ps128(a0)),
                                                   _mm256_castps256_ps128(b0), 1));
            _mm256_storeu_ps(panel + (k_base + 1) * BN_GEMM_MR + r_base,
                             _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_castps256_ps128(a1)),
                                                   _mm256_castps256_ps128(b1), 1));
            _mm256_storeu_ps(panel + (k_base + 2) * BN_GEMM_MR + r_base,
                             _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_castps256_ps128(a2)),
                                                   _mm256_castps256_ps128(b2), 1));
            _mm256_storeu_ps(panel + (k_base + 3) * BN_GEMM_MR + r_base,
                             _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_castps256_ps128(a3)),
                                                   _mm256_castps256_ps128(b3), 1));
            _mm256_storeu_ps(panel + (k_base + 4) * BN_GEMM_MR + r_base,
                             _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_extractf128_ps(a0, 1)),
                                                   _mm256_extractf128_ps(b0, 1), 1));
            _mm256_storeu_ps(panel + (k_base + 5) * BN_GEMM_MR + r_base,
                             _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_extractf128_ps(a1, 1)),
                                                   _mm256_extractf128_ps(b1, 1), 1));
            _mm256_storeu_ps(panel + (k_base + 6) * BN_GEMM_MR + r_base,
                             _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_extractf128_ps(a2, 1)),
                                                   _mm256_extractf128_ps(b2, 1), 1));
            _mm256_storeu_ps(panel + (k_base + 7) * BN_GEMM_MR + r_base,
                             _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_extractf128_ps(a3, 1)),
                                                   _mm256_extractf128_ps(b3, 1), 1));
        }
    }
}

int bn_q8k_have_avx512f(void) {
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return 0;
    __cpuid(info, 1);
    if ((info[2] & (1 << 27)) == 0) return 0; /* OSXSAVE */
    if ((info[2] & (1 << 28)) == 0) return 0; /* AVX */
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ull) != 0xE6ull) return 0;
    __cpuidex(info, 7, 0);
    if ((info[1] & (1u << 16)) == 0) return 0; /* AVX512F */
    return 1;
}

int bn_q8k_gemm_dequant(int fmt, const uint8_t *w, size_t w_len,
                        const float *acts, float *y,
                        size_t n_out, size_t n_in, int m) {
    t_err[0] = '\0';
    int bb = bn_q8k_block_bytes(fmt);
    if (bb == 0) { set_err("gemm_dequant: unsupported quant fmt"); return -1; }
    if (!w || !acts || !y) { set_err("gemm_dequant: null buffer"); return -1; }
    if (m < 1) { set_err("gemm_dequant: m must be >= 1"); return -1; }
    if (n_in == 0 || (n_in % BN_GEMM_KC) != 0) { set_err("gemm_dequant: n_in must be a multiple of 256"); return -1; }
    if (n_out == 0 || (n_out % BN_GEMM_MR) != 0) { set_err("gemm_dequant: n_out must be a multiple of 32"); return -1; }
    size_t nblk = n_in / BN_GEMM_KC;
    if (w_len != n_out * nblk * (size_t)bb) { set_err("gemm_dequant: w_len mismatch"); return -1; }
    float *panel = (float *)malloc(BN_GEMM_KC * BN_GEMM_MR * sizeof(float));
    if (!panel) { set_err("gemm_dequant: panel alloc failed"); return -1; }
    size_t rb = nblk * (size_t)bb;
    for (size_t r0 = 0; r0 < n_out; r0 += BN_GEMM_MR) {
        for (size_t blk = 0; blk < nblk; blk++) {
            gemm_build_panel(fmt, w, r0, blk, panel, rb, bb);
            for (int t0 = 0; t0 < m; t0 += BN_GEMM_NR) {
                int strip_n = (m - t0 < BN_GEMM_NR) ? (m - t0) : BN_GEMM_NR;
                switch (strip_n) {
                    case 1: gemm_strip_n1(panel, acts, y, r0, t0, n_in, n_out, blk != 0, blk * BN_GEMM_KC); break;
                    case 2: gemm_strip_n2(panel, acts, y, r0, t0, n_in, n_out, blk != 0, blk * BN_GEMM_KC); break;
                    case 3: gemm_strip_n3(panel, acts, y, r0, t0, n_in, n_out, blk != 0, blk * BN_GEMM_KC); break;
                    case 4: gemm_strip_n4(panel, acts, y, r0, t0, n_in, n_out, blk != 0, blk * BN_GEMM_KC); break;
                    case 5: gemm_strip_n5(panel, acts, y, r0, t0, n_in, n_out, blk != 0, blk * BN_GEMM_KC); break;
                    case 6: gemm_strip_n6(panel, acts, y, r0, t0, n_in, n_out, blk != 0, blk * BN_GEMM_KC); break;
                    case 7: gemm_strip_n7(panel, acts, y, r0, t0, n_in, n_out, blk != 0, blk * BN_GEMM_KC); break;
                    default: gemm_strip_n8(panel, acts, y, r0, t0, n_in, n_out, blk != 0, blk * BN_GEMM_KC); break;
                }
            }
        }
    }
    free(panel);
    return 0;
}

/* ----------------------------------------------------------- public entry */

/* Pass 3B TM=4 multi-token GEMV: activations token-major
 * (acts_d[t*nblk + blk], acts_qs[t*nblk*256 + blk*256],
 * acts_bsums[t*nblk*16 + blk*16]); y token-major [t*n_out + r].
 * Bit-identical to bn_q8k_expert_gemv per token. */
int bn_q8k_expert_gemv_multi(int fmt, const uint8_t *w, size_t w_len,
                             const float *acts_d, const int8_t *acts_qs,
                             const int16_t *acts_bsums,
                             float *y, size_t n_out, size_t n_in, int m) {
    t_err[0] = '\0';
    if (m < 2 || m > MULTI_TM) { set_err("multi gemv: m must be 2..8"); return -1; }
    int bb = bn_q8k_block_bytes(fmt);
    if (bb == 0) { set_err("unsupported quant fmt"); return -1; }
    if (!w || !acts_d || !acts_qs || !acts_bsums || !y) { set_err("null buffer"); return -1; }
    if (n_in == 0 || (n_in % 256) != 0) { set_err("n_in must be a positive multiple of 256"); return -1; }
    if (n_out == 0) { set_err("n_out must be > 0"); return -1; }
    size_t nblk = n_in / 256;
    if (w_len != n_out * nblk * (size_t)bb) { set_err("w_len mismatch"); return -1; }
    switch (fmt) {
        case BN_FMT_Q2_K:    gemv_multi_q2_k(w, acts_d, acts_qs, acts_bsums, y, n_out, nblk, m); break;
        case BN_FMT_IQ2_XXS: gemv_multi_iq2_xxs(w, acts_d, acts_qs, acts_bsums, y, n_out, nblk, m); break;
        case BN_FMT_IQ2_XS:  gemv_multi_iq2_xs(w, acts_d, acts_qs, acts_bsums, y, n_out, nblk, m); break;
        case BN_FMT_IQ3_XXS: gemv_multi_iq3_xxs(w, acts_d, acts_qs, acts_bsums, y, n_out, nblk, m); break;
        case BN_FMT_IQ1_S:   gemv_multi_iq1_s(w, acts_d, acts_qs, acts_bsums, y, n_out, nblk, m); break;
        case BN_FMT_IQ2_S:   gemv_multi_iq2_s(w, acts_d, acts_qs, acts_bsums, y, n_out, nblk, m); break;
        default: set_err("unreachable fmt"); return -1;
    }
    return 0;
}

int bn_q8k_expert_gemv(int fmt, const uint8_t *w, size_t w_len,
                       const float *act_d, const int8_t *act_qs,
                       const int16_t *act_bsums,
                       float *y, size_t n_out, size_t n_in) {
    t_err[0] = '\0';
    int bb = bn_q8k_block_bytes(fmt);
    if (!validate(w, w_len, act_d, act_qs, act_bsums, y, n_out, n_in, bb))
        return -1;
    size_t nblk = n_in / 256;
    switch (fmt) {
        case BN_FMT_Q2_K:    gemv_q2_k(w, act_d, act_qs, act_bsums, y, n_out, nblk); break;
        case BN_FMT_IQ2_XXS: gemv_iq2_xxs(w, act_d, act_qs, act_bsums, y, n_out, nblk); break;
        case BN_FMT_IQ2_XS:  gemv_iq2_xs(w, act_d, act_qs, act_bsums, y, n_out, nblk); break;
        case BN_FMT_IQ3_XXS: gemv_iq3_xxs(w, act_d, act_qs, act_bsums, y, n_out, nblk); break;
        case BN_FMT_IQ1_S:   gemv_iq1_s(w, act_d, act_qs, act_bsums, y, n_out, nblk); break;
        case BN_FMT_IQ2_S:   gemv_iq2_s(w, act_d, act_qs, act_bsums, y, n_out, nblk); break;
        default: set_err("unreachable fmt"); return -1;
    }
    return 0;
}
