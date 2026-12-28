/* beast-native N2-2 Step 3 — STANDALONE double-buffered streamed-prefill
 * GEMM prototype (RTX 2070 sm_75). See bn_stream.h for the full contract.
 *
 * THROUGHPUT PROTOTYPE — the engine never calls this. cuBLAS is delay-loaded
 * (v13.5 ships only the cublas IMPORT lib; a hard DLL dependency would break
 * the static-cudart "tests run anywhere" design). Timing pattern = the N2-0
 * cuda_bench.cu idiom (CUDA events, cold-trial drop by the caller, ASCII
 * logs). The BN2B dequant is a simple throughput kernel — NOT the bit-exact
 * bn_cuda.cu pack (parity is an N3 concern; see bn_stream.h).
 *
 * Built by crates/beast-ffi/build.rs: nvcc 13.5 -arch=sm_75.
 */
#include "bn_stream.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h> /* types/enums ONLY — the lib is delay-loaded, never linked */
#include <windows.h>   /* LoadLibraryExA / GetProcAddress (host path only) */
#include <cstdio>
#include <cstdlib>
#include <cstring>

/* ------------------------------------------------------------------ */
/* thread-local last error                                             */
/* ------------------------------------------------------------------ */
static thread_local char g_st_err[256] = {0};
static void st_err(const char *msg) { std::strncpy(g_st_err, msg, sizeof(g_st_err) - 1); g_st_err[sizeof(g_st_err) - 1] = 0; }
const char *bn_stream_last_error(void) { return g_st_err[0] ? g_st_err : "ok"; }
const char *bn_stream_version(void) { return "n2-2-step3-streamed-prefill-proto sm_75 nvcc13.5"; }

#define ST_CHECK(call)                                                                   \
    do {                                                                                 \
        cudaError_t _e = (call);                                                         \
        if (_e != cudaSuccess) {                                                         \
            std::snprintf(g_st_err, sizeof(g_st_err), "%s: %s", #call,                   \
                          cudaGetErrorString(_e));                                       \
            return -1;                                                                   \
        }                                                                                \
    } while (0)

#define ST_CHECK_VOID(call)                                                              \
    do {                                                                                 \
        cudaError_t _e = (call);                                                         \
        if (_e != cudaSuccess) {                                                         \
            std::snprintf(g_st_err, sizeof(g_st_err), "%s: %s", #call,                   \
                          cudaGetErrorString(_e));                                       \
        }                                                                                \
    } while (0)

/* ------------------------------------------------------------------ */
/* device probe (self-contained; sm_75 = Turing, the build target)    */
/* ------------------------------------------------------------------ */
static int sm75_probe(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) { cached = 0; return 0; }
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { cached = 0; return 0; }
    cached = (p.major == 7 && p.minor == 5) ? 1 : 0;
    if (!cached) {
        std::snprintf(g_st_err, sizeof(g_st_err),
                      "device 0 is sm_%d%d, prototype built for sm_75", p.major, p.minor);
    }
    return cached;
}

/* ------------------------------------------------------------------ */
/* delay-loaded cuBLAS (pinned v13.5 first; never v13.1 — the          */
/* dual-CUDA hazard build.rs guards the same way)                      */
/* ------------------------------------------------------------------ */
typedef cublasStatus_t (*bn_cf_create)(cublasHandle_t *);
typedef cublasStatus_t (*bn_cf_destroy)(cublasHandle_t);
typedef cublasStatus_t (*bn_cf_setstream)(cublasHandle_t, cudaStream_t);
typedef cublasStatus_t (*bn_cf_getversion)(cublasHandle_t, int *);
typedef cublasStatus_t (*bn_cf_gemmex)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                       int, int, int,
                                       const void *,                        /* alpha */
                                       const void *, cudaDataType, int,     /* A, Atype, lda */
                                       const void *, cudaDataType, int,     /* B, Btype, ldb */
                                       const void *,                        /* beta */
                                       void *, cudaDataType, int,           /* C, Ctype, ldc */
                                       cublasComputeType_t, cublasGemmAlgo_t);

static struct {
    int tried, ok;
    HMODULE dll;
    bn_cf_create create;
    bn_cf_destroy destroy;
    bn_cf_setstream setstream;
    bn_cf_getversion getversion;
    bn_cf_gemmex gemmex;
} g_cb = {0, 0, NULL, NULL, NULL, NULL, NULL, NULL};

static int cublas_try_load(const char *path) {
    HMODULE h = LoadLibraryExA(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!h) return 0;
    bn_cf_create create = (bn_cf_create)(void *)GetProcAddress(h, "cublasCreate_v2");
    bn_cf_destroy destroy = (bn_cf_destroy)(void *)GetProcAddress(h, "cublasDestroy_v2");
    bn_cf_setstream setstream = (bn_cf_setstream)(void *)GetProcAddress(h, "cublasSetStream_v2");
    bn_cf_getversion getversion = (bn_cf_getversion)(void *)GetProcAddress(h, "cublasGetVersion_v2");
    bn_cf_gemmex gemmex = (bn_cf_gemmex)(void *)GetProcAddress(h, "cublasGemmEx");
    if (!create || !destroy || !setstream || !getversion || !gemmex) {
        FreeLibrary(h);
        return 0;
    }
    g_cb.dll = h;
    g_cb.create = create;
    g_cb.destroy = destroy;
    g_cb.setstream = setstream;
    g_cb.getversion = getversion;
    g_cb.gemmex = gemmex;
    return 1;
}

static int cublas_load(void) {
    if (g_cb.ok) return 1;
    if (g_cb.tried) return 0;
    g_cb.tried = 1;
    /* 1) the pinned v13.5 toolkit (build.rs pins the same path for nvcc) */
    if (cublas_try_load("C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.5\\bin\\x64\\cublas64_13.dll")) {
        g_cb.ok = 1;
        return 1;
    }
    /* 2) explicit CUDAToolkit_ROOT — honored ONLY if it is v13.5 */
    char root[MAX_PATH];
    if (GetEnvironmentVariableA("CUDAToolkit_ROOT", root, MAX_PATH) > 0 &&
        std::strstr(root, "v13.5") != NULL) {
        char p[MAX_PATH];
        int n = std::snprintf(p, sizeof(p), "%s\\bin\\x64\\cublas64_13.dll", root);
        if (n > 0 && (size_t)n < sizeof(p) && cublas_try_load(p)) {
            g_cb.ok = 1;
            return 1;
        }
    }
    /* 3) plain name (PATH search — on this host PATH resolves v13.5 first) */
    if (cublas_try_load("cublas64_13.dll")) {
        g_cb.ok = 1;
        return 1;
    }
    st_err("cublas64_13.dll not loadable (tried pinned v13.5, CUDAToolkit_ROOT, PATH)");
    return 0;
}

/* ------------------------------------------------------------------ */
/* BN2B dequant kernel: one thread per 32-element quant block          */
/*   [2B fp16 scale][8B packed 2-bit codes] -> 32 fp16 = d * q         */
/*   q = (c ^ 2) - 2  (0->0, 1->+1, 2->-2, 3->-1)                      */
/* Loads: 5 x 2B-aligned ushort (block base is 10B => 2B-aligned).     */
/* Stores: 4 x STG.128 (64B per block, 64B-aligned base).              */
/* ------------------------------------------------------------------ */
__global__ void bn2b_dequant_kernel(const unsigned char *__restrict__ src,
                                    __half *__restrict__ dst, size_t n_qblk) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_qblk) return;
    const unsigned char *p = src + b * 10;
    unsigned short dbits;
    std::memcpy(&dbits, p, 2); /* little-endian scale */
    float d = __half2float(__ushort_as_half(dbits));
    const unsigned short *pw = (const unsigned short *)(p + 2);
    unsigned short w[4];
#pragma unroll
    for (int u = 0; u < 4; u++) std::memcpy(&w[u], &pw[u], 2);
    unsigned words[16]; /* 16 x 32b = 32 fp16, kept in registers */
#pragma unroll
    for (int j = 0; j < 16; j++) {
        int e0 = j * 2, e1 = j * 2 + 1;
        unsigned c0 = ((unsigned)w[e0 >> 3] >> ((((e0 >> 2) & 1) << 3) + ((e0 & 3) << 1))) & 3u;
        unsigned c1 = ((unsigned)w[e1 >> 3] >> ((((e1 >> 2) & 1) << 3) + ((e1 & 3) << 1))) & 3u;
        int q0 = (int)(c0 ^ 2u) - 2;
        int q1 = (int)(c1 ^ 2u) - 2;
        __half h0 = __float2half(d * (float)q0);
        __half h1 = __float2half(d * (float)q1);
        words[j] = ((unsigned)__half_as_ushort(h1) << 16) | (unsigned)__half_as_ushort(h0);
    }
    uint4 *dptr = (uint4 *)(dst + b * 32); /* b*64 bytes: 16B-aligned */
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint4 v;
        v.x = words[4 * i];
        v.y = words[4 * i + 1];
        v.z = words[4 * i + 2];
        v.w = words[4 * i + 3];
        dptr[i] = v;
    }
}

/* sum |C| reduction (N2-0 read_reduce idiom: per-block partials, no atomics) */
__global__ void sum_abs_kernel(const float *__restrict__ c, size_t n, float *partial) {
    float s = 0.0f;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        s += fabsf(c[i]);
    __shared__ float sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = sh[0];
}

/* ------------------------------------------------------------------ */
/* host fills                                                          */
/* ------------------------------------------------------------------ */
static uint64_t lcg_next(uint64_t *s) {
    *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
    return *s;
}

/* BN2B quant block fill: scale bits forced to fp16 exponent 15 (finite
 * normal in [1,2) — random bits could be NaN/Inf and poison the GEMM
 * checksum); payload = random codes. */
static void fill_bn2b(unsigned char *dst, size_t n_qblk, uint64_t seed) {
    uint64_t s = seed;
    for (size_t b = 0; b < n_qblk; b++) {
        unsigned char *p = dst + b * 10;
        uint64_t r = lcg_next(&s);
        unsigned short dbits = (unsigned short)((15u << 10) | (unsigned)(r & 0x3FFu));
        p[0] = (unsigned char)(dbits & 0xFF);
        p[1] = (unsigned char)(dbits >> 8);
        for (int t = 0; t < 8; t++) {
            p[2 + t] = (unsigned char)(lcg_next(&s) >> 33);
        }
    }
}

/* fp16 activations in [-0.5, 0.5) */
static void fill_x16_host(__half *x, size_t n, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < n; i++) {
        uint64_t r = lcg_next(&s);
        float v = (float)(long)(r >> 40) / 16777216.0f - 0.5f; /* 24-bit -> [-0.5,0.5) */
        x[i] = __float2half(v);
    }
}

/* ------------------------------------------------------------------ */
/* session                                                             */
/* ------------------------------------------------------------------ */
struct bn_stream_session {
    int m, k, n;
    int n_blocks;
    size_t block_bytes;
    size_t n_qblk; /* (k/32)*n quant blocks per weight block */
    /* device */
    unsigned char *stage[2]; /* H2D staging (quant blocks) */
    unsigned char *wq_all;   /* full-resident quant source (solo GEMM reads this) */
    __half *w16[2];          /* dequantized fp16 weights [n,k] */
    __half *x16;             /* fp16 activations [m,k] */
    float *cbuf[2];          /* fp32 GEMM outputs [m,n] */
    float *partials;         /* checksum reduction partials (256 floats) */
    /* pinned host */
    unsigned char *hbuf; /* n_blocks * block_bytes (distinct per block) */
    float *partials_host;
    unsigned char *dma_verify; /* block_bytes host tmp for the DMA exactness check */
    /* async */
    cudaStream_t sA, sB;
    cudaEvent_t eH2D[2], eDeq[2], eStart, eEnd;
    cublasHandle_t hb;
    int cublas_ver;
    uint64_t vram;
    int alive;
};

static void launch_dequant(bn_stream_session *s, const void *src, void *dst, cudaStream_t st) {
    size_t n_qblk = s->n_qblk;
    int grid = (int)((n_qblk + 255) / 256);
    bn2b_dequant_kernel<<<grid, 256, 0, st>>>((const unsigned char *)src, (__half *)dst, n_qblk);
}

static int session_gemm(bn_stream_session *s, const void *w16, void *cbuf) {
    float alpha = 1.0f, beta = 0.0f;
    /* C[M,N] row-major = X[M,K] * W[N,K]^T  <=>  cublas column-major:
     * m=N, n=M, k=K; A=W16 (row-major [N,K] == col-major [K,N], ld=K,
     * transa=T -> N x K); B=X16 (row-major [M,K] == col-major [K,M],
     * ld=K, transb=N); C col-major [N,M] ld=N == row-major [M,N].
     * FP16 inputs + CUBLAS_COMPUTE_32F engage Tensor Cores on sm_75
     * (the N2-0 cuda_bench.cu pattern; default math mode). */
    cublasStatus_t st = g_cb.gemmex(
        s->hb, CUBLAS_OP_T, CUBLAS_OP_N,
        s->n, s->m, s->k,
        &alpha, w16, CUDA_R_16F, s->k,
        s->x16, CUDA_R_16F, s->k,
        &beta, cbuf, CUDA_R_32F, s->n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::snprintf(g_st_err, sizeof(g_st_err), "cublasGemmEx failed: status %d", (int)st);
        return -1;
    }
    return 0;
}

int bn_stream_session_create(int m, int k, int n, int n_blocks, size_t block_bytes,
                             bn_stream_session **out) {
    if (!out) { st_err("null out"); return -1; }
    *out = NULL;
    if (m <= 0 || k <= 0 || n <= 0) { st_err("dims must be > 0"); return -1; }
    if (k % 32 != 0) { st_err("k must be a multiple of 32 (BN2B block)"); return -1; }
    if (n_blocks < 1 || n_blocks > 64) { st_err("n_blocks must be 1..64"); return -1; }
    size_t need_bb = (size_t)(k / 32) * (size_t)n * 10;
    if (block_bytes != need_bb) {
        std::snprintf(g_st_err, sizeof(g_st_err),
                      "block_bytes %zu != BN2B full-slab size %zu ((k/32)*n*10)", block_bytes, need_bb);
        return -1;
    }
    if ((size_t)n_blocks * block_bytes > (size_t)256 * 1024 * 1024) {
        st_err("pinned host total > 256 MiB cap");
        return -1;
    }
    if (!sm75_probe()) return -1;
    if (!cublas_load()) return -1;

    /* All locals declared up front: the fail path is a forward goto (a C++
     * jump may not cross a declaration-with-initializer). */
    bn_stream_session *s = NULL;
    __half *x_host = NULL;
    cublasStatus_t cst;
    int i;

    s = (bn_stream_session *)calloc(1, sizeof(bn_stream_session));
    if (!s) { st_err("calloc session"); return -1; }
    s->m = m; s->k = k; s->n = n; s->n_blocks = n_blocks;
    s->block_bytes = block_bytes;
    s->n_qblk = (size_t)(k / 32) * (size_t)n;
    s->alive = 1;

    /* streams + events */
#define ST_GOTO(call)                                                                 \
    do {                                                                              \
        cudaError_t _e = (call);                                                      \
        if (_e != cudaSuccess) {                                                      \
            std::snprintf(g_st_err, sizeof(g_st_err), "%s: %s", #call,                \
                          cudaGetErrorString(_e));                                    \
            goto fail;                                                                \
        }                                                                             \
    } while (0)
    ST_GOTO(cudaStreamCreateWithFlags(&s->sA, cudaStreamNonBlocking));
    ST_GOTO(cudaStreamCreateWithFlags(&s->sB, cudaStreamNonBlocking));
    ST_GOTO(cudaEventCreate(&s->eStart, cudaEventDefault));
    ST_GOTO(cudaEventCreate(&s->eEnd, cudaEventDefault));
    for (i = 0; i < 2; i++) {
        ST_GOTO(cudaEventCreate(&s->eH2D[i], cudaEventDefault));
        ST_GOTO(cudaEventCreate(&s->eDeq[i], cudaEventDefault));
    }

    /* device allocations (VRAM tracked) */
#define ALLOC_DEV(field, bytes)                                                       \
    do {                                                                              \
        ST_GOTO(cudaMalloc((void **)&s->field, (bytes)));                             \
        s->vram += (uint64_t)(bytes);                                                 \
    } while (0)
    ALLOC_DEV(stage[0], block_bytes);
    ALLOC_DEV(stage[1], block_bytes);
    ALLOC_DEV(wq_all, (size_t)n_blocks * block_bytes);
    ALLOC_DEV(w16[0], (size_t)k * n * sizeof(__half));
    ALLOC_DEV(w16[1], (size_t)k * n * sizeof(__half));
    ALLOC_DEV(x16, (size_t)m * k * sizeof(__half));
    ALLOC_DEV(cbuf[0], (size_t)m * n * sizeof(float));
    ALLOC_DEV(cbuf[1], (size_t)m * n * sizeof(float));
    ALLOC_DEV(partials, 256 * sizeof(float));
#undef ALLOC_DEV

    /* pinned host */
    ST_GOTO(cudaMallocHost((void **)&s->hbuf, (size_t)n_blocks * block_bytes));
    for (i = 0; i < n_blocks; i++)
        fill_bn2b(s->hbuf + (size_t)i * block_bytes, s->n_qblk, 0x5EED000000000000ULL + (uint64_t)i);
    s->partials_host = (float *)malloc(256 * sizeof(float));
    s->dma_verify = (unsigned char *)malloc(block_bytes);
    if (!s->partials_host || !s->dma_verify) { st_err("host tmp alloc"); goto fail; }

    /* activations: host fill -> one H2D at create (outside any timed path) */
    x_host = (__half *)malloc((size_t)m * k * sizeof(__half));
    if (!x_host) { st_err("x host alloc"); goto fail; }
    fill_x16_host(x_host, (size_t)m * k, 0xA17A000000000000ULL);
    ST_GOTO(cudaMemcpy(s->x16, x_host, (size_t)m * k * sizeof(__half), cudaMemcpyHostToDevice));
    free(x_host);
    x_host = NULL;

    /* cublas: handle bound to Stream B (both solo-GEMM and overlap use B) */
    cst = g_cb.create(&s->hb);
    if (cst != CUBLAS_STATUS_SUCCESS) {
        std::snprintf(g_st_err, sizeof(g_st_err), "cublasCreate failed: %d", (int)cst);
        goto fail;
    }
    if (g_cb.setstream(s->hb, s->sB) != CUBLAS_STATUS_SUCCESS) { st_err("cublasSetStream"); goto fail; }
    s->cublas_ver = 0;
    g_cb.getversion(s->hb, &s->cublas_ver);

    ST_GOTO(cudaStreamSynchronize(s->sB));
    *out = s;
    return 0;
fail:
    free(x_host);
    bn_stream_session_destroy(s);
    return -1;
#undef ST_GOTO
}

uint64_t bn_stream_session_vram_bytes(const bn_stream_session *s) {
    return s ? s->vram : 0;
}

int bn_stream_session_cublas_version(const bn_stream_session *s) {
    return s ? s->cublas_ver : 0;
}

int bn_stream_session_run_trial(bn_stream_session *s, bn_stream_trial *t) {
    if (!s || !s->alive) { st_err("dead session"); return -1; }
    if (!t) { st_err("null trial"); return -1; }
    std::memset(t, 0, sizeof(*t));
    const int nb = s->n_blocks;
    const size_t bb = s->block_bytes;

    /* ---- (1) SOLO H2D: Stream A alone, all blocks ---- */
    float ms_f = 0.0f;
    ST_CHECK(cudaEventRecord(s->eStart, s->sA));
    for (int i = 0; i < nb; i++)
        ST_CHECK(cudaMemcpyAsync(s->stage[i & 1], s->hbuf + (size_t)i * bb, bb,
                                 cudaMemcpyHostToDevice, s->sA));
    ST_CHECK(cudaEventRecord(s->eEnd, s->sA));
    ST_CHECK(cudaEventSynchronize(s->eEnd));
    ST_CHECK(cudaEventElapsedTime(&ms_f, s->eStart, s->eEnd));
    t->h2d_ms = (double)ms_f;

    /* ---- (2) SOLO dequant: Stream B alone (breakdown only) ---- */
    ST_CHECK(cudaEventRecord(s->eStart, s->sB));
    for (int i = 0; i < nb; i++) launch_dequant(s, s->wq_all + (size_t)i * bb, s->w16[i & 1], s->sB);
    ST_CHECK(cudaEventRecord(s->eEnd, s->sB));
    ST_CHECK(cudaEventSynchronize(s->eEnd));
    ST_CHECK(cudaEventElapsedTime(&ms_f, s->eStart, s->eEnd));
    t->dequant_ms = (double)ms_f;

    /* ---- (3) SOLO GEMM: Stream B alone, dequant + cublasGemmEx ---- */
    ST_CHECK(cudaEventRecord(s->eStart, s->sB));
    for (int i = 0; i < nb; i++) {
        launch_dequant(s, s->wq_all + (size_t)i * bb, s->w16[i & 1], s->sB);
        if (session_gemm(s, s->w16[i & 1], s->cbuf[i & 1]) != 0) return -1;
    }
    ST_CHECK(cudaEventRecord(s->eEnd, s->sB));
    ST_CHECK(cudaEventSynchronize(s->eEnd));
    ST_CHECK(cudaEventElapsedTime(&ms_f, s->eStart, s->eEnd));
    t->gemm_ms = (double)ms_f;

    /* ---- (4) OVERLAP: double-buffered 2-stream pipeline ----
     * Stream A: memcpy block i -> stage[i%2] (waiting for dequant of block
     * i-2 to release the slot). Stream B: wait the block's H2D event ->
     * dequant stage[i%2] -> w16[i%2] (record eDeq) -> GEMM w16[i%2] x X.
     * fp16w/C slot reuse is stream-B-ordered (dequant i+2 follows GEMM i on
     * the same stream). Timed from the first A event to the last B event. */
    ST_CHECK(cudaEventRecord(s->eStart, s->sA));
    for (int i = 0; i < nb; i++) {
        if (i >= 2)
            ST_CHECK(cudaStreamWaitEvent(s->sA, s->eDeq[i & 1], 0));
        ST_CHECK(cudaMemcpyAsync(s->stage[i & 1], s->hbuf + (size_t)i * bb, bb,
                                 cudaMemcpyHostToDevice, s->sA));
        ST_CHECK(cudaEventRecord(s->eH2D[i & 1], s->sA));
        ST_CHECK(cudaStreamWaitEvent(s->sB, s->eH2D[i & 1], 0));
        launch_dequant(s, s->stage[i & 1], s->w16[i & 1], s->sB);
        ST_CHECK(cudaEventRecord(s->eDeq[i & 1], s->sB));
        if (session_gemm(s, s->w16[i & 1], s->cbuf[i & 1]) != 0) return -1;
    }
    ST_CHECK(cudaEventRecord(s->eEnd, s->sB));
    /* syncs OUTSIDE the timed region */
    ST_CHECK(cudaStreamSynchronize(s->sA));
    ST_CHECK(cudaStreamSynchronize(s->sB));
    ST_CHECK(cudaEventElapsedTime(&ms_f, s->eStart, s->eEnd));
    t->overlap_ms = (double)ms_f;

    /* ---- checksums (post-sync, untimed) ---- */
    const int slot = (nb - 1) & 1; /* last block's C + staging slot */
    sum_abs_kernel<<<256, 256>>>(s->cbuf[slot], (size_t)s->m * s->n, s->partials);
    ST_CHECK(cudaGetLastError());
    ST_CHECK(cudaMemcpy(s->partials_host, s->partials, 256 * sizeof(float),
                        cudaMemcpyDeviceToHost));
    double sum = 0.0;
    for (int i = 0; i < 256; i++) sum += (double)s->partials_host[i];
    t->gemm_checksum = sum;
    ST_CHECK(cudaMemcpy(s->dma_verify, s->stage[slot], bb, cudaMemcpyDeviceToHost));
    t->dma_bytes_exact =
        (std::memcmp(s->dma_verify, s->hbuf + (size_t)(nb - 1) * bb, bb) == 0) ? 1 : 0;
    return 0;
}

void bn_stream_session_destroy(bn_stream_session *s) {
    if (!s) return;
    if (s->alive) {
        s->alive = 0;
        ST_CHECK_VOID(cudaStreamSynchronize(s->sA));
        ST_CHECK_VOID(cudaStreamSynchronize(s->sB));
        if (s->hb && g_cb.destroy(s->hb) != CUBLAS_STATUS_SUCCESS)
            st_err("cublasDestroy failed");
        for (int i = 0; i < 2; i++) {
            ST_CHECK_VOID(cudaEventDestroy(s->eH2D[i]));
            ST_CHECK_VOID(cudaEventDestroy(s->eDeq[i]));
        }
        ST_CHECK_VOID(cudaEventDestroy(s->eStart));
        ST_CHECK_VOID(cudaEventDestroy(s->eEnd));
        ST_CHECK_VOID(cudaStreamDestroy(s->sA));
        ST_CHECK_VOID(cudaStreamDestroy(s->sB));
        ST_CHECK_VOID(cudaFree(s->stage[0]));
        ST_CHECK_VOID(cudaFree(s->stage[1]));
        ST_CHECK_VOID(cudaFree(s->wq_all));
        ST_CHECK_VOID(cudaFree(s->w16[0]));
        ST_CHECK_VOID(cudaFree(s->w16[1]));
        ST_CHECK_VOID(cudaFree(s->x16));
        ST_CHECK_VOID(cudaFree(s->cbuf[0]));
        ST_CHECK_VOID(cudaFree(s->cbuf[1]));
        ST_CHECK_VOID(cudaFree(s->partials));
        if (s->hbuf) ST_CHECK_VOID(cudaFreeHost(s->hbuf));
        free(s->partials_host);
        free(s->dma_verify);
    }
    free(s);
}

int bn_stream_available(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
    if (!sm75_probe()) { cached = 0; return 0; }
    cached = cublas_load() ? 1 : 0;
    return cached;
}

/* ------------------------------------------------------------------ */
/* pure pinned H2D bench (G-3a)                                        */
/* ------------------------------------------------------------------ */
int bn_h2d_bench(size_t block_bytes, size_t total_bytes, int trials,
                 double *ms_out, double *gbps_out, int *exact_out) {
    if (!ms_out || !gbps_out) { st_err("null out arrays"); return -1; }
    if (block_bytes < 4096) { st_err("block_bytes < 4096"); return -1; }
    if (total_bytes < block_bytes) { st_err("total_bytes < block_bytes"); return -1; }
    if (total_bytes > (size_t)512 * 1024 * 1024) { st_err("total_bytes > 512 MiB cap"); return -1; }
    if (trials < 1) { st_err("trials < 1"); return -1; }
    if (!sm75_probe()) return -1;

    unsigned char *stage0 = NULL, *stage1 = NULL, *hbuf = NULL, *verify = NULL;
    cudaStream_t sA = NULL;
    cudaEvent_t e0 = NULL, e1 = NULL;
    int rc = -1;

    ST_CHECK(cudaMalloc((void **)&stage0, block_bytes));
    ST_CHECK(cudaMalloc((void **)&stage1, block_bytes));
    ST_CHECK(cudaMallocHost((void **)&hbuf, total_bytes));
    {
        uint64_t s = 0x4D2D000000000000ULL;
        for (size_t i = 0; i < total_bytes; i++) hbuf[i] = (unsigned char)(lcg_next(&s) >> 33);
    }
    ST_CHECK(cudaStreamCreateWithFlags(&sA, cudaStreamNonBlocking));
    ST_CHECK(cudaEventCreate(&e0, cudaEventDefault));
    ST_CHECK(cudaEventCreate(&e1, cudaEventDefault));

    size_t nchunks = (total_bytes + block_bytes - 1) / block_bytes;
    for (int tr = 0; tr < trials; tr++) {
        ST_CHECK(cudaEventRecord(e0, sA));
        for (size_t c = 0; c < nchunks; c++) {
            size_t src_off = (c * block_bytes) % total_bytes;
            size_t len = total_bytes - src_off;
            if (len > block_bytes) len = block_bytes;
            ST_CHECK(cudaMemcpyAsync((c & 1) ? stage1 : stage0, hbuf + src_off, len,
                                     cudaMemcpyHostToDevice, sA));
        }
        ST_CHECK(cudaEventRecord(e1, sA));
        ST_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        ST_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        ms_out[tr] = (double)ms;
        gbps_out[tr] = (double)total_bytes / 1e9 / ((double)ms / 1e3);
    }

    /* exactness: last chunk written -> D2H + memcmp vs its pinned source */
    if (exact_out) {
        size_t last = nchunks - 1;
        size_t src_off = (last * block_bytes) % total_bytes;
        size_t len = total_bytes - src_off;
        if (len > block_bytes) len = block_bytes;
        verify = (unsigned char *)malloc(len);
        if (!verify) { st_err("verify alloc"); goto done; }
        ST_CHECK(cudaMemcpy(verify, (last & 1) ? stage1 : stage0, len, cudaMemcpyDeviceToHost));
        *exact_out = (std::memcmp(verify, hbuf + src_off, len) == 0) ? 1 : 0;
    }
    rc = 0;
done:
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (sA) cudaStreamDestroy(sA);
    if (stage0) cudaFree(stage0);
    if (stage1) cudaFree(stage1);
    if (hbuf) cudaFreeHost(hbuf);
    free(verify);
    return rc;
}

/* ================================================================== */
/* Pass 3C: FAST batched GEMM for m > 1 dense projections (EXACT mode  */
/* off). Dequantizes a row-tile of the resident quantized weight into  */
/* a reusable FP16 scratch, casts [m,k] activations to FP16, and runs */
/* cublasGemmEx FP16-TC / FP32 accumulate. Reorder-tolerant (not     */
/* bit-exact vs the EXACT pack); m == 1 never reaches this path.      */
/* ================================================================== */
#define FG_FMT_F32 0
#define FG_FMT_Q8_0 1
#define FG_FMT_Q5_K 2
#define FG_FMT_Q6_K 3
#define FG_FMT_BF16 4
#define FG_SCRATCH_BYTES (96u * 1024u * 1024u)

struct bn_fast_gemm {
    cublasHandle_t handle;
    void *w16;          /* FP16 weight tile scratch (<= FG_SCRATCH_BYTES) */
    void *x16;          /* FP16 activations [m][n_in], grown to fit */
    size_t x16_cap;     /* bytes */
};

__global__ void fg_dequant_f32(const float *__restrict__ src, __half *__restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void fg_dequant_bf16(const unsigned short *__restrict__ src, __half *__restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(__bfloat162float(*(const __nv_bfloat16 *)(src + i)));
}

__global__ void fg_dequant_q8_0(const unsigned char *__restrict__ src, __half *__restrict__ dst, size_t nblk) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    const unsigned char *p = src + b * 34;
    unsigned short dbits;
    std::memcpy(&dbits, p, 2);
    float d = __half2float(__ushort_as_half(dbits));
    const int8_t *qs = (const int8_t *)(p + 2);
    __half out[32];
    #pragma unroll
    for (int k = 0; k < 32; k++) out[k] = __float2half_rn(d * (float)qs[k]);
    __half2 *d2 = (__half2 *)(dst + b * 32);
    #pragma unroll
    for (int k = 0; k < 16; k++) d2[k] = *(const __half2 *)(out + 2 * k);
}

static __device__ inline float fg_fp16(const unsigned char *p) {
    unsigned short v;
    std::memcpy(&v, p, 2);
    return __half2float(__ushort_as_half(v));
}

__global__ void fg_dequant_q6_k(const unsigned char *__restrict__ src, __half *__restrict__ dst, size_t nblk) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    const unsigned char *wb = src + b * 210;
    float d = fg_fp16(wb + 208);
    __half *out = dst + b * 256;
    for (int seg = 0; seg < 2; seg++) {
        const unsigned char *q4o = wb + seg * 64;
        const unsigned char *qho = wb + 128 + seg * 32;
        for (int l = 0; l < 32; l++) {
            unsigned char lo = q4o[l];
            unsigned char hi = q4o[l + 32];
            unsigned char qh = qho[l];
            /* sub 0..31: low nibble, shift 0 */
            float v0 = ((float)((lo & 0xF) | (((qh >> 0) & 3u) << 4)) - 32.0f);
            /* sub 32..63: low nibble of q4o[l+32], shift 2 */
            float v1 = ((float)((hi & 0xF) | (((qh >> 2) & 3u) << 4)) - 32.0f);
            /* sub 64..95: high nibble of q4o[l], shift 4 */
            float v2 = ((float)((lo >> 4) | (((qh >> 4) & 3u) << 4)) - 32.0f);
            /* sub 96..127: high nibble of q4o[l+32], shift 6 */
            float v3 = ((float)((hi >> 4) | (((qh >> 6) & 3u) << 4)) - 32.0f);
            int g0 = seg * 8 + (l >> 4);
            int g1 = g0 + 2;
            int g2 = g0 + 1;
            int g3 = g0 + 3;
            /* element sub/16 group: sub 0..15 -> g0, 16..31 -> g0+1? */
            /* sub = l (0..31): group l/16 within 32-block */
            out[seg * 128 + l] = __float2half_rn(d * (float)(int8_t)wb[192 + seg * 8 + (l / 16)] * v0);
            out[seg * 128 + 32 + l] = __float2half_rn(d * (float)(int8_t)wb[192 + seg * 8 + (2 + l / 16)] * v1);
            out[seg * 128 + 64 + l] = __float2half_rn(d * (float)(int8_t)wb[192 + seg * 8 + (4 + l / 16)] * v2);
            out[seg * 128 + 96 + l] = __float2half_rn(d * (float)(int8_t)wb[192 + seg * 8 + (6 + l / 16)] * v3);
            (void)g0; (void)g1; (void)g2; (void)g3;
        }
    }
}

static __device__ inline void fg_unpack_k_scales(const unsigned char *scales12, unsigned char scales[8], unsigned char mins[8]) {
    const uint32_t KM1 = 0x3f3f3f3fu, KM2 = 0x0f0f0f0fu, KM3 = 0x03030303u;
    uint32_t ut[4];
    std::memcpy(ut, scales12, 12);
    ut[3] = ((ut[2] >> 4) & KM2) | (((ut[1] >> 6) & KM3) << 4);
    uint32_t uaux = ut[1] & KM1;
    ut[1] = (ut[2] & KM2) | (((ut[0] >> 6) & KM3) << 4);
    ut[2] = uaux;
    ut[0] &= KM1;
    unsigned char bytes[16];
    for (int i = 0; i < 4; i++) {
        bytes[4 * i + 0] = (unsigned char)(ut[i] & 0xffu);
        bytes[4 * i + 1] = (unsigned char)((ut[i] >> 8) & 0xffu);
        bytes[4 * i + 2] = (unsigned char)((ut[i] >> 16) & 0xffu);
        bytes[4 * i + 3] = (unsigned char)((ut[i] >> 24) & 0xffu);
    }
    std::memcpy(scales, bytes, 8);
    std::memcpy(mins, bytes + 8, 8);
}

__global__ void fg_dequant_q5_k(const unsigned char *__restrict__ src, __half *__restrict__ dst, size_t nblk) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    const unsigned char *wb = src + b * 176;
    float dw = fg_fp16(wb);
    float dminw = fg_fp16(wb + 2);
    unsigned char scales[8], mins[8];
    fg_unpack_k_scales(wb + 4, scales, mins);
    const unsigned char *q4 = wb + 48;
    const unsigned char *hm = wb + 16;
    __half *out = dst + b * 256;
    unsigned m = 1;
    for (int j = 0; j < 4; j++) {
        for (int l = 0; l < 32; l++) {
            float aux = (float)(q4[j * 32 + l] & 0xF);
            if (hm[l] & m) aux += 16.0f;
            out[j * 64 + l] = __float2half_rn(dw * (float)scales[j * 2] * aux - dminw * (float)mins[j * 2]);
        }
        m <<= 1;
        for (int l = 0; l < 32; l++) {
            float aux2 = (float)(q4[j * 32 + l] >> 4);
            if (hm[l] & m) aux2 += 16.0f;
            out[j * 64 + 32 + l] = __float2half_rn(dw * (float)scales[j * 2 + 1] * aux2 - dminw * (float)mins[j * 2 + 1]);
        }
        m <<= 1;
    }
}

int bn_fast_gemm_available(void) { return cublas_load(); }

int bn_fast_gemm_create(bn_fast_gemm **out) {
    if (!cublas_load()) return -1;
    bn_fast_gemm *g = (bn_fast_gemm *)std::calloc(1, sizeof(bn_fast_gemm));
    if (!g) { st_err("fast_gemm: calloc failed"); return -1; }
    if (g_cb.create(&g->handle) != CUBLAS_STATUS_SUCCESS) {
        std::free(g);
        st_err("fast_gemm: cublasCreate failed");
        return -1;
    }
    if (cudaMalloc(&g->w16, FG_SCRATCH_BYTES) != cudaSuccess) {
        g_cb.destroy(g->handle);
        std::free(g);
        st_err("fast_gemm: w16 alloc failed");
        return -1;
    }
    *out = g;
    return 0;
}

void bn_fast_gemm_destroy(bn_fast_gemm *g) {
    if (!g) return;
    if (g->w16) cudaFree(g->w16);
    if (g->x16) cudaFree(g->x16);
    if (g->handle) g_cb.destroy(g->handle);
    std::free(g);
}

int bn_fast_gemm_run(bn_fast_gemm *g, int fmt, const void *dev_w, const float *dev_x,
                     float *dev_y, size_t n_out, size_t n_in, int m, cudaStream_t stream) {
    if (!g || !dev_w || !dev_x || !dev_y || m < 1 || n_out == 0 || n_in == 0) {
        st_err("fast_gemm_run: bad args");
        return -1;
    }
    if (g_cb.setstream(g->handle, stream) != CUBLAS_STATUS_SUCCESS) {
        st_err("fast_gemm_run: cublasSetStream failed");
        return -1;
    }
    /* X cast (once per run). */
    size_t x_bytes = (size_t)m * n_in * sizeof(__half);
    if (x_bytes > g->x16_cap) {
        if (g->x16) cudaFree(g->x16);
        if (cudaMalloc(&g->x16, x_bytes) != cudaSuccess) {
            st_err("fast_gemm_run: x16 alloc failed");
            return -1;
        }
        g->x16_cap = x_bytes;
    }
    {
        size_t n = (size_t)m * n_in;
        fg_dequant_f32<<<((n + 255) / 256), 256, 0, stream>>>(
            (const float *)dev_x, ( __half *)g->x16, n);
    }
    const size_t row_bytes = [&] {
        switch (fmt) {
            case FG_FMT_F32: return n_in * 4;
            case FG_FMT_BF16: return n_in * 2;
            case FG_FMT_Q8_0: return (n_in / 32) * 34;
            case FG_FMT_Q5_K: return (n_in / 256) * 176;
            case FG_FMT_Q6_K: return (n_in / 256) * 210;
            default: return (size_t)0;
        }
    }();
    if (row_bytes == 0) { st_err("fast_gemm_run: bad fmt"); return -1; }
    size_t max_rows = FG_SCRATCH_BYTES / (2 * n_in);
    if (max_rows == 0) { st_err("fast_gemm_run: n_in too large for scratch"); return -1; }
    const float alpha = 1.0f, beta = 0.0f;
    for (size_t r0 = 0; r0 < n_out; r0 += max_rows) {
        size_t rows = (n_out - r0 < max_rows) ? (n_out - r0) : max_rows;
        const unsigned char *src = (const unsigned char *)dev_w + r0 * row_bytes;
        __half *dst = (__half *)g->w16;
        switch (fmt) {
            case FG_FMT_F32:
                fg_dequant_f32<<<((rows * n_in + 255) / 256), 256, 0, stream>>>(
                    (const float *)src, dst, rows * n_in);
                break;
            case FG_FMT_BF16:
                fg_dequant_bf16<<<((rows * n_in + 255) / 256), 256, 0, stream>>>(
                    (const unsigned short *)src, dst, rows * n_in);
                break;
            case FG_FMT_Q8_0:
                fg_dequant_q8_0<<<((rows * (n_in / 32) + 255) / 256), 256, 0, stream>>>(
                    src, dst, rows * (n_in / 32));
                break;
            case FG_FMT_Q6_K:
                fg_dequant_q6_k<<<((rows * (n_in / 256) + 255) / 256), 256, 0, stream>>>(
                    src, dst, rows * (n_in / 256));
                break;
            case FG_FMT_Q5_K:
                fg_dequant_q5_k<<<((rows * (n_in / 256) + 255) / 256), 256, 0, stream>>>(
                    src, dst, rows * (n_in / 256));
                break;
        }
        /* C[r0..][t] = W_tile[r0..][k] * X[t][k]^T, fp16 TC / fp32 acc.
         * transa=T on W16 (row-major [rows][k] == col-major [k][rows]),
         * transb=N on X16 (row-major [m][k] == col-major [k][m]),
         * ldc = n_out so dev_y is token-major [m][n_out]. */
        cublasStatus_t st = g_cb.gemmex(
            g->handle, CUBLAS_OP_T, CUBLAS_OP_N,
            (int)rows, (int)m, (int)n_in,
            &alpha, dst, CUDA_R_16F, (int)n_in,
            (__half *)g->x16, CUDA_R_16F, (int)n_in,
            &beta, dev_y + r0, CUDA_R_32F, (int)n_out,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            std::snprintf(g_st_err, sizeof(g_st_err), "fast_gemm: cublasGemmEx failed: %d", (int)st);
            return -1;
        }
    }
    return 0;
}
