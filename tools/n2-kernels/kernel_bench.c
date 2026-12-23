/* kernel_bench.c — N2-1 Step 3 GATE G-3b: standalone ceiling bench for the
 * Zen 4 AVX-512 routed-expert kernel pack (native/kernels-cpu).
 *
 * Measures the fused dequant->FMA kernels' EFFECTIVE throughput of slab bytes
 * consumed when the slabs are streamed from in-RAM (working set >> 96 MB L3, so
 * reads are DDR5-bound), 8 threads pinned one-per-physical-core (the exact
 * topology/pinning of tools/n2-ceilings/ddr5_bench.c, whose measured DDR5 read
 * ceiling is 58.75 GB/s). Gate: >= 75% of that = >= 44 GB/s effective, for
 * M=1 (GEMV) and M=4 (micro-GEMM), >= 6 interleaved medians.
 *
 * Per format: real gate geometry (2304 rows x 5120 cols = 20 QK_K blocks/row),
 * slab replicated to a >=1 GiB region so the stream is DDR-bound. Each thread
 * streams its own contiguous row range through ONE kernel call (the C lib is
 * single-threaded per call; 8 threads = 8 parallel calls = the engine's 8-core
 * row-chunk dispatch model). GB/s = slab bytes consumed / 1e9 / seconds.
 *
 * Checksums (sum of |y|) prove the work was real (no dead-code elimination).
 * ASCII only. No model files touched. No third-party code.
 *
 * Usage: kernel_bench.exe [trials] [target_mib] [output_path]
 */
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>

#include "bn_kernels.h"

#define NTHREADS 8
#define N_IN 5120            /* real gate geometry: n_embd = 20 * QK_K */
#define NBLK (N_IN / 256)    /* 20 blocks per row */

/* census byte shares (header-verified quant census, n21-step3) */
typedef struct { int fmt; const char *name; int bb; double share; } fmt_info;
static const fmt_info FMTS[] = {
    { BN_FMT_IQ2_S,   "IQ2_S",   82, 0.416 },
    { BN_FMT_IQ2_XXS, "IQ2_XXS", 66, 0.246 },
    { BN_FMT_IQ3_XXS, "IQ3_XXS", 98, 0.166 },
    { BN_FMT_IQ1_S,   "IQ1_S",   50, 0.113 },
    { BN_FMT_IQ2_XS,  "IQ2_XS",  74, 0.050 },
    { BN_FMT_Q2_K,    "Q2_K",    84, 0.009 },
};
#define NFMTS ((int)(sizeof(FMTS) / sizeof(FMTS[0])))

typedef struct {
    int fmt;
    const uint8_t *w;      /* this thread's row-range start */
    size_t rows;           /* rows this thread processes */
    size_t row_bytes;
    const float *x;        /* M=1: n_in; M=4: 4*n_in (ld_x=n_in) */
    float *y;              /* m * rows outputs */
    int m;                 /* 1 or 4 */
    size_t ld_x;
    volatile double *sink; /* checksum output */
    int idx;
} job_t;

static job_t g_jobs[NTHREADS];
static volatile double g_sink[NTHREADS];

static DWORD WINAPI gemv_worker(LPVOID pv) {
    job_t *j = (job_t *)pv;
    int rc;
    if (j->m == 1) {
        rc = bn_cpu_expert_gemv(j->fmt, j->w, j->rows * j->row_bytes, j->x, j->y,
                                j->rows, N_IN);
    } else {
        rc = bn_cpu_expert_mgemm(j->fmt, j->w, j->rows * j->row_bytes, j->x, j->ld_x,
                                 j->y, (size_t)j->m, j->rows, N_IN);
    }
    if (rc != 0) { *(j->sink) = -1.0; return 1; }
    double s = 0.0;
    for (size_t i = 0; i < (size_t)j->m * j->rows; i++) s += fabs((double)j->y[i]);
    *(j->sink) = s;
    return 0;
}

static void log_both(FILE *f, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); vfprintf(stdout, fmt, ap); va_end(ap);
    if (f) { va_list ap2; va_start(ap2, fmt); vfprintf(f, fmt, ap2); va_end(ap2); }
    fflush(stdout);
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

static int physical_cores(unsigned long long *masks, int max) {
    DWORD len = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) return 0;
    }
    char *buf = (char *)malloc(len);
    if (!buf) return 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
            (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) { free(buf); return 0; }
    int n = 0;
    char *p = buf;
    while (p < buf + len) {
        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX r = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)p;
        if (r->Relationship == RelationProcessorCore) {
            if (n < max && r->Processor.GroupCount >= 1)
                masks[n] = r->Processor.GroupMask[0].Mask;
            n++;
        }
        p += r->Size;
    }
    free(buf);
    return n;
}

static int popcount64(unsigned long long m) { int c = 0; while (m) { c += (int)(m & 1); m >>= 1; } return c; }

/* bound the fp16 d (and q2_k dmin) of every block so no NaN/Inf; d=0.5, dmin=0.25 */
static void bound_scales(uint8_t *w, size_t total_rows, int bb, int fmt) {
    size_t blocks = total_rows * NBLK;
    for (size_t b = 0; b < blocks; b++) {
        uint8_t *blk = w + b * (size_t)bb;
        if (fmt == BN_FMT_Q2_K) {
            blk[80] = 0x00; blk[81] = 0x38;  /* d = fp16(0.5) */
            blk[82] = 0x00; blk[83] = 0x34;  /* dmin = fp16(0.25) */
        } else {
            blk[0] = 0x00; blk[1] = 0x38;    /* d = fp16(0.5) */
        }
    }
}

int main(int argc, char **argv) {
    int trials = 7;
    size_t target_mib = 1024;
    const char *outPath = NULL;
    if (argc > 1) trials = atoi(argv[1]);
    if (argc > 2) target_mib = (size_t)atol(argv[2]);
    if (argc > 3) outPath = argv[3];
    if (trials < 2) { fprintf(stderr, "need >=2 trials\n"); return 2; }

    FILE *f = NULL;
    if (outPath) { f = fopen(outPath, "w"); if (!f) { fprintf(stderr, "cannot open %s\n", outPath); return 2; } }

    if (!bn_cpu_have_avx512()) {
        log_both(f, "ERROR: bn_cpu_have_avx512() == 0; this CPU cannot run the kernels\n");
        if (f) fclose(f);
        return 3;
    }
    log_both(f, "== kernel_bench: AVX-512 present; %d threads, target %zu MiB/format ==\n", NTHREADS, target_mib);

    unsigned long long masks[64];
    int ncores = physical_cores(masks, 64);
    if (ncores == 0) { fprintf(stderr, "topology query failed\n"); if (f) fclose(f); return 2; }
    int nt = ncores < NTHREADS ? ncores : NTHREADS;
    for (int t = 0; t < nt; t++) {
        unsigned long long m = masks[t];
        log_both(f, "thread %d -> core %d (LP bits:", t, t);
        for (int b = 0; b < 64; b++) if (m >> b & 1ULL) log_both(f, " %d", b);
        log_both(f, " )\n");
    }

    size_t target_bytes = target_mib * 1024 * 1024;
    LARGE_INTEGER fq, t0, t1;
    QueryPerformanceFrequency(&fq);
    double tick = 1.0 / (double)fq.QuadPart;

    /* x: 4 rows of N_IN (first row used for M=1) */
    float *x = (float *)malloc(4 * N_IN * sizeof(float));
    {
        unsigned long long s = 0x123456789abcdefull;
        for (size_t i = 0; i < 4 * N_IN; i++) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            x[i] = (float)(((double)(s >> 40) / 16777216.0) * 2.0 - 1.0);
        }
    }

    double rate_m1[NFMTS], rate_m4[NFMTS];

    for (int fi = 0; fi < NFMTS; fi++) {
        int bb = FMTS[fi].bb;
        size_t row_bytes = (size_t)NBLK * bb;
        size_t rows_total = (target_bytes + row_bytes - 1) / row_bytes;
        rows_total = (rows_total / nt) * nt; /* multiple of nt */
        size_t bytes_total = rows_total * row_bytes;
        size_t rows_per = rows_total / nt;

        uint8_t *w = (uint8_t *)VirtualAlloc(NULL, bytes_total, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!w) { fprintf(stderr, "VirtualAlloc %zu MiB failed\n", bytes_total >> 20); if (f) fclose(f); return 2; }
        /* fill with an LCG (u64 at a time), then bound scales */
        {
            unsigned long long s = 0x9e3779b97f4a7c15ull ^ (unsigned long long)fi;
            size_t n64 = bytes_total / 8;
            uint64_t *p64 = (uint64_t *)w;
            for (size_t i = 0; i < n64; i++) { s = s * 6364136223846793005ull + 1442695040888963407ull; p64[i] = s; }
            for (size_t i = n64 * 8; i < bytes_total; i++) w[i] = (uint8_t)(s >> 33);
        }
        bound_scales(w, rows_total, bb, FMTS[fi].fmt);

        float *ybuf = (float *)malloc((size_t)nt * 4 * rows_per * sizeof(float));
        double m1[64], m4[64];
        double ck_m1 = 0.0, ck_m4 = 0.0;

        for (int tr = 0; tr < trials; tr++) {
            /* ---- M=1 ---- */
            for (int t = 0; t < nt; t++) {
                g_jobs[t].fmt = FMTS[fi].fmt;
                g_jobs[t].w = w + (size_t)t * rows_per * row_bytes;
                g_jobs[t].rows = rows_per;
                g_jobs[t].row_bytes = row_bytes;
                g_jobs[t].x = x;
                g_jobs[t].y = ybuf + (size_t)t * 4 * rows_per;
                g_jobs[t].m = 1;
                g_jobs[t].ld_x = N_IN;
                g_jobs[t].sink = &g_sink[t];
                g_jobs[t].idx = t;
            }
            QueryPerformanceCounter(&t0);
            {
                HANDLE h[64];
                for (int t = 0; t < nt; t++) h[t] = CreateThread(NULL, 0, gemv_worker, &g_jobs[t], CREATE_SUSPENDED, NULL);
                for (int t = 0; t < nt; t++) SetThreadAffinityMask(h[t], masks[t]);
                for (int t = 0; t < nt; t++) ResumeThread(h[t]);
                for (int t = 0; t < nt; t++) { WaitForSingleObject(h[t], INFINITE); CloseHandle(h[t]); }
            }
            QueryPerformanceCounter(&t1);
            double sec = (double)(t1.QuadPart - t0.QuadPart) * tick;
            m1[tr] = (double)bytes_total / 1e9 / sec;
            for (int t = 0; t < nt; t++) ck_m1 += g_sink[t];
            double ms1 = sec * 1e3;

            /* ---- M=4 ---- */
            for (int t = 0; t < nt; t++) {
                g_jobs[t].m = 4;
                g_jobs[t].y = ybuf + (size_t)t * 4 * rows_per;
            }
            QueryPerformanceCounter(&t0);
            {
                HANDLE h[64];
                for (int t = 0; t < nt; t++) h[t] = CreateThread(NULL, 0, gemv_worker, &g_jobs[t], CREATE_SUSPENDED, NULL);
                for (int t = 0; t < nt; t++) SetThreadAffinityMask(h[t], masks[t]);
                for (int t = 0; t < nt; t++) ResumeThread(h[t]);
                for (int t = 0; t < nt; t++) { WaitForSingleObject(h[t], INFINITE); CloseHandle(h[t]); }
            }
            QueryPerformanceCounter(&t1);
            sec = (double)(t1.QuadPart - t0.QuadPart) * tick;
            m4[tr] = (double)bytes_total / 1e9 / sec;
            for (int t = 0; t < nt; t++) ck_m4 += g_sink[t];
            double ms4 = sec * 1e3;

            log_both(f, "TRIAL %-7s M=1 %8.2f ms %8.2f GB/s | M=4 %8.2f ms %8.2f GB/s\n",
                     FMTS[fi].name, ms1, m1[tr], ms4, m4[tr]);
        }
        /* stats: discard trial 0 (cold), median of the rest */
        int used = trials - 1;
        double s1[64], s4[64];
        for (int i = 0; i < used; i++) { s1[i] = m1[i + 1]; s4[i] = m4[i + 1]; }
        qsort(s1, used, sizeof(double), cmp_dbl);
        qsort(s4, used, sizeof(double), cmp_dbl);
        double med1 = (used % 2) ? s1[used / 2] : 0.5 * (s1[used / 2 - 1] + s1[used / 2]);
        double med4 = (used % 2) ? s4[used / 2] : 0.5 * (s4[used / 2 - 1] + s4[used / 2]);
        rate_m1[fi] = med1;
        rate_m4[fi] = med4;
        log_both(f, "SUMMARY %-7s rows=%zu (%zu MiB) M=1 median=%.2f GB/s [%.2f..%.2f] | M=4 median=%.2f GB/s [%.2f..%.2f] ck=%.0f/%.0f\n",
                 FMTS[fi].name, rows_total, bytes_total >> 20, med1, s1[0], s1[used - 1],
                 med4, s4[0], s4[used - 1], ck_m1, ck_m4);

        VirtualFree(w, 0, MEM_RELEASE);
        free(ybuf);
    }

    /* byte-weighted aggregate: total bytes / total time across the real census mix.
     * Each format streamed bytes_total; weight by census share -> harmonic. */
    double agg_m1 = 0.0, agg_m4 = 0.0; /* = sum(share*bytes) / sum(share*bytes/rate) */
    {
        double num = 0.0, den1 = 0.0, den4 = 0.0;
        for (int fi = 0; fi < NFMTS; fi++) {
            double wgt = FMTS[fi].share;
            num += wgt;
            den1 += wgt / rate_m1[fi];
            den4 += wgt / rate_m4[fi];
        }
        agg_m1 = num / den1;
        agg_m4 = num / den4;
    }
    log_both(f, "\n== AGGREGATE (byte-weighted over census mix) ==\n");
    log_both(f, "M=1 aggregate effective = %.2f GB/s (gate >= 44.0)\n", agg_m1);
    log_both(f, "M=4 aggregate effective = %.2f GB/s (gate >= 44.0)\n", agg_m4);
    log_both(f, "(per-format checksums above are nonzero => work was real)\n");

    if (f) fclose(f);
    return 0;
}