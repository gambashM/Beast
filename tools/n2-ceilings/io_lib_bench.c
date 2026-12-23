/* io_lib_bench.c - N2-1 Step 2 ceiling gate (G-a): does the batched async
 * Direct I/O library reach the SN850X QD8 ceiling on the engine's real access
 * pattern?
 *
 * Candidate : beast_io_read_batch, QD8, expert-slab-sized jobs (2.2 MiB =
 *             ffn_gate_exps per-expert slab, docs/native/deepseek41-tensors.json)
 *             at REAL unaligned offsets from the real model shard (read-only).
 *             Job table = blk.0/1/2 ffn_gate_exps (1152 slabs); trial t reads
 *             slabs [t*128, (t+1)*128) = 294.9 MB, disjoint across the 9
 *             trials (no page-cache carryover; see protocol note).
 * Control 1 : buffered sync (CreateFile WITHOUT NO_BUFFERING, seek + ReadFile
 *             per job) ? today's engine behavior (std File seek+read_exact).
 * Control 2 : beast_io_read_batch with QD1 ? isolates async vs sync while
 *             keeping the identical staging/memcpy path.
 * Engram    : 4096 random 4 KiB-aligned ops over shard 6's 126 GiB table via
 *             the library at QD48 (owner's anchor QD) vs QD1 sequential;
 *             compare against the N2-0 anchor (54,376 IOPS / 0.444 ms).
 *
 * Protocol: per trial the region ROTATES (distinct 1.10 GiB span per trial;
 * buffered reads of a region slow subsequent Direct I/O of the SAME region
 * ~40% via NTFS cache interference — measured 2026-12-21 — and the engine
 * never buffered-reads expert slabs, so the candidate must not be measured
 * under it). Order per trial: candidate -> control2 -> control1 (Direct I/O
 * leaves the page cache untouched; control1 last = honest cold-buffered).
 * 9 trials, FIRST (cold) discarded, medians reported (same as N2-0).
 * Gate G-a: candidate >= 4.7 GB/s (within ~10% of the measured 5.264 GB/s
 * seq QD8 wave anchor; the rolling window may exceed it).
 *
 * NOTHING is ever written to any file. ASCII only.
 * Usage: io_lib_bench.exe [trials] [output_path]
 */
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <time.h>

#include "../../native/io-c/beast_io.h"

#define SLAB        ((size_t)2304000)  /* blk.0-9 ffn_gate_exps per-expert slab */
#define N_EXPERTS   384
#define GATE_TENSORS 3                 /* blk.0/1/2 ffn_gate_exps (shard 2)     */
#define TILE_SLABS  (GATE_TENSORS * N_EXPERTS) /* 1152 distinct slabs           */
#define NJOB_SEQ    (TILE_SLABS / 9)   /* 128 jobs = 294.9 MB per trial          */
#define ENGRAM_OPS  4096
#define ENGRAM_SZ   4096
#define ENGRAM_QD   48

/* Real tensor locations (docs/native/deepseek41-tensors.json, read 2026-12-21;
 * shard 2 = DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00006.gguf). Every
 * offset % 4096 != 0 ? the unaligned case the library must stage. */
static const char *SHARD2 = "C:\\Beast\\models\\DeepSeek-1214\\UD-IQ2_XXS\\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00006.gguf";
static const char *SHARD6 = "C:\\Beast\\models\\DeepSeek-1214\\UD-IQ2_XXS\\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf";
static const unsigned long long GATE_OFF[3] = { 2879757472ULL, 6271723168ULL, 9403512992ULL };

static void log_both(FILE *f, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stdout, fmt, ap);
    va_end(ap);
    if (f) { va_start(ap, fmt); vfprintf(f, fmt, ap); va_end(ap); }
    fflush(stdout);
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

static void print_stats(FILE *f, const char *label, double *v, int n, const char *unit) {
    double s[64];
    int used = n - 1; /* drop cold trial 0 */
    if (used > 64) used = 64;
    for (int i = 0; i < used; i++) s[i] = v[i + 1];
    qsort(s, used, sizeof(double), cmp_dbl);
    double med = (used % 2) ? s[used / 2] : 0.5 * (s[used / 2 - 1] + s[used / 2]);
    log_both(f, "SUMMARY %-22s trials=%d used=%d median=%.3f %s min=%.3f max=%.3f\n",
             label, n, used, med, unit, s[0], s[used - 1]);
}

static void fail(const char *what, DWORD err) {
    fprintf(stderr, "FATAL: %s failed (%lu)\n", what, err);
    exit(2);
}

static void fail_lib(const char *what, beast_io_file *dio) {
    fprintf(stderr, "FATAL: %s failed: %s (GetLastError=%lu)\n", what,
            beast_io_last_error(dio), GetLastError());
    exit(2);
}

/* Control 1: buffered sync seek+read per job (std-equivalent). */
static double run_buffered_sync(HANDLE h, const unsigned long long *offs,
                                uint8_t *dst_base, int njobs) {
    LARGE_INTEGER t0, t1, fq;
    QueryPerformanceFrequency(&fq);
    QueryPerformanceCounter(&t0);
    for (int j = 0; j < njobs; j++) {
        LARGE_INTEGER off;
        off.QuadPart = (LONGLONG)offs[j];
        if (!SetFilePointerEx(h, off, NULL, FILE_BEGIN)) fail("SetFilePointerEx", GetLastError());
        size_t done = 0;
        uint8_t *d = dst_base + (size_t)j * SLAB;
        while (done < SLAB) {
            DWORD got = 0;
            if (!ReadFile(h, d + done, (DWORD)(SLAB - done), &got, NULL))
                fail("ReadFile buffered", GetLastError());
            if (got == 0) fail("ReadFile buffered short (EOF)", 0);
            done += got;
        }
    }
    QueryPerformanceCounter(&t1);
    return (double)(t1.QuadPart - t0.QuadPart) * 1e9 / (double)fq.QuadPart; /* ns */
}

int main(int argc, char **argv) {
    int trials = 9;
    const char *outPath = NULL;
    if (argc > 1) trials = atoi(argv[1]);
    if (argc > 2) outPath = argv[2];
    if (trials < 2) { fprintf(stderr, "need >=2 trials (first is cold, discarded)\n"); return 2; }

    FILE *f = NULL;
    if (outPath) { f = fopen(outPath, "w"); if (!f) { fprintf(stderr, "cannot open %s\n", outPath); return 2; } }

    log_both(f, "io_lib_bench: alignment=%u (library guarantee)\n", beast_io_alignment());
    log_both(f, "slab=%zu B (%.2f MiB) njobs=%d (%.2f GiB/trial) engram=%d x %d B QD%d\n",
             SLAB, (double)SLAB / 1048576.0, NJOB_SEQ,
             (double)NJOB_SEQ * SLAB / (1024.0 * 1024.0 * 1024.0), ENGRAM_OPS, ENGRAM_SZ, ENGRAM_QD);

    /* ---- sequential-slab job table: tiled real unaligned offsets ----
     * blk.0/1/2 ffn_gate_exps = 1152 distinct 2.2 MiB slabs. Trial t reads
     * slabs [t*128, (t+1)*128): 9 trials x 128 = 1152 = exactly the tile, so
     * every trial's span is DISTINCT (no page-cache carryover between trials:
     * ctrl1 stays cold, candidate/control2 stay interference-free — buffered
     * reads of a region slow subsequent Direct I/O of the SAME region ~40%,
     * measured 2026-12-21). */
    static unsigned long long tile_offs[TILE_SLABS];
    for (int t = 0; t < GATE_TENSORS; t++) {
        for (int e = 0; e < N_EXPERTS; e++) {
            tile_offs[t * N_EXPERTS + e] = GATE_OFF[t] + (unsigned long long)e * SLAB;
            if (tile_offs[t * N_EXPERTS + e] % 4096 == 0) {
                fprintf(stderr, "slab %d unexpectedly aligned\n", t * N_EXPERTS + e);
                return 2;
            }
        }
    }

    /* dst buffers (one block; dst alignment is irrelevant to the library) */
    size_t seqBytes = (size_t)NJOB_SEQ * SLAB;
    uint8_t *seqDst = (uint8_t *)VirtualAlloc(NULL, seqBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!seqDst) fail("VirtualAlloc seqDst", GetLastError());

    HANDLE hBuf = CreateFileA(SHARD2, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              NULL, OPEN_EXISTING, 0, NULL); /* buffered control */
    if (hBuf == INVALID_HANDLE_VALUE) fail("CreateFile buffered shard2", GetLastError());
    beast_io_file *dio2 = beast_io_open(SHARD2, 64);
    if (!dio2) fail("beast_io_open shard2", GetLastError());

    static beast_io_job jobs[NJOB_SEQ];
    for (int j = 0; j < NJOB_SEQ; j++) {
        jobs[j].length = SLAB;
        jobs[j].dst = seqDst + (size_t)j * SLAB;
    }

    double ctrl1[64], cand[64], ctrl2[64];
    /* Order per trial: candidate -> control2 -> control1. Direct I/O leaves
     * the page cache untouched, so candidate/control2 (first) are measured
     * clean; control1 (last) reads its trial-distinct cold region buffered =
     * honest cold-buffered numbers. Trial regions are disjoint (tile rotation,
     * see job-table comment): buffered reads of a region slow subsequent
     * Direct I/O of the SAME region ~40% (NTFS cache interference, measured
     * 2026-12-21), and the engine never buffered-reads expert slabs. */
    static unsigned long long trial_offs[NJOB_SEQ];
    for (int tr = 0; tr < trials; tr++) {
        for (int j = 0; j < NJOB_SEQ; j++) {
            trial_offs[j] = tile_offs[tr * NJOB_SEQ + j];
            jobs[j].offset = trial_offs[j];
        }
        /* interleave: candidate -> control2 -> control1 (see above) */
        LARGE_INTEGER t0, t1, fq;
        QueryPerformanceFrequency(&fq);
        double tick = 1.0 / (double)fq.QuadPart;

        QueryPerformanceCounter(&t0);
        if (beast_io_read_batch(dio2, jobs, NJOB_SEQ, 8) != 0)
            fail_lib("beast_io_read_batch QD8", dio2);
        QueryPerformanceCounter(&t1);
        double secC = (double)(t1.QuadPart - t0.QuadPart) * tick;

        QueryPerformanceCounter(&t0);
        if (beast_io_read_batch(dio2, jobs, NJOB_SEQ, 1) != 0)
            fail_lib("beast_io_read_batch QD1", dio2);
        QueryPerformanceCounter(&t1);
        double sec2 = (double)(t1.QuadPart - t0.QuadPart) * tick;

        double ns1 = run_buffered_sync(hBuf, trial_offs, seqDst, NJOB_SEQ);

        double gbs1 = (double)NJOB_SEQ * SLAB / 1e9 / (ns1 * 1e-9);
        double gbsC = (double)NJOB_SEQ * SLAB / 1e9 / secC;
        double gbs2 = (double)NJOB_SEQ * SLAB / 1e9 / sec2;
        ctrl1[tr] = gbs1; cand[tr] = gbsC; ctrl2[tr] = gbs2;
        log_both(f, "TRIAL seq %2d cand QD8 %8.2f ms %7.3f GB/s | ctrl2 QD1 %8.2f ms %7.3f GB/s | ctrl1-buffered %8.2f ms %7.3f GB/s\n",
                 tr + 1, secC * 1e3, gbsC, sec2 * 1e3, gbs2, ns1 * 1e-6, gbs1);
    }

    /* byte-identity cross-check (once, after the trials): QD8 vs QD1 vs
     * buffered-sync must return identical bytes for the same 16 jobs. */
    {
        static beast_io_job refJobs[16];
        size_t refBytes = (size_t)16 * SLAB;
        uint8_t *refA = (uint8_t *)VirtualAlloc(NULL, refBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        uint8_t *refB = (uint8_t *)VirtualAlloc(NULL, refBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        uint8_t *refC = (uint8_t *)VirtualAlloc(NULL, refBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!refA || !refB || !refC) fail("VirtualAlloc cross-check", GetLastError());
        for (int j = 0; j < 16; j++) {
            refJobs[j] = jobs[j];
            refJobs[j].dst = refA + (size_t)j * SLAB;
        }
        if (beast_io_read_batch(dio2, refJobs, 16, 8) != 0) fail_lib("cross-check QD8", dio2);
        for (int j = 0; j < 16; j++) refJobs[j].dst = refB + (size_t)j * SLAB;
        if (beast_io_read_batch(dio2, refJobs, 16, 1) != 0) fail_lib("cross-check QD1", dio2);
        double ns = run_buffered_sync(hBuf, tile_offs + (trials - 1) * NJOB_SEQ, refC, 16);
        (void)ns;
        int bad = 0;
        for (size_t i = 0; i < refBytes; i++) {
            if (refA[i] != refB[i] || refA[i] != refC[i]) { bad = 1; break; }
        }
        VirtualFree(refB, 0, MEM_RELEASE);
        VirtualFree(refC, 0, MEM_RELEASE);
        log_both(f, "cross-check QD8 vs QD1 vs buffered (16 slabs): %s\n",
                 bad ? "MISMATCH" : "identical");
        VirtualFree(refA, 0, MEM_RELEASE);
        if (bad) return 3;
    }

    /* ---- engram pattern: random 4 KiB over shard 6's table region ---- */
    beast_io_file *dio6 = beast_io_open(SHARD6, 64);
    if (!dio6) fail("beast_io_open shard6", GetLastError());
    size_t engBytes = (size_t)ENGRAM_OPS * ENGRAM_SZ;
    uint8_t *engDst = (uint8_t *)VirtualAlloc(NULL, engBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!engDst) fail("VirtualAlloc engDst", GetLastError());
    static beast_io_job ejobs[ENGRAM_OPS];
    /* fixed pseudo-random 4 KiB-aligned offsets spread over the engram table
     * region [192, 192 + 135172021600) = [192, 135172021792) (= shard-6 EOF):
     * first aligned offset >= 192 is 4096; last slot keeps offset+4096 <= EOF. */
    unsigned long long firstSlot = 4096ULL >> 12; /* offset 4096 */
    unsigned long long lastSlot = (135172021792ULL - 4096ULL) >> 12;
    srand(1234);
    for (int j = 0; j < ENGRAM_OPS; j++) {
        unsigned long long slot = firstSlot +
            ((unsigned long long)(rand() & 0xFFFFF) << 32 | (unsigned long long)rand()) %
                (lastSlot - firstSlot + 1);
        ejobs[j].offset = slot << 12;
        ejobs[j].length = ENGRAM_SZ;
        ejobs[j].dst = engDst + (size_t)j * ENGRAM_SZ;
    }
    double eQd48[64], eQd1[64];
    for (int tr = 0; tr < trials; tr++) {
        LARGE_INTEGER t0, t1, fq;
        QueryPerformanceFrequency(&fq);
        double tick = 1.0 / (double)fq.QuadPart;
        QueryPerformanceCounter(&t0);
        if (beast_io_read_batch(dio6, ejobs, ENGRAM_OPS, 1) != 0) fail_lib("engram QD1", dio6);
        QueryPerformanceCounter(&t1);
        double sec1 = (double)(t1.QuadPart - t0.QuadPart) * tick;
        QueryPerformanceCounter(&t0);
        if (beast_io_read_batch(dio6, ejobs, ENGRAM_OPS, ENGRAM_QD) != 0) fail_lib("engram QD48", dio6);
        QueryPerformanceCounter(&t1);
        double sec48 = (double)(t1.QuadPart - t0.QuadPart) * tick;
        eQd1[tr] = (double)ENGRAM_OPS / sec1;
        eQd48[tr] = (double)ENGRAM_OPS / sec48;
        log_both(f, "TRIAL eng  %2d QD1 %8.2f ms %10.0f IOPS | QD48 %8.2f ms %10.0f IOPS (lat~%.3f ms)\n",
                 tr + 1, sec1 * 1e3, eQd1[tr], sec48 * 1e3, eQd48[tr],
                 ENGRAM_QD / eQd48[tr] * 1e3);
    }

    print_stats(f, "seq-ctrl1-buffered", ctrl1, trials, "GB/s");
    print_stats(f, "seq-ctrl2-QD1", ctrl2, trials, "GB/s");
    print_stats(f, "seq-cand-QD8", cand, trials, "GB/s");
    print_stats(f, "engram-QD48-IOPS", eQd48, trials, "IOPS");
    print_stats(f, "engram-QD1-IOPS", eQd1, trials, "IOPS");
    log_both(f, "anchor: N2-0 seq QD8 5.264 GB/s; rnd4K QD48 54376 IOPS / 0.444 ms\n");

    CloseHandle(hBuf);
    beast_io_close(dio2);
    beast_io_close(dio6);
    VirtualFree(seqDst, 0, MEM_RELEASE);
    VirtualFree(engDst, 0, MEM_RELEASE);
    if (f) fclose(f);
    return 0;
}
