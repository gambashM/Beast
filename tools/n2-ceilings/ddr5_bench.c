/* ddr5_bench.c - sustained DDR5 read/copy bandwidth microbenchmark (N2-0).
 *
 * Streams and copies two >=2 GiB VirtualAlloc'd buffers (>> 96 MB L3) with
 * NTHREADS threads pinned one-per-physical-core. Physical-core topology comes
 * from GetLogicalProcessorInformationEx(RelationProcessorCore); the mapping is
 * printed so it can be verified against the 7800X3D (8C/16T).
 *
 * Read benchmark: 8 threads stream disjoint 256 MiB chunks, each summing the
 * chunk into 4 accumulators and storing the result through a volatile sink
 * (prevents dead-code elimination). Copy benchmark: parallel memcpy of the
 * same disjoint chunks into a second buffer.
 *
 * GB/s = bytes / 1e9 / seconds (decimal GB, not GiB).
 * Trials: default 9; the FIRST (cold) trial is discarded from the statistics.
 *
 * ASCII only. No model files touched. No third-party code.
 * Usage: ddr5_bench.exe [trials] [output_path]
 */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#define BUF_BYTES ((size_t)2 * 1024 * 1024 * 1024) /* 2 GiB per buffer */
#define NTHREADS 8

typedef struct {
    const unsigned char *src; /* NULL => read bench (sum) */
    unsigned char *dst;       /* copy bench destination   */
    size_t off, len;
    volatile unsigned long long *sink;
    int idx;
} job_t;

static job_t g_jobs[NTHREADS];
static volatile unsigned long long g_sink[NTHREADS];

/* ---------------- workers ---------------- */

static DWORD WINAPI read_worker(LPVOID pv) {
    job_t *j = (job_t *)pv;
    const unsigned long long *p = (const unsigned long long *)(j->src + j->off);
    size_t n = j->len / sizeof(unsigned long long); /* len is a multiple of 32 */
    unsigned long long a = 0, b = 0, c = 0, d = 0;
    for (size_t i = 0; i + 3 < n; i += 4) {
        a += p[i]; b += p[i + 1]; c += p[i + 2]; d += p[i + 3];
    }
    *(j->sink) = a + b + c + d; /* volatile store: read cannot be elided */
    return 0;
}

static DWORD WINAPI copy_worker(LPVOID pv) {
    job_t *j = (job_t *)pv;
    memcpy(j->dst + j->off, j->src + j->off, j->len);
    return 0;
}

/* ---------------- helpers ---------------- */

static void log_both(FILE *f, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stdout, fmt, ap);
    va_end(ap);
    if (f) {
        va_start(ap, fmt);
        vfprintf(f, fmt, ap);
        va_end(ap);
    }
    fflush(stdout);
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

static void print_stats(FILE *f, const char *label, double *v, int n,
                        int used, const char *unit) {
    /* v[0] is the cold trial; stats use v[1..n-1] (used entries) */
    double s[64];
    if (used > 64) used = 64;
    for (int i = 0; i < used; i++) s[i] = v[i + 1];
    qsort(s, used, sizeof(double), cmp_dbl);
    double med = (used % 2) ? s[used / 2] : 0.5 * (s[used / 2 - 1] + s[used / 2]);
    log_both(f, "SUMMARY %-14s trials=%d used=%d median=%.2f %s min=%.2f max=%.2f\n",
             label, n, used, med, unit, s[0], s[used - 1]);
}

/* ---------------- topology ---------------- */

/* Collect one affinity mask per physical core. Returns core count. */
static int physical_cores(unsigned long long *masks, int max) {
    DWORD len = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len)) {
        /* size query fails with ERROR_INSUFFICIENT_BUFFER by design */
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
            fprintf(stderr, "GetLogicalProcessorInformationEx size query failed (%lu)\n",
                    GetLastError());
            return 0;
        }
    }
    char *buf = (char *)malloc(len);
    if (!buf) return 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        fprintf(stderr, "GetLogicalProcessorInformationEx failed (%lu)\n", GetLastError());
        free(buf);
        return 0;
    }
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

static int popcount64(unsigned long long m) {
    int c = 0;
    while (m) { c += (int)(m & 1ULL); m >>= 1; }
    return c;
}

/* ---------------- main ---------------- */

int main(int argc, char **argv) {
    int trials = 9;
    const char *outPath = NULL;
    if (argc > 1) trials = atoi(argv[1]);
    if (argc > 2) outPath = argv[2];
    if (trials < 2) { fprintf(stderr, "need >=2 trials (first is cold, discarded)\n"); return 2; }

    FILE *f = NULL;
    if (outPath) { f = fopen(outPath, "w"); if (!f) { fprintf(stderr, "cannot open %s\n", outPath); return 2; } }

    unsigned long long masks[64];
    int ncores = physical_cores(masks, 64);
    if (ncores == 0) { fprintf(stderr, "topology query failed\n"); if (f) fclose(f); return 2; }
    log_both(f, "== ddr5_bench: physical-core topology ==\n");
    int nt = ncores < NTHREADS ? ncores : NTHREADS;
    for (int i = 0; i < ncores; i++) {
        int bits = 0; unsigned long long m = masks[i];
        log_both(f, "core %d: mask=0x%04llx (%d logical)\n", i, m, popcount64(m));
        (void)bits;
    }
    log_both(f, "pinning %d threads, thread t -> physical core t mask\n", nt);
    for (int t = 0; t < nt; t++) {
        /* print the logical processor indices each thread may run on */
        unsigned long long m = masks[t];
        log_both(f, "thread %d -> core %d (LP bits:", t, t);
        for (int b = 0; b < 64; b++) if (m >> b & 1ULL) log_both(f, " %d", b);
        log_both(f, " )\n");
    }

    void *src = VirtualAlloc(NULL, BUF_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    void *dst = VirtualAlloc(NULL, BUF_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!src || !dst) { fprintf(stderr, "VirtualAlloc failed (%lu)\n", GetLastError()); if (f) fclose(f); return 2; }
    log_both(f, "buffers: src=%p dst=%p each %zu MiB (page-aligned)\n", src, dst, BUF_BYTES >> 20);

    /* fill both buffers in parallel so trials run on committed, touched pages */
    for (int pass = 0; pass < 1; pass++) {
        HANDLE h[64];
        for (int t = 0; t < nt; t++) {
            size_t chunk = BUF_BYTES / nt;
            memset((unsigned char *)src + t * chunk, (pass + 1) & 0xFF, chunk);
            memset((unsigned char *)dst + t * chunk, 0x5A, chunk);
        }
        for (int t = 0; t < nt; t++) (void)h[t];
    }

    LARGE_INTEGER fq, t0, t1;
    QueryPerformanceFrequency(&fq);
    double tick = 1.0 / (double)fq.QuadPart;

    double rd[64], cp[64];
    unsigned long long checksum = 0;

    for (int tr = 0; tr < trials; tr++) {
        /* ---- read ---- */
        for (int t = 0; t < nt; t++) {
            size_t chunk = BUF_BYTES / nt;
            g_jobs[t].src = (const unsigned char *)src;
            g_jobs[t].dst = NULL;
            g_jobs[t].off = (size_t)t * chunk;
            g_jobs[t].len = chunk;
            g_jobs[t].sink = &g_sink[t];
            g_jobs[t].idx = t;
        }
        QueryPerformanceCounter(&t0);
        {
            HANDLE h[64];
            for (int t = 0; t < nt; t++)
                h[t] = CreateThread(NULL, 0, read_worker, &g_jobs[t], CREATE_SUSPENDED, NULL);
            for (int t = 0; t < nt; t++) SetThreadAffinityMask(h[t], masks[t]);
            for (int t = 0; t < nt; t++) ResumeThread(h[t]);
            for (int t = 0; t < nt; t++) { WaitForSingleObject(h[t], INFINITE); CloseHandle(h[t]); }
        }
        QueryPerformanceCounter(&t1);
        double sec = (double)(t1.QuadPart - t0.QuadPart) * tick;
        rd[tr] = (double)BUF_BYTES / 1e9 / sec;
        for (int t = 0; t < nt; t++) checksum += g_sink[t];
        log_both(f, "TRIAL read  %d %8.2f ms %8.2f GB/s\n", tr + 1, sec * 1e3, rd[tr]);

        /* ---- copy ---- */
        for (int t = 0; t < nt; t++) {
            size_t chunk = BUF_BYTES / nt;
            g_jobs[t].src = (const unsigned char *)src;
            g_jobs[t].dst = (unsigned char *)dst;
            g_jobs[t].off = (size_t)t * chunk;
            g_jobs[t].len = chunk;
        }
        QueryPerformanceCounter(&t0);
        {
            HANDLE h[64];
            for (int t = 0; t < nt; t++)
                h[t] = CreateThread(NULL, 0, copy_worker, &g_jobs[t], CREATE_SUSPENDED, NULL);
            for (int t = 0; t < nt; t++) SetThreadAffinityMask(h[t], masks[t]);
            for (int t = 0; t < nt; t++) ResumeThread(h[t]);
            for (int t = 0; t < nt; t++) { WaitForSingleObject(h[t], INFINITE); CloseHandle(h[t]); }
        }
        QueryPerformanceCounter(&t1);
        sec = (double)(t1.QuadPart - t0.QuadPart) * tick;
        cp[tr] = (double)BUF_BYTES / 1e9 / sec;
        log_both(f, "TRIAL copy  %d %8.2f ms %8.2f GB/s\n", tr + 1, sec * 1e3, cp[tr]);
    }

    print_stats(f, "ddr5-read", rd, trials, trials - 1, "GB/s");
    print_stats(f, "ddr5-copy", cp, trials, trials - 1, "GB/s");
    log_both(f, "checksum=%llu (nonzero => reads were real)\n", checksum);

    VirtualFree(src, 0, MEM_RELEASE);
    VirtualFree(dst, 0, MEM_RELEASE);
    if (f) fclose(f);
    return 0;
}