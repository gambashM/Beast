/* nvme_bench.c - WD_BLACK SN850X Direct-I/O bandwidth microbenchmark (N2-0).
 *
 * Opens a model shard READ-ONLY with FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED.
 * All buffers VirtualAlloc'd (page-aligned), all offsets/lengths 4 KiB-aligned.
 * NOTHING is ever written to the file.
 *
 * Benchmarks:
 *  1) Aligned sequential streaming: 1 MiB blocks over a 3 GiB region, issued in
 *     waves of exactly QD overlapped ReadFiles (all outstanding simultaneously),
 *     QD = 1, 2, 4, 8. GB/s = bytes / 1e9 / seconds.
 *  2) 48-way concurrent random 4 KiB: 4096 random 4-KiB-aligned offsets spread
 *     over the whole shard, issued 48 at a time. Each op's completion is
 *     timestamped when its event signals, giving true per-op latency; IOPS =
 *     ops / total time; aggregate GB/s = 4 KiB * IOPS / 1e9.
 *
 * Shard paths are fixed (read-only targets, on C:). Falls back to shard 2 if
 * shard 6 cannot be opened. Trials: default 9; FIRST (cold) trial discarded.
 *
 * ASCII only. Usage: nvme_bench.exe [trials] [output_path]
 */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <time.h>

#define BLOCK        ((size_t)1024 * 1024)            /* 1 MiB sequential block */
#define SEQ_REGION   ((size_t)3 * 1024 * 1024 * 1024) /* 3 GiB per sequential trial */
#define SEQ_NBLOCKS  (SEQ_REGION / BLOCK)             /* 3072 */
#define MAXQD        8
#define RAND_QD      48
#define RAND_OPS     4096
#define RAND_SIZE    4096

static const char *SHARD6 = "C:\\Beast\\models\\DeepSeek-1214\\UD-IQ2_XXS\\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf";
static const char *SHARD2 = "C:\\Beast\\models\\DeepSeek-1214\\UD-IQ2_XXS\\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00006.gguf";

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
    log_both(f, "SUMMARY %-18s trials=%d used=%d median=%.3f %s min=%.3f max=%.3f\n",
             label, n, used, med, unit, s[0], s[used - 1]);
}

/* Open read-only, Direct I/O. Returns INVALID_HANDLE_VALUE on failure. */
static HANDLE open_direct(const char *path) {
    HANDLE h = CreateFileA(path, GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE,
                           NULL, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
    if (h == INVALID_HANDLE_VALUE)
        fprintf(stderr, "[warn] cannot open %s (%lu)\n", path, GetLastError());
    return h;
}

static void fail(const char *what, DWORD err) {
    fprintf(stderr, "FATAL: %s failed (%lu)\n", what, err);
    exit(2);
}

int main(int argc, char **argv) {
    int trials = 9;
    const char *outPath = NULL;
    if (argc > 1) trials = atoi(argv[1]);
    if (argc > 2) outPath = argv[2];
    if (trials < 2) { fprintf(stderr, "need >=2 trials (first is cold, discarded)\n"); return 2; }

    FILE *f = NULL;
    if (outPath) { f = fopen(outPath, "w"); if (!f) { fprintf(stderr, "cannot open %s\n", outPath); return 2; } }

    HANDLE h6 = open_direct(SHARD6);
    HANDLE h2 = INVALID_HANDLE_VALUE;
    HANDLE hSeq, hRand;
    if (h6 != INVALID_HANDLE_VALUE) {
        hSeq = h6; hRand = h6;
        log_both(f, "shard: %s (primary)\n", SHARD6);
    } else {
        h2 = open_direct(SHARD2);
        if (h2 == INVALID_HANDLE_VALUE) { fprintf(stderr, "no shard could be opened\n"); return 2; }
        hSeq = h2; hRand = h2;
        log_both(f, "shard: %s (fallback; shard 6 unavailable)\n", SHARD2);
    }

    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(hRand, &fsz)) fail("GetFileSizeEx", GetLastError());
    unsigned long long fsize = (unsigned long long)fsz.QuadPart;
    log_both(f, "file size: %llu bytes (%.2f GiB)\n", fsize, (double)fsize / (1024 * 1024 * 1024));

    /* ---- aligned buffers ---- */
    size_t seqBufBytes = ((size_t)MAXQD * BLOCK + 0x1FFFFF) & ~(size_t)0x1FFFFF; /* 2 MiB-aligned, 8 MiB */
    void *seqBuf = VirtualAlloc(NULL, seqBufBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    size_t rndBufBytes = ((size_t)RAND_QD * RAND_SIZE + 0xFFFF) & ~(size_t)0xFFFF; /* 256 KiB */
    void *rndBuf = VirtualAlloc(NULL, rndBufBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!seqBuf || !rndBuf) fail("VirtualAlloc", GetLastError());
    log_both(f, "seq buffer %p (%zu KiB), rand buffer %p (%zu KiB), page-aligned\n",
             seqBuf, seqBufBytes >> 10, rndBuf, rndBufBytes >> 10);

    OVERLAPPED ovSeq[MAXQD], ovRnd[RAND_QD];
    HANDLE evSeq[MAXQD], evRnd[RAND_QD];
    for (int i = 0; i < MAXQD; i++) {
        evSeq[i] = CreateEvent(NULL, FALSE, FALSE, NULL);
        if (!evSeq[i]) fail("CreateEvent", GetLastError());
    }
    for (int i = 0; i < RAND_QD; i++) {
        evRnd[i] = CreateEvent(NULL, FALSE, FALSE, NULL);
        if (!evRnd[i]) fail("CreateEvent", GetLastError());
    }

    LARGE_INTEGER fq, t0, t1;
    QueryPerformanceFrequency(&fq);
    double tick = 1.0 / (double)fq.QuadPart;

    srand((unsigned)time(NULL));

    /* ================= sequential, QD 1/2/4/8 ================= */
    double seqGbs[4][64];
    static const int qds[4] = { 1, 2, 4, 8 };

    for (int qi = 0; qi < 4; qi++) {
        int qd = qds[qi];
        for (int tr = 0; tr < trials; tr++) {
            QueryPerformanceCounter(&t0);
            size_t done = 0;
            unsigned long long base = 0;
            while (done < SEQ_NBLOCKS) {
                int wave = (int)((SEQ_NBLOCKS - done) < (size_t)qd ? (SEQ_NBLOCKS - done) : qd);
                for (int i = 0; i < wave; i++) {
                    unsigned long long off = base + (unsigned long long)((done + i) * BLOCK);
                    if (off + BLOCK > fsize) { fprintf(stderr, "region past EOF\n"); return 2; }
                    OVERLAPPED *o = &ovSeq[i];
                    memset(o, 0, sizeof(*o));
                    o->hEvent = evSeq[i];
                    o->Offset = (DWORD)(off & 0xFFFFFFFFu);
                    o->OffsetHigh = (DWORD)(off >> 32);
                    if (!ReadFile(hSeq, (unsigned char *)seqBuf + (size_t)i * BLOCK,
                                  (DWORD)BLOCK, NULL, o)) {
                        if (GetLastError() != ERROR_IO_PENDING) fail("ReadFile seq", GetLastError());
                    }
                }
                for (int i = 0; i < wave; i++) {
                    if (WaitForSingleObject(evSeq[i], INFINITE) != WAIT_OBJECT_0)
                        fail("WaitForSingleObject", GetLastError());
                    DWORD got = 0;
                    if (!GetOverlappedResult(hSeq, &ovSeq[i], &got, FALSE) || got != (DWORD)BLOCK)
                        fail("GetOverlappedResult seq", GetLastError());
                }
                done += (size_t)wave;
                base += (unsigned long long)wave * BLOCK;
                if (base >= SEQ_REGION) base = 0; /* rotate within first 3 GiB */
            }
            QueryPerformanceCounter(&t1);
            double sec = (double)(t1.QuadPart - t0.QuadPart) * tick;
            seqGbs[qi][tr] = (double)SEQ_NBLOCKS * (double)BLOCK / 1e9 / sec;
            log_both(f, "TRIAL seq QD%-2d %2d %8.2f ms %8.3f GB/s\n", qd, tr + 1, sec * 1e3, seqGbs[qi][tr]);
        }
    }

    /* ============ random 4K, 48-way concurrent ============ */
    double rIops[64], rLat[64], rGbs[64];
    unsigned long long span = (fsize > (unsigned long long)RAND_SIZE) ? fsize - RAND_SIZE : 0;
    unsigned long long maxOffWords = span >> 12; /* number of 4-KiB-aligned slots */

    for (int tr = 0; tr < trials; tr++) {
        unsigned long long opsDone = 0;
        double sumLat = 0.0;
        int opsCounted = 0;
        QueryPerformanceCounter(&t0);
        while (opsDone < (unsigned long long)RAND_OPS) {
            int wave = (int)((unsigned long long)RAND_OPS - opsDone < (unsigned long long)RAND_QD
                             ? (unsigned long long)RAND_OPS - opsDone : RAND_QD);
            unsigned long long tIss[RAND_QD], tCmp[RAND_QD];
            for (int i = 0; i < wave; i++) {
                unsigned long long slot = ((unsigned long long)(rand() & 0xFFFFF) << 32 | (unsigned long long)rand()) % maxOffWords;
                unsigned long long off = slot << 12;
                OVERLAPPED *o = &ovRnd[i];
                memset(o, 0, sizeof(*o));
                o->hEvent = evRnd[i];
                o->Offset = (DWORD)(off & 0xFFFFFFFFu);
                o->OffsetHigh = (DWORD)(off >> 32);
                QueryPerformanceCounter((LARGE_INTEGER *)&tIss[i]);
                if (!ReadFile(hRand, (unsigned char *)rndBuf + (size_t)i * RAND_SIZE,
                              RAND_SIZE, NULL, o)) {
                    if (GetLastError() != ERROR_IO_PENDING) fail("ReadFile rnd", GetLastError());
                }
            }
            for (int i = 0; i < wave; i++) {
                if (WaitForSingleObject(evRnd[i], INFINITE) != WAIT_OBJECT_0)
                    fail("WaitForSingleObject rnd", GetLastError());
                QueryPerformanceCounter((LARGE_INTEGER *)&tCmp[i]);
                DWORD got = 0;
                if (!GetOverlappedResult(hRand, &ovRnd[i], &got, FALSE) || got != RAND_SIZE)
                    fail("GetOverlappedResult rnd", GetLastError());
                sumLat += ((double)tCmp[i] - (double)tIss[i]) * tick;
                opsCounted++;
            }
            opsDone += (unsigned long long)wave;
        }
        QueryPerformanceCounter(&t1);
        double sec = (double)(t1.QuadPart - t0.QuadPart) * tick;
        rIops[tr] = (double)RAND_OPS / sec;
        rLat[tr] = sumLat / (double)opsCounted * 1e3; /* ms */
        rGbs[tr] = (double)RAND_OPS * (double)RAND_SIZE / 1e9 / sec;
        log_both(f, "TRIAL rnd4K %2d ops=%d %8.2f ms %10.0f IOPS lat=%.3f ms %7.3f GB/s\n",
                 tr + 1, opsCounted, sec * 1e3, rIops[tr], rLat[tr], rGbs[tr]);
    }

    for (int qi = 0; qi < 4; qi++) {
        char label[32];
        sprintf(label, "nvme-seq-QD%d", qds[qi]);
        print_stats(f, label, seqGbs[qi], trials, "GB/s");
    }
    print_stats(f, "nvme-rnd4K-IOPS", rIops, trials, "IOPS");
    print_stats(f, "nvme-rnd4K-lat", rLat, trials, "ms");
    print_stats(f, "nvme-rnd4K-GB/s", rGbs, trials, "GB/s");

    CloseHandle(hSeq);
    if (h2 != INVALID_HANDLE_VALUE) CloseHandle(h2);
    VirtualFree(seqBuf, 0, MEM_RELEASE);
    VirtualFree(rndBuf, 0, MEM_RELEASE);
    if (f) fclose(f);
    return 0;
}