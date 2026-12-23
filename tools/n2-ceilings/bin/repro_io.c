/* repro_io.c - isolate the beast_io short-read failure (temp debug tool) */
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <stdio.h>
#include "../../../native/io-c/beast_io.h"

#define SHARD2 "C:\\Beast\\models\\DeepSeek-1214\\UD-IQ2_XXS\\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00006.gguf"

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    /* preamble mode: 0=none, 1=buffered same-region, 2=buffered other-region,
     * 3=direct same-region, 4=direct other-region */
    int pmode = argc > 1 ? atoi(argv[1]) : 0;
    int pcount = argc > 2 ? atoi(argv[2]) : 512;
    int batch_qd = argc > 3 ? atoi(argv[3]) : 8;
    /* argv[4]=1: keep a BUFFERED handle open on the file during the batch
     * (no reads through it) — tests whether an open cached handle slows
     * Direct I/O from another handle. */
    int keep_buf_open = argc > 4 ? atoi(argv[4]) : 0;
    int njobs = argc > 5 ? atoi(argv[5]) : 512; /* batch size sweep */
    HANDLE hBufKeep = INVALID_HANDLE_VALUE;
    if (keep_buf_open) {
        hBufKeep = CreateFileA(SHARD2, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               NULL, OPEN_EXISTING, 0, NULL);
        if (hBufKeep == INVALID_HANDLE_VALUE) { printf("buf-keep open fail %lu\n", GetLastError()); return 1; }
        printf("buffered handle kept open (no reads)\n");
    }
    /* raw: aligned offset, aligned len, aligned buffer */
    HANDLE h = CreateFileA(SHARD2, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
    if (h == INVALID_HANDLE_VALUE) { printf("open failed %lu\n", GetLastError()); return 1; }
    LARGE_INTEGER sz; GetFileSizeEx(h, &sz);
    printf("file size %lld\n", sz.QuadPart);
    void *buf = VirtualAlloc(NULL, 4 << 20, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    OVERLAPPED ov; memset(&ov, 0, sizeof(ov));
    unsigned long long off = 2879754240ULL; /* 2879757472 & ~4095 */
    DWORD len = 2310144;
    ov.Offset = (DWORD)(off & 0xFFFFFFFFu);
    ov.OffsetHigh = (DWORD)(off >> 32);
    BOOL ok = ReadFile(h, buf, len, NULL, &ov);
    printf("ReadFile ok=%d err=%lu\n", ok, GetLastError());
    DWORD got = 0;
    BOOL rok = GetOverlappedResult(h, &ov, &got, TRUE);
    printf("GetOverlappedResult ok=%d got=%lu err=%lu\n", rok, got, GetLastError());
    printf("first bytes: %02x %02x %02x %02x\n", ((unsigned char*)buf)[0], ((unsigned char*)buf)[1],
           ((unsigned char*)buf)[2], ((unsigned char*)buf)[3]);
    CloseHandle(h);

    /* via the library, one job at the UNALIGNED offset */
    beast_io_file *f = beast_io_open(SHARD2, 8);
    if (!f) { printf("dio open failed\n"); return 1; }
    uint8_t *dst = VirtualAlloc(NULL, 4 << 20, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    beast_io_job job = { 2879757472ULL, 2304000, dst };
    int rc = beast_io_read_batch(f, &job, 1, 1);
    printf("lib rc=%d err=%s\n", rc, beast_io_last_error(f));
    if (rc == 0) {
        /* library staged [2879754240, +2310144) and copied [3232..) out */
        printf("lib dst first bytes: %02x %02x %02x %02x\n", dst[0], dst[1], dst[2], dst[3]);
        int same = 1;
        for (DWORD i = 0; i < 2304000; i++)
            if (dst[i] != ((unsigned char*)buf)[3232 + i]) { same = 0; printf("diff at %lu\n", i); break; }
        printf("lib==raw: %d\n", same);
    }

    /* bench-shaped load: 512 jobs (blk.0+blk.1 gate slabs), QD8.
     * Preamble variants to isolate the 0-byte-completion trigger. */
    if (pmode == 9) {
        /* fresh-region-per-rep, back-to-back (no ctrl interleave): is
         * single-pass-fresh-region inherently slower than re-read? */
        uint8_t *big9 = VirtualAlloc(NULL, (size_t)512 * 2304000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!big9) { printf("big9 alloc fail\n"); return 1; }
        static beast_io_job jobs9[512];
        unsigned long long tile[1152];
        unsigned long long gbase[3] = { 2879757472ULL, 6271723168ULL, 9403512992ULL };
        for (int t = 0; t < 3; t++)
            for (int e = 0; e < 384; e++) tile[t * 384 + e] = gbase[t] + (unsigned long long)e * 2304000;
        for (int rep = 0; rep < 9; rep++) {
            for (int j = 0; j < njobs; j++) {
                jobs9[j].offset = tile[rep * njobs + j];
                jobs9[j].length = 2304000;
                jobs9[j].dst = big9 + (size_t)j * 2304000;
            }
            LARGE_INTEGER a, b2, fq2;
            QueryPerformanceFrequency(&fq2);
            QueryPerformanceCounter(&a);
            int rcx = beast_io_read_batch(f, jobs9, njobs, batch_qd);
            QueryPerformanceCounter(&b2);
            double sec = (double)(b2.QuadPart - a.QuadPart) / (double)fq2.QuadPart;
            printf("fresh rep%d: rc=%d  %.2f ms  %.3f GB/s\n", rep, rcx, sec * 1e3,
                   (double)njobs * 2304000 / 1e9 / sec);
        }
        VirtualFree(big9, 0, MEM_RELEASE);
        beast_io_close(f);
        return 0;
    }
    if (pmode != 0) {
        int direct = (pmode == 3 || pmode == 4);
        unsigned long long pbase_base = (pmode == 2 || pmode == 4) ? 10000000000ULL : 0;
        /* other-region: offset 10 GB..11.2 GB (blk region is 2.88-6.57 GB) */
        HANDLE hp;
        if (direct) {
            hp = CreateFileA(SHARD2, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
        } else {
            hp = CreateFileA(SHARD2, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             NULL, OPEN_EXISTING, 0, NULL);
        }
        if (hp == INVALID_HANDLE_VALUE) { printf("preamble open failed %lu\n", GetLastError()); return 1; }
        uint8_t *tmp = VirtualAlloc(NULL, 2304000 + 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        int fails = 0;
        for (int j = 0; j < pcount; j++) {
            int tensor = j / 384; int e = j % 384;
            unsigned long long o;
            if (pbase_base) {
                o = pbase_base + (unsigned long long)e * 2304000;
            } else {
                unsigned long long base[2] = { 2879757472ULL, 6271723168ULL };
                o = base[tensor] + (unsigned long long)e * 2304000;
            }
            if (direct) {
                unsigned long long aoff = o & ~4095ULL;
                unsigned long long head = o & 4095;
                unsigned long long alen = (head + 2304000 + 4095) & ~4095ULL;
                OVERLAPPED ov; memset(&ov, 0, sizeof(ov));
                ov.Offset = (DWORD)(aoff & 0xFFFFFFFFu); ov.OffsetHigh = (DWORD)(aoff >> 32);
                if (!ReadFile(hp, tmp, (DWORD)alen, NULL, &ov)) {
                    if (GetLastError() != ERROR_IO_PENDING) { printf("preamble submit fail %lu\n", GetLastError()); fails++; }
                }
                DWORD got = 0;
                if (!GetOverlappedResult(hp, &ov, &got, TRUE)) { printf("preamble reap fail %lu\n", GetLastError()); fails++; }
                else if (got != alen) { printf("preamble short %llu != %llu\n", (unsigned long long)got, alen); fails++; }
            } else {
                LARGE_INTEGER off; off.QuadPart = (LONGLONG)o;
                SetFilePointerEx(hp, off, NULL, FILE_BEGIN);
                size_t done = 0;
                while (done < 2304000) {
                    DWORD got = 0;
                    if (!ReadFile(hp, tmp + done, (DWORD)(2304000 - done), &got, NULL)) { fails++; break; }
                    if (got == 0) { fails++; break; }
                    done += got;
                }
            }
        }
        CloseHandle(hp);
        VirtualFree(tmp, 0, MEM_RELEASE);
        printf("preamble mode %d done (fails=%d)\n", pmode, fails);
    }
    {
        size_t bytes = (size_t)512 * 2304000;
        uint8_t *big = VirtualAlloc(NULL, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!big) { printf("big alloc failed\n"); return 1; }
        static beast_io_job jobs512[512];
        unsigned long long base[2] = { 2879757472ULL, 6271723168ULL };
        for (int j = 0; j < 512; j++) {
            int tensor = j / 384;
            int e = j % 384;
            jobs512[j].offset = base[tensor] + (unsigned long long)e * 2304000;
            jobs512[j].length = 2304000;
            jobs512[j].dst = big + (size_t)j * 2304000;
        }
        LARGE_INTEGER t0, t1, fq;
        QueryPerformanceFrequency(&fq);
        for (int rep = 0; rep < 3; rep++) {
            QueryPerformanceCounter(&t0);
            int rc8 = beast_io_read_batch(f, jobs512, njobs, batch_qd);
            QueryPerformanceCounter(&t1);
            double sec = (double)(t1.QuadPart - t0.QuadPart) / (double)fq.QuadPart;
            printf("lib %d-job QD%d rep%d: rc=%d err=%s  %.2f ms  %.3f GB/s\n",
                   njobs, batch_qd, rep, rc8, beast_io_last_error(f), sec * 1e3, (double)njobs * 2304000 / 1e9 / sec);
            if (rep == 0 && rc8 != 0) return 1;
        }
        /* pure memcpy reference: staging-size copies over the same bytes */
        {
            uint8_t *src = VirtualAlloc(NULL, 2310144, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            uint8_t *dd = VirtualAlloc(NULL, 2310144, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            QueryPerformanceCounter(&t0);
            for (int j = 0; j < 512; j++) memcpy(dd, src, 2310144);
            QueryPerformanceCounter(&t1);
            double sec = (double)(t1.QuadPart - t0.QuadPart) / (double)fq.QuadPart;
            printf("memcpy 512x2310144: %.2f ms  %.2f GB/s\n", sec * 1e3, 512.0 * 2310144 / 1e9 / sec);
            VirtualFree(src, 0, MEM_RELEASE);
            VirtualFree(dd, 0, MEM_RELEASE);
        }
        int rc8 = 0;
        /* verify job 0 and job 511 content against the raw buffer (job 0 = blk.0 e0) */
        if (rc8 == 0) {
            int ok0 = 1, okN = 1;
            for (DWORD i = 0; i < 2304000; i++) {
                if (big[i] != ((unsigned char*)buf)[3232 + i]) { ok0 = 0; break; }
            }
            /* job 511: blk.1 expert 127 @ 6271723168 + 127*2304000; raw-read it */
            unsigned long long offN = 6271723168ULL + 127ULL * 2304000;
            uint8_t *rawN = VirtualAlloc(NULL, 4 << 20, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            OVERLAPPED ovN; memset(&ovN, 0, sizeof(ovN));
            unsigned long long aoff = offN & ~4095ULL;
            HANDLE hr = CreateFileA(SHARD2, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                    NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
            ovN.Offset = (DWORD)(aoff & 0xFFFFFFFFu); ovN.OffsetHigh = (DWORD)(aoff >> 32);
            ReadFile(hr, rawN, 2310144, NULL, &ovN);
            DWORD gotN = 0;
            GetOverlappedResult(hr, &ovN, &gotN, TRUE);
            unsigned long long headN = offN & 4095;
            for (DWORD i = 0; i < 2304000; i++) {
                if (big[(size_t)511 * 2304000 + i] != rawN[headN + i]) { okN = 0; printf("N diff at %lu\n", i); break; }
            }
            printf("job0==raw: %d  job511==raw: %d\n", ok0, okN);
            CloseHandle(hr);
            VirtualFree(rawN, 0, MEM_RELEASE);
        }
        VirtualFree(big, 0, MEM_RELEASE);
    }

    if (hBufKeep != INVALID_HANDLE_VALUE) CloseHandle(hBufKeep);
    beast_io_close(f);
    return 0;
}