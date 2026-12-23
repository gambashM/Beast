/* diag_io.c - staged Direct I/O diagnostics with timeouts (temp debug tool) */
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <stdio.h>
#include <string.h>

#define SHARD2 "C:\\Beast\\models\\DeepSeek-1214\\UD-IQ2_XXS\\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00006.gguf"

static void try_read(HANDLE h, const char *label, unsigned long long off, DWORD len, void *buf, int timeout_ms) {
    fflush(stdout);
    OVERLAPPED ov;
    HANDLE ev = CreateEvent(NULL, FALSE, FALSE, NULL);
    memset(&ov, 0, sizeof(ov));
    ov.hEvent = ev;
    ov.Offset = (DWORD)(off & 0xFFFFFFFFu);
    ov.OffsetHigh = (DWORD)(off >> 32);
    LARGE_INTEGER t0, t1, fq;
    QueryPerformanceFrequency(&fq);
    QueryPerformanceCounter(&t0);
    BOOL ok = ReadFile(h, buf, len, NULL, &ov);
    DWORD err = GetLastError();
    printf("%-42s ReadFile=%d err=%lu ", label, ok, err);
    fflush(stdout);
    if (!ok && err != ERROR_IO_PENDING) { printf("-> submit failed\n"); CloseHandle(ev); return; }
    DWORD w = WaitForSingleObject(ev, timeout_ms);
    QueryPerformanceCounter(&t1);
    double ms = (double)(t1.QuadPart - t0.QuadPart) * 1e3 / (double)fq.QuadPart;
    if (w != WAIT_OBJECT_0) {
        printf("-> TIMEOUT after %.0f ms (wait=%lu)\n", ms, w);
        fflush(stdout);
        CloseHandle(ev);
        return;
    }
    DWORD got = 0;
    BOOL rok = GetOverlappedResult(h, &ov, &got, FALSE);
    printf("-> done %.1f ms got=%lu rok=%d err=%lu\n", ms, got, rok, rok ? 0 : GetLastError());
    fflush(stdout);
    CloseHandle(ev);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    HANDLE h = CreateFileA(SHARD2, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
    if (h == INVALID_HANDLE_VALUE) { printf("open failed %lu\n", GetLastError()); return 1; }
    LARGE_INTEGER sz; GetFileSizeEx(h, &sz);
    printf("file size %lld\n", sz.QuadPart);
    void *buf = VirtualAlloc(NULL, 8 << 20, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    printf("buf %p\n", buf);

    try_read(h, "A off=0 len=4096", 0, 4096, buf, 5000);
    try_read(h, "B off=1MiB len=1MiB", 1048576, 1048576, buf, 5000);
    try_read(h, "C off=2879754240 len=2310144 (hang case)", 2879754240ULL, 2310144, buf, 5000);
    try_read(h, "D off=2879389696(2.68GiB,1MiB-aligned) len=1MiB", 2879389696ULL, 1048576, buf, 5000);
    try_read(h, "E off=2879754240 len=4096", 2879754240ULL, 4096, buf, 5000);
    try_read(h, "F off=3221225472(3GiB) len=1MiB", 3221225472ULL, 1048576, buf, 5000);
    try_read(h, "G off=2879754240 len=2310144 again", 2879754240ULL, 2310144, buf, 5000);
    CloseHandle(h);

    HANDLE hb = CreateFileA(SHARD2, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            NULL, OPEN_EXISTING, 0, NULL);
    if (hb == INVALID_HANDLE_VALUE) { printf("buffered open failed %lu\n", GetLastError()); return 1; }
    LARGE_INTEGER off = { .QuadPart = 2879757472 };
    SetFilePointerEx(hb, off, NULL, FILE_BEGIN);
    LARGE_INTEGER t0, t1, fq;
    QueryPerformanceFrequency(&fq);
    QueryPerformanceCounter(&t0);
    DWORD got = 0;
    BOOL ok = ReadFile(hb, buf, 2304000, &got, NULL);
    QueryPerformanceCounter(&t1);
    printf("buffered read off=2879757472 len=2304000: ok=%d got=%lu %.1f ms err=%lu\n",
           ok, got, (double)(t1.QuadPart - t0.QuadPart) * 1e3 / (double)fq.QuadPart, ok ? 0 : GetLastError());
    CloseHandle(hb);
    return 0;
}