/* diag3_io.c - raw Win32 QD8 (no events, bWait=TRUE) after a buffered preamble.
 * Isolates whether the 0-byte completion is an OS/driver behavior or a lib bug.
 * argv[1]: preamble mode (0 none, 1 buffered same, 2 buffered other, 3 direct same)
 * argv[2]: preamble count (default 64)
 */
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SHARD2 "C:\\Beast\\models\\DeepSeek-1214\\UD-IQ2_XXS\\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00006.gguf"
#define QD 8

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int pmode = argc > 1 ? atoi(argv[1]) : 1;
    int pcount = argc > 2 ? atoi(argv[2]) : 64;

    /* preamble */
    if (pmode != 0) {
        int direct = (pmode == 3);
        HANDLE hp = CreateFileA(SHARD2, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                                OPEN_EXISTING, direct ? (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED) : 0, NULL);
        if (hp == INVALID_HANDLE_VALUE) { printf("popen fail %lu\n", GetLastError()); return 1; }
        void *tmp = VirtualAlloc(NULL, 4 << 20, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        unsigned long long base[2] = { 2879757472ULL, 6271723168ULL };
        for (int j = 0; j < pcount; j++) {
            unsigned long long o = (pmode == 2 || pmode == 4)
                ? 10000000000ULL + (unsigned long long)j * 2304000
                : base[j / 384] + (unsigned long long)(j % 384) * 2304000;
            if (direct) {
                unsigned long long aoff = o & ~4095ULL, head = o & 4095;
                unsigned long long alen = (head + 2304000 + 4095) & ~4095ULL;
                OVERLAPPED ov; memset(&ov, 0, sizeof(ov));
                ov.Offset = (DWORD)(aoff & 0xFFFFFFFFu); ov.OffsetHigh = (DWORD)(aoff >> 32);
                ReadFile(hp, tmp, (DWORD)alen, NULL, &ov);
                DWORD got = 0;
                GetOverlappedResult(hp, &ov, &got, TRUE);
            } else {
                LARGE_INTEGER off; off.QuadPart = (LONGLONG)o;
                SetFilePointerEx(hp, off, NULL, FILE_BEGIN);
                size_t done = 0;
                while (done < 2304000) {
                    DWORD got = 0;
                    if (!ReadFile(hp, (char *)tmp + done, (DWORD)(2304000 - done), &got, NULL)) break;
                    if (got == 0) break;
                    done += got;
                }
            }
        }
        CloseHandle(hp);
        VirtualFree(tmp, 0, MEM_RELEASE);
        printf("preamble mode %d count %d done\n", pmode, pcount);
    }

    /* the batch region job table (same as bench) */
    unsigned long long base[2] = { 2879757472ULL, 6271723168ULL };
    unsigned long long offs[512];
    for (int j = 0; j < 512; j++) offs[j] = base[j / 384] + (unsigned long long)(j % 384) * 2304000;

    HANDLE h = CreateFileA(SHARD2, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                           OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
    if (h == INVALID_HANDLE_VALUE) { printf("open fail %lu\n", GetLastError()); return 1; }
    void *arena = VirtualAlloc(NULL, (SIZE_T)QD * 2310144, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);

    int total_zero = 0, total_short = 0, total_fail = 0;
    for (int wave0 = 0; wave0 + QD <= 512; wave0 += QD) {
        OVERLAPPED ovs[QD];
        memset(ovs, 0, sizeof(ovs));
        for (int i = 0; i < QD; i++) {
            unsigned long long o = offs[wave0 + i];
            unsigned long long aoff = o & ~4095ULL, head = o & 4095;
            unsigned long long alen = (head + 2304000 + 4095) & ~4095ULL;
            ovs[i].Offset = (DWORD)(aoff & 0xFFFFFFFFu); ovs[i].OffsetHigh = (DWORD)(aoff >> 32);
            if (!ReadFile(h, (char *)arena + (SIZE_T)i * 2310144, (DWORD)alen, NULL, &ovs[i])) {
                if (GetLastError() != ERROR_IO_PENDING) {
                    printf("wave %d submit[%d] fail err=%lu\n", wave0 / QD, i, GetLastError());
                    total_fail++;
                }
            }
        }
        for (int i = 0; i < QD; i++) {
            DWORD got = 0;
            unsigned long long o = offs[wave0 + i];
            unsigned long long aoff = o & ~4095ULL, head = o & 4095;
            unsigned long long alen = (head + 2304000 + 4095) & ~4095ULL;
            if (!GetOverlappedResult(h, &ovs[i], &got, TRUE)) {
                printf("wave %d reap[%d] fail err=%lu\n", wave0 / QD, i, GetLastError());
                total_fail++;
            } else if (got == 0) {
                printf("wave %d slot %d job %d off %llu: ZERO BYTES\n", wave0 / QD, i, wave0 + i, o);
                total_zero++;
            } else if (got != alen) {
                printf("wave %d slot %d job %d off %llu: short %llu != %llu\n",
                       wave0 / QD, i, wave0 + i, o, (unsigned long long)got, alen);
                total_short++;
            }
        }
    }
    printf("RESULT zero=%d short=%d fail=%d\n", total_zero, total_short, total_fail);
    CloseHandle(h);
    return 0;
}