/* diag2_io.c - isolate the no-event GetOverlappedResult(bWait=TRUE) pattern.
 * mode 1: single read, hEvent=NULL, bWait=TRUE
 * mode 2: QD8 wave, hEvent=NULL, bWait=TRUE per slot (lib pattern)
 * mode 3: QD8 wave, per-slot events, bWait=FALSE (nvme_bench pattern)
 */
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SHARD2 "C:\\Beast\\models\\DeepSeek-1214\\UD-IQ2_XXS\\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00006.gguf"
#define OFF 2879754240ULL
#define LEN 2310144

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int mode = argc > 1 ? atoi(argv[1]) : 1;
    HANDLE h = CreateFileA(SHARD2, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
    if (h == INVALID_HANDLE_VALUE) { printf("open failed %lu\n", GetLastError()); return 1; }
    void *arena = VirtualAlloc(NULL, (SIZE_T)8 * LEN, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (mode == 1) {
        void *buf = (char *)arena + 0;
        OVERLAPPED ov; memset(&ov, 0, sizeof(ov));
        ov.Offset = (DWORD)(OFF & 0xFFFFFFFFu); ov.OffsetHigh = (DWORD)(OFF >> 32);
        BOOL ok = ReadFile(h, buf, LEN, NULL, &ov);
        printf("mode1 submit=%d err=%lu\n", ok, GetLastError());
        DWORD got = 0;
        BOOL rok = GetOverlappedResult(h, &ov, &got, TRUE);
        printf("mode1 reap rok=%d got=%lu err=%lu\n", rok, got, rok ? 0 : GetLastError());
    } else if (mode == 2) {
        OVERLAPPED ovs[8];
        memset(ovs, 0, sizeof(ovs));
        for (int i = 0; i < 8; i++) {
            ovs[i].Offset = (DWORD)(OFF & 0xFFFFFFFFu); ovs[i].OffsetHigh = (DWORD)(OFF >> 32);
            BOOL ok = ReadFile(h, (char *)arena + (SIZE_T)i * LEN, LEN, NULL, &ovs[i]);
            printf("mode2 submit[%d]=%d err=%lu\n", i, ok, GetLastError());
        }
        for (int i = 0; i < 8; i++) {
            DWORD got = 0;
            BOOL rok = GetOverlappedResult(h, &ovs[i], &got, TRUE);
            printf("mode2 reap[%d] rok=%d got=%lu err=%lu\n", i, rok, got, rok ? 0 : GetLastError());
        }
    } else {
        HANDLE evs[8];
        OVERLAPPED ovs[8];
        memset(ovs, 0, sizeof(ovs));
        for (int i = 0; i < 8; i++) {
            evs[i] = CreateEvent(NULL, FALSE, FALSE, NULL);
            ovs[i].hEvent = evs[i];
            ovs[i].Offset = (DWORD)(OFF & 0xFFFFFFFFu); ovs[i].OffsetHigh = (DWORD)(OFF >> 32);
            ReadFile(h, (char *)arena + (SIZE_T)i * LEN, LEN, NULL, &ovs[i]);
        }
        for (int i = 0; i < 8; i++) {
            WaitForSingleObject(evs[i], 5000);
            DWORD got = 0;
            BOOL rok = GetOverlappedResult(h, &ovs[i], &got, FALSE);
            printf("mode3 reap[%d] rok=%d got=%lu\n", i, rok, got);
        }
    }
    CloseHandle(h);
    return 0;
}