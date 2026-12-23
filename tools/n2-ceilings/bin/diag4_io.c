/* diag4_io.c - compare completion mechanisms for 0-byte completions.
 * W: wave submit-8 / reap-8, no events, GetOverlappedResult(bWait=TRUE)
 * E: wave submit-8 / WaitForSingleObject(event) / GetOverlappedResult(FALSE)  [nvme_bench idiom]
 * R: rolling window (prime 8; per pass: reap slot i, resubmit slot i) no events
 * Each pattern runs REPS x 512 reads; reports zero/short/fail per pattern.
 */
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SHARD2 "C:\\Beast\\models\\DeepSeek-1214\\UD-IQ2_XXS\\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00006.gguf"
#define QD 8
#define NJOBS 512
#define REPS 5

static unsigned long long offs[NJOBS];
static unsigned long long alens[NJOBS];
static HANDLE h;
static void *arena;

static void prep_job(int j) {
    unsigned long long base[2] = { 2879757472ULL, 6271723168ULL };
    unsigned long long o = base[j / 384] + (unsigned long long)(j % 384) * 2304000;
    unsigned long long aoff = o & ~4095ULL, head = o & 4095;
    offs[j] = o;
    alens[j] = (head + 2304000 + 4095) & ~4095ULL;
}

struct stats { int zero, short_, fail; };

static void check(int j, DWORD got, unsigned long long want, struct stats *s) {
    if (got == 0) {
        s->zero++;
        if (s->zero <= 5) printf("  ZERO job %d want %llu\n", j, want);
    } else if (got != want) {
        s->short_++;
        if (s->short_ <= 5) printf("  SHORT job %d got %llu want %llu\n", j, (unsigned long long)got, want);
    }
}

static void run_W(struct stats *s) {
    for (int wave0 = 0; wave0 + QD <= NJOBS; wave0 += QD) {
        OVERLAPPED ovs[QD];
        memset(ovs, 0, sizeof(ovs));
        for (int i = 0; i < QD; i++) {
            int j = wave0 + i;
            unsigned long long aoff = offs[j] & ~4095ULL;
            ovs[i].Offset = (DWORD)(aoff & 0xFFFFFFFFu); ovs[i].OffsetHigh = (DWORD)(aoff >> 32);
            if (!ReadFile(h, (char *)arena + (SIZE_T)i * 2310144, (DWORD)alens[j], NULL, &ovs[i])) {
                if (GetLastError() != ERROR_IO_PENDING) s->fail++;
            }
        }
        for (int i = 0; i < QD; i++) {
            DWORD got = 0;
            if (!GetOverlappedResult(h, &ovs[i], &got, TRUE)) s->fail++;
            else check(wave0 + i, got, alens[wave0 + i], s);
        }
    }
}

static void run_E(struct stats *s) {
    HANDLE evs[QD];
    for (int i = 0; i < QD; i++) evs[i] = CreateEvent(NULL, FALSE, FALSE, NULL);
    for (int wave0 = 0; wave0 + QD <= NJOBS; wave0 += QD) {
        OVERLAPPED ovs[QD];
        memset(ovs, 0, sizeof(ovs));
        for (int i = 0; i < QD; i++) {
            int j = wave0 + i;
            unsigned long long aoff = offs[j] & ~4095ULL;
            ovs[i].hEvent = evs[i];
            ovs[i].Offset = (DWORD)(aoff & 0xFFFFFFFFu); ovs[i].OffsetHigh = (DWORD)(aoff >> 32);
            if (!ReadFile(h, (char *)arena + (SIZE_T)i * 2310144, (DWORD)alens[j], NULL, &ovs[i])) {
                if (GetLastError() != ERROR_IO_PENDING) s->fail++;
            }
        }
        for (int i = 0; i < QD; i++) {
            WaitForSingleObject(evs[i], 10000);
            DWORD got = 0;
            if (!GetOverlappedResult(h, &ovs[i], &got, FALSE)) s->fail++;
            else check(wave0 + i, got, alens[wave0 + i], s);
        }
    }
    for (int i = 0; i < QD; i++) CloseHandle(evs[i]);
}

/* rolling: slot i owns jobs i, i+8, i+16, ... */
static void run_R(struct stats *s) {
    OVERLAPPED ovs[QD];
    memset(ovs, 0, sizeof(ovs));
    int cur_job[QD];
    int need_reap[QD] = {0};
    int active[QD] = {0};
    int next = 0;
    /* prime */
    for (int i = 0; i < QD && next < NJOBS; i++, next++) {
        cur_job[i] = next;
        unsigned long long aoff = offs[next] & ~4095ULL;
        ovs[i].Offset = (DWORD)(aoff & 0xFFFFFFFFu); ovs[i].OffsetHigh = (DWORD)(aoff >> 32);
        active[i] = 1;
        if (!ReadFile(h, (char *)arena + (SIZE_T)i * 2310144, (DWORD)alens[next], NULL, &ovs[i])) {
            if (GetLastError() != ERROR_IO_PENDING) { s->fail++; active[i] = 0; need_reap[i] = 0; }
        } else {
            need_reap[i] = 1;
        }
    }
    int busy = 0;
    for (int i = 0; i < QD; i++) if (active[i]) busy++;
    while (busy > 0) {
        for (int i = 0; i < QD && busy > 0; i++) {
            if (!active[i]) {
                if (next < NJOBS) {
                    int j = next++;
                    cur_job[i] = j;
                    unsigned long long aoff = offs[j] & ~4095ULL;
                    memset(&ovs[i], 0, sizeof(OVERLAPPED));
                    ovs[i].Offset = (DWORD)(aoff & 0xFFFFFFFFu); ovs[i].OffsetHigh = (DWORD)(aoff >> 32);
                    active[i] = 1;
                    if (!ReadFile(h, (char *)arena + (SIZE_T)i * 2310144, (DWORD)alens[j], NULL, &ovs[i])) {
                        if (GetLastError() != ERROR_IO_PENDING) { s->fail++; active[i] = 0; need_reap[i] = 0; }
                        else need_reap[i] = 1;
                    } else {
                        need_reap[i] = 1;
                    }
                    busy++;
                }
                continue;
            }
            if (need_reap[i]) {
                DWORD got = 0;
                if (!GetOverlappedResult(h, &ovs[i], &got, TRUE)) {
                    s->fail++;
                } else {
                    check(cur_job[i], got, alens[cur_job[i]], s);
                }
                need_reap[i] = 0;
            }
            active[i] = 0;
            busy--;
            if (next < NJOBS) {
                int j = next++;
                cur_job[i] = j;
                unsigned long long aoff = offs[j] & ~4095ULL;
                memset(&ovs[i], 0, sizeof(OVERLAPPED));
                ovs[i].Offset = (DWORD)(aoff & 0xFFFFFFFFu); ovs[i].OffsetHigh = (DWORD)(aoff >> 32);
                active[i] = 1;
                if (!ReadFile(h, (char *)arena + (SIZE_T)i * 2310144, (DWORD)alens[j], NULL, &ovs[i])) {
                    if (GetLastError() != ERROR_IO_PENDING) { s->fail++; active[i] = 0; need_reap[i] = 0; }
                    else need_reap[i] = 1;
                } else {
                    need_reap[i] = 1;
                }
                busy++;
            }
        }
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int mode = argc > 1 ? argv[1][0] - 'A' : 0; /* 0=W 1=E 2=R 3=all */
    for (int j = 0; j < NJOBS; j++) prep_job(j);
    h = CreateFileA(SHARD2, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                    OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
    if (h == INVALID_HANDLE_VALUE) { printf("open fail %lu\n", GetLastError()); return 1; }
    arena = VirtualAlloc(NULL, (SIZE_T)QD * 2310144, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);

    struct stats sW = {0}, sE = {0}, sR = {0};
    if (mode == 0 || mode == 3) for (int r = 0; r < REPS; r++) run_W(&sW);
    if (mode == 1 || mode == 3) for (int r = 0; r < REPS; r++) run_E(&sE);
    if (mode == 2 || mode == 3) for (int r = 0; r < REPS; r++) run_R(&sR);
    printf("W (wave,no-event,bWait=TRUE)  reads=%d: zero=%d short=%d fail=%d\n", REPS * NJOBS, sW.zero, sW.short_, sW.fail);
    printf("E (wave,event,bWait=FALSE)    reads=%d: zero=%d short=%d fail=%d\n", REPS * NJOBS, sE.zero, sE.short_, sE.fail);
    printf("R (rolling,no-event)          reads=%d: zero=%d short=%d fail=%d\n", REPS * NJOBS, sR.zero, sR.short_, sR.fail);
    CloseHandle(h);
    return 0;
}