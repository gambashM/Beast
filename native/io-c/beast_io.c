/* beast_io.c - N2-1 batched async Direct I/O reader (implementation).
 *
 * Proven idiom source: tools/n2-ceilings/nvme_bench.c (N2-0) ? CreateFileA
 * with FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, VirtualAlloc'd
 * page-aligned buffers, ERROR_IO_PENDING handling, overlapped ReadFile waves.
 *
 * Unaligned-offset support: expert slab offsets inside a shard are generally
 * NOT 4 KiB-aligned (verified against docs/native/deepseek41-tensors.json:
 * every blk.*.ffn_gate_exps.weight offset has offset % 4096 != 0), and Direct
 * I/O requires 4 KiB-aligned offsets/lengths/buffers. Each job is therefore
 * read as an aligned SUPERSET into a per-slot staging buffer and copied out
 * with memcpy (the ~2-4 MiB/slab copy is the only overhead vs the I/O win).
 *
 * QD windowing (rolling): `qd` slots, each owning jobs i, i+qd, i+2qd, ...;
 * prime all slots, then per pass: reap slot i (GetOverlappedResult, bWait),
 * copy out, submit the next job into the freed slot. The copy-out (~150 us
 * per 2.3 MiB slab) overlaps the qd-1 jobs still in flight.
 *
 * ASCII only. Windows-only. C17.
 */
#include "beast_io.h"

#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BEAST_IO_ALIGN 4096u
#define BEAST_IO_ALIGN_MASK ((uint64_t)BEAST_IO_ALIGN - 1u)
#define BEAST_IO_ERRLEN 512
#define BEAST_IO_MAX ((uint64_t)0xFFFFFFFFu) /* ReadFile byte-count limit */

struct beast_io_slot {
    OVERLAPPED ov;      /* zeroed before each submission */
    uint8_t *stage;     /* slot base inside the arena, 4 KiB-aligned */
    /* current job geometry (valid while active) */
    uint64_t head;      /* offset & (ALIGN-1): slack before the job start */
    uint64_t aligned_off;
    uint64_t aligned_len; /* multiple of ALIGN, covers head+length (EOF-clamped) */
    uint64_t length;    /* caller-requested bytes */
    uint64_t done;      /* staging bytes accumulated so far */
    uint8_t *dst;       /* caller buffer (may be unaligned) */
    uint32_t job_idx;   /* for error messages */
    HANDLE ev;          /* auto-reset event signaling this slot's completion */
    int active;         /* a job is assigned to this slot */
    int need_reap;      /* a ReadFile was submitted and not yet reaped */
};

struct beast_io_file {
    HANDLE h;
    uint64_t file_size;
    uint32_t max_outstanding; /* from open: initial arena sizing */
    /* staging arena: arena_slots slots of arena_slot_len bytes each */
    uint8_t *arena;
    uint32_t arena_slots;
    uint64_t arena_slot_len; /* multiple of ALIGN */
    struct beast_io_slot *slots; /* arena_slots entries (heap) */
    char err[BEAST_IO_ERRLEN];
};

static void set_err(beast_io_file *f, const char *ctx, DWORD e) {
    char sys[256];
    DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                             NULL, e, 0, sys, sizeof(sys), NULL);
    if (n == 0 || n >= sizeof(sys)) {
        snprintf(f->err, sizeof(f->err), "%s: error %lu", ctx, (unsigned long)e);
    } else {
        /* strip the trailing CRLF FormatMessage appends */
        while (n > 0 && (sys[n - 1] == '\r' || sys[n - 1] == '\n' || sys[n - 1] == ' ')) {
            sys[--n] = '\0';
        }
        snprintf(f->err, sizeof(f->err), "%s: error %lu (%s)", ctx, (unsigned long)e, sys);
    }
}

static void set_err_msg(beast_io_file *f, const char *msg) {
    snprintf(f->err, sizeof(f->err), "%s", msg);
}

const char *beast_io_last_error(beast_io_file *f) {
    return f ? f->err : "null handle";
}

uint32_t beast_io_alignment(void) {
    return BEAST_IO_ALIGN;
}

beast_io_file *beast_io_open(const char *path, uint32_t max_outstanding) {
    if (!path) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return NULL;
    }
    HANDLE h = CreateFileA(path,
                           GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE,
                           NULL,
                           OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
                           NULL);
    if (h == INVALID_HANDLE_VALUE) {
        return NULL; /* GetLastError() carries the reason (Rust: last_os_error) */
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz)) {
        DWORD e = GetLastError();
        CloseHandle(h);
        SetLastError(e);
        return NULL;
    }
    beast_io_file *f = (beast_io_file *)calloc(1, sizeof(*f));
    if (!f) {
        CloseHandle(h);
        SetLastError(ERROR_OUTOFMEMORY);
        return NULL;
    }
    f->h = h;
    f->file_size = (uint64_t)sz.QuadPart;
    f->max_outstanding = max_outstanding ? max_outstanding : 1u;
    return f;
}

void beast_io_close(beast_io_file *f) {
    if (!f) return;
    if (f->slots) {
        for (uint32_t i = 0; i < f->arena_slots; i++) {
            if (f->slots[i].ev) CloseHandle(f->slots[i].ev);
        }
    }
    if (f->arena) VirtualFree(f->arena, 0, MEM_RELEASE);
    free(f->slots);
    CloseHandle(f->h);
    free(f);
}

/* (Re)allocate the staging arena: `slots_needed` slots x `slot_len` bytes.
 * Reuses a larger existing arena. Only called at batch start (no I/O in
 * flight), so stale slot state is impossible. */
static int ensure_arena(beast_io_file *f, uint32_t slots_needed, uint64_t slot_len) {
    if (slots_needed <= f->arena_slots && slot_len <= f->arena_slot_len) {
        return 0;
    }
    if (f->slots) {
        for (uint32_t i = 0; i < f->arena_slots; i++) {
            if (f->slots[i].ev) {
                CloseHandle(f->slots[i].ev);
                f->slots[i].ev = NULL;
            }
        }
    }
    if (f->arena) {
        VirtualFree(f->arena, 0, MEM_RELEASE);
        f->arena = NULL;
        f->arena_slots = 0;
        f->arena_slot_len = 0;
    }
    free(f->slots);
    f->slots = NULL;
    uint64_t bytes = (uint64_t)slots_needed * slot_len;
    void *p = VirtualAlloc(NULL, (SIZE_T)bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) {
        set_err(f, "VirtualAlloc staging arena", GetLastError());
        return -1;
    }
    struct beast_io_slot *slots =
        (struct beast_io_slot *)calloc(slots_needed, sizeof(*slots));
    if (!slots) {
        VirtualFree(p, 0, MEM_RELEASE);
        set_err(f, "calloc slots", GetLastError());
        return -1;
    }
    /* one auto-reset event per slot (the nvme_bench completion idiom) */
    for (uint32_t i = 0; i < slots_needed; i++) {
        slots[i].ev = CreateEvent(NULL, FALSE, FALSE, NULL);
        if (!slots[i].ev) {
            for (uint32_t k = 0; k < i; k++) CloseHandle(slots[k].ev);
            free(slots);
            VirtualFree(p, 0, MEM_RELEASE);
            set_err(f, "CreateEvent", GetLastError());
            return -1;
        }
    }
    f->arena = (uint8_t *)p;
    f->arena_slots = slots_needed;
    f->arena_slot_len = slot_len;
    f->slots = slots;
    for (uint32_t i = 0; i < slots_needed; i++) {
        slots[i].stage = (uint8_t *)p + (uint64_t)i * slot_len;
    }
    return 0;
}

static void set_err_job(beast_io_file *f, const char *msg, const struct beast_io_slot *s) {
    snprintf(f->err, sizeof(f->err), "%s (job %u: offset %llu length %llu)", msg,
             s->job_idx, (unsigned long long)(s->aligned_off + s->head),
             (unsigned long long)s->length);
}

/* One submission of the job's remaining staging bytes. Returns:
 *  0 = submitted (pending or sync-completed; need_reap set)
 * -1 = synchronous submission failure (error recorded, need_reap cleared) */
static int slot_submit(beast_io_file *f, struct beast_io_slot *s) {
    uint64_t rem = s->aligned_len - s->done;
    uint64_t roff = s->aligned_off + s->done;
    if (rem > BEAST_IO_MAX) {
        set_err_job(f, "job aligned length exceeds 4 GiB ReadFile limit", s);
        return -1;
    }
    memset(&s->ov, 0, sizeof(s->ov));
    s->ov.hEvent = s->ev;
    s->ov.Offset = (DWORD)(roff & 0xFFFFFFFFu);
    s->ov.OffsetHigh = (DWORD)(roff >> 32);
    if (!ReadFile(f->h, s->stage + s->done, (DWORD)rem, NULL, &s->ov)) {
        if (GetLastError() != ERROR_IO_PENDING) {
            set_err_job(f, "ReadFile", s);
            s->need_reap = 0;
            return -1;
        }
    }
    s->need_reap = 1;
    return 0;
}

/* Hand the next job to slot i: compute geometry, submit the first ReadFile.
 * Zero-length jobs complete inline (no I/O). `next` advances past the job. */
static int slot_assign(beast_io_file *f, struct beast_io_slot *s,
                       const beast_io_job *job, uint32_t job_idx, uint32_t *next) {
    uint64_t offset = job->offset;
    uint64_t length = job->length;
    s->done = 0;
    s->need_reap = 0;
    s->dst = job->dst;
    s->length = length;
    s->job_idx = job_idx;
    if (length == 0) {
        s->active = 0;
        (*next)++;
        return 0;
    }
    uint64_t head = offset & BEAST_IO_ALIGN_MASK;
    uint64_t aligned_off = offset - head;
    if (aligned_off >= f->file_size) {
        set_err_msg(f, "job offset beyond EOF");
        return -1;
    }
    uint64_t need = head + length; /* bytes from aligned_off that must be covered */
    uint64_t aligned_len = (need + BEAST_IO_ALIGN_MASK) & ~BEAST_IO_ALIGN_MASK;
    if (aligned_off + aligned_len > f->file_size) {
        /* EOF clamp: still a multiple of ALIGN, still covers the job or the
         * job is genuinely out of range (caller falls back to buffered I/O). */
        aligned_len = (f->file_size - aligned_off) & ~BEAST_IO_ALIGN_MASK;
        if (aligned_len < need) {
            set_err_msg(f, "job range beyond EOF");
            return -1;
        }
    }
    s->head = head;
    s->aligned_off = aligned_off;
    s->aligned_len = aligned_len;
    s->active = 1;
    (*next)++;
    return slot_submit(f, s);
}

/* Reap slot i's in-flight submission(s), accumulate staging bytes, then copy
 * the requested slice into dst. Returns 0 when the job is fully done (slot
 * deactivated); -1 on error (slot deactivated; caller must drain).
 *
 * Zero-byte completions: this system intermittently completes valid Direct
 * I/O reads with 0 bytes + success (observed 2026-12-21 on the no-event
 * bWait=TRUE pattern under QD load; root cause unconfirmed — filter-driver /
 * storNVMe state). Such completions are RETRIED (bounded) by re-issuing the
 * same read; a persistent zero is a hard error (the caller falls back to
 * buffered pread, so correctness never depends on the anomaly being absent).
 * Short completions (0 < got < requested) are retried by the loop below. */
#define BEAST_IO_ZERO_RETRIES 3

static int slot_complete(beast_io_file *f, struct beast_io_slot *s) {
    int zeros = 0;
    while (s->done < s->aligned_len) {
        if (s->need_reap) {
            if (WaitForSingleObject(s->ev, INFINITE) != WAIT_OBJECT_0) {
                set_err(f, "WaitForSingleObject", GetLastError());
                s->need_reap = 0;
                s->active = 0;
                return -1;
            }
            DWORD got = 0;
            if (!GetOverlappedResult(f->h, &s->ov, &got, FALSE)) {
                set_err_job(f, "GetOverlappedResult", s);
                s->need_reap = 0;
                s->active = 0;
                return -1;
            }
            s->need_reap = 0;
            if (got == 0) {
                zeros++;
                if (zeros > BEAST_IO_ZERO_RETRIES) {
                    set_err_job(f, "short read (EOF): 3 zero-byte completions", s);
                    s->active = 0;
                    return -1;
                }
                /* transient zero-byte completion: fall through and re-submit
                 * the same range (done unchanged, need_reap cleared) */
            } else {
                zeros = 0;
                s->done += got;
            }
        }
        if (s->done < s->aligned_len) {
            if (slot_submit(f, s) != 0) {
                s->active = 0;
                return -1;
            }
        }
    }
    memcpy(s->dst, s->stage + s->head, (size_t)s->length);
    s->active = 0;
    return 0;
}

/* ===========================================================================
 * N3-2 Step 3: direct (zero-copy) batch. Unlike beast_io_read_batch there is
 * no staging arena: ReadFile writes straight into the caller's 4 KiB-aligned
 * dst. Geometry is fully validated up front (offset/length/dst aligned,
 * length within the 4 GiB ReadFile limit, offset inside the file), then a
 * rolling QD window primes `qd` slots and reaps/copies-nothing/resubmits
 * exactly like the staged path — except slot_complete only waits out the
 * overlapped read. The zero-byte-completion anomaly seen in the staged
 * path (beast_io.c:269-274) is retried the same way (bounded).
 * ========================================================================= */

struct beast_io_dslot {
    OVERLAPPED ov;      /* zeroed before each submission */
    uint8_t *dst;       /* caller buffer (4 KiB-aligned, caller-owned) */
    uint64_t off;       /* aligned file offset of the job */
    uint64_t len;       /* aligned length to read (EOF-clamped) */
    uint64_t done;      /* bytes completed so far */
    uint32_t job_idx;
    HANDLE ev;          /* auto-reset event signaling completion */
    int need_reap;      /* a ReadFile was submitted and not yet reaped */
    int active;
};

static int dslot_submit(beast_io_file *f, struct beast_io_dslot *s) {
    uint64_t rem = s->len - s->done;
    uint64_t roff = s->off + s->done;
    if (rem > BEAST_IO_MAX) {
        snprintf(f->err, sizeof(f->err),
                 "direct job %u: aligned length exceeds 4 GiB ReadFile limit", s->job_idx);
        return -1;
    }
    memset(&s->ov, 0, sizeof(s->ov));
    s->ov.hEvent = s->ev;
    s->ov.Offset = (DWORD)(roff & 0xFFFFFFFFu);
    s->ov.OffsetHigh = (DWORD)(roff >> 32);
    if (!ReadFile(f->h, s->dst + s->done, (DWORD)rem, NULL, &s->ov)) {
        if (GetLastError() != ERROR_IO_PENDING) {
            snprintf(f->err, sizeof(f->err), "direct ReadFile job %u: error %lu",
                     s->job_idx, (unsigned long)GetLastError());
            s->need_reap = 0;
            return -1;
        }
    }
    s->need_reap = 1;
    return 0;
}

/* Assign job `job_idx` to slot `s`. Returns 0 on success (s->active set,
 * first ReadFile submitted) or 0 for a zero-length no-op (active cleared),
 * -1 on error (recorded in f->err). */
static int dslot_assign(beast_io_file *f, struct beast_io_dslot *s,
                        const beast_io_job *job, uint32_t job_idx) {
    s->done = 0;
    s->need_reap = 0;
    s->dst = job->dst;
    s->job_idx = job_idx;
    if (job->length == 0) {
        s->active = 0;
        return 0;
    }
    /* EOF clamp: largest 4 KiB multiple that fits from off; the caller's
     * needed bytes must fit inside it (the slab only needs head+tensor,
     * which is <= the requested aligned superset length). */
    uint64_t len = job->length;
    if (job->offset + len > f->file_size) {
        len = (f->file_size - job->offset) & ~BEAST_IO_ALIGN_MASK;
    }
    s->off = job->offset;
    s->len = len;
    s->active = 1;
    return dslot_submit(f, s);
}

/* Reap slot `s`'s in-flight submission(s) until len bytes are done.
 * Zero-byte completions are retried boundedly (same anomaly guard as
 * slot_complete). No copy-out: bytes already live in the caller's dst. */
static int dslot_complete(beast_io_file *f, struct beast_io_dslot *s) {
    int zeros = 0;
    while (s->done < s->len) {
        if (s->need_reap) {
            if (WaitForSingleObject(s->ev, INFINITE) != WAIT_OBJECT_0) {
                set_err(f, "direct WaitForSingleObject", GetLastError());
                s->need_reap = 0;
                s->active = 0;
                return -1;
            }
            DWORD got = 0;
            if (!GetOverlappedResult(f->h, &s->ov, &got, FALSE)) {
                snprintf(f->err, sizeof(f->err),
                         "direct GetOverlappedResult job %u: error %lu", s->job_idx,
                         (unsigned long)GetLastError());
                s->need_reap = 0;
                s->active = 0;
                return -1;
            }
            s->need_reap = 0;
            if (got == 0) {
                if (++zeros > BEAST_IO_ZERO_RETRIES) {
                    snprintf(f->err, sizeof(f->err),
                             "direct short read job %u: 3 zero-byte completions", s->job_idx);
                    s->active = 0;
                    return -1;
                }
                /* transient zero-byte completion: re-submit same range */
            } else {
                zeros = 0;
                s->done += got;
            }
        }
        if (s->done < s->len && dslot_submit(f, s) != 0) {
            s->active = 0;
            return -1;
        }
    }
    s->active = 0;
    return 0;
}

int beast_io_read_batch_direct(beast_io_file *f, const beast_io_job *jobs,
                               uint32_t n_jobs, uint32_t max_outstanding) {
    if (!f) return -1;
    f->err[0] = '\0';
    if (n_jobs == 0) return 0;
    if (!jobs) {
        set_err_msg(f, "direct: null jobs array");
        return -1;
    }
    /* pass 1: strict alignment + bounds validation (no I/O yet) */
    for (uint32_t j = 0; j < n_jobs; j++) {
        uint64_t offset = jobs[j].offset;
        uint64_t length = jobs[j].length;
        if (length == 0) continue;
        if ((offset & BEAST_IO_ALIGN_MASK) != 0) {
            set_err_msg(f, "direct: job offset not 4 KiB-aligned");
            return -1;
        }
        if ((length & BEAST_IO_ALIGN_MASK) != 0) {
            set_err_msg(f, "direct: job length not 4 KiB-aligned");
            return -1;
        }
        if (!jobs[j].dst || ((uintptr_t)jobs[j].dst & BEAST_IO_ALIGN_MASK) != 0) {
            set_err_msg(f, "direct: job dst not 4 KiB-aligned");
            return -1;
        }
        if (offset >= f->file_size || length > BEAST_IO_MAX) {
            set_err_msg(f, "direct: job offset/length out of range");
            return -1;
        }
        if (offset + length < offset) {
            set_err_msg(f, "direct: job offset+length overflow");
            return -1;
        }
    }
    uint32_t qd = max_outstanding ? max_outstanding : 1u;
    if (qd > n_jobs) qd = n_jobs;
    /* heap slots (events only; no staging arena in the direct path) */
    struct beast_io_dslot *slots =
        (struct beast_io_dslot *)calloc(qd, sizeof(*slots));
    if (!slots) {
        set_err(f, "direct: calloc slots", GetLastError());
        return -1;
    }
    uint32_t created = 0;
    for (; created < qd; created++) {
        slots[created].ev = CreateEvent(NULL, FALSE, FALSE, NULL);
        if (!slots[created].ev) break;
    }
    if (created != qd) {
        for (uint32_t i = 0; i < created; i++) CloseHandle(slots[i].ev);
        free(slots);
        set_err(f, "direct: CreateEvent", GetLastError());
        return -1;
    }
    /* rolling window: prime qd slots, then reap + resubmit per pass */
    uint32_t next = 0;
    uint32_t busy = 0;
    int rc = 0;
    for (uint32_t i = 0; i < qd && next < n_jobs; i++) {
        if (dslot_assign(f, &slots[i], &jobs[next], next) != 0) {
            rc = -1;
            break;
        }
        next++;
        if (slots[i].active) busy++;
    }
    while (rc == 0 && busy > 0) {
        for (uint32_t i = 0; i < qd && busy > 0; i++) {
            if (!slots[i].active) {
                if (next < n_jobs) {
                    if (dslot_assign(f, &slots[i], &jobs[next], next) != 0) {
                        rc = -1;
                        break;
                    }
                    next++;
                    if (slots[i].active) busy++;
                }
                continue;
            }
            if (dslot_complete(f, &slots[i]) != 0) {
                rc = -1;
                break;
            }
            busy--;
            if (next < n_jobs) {
                if (dslot_assign(f, &slots[i], &jobs[next], next) != 0) {
                    rc = -1;
                    break;
                }
                next++;
                if (slots[i].active) busy++;
            }
        }
    }
    if (rc != 0) {
        /* drain outstanding reads so no ReadFile outlives the call */
        for (uint32_t i = 0; i < qd; i++) {
            while (slots[i].need_reap) {
                DWORD got = 0;
                GetOverlappedResult(f->h, &slots[i].ov, &got, TRUE);
                slots[i].need_reap = 0;
            }
        }
    }
    for (uint32_t i = 0; i < qd; i++) CloseHandle(slots[i].ev);
    free(slots);
    return rc;
}

/* N3-3 Step 3: one-shot Direct I/O write. Synchronous WriteFile (no
 * OVERLAPPED flag needed for a single sequential write); alignment of
 * offset (0), length and buffer is the caller's contract, validated
 * here so a bad caller fails loud instead of hitting ERROR_INVALID_USER_BUFFER. */
int beast_io_write_direct(const char *path, const uint8_t *buf, uint64_t len) {
    if (!path || !buf || len == 0 || (len & BEAST_IO_ALIGN_MASK) != 0 ||
        ((uintptr_t)buf & BEAST_IO_ALIGN_MASK) != 0) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return -1;
    }
    HANDLE h = CreateFileA(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                           FILE_FLAG_NO_BUFFERING, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        return -1;
    }
    uint64_t done = 0;
    int rc = 0;
    while (done < len) {
        uint64_t rem = len - done;
        if (rem > BEAST_IO_MAX) rem = BEAST_IO_MAX;
        DWORD got = 0;
        if (!WriteFile(h, buf + done, (DWORD)rem, &got, NULL)) {
            rc = -1;
            break;
        }
        if (got == 0) {
            SetLastError(ERROR_WRITE_FAULT);
            rc = -1;
            break;
        }
        done += got;
    }
    if (rc == 0 && !FlushFileBuffers(h)) {
        rc = -1;
    }
    CloseHandle(h);
    return rc;
}

/* Drain every slot with a submitted-but-unreaped ReadFile (error path only:
 * the I/O cannot be safely cancelled mid-ReadFile, so we wait it out). */
static void drain(beast_io_file *f) {
    for (uint32_t i = 0; i < f->arena_slots; i++) {
        struct beast_io_slot *s = &f->slots[i];
        while (s->need_reap) {
            DWORD got = 0;
            if (!GetOverlappedResult(f->h, &s->ov, &got, TRUE)) {
                /* drain: ignore the outcome, just clear the flag */
            }
            s->need_reap = 0;
        }
    }
}

int beast_io_read_batch(beast_io_file *f, const beast_io_job *jobs, uint32_t n_jobs,
                        uint32_t max_outstanding) {
    if (!f) return -1;
    f->err[0] = '\0';
    if (n_jobs == 0) return 0;
    if (!jobs) {
        set_err_msg(f, "null jobs array");
        return -1;
    }

    /* pass 1: validate geometry, find the largest aligned length */
    uint64_t max_alen = 0;
    for (uint32_t j = 0; j < n_jobs; j++) {
        uint64_t offset = jobs[j].offset;
        uint64_t length = jobs[j].length;
        if (length == 0) continue;
        uint64_t end;
        if (offset >= f->file_size) {
            set_err_msg(f, "job offset beyond EOF");
            return -1;
        }
        if (length > BEAST_IO_MAX - (offset & BEAST_IO_ALIGN_MASK)) {
            set_err_msg(f, "job length exceeds 4 GiB ReadFile limit");
            return -1;
        }
        end = offset + length;
        if (end < offset) {
            set_err_msg(f, "job offset+length overflow");
            return -1;
        }
        uint64_t head = offset & BEAST_IO_ALIGN_MASK;
        uint64_t aligned_len =
            (head + length + BEAST_IO_ALIGN_MASK) & ~BEAST_IO_ALIGN_MASK;
        if (aligned_len > max_alen) max_alen = aligned_len;
    }
    if (max_alen == 0) {
        /* all jobs zero-length: nothing to do, but still "succeed" */
        return 0;
    }

    uint32_t qd = max_outstanding ? max_outstanding : 1u;
    if (qd > n_jobs) qd = n_jobs;
    if (ensure_arena(f, qd, max_alen) != 0) {
        return -1;
    }

    /* rolling window: prime every slot, then reap/copy/submit in passes */
    uint32_t next = 0;
    uint32_t busy = 0;
    int rc = 0;
    for (uint32_t i = 0; i < qd && next < n_jobs; i++) {
        if (slot_assign(f, &f->slots[i], &jobs[next], next, &next) != 0) {
            rc = -1;
            break;
        }
        if (f->slots[i].active) busy++;
    }
    while (rc == 0 && busy > 0) {
        for (uint32_t i = 0; i < qd && busy > 0; i++) {
            struct beast_io_slot *s = &f->slots[i];
            if (!s->active) {
                if (next < n_jobs) {
                    if (slot_assign(f, s, &jobs[next], next, &next) != 0) {
                        rc = -1;
                        break;
                    }
                    if (s->active) busy++;
                }
                continue;
            }
            if (slot_complete(f, s) != 0) {
                rc = -1;
                break;
            }
            busy--;
            if (next < n_jobs) {
                if (slot_assign(f, s, &jobs[next], next, &next) != 0) {
                    rc = -1;
                    break;
                }
                if (s->active) busy++;
            }
        }
    }
    if (rc != 0) {
        drain(f);
        return -1;
    }
    return 0;
}
