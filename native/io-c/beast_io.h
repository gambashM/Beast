/* beast_io.h - N2-1 batched async Direct I/O reader for beast-native.
 *
 * ADR-0003 §2: this library is consumed ONLY through crates/beast-ffi (the
 * project's single unsafe boundary). Windows-only, C17, MSVC-compatible.
 *
 * Design (locked in the N2-1 Step 2 brief):
 *  - FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, read-only handles.
 *  - Unaligned offsets/lengths are supported via aligned-superset staging:
 *    each job reads [offset & ~(align-1), +round_up(length+head, align))
 *    into a per-slot 4 KiB-aligned staging buffer, then memcpy-copies the
 *    requested slice into the caller's (unaligned) dst.
 *  - QD windowing: at most `max_outstanding` ReadFiles in flight per call;
 *    a rolling window (reap slot -> copy out -> submit next job into the
 *    freed slot) keeps the drive saturated.
 *  - Any job error: the first error is recorded, all outstanding I/O is
 *    drained, and the call returns < 0 (never a silent partial success).
 *
 * Threading: one handle is single-threaded (the engine's I/O is serial).
 * The handle is closed by beast_io_close; dst buffers are caller-owned and
 * must outlive the read_batch call.
 */
#ifndef BEAST_IO_H
#define BEAST_IO_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct beast_io_file beast_io_file;

/* One read job: `length` bytes at absolute file `offset` into `dst`.
 * `dst` may be unaligned (the library stages through aligned buffers).
 * `length == 0` is a valid no-op job. */
typedef struct {
    uint64_t offset;
    uint64_t length;
    uint8_t *dst;
} beast_io_job;

/* Open `path` read-only with Direct I/O. `max_outstanding` sizes the initial
 * staging arena (slots); beast_io_read_batch's per-call window governs the
 * actual queue depth and grows the arena if needed. Returns NULL on failure;
 * the caller recovers the reason from GetLastError (the Rust wrapper maps it
 * to std::io::Error::last_os_error). */
beast_io_file *beast_io_open(const char *path, uint32_t max_outstanding);

void beast_io_close(beast_io_file *f);

/* The alignment the library guarantees for on-disk offsets/lengths and its
 * staging buffers: 4096 on this volume (a superset of the 512-byte logical
 * sector, so always valid for FILE_FLAG_NO_BUFFERING). */
uint32_t beast_io_alignment(void);

/* Read `n_jobs` jobs with at most `max_outstanding` in flight (0 treated as
 * 1). Returns 0 on success; < 0 on failure with the first error in
 * beast_io_last_error(f) (all outstanding I/O drained before returning). */
int beast_io_read_batch(beast_io_file *f, const beast_io_job *jobs, uint32_t n_jobs,
                        uint32_t max_outstanding);

/* N3-2 Step 3: ZERO-COPY variant for the routed-expert slab. Same job
 * shape, but the caller MUST supply 4 KiB-aligned `offset`, 4 KiB-aligned
 * `length`, and a 4 KiB-aligned `dst` of exactly `length` bytes; each
 * ReadFile is issued DIRECTLY into `dst` — no staging arena, no memcpy.
 * (The slab reads an aligned superset of the tensor and serves the
 * tensor slice at `dst + (offset - aligned_offset)`; the superset
 * prefix/tail is discarded, never copied.) A superset extending past
 * EOF is clamped down to the largest 4 KiB multiple that fits, exactly
 * like beast_io_read_batch, so a job whose needed bytes fit is still
 * served. Returns 0 on success; < 0 on failure with the first error in
 * beast_io_last_error(f) (all outstanding I/O drained before returning). */
int beast_io_read_batch_direct(beast_io_file *f, const beast_io_job *jobs,
                               uint32_t n_jobs, uint32_t max_outstanding);

/* N3-3 Step 3: one-shot page-aligned Direct I/O WRITE (KV snapshots).
 * Creates/truncates `path` with FILE_FLAG_NO_BUFFERING and writes `len`
 * bytes (must be a multiple of 4096) from a 4 KiB-aligned `buf` at
 * offset 0, then FlushFileBuffers. Caller owns durability of the
 * subsequent rename (atomic publish). Returns 0 on success; -1 on
 * failure (GetLastError carries the reason; Rust maps it to
 * std::io::Error::last_os_error). */
int beast_io_write_direct(const char *path, const uint8_t *buf, uint64_t len);

const char *beast_io_last_error(beast_io_file *f);

#ifdef __cplusplus
}
#endif

#endif /* BEAST_IO_H */