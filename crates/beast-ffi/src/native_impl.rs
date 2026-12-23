//! The native (Windows + lib-built) implementation: the workspace's ONLY
//! `unsafe` code (ADR-0003 §2). Every raw pointer is confined to this module;
//! the public API (`DirectIoFile`, `open`, `read_batch`, `alignment`,
//! `available`) takes/returns only safe types.

use std::ffi::{c_char, c_int, c_void, CString};
use std::io;
use std::path::Path;

/// Mirrors `beast_io_job` in native/io-c/beast_io.h. `dst` is caller-owned
/// and must outlive the `beast_io_read_batch` call (the C side memcpy's the
/// requested slice into it before returning).
#[repr(C)]
struct BeastIoJob {
    offset: u64,
    length: u64,
    dst: *mut u8,
}

extern "C" {
    fn beast_io_open(path: *const c_char, max_outstanding: u32) -> *mut c_void;
    fn beast_io_close(f: *mut c_void);
    fn beast_io_alignment() -> u32;
    fn beast_io_read_batch(
        f: *mut c_void,
        jobs: *const BeastIoJob,
        n_jobs: u32,
        max_outstanding: u32,
    ) -> c_int;
    fn beast_io_last_error(f: *mut c_void) -> *const c_char;
}

/// True when the native Direct I/O library was built into this crate.
pub fn available() -> bool {
    true
}

/// The alignment the library guarantees for on-disk offsets/lengths and its
/// staging buffers (4096 on this volume).
pub fn alignment() -> usize {
    // SAFETY: no arguments; returns a constant.
    unsafe { beast_io_alignment() as usize }
}

/// An open read-only Direct I/O handle over one file. Single-threaded by
/// design: `Send` (no thread affinity) but NOT `Sync` (the staging arena is
/// per-handle state; concurrent batches would corrupt it). The engine's I/O
/// is serial, so this matches the usage contract exactly.
#[derive(Debug)]
pub struct DirectIoFile {
    f: *mut c_void,
    max_outstanding: u32,
}

// SAFETY: the handle is a plain Win32 file handle + private arena; moving it
// between threads is safe (no TLS/affinity state). Sharing (&mut across
// threads simultaneously) is prevented by NOT implementing Sync.
unsafe impl Send for DirectIoFile {}

impl DirectIoFile {
    /// Open `path` read-only with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`.
    /// `max_outstanding` is the per-batch queue-depth window (the C side
    /// clamps to the job count) and sizes the staging arena.
    ///
    /// The path is passed as narrow (ANSI) bytes — the C API is CreateFileA;
    /// non-UTF-8 paths are rejected rather than mangled.
    pub fn open(path: &Path, max_outstanding: u32) -> io::Result<Self> {
        let s = path.to_str().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "path is not valid Unicode (CreateFileA boundary)",
            )
        })?;
        let c_path = CString::new(s).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "path contains interior NUL")
        })?;
        // SAFETY: c_path is NUL-terminated; max_outstanding is a plain u32.
        // On NULL the C side has already set the Win32 last-error.
        let f = unsafe { beast_io_open(c_path.as_ptr(), max_outstanding) };
        if f.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            f,
            max_outstanding: if max_outstanding == 0 {
                1
            } else {
                max_outstanding
            },
        })
    }

    /// Read all jobs in ONE overlapped batch (window = the handle's
    /// `max_outstanding`, clamped to `jobs.len()` by the C side).
    ///
    /// `jobs[i] = (offset, len)`; `bufs[i]` must have exactly `len` bytes
    /// (the slice is memcpy'd out of the library's aligned staging buffer —
    /// `bufs` may be unaligned). On ANY failure the library has drained its
    /// outstanding I/O and returns an error; some buffers may hold stale or
    /// partial data — callers must re-read (the engine falls back to the
    /// sequential pread path, which overwrites every buffer).
    pub fn read_batch(&mut self, jobs: &[(u64, u64)], bufs: &mut [Vec<u8>]) -> io::Result<()> {
        if jobs.len() != bufs.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("jobs.len() {} != bufs.len() {}", jobs.len(), bufs.len()),
            ));
        }
        let mut cj: Vec<BeastIoJob> = Vec::with_capacity(jobs.len());
        for (i, &(off, len)) in jobs.iter().enumerate() {
            if bufs[i].len() != len as usize {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("job {i}: buf len {} != len {len}", bufs[i].len()),
                ));
            }
            cj.push(BeastIoJob {
                offset: off,
                length: len,
                // SAFETY (invariant): bufs[i] has exactly `len` bytes, so
                // as_mut_ptr is non-null and the [dst, dst+len) range is
                // valid for the C side's memcpy. Empty bufs yield a dangling
                // but aligned-non-null pointer, and len==0 jobs never touch
                // dst (the C side skips zero-length jobs).
                dst: bufs[i].as_mut_ptr(),
            });
        }
        // SAFETY: self.f is a live handle (Drop closes it; this &mut method
        // cannot race a drop); cj outlives the call (local, moved-in by
        // pointer); the C contract (offset/length/dst validity, single
        // thread) is upheld by the type system + the checks above.
        let rc = unsafe {
            beast_io_read_batch(self.f, cj.as_ptr(), cj.len() as u32, self.max_outstanding)
        };
        if rc != 0 {
            // SAFETY: self.f live; the returned pointer is NUL-terminated and
            // valid until the next call on this handle.
            let msg = unsafe {
                let p = beast_io_last_error(self.f);
                if p.is_null() {
                    "beast_io_read_batch failed (no message)".to_string()
                } else {
                    std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            return Err(io::Error::other(msg));
        }
        Ok(())
    }
}

impl Drop for DirectIoFile {
    fn drop(&mut self) {
        if !self.f.is_null() {
            // SAFETY: f is owned exclusively by this value; closing once.
            unsafe { beast_io_close(self.f) };
            self.f = std::ptr::null_mut();
        }
    }
}
