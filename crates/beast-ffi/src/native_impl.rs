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
    fn beast_io_read_batch_direct(
        f: *mut c_void,
        jobs: *const BeastIoJob,
        n_jobs: u32,
        max_outstanding: u32,
    ) -> c_int;
    fn beast_io_last_error(f: *mut c_void) -> *const c_char;
    fn beast_io_write_direct(path: *const c_char, buf: *const u8, len: u64) -> c_int;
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

/// N3-3 Step 3: one-shot page-aligned Direct I/O write of a whole file.
/// `buf.len()` must be a multiple of 4096 and `buf` 4 KiB-aligned (the
/// caller allocates the aligned buffer); the C side validates both.
pub fn write_direct_file(path: &Path, buf: &[u8]) -> io::Result<()> {
    if buf.is_empty()
        || !buf.len().is_multiple_of(4096)
        || !(buf.as_ptr() as usize).is_multiple_of(4096)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "write_direct_file: buf must be 4 KiB-aligned and a multiple of 4096 bytes",
        ));
    }
    let s = path.to_str().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "path is not valid Unicode (CreateFileA boundary)",
        )
    })?;
    let c_path = CString::new(s)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains interior NUL"))?;
    // SAFETY: c_path is NUL-terminated; buf is valid for len bytes and
    // 4 KiB-aligned (checked above); the C contract is upheld.
    let rc = unsafe { beast_io_write_direct(c_path.as_ptr(), buf.as_ptr(), buf.len() as u64) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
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

impl DirectIoFile {
    /// N3-2 Step 3 ZERO-COPY read: `jobs[i] = (offset, len)` and `dsts[i]`
    /// must be exactly `len` bytes at a 4 KiB-aligned address, with
    /// `offset`/`len` also 4 KiB-aligned (validated here AND in the C
    /// library). Each ReadFile is issued directly into `dsts[i]` — no
    /// staging arena, no memcpy. This is the slab path: the slab reads an
    /// aligned superset of a tensor into its 4 KiB-aligned slot and serves
    /// the tensor slice at `dst + head`. On ANY failure the library has
    /// drained its outstanding I/O; some buffers may hold partial data —
    /// callers must re-read (the slab falls back to the staged path).
    pub fn read_batch_direct(
        &mut self,
        jobs: &[(u64, u64)],
        dsts: &mut [&mut [u8]],
    ) -> io::Result<()> {
        if jobs.len() != dsts.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("jobs.len() {} != dsts.len() {}", jobs.len(), dsts.len()),
            ));
        }
        let mut cj: Vec<BeastIoJob> = Vec::with_capacity(jobs.len());
        for (i, &(off, len)) in jobs.iter().enumerate() {
            if dsts[i].len() as u64 != len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("job {i}: dst len {} != len {len}", dsts[i].len()),
                ));
            }
            if !off.is_multiple_of(4096)
                || !len.is_multiple_of(4096)
                || !(dsts[i].as_mut_ptr() as usize).is_multiple_of(4096)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("job {i}: direct read requires 4 KiB-aligned offset, length and dst"),
                ));
            }
            // SAFETY (invariant): dsts[i] has exactly `len` bytes, so
            // as_mut_ptr is non-null and [dst, dst+len) is valid for the
            // C side's ReadFile. Empty dsts yield a dangling but
            // aligned-non-null pointer, and len==0 jobs never touch dst.
            cj.push(BeastIoJob {
                offset: off,
                length: len,
                dst: dsts[i].as_mut_ptr(),
            });
        }
        // SAFETY: self.f is a live handle (Drop closes it; this &mut
        // method cannot race a drop); cj outlives the call; the C
        // contract (aligned offset/length/dst, single thread) is
        // upheld by the type system + the checks above.
        let rc = unsafe {
            beast_io_read_batch_direct(self.f, cj.as_ptr(), cj.len() as u32, self.max_outstanding)
        };
        if rc != 0 {
            // SAFETY: self.f live; the returned pointer is NUL-terminated
            // and valid until the next call on this handle.
            let msg = unsafe {
                let p = beast_io_last_error(self.f);
                if p.is_null() {
                    "beast_io_read_batch_direct failed (no message)".to_string()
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
