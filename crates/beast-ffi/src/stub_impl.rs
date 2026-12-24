//! The honest-degradation stub: used when the native lib was NOT built
//! (non-Windows target, or Windows without the VC toolchain). The engine
//! checks `available()` and keeps its sequential buffered-pread path — the
//! slow-but-correct fallback (MacSeek principle / AGENTS.md).

use std::io;
use std::path::Path;

/// False: the native Direct I/O library is not present.
pub fn available() -> bool {
    false
}

/// No library, no guarantee. (The engine never calls this when
/// `available()` is false.)
pub fn alignment() -> usize {
    0
}

/// N3-3 Step 3 KV-snapshot write: always `Unsupported` on the stub.
pub fn write_direct_file(_path: &Path, _buf: &[u8]) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "beast-ffi: native Direct I/O lib not built on this target",
    ))
}

/// Stub handle: cannot be opened. Exists so call sites compile and degrade
/// at runtime instead of failing the build.
#[derive(Debug)]
pub struct DirectIoFile {
    _never: !,
}

impl DirectIoFile {
    /// Always `Unsupported` — the native lib is not built on this target.
    pub fn open(_path: &Path, _max_outstanding: u32) -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "beast-ffi: native Direct I/O lib not built on this target",
        ))
    }

    /// Always `Unsupported` (unreachable in practice: no handle can exist).
    pub fn read_batch(&mut self, _jobs: &[(u64, u64)], _bufs: &mut [Vec<u8>]) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "beast-ffi: native Direct I/O lib not built on this target",
        ))
    }

    /// Always `Unsupported` (N3-2 Step 3 zero-copy variant).
    pub fn read_batch_direct(
        &mut self,
        _jobs: &[(u64, u64)],
        _dsts: &mut [&mut [u8]],
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "beast-ffi: native Direct I/O lib not built on this target",
        ))
    }
}
