//! Bump arena over a single `StorageModeShared` `MTLBuffer`.
//!
//! Stage-2 scratch (activations, quantized activations, outputs) is carved
//! out of one allocation instead of per-tensor `newBuffer` calls. The arena
//! is single-threaded, non-reentrant, and reset by `rewind()` between
//! tokens/layers. On unified memory (Apple Silicon) the shared contents
//! pointer is directly CPU-visible; `write`/`read` go through the same
//! bounds-checked helpers as `MetalContext`.

use crate::context::MetalContext;
use crate::error::MetalError;
use crate::ffi;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaSlice {
    pub offset: usize,
    pub len: usize,
}

pub struct Arena {
    buffer: ffi::Buffer,
    capacity: usize,
    offset: usize,
}

impl Arena {
    pub fn new(ctx: &MetalContext, capacity: usize) -> Result<Self, MetalError> {
        if capacity == 0 {
            return Err(MetalError::invalid("zero-capacity arena"));
        }
        let buffer = ctx.make_buffer_len(capacity)?;
        Ok(Self {
            buffer,
            capacity,
            offset: 0,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn used(&self) -> usize {
        self.offset
    }

    pub fn remaining(&self) -> usize {
        self.capacity - self.offset
    }

    pub fn buffer(&self) -> &ffi::Buffer {
        &self.buffer
    }

    /// Allocate `len` bytes at `align` (power of two). Returns the slice
    /// range within the arena buffer; use `ctx.buffer_write` /
    /// `BufferBinding::at` with `slice.offset`.
    pub fn alloc(&mut self, len: usize, align: usize) -> Result<ArenaSlice, MetalError> {
        if !align.is_power_of_two() {
            return Err(MetalError::invalid(format!(
                "arena alignment {align} is not a power of two"
            )));
        }
        let offset = self.offset.div_ceil(align) * align;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| MetalError::invalid("arena allocation overflow"))?;
        if end > self.capacity {
            return Err(MetalError::invalid(format!(
                "arena out of capacity: need {end}, capacity {}",
                self.capacity
            )));
        }
        self.offset = end;
        Ok(ArenaSlice { offset, len })
    }

    /// Reset the bump pointer; previously allocated slices are invalid.
    pub fn rewind(&mut self) {
        self.offset = 0;
    }

    /// Reset the bump pointer to a previously recorded offset
    /// (`used()`), invalidating slices allocated after it. Used by the
    /// chunked-prefill path to reuse per-layer transient scratch while
    /// keeping the persistent batch slices allocated before the mark.
    pub fn rewind_to(&mut self, offset: usize) {
        debug_assert!(offset <= self.offset);
        self.offset = offset;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_os = "macos")]
    fn arena_bump_and_rewind() {
        let ctx = MetalContext::new().expect("metal context");
        let mut arena = Arena::new(&ctx, 1024).unwrap();
        let a = arena.alloc(16, 16).unwrap();
        assert_eq!(a.offset, 0);
        let b = arena.alloc(8, 32).unwrap();
        assert_eq!(b.offset, 32); // aligned up from 16
        assert!(arena.alloc(2000, 1).is_err());
        arena.rewind();
        assert_eq!(arena.alloc(16, 16).unwrap().offset, 0);
        // Round-trip through the shared buffer.
        ctx.buffer_write(arena.buffer(), &[1, 2, 3, 4], 0).unwrap();
        let mut dst = [0u8; 4];
        ctx.buffer_read(arena.buffer(), &mut dst, 0).unwrap();
        assert_eq!(dst, [1, 2, 3, 4]);
    }
}
