//! Step-1 warmup entry point: PSO creation + a validation dispatch, then
//! a memory snapshot. `MetalContext::warmup` does the work; this wrapper
//! records the resulting device/memory state for the Stage-2 startup log.

use crate::context::{MemorySnapshot, MetalContext};
use crate::error::MetalError;

pub fn run_warmup(ctx: &MetalContext) -> Result<MemorySnapshot, MetalError> {
    ctx.warmup()?;
    Ok(ctx.memory_snapshot())
}
