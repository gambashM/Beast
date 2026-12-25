//! `beast-metal`: Pure Rust + Direct Metal Stage-2 backend for
//! DeepSeek-V4.1 (layers 33-39 dense + `output.weight`).
//!
//! Zero `libmlx`, zero Python. Metal via `objc2-metal 0.3.2`; shaders are
//! precompiled at build time (`build.rs` -> `beast.metallib`) and loaded
//! with `newLibraryWithData`. All `unsafe` Objective-C/Metal FFI is
//! isolated in `ffi` (macOS only); every module above it is safe Rust.
//!
//! CPU references in this crate (`quant`, `ops`, `hc`) port
//! `crates/beast-native` ground truth so GPU kernels can be parity-checked
//! without depending on `beast-native`. This crate is a standalone
//! workspace member (`[workspace]` in its `Cargo.toml`) until Lane 1
//! integrates it; build/test with:
//! `cargo test --manifest-path crates/beast-metal/Cargo.toml -j 4`
//!
//! Design/verification record: `NOTES_N3_4.md`.

pub mod error;
pub mod fp16;
pub mod gguf_stage2;
pub mod hc;
pub mod ops;
pub mod parity;
pub mod quant;
pub mod quant_tables;
pub mod rope;
pub mod transport;

#[cfg(target_os = "macos")]
pub mod arena;
#[cfg(target_os = "macos")]
pub mod bisect;
#[cfg(target_os = "macos")]
pub mod context;
#[cfg(target_os = "macos")]
pub mod ffi;
#[cfg(target_os = "macos")]
pub mod kernels;
#[cfg(target_os = "macos")]
pub mod stage2;
#[cfg(target_os = "macos")]
pub mod warmup;

pub use error::MetalError;
pub use quant::QuantType;

#[cfg(target_os = "macos")]
pub use context::MetalContext;

/// Whether the Direct Metal backend can run on this target.
#[cfg(target_os = "macos")]
pub fn metal_available() -> bool {
    MetalContext::new().is_ok()
}

/// Whether the Direct Metal backend can run on this target.
#[cfg(not(target_os = "macos"))]
pub fn metal_available() -> bool {
    false
}
