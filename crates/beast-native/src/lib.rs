//! beast-native — bare-metal `deepseek41` engine (N1: scalar reference).
//!
//! Milestone contract: docs/milestones/NATIVE-ROADMAP.md (N1), ADR:
//! docs/adr/ADR-0003-beast-native.md, model contract: docs/native/DEEPSEEK41-SPEC.md.
//!
//! HARD INVARIANTS (owner, 2026-12-20):
//! - N1 is SCALAR/REFERENCE only: no SIMD/AVX-512, no CUDA, no Metal fast paths,
//!   no target-cpu/RUSTFLAGS ISA overrides.
//! - The frozen oracle `beast-m5` @ 9083e4348 is the numerical reference; parity
//!   is checked with `beast-check` declared tolerances (see crates/beast-check
//!   telemetry.rs DiagTolerances).
//! - Zero-unsafe policy (ADR-0002): this crate contains no `unsafe`.

#![forbid(unsafe_code)]

pub mod attention;
pub mod engine;
pub mod engram;
pub mod engram_inject;
pub mod gguf;
pub mod gpu;
pub mod hc;
pub mod kv_snapshot;
pub mod loader;
pub mod moe;
pub mod ops;
pub mod quant;
pub mod slab;
pub mod stage2_client;
pub mod tokenizer;
pub mod wired;
