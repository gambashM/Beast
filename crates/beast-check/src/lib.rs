//! beast-check (Rust port of the Python harness in tools/beast-check).
//!
//! M1A-R: safe Rust only — this crate contains ZERO `unsafe` blocks by design
//! (ADR-0002). N3-1 hygiene (C1): the design rule is now ENFORCED by the
//! compiler (matching beast-native); any future `unsafe` is a build error.
//! Production orchestration never requires Python.

#![forbid(unsafe_code)]
//!
//! Module map mirrors the Python reference one-to-one:
//! config, discovery, engines, inventory, metrics, models, preflight,
//! parsers, report, runner, sha256, cli.

pub mod anatomy;
pub mod cancel;
pub mod cli;
pub mod config;
pub mod discovery;
pub mod engines;
pub mod genconfig;
pub mod gguf_manifest;
pub mod gguf_type_table;
pub mod inventory;
pub mod metrics;
pub mod models;
pub mod native_exc;
pub mod oracle;
pub mod owned;
pub mod parsers;
pub mod plan;
pub mod preflight;
pub mod report;
pub mod runner;
pub mod sha256;
pub mod telemetry;

pub const SCHEMA_VERSION: u32 = 1;
