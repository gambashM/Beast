//! Build-time Metal shader compilation.
//!
//! On macOS, compiles `shaders/kernels.metal` with
//! `xcrun -sdk macosx metal -std=metal3.2 -mmacos-version-min=14.0
//! -fmetal-math-mode=safe` into `OUT_DIR/beast.metallib` (AOT, loaded at
//! runtime with
//! `newLibraryWithData` — no JIT on the first-token path).
//!
//! Note: `-target arm64-apple-macos14.0` crashes the Metal frontend on
//! this toolchain (verified 2026-12-23, Xcode 27.4 / Metal 32023.921);
//! the host arch is arm64 by default, so `-target` is deliberately omitted.
//! `-std=metal3.2` gives `bfloat` support (used by the BF16 kernel's
//! bit-conversion helper path).
//!
//! A failed compile fails the build loudly. On non-macOS targets an empty
//! placeholder is emitted so the crate still type-checks; the runtime then
//! reports the Metal backend as unavailable.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shaders/kernels.metal");
    println!("cargo:rerun-if-changed=build.rs");

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let metallib = out_dir.join("beast.metallib");

    #[cfg(not(target_os = "macos"))]
    {
        // Placeholder only; `MetalContext::new` is cfg(macos)-only and
        // `metal_available()` returns false off macOS.
        std::fs::write(&metallib, []).expect("write placeholder metallib");
        return;
    }

    #[cfg(target_os = "macos")]
    {
        let manifest_dir =
            PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
        let src = manifest_dir.join("shaders").join("kernels.metal");
        let air = out_dir.join("kernels.air");

        let compile = Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metal",
                "-std=metal3.2",
                "-mmacos-version-min=14.0",
                // Strictest mode supported by this metalfe (32023.921):
                // preserves NaN/Inf/exp(-inf) semantics across stacked
                // layers. `relaxed` and the default also compile, but
                // `safe` passes the full parity suite (verified).
                "-fmetal-math-mode=safe",
                "-c",
                src.to_str().expect("shader path is utf8"),
                "-o",
                air.to_str().expect("air path is utf8"),
            ])
            .output();
        let compile = match compile {
            Ok(o) => o,
            Err(e) => panic!("beast-metal: failed to invoke `xcrun -sdk macosx metal`: {e}"),
        };
        if !compile.status.success() {
            panic!(
                "beast-metal: Metal shader compile failed:\n{}",
                String::from_utf8_lossy(&compile.stderr)
            );
        }

        let link = Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metallib",
                air.to_str().expect("air path"),
                "-o",
            ])
            .arg(metallib.to_str().expect("metallib path"))
            .output()
            .expect("invoke `xcrun -sdk macosx metallib`");
        if !link.status.success() {
            panic!(
                "beast-metal: metallib link failed:\n{}",
                String::from_utf8_lossy(&link.stderr)
            );
        }
        let size = std::fs::metadata(&metallib).map(|m| m.len()).unwrap_or(0);
        println!(
            "cargo:warning=beast-metal: compiled beast.metallib ({} bytes) from shaders/kernels.metal",
            size
        );
    }
}
