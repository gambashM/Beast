//! N2-1 Step 2 + Step 3: compile the native C libs with MSVC and link them into
//! this crate. **Std-only** — no third-party build dependencies (ADR-0002
//! minimal-dep policy; the C libs need no `cc` crate).
//!
//! TWO independent native libs, each with its own honest degradation:
//!
//!   1. `native/io-c/beast_io.c` (Step 2) — batched async Direct I/O. Compiled
//!      `/std:c17 /O2 /W3 /MD /c` into `OUT_DIR/beast_io.lib`; on success emits
//!      the `beast_ffi_native` cfg + `link-lib=static=beast_io`.
//!   2. `native/kernels-cpu/bn_kernels.c` (Step 3) — the Zen 4 AVX-512
//!      routed-expert dequant->FMA kernel pack. Same std-only vswhere ->
//!      vcvars64 -> cl pattern, but with `/arch:AVX512` (Zen 4: double-pumped
//!      2x256-bit datapath; AVX512F/BW/DQ/VL). Compiled into
//!      `OUT_DIR/beast_kernels.lib`; on success emits the `beast_ffi_kernels`
//!      cfg + `link-lib=static=beast_kernels`.
//!
//! Windows: locate the VS installation with vswhere (the exact detection
//! pattern of `tools/n2-ceilings/build.ps1` lines 16-21), `call` its
//! vcvars64.bat, compile + `lib`.
//!
//! Degradation (never a hard build failure): if the target is not Windows,
//! vswhere/VC is missing, or a compile fails, we emit `cargo:warning` and build
//! nothing for that lib — `beast_ffi::available()` / `beast_ffi::have_avx512()`
//! return false and the engine keeps its slow-but-correct scalar paths (MacSeek
//! principle). The two libs degrade INDEPENDENTLY: a kernel-toolchain failure
//! does not disable Direct I/O and vice versa.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Locate vcvars64.bat via vswhere (build.ps1:16-21 pattern). None if this is
/// not Windows or no VC toolset with the x64 toolchain is installed.
fn find_vcvars() -> Option<PathBuf> {
    let target = env::var("TARGET").unwrap_or_default();
    if !target.contains("windows") {
        return None;
    }
    let vswhere =
        Path::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if !vswhere.exists() {
        return None;
    }
    let out = Command::new(vswhere)
        .args([
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let vs_path = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if vs_path.is_empty() {
        return None;
    }
    let vcvars = PathBuf::from(&vs_path).join(r"VC\Auxiliary\Build\vcvars64.bat");
    if !vcvars.exists() {
        return None;
    }
    Some(vcvars)
}

/// Run a generated .cmd build script; true on success.
fn run_build_cmd(cmd_path: &Path) -> bool {
    match Command::new("cmd.exe")
        .args(["/c", &cmd_path.display().to_string()])
        .status()
    {
        Ok(s) => s.success(),
        Err(_) => false,
    }
}

/// Step 2: native/io-c/beast_io.c -> beast_io.lib + cfg beast_ffi_native.
fn build_io(manifest: &Path, vcvars: &Option<PathBuf>) {
    let warn = |reason: &str| {
        println!(
            "cargo:warning=beast-ffi: native io lib NOT built ({reason}); \
             available() == false, engine falls back to buffered pread"
        );
    };
    let c_src = manifest.join("../../native/io-c/beast_io.c");
    let c_hdr = manifest.join("../../native/io-c/beast_io.h");
    println!("cargo::rerun-if-changed={}", c_src.display());
    println!("cargo::rerun-if-changed={}", c_hdr.display());
    if !c_src.exists() {
        warn(&format!("missing {}", c_src.display()));
        return;
    }
    let Some(vcvars) = vcvars else {
        let target = env::var("TARGET").unwrap_or_default();
        if !target.contains("windows") {
            warn(&format!(
                "native io lib not built on this target ({target})"
            ));
        } else {
            warn("vswhere/VC toolchain not found");
        }
        return;
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj = out_dir.join("beast_io.obj");
    let lib = out_dir.join("beast_io.lib");
    let cmd_path = out_dir.join("build_beast_io.cmd");
    let script = format!(
        "@echo off\r\n\
         call \"{vcvars}\" >nul\r\n\
         cl /nologo /std:c17 /O2 /W3 /MD /c /Fo\"{obj}\" \"{src}\"\r\n\
         if errorlevel 1 exit /b 1\r\n\
         lib /nologo /OUT:\"{lib}\" \"{obj}\"\r\n\
         if errorlevel 1 exit /b 1\r\n\
         exit /b 0\r\n",
        vcvars = vcvars.display(),
        src = c_src.display(),
        obj = obj.display(),
        lib = lib.display(),
    );
    if let Err(e) = std::fs::write(&cmd_path, script) {
        warn(&format!("cannot write build cmd: {e}"));
        return;
    }
    if !run_build_cmd(&cmd_path) {
        warn("cl/lib failed");
        return;
    }
    if !lib.exists() {
        warn("beast_io.lib not produced");
        return;
    }
    println!("cargo::rustc-check-cfg=cfg(beast_ffi_native)");
    println!("cargo::rustc-cfg=beast_ffi_native");
    println!("cargo::rustc-link-search=native={}", out_dir.display());
    println!("cargo::rustc-link-lib=static=beast_io");
}

/// Step 3: native/kernels-cpu/bn_kernels.c -> beast_kernels.lib +
/// cfg beast_ffi_kernels. AVX-512 arch flags; runtime CPUID probe gates use.
fn build_kernels(manifest: &Path, vcvars: &Option<PathBuf>) {
    let warn = |reason: &str| {
        println!(
            "cargo:warning=beast-ffi: native kernel lib NOT built ({reason}); \
             have_avx512() == false, engine falls back to scalar dequant+matmul"
        );
    };
    let c_src = manifest.join("../../native/kernels-cpu/bn_kernels.c");
    let c_hdr = manifest.join("../../native/kernels-cpu/bn_kernels.h");
    let c_tbl = manifest.join("../../native/kernels-cpu/bn_tables.h");
    println!("cargo::rerun-if-changed={}", c_src.display());
    println!("cargo::rerun-if-changed={}", c_hdr.display());
    println!("cargo::rerun-if-changed={}", c_tbl.display());
    if !c_src.exists() {
        warn(&format!("missing {}", c_src.display()));
        return;
    }
    let Some(vcvars) = vcvars else {
        let target = env::var("TARGET").unwrap_or_default();
        if !target.contains("windows") {
            warn(&format!(
                "native kernel lib not built on this target ({target})"
            ));
        } else {
            warn("vswhere/VC toolchain not found");
        }
        return;
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj = out_dir.join("bn_kernels.obj");
    let lib = out_dir.join("beast_kernels.lib");
    let cmd_path = out_dir.join("build_bn_kernels.cmd");
    // /arch:AVX512 (Zen 4 double-pumped). The runtime CPUID probe
    // (bn_cpu_have_avx512) gates actual use; a non-AVX-512 host falls back to
    // the Rust scalar path before any kernel entry point is called.
    let script = format!(
        "@echo off\r\n\
         call \"{vcvars}\" >nul\r\n\
         cl /nologo /std:c17 /O2 /W3 /MD /arch:AVX512 /c /Fo\"{obj}\" \"{src}\" /I\"{inc}\"\r\n\
         if errorlevel 1 exit /b 1\r\n\
         lib /nologo /OUT:\"{lib}\" \"{obj}\"\r\n\
         if errorlevel 1 exit /b 1\r\n\
         exit /b 0\r\n",
        vcvars = vcvars.display(),
        src = c_src.display(),
        inc = manifest.join("../../native/kernels-cpu").display(),
        obj = obj.display(),
        lib = lib.display(),
    );
    if let Err(e) = std::fs::write(&cmd_path, script) {
        warn(&format!("cannot write build cmd: {e}"));
        return;
    }
    if !run_build_cmd(&cmd_path) {
        warn("cl/lib failed");
        return;
    }
    if !lib.exists() {
        warn("beast_kernels.lib not produced");
        return;
    }
    println!("cargo::rustc-check-cfg=cfg(beast_ffi_kernels)");
    println!("cargo::rustc-cfg=beast_ffi_kernels");
    println!("cargo::rustc-link-search=native={}", out_dir.display());
    println!("cargo::rustc-link-lib=static=beast_kernels");
}

/// N3-2 Step 1: native/kernels-cpu/bn_q8k.c -> beast_kernels_q8k.lib +
/// cfg beast_ffi_kernels_q8k. The Q8_K-activation VNNI/VBMI routed-expert
/// pack (bit-exact vs quant/matmul.rs; STANDALONE — not engine-wired). Same
/// std-only vswhere -> vcvars64 -> cl pattern with /arch:AVX512 (emits zmm +
/// vpdpbusd/vpdpwssd/vpermb/vpmultishiftqb — disassembly-verified); the
/// stricter runtime probe bn_q8k_have_vbmi_vnni() (F/DQ/BW/VL + VBMI + VNNI
/// + XCR0) gates actual use; degrades INDEPENDENTLY of the io/cpu libs.
fn build_q8k(manifest: &Path, vcvars: &Option<PathBuf>) {
    let warn = |reason: &str| {
        println!(
            "cargo:warning=beast-ffi: native Q8_K kernel lib NOT built ({reason}); \
             have_q8k_vbmi_vnni() == false, expert_gemv_q8k falls back to scalar matmul"
        );
    };
    let c_src = manifest.join("../../native/kernels-cpu/bn_q8k.c");
    let c_hdr = manifest.join("../../native/kernels-cpu/bn_q8k.h");
    let c_tbl = manifest.join("../../native/kernels-cpu/bn_q8k_tables.h");
    println!("cargo::rerun-if-changed={}", c_src.display());
    println!("cargo::rerun-if-changed={}", c_hdr.display());
    println!("cargo::rerun-if-changed={}", c_tbl.display());
    if !c_src.exists() {
        warn(&format!("missing {}", c_src.display()));
        return;
    }
    let Some(vcvars) = vcvars else {
        let target = env::var("TARGET").unwrap_or_default();
        if !target.contains("windows") {
            warn(&format!(
                "Q8_K kernel lib not built on this target ({target})"
            ));
        } else {
            warn("vswhere/VC toolchain not found");
        }
        return;
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj = out_dir.join("bn_q8k.obj");
    let lib = out_dir.join("beast_kernels_q8k.lib");
    let cmd_path = out_dir.join("build_bn_q8k.cmd");
    let script = format!(
        "@echo off\r\n\
         call \"{vcvars}\" >nul\r\n\
         cl /nologo /std:c17 /O2 /W3 /MD /arch:AVX512 /c /Fo\"{obj}\" \"{src}\" /I\"{inc}\"\r\n\
         if errorlevel 1 exit /b 1\r\n\
         lib /nologo /OUT:\"{lib}\" \"{obj}\"\r\n\
         if errorlevel 1 exit /b 1\r\n\
         exit /b 0\r\n",
        vcvars = vcvars.display(),
        src = c_src.display(),
        inc = manifest.join("../../native/kernels-cpu").display(),
        obj = obj.display(),
        lib = lib.display(),
    );
    if let Err(e) = std::fs::write(&cmd_path, script) {
        warn(&format!("cannot write build cmd: {e}"));
        return;
    }
    if !run_build_cmd(&cmd_path) {
        warn("cl/lib failed");
        return;
    }
    if !lib.exists() {
        warn("beast_kernels_q8k.lib not produced");
        return;
    }
    println!("cargo::rustc-check-cfg=cfg(beast_ffi_kernels_q8k)");
    println!("cargo::rustc-cfg=beast_ffi_kernels_q8k");
    println!("cargo::rustc-link-search=native={}", out_dir.display());
    println!("cargo::rustc-link-lib=static=beast_kernels_q8k");
}

/// N2-2 Step 1: locate the PINNED CUDA v13.5 nvcc. Hard-prefer the pinned
/// v13.5 path (a v13.1 CUDA also exists on this host — the dual-CUDA LNK2005
/// hazard); never fall back to a different major.minor. None if v13.5 is absent.
fn find_nvcc_v135() -> Option<PathBuf> {
    let pinned =
        PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe");
    if pinned.exists() {
        return Some(pinned);
    }
    // Honor an explicit CUDAToolkit_ROOT only if it IS v13.5 (guard the hazard).
    if let Ok(root) = env::var("CUDAToolkit_ROOT") {
        let nvcc = Path::new(&root).join("bin").join("nvcc.exe");
        if nvcc.exists() && root.contains("v13.5") {
            return Some(nvcc);
        }
    }
    None
}

/// N2-2 Step 1: native/cuda-sm75/bn_cuda.cu -> beast_cuda.lib + cfg
/// beast_ffi_cuda. nvcc 13.5 -arch=sm_75 (Turing), cl as host compiler via
/// vcvars, /MD to match the CRT (LNK4098 lesson). Independent degradation: a
/// missing/mismatched CUDA toolkit disables ONLY the CUDA lib (have_device()
/// == false -> engine uses the scalar matmul); io + cpu libs are unaffected.
///
/// N2-2 Step 3: the SAME nvcc step also compiles the standalone streamed-
/// prefill prototype (bn_stream.cu) into a SECOND obj merged into the same
/// lib; cfg beast_ffi_cuda_stream is emitted only when that obj built (the
/// GEMV pack degrades independently of the prototype). bn_stream.cu
/// DELAY-LOADS cublas64_13.dll (LoadLibraryExA + GetProcAddress): v13.5
/// ships only the cublas IMPORT lib, and a hard cublas DLL dependency would
/// break the static-cudart "tests run on any host" design — so kernel32 is
/// linked explicitly (std-only, no third-party crates).
fn build_cuda(manifest: &Path, vcvars: &Option<PathBuf>) {
    let warn = |reason: &str| {
        println!(
            "cargo:warning=beast-ffi: CUDA kernel lib NOT built ({reason}); \
             have_device() == false, engine falls back to scalar quant matmul"
        );
    };
    let cu_src = manifest.join("../../native/cuda-sm75/bn_cuda.cu");
    let cu_hdr = manifest.join("../../native/cuda-sm75/bn_cuda.h");
    let st_src = manifest.join("../../native/cuda-sm75/bn_stream.cu");
    let st_hdr = manifest.join("../../native/cuda-sm75/bn_stream.h");
    println!("cargo::rerun-if-changed={}", cu_src.display());
    println!("cargo::rerun-if-changed={}", cu_hdr.display());
    println!("cargo::rerun-if-changed={}", st_src.display());
    println!("cargo::rerun-if-changed={}", st_hdr.display());
    if !cu_src.exists() {
        warn(&format!("missing {}", cu_src.display()));
        return;
    }
    let Some(nvcc) = find_nvcc_v135() else {
        warn("CUDA v13.5 nvcc not found at the pinned path (dual-CUDA hazard: not falling back to v13.1)");
        return;
    };
    let Some(vcvars) = vcvars else {
        let target = env::var("TARGET").unwrap_or_default();
        if !target.contains("windows") {
            warn(&format!("CUDA lib not built on this target ({target})"));
        } else {
            warn("vcvars/VC toolchain not found (nvcc needs cl as host compiler)");
        }
        return;
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj = out_dir.join("bn_cuda.obj");
    let st_obj = out_dir.join("bn_stream.obj");
    let lib = out_dir.join("beast_cuda.lib");
    let cmd_path = out_dir.join("build_bn_cuda.cmd");
    let cuda_root = nvcc
        .parent()
        .and_then(|p| p.parent())
        .expect("nvcc under <root>\\bin");
    let cuda_lib = cuda_root.join("lib").join("x64");
    // -arch=sm_75 (Turing, RTX 2070). /MD via --compiler-options to match the
    // cl-built libs' CRT. nvcc finds its own includes/libs relative to itself.
    // The prototype obj is compiled second and its failure is NON-fatal (the
    // GEMV pack still ships); a stale prototype obj is deleted first so a
    // failed compile can never masquerade as a success.
    let stream_step = if st_src.exists() {
        format!(
            "if exist \"{st}\" del /q \"{sto}\"\r\n             \"{nvcc}\" -arch=sm_75 -O3 -std=c++17 -Xptxas -v --compiler-options /MD -c -o \"{sto}\" \"{st}\" -I\"{inc}\"\r\n             if errorlevel 1 (echo STREAM_COMPILE_FAILED) else (echo STREAM_COMPILE_OK)\r\n             ",
            st = st_src.display(),
            sto = st_obj.display(),
            nvcc = nvcc.display(),
            inc = manifest.join("../../native/cuda-sm75").display(),
        )
    } else {
        String::from("echo STREAM_COMPILE_SKIPPED\r\n             ")
    };
    let script = format!(
        "@echo off\r\n\
         call \"{vcvars}\" >nul\r\n\
         \"{nvcc}\" -arch=sm_75 -O3 -std=c++17 -Xptxas -v --compiler-options /MD -c -o \"{obj}\" \"{src}\" -I\"{inc}\"\r\n\
         if errorlevel 1 exit /b 1\r\n\
         {stream_step}\
         if exist \"{sto}\" (lib /nologo /OUT:\"{lib}\" \"{obj}\" \"{sto}\") else (lib /nologo /OUT:\"{lib}\" \"{obj}\")\r\n\
         if errorlevel 1 exit /b 1\r\n\
         exit /b 0\r\n",
        vcvars = vcvars.display(),
        nvcc = nvcc.display(),
        src = cu_src.display(),
        inc = manifest.join("../../native/cuda-sm75").display(),
        obj = obj.display(),
        sto = st_obj.display(),
        lib = lib.display(),
    );
    if let Err(e) = std::fs::write(&cmd_path, script) {
        warn(&format!("cannot write build cmd: {e}"));
        return;
    }
    if !run_build_cmd(&cmd_path) {
        warn("nvcc/lib failed");
        return;
    }
    if !lib.exists() {
        warn("beast_cuda.lib not produced");
        return;
    }
    println!("cargo::rustc-check-cfg=cfg(beast_ffi_cuda)");
    println!("cargo::rustc-cfg=beast_ffi_cuda");
    if st_obj.exists() {
        println!("cargo::rustc-check-cfg=cfg(beast_ffi_cuda_stream)");
        println!("cargo::rustc-cfg=beast_ffi_cuda_stream");
    }
    println!("cargo::rustc-link-search=native={}", out_dir.display());
    if cuda_lib.exists() {
        println!("cargo::rustc-link-search=native={}", cuda_lib.display());
    }
    println!("cargo::rustc-link-lib=static=beast_cuda");
    // kernel32: bn_stream.cu delay-loads cublas64_13.dll via
    // LoadLibraryExA/GetProcAddress/FreeLibrary (host path only).
    println!("cargo::rustc-link-lib=dylib=kernel32");
    // cudart STATIC (cudart_static.lib): bundles the CUDA runtime into every
    // linking binary, so there is NO runtime cudart.dll dependency — `cargo
    // test --workspace` and the Step-2 engine run on any machine (a GPU-less /
    // toolkit-less host degrades to the stub via have_device()==false). Dynamic
    // cudart would force cudart.dll onto PATH for every test binary.
    println!("cargo::rustc-link-lib=static=cudart_static");
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let vcvars = find_vcvars();
    build_io(&manifest, &vcvars);
    build_kernels(&manifest, &vcvars);
    build_q8k(&manifest, &vcvars);
    build_cuda(&manifest, &vcvars);
}
