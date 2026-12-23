# Build + run the N1 quant-golden capture tool.
#
# READ-ONLY on the frozen oracle: links build-m5's ggml-base import library and
# loads build-m5's ggml-base.dll at runtime (PATH). Writes ONLY into
# crates/beast-native/tests/golden/ (committed) and target/n1-quant-golden/
# (gitignored build output).
#
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1
#        add -NoRun to build only.

[CmdletBinding()]
param(
    [string]$BeastEngine = "C:\Beast\beast-engine",
    [string]$BuildDir = "build-m5",
    [switch]$NoRun
)

$ErrorActionPreference = "Stop"
$repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$src = Join-Path $PSScriptRoot "main.cpp"
$binDir = Join-Path $repo "target\n1-quant-golden"
$exe = Join-Path $binDir "n1-quant-golden.exe"
$goldenDir = Join-Path $repo "crates\beast-native\tests\golden"

$ggmlInc = Join-Path $BeastEngine "ggml\include"
$ggmlSrc = Join-Path $BeastEngine "ggml\src"
$libDir = Join-Path $BeastEngine (Join-Path $BuildDir "ggml\src\Release")
$dllDir = Join-Path $BeastEngine (Join-Path $BuildDir "bin\Release")

if (-not (Test-Path $src)) { Write-Host "STOP: missing $src"; exit 1 }
if (-not (Test-Path (Join-Path $libDir "ggml-base.lib"))) { Write-Host "STOP: missing ggml-base.lib in $libDir"; exit 1 }
if (-not (Test-Path (Join-Path $dllDir "ggml-base.dll"))) { Write-Host "STOP: missing ggml-base.dll in $dllDir"; exit 1 }

# locate Visual Studio (vcvars64.bat)
$vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { Write-Host "STOP: vswhere not found"; exit 1 }
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { Write-Host "STOP: no VC toolset found via vswhere"; exit 1 }
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) { Write-Host "STOP: missing $vcvars"; exit 1 }

New-Item -ItemType Directory -Force $binDir | Out-Null
New-Item -ItemType Directory -Force $goldenDir | Out-Null

# compile inside a vcvars shell (cl.exe + link against the frozen import lib)
$cmd = @"
call "$vcvars" >nul
cl /nologo /std:c++17 /MD /EHsc /O2 /I"$ggmlInc" /I"$ggmlSrc" "$src" /Fe:"$exe" /Fo:"$binDir\\" /link /LIBPATH:"$libDir" ggml-base.lib
exit /b %ERRORLEVEL%
"@
$cmdFile = Join-Path $binDir "build.cmd"
Set-Content -Path $cmdFile -Value $cmd -Encoding ASCII
Write-Host "build: $cmdFile"
& cmd.exe /c $cmdFile
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: compile failed ($LASTEXITCODE)"; exit 1 }
if (-not (Test-Path $exe)) { Write-Host "STOP: exe not produced"; exit 1 }
Write-Host "[PASS] built $exe"

if ($NoRun) { exit 0 }

# run with the frozen DLLs resolvable (read-only)
$env:PATH = "$dllDir;$env:PATH"
Write-Host "run: $exe $goldenDir"
& $exe $goldenDir
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: golden capture failed ($LASTEXITCODE)"; exit 1 }

# verify the cross-check is empty (magic == F16C expected).
# Format: 'BNQX' | u32 n_h2f | n_h2f*(u16,u32,u32) | u32 n_f2h | n_f2h*(u32,u16,u16)
$xc = Join-Path $goldenDir "fp16_crosscheck.bin"
if (Test-Path $xc) {
    $bytes = [System.IO.File]::ReadAllBytes($xc)
    $nH2F = [BitConverter]::ToUInt32($bytes, 4)
    $offF2H = 8 + 10 * $nH2F
    $nF2H = [BitConverter]::ToUInt32($bytes, $offF2H)
    if ($nH2F -ne 0 -or $nF2H -ne 0) {
        # INFORMATIONAL: the ggml-impl.h magic converter vs F16C hardware.
        # Measured 2026-12-20: h2f 0/65536, f2h 70/16408 (NaN payloads ONLY -
        # magic canonicalizes, F16C keeps sign+top-10 mantissa). beast-native
        # fp16.rs adopts F16C semantics for f32->fp16 (the frozen x86 DLL's
        # actual converter) and is gated by the Rust golden test instead.
        Write-Host "[WARN] fp16 magic-vs-F16C mismatches: h2f=$nH2F f2h=$nF2H (expected 0/70-NaN-only; see fp16_crosscheck.bin)"
    } else {
        Write-Host "[PASS] fp16_crosscheck: 0 mismatches (magic == F16C on all patterns)"
    }
}
Write-Host "[PASS] goldens in $goldenDir"
Get-ChildItem $goldenDir | ForEach-Object { "  {0,-22} {1,10:N0} bytes" -f $_.Name, $_.Length }
