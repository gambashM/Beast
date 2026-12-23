# Build the N2-1 Step 2 ceiling-gate benchmark (io_lib_bench).
#
# Compiles native/io-c/beast_io.c + tools/n2-ceilings/io_lib_bench.c with the
# VC toolset (cl via vcvars64 — same detection as build.ps1 lines 16-21).
# Writes only into tools/n2-ceilings/bin/ and results/.
#
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File build_iolib.ps1

$ErrorActionPreference = "Stop"

$vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { Write-Host "STOP: vswhere not found"; exit 1 }
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { Write-Host "STOP: no VC toolset found via vswhere"; exit 1 }
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not $vcvars) { Write-Host "STOP: missing $vcvars"; exit 1 }

$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$ioSrc = Join-Path $repoRoot "native\io-c\beast_io.c"
$benchSrc = Join-Path $PSScriptRoot "io_lib_bench.c"
foreach ($p in @($ioSrc, $benchSrc)) { if (-not (Test-Path $p)) { Write-Host "STOP: missing $p"; exit 1 } }

$binDir = Join-Path $PSScriptRoot "bin"
New-Item -ItemType Directory -Force $binDir | Out-Null

$cmd = @"
call "$vcvars" >nul
cl /nologo /std:c17 /O2 /W3 /Fo"$binDir\\" "$ioSrc" "$benchSrc" /Fe:"$binDir\io_lib_bench.exe"
if errorlevel 1 exit /b 1
exit /b 0
"@
$cmdFile = Join-Path $binDir "build_iolib.cmd"
Set-Content -Path $cmdFile -Value $cmd -Encoding ASCII
Write-Host "build: $cmdFile"
& cmd.exe /c $cmdFile
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: build failed ($LASTEXITCODE)"; exit 1 }

if (-not (Test-Path (Join-Path $binDir "io_lib_bench.exe"))) { Write-Host "STOP: io_lib_bench.exe not produced"; exit 1 }
Write-Host "[PASS] built io_lib_bench.exe"