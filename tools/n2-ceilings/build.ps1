# Build the N2-0 hardware ceiling benchmarks (ddr5_bench, nvme_bench, cuda_bench).
#
# Compiles with the VC toolset (cl via vcvars64) and nvcc from CUDA v13.5
# (CUDAToolkit_ROOT pinned to v13.5; v13.1 also present but NOT used).
# Reads nothing but its own sources; writes only into bin/ and results/ under
# tools/n2-ceilings/. Mirrors the vcvars invocation style of
# tools/n1-quant-golden/build.ps1.
#
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1

$ErrorActionPreference = "Stop"

$cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
if (-not (Test-Path (Join-Path $cudaRoot "bin\nvcc.exe"))) { Write-Host "STOP: missing $cudaRoot"; exit 1 }

$vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { Write-Host "STOP: vswhere not found"; exit 1 }
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { Write-Host "STOP: no VC toolset found via vswhere"; exit 1 }
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) { Write-Host "STOP: missing $vcvars"; exit 1 }

$src = $PSScriptRoot
$binDir = Join-Path $src "bin"
$resultsDir = Join-Path $src "results"
New-Item -ItemType Directory -Force $binDir | Out-Null
New-Item -ItemType Directory -Force $resultsDir | Out-Null

$ddr = Join-Path $src "ddr5_bench.c"
$nvme = Join-Path $src "nvme_bench.c"
$cu = Join-Path $src "cuda_bench.cu"
foreach ($p in @($ddr, $nvme, $cu)) { if (-not (Test-Path $p)) { Write-Host "STOP: missing $p"; exit 1 } }

# compile inside a vcvars shell; CUDA v13.5 bin first on PATH for nvcc/runtime DLLs
$cmd = @"
call "$vcvars" >nul
set "PATH=$cudaRoot\bin;%PATH%"
set "CUDAToolkit_ROOT=$cudaRoot"
cl /nologo /std:c17 /O2 /W3 /Fo"$binDir\\" "$ddr" /Fe:"$binDir\ddr5_bench.exe"
if errorlevel 1 exit /b 1
cl /nologo /std:c17 /O2 /W3 /Fo"$binDir\\" "$nvme" /Fe:"$binDir\nvme_bench.exe"
if errorlevel 1 exit /b 1
nvcc -arch=sm_75 -O3 "$cu" -o "$binDir\cuda_bench.exe" -lcublas
if errorlevel 1 exit /b 1
exit /b 0
"@
$cmdFile = Join-Path $binDir "build.cmd"
Set-Content -Path $cmdFile -Value $cmd -Encoding ASCII
Write-Host "build: $cmdFile"
& cmd.exe /c $cmdFile
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: build failed ($LASTEXITCODE)"; exit 1 }

foreach ($exe in @("ddr5_bench.exe", "nvme_bench.exe", "cuda_bench.exe")) {
    if (-not (Test-Path (Join-Path $binDir $exe))) { Write-Host "STOP: $exe not produced"; exit 1 }
    Write-Host "[PASS] built $exe"
}

# convenience runner: puts the CUDA v13.5 bin (cublas/cudart DLLs) on PATH and
# runs all three benchmarks with the given trial count into results/.
$runCmd = @"
@echo off
set "PATH=$cudaRoot\bin;%PATH%"
"%binDir%\ddr5_bench.exe" %1 "%resultsDir%\ddr5_bench.txt"
if errorlevel 1 exit /b 1
"%binDir%\nvme_bench.exe" %1 "%resultsDir%\nvme_bench.txt"
if errorlevel 1 exit /b 1
"%binDir%\cuda_bench.exe" %1 "%resultsDir%\cuda_bench.txt"
if errorlevel 1 exit /b 1
"@
$runFile = Join-Path $binDir "run_benchmarks.cmd"
Set-Content -Path $runFile -Value $runCmd -Encoding ASCII
Write-Host "[PASS] wrote $runFile (usage: run_benchmarks.cmd [trials], default 9)"