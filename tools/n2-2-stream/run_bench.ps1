# N2-2 Step 3 — streamed-prefill prototype bench runner.
#
# Captures GPU co-tenant state (nvidia-smi) + repo provenance around the run,
# then runs the beast-ffi stream_bench example (release) into results/.
#
# GPU discipline (AGENTS.md): verify the GPU is idle BEFORE the timing run —
# this script records the pre-run nvidia-smi snapshot into the results dir;
# a run with a compute co-tenant is VOID (re-run after it clears).
#
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File run_bench.ps1 [-Trials 8]

param([int]$Trials = 8)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$results = Join-Path $PSScriptRoot "results"
New-Item -ItemType Directory -Force $results | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$outTxt = Join-Path $results "stream_bench_$stamp.txt"
$metaTxt = Join-Path $results "stream_bench_meta_$stamp.txt"

# --- provenance + co-tenant state (pre-run) ---
$head = git -C $root rev-parse HEAD 2>$null
$meta = @"
date=$(Get-Date -Format o)
host=$env:COMPUTERNAME
git_head=$head
trials=$Trials (cold trial 0 dropped by the driver)
--- nvidia-smi PRE ---
"@
$meta += "`n" + (& nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total --format=csv 2>$null | Out-String)
$meta += "`n--- compute apps PRE ---`n"
$meta += (& nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>$null | Out-String)
Set-Content -Path $metaTxt -Value $meta -Encoding ASCII
Write-Host "meta: $metaTxt"

# --- build (release) + run ---
cargo build --release -p beast-ffi --example stream_bench
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: build failed"; exit 1 }
& (Join-Path $root "target\release\examples\stream_bench.exe") --out $outTxt --trials $Trials
$rc = $LASTEXITCODE

# --- co-tenant state (post-run) ---
$post = @"
--- nvidia-smi POST ---
"@
$post += "`n" + (& nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv 2>$null | Out-String)
Add-Content -Path $metaTxt -Value $post -Encoding ASCII

Write-Host "results: $outTxt (exit $rc)"
if ($rc -ne 0) { exit $rc }
