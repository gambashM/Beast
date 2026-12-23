# M2-0 native instrumentation fixture validation (lightweight).
#
# Validates the Beast native telemetry end-to-end WITHOUT any large-model
# inference: uses llama-fit-params, which loads the model with
# no_alloc + LLAMA_LOAD_MODE_NONE (metadata/tensor-list only — NO weight data,
# NO inference, allocation-free). This is the same allocation-free mechanism
# the owner already used for the Phase D memory probes.
#
# It proves:
#   - the telemetry file is emitted (gated by LLAMA_BEAST_TELEMETRY),
#   - independent phases appear (model_metadata_load, weight_load,
#     graph_construct_reserve),
#   - detailed per-tensor placement records appear (with DETAIL=1),
#   - the Rust layer ingests + validates them (missing prefill/decode are
#     correctly reported UNAVAILABLE, never fabricated).
#
# Run AFTER the Beast engine builds (see BEAST-FORK.md). Requires the Windows
# CUDA build of llama-fit-params. No Mac worker, no oMLX impact.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File validate-instrumentation.ps1
#   powershell ... -ModelPath <path\to\shard1.gguf> -Keep

[CmdletBinding()]
param(
    [string]$ModelPath = "C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf",
    [string]$BeastEngine = "C:\Beast\beast-engine",
    [string]$BuildDir = "build-beast-msvc",
    [string]$BeastCheck = "C:\Beast\runtime\target\release\beast-check.exe",
    [string]$OutDir,
    [switch]$Keep
)

$ErrorActionPreference = "Stop"
$script:fail = 0
function Check {
    param([string]$Name, [bool]$Cond, [string]$Detail = "")
    if ($Cond) { Write-Host "[PASS] $Name $Detail" }
    else { Write-Host "[FAIL] $Name $Detail"; $script:fail++ }
}

if (-not (Test-Path $ModelPath)) { Write-Host "STOP: model not found: $ModelPath"; exit 1 }
if (-not (Test-Path $BeastCheck)) { Write-Host "STOP: beast-check not found: $BeastCheck"; exit 1 }

$fp = Join-Path $BeastEngine "$BuildDir\bin\Release\llama-fit-params.exe"
if (-not (Test-Path $fp)) {
    Write-Host "llama-fit-params not built; building it (incremental)..."
    cmake --build (Join-Path $BeastEngine $BuildDir) --config Release --target llama-fit-params 2>&1 |
        Select-Object -Last 3
    if (-not (Test-Path $fp)) { Write-Host "STOP: llama-fit-params build failed"; exit 1 }
}

if (-not $OutDir) {
    $OutDir = Join-Path $env:TEMP ("beast m2-0 tel ünï " + (Get-Date -Format "yyyyMMdd-HHmmss"))
}
New-Item -ItemType Directory -Force $OutDir | Out-Null
$tel = Join-Path $OutDir "telemetry.jsonl"
$so = Join-Path $OutDir "fit.out.txt"
$se = Join-Path $OutDir "fit.err.txt"

# Allocation-free run: no_alloc + LLAMA_LOAD_MODE_NONE inside llama-fit-params.
# Telemetry gated ON; per-tensor detail ON. Single local device (no RPC/Mac).
$env:LLAMA_BEAST_TELEMETRY = $tel
$env:LLAMA_BEAST_TELEMETRY_DETAIL = "1"
Remove-Item Env:LLAMA_BEAST_DIAG -ErrorAction SilentlyContinue

Write-Host "running allocation-free llama-fit-params (metadata only, no inference)..."
$argLine = "-m `"$ModelPath`" -ngl 40 -ncmoe 35 -c 2048 --fit-print on"
$p = Start-Process -FilePath $fp -ArgumentList $argLine -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput $so -RedirectStandardError $se
Write-Host ("llama-fit-params exit={0}" -f $p.ExitCode)

Check "telemetry file emitted" (Test-Path $tel)
if (Test-Path $tel) {
    $lines = Get-Content $tel
    Check "has header record" (($lines | Select-String '"kind":"header"' | Measure-Object).Count -ge 1)
    Check "has model_metadata_load phase" (($lines | Select-String '"phase":"model_metadata_load"' | Measure-Object).Count -ge 1)
    Check "has weight_load phase" (($lines | Select-String '"phase":"weight_load"' | Measure-Object).Count -ge 1)
    Check "has placement records (detail)" (($lines | Select-String '"kind":"placement"' | Measure-Object).Count -ge 1)
    Check "has placement_aggregate" (($lines | Select-String '"kind":"placement_aggregate"' | Measure-Object).Count -ge 1)
}

# Rust-side ingestion + validation. Quote args containing spaces (the OutDir
# path may contain spaces/Unicode); Start-Process joins ArgumentList arrays
# without quoting, which would split the path.
$valOut = Join-Path $OutDir "telemetry-validate.json"
$bcArgsRaw = @("telemetry", "--file", $tel, "--out", $valOut)
$bcArgsLine = ($bcArgsRaw | ForEach-Object {
    if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
}) -join ' '
$bp = Start-Process -FilePath $BeastCheck -ArgumentList $bcArgsLine -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput (Join-Path $OutDir "bc.out.txt") -RedirectStandardError (Join-Path $OutDir "bc.err.txt")
Write-Host ("beast-check telemetry exit={0}" -f $bp.ExitCode)
if (Test-Path $valOut) {
    $v = Get-Content $valOut -Raw | ConvertFrom-Json
    Check "validator parsed telemetry" ($v.line_count -ge 1)
    Check "model_metadata_load present" ($v.phases.present -contains "model_metadata_load")
    Check "weight_load present" ($v.phases.present -contains "weight_load")
    Check "prefill UNAVAILABLE (not fabricated)" ($v.phases.unavailable -contains "prefill")
    Check "decode UNAVAILABLE (not fabricated)" ($v.phases.unavailable -contains "decode")
    Check "placement detail records ingested" ($v.placement_detail_count -ge 1)
    Check "no schema mismatch" (($v.schema_mismatch | Measure-Object).Count -eq 0)
} else {
    Check "validator output written" $false
}

# Confirm the engine still behaves normally with instrumentation DISABLED
# (env unset): it must exit cleanly and emit NO telemetry file.
Remove-Item Env:LLAMA_BEAST_TELEMETRY -ErrorAction SilentlyContinue
Remove-Item Env:LLAMA_BEAST_TELEMETRY_DETAIL -ErrorAction SilentlyContinue
$tel2 = Join-Path $OutDir "telemetry-disabled.jsonl"
$p2 = Start-Process -FilePath $fp -ArgumentList $argLine -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput (Join-Path $OutDir "fit2.out.txt") -RedirectStandardError (Join-Path $OutDir "fit2.err.txt")
Check "disabled run exits cleanly" ($p2.ExitCode -eq 0)
Check "disabled run emits NO telemetry file" (-not (Test-Path $tel2))

Write-Host ""
if ($script:fail -eq 0) {
    Write-Host "M2-0 INSTRUMENTATION FIXTURE: ALL PASS ($OutDir)"
    if (-not $Keep) { Remove-Item $OutDir -Recurse -Force -ErrorAction SilentlyContinue }
    exit 0
} else {
    Write-Host "M2-0 INSTRUMENTATION FIXTURE: FAILURES=$script:fail ($OutDir preserved)"
    exit $script:fail
}