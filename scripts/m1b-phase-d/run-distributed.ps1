# M1B Phase D - distributed runner (thin wrapper, Windows PowerShell 5.1+).
#
# All orchestration that touches JSON or native process output lives in the
# Rust beast-check executable. This wrapper:
#   1. creates a run-specific directory (run-<stamp>) so stale monitor CSVs /
#      owned-PID files can never contaminate a run,
#   2. generates run configs via `beast-check gen-run-config` (typed patching,
#      validated, UTF-8 no BOM - NO textual JSON substitution),
#   3. validates every generated config with `beast-check validate-config`
#      BEFORE spawning anything,
#   4. runs completion, then (ONLY on completion success) the controlled
#      llama-bench comparison - fail-closed at every step,
#   5. -Probe: allocation-free real-topology memory probe (llama-fit-params
#      --fit-print; no weights, no inference) with go/no-go rule,
#   6. -Cleanup: delegates to `beast-check cleanup-owned` (PID-tracked only).
#
# Native stdout/stderr are captured INDEPENDENTLY to files via Start-Process
# redirection; PS 5.1 NativeCommandError on informational stderr cannot occur.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File run-distributed.ps1 -Arm 1
#   powershell -NoProfile -ExecutionPolicy Bypass -File run-distributed.ps1 -Arm both
#   powershell -NoProfile -ExecutionPolicy Bypass -File run-distributed.ps1 -Probe
#   powershell -NoProfile -ExecutionPolicy Bypass -File run-distributed.ps1 -Cleanup

[CmdletBinding()]
param(
    [ValidateSet("1", "2", "both")]
    [string]$Arm = "both",
    [switch]$SkipBench,
    [switch]$Cleanup,
    [switch]$Probe,
    # overrides (used by the functional test harness; defaults = production)
    [string]$BeastCheckExe,
    [string]$FitParamsExe,
    [string]$CfgDir,
    [string]$Root,
    [string]$ModelPath,
    [string]$PromptFile
)

$ErrorActionPreference = "Stop"
$BC = if ($BeastCheckExe) { $BeastCheckExe } else { "C:\Beast\runtime\target\release\beast-check.exe" }
$FP = if ($FitParamsExe) { $FitParamsExe } else { "C:\Beast\llama.cpp\build-beast-cu135-fixed\bin\Release\llama-fit-params.exe" }
$TC = "C:\Beast\runtime\tools\beast-check"
$PROMPT = if ($PromptFile) { $PromptFile } else { "$TC\prompts\short-coding.txt" }
$CFGDIR = if ($CfgDir) { $CfgDir } else { "$TC\configs\phase-d" }
$ROOT = if ($Root) { $Root } else { "$TC\results\phase-d" }
$MODEL = if ($ModelPath) { $ModelPath } else { "C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf" }

# Run a native executable with INDEPENDENT stdout/stderr capture. Returns the
# native exit code. Start-Process redirection avoids PS 5.1 NativeCommandError
# on informational stderr (Phase D execution defect 1).
function Invoke-Native {
    param(
        [Parameter(Mandatory = $true)][string]$Exe,
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$StdoutFile,
        [Parameter(Mandatory = $true)][string]$StderrFile
    )
    $argLine = ($Arguments | ForEach-Object {
        if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
    }) -join ' '
    $p = Start-Process -FilePath $Exe -ArgumentList $argLine -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $StdoutFile -RedirectStandardError $StderrFile
    return $p.ExitCode
}

if (-not (Test-Path $BC)) {
    Write-Host "STOP: beast-check release exe not found at $BC (cargo build --release first)"
    exit 1
}

if ($Cleanup) {
    # terminate ONLY owned, still-verified PIDs (name + creation time)
    $files = Get-ChildItem -Path $ROOT -Recurse -Filter "owned-pids.json" -ErrorAction SilentlyContinue
    foreach ($f in $files) {
        Write-Host ("cleanup-owned: {0}" -f $f.FullName)
        & $BC cleanup-owned --file $f.FullName
        if ($LASTEXITCODE -ne 0) { Write-Host "STOP: cleanup-owned failed"; exit 1 }
    }
    exit 0
}

if ($Probe) {
    # Real-topology, ALLOCATION-FREE memory probe (llama-fit-params --fit-print:
    # no_alloc + LLAMA_LOAD_MODE_NONE; NO weights loaded, NO inference).
    # Requires the Mac rpc-server already running (owner starts it).
    # Go/no-go rule: CUDA0 headroom = 7154-ish free - (model+context+compute)
    # - 900 allowance must be >= 1024 for BOTH arms, else DEFER to M2.
    if (-not (Test-Path $FP)) { Write-Host "STOP: $FP missing"; exit 1 }
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $probeDir = Join-Path $ROOT "probe-$stamp"
    New-Item -ItemType Directory -Force $probeDir | Out-Null
    $nvidia = (nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits) -split ','
    $existing = [int]$nvidia[0].Trim()
    $free = [int]$nvidia[1].Trim()
    Write-Host ("nvidia-smi: used={0} MiB free={1} MiB" -f $existing, $free)
    $allPass = $true
    foreach ($a in @("1", "2")) {
        $ncmoe = if ($a -eq "1") { "40" } else { "35" }
        $out = Join-Path $probeDir "fit-arm$a.out.txt"
        $err = Join-Path $probeDir "fit-arm$a.err.txt"
        Write-Host ("== probe arm {0} (-ncmoe {1}) ==" -f $a, $ncmoe)
        $rc = Invoke-Native -Exe $FP -Arguments @(
            "-m", $MODEL, "--rpc", "192.168.50.193:50052", "--device", "CUDA0,RPC0",
            "-sm", "layer", "-ts", "1,5", "-ngl", "40", "-ncmoe", $ncmoe,
            "-lzm", "on", "-c", "2048", "-b", "128", "-ub", "32", "--fit-print", "on"
        ) -StdoutFile $out -StderrFile $err
        Write-Host ("probe arm {0} exit={1}" -f $a, $rc)
        if ($rc -ne 0) {
            Write-Host "STOP: probe failed (nonzero exit). stderr:"
            Get-Content $err | ForEach-Object { Write-Host ("  " + $_) }
            exit 1
        }
        Get-Content $out | ForEach-Object { Write-Host ("  " + $_) }
        # parse the CUDA0 line: "CUDA0 <model> <context> <compute>"
        $line = Select-String -Path $out -Pattern "^CUDA0\s+(\d+)\s+(\d+)\s+(\d+)" | Select-Object -First 1
        if (-not $line) { Write-Host "STOP: no CUDA0 line in probe output"; exit 1 }
        $proj = [int]$line.Matches[0].Groups[1].Value + [int]$line.Matches[0].Groups[2].Value + [int]$line.Matches[0].Groups[3].Value
        $headroom = $free - $proj - 900
        Write-Host ("  CUDA0 projected={0} MiB -> headroom={1} MiB (requirement >= 1024)" -f $proj, $headroom)
        if ($headroom -lt 1024) { $allPass = $false }
    }
    if ($allPass) {
        Write-Host "PROBE PASS: both arms satisfy the headroom requirement."
        exit 0
    } else {
        Write-Host "PROBE FAIL: DEFER the controlled comparison to M2 (do not run the arms)."
        exit 1
    }
}

if (-not (Test-Path $PROMPT)) { Write-Host "STOP: prompt file missing: $PROMPT"; exit 1 }

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$runDir = Join-Path $ROOT "run-$stamp"
New-Item -ItemType Directory -Force $runDir | Out-Null
Write-Host "run directory: $runDir"

$arms = if ($Arm -eq "both") { @("1", "2") } else { @($Arm) }

foreach ($a in $arms) {
    $base = if ($a -eq "1") { Join-Path $CFGDIR "arm1-all-experts-windows.json" } else { Join-Path $CFGDIR "arm2-mac-resident-5layers.json" }
    if (-not (Test-Path $base)) { Write-Host "STOP: missing config $base"; exit 1 }
    $ownedFile = Join-Path $runDir "owned-pids.json"

    # --- completion config (typed generation + validation, fail-closed) ---
    $cfgPath = Join-Path $runDir "config-arm$a.json"
    $genOut = Join-Path $runDir "gen-arm$a.out.txt"
    $genErr = Join-Path $runDir "gen-arm$a.err.txt"
    $rc = Invoke-Native -Exe $BC -Arguments @(
        "gen-run-config", "--template", $base, "--out", $cfgPath,
        "--prompt", $PROMPT, "--owned-pids", $ownedFile,
        "--monitor-csv", (Join-Path $runDir "monitor-arm$a.csv"),
        "--name-suffix", "run-$stamp-arm$a"
    ) -StdoutFile $genOut -StderrFile $genErr
    if ($rc -ne 0) {
        Write-Host "STOP: config generation failed (fail-closed):"
        Get-Content $genErr | ForEach-Object { Write-Host ("  " + $_) }
        exit 1
    }
    $valErr = Join-Path $runDir "validate-arm$a.err.txt"
    $rc = Invoke-Native -Exe $BC -Arguments @("validate-config", "--config", $cfgPath) `
        -StdoutFile (Join-Path $runDir "validate-arm$a.out.txt") -StderrFile $valErr
    if ($rc -ne 0) {
        Write-Host "STOP: generated config rejected by validator (fail-closed):"
        Get-Content $valErr | ForEach-Object { Write-Host ("  " + $_) }
        exit 1
    }

    Write-Host "== arm $a : completion run =="
    $envJson = Join-Path $runDir "env-arm$a.json"
    $rc = Invoke-Native -Exe $BC -Arguments @(
        "run", "--config", $cfgPath, "--owner-approved", "--out", $envJson
    ) -StdoutFile (Join-Path $runDir "run-arm$a.out.txt") -StderrFile (Join-Path $runDir "run-arm$a.err.txt")
    Write-Host ("arm $a completion exit={0}" -f $rc)
    Get-Content (Join-Path $runDir "run-arm$a.err.txt") -ErrorAction SilentlyContinue |
        Where-Object { $_ -match "^state:" } | ForEach-Object { Write-Host ("  " + $_) }
    if ($rc -ne 0) {
        # FAIL CLOSED: never proceed to benchmarking after a failed completion
        Write-Host ("STOP: arm $a completion failed (exit={0}); refusing to benchmark. Artifacts preserved in {1}" -f $rc, $runDir)
        exit 1
    }

    if (-not $SkipBench) {
        Write-Host "== arm $a : controlled llama-bench p512 n64 r3 =="
        $benchCfg = Join-Path $runDir "config-bench-arm$a.json"
        $rc = Invoke-Native -Exe $BC -Arguments @(
            "gen-run-config", "--template", $base, "--out", $benchCfg, "--bench",
            "--owned-pids", $ownedFile,
            "--monitor-csv", (Join-Path $runDir "monitor-bench-arm$a.csv"),
            "--name-suffix", "run-$stamp-bench-arm$a"
        ) -StdoutFile (Join-Path $runDir "gen-bench-arm$a.out.txt") -StderrFile (Join-Path $runDir "gen-bench-arm$a.err.txt")
        if ($rc -ne 0) {
            Write-Host "STOP: bench config generation failed (fail-closed):"
            Get-Content (Join-Path $runDir "gen-bench-arm$a.err.txt") | ForEach-Object { Write-Host ("  " + $_) }
            exit 1
        }
        $rc = Invoke-Native -Exe $BC -Arguments @("validate-config", "--config", $benchCfg) `
            -StdoutFile (Join-Path $runDir "validate-bench-arm$a.out.txt") -StderrFile (Join-Path $runDir "validate-bench-arm$a.err.txt")
        if ($rc -ne 0) {
            Write-Host "STOP: bench config rejected by validator (fail-closed)"
            exit 1
        }
        $benchJson = Join-Path $runDir "bench-arm$a.json"
        $rc = Invoke-Native -Exe $BC -Arguments @(
            "run", "--config", $benchCfg, "--owner-approved", "--out", $benchJson
        ) -StdoutFile (Join-Path $runDir "bench-run-arm$a.out.txt") -StderrFile (Join-Path $runDir "bench-run-arm$a.err.txt")
        Write-Host ("arm $a bench exit={0}" -f $rc)
        if ($rc -ne 0) {
            Write-Host ("STOP: arm $a bench failed (exit={0}); artifacts preserved in {1}" -f $rc, $runDir)
            exit 1
        }
    }
}

Write-Host "DONE. Artifacts in $runDir (envelopes carry state: process/metrics/correctness)."