# M1B Phase D preparation - Windows preparation (owner-executable).
#
# Fast, read-only except for writing the env file and results dir. Safe to
# run any time (no model loading, no oMLX interaction beyond a TCP probe).
# Ctrl+C at any point is safe (nothing to clean up).
#
# Usage:  powershell -NoProfile -ExecutionPolicy Bypass -File prepare.ps1 [-ModelDir <dir>]
#
# Compatible with Windows PowerShell 5.1 and PowerShell 7+.

[CmdletBinding()]
param(
    [string]$ModelDir = "C:\Beast\models\DeepSeek-1214",
    [string]$ResultsDir = "C:\Beast\runtime\tools\beast-check\results\phase-d",
    [string]$RpcHost = "192.168.50.193",
    [int]$RpcPort = 50052
)

$ErrorActionPreference = "Stop"
$BC = "C:\Beast\runtime\target\release\beast-check.exe"
$TC = "C:\Beast\runtime\tools\beast-check"
$BIN = "C:\Beast\llama.cpp\build-beast-cu135-fixed\bin\Release"
$Manifest = "$TC\manifests\deepseek-1214-ud-iq2-xxs.json"

Write-Host "== Phase D preparation =="

# 1. model integrity (all six shards; refuses to continue otherwise)
Write-Host "[1/5] verifying model shards ..."
& $BC verify-models --manifest $Manifest --dir $ModelDir --no-magic --out "$ResultsDir\verify-models.json"
if ($LASTEXITCODE -ne 0) {
    Write-Host "STOP: model verification failed. Do not continue until all six"
    Write-Host "      shards verify complete (download may still be running)."
    exit 1
}

# 2. inventory + preflight (Windows side only; Mac state is NOT verifiable here)
Write-Host "[2/5] inventory + preflight ..."
New-Item -ItemType Directory -Force $ResultsDir | Out-Null
& $BC inventory --out "$ResultsDir\inventory.json"
& $BC preflight --out "$ResultsDir\preflight.json" --no-omlx-probe

# 3. binaries present
Write-Host "[3/5] checking reference binaries ..."
foreach ($b in @("llama-completion.exe", "llama-bench.exe")) {
    if (-not (Test-Path "$BIN\$b")) { Write-Host "STOP: missing $BIN\$b"; exit 1 }
}

# 4. RPC reachability (informational; the worker is started later by the owner)
Write-Host "[4/5] probing RPC endpoint $RpcHost`:$RpcPort (informational) ..."
$tcp = Test-NetConnection -ComputerName $RpcHost -Port $RpcPort -WarningAction SilentlyContinue
Write-Host ("      RPC reachable: {0} (expected False until start-mac-worker.sh runs)" -f $tcp.TcpTestSucceeded)

# 5. env file for the run scripts
Write-Host "[5/5] writing env file ..."
$envFile = "$ResultsDir\phase-d.env.json"
@{
    model_dir   = $ModelDir
    results_dir = $ResultsDir
    rpc_host    = $RpcHost
    rpc_port    = $RpcPort
    bin_dir     = $BIN
    beast_check = $BC
    prompts     = "$TC\prompts"
} | ConvertTo-Json | Set-Content $envFile -Encoding utf8
Write-Host "wrote $envFile"

Write-Host ""
Write-Host "PREPARATION COMPLETE. Next (owner manual):"
Write-Host "  1. Save/commit both OpenCode sessions at a safe checkpoint."
Write-Host "  2. Stop oMLX on the Mac (this disconnects the coding sessions)."
Write-Host "  3. On the Mac: bash start-mac-worker.sh   (see README.md, step 4)"
Write-Host "  4. Back on Windows: run-distributed.ps1   (smoke, then bench)"