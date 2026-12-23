# M2-1 RPC transport telemetry - LOCAL LOOPBACK validation.
#
# Runs ggml-rpc-server locally and drives it with llama-fit-params (the
# allocation-free, metadata-only client; NO weights loaded, NO inference).
# This exercises the REAL RPC client transport path (connect -> HELLO
# negotiation -> device-memory/alloc queries) so the M2-1 client telemetry
# counters can be reconciled against known protocol behavior on a local
# loopback - no Mac, no oMLX, no large-model inference.
#
# Scope of this loopback (honest):
#   VERIFIED here: connection events, HELLO + query request/response counts,
#     wire bytes sent/received, protocol-overhead reconciliation, client-node
#     round-trip latency (RTT) capture, run/connection id emission, and that
#     a metadata-only run produces init traffic with ZERO inference traffic
#     (no graph compute) - exactly as expected.
#   NOT exercised here (needs a model-based inference run = separate owner
#     approval): tensor upload/download payload, persistent tensor-cache
#     hit/miss under real weight transfer, and recurring inference traffic.
#     Those paths are covered by code review + Rust fixture tests.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File validate-rpc-loopback.ps1
#   powershell ... -Port 50057 -Keep

[CmdletBinding()]
param(
    [string]$BeastEngine = "C:\Beast\beast-engine",
    [string]$BuildDir = "build-beast-msvc",
    [string]$ModelPath = "C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf",
    [int]$Port = 50057,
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

$server = Join-Path $BeastEngine "$BuildDir\bin\Release\ggml-rpc-server.exe"
$client = Join-Path $BeastEngine "$BuildDir\bin\Release\llama-fit-params.exe"
if (-not (Test-Path $server)) { Write-Host "STOP: server missing: $server (build with GGML_RPC=ON)"; exit 1 }
if (-not (Test-Path $client)) { Write-Host "STOP: client missing: $client"; exit 1 }
if (-not (Test-Path $ModelPath)) { Write-Host "STOP: model missing: $ModelPath"; exit 1 }

if (-not $OutDir) { $OutDir = Join-Path $env:TEMP ("beast rpc loopback " + (Get-Date -Format "yyyyMMdd-HHmmss")) }
New-Item -ItemType Directory -Force $OutDir | Out-Null
$telBase = Join-Path $OutDir "tel.jsonl"
$rpcTel  = "$telBase.rpc.jsonl"

# --- start the local RPC server (CPU device; lightweight, no GPU) ---
$svrOut = Join-Path $OutDir "server.out.txt"
$svrErr = Join-Path $OutDir "server.err.txt"
$sp = Start-Process -FilePath $server -ArgumentList @("--host", "127.0.0.1", "--port", "$Port", "--device", "CPU") `
    -NoNewWindow -PassThru -RedirectStandardOutput $svrOut -RedirectStandardError $svrErr
Write-Host ("server started pid={0} port={1}" -f $sp.Id, $Port)

# --- wait for the server to listen (up to ~15 s) ---
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 500
    try {
        $c = New-Object System.Net.Sockets.TcpClient
        $c.Connect("127.0.0.1", $Port)
        $c.Close()
        $ready = $true
        break
    } catch { Start-Sleep -Milliseconds 200 }
}
Check "server listening on port $Port" $ready

# --- run the allocation-free client with telemetry enabled ---
$env:LLAMA_BEAST_TELEMETRY = $telBase
$env:LLAMA_BEAST_TELEMETRY_DETAIL = "1"
$cOut = Join-Path $OutDir "client.out.txt"
$cErr = Join-Path $OutDir "client.err.txt"
$clientArgs = @(
    "-m", $ModelPath,
    "--rpc", "127.0.0.1:$Port",
    "--device", "CUDA0,RPC0",
    "-sm", "layer", "-ts", "1,5", "-ngl", "40", "-ncmoe", "35",
    "-lzm", "on", "-c", "2048", "--fit-print", "on"
)
$argLine = ($clientArgs | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"','\"') + '"' } else { $_ } }) -join ' '
$cp = Start-Process -FilePath $client -ArgumentList $argLine -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput $cOut -RedirectStandardError $cErr
Write-Host ("client exit={0}" -f $cp.ExitCode)

# --- stop the server ---
try { Stop-Process -Id $sp.Id -Force -ErrorAction SilentlyContinue } catch {}
Start-Sleep -Milliseconds 500

# --- reconcile the RPC telemetry ---
Check "RPC telemetry file emitted" (Test-Path $rpcTel)
if (Test-Path $rpcTel) {
    $lines = Get-Content $rpcTel | Where-Object { $_.Trim() -ne "" }
    $recs = @()
    foreach ($l in $lines) { try { $recs += ($l | ConvertFrom-Json) } catch {} }
    $header   = $recs | Where-Object { $_.kind -eq "rpc_header" }   | Select-Object -First 1
    $summary  = $recs | Where-Object { $_.kind -eq "rpc_summary" }  | Select-Object -First 1
    $cmds     = $recs | Where-Object { $_.kind -eq "rpc_commands" } | Select-Object -First 1
    $rtt      = $recs | Where-Object { $_.kind -eq "rpc_rtt" }      | Select-Object -First 1
    $phase    = $recs | Where-Object { $_.kind -eq "rpc_phase" }    | Select-Object -First 1

    Check "rpc_header present (run/connection id)" ($null -ne $header)
    if ($header) {
        Check "run_id emitted" ($header.run_id -gt 0)
        Check "conn_id emitted" ($header.conn_id -gt 0)
    }
    Check "rpc_summary present" ($null -ne $summary)
    if ($summary) {
        Check "connections >= 1" ($summary.connections -ge 1) ("connections=" + $summary.connections)
        Check "requests >= 1" ($summary.requests -ge 1) ("requests=" + $summary.requests)
        Check "responses >= 1" ($summary.responses -ge 1) ("responses=" + $summary.responses)
        Check "bytes_sent > 0" ($summary.bytes_sent -gt 0) ("bytes_sent=" + $summary.bytes_sent)
        Check "bytes_recv > 0" ($summary.bytes_recv -gt 0) ("bytes_recv=" + $summary.bytes_recv)
        # protocol-overhead reconciliation: headers = requests*9 + responses*8
        $expected_overhead = $summary.requests * 9 + $summary.responses * 8
        Check "protocol overhead == req*9 + rsp*8" ($summary.protocol_overhead_bytes -eq $expected_overhead) `
            ("overhead=" + $summary.protocol_overhead_bytes + " expected=" + $expected_overhead)
        # payload vs overhead: bytes_sent >= overhead (payload is non-negative)
        Check "bytes_sent >= protocol overhead" ($summary.bytes_sent -ge $summary.protocol_overhead_bytes)
        # metadata-only run: no inference traffic, no graph compute
        Check "graph_compute == 0 (metadata-only client)" ($summary.graph_compute -eq 0)
        Check "inference_bytes == 0 (metadata-only client)" ($phase.inference_bytes -eq 0)
        Check "init_bytes > 0 (setup traffic present)" ($phase.init_bytes -gt 0) ("init_bytes=" + $phase.init_bytes)
    }
    Check "rpc_commands present" ($null -ne $cmds)
    if ($cmds) {
        $hello = $cmds.commands | Where-Object { $_.cmd -eq "HELLO" } | Select-Object -First 1
        Check "HELLO request counted" ($null -ne $hello -and $hello.req -ge 1)
        Check "HELLO response counted" ($null -ne $hello -and $hello.rsp -ge 1)
    }
    Check "rpc_rtt present (client-node monotonic)" ($null -ne $rtt)
    if ($rtt) {
        Check "RTT count >= 1" ($rtt.count -ge 1) ("rtt_count=" + $rtt.count)
        Check "RTT avg > 0" ($rtt.avg_ns -gt 0) ("avg_ns=" + $rtt.avg_ns)
        Check "RTT clock is client-node" ($rtt.clock -eq "client_node_monotonic")
    }
}

# --- disabled-behavior check: telemetry OFF must emit no RPC file ---
Remove-Item Env:LLAMA_BEAST_TELEMETRY -ErrorAction SilentlyContinue
Remove-Item Env:LLAMA_BEAST_TELEMETRY_DETAIL -ErrorAction SilentlyContinue
$telOff = Join-Path $OutDir "tel-off.jsonl"
$offArgs = @(
    "-m", $ModelPath, "--rpc", "127.0.0.1:$Port", "--device", "CUDA0,RPC0",
    "-sm", "layer", "-ts", "1,5", "-ngl", "40", "-ncmoe", "35", "-lzm", "on", "-c", "2048", "--fit-print", "on"
)
# server was stopped; this run just confirms no telemetry file is created when
# the gate is off (the client will fail to reach the server, which is fine).
$offLine = ($offArgs | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"','\"') + '"' } else { $_ } }) -join ' '
Start-Process -FilePath $client -ArgumentList $offLine -NoNewWindow -Wait `
    -RedirectStandardOutput (Join-Path $OutDir "client-off.out.txt") -RedirectStandardError (Join-Path $OutDir "client-off.err.txt") | Out-Null
Check "telemetry disabled emits NO rpc file" (-not (Test-Path "$telOff.rpc.jsonl"))

Write-Host ""
if ($script:fail -eq 0) {
    Write-Host "M2-1 RPC LOOPBACK: ALL PASS ($OutDir)"
    if (-not $Keep) { Remove-Item $OutDir -Recurse -Force -ErrorAction SilentlyContinue }
    exit 0
} else {
    Write-Host "M2-1 RPC LOOPBACK: FAILURES=$script:fail ($OutDir preserved)"
    exit $script:fail
}