# M1B Phase C section 4: hybrid expert caching on the server.
# Base placement from the CUDA sweep (parameter). One variable at a time:
#   control (no cache) -> cache MiB sweep at DIRECT_IO=0 -> DIRECT_IO 0/1 at
#   the chosen MiB. Each run: fresh llama-server (cold prefix cache), one
#   /completion request (short-coding prompt, n_predict 32, temp 0), response
#   timings + cached_n recorded, server stopped.
param(
    [Parameter(Mandatory = $true)][int]$BaseNgl,
    [int[]]$CacheMiB = @(512, 1024, 2048)
)
$BIN = "C:\Beast\llama.cpp\build-beast-cu135-fixed\bin\Release"
$RES = "C:\Beast\runtime\tools\beast-check\results\m1b"
$TC = "C:\Beast\runtime\tools\beast-check"
$MODEL = "C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf"
$PROMPT = Get-Content "$TC\prompts\short-coding.txt" -Raw

function Invoke-ServerRun {
    param([string]$Tag, [int]$CacheMiB, [string]$Dio)
    $env:LLAMA_MOE_CACHE_DIRECT_IO = $Dio
    $srvArgs = @(
        "-m", $MODEL, "-c", "2048", "-np", "1", "-fa", "on",
        "-ngl", "$BaseNgl", "-ncmoe", "40", "-lzm", "on",
        "--port", "8091")
    if ($CacheMiB -gt 0) { $srvArgs += @("--moe-cache-mib", "$CacheMiB") }
    $m = Start-Process powershell -ArgumentList @(
        "-NoProfile", "-File", "$TC\monitor.ps1", "-ProcName", "llama-server",
        "-Csv", "$RES\$tag.csv", "-IntervalSec", "1", "-MaxMinutes", "15") -PassThru -NoNewWindow
    $srv = Start-Process -FilePath "$BIN\llama-server.exe" -ArgumentList $srvArgs `
        -RedirectStandardOutput "$RES\$tag.server.log" `
        -RedirectStandardError "$RES\$tag.server.err" -PassThru -NoNewWindow

    # wait for readiness (max 300 s)
    $ready = $false
    for ($i = 0; $i -lt 300; $i++) {
        Start-Sleep -Seconds 1
        if ($srv.HasExited) { break }
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:8091/health" -TimeoutSec 2 -ErrorAction Stop
            if ($h) { $ready = $true; break }
        } catch { }
    }
    if (-not $ready) {
        Write-Host "$tag : server not ready; exiting $($srv.ExitCode)"
        if (-not $srv.HasExited) { Stop-Process -Id $srv.Id -Force }
        if (-not $m.HasExited) { Stop-Process -Id $m.Id -Force -ErrorAction SilentlyContinue }
        Remove-Item Env:LLAMA_MOE_CACHE_DIRECT_IO -ErrorAction SilentlyContinue
        return
    }
    $body = @{ prompt = $PROMPT; n_predict = 32; temperature = 0 } | ConvertTo-Json -Depth 3
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8091/completion" -Method Post `
            -Body $body -ContentType "application/json" -TimeoutSec 900
        $resp | ConvertTo-Json -Depth 6 | Set-Content "$RES\$tag.response.json" -Encoding utf8
        Write-Host "$tag : ok"
    } catch {
        Write-Host "$tag : request failed: $_"
    }
    if (-not $srv.HasExited) { Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 5
    if (-not $m.HasExited) { Stop-Process -Id $m.Id -Force -ErrorAction SilentlyContinue }
    Remove-Item Env:LLAMA_MOE_CACHE_DIRECT_IO -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 10
}

Invoke-ServerRun -Tag "hyb-control-nocache" -CacheMiB 0 -Dio "0"
foreach ($mb in $CacheMiB) {
    Invoke-ServerRun -Tag "hyb-$mb-dio0" -CacheMiB $mb -Dio "0"
}
# DIRECT_IO comparison at 1024 MiB (middle candidate)
Invoke-ServerRun -Tag "hyb-1024-dio1" -CacheMiB 1024 -Dio "1"