# M1B Phase C section 4b: hybrid TG recovery via /v1/chat/completions.
# The server's decode path computes (log eval time lines) but its /completion
# and chat CONTENT surfaces are defective for this model (EOS-first / empty
# content). Timings from the server log are still valid speed measurements;
# content validity is NOT claimed. Same configs/variables as §4.
param(
    [Parameter(Mandatory = $true)][int]$BaseNgl,
    [int[]]$CacheMiB = @(512, 1024, 2048)
)
$BIN = "C:\Beast\llama.cpp\build-beast-cu135-fixed\bin\Release"
$RES = "C:\Beast\runtime\tools\beast-check\results\m1b"
$TC = "C:\Beast\runtime\tools\beast-check"
$MODEL = "C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf"
$PROMPT = Get-Content "$TC\prompts\short-coding.txt" -Raw

function Invoke-ServerRun2 {
    param([string]$Tag, [int]$CacheMiB, [string]$Dio)
    $env:LLAMA_MOE_CACHE_DIRECT_IO = $Dio
    $srvArgs = @(
        "-m", $MODEL, "-c", "2048", "-np", "1", "-fa", "on",
        "-ngl", "$BaseNgl", "-ncmoe", "40", "-lzm", "on",
        "--port", "8094")
    if ($CacheMiB -gt 0) { $srvArgs += @("--moe-cache-mib", "$CacheMiB") }
    $m = Start-Process powershell -ArgumentList @(
        "-NoProfile", "-File", "$TC\monitor.ps1", "-ProcName", "llama-server",
        "-Csv", "$RES\$tag.csv", "-IntervalSec", "1", "-MaxMinutes", "20") -PassThru -NoNewWindow
    $srv = Start-Process -FilePath "$BIN\llama-server.exe" -ArgumentList $srvArgs `
        -RedirectStandardOutput "$RES\$tag.s4.log" `
        -RedirectStandardError "$RES\$tag.s4.err" -PassThru -NoNewWindow
    $ready = $false
    for ($i = 0; $i -lt 300; $i++) {
        Start-Sleep -Seconds 1
        if ($srv.HasExited) { break }
        try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:8094/health" -TimeoutSec 2 -ErrorAction Stop; if ($h) { $ready = $true; break } } catch { }
    }
    if (-not $ready) {
        Write-Host "$tag : not ready"
        if (-not $srv.HasExited) { Stop-Process -Id $srv.Id -Force }
        if (-not $m.HasExited) { Stop-Process -Id $m.Id -Force -ErrorAction SilentlyContinue }
        Remove-Item Env:LLAMA_MOE_CACHE_DIRECT_IO -ErrorAction SilentlyContinue
        return
    }
    $body = @{
        messages    = @(@{ role = "user"; content = $PROMPT })
        max_tokens  = 32
        temperature = 0
    } | ConvertTo-Json -Depth 5
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8094/v1/chat/completions" -Method Post `
            -Body $body -ContentType "application/json" -TimeoutSec 900
        $resp | ConvertTo-Json -Depth 6 | Set-Content "$RES\$tag.s4.response.json" -Encoding utf8
        Write-Host "$tag : finish=$($resp.choices[0].finish_reason) completion_tokens=$($resp.usage.completion_tokens)"
    } catch { Write-Host "$tag : request failed: $_" }
    Start-Sleep -Seconds 3
    if (-not $srv.HasExited) { Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 5
    if (-not $m.HasExited) { Stop-Process -Id $m.Id -Force -ErrorAction SilentlyContinue }
    Remove-Item Env:LLAMA_MOE_CACHE_DIRECT_IO -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 10
}

Invoke-ServerRun2 -Tag "s4b-control-nocache" -CacheMiB 0 -Dio "0"
foreach ($mb in $CacheMiB) { Invoke-ServerRun2 -Tag "s4b-$mb-dio0" -CacheMiB $mb -Dio "0" }
Invoke-ServerRun2 -Tag "s4b-1024-dio1" -CacheMiB 1024 -Dio "1"