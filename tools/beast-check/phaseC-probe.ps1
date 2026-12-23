# M1B Phase C correctness isolation: why does the server path emit EOS first?
# Three server configs, one /completion request each (short prompt, n_predict 8).
$BIN = "C:\Beast\llama.cpp\build-beast-cu135-fixed\bin\Release"
$RES = "C:\Beast\runtime\tools\beast-check\results\m1b"
$TC = "C:\Beast\runtime\tools\beast-check"
$MODEL = "C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf"
$PROMPT = Get-Content "$TC\prompts\short-coding.txt" -Raw

function Invoke-ServerProbe {
    param([string]$Tag, [string[]]$Extra)
    $srvArgs = @("-m", $MODEL, "-c", "2048", "-np", "1", "--port", "8092") + $Extra
    $srv = Start-Process -FilePath "$BIN\llama-server.exe" -ArgumentList $srvArgs `
        -RedirectStandardOutput "$RES\probe-$Tag.log" `
        -RedirectStandardError "$RES\probe-$Tag.err" -PassThru -NoNewWindow
    $ready = $false
    for ($i = 0; $i -lt 300; $i++) {
        Start-Sleep -Seconds 1
        if ($srv.HasExited) { break }
        try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:8092/health" -TimeoutSec 2 -ErrorAction Stop; if ($h) { $ready = $true; break } } catch { }
    }
    if (-not $ready) { Write-Host "$Tag not ready"; if (-not $srv.HasExited) { Stop-Process -Id $srv.Id -Force }; return }
    $body = @{ prompt = $PROMPT; n_predict = 8; temperature = 0 } | ConvertTo-Json -Depth 3
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8092/completion" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 600
        $resp | ConvertTo-Json -Depth 6 | Set-Content "$RES\probe-$Tag.response.json" -Encoding utf8
        Write-Host "$Tag predicted_n=$($resp.tokens_predicted) content_head=$($resp.content.Substring(0, [Math]::Min(40, $resp.content.Length)) -replace '\r|\n', ' ')"
    } catch { Write-Host "$Tag request failed: $_" }
    if (-not $srv.HasExited) { Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 10
}

# s1: baseline placement, no fa, no lzm (closest to the working completion runs)
Invoke-ServerProbe -Tag "s1-ngl0-plain" -Extra @("-ngl", "0")
# s2: hybrid placement WITHOUT flash-attn (hybrid runs used -fa on)
Invoke-ServerProbe -Tag "s2-ngl24-ncmoe40-lzm" -Extra @("-ngl", "24", "-ncmoe", "40", "-lzm", "on")
# s3: lzm isolated at the baseline placement
Invoke-ServerProbe -Tag "s3-ngl0-lzm" -Extra @("-ngl", "0", "-lzm", "on")