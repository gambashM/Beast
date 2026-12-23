# M1B Phase C section 3: conservative CUDA placement sweep.
# Incremental GPU layer counts with ALL routed MoE layers on CPU (-ncmoe 40),
# so GPU holds attention/dense/shared only (tensor dump: ~150-170 MB/layer).
# Each config: monitor + llama-bench smoke (-p 256 -n 32 -r 1).
# Abort thresholds: monitor.ps1 defaults (final set).
$BIN = "C:\Beast\llama.cpp\build-beast-cu135-fixed\bin\Release"
$RES = "C:\Beast\runtime\tools\beast-check\results\m1b"
$TC = "C:\Beast\runtime\tools\beast-check"
$MODEL = "C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf"

foreach ($ngl in @(8, 16, 24, 32)) {
    $tag = "cuda-ngl$ngl"
    $m = Start-Process powershell -ArgumentList @(
        "-NoProfile", "-File", "$TC\monitor.ps1", "-ProcName", "llama-bench",
        "-Csv", "$RES\$tag.csv", "-IntervalSec", "1", "-MaxMinutes", "20") -PassThru -NoNewWindow
    $p = Start-Process -FilePath "$BIN\llama-bench.exe" -ArgumentList @(
            "-m", $MODEL, "-ngl", "$ngl", "-ncmoe", "40", "-lzm", "on",
            "-p", "256", "-n", "32", "-r", "1", "-o", "json") `
        -RedirectStandardOutput "$RES\$tag.json" `
        -RedirectStandardError "$RES\$tag.err" -PassThru -NoNewWindow
    $p.WaitForExit()
    Write-Host "$tag exit: $($p.ExitCode)"
    if (-not $m.HasExited) { Stop-Process -Id $m.Id -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 15
}