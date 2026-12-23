# M1B Phase C section 2: reproducible CPU-placement baseline repetition.
# 3 x llama-completion (-no-cnv, real short prompt, 32 tokens) with monitor,
# then llama-bench -p 512 -n 64 -r 3 with monitor. Sequential.
$ErrorActionPreference = "Continue"
$BIN = "C:\Beast\llama.cpp\build-beast-cu135-fixed\bin\Release"
$RES = "C:\Beast\runtime\tools\beast-check\results\m1b"
$TC = "C:\Beast\runtime\tools\beast-check"
$MODEL = "C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf"
$MON = "$TC\monitor.ps1"

function Start-Monitor([string]$ProcName, [string]$Csv, [int]$MaxMin) {
    return Start-Process powershell -ArgumentList @(
        "-NoProfile", "-File", $MON, "-ProcName", $ProcName, "-Csv", $Csv,
        "-IntervalSec", "1", "-MaxMinutes", "$MaxMin") -PassThru -NoNewWindow
}

function Stop-Monitor($Proc) {
    if ($Proc -and -not $Proc.HasExited) {
        Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue
    }
}

for ($i = 1; $i -le 3; $i++) {
    $m = Start-Monitor "llama-completion" "$RES\rep-c$i.csv" 12
    $p = Start-Process -FilePath "$BIN\llama-completion.exe" -ArgumentList @(
            "-m", $MODEL, "-c", "2048", "-n", "32", "--temp", "0",
            "-ngl", "0", "-lzm", "on", "-f", "$TC\prompts\short-coding.txt",
            "-no-cnv", "--no-warmup") `
        -RedirectStandardOutput "$RES\rep-c$i.log" `
        -RedirectStandardError "$RES\rep-c$i.err" -PassThru -NoNewWindow
    $pm = Start-Process nvidia-smi -ArgumentList @("pmon", "-c", "180", "-s", "u", "-d", "1") `
        -RedirectStandardOutput "$RES\rep-c$i.pmon" -NoNewWindow -PassThru
    $p.WaitForExit()
    Write-Host "rep-c$i exit: $($p.ExitCode)"
    Start-Sleep -Seconds 5
    Stop-Monitor $m
    Stop-Monitor $pm
    Start-Sleep -Seconds 10
}

$m = Start-Monitor "llama-bench" "$RES\rep-bench.csv" 25
$p = Start-Process -FilePath "$BIN\llama-bench.exe" -ArgumentList @(
        "-m", $MODEL, "-ngl", "0", "-lzm", "on", "-p", "512", "-n", "64",
        "-r", "3", "-o", "json") `
    -RedirectStandardOutput "$RES\rep-bench.json" `
    -RedirectStandardError "$RES\rep-bench.err" -PassThru -NoNewWindow
$p.WaitForExit()
Write-Host "rep-bench exit: $($p.ExitCode)"
Stop-Monitor $m