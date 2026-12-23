# Anomaly sampler: runs a llama-completion variant and samples VRAM/RAM/IO.
# Usage: anomaly-sample.ps1 -Tag V2 -ExtraArgs @("-dev","CPU")
param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [string[]]$ExtraArgs = @(),
    [string]$Model = "C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf",
    [string]$Prompt = "C:\Beast\runtime\tools\beast-check\prompts\tiny.txt",
    [int]$Ctx = 512,
    [int]$N = 4,
    [int]$MaxMinutes = 6
)

$BIN = "C:\Beast\llama.cpp\build-beast-cu135-fixed\bin\Release"
$RES = "C:\Beast\runtime\tools\beast-check\results\m1b"
$csv = "$RES\anomaly-$Tag.csv"
"time,total_vram_mb,free_ram_mb,page_reads_s,proc_ws_mb,compute_apps_raw" | Out-File $csv -Encoding utf8

$args = @("-m", $Model, "-c", "$Ctx", "-n", "$N", "--temp", "0",
          "-ngl", "0", "-lzm", "on", "-f", $Prompt, "-no-cnv", "--no-warmup") + $ExtraArgs
$p = Start-Process -FilePath "$BIN\llama-completion.exe" -ArgumentList $args `
    -RedirectStandardOutput "$RES\anomaly-$Tag.log" `
    -RedirectStandardError "$RES\anomaly-$Tag.err" -PassThru -NoNewWindow

$deadline = (Get-Date).AddMinutes($MaxMinutes)
while ((Get-Date) -lt $deadline -and -not $p.HasExited) {
    $appsRaw = (nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits) -join ';'
    $totRaw = (nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits).Trim()
    $av = (Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue
    $pr = (Get-Counter '\Memory\Page Reads/sec').CounterSamples[0].CookedValue
    $ws = 0
    $gp = Get-Process -Id $p.Id -ErrorAction SilentlyContinue
    if ($gp) { $ws = $gp.WS64 / 1MB }
    $tot = 0
    [void][double]::TryParse($totRaw, [ref]$tot)
    $line = ("{0},{1},{2:N0},{3:N0},{4:N0}," -f
        (Get-Date -Format 'HH:mm:ss'), $tot, $av, $pr, $ws) + '"' + $appsRaw + '"'
    Add-Content $csv $line
    Start-Sleep -Seconds 1
}
$p.WaitForExit()
Write-Host "$Tag exit: $($p.ExitCode)"