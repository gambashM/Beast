# Resource monitor with abort thresholds (M1B Phase C/D).
# PID-BASED (owner correction 7): monitors system counters while the OWNED
# child pid is alive. Aborts (taskkill /T /F on the owned pid tree only) when
# a threshold is SUSTAINED:
#   - committed > 92% of commit limit for 10 consecutive samples, OR
#   - available physical RAM < 200 MB for 90 consecutive samples, OR
#   - VRAM used > 7800 MiB for 5 consecutive samples.
# Before any kill, the owned pid is re-verified by executable name and
# creation time (PID-reuse safe). If the owned pid exits on its own, the
# monitor stops WITHOUT recording an abort (natural exit != resource abort).
# Unrelated processes are never touched.
param(
    [Parameter(Mandatory = $true)][string]$Csv,
    [Parameter(Mandatory = $true)][int]$OwnedPid,
    [string]$ProcName = "",
    [int]$IntervalSec = 1,
    [int]$AbortAvailMB = 200,
    [int]$AbortAvailSamples = 90,
    [int]$AbortCommitPct = 92,
    [int]$AbortCommitSamples = 10,
    [int]$AbortVramMB = 7800,
    [int]$AbortVramSamples = 5,
    [int]$MaxMinutes = 30
)

"time,free_ram_mb,committed_gb,commit_limit_gb,vram_used_mb,gpu_util_pct,disk_read_mb_s,disk_write_mb_s,proc_cpu_s,proc_ws_mb,proc_private_mb,page_reads_per_s,abort_reason" |
    Out-File $Csv -Encoding ascii

# capture owned process identity at start (name + creation unix seconds)
$ownedName = ""
$ownedStart = 0
for ($i = 0; $i -lt 10; $i++) {
    $gp = Get-Process -Id $OwnedPid -ErrorAction SilentlyContinue
    if ($gp) {
        $ownedName = $gp.Name
        $ownedStart = [math]::Floor(($gp.StartTime.ToUniversalTime() - [datetime]'1970-01-01').TotalSeconds)
        break
    }
    Start-Sleep -Milliseconds 500
}
if ($ownedName -eq "") {
    # The owned pid never appeared (e.g. a very short run). This is NOT a
    # resource abort: the reason column stays EMPTY so the runner's abort
    # reader (last non-empty final column) cannot misclassify the run.
    Add-Content $Csv ("{0},,,,,,,,,,,," -f (Get-Date -Format 'HH:mm:ss'))
    exit 0
}

$deadline = (Get-Date).AddMinutes($MaxMinutes)
$missing = 0
$nAvail = 0; $nCommit = 0; $nVram = 0
while ((Get-Date) -lt $deadline) {
    $p = Get-Process -Id $OwnedPid -ErrorAction SilentlyContinue
    if (-not $p) {
        $missing++
        if ($missing -ge 3) { break }   # owned process ended naturally
        Start-Sleep -Seconds $IntervalSec
        continue
    }
    # PID-reuse guard: name + creation time must still match
    $nowStart = [math]::Floor(($p.StartTime.ToUniversalTime() - [datetime]'1970-01-01').TotalSeconds)
    if ($p.Name -ne $ownedName -or [math]::Abs($nowStart - $ownedStart) -gt 10) {
        break
    }
    $missing = 0
    $av = [double](Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue
    $comm = [double](Get-Counter '\Memory\Committed Bytes').CounterSamples[0].CookedValue / 1GB
    $lim = [double](Get-Counter '\Memory\Commit Limit').CounterSamples[0].CookedValue / 1GB
    $gpuRaw = (nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits).Trim()
    $gpu = $gpuRaw -split ','
    $d = @(Get-Counter '\PhysicalDisk(_Total)\Disk Read Bytes/sec', '\PhysicalDisk(_Total)\Disk Write Bytes/sec').CounterSamples
    $pr = [double](Get-Counter '\Memory\Page Reads/sec').CounterSamples[0].CookedValue

    $vram = 0.0; $util = 0
    [void][double]::TryParse($gpu[0].Trim(), [ref]$vram)
    [void][int]::TryParse($gpu[1].Trim(), [ref]$util)

    $commitPct = if ($lim -gt 0) { 100 * $comm / $lim } else { 0 }
    if ($av -lt $AbortAvailMB) { $nAvail++ } else { $nAvail = 0 }
    if ($commitPct -gt $AbortCommitPct) { $nCommit++ } else { $nCommit = 0 }
    if ($vram -gt $AbortVramMB) { $nVram++ } else { $nVram = 0 }

    $reason = ""
    if ($nAvail -ge $AbortAvailSamples) { $reason = "avail_ram_sustained" }
    elseif ($nCommit -ge $AbortCommitSamples) { $reason = "commit_sustained" }
    elseif ($nVram -ge $AbortVramSamples) { $reason = "vram_sustained" }

    $ws = 0; $priv = 0
    try { $ws = [math]::Round($p.WS64 / 1MB, 0); $priv = [math]::Round($p.PrivateMemorySize64 / 1MB, 0) } catch {}

    $line = (@(
        (Get-Date -Format 'HH:mm:ss'),
        [math]::Round($av, 0),
        [math]::Round($comm, 2),
        [math]::Round($lim, 1),
        [math]::Round($vram, 0),
        $util,
        [math]::Round($d[0].CookedValue / 1MB, 1),
        [math]::Round($d[1].CookedValue / 1MB, 1),
        [math]::Round($p.CPU, 1),
        $ws, $priv,
        [math]::Round($pr, 0),
        $reason
    ) -join ',')
    Add-Content $Csv $line

    if ($reason) {
        & taskkill /PID $OwnedPid /T /F 2>&1 | Out-Null
        break
    }
    Start-Sleep -Seconds $IntervalSec
}