# M4 placement sweep harness - contiguous stage arms vs stock -ncmoe baselines.
#
# Automates the M4-PLAN.md inc-2 sweep:
#   baseline40 / baseline35 : stock `-ngl 40 -ncmoe {40|35} -ts 1,5`
#   stage<N>                : `beast-check plan --gguf <ModelDir> --stage-layers N`
#                             -> exact first-match-wins `-ot` flags (zero engine
#                             code), contiguous top-N full layers on Mac RPC0
#
# Per arm: runs llama-completion against the Mac ggml-rpc-server with
# LLAMA_BEAST_TELEMETRY=<out>\tel-<arm>.jsonl, measures wall time, parses
# PP/TG, then runs `beast-check anatomy` (per-token splits / transitions /
# RPC0<->CPU bounces / transfers / RTT) with `--compare` against baseline40,
# and accumulates a summary table written to
# docs/milestones/M4-SWEEP-RESULTS.md.
#
# Server model (architect 2026-12-18): the sweep uses the STOCK RPC `-c` hash
# cache; M3 LOAD_TENSOR activates automatically once the Mac's --model-dir has
# the shards (not copied yet). The ggml-rpc-server runs ON THE MAC - this
# harness never spawns remote processes; it probes the endpoint and prints the
# exact server command to start beforehand.
#
# -DryRun: validates binaries/prompt/shards, generates every stage arm's plan
# (real header-only GGUF scan) and prints the EXACT server/client/anatomy
# commands. Launches no inference, starts no processes, writes no results.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File run-placement-sweep.ps1 -DryRun
#   powershell ... -Arms baseline40,baseline35,stage5,stage8 -Tokens 32

[CmdletBinding()]
param(
    [string]$BeastEngine = "C:\Beast\beast-engine",
    [string]$BeastCheckExe,
    [string]$ModelDir = "C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS",
    [string]$PromptFile = "C:\Beast\runtime\tools\beast-check\prompts\medium-coding.txt",
    [string]$MacHost = "192.168.50.193",
    [int]$MacPort = 50052,
    [string[]]$Arms = @("baseline40", "baseline35", "stage5", "stage8"),
    [double]$RpcMib = 36000,   # oMLX-stopped window (live-verified 2026-12-18); use 24000 if oMLX is resident
    [double]$CudaMib = 4000,
    [string]$PinCpuLayers = "1,14",
    [int]$ExpectShards = 6,
    [int]$Tokens = 32,
    [int]$CtxSize = 2048,
    [string]$OutDir,
    [switch]$DryRun,
    [switch]$AllowPartialShards
)

$ErrorActionPreference = "Stop"

# powershell -File ... -Arms a,b,c arrives as ONE string (not an array);
# normalize so -File and native array syntax behave identically.
$Arms = @($Arms | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

$fail = 0
function Check {
    param([string]$Name, [bool]$Cond, [string]$Detail = "")
    if ($Cond) { Write-Host "[PASS] $Name $Detail" }
    else { Write-Host "[FAIL] $Name $Detail"; $script:fail++ }
}

# --- binaries + inputs ---
$completion = Join-Path $BeastEngine "build-beast-msvc\bin\Release\llama-completion.exe"
if (-not $BeastCheckExe) {
    $BeastCheckExe = @(
        "C:\Beast\runtime\target\release\beast-check.exe",
        "C:\Beast\runtime\target\debug\beast-check.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not (Test-Path $completion)) { Write-Host "STOP: llama-completion missing: $completion"; exit 1 }
if (-not $BeastCheckExe)       { Write-Host "STOP: beast-check missing (cargo build -p beast-check)"; exit 1 }
if (-not (Test-Path $PromptFile)) { Write-Host "STOP: prompt file missing: $PromptFile"; exit 1 }
if (-not (Test-Path $ModelDir))   { Write-Host "STOP: model dir missing: $ModelDir"; exit 1 }

$shards = @(Get-ChildItem $ModelDir -Filter *.gguf | Sort-Object Name)
Check "model shards present" ($shards.Count -gt 0) ("count=" + $shards.Count)
if ($shards.Count -lt $ExpectShards -and -not $AllowPartialShards) {
    Write-Host "STOP: expected $ExpectShards shards, found $($shards.Count). Pass -AllowPartialShards to override (plans will be WRONG on partial shard sets)."
    exit 1
}
if ($shards.Count -lt $ExpectShards) {
    Write-Host "[WARN] partial shard set ($($shards.Count)/$ExpectShards) - per-layer sizes undercounted; stage budgets unreliable"
}
$firstShard = $shards[0].FullName

if (-not $OutDir) { $OutDir = Join-Path $env:TEMP ("beast-m4-sweep-" + (Get-Date -Format "yyyyMMdd-HHmmss")) }
New-Item -ItemType Directory -Force $OutDir | Out-Null

$endpoint = "${MacHost}:${MacPort}"
$serverCmd = "ggml-rpc-server --host 0.0.0.0 --port $MacPort --device MTL0 -c"
$serverCmdModelDir = "$serverCmd --model-dir <shards-on-mac>   # once copied: M3 LOAD_TENSOR activates automatically"

Write-Host ""
Write-Host "=== Mac server (started BY THE OWNER on the Mac; harness never spawns remote processes) ==="
Write-Host "  $serverCmd"
Write-Host "  $serverCmdModelDir"

# reachability probe (informational in DryRun; hard gate for live runs)
$reachable = $false
try {
    $c = New-Object System.Net.Sockets.TcpClient
    $iar = $c.BeginConnect($MacHost, $MacPort, $null, $null)
    $reachable = $iar.AsyncWaitHandle.WaitOne(2000)
    $c.Close()
} catch { $reachable = $false }
if ($DryRun) {
    Write-Host "[INFO] endpoint ${endpoint} reachable: $reachable (DryRun - informational only)"
} else {
    Check "Mac RPC endpoint reachable" $reachable $endpoint
    if (-not $reachable) { Write-Host "STOP: start the server on the Mac first (command above)"; exit 1 }
}

# --- common client args (Phase-D base config; placement args are per-arm) ---
$commonArgs = @(
    "-m", $firstShard,
    "--rpc", $endpoint,
    "-lzm", "on",
    "--load-mode", "mmap",
    "-c", "$CtxSize",
    "-b", "128",
    "-ub", "32",
    "-t", "8",
    "-n", "$Tokens",
    "--temp", "0",
    "-no-cnv",
    "--no-warmup",
    "-f", $PromptFile
)

# --- build the per-arm placement args (stage arms via the real planner) ---
$armArgs = @{}
$armInfo = @{}
foreach ($arm in $Arms) {
    if ($arm -match '^baseline(\d+)$') {
        $n = [int]$Matches[1]
        $armArgs[$arm] = @("-ngl", "40", "-ncmoe", "$n", "--device", "CUDA0,RPC0", "-sm", "layer", "-ts", "1,5")
        $armInfo[$arm] = "stock -ngl 40 -ncmoe $n -ts 1,5"
    }
    elseif ($arm -match '^stage(\d+)$') {
        $n = [int]$Matches[1]
        $planJson = Join-Path $OutDir "plan-$arm.json"
        $planArgs = @(
            "plan",
            "--gguf", $ModelDir,
            "--rpc-mib", "$RpcMib",
            "--stage-layers", "$n",
            "--cuda-mib", "$CudaMib",
            "--pin-cpu-layers", $PinCpuLayers,
            "--rpc-endpoint", $endpoint,
            "--out", $planJson
        )
        Write-Host ""
        Write-Host "--- planning arm '$arm': $BeastCheckExe $($planArgs -join ' ')"
        & $BeastCheckExe @planArgs *> (Join-Path $OutDir "plan-$arm.out.txt")
        Check "plan '$arm' exit 0" ($LASTEXITCODE -eq 0)
        if ($LASTEXITCODE -ne 0) { continue }
        $p = Get-Content $planJson -Raw | ConvertFrom-Json
        # LIVE-VERIFIED recipe (2026-12-18 sweep): pure 2-stage boundary via
        # -ngl/-ts. The -ot route to an RPC0 stage is INVALIDATED (RPC0
        # unregistered at -ot parse time; -ot never moves layer_dev/KV) - the
        # planner emits ot_flags for information only (ot_live_status).
        $r = $p.stage_boundary_recipe
        if (-not $r -or -not $r.ngl) {
            Check "plan '$arm' stage_boundary_recipe present" $false
            continue
        }
        $armArgs[$arm] = @("-ngl", "$($r.ngl)", "--device", "$($r.device)", "-sm", "layer", "-ts", "$($r.ts)")
        $armInfo[$arm] = "2-stage boundary: $($r.flags) (stage $($p.stage.range), $($p.stage.total_mib) MiB; zero -ot, zero -ncmoe); baseline estimate: $($p.estimate.baseline_recipe) -> bounces $($p.estimate.baseline.rpc_cpu_bounces_per_tok)/tok directed, planned $($p.estimate.planned.rpc_cpu_bounces_per_tok)/tok"
        Write-Host "    stage=$($p.stage.range)  ngl=$($r.ngl)  flags: $($r.flags)"
        Write-Host "    estimate: baseline bounces/tok=$($p.estimate.baseline.rpc_cpu_bounces_per_tok) planned bounces/tok=$($p.estimate.planned.rpc_cpu_bounces_per_tok) (directed)"
    }
    else {
        Write-Host "[FAIL] unknown arm '$arm' (expected baseline<N> or stage<N>)"
        $script:fail++
    }
}

# --- DryRun: print the exact commands, launch nothing else ---
if ($DryRun) {
    Write-Host ""
    Write-Host "=== DRY RUN - generated commands (nothing launched) ==="
    foreach ($arm in $Arms) {
        if (-not $armArgs.ContainsKey($arm)) { continue }
        $tel = Join-Path $OutDir ("tel-$arm.jsonl")
        $client = @($armArgs[$arm]) + $commonArgs
        $clientLine = ($client | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }) -join " "
        $cmpNote = if ($arm -ne "baseline40") { " --compare `"$($OutDir)\tel-baseline40.jsonl`"" } else { "" }
        Write-Host ""
        Write-Host "[$arm] $($armInfo[$arm])"
        Write-Host "  env LLAMA_BEAST_TELEMETRY=$tel"
        Write-Host "  llama-completion $clientLine"
        Write-Host "  beast-check anatomy --sched `"$tel.sched.jsonl`" --rpc `"$tel.rpc.jsonl`" --tokens $Tokens --wall-s <measured>$cmpNote"
    }
    Write-Host ""
    Write-Host "DRY RUN OK (arms=$($Arms.Count), out=$OutDir)"
    exit $fail
}

# --- live sweep (deferred: owner executes after review; Mac oMLX-stopped window) ---
$rows = @()
$baselinePrefix = Join-Path $OutDir "tel-baseline40.jsonl"
foreach ($arm in $Arms) {
    if (-not $armArgs.ContainsKey($arm)) { continue }
    Write-Host ""
    Write-Host "=== arm '$arm' ==="
    $tel = Join-Path $OutDir ("tel-$arm.jsonl")
    $cOut = Join-Path $OutDir ("client-$arm.out.txt")
    $cErr = Join-Path $OutDir ("client-$arm.err.txt")
    $env:LLAMA_BEAST_TELEMETRY = $tel
    $client = @($armArgs[$arm]) + $commonArgs
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $cp = Start-Process -FilePath $completion -ArgumentList $client -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $cOut -RedirectStandardError $cErr
    $sw.Stop()
    $wall = [math]::Round($sw.Elapsed.TotalSeconds, 2)
    # common_perf_print timings land on STDERR (llama log system), format:
    #   ... I common_perf_print: prompt eval time = NNN.NN ms /   491 tokens (  599.21 ms per token,     1.67 tokens per second)
    #   ... I common_perf_print:        eval time = NNN.NN ms /    31 runs   (  892.57 ms per token,     1.12 tokens per second)
    # (decode counts "runs", not "tokens" - parse the rate, not the count.)
    $text = (Get-Content $cErr -Raw -ErrorAction SilentlyContinue) + "`n" + (Get-Content $cOut -Raw -ErrorAction SilentlyContinue)
    $pp = $null; $tg = $null
    foreach ($line in ($text -split "`n")) {
        if ($line -match 'prompt eval time') {
            if ($line -match '([\d.]+) tokens per second') { $pp = [double]$Matches[1] }
        } elseif ($line -match 'eval time') {
            if ($line -match '([\d.]+) tokens per second') { $tg = [double]$Matches[1] }
        }
    }
    Check "arm '$arm' client exit 0" ($cp.ExitCode -eq 0) ("exit=" + $cp.ExitCode + " wall=${wall}s")

    # anatomy (+ compare vs baseline40 when this is not the baseline itself)
    $anaJson = Join-Path $OutDir ("anatomy-$arm.json")
    $anaArgs = @("anatomy", "--sched", "$tel.sched.jsonl", "--rpc", "$tel.rpc.jsonl",
                 "--tokens", "$Tokens", "--wall-s", "$wall", "--out", $anaJson)
    if ($arm -ne "baseline40" -and (Test-Path "$baselinePrefix.rpc.jsonl")) {
        $anaArgs += @("--compare", $baselinePrefix)
    }
    & $BeastCheckExe @anaArgs
    $anaRc = $LASTEXITCODE
    Check "arm '$arm' anatomy exit 0" ($anaRc -eq 0)
    $row = $null
    if (Test-Path $anaJson) {
        $a = Get-Content $anaJson -Raw | ConvertFrom-Json
        # --compare writes a {anatomy, compare} ENVELOPE to --out; bare runs
        # write the anatomy object directly. Unwrap so rows populate either way.
        if ($null -ne $a.anatomy) { $a = $a.anatomy }
        $row = [pscustomobject]@{
            arm = $arm; wall_s = $wall; pp = $pp; tg = $tg
            splits = $a.splits_per_tok
            transitions = $a.transitions_per_tok
            bounces = $a.rpc_cpu_bounces_per_tok
            get = $a.rpc_transfers_per_tok.GET_TENSOR
            set = $a.rpc_transfers_per_tok.SET_TENSOR
            graph = $a.rpc_transfers_per_tok.GRAPH_COMPUTE
            recompute = $a.rpc_transfers_per_tok.GRAPH_RECOMPUTE
            load = $a.rpc_transfers_per_tok.LOAD_TENSOR
            rtt_ms = $a.rpc_rtt_ms_per_tok
            rtt_pct = $a.rpc_rtt_pct_of_wall
        }
        $rows += $row
    }
}
$env:LLAMA_BEAST_TELEMETRY = $null

# --- summary table -> M4-SWEEP-RESULTS.md ---
function Fmt($v) { if ($null -eq $v) { "-" } else { "{0:N2}" -f $v } }
$md = @()
$md += "# M4 Sweep Results - placement arms (generated by scripts/m4/run-placement-sweep.ps1)"
$md += ""
$md += "- date: $(Get-Date -Format 'yyyy-MM-dd HH:mm')  tokens/arm: $Tokens  ctx: $CtxSize"
$md += "- model: $ModelDir ($($shards.Count) shards)"
$md += "- budgets: rpc ${RpcMib} MiB, cuda ${CudaMib} MiB, pins: $PinCpuLayers"
$md += "- Mac server: ``$serverCmd``"
$md += "- anatomy normalization: --tokens $Tokens (decode steps), --wall-s measured per arm"
$md += ""
$md += "| arm | wall s | PP tok/s | TG tok/s | splits/tok | transitions/tok | RPC<->CPU bounces/tok | GET/tok | SET/tok | GRAPH/tok | RECOMP/tok | LOAD/tok | RTT ms/tok | RTT % |"
$md += "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
foreach ($r in $rows) {
    $md += "| $($r.arm) | $(Fmt $r.wall_s) | $(Fmt $r.pp) | $(Fmt $r.tg) | $(Fmt $r.splits) | $(Fmt $r.transitions) | $(Fmt $r.bounces) | $(Fmt $r.get) | $(Fmt $r.set) | $(Fmt $r.graph) | $(Fmt $r.recompute) | $(Fmt $r.load) | $(Fmt $r.rtt_ms) | $(Fmt $r.rtt_pct) |"
}
$md += ""
$md += "## Arm details"
$md += ""
foreach ($arm in $Arms) { if ($armInfo.ContainsKey($arm)) { $md += "- **$arm**: $($armInfo[$arm])" } }
$md += ""
$md += "Captures + per-arm anatomy JSON: $OutDir"
$mdPath = "C:\Beast\runtime\docs\milestones\M4-SWEEP-RESULTS.md"
Set-Content -Path $mdPath -Value ($md -join "`n") -Encoding UTF8
Write-Host ""
Write-Host "wrote $mdPath"

Write-Host ""
if ($fail -eq 0) { Write-Host "M4 SWEEP: ALL PASS"; exit 0 }
else { Write-Host "M4 SWEEP: FAILURES=$fail"; exit $fail }