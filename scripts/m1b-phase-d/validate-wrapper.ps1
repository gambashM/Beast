# M1B Phase D - FUNCTIONAL validation of run-distributed.ps1 (owner mandate:
# PowerShell parser validation alone is no longer sufficient).
#
# Executes the ACTUAL wrapper end-to-end with lightweight fixture executables
# (beast-check hidden selftest modes via .cmd shims). NO large model is ever
# loaded; NO inference runs; oMLX is not touched.
#
# Scenarios:
#   S1  both arms' generated configs from the REAL templates: valid JSON,
#       UTF-8 no BOM, absolute model_manifest that resolves, validator exit 0
#   S2  prompt path with spaces + Unicode + backslashes survives generation
#   S3  manifest resolution after config relocation
#   S4  successful progression: completion (informational native stderr,
#       exit 0) -> bench, for BOTH arms; monitor CSVs + owned-PIDs written;
#       state success (no false abort on fast runs)
#   S5  immediate EOS: completion exit 0 but INVALID metrics -> wrapper stops,
#       benchmark NEVER generated/run
#   S6  native nonzero exit -> wrapper stops before benchmark
#   S7  configuration rejection -> wrapper stops, nothing spawned
#   S8  resource-monitor abort (low VRAM threshold + slow fixture) ->
#       state resource-aborted, wrapper stops
#   S9  cleanup-owned: tracked PID killed, UNRELATED same-name PID survives
#
# Run:  powershell -NoProfile -ExecutionPolicy Bypass -File validate-wrapper.ps1
# Exit: 0 = all pass, N = N failures.

[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$BC = "C:\Beast\runtime\target\release\beast-check.exe"
$WRAPPER = "C:\Beast\runtime\scripts\m1b-phase-d\run-distributed.ps1"
$REALCFG = "C:\Beast\runtime\tools\beast-check\configs\phase-d"
$REALPROMPT = "C:\Beast\runtime\tools\beast-check\prompts\short-coding.txt"

$script:fail = 0
function Check {
    param([string]$Name, [bool]$Cond, [string]$Detail = "")
    if ($Cond) { Write-Host "[PASS] $Name $Detail" }
    else { Write-Host "[FAIL] $Name $Detail"; $script:fail++ }
}

# Same native-invocation pattern as the wrapper: independent stdout/stderr
# capture via Start-Process (PS 5.1 NativeCommandError-safe).
function Invoke-Native {
    param(
        [Parameter(Mandatory = $true)][string]$Exe,
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [string]$StdoutFile,
        [string]$StderrFile
    )
    if (-not $StdoutFile) { $StdoutFile = Join-Path $work "native-last.out.txt" }
    if (-not $StderrFile) { $StderrFile = Join-Path $work "native-last.err.txt" }
    $argLine = ($Arguments | ForEach-Object {
        if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
    }) -join ' '
    $p = Start-Process -FilePath $Exe -ArgumentList $argLine -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $StdoutFile -RedirectStandardError $StderrFile
    return $p.ExitCode
}

# work root with SPACES and UNICODE in the path (owner requirement)
$work = Join-Path $env:TEMP "beast wrap ünïcodé wftest"
if (Test-Path $work) { Remove-Item $work -Recurse -Force }
New-Item -ItemType Directory -Force $work | Out-Null
$promptDir = Join-Path $work "prompts dir"
New-Item -ItemType Directory -Force $promptDir | Out-Null
$workPrompt = Join-Path $promptDir "ünï coding promp.txt"
[System.IO.File]::WriteAllText($workPrompt, "fixture prompt bytes", (New-Object System.Text.UTF8Encoding($false)))

if (-not (Test-Path $BC)) { Write-Host "STOP: $BC missing (cargo build --release)"; exit 1 }

# fixture shims: .cmd wrappers that invoke beast-check selftest modes.
# (CreateProcess executes .cmd directly; verified.)
function New-Shim([string]$Dir, [string]$Name, [string]$Mode) {
    $p = Join-Path $Dir $Name
    $body = "@echo off`r`n`"$BC`" selftest $Mode %*`r`n"
    [System.IO.File]::WriteAllText($p, $body, [System.Text.Encoding]::ASCII)
    return $p
}
$shimDir = Join-Path $work "shims"
New-Item -ItemType Directory -Force $shimDir | Out-Null
$fxOk = New-Shim $shimDir "fx-ok.cmd" "phase-d-ok"
$fxEos = New-Shim $shimDir "fx-eos.cmd" "phase-d-eos"
$xFail = New-Shim $shimDir "fx-fail.cmd" "phase-d-fail"
$fxSlow = New-Shim $shimDir "fx-slow.cmd" "slow"

# fixture config template factory
function New-FixtureTemplate([string]$Path, [string]$Shim, [string]$Ncmoe, [string]$Mode) {
    $tpl = [ordered]@{
        name = "fixture-arm"
        engine = "llama-completion"
        binary = $Shim
        model_manifest = $null
        model_args = @(
            "-f", "PLACEHOLDER",
            "--rpc", "192.0.2.1:50052",
            "--device", "CUDA0,RPC0",
            "-sm", "layer", "-ts", "1,5", "-ngl", "40",
            "-ncmoe", $Ncmoe, "-lzm", "on",
            "-c", "2048", "-b", "128", "-ub", "32"
        )
        profiles = [ordered]@{ cold = [ordered]@{ repetitions = 1; settle_s = 0; pre_actions = @() } }
        timeout_s = 120
        env = [ordered]@{}
        monitor = [ordered]@{ proc = "fx"; csv = "X"; max_minutes = 5 }
        owned_pids_file = "Y"
        notes = "fixture template"
    }
    $json = $tpl | ConvertTo-Json -Depth 8
    [System.IO.File]::WriteAllText($Path, $json, (New-Object System.Text.UTF8Encoding($false)))
}

function Invoke-Wrapper([string[]]$ExtraArgs) {
    $all = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $WRAPPER,
             "-BeastCheckExe", $BC) + $ExtraArgs
    # quote args containing spaces/quotes (Start-Process joins arrays raw)
    $argLine = ($all | ForEach-Object {
        if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
    }) -join ' '
    $p = Start-Process -FilePath "powershell" -ArgumentList $argLine -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput (Join-Path $work "wrapper-last.out.txt") `
        -RedirectStandardError (Join-Path $work "wrapper-last.err.txt")
    return $p.ExitCode
}

# UTF-8-safe JSON read (PS 5.1 Get-Content -Raw decodes BOM-less UTF-8 as ANSI)
function Read-JsonUtf8([string]$Path) {
    return [System.IO.File]::ReadAllText($Path, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
}

# ---------------- S1: real templates -> generated configs ----------------
Write-Host "== S1 real-template generation =="
$s1dir = Join-Path $work "s1"
New-Item -ItemType Directory -Force $s1dir | Out-Null
$s1ok = $true
foreach ($arm in @(@("1", "arm1-all-experts-windows.json"), @("2", "arm2-mac-resident-5layers.json"))) {
    $a = $arm[0]; $f = $arm[1]
    $out = Join-Path $s1dir "config-arm$a.json"
    $rc = Invoke-Native -Exe $BC -Arguments @(
        "gen-run-config", "--template", (Join-Path $REALCFG $f), "--out", $out,
        "--prompt", $REALPROMPT, "--owned-pids", (Join-Path $s1dir "owned.json"),
        "--monitor-csv", (Join-Path $s1dir "mon.csv"), "--name-suffix", "s1-arm$a")
    if ($rc -ne 0) { $s1ok = $false; Write-Host ("  gen failed arm$a : " + (Get-Content (Join-Path $work "native-last.err.txt") -ErrorAction SilentlyContinue)); continue }
    $bytes = [System.IO.File]::ReadAllBytes($out)
    if ($bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) {
        $s1ok = $false; Write-Host "  BOM present in arm$a output"
    }
    $v = Read-JsonUtf8 $out
    if (-not [System.IO.Path]::IsPathRooted($v.model_manifest)) { $s1ok = $false; Write-Host "  manifest not absolute arm$a" }
    if (-not (Test-Path $v.model_manifest)) { $s1ok = $false; Write-Host "  manifest missing arm$a" }
    $rc = Invoke-Native -Exe $BC -Arguments @("validate-config", "--config", $out)
    if ($rc -ne 0) { $s1ok = $false; Write-Host "  validator rejected arm$a" }
}
Check "S1 both-arm generated configs valid, no BOM, manifest absolute+resolves" $s1ok

# ---------------- S2: Unicode/spaces prompt path ----------------
Write-Host "== S2 Unicode prompt path =="
$s2cfg = Join-Path $work "s2cfg"
New-Item -ItemType Directory -Force $s2cfg | Out-Null
New-FixtureTemplate (Join-Path $s2cfg "arm1-all-experts-windows.json") $fxOk "40" "phase-d-ok"
$s2out = Join-Path $work "s2-config.json"
$rc = Invoke-Native -Exe $BC -Arguments @(
    "gen-run-config", "--template", (Join-Path $s2cfg "arm1-all-experts-windows.json"),
    "--out", $s2out, "--prompt", $workPrompt,
    "--owned-pids", (Join-Path $work "s2-owned.json"),
    "--monitor-csv", (Join-Path $work "s2-mon.csv"))
$s2ok = ($rc -eq 0)
if ($s2ok) {
    $bytes = [System.IO.File]::ReadAllBytes($s2out)
    if ($bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) { $s2ok = $false; Write-Host "  BOM in S2 output" }
    $v = Read-JsonUtf8 $s2out
    $ma = $v.model_args
    $i = [Array]::IndexOf($ma, "-f")
    if ($ma[$i + 1] -ne $workPrompt) { $s2ok = $false; Write-Host ("  prompt mismatch: " + $ma[$i + 1]) }
    $rc = Invoke-Native -Exe $BC -Arguments @("validate-config", "--config", $s2out)
    if ($rc -ne 0) { $s2ok = $false; Write-Host "  validator rejected S2 config" }
} else { Write-Host ("  gen failed: " + (Get-Content (Join-Path $work "native-last.err.txt") -ErrorAction SilentlyContinue)) }
Check "S2 spaces+Unicode prompt path patched, JSON valid, no BOM" $s2ok

# ---------------- S3: relocation ----------------
Write-Host "== S3 relocation =="
$s3dir = Join-Path $work "relocated dir 2"
New-Item -ItemType Directory -Force $s3dir | Out-Null
Copy-Item (Join-Path $s1dir "config-arm1.json") (Join-Path $s3dir "config-arm1.json")
$rc = Invoke-Native -Exe $BC -Arguments @("validate-config", "--config", (Join-Path $s3dir "config-arm1.json"))
Check "S3 relocated config still validates (absolute manifest)" ($rc -eq 0)

# ---------------- S4: successful progression, both arms ----------------
Write-Host "== S4 E2E success both arms =="
$s4cfg = Join-Path $work "s4cfg"
New-Item -ItemType Directory -Force $s4cfg | Out-Null
New-FixtureTemplate (Join-Path $s4cfg "arm1-all-experts-windows.json") $fxOk "40" "phase-d-ok"
New-FixtureTemplate (Join-Path $s4cfg "arm2-mac-resident-5layers.json") $fxOk "35" "phase-d-ok"
$s4root = Join-Path $work "s4 results"
$rc = Invoke-Wrapper @("-CfgDir", $s4cfg, "-Root", $s4root, "-PromptFile", $workPrompt, "-Arm", "both")
Check "S4 wrapper exit 0" ($rc -eq 0) ("exit=$rc")
$s4ok = ($rc -eq 0)
$runDirs = Get-ChildItem $s4root -Directory -ErrorAction SilentlyContinue
if ($runDirs) {
    $rd = $runDirs[0].FullName
    foreach ($a in @("1", "2")) {
        $envPath = Join-Path $rd "env-arm$a.json"
        if (-not (Test-Path $envPath)) { $s4ok = $false; Write-Host "  missing env-arm$a.json"; continue }
        $e = Read-JsonUtf8 $envPath
        if ($e.state.process_state -ne "success") { $s4ok = $false; Write-Host ("  arm$a state=" + $e.state.process_state + " reason=" + $e.state.process_reason) }
        if (-not $e.state.metrics_valid) { $s4ok = $false; Write-Host "  arm$a metrics invalid" }
        if ($e.state.output_correctness -ne "unverified") { $s4ok = $false; Write-Host "  arm$a correctness not unverified" }
        if (-not (Test-Path (Join-Path $rd "bench-arm$a.json"))) { $s4ok = $false; Write-Host "  missing bench-arm$a.json" }
        if (-not (Test-Path (Join-Path $rd "monitor-arm$a.csv"))) { $s4ok = $false; Write-Host "  missing monitor-arm$a.csv" }
        # no false abort on a fast run
        $mon = Get-Content (Join-Path $rd "monitor-arm$a.csv") -Raw
        if ($mon -match "vram_sustained|commit_sustained|avail_ram_sustained|never-appeared") { $s4ok = $false; Write-Host "  arm$a monitor false abort/reason" }
    }
    if (-not (Test-Path (Join-Path $rd "owned-pids.json"))) { $s4ok = $false; Write-Host "  missing owned-pids.json" }
} else { $s4ok = $false; Write-Host "  no run directory created" }
Check "S4 completion success + bench progression + artifacts + no false abort" $s4ok

# ---------------- S5: immediate EOS -> benchmark prevented ----------------
Write-Host "== S5 immediate EOS fail-closed =="
$s5cfg = Join-Path $work "s5cfg"
New-Item -ItemType Directory -Force $s5cfg | Out-Null
New-FixtureTemplate (Join-Path $s5cfg "arm1-all-experts-windows.json") $fxEos "40" "phase-d-eos"
$s5root = Join-Path $work "s5results"
$rc = Invoke-Wrapper @("-CfgDir", $s5cfg, "-Root", $s5root, "-PromptFile", $workPrompt, "-Arm", "1")
$s5ok = ($rc -ne 0)
$rd5 = Get-ChildItem $s5root -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
if ($rd5) {
    if (Test-Path (Join-Path $rd5.FullName "config-bench-arm1.json")) { $s5ok = $false; Write-Host "  bench config WAS generated after EOS" }
    $e5 = Read-JsonUtf8 (Join-Path $rd5.FullName "env-arm1.json")
    if ($e5.state.metrics_valid) { $s5ok = $false; Write-Host "  EOS metrics wrongly valid" }
    if ($e5.state.output_correctness -ne "unverified") { $s5ok = $false; Write-Host "  EOS correctness not unverified" }
} else { $s5ok = $false; Write-Host "  no run dir" }
Check "S5 immediate EOS: nonzero exit, benchmark prevented, metrics invalid" $s5ok ("exit=$rc")

# ---------------- S6: native nonzero exit ----------------
Write-Host "== S6 native nonzero exit =="
$s6cfg = Join-Path $work "s6cfg"
New-Item -ItemType Directory -Force $s6cfg | Out-Null
New-FixtureTemplate (Join-Path $s6cfg "arm1-all-experts-windows.json") $xFail "40" "phase-d-fail"
$s6root = Join-Path $work "s6results"
$rc = Invoke-Wrapper @("-CfgDir", $s6cfg, "-Root", $s6root, "-PromptFile", $workPrompt, "-Arm", "1")
$s6ok = ($rc -ne 0)
$rd6 = Get-ChildItem $s6root -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
if ($rd6 -and (Test-Path (Join-Path $rd6.FullName "config-bench-arm1.json"))) { $s6ok = $false; Write-Host "  bench WAS generated after failure" }
Check "S6 native exit 2: wrapper stops before benchmark" $s6ok ("exit=$rc")

# ---------------- S7: configuration rejection ----------------
Write-Host "== S7 config rejection =="
$s7cfg = Join-Path $work "s7cfg"
New-Item -ItemType Directory -Force $s7cfg | Out-Null
[System.IO.File]::WriteAllText((Join-Path $s7cfg "arm1-all-experts-windows.json"), '{"engine": "llama-completion"}', (New-Object System.Text.UTF8Encoding($false)))
$s7root = Join-Path $work "s7results"
$rc = Invoke-Wrapper @("-CfgDir", $s7cfg, "-Root", $s7root, "-PromptFile", $workPrompt, "-Arm", "1")
$s7ok = ($rc -ne 0)
$rd7 = Get-ChildItem $s7root -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
if ($rd7 -and (Test-Path (Join-Path $rd7.FullName "env-arm1.json"))) { $s7ok = $false; Write-Host "  inference spawned despite bad config" }
Check "S7 bad template: fail-closed, nothing spawned" $s7ok ("exit=$rc")

# ---------------- S8: resource-monitor abort ----------------
Write-Host "== S8 monitor abort =="
$s8cfg = Join-Path $work "s8cfg"
New-Item -ItemType Directory -Force $s8cfg | Out-Null
New-FixtureTemplate (Join-Path $s8cfg "arm1-all-experts-windows.json") $fxSlow "40" "slow"
# lower the VRAM threshold so the monitor aborts deterministically (fixture
# sleeps 30 s; current VRAM usage is far above 1 MiB)
$tplPath = Join-Path $s8cfg "arm1-all-experts-windows.json"
$t8 = Read-JsonUtf8 $tplPath
$t8.monitor | Add-Member -NotePropertyName abort_vram_mb -NotePropertyValue 1 -Force
$t8.monitor | Add-Member -NotePropertyName abort_vram_samples -NotePropertyValue 2 -Force
$t8.timeout_s = 120
[System.IO.File]::WriteAllText($tplPath, ($t8 | ConvertTo-Json -Depth 8), (New-Object System.Text.UTF8Encoding($false)))
$s8root = Join-Path $work "s8results"
$t0 = Get-Date
$rc = Invoke-Wrapper @("-CfgDir", $s8cfg, "-Root", $s8root, "-PromptFile", $workPrompt, "-Arm", "1")
$elapsed = ((Get-Date) - $t0).TotalSeconds
$s8ok = ($rc -ne 0) -and ($elapsed -lt 60)
$rd8 = Get-ChildItem $s8root -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
if ($rd8) {
    $e8 = Read-JsonUtf8 (Join-Path $rd8.FullName "env-arm1.json")
    if ($e8.state.process_state -ne "resource-aborted") { $s8ok = $false; Write-Host ("  state=" + $e8.state.process_state) }
} else { $s8ok = $false; Write-Host "  no run dir" }
Check "S8 monitor aborts slow fixture; state resource-aborted; wrapper stops" $s8ok ("exit=$rc elapsed=$([math]::Round($elapsed))s")

# ---------------- S9: cleanup-owned (same-name unrelated survives) ----------------
Write-Host "== S9 cleanup-owned =="
$tracked = Start-Process -FilePath "powershell" -ArgumentList "-NoProfile", "-Command", "Start-Sleep 120" -NoNewWindow -PassThru
$unrelated = Start-Process -FilePath "powershell" -ArgumentList "-NoProfile", "-Command", "Start-Sleep 120" -NoNewWindow -PassThru
Start-Sleep -Seconds 2
$s9root = Join-Path $work "s9results"
New-Item -ItemType Directory -Force $s9root | Out-Null
$ownedDir = Join-Path $s9root "x"
New-Item -ItemType Directory -Force $ownedDir | Out-Null
$ownedFile = Join-Path $ownedDir "owned-pids.json"
$entry = @"
[{"id": $($tracked.Id), "name": "powershell", "role": "fixture", "started_unix": $([DateTimeOffset]::UtcNow.ToUnixTimeSeconds()), "run": "s9"}]
"@
[System.IO.File]::WriteAllText($ownedFile, $entry, (New-Object System.Text.UTF8Encoding($false)))
$rc = Invoke-Wrapper @("-Root", $s9root, "-Cleanup")
Start-Sleep -Seconds 2
$trackedGone = -not (Get-Process -Id $tracked.Id -ErrorAction SilentlyContinue)
$unrelatedAlive = [bool](Get-Process -Id $unrelated.Id -ErrorAction SilentlyContinue)
Check "S9 cleanup kills tracked, spares same-name unrelated" (($rc -eq 0) -and $trackedGone -and $unrelatedAlive) ("exit=$rc trackedGone=$trackedGone unrelatedAlive=$unrelatedAlive")
if ($unrelatedAlive) { Stop-Process -Id $unrelated.Id -Force -ErrorAction SilentlyContinue }

# ---------------- summary ----------------
Write-Host ""
if ($script:fail -eq 0) {
    Write-Host "ALL SCENARIOS PASS ($work)"
    exit 0
} else {
    Write-Host "FAILURES: $($script:fail)"
    exit $script:fail
}