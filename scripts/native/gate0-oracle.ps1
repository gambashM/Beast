# Gate 0 golden-oracle capture for beast-native (N0 -> N1 parity baseline).
#
# Runs the FROZEN oracle (beast-m5 @ 9083e4348, build-m5) to capture, on a fixed
# short prompt + fixed random-token batch:
#   Run A  llama-bench  + LLAMA_BEAST_DIAG + LLAMA_BEAST_TELEMETRY
#          -> artifacts\gate0\diag-bench.json      (input token ids, first-token
#             top-20 logits, EOS rank/score, NaN/Inf; llama-bench.cpp:2186-2200)
#          -> artifacts\gate0\telemetry-bench.jsonl(+ .expert.jsonl)
#   Run B  llama-completion 32-token greedy (--temp 0 --seed <s> --ignore-eos)
#          -> artifacts\gate0\golden-completion.txt (+ stderr timing)
#          -> artifacts\gate0\telemetry-gen.jsonl(+ .expert.jsonl)
#   Run C  gate0-analyze.py engram  on the CAPTURED diag tokens
#          -> artifacts\gate0\engram-access.json   (exact per-token Engram rows/
#             offsets/pages + paging floor; hash port of deepseek41.cpp:242-280)
#   Run D  gate0-analyze.py io-summary on both expert telemetry files
#          -> artifacts\gate0\io-summary-{bench,gen}.json (prefill/decode
#             read_bytes/page_faults - the empirical paging-floor cross-check)
#
# Single Windows node, CPU-only (-ngl 0): NO RPC, NO Mac, oMLX not involved.
# Determinism notes (DEEPSEEK41-SPEC.md §9): llama-bench diag feeds RANDOM
# tokens (std::rand, unseeded) but RECORDS them in the diag JSON, so N1 replay
# is deterministic; the diag `greedy` array is always empty (no caller in
# beast-m5) - the greedy golden is Run B's text.
#
# -DryRun: validates binaries/shards/prompt/tools, runs ONLY the header scan +
#   the SYNTHETIC engram geometry check (labelled synthetic), prints the exact
#   commands + env. Launches no inference.
# Live run: requires -OwnerApproved (fail-closed, exit 2). Est. 12-20 min
#   (model loads twice, ~72-90 s each; 2048-token prefill ~7 min at ~5 tok/s).
# -SkipExistingGolden: skip Run B (+ its io-summary) when golden-completion.txt
#   AND io-summary-gen.json already exist and are non-empty (re-capture Run A
#   only). Default OFF; if the artifacts are missing/invalid Run B runs anyway.
#
# Live-verified fixes (Gate-0 owner run 2026-12-20):
#   1. Invoke-Run caches $proc.Handle before WaitForExit (PS 5.1 ExitCode-$null;
#      M1B Invoke-Native lineage) - Run B had completed but reported exit=$null.
#   2. llama-bench uses "-dev none", NOT "-dev CPU": common/arg.cpp:1159 rejects
#      TYPE_CPU devices ("invalid device: CPU"); "none" = nullptr device list and
#      skips ggml_backend_load_all() (arg.cpp:1153-1155) -> zero CUDA init.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File gate0-oracle.ps1 -DryRun
#   powershell ... -File gate0-oracle.ps1 -OwnerApproved
#   powershell ... -File gate0-oracle.ps1 -OwnerApproved -SkipExistingGolden

[CmdletBinding()]
param(
    [string]$BeastEngine = "C:\Beast\beast-engine",
    [string]$BuildDir = "build-m5",
    [string]$ModelDir = "C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS",
    [string]$PromptFile,
    [string]$AnalyzePy,
    [string]$ScanPy,
    [string]$TensorsJson,
    [string]$OutDir = "C:\Beast\runtime\artifacts\native\gate0",
    [int]$PromptTokens = 2048,
    [int]$GenTokens = 32,
    [int]$Ngl = 0,
    [int]$Threads = 8,
    [int]$CtxSize = 2048,
    [int]$Seed = 42,
    [int]$BatchSize = 128,
    [int]$UbatchSize = 32,
    [int]$ExpectShards = 6,
    [int]$TimeoutSec = 5400,
    [switch]$DryRun,
    [switch]$OwnerApproved,
    [switch]$SkipBench,
    [switch]$SkipGolden,
    [switch]$SkipExistingGolden
)

$ErrorActionPreference = "Stop"
$fail = 0
function Check {
    param([string]$Name, [bool]$Cond, [string]$Detail = "")
    if ($Cond) { Write-Host "[PASS] $Name $Detail" }
    else { Write-Host "[FAIL] $Name $Detail"; $script:fail++ }
}

# --- paths (defaults resolved relative to this script / repo) ---
$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
if (-not $PromptFile)   { $PromptFile   = Join-Path $PSScriptRoot "gate0-prompt.txt" }
if (-not $AnalyzePy)    { $AnalyzePy    = Join-Path $PSScriptRoot "gate0-analyze.py" }
if (-not $ScanPy)       { $ScanPy       = Join-Path $PSScriptRoot "gate0-header-scan.py" }
if (-not $TensorsJson)  { $TensorsJson  = Join-Path $repoRoot "docs\native\deepseek41-tensors.json" }

$benchExe = Join-Path $BeastEngine (Join-Path $BuildDir "bin\Release\llama-bench.exe")
$compExe  = Join-Path $BeastEngine (Join-Path $BuildDir "bin\Release\llama-completion.exe")
$ggufPy   = "C:\Beast\llama.cpp\gguf-py"

Write-Host "=== Gate 0 oracle capture (beast-m5 frozen oracle; CPU-only single node) ==="
Write-Host "out: $OutDir"

# --- safety gate (fail closed; beast-check --owner-approved precedent) ---
if (-not $DryRun -and -not $OwnerApproved) {
    Write-Host "STOP: live run requires -OwnerApproved (this script launches inference on ~126 GiB of NVMe reads + ~10 GB RAM)."
    Write-Host "      Re-run with -DryRun to validate without launching."
    exit 2
}

# --- binaries + inputs ---
Check "llama-bench.exe present"   (Test-Path $benchExe) $benchExe
Check "llama-completion.exe present" (Test-Path $compExe) $compExe
Check "golden prompt present"     (Test-Path $PromptFile) $PromptFile
Check "analyze tool present"      (Test-Path $AnalyzePy)
Check "header-scan tool present"  (Test-Path $ScanPy)
Check "gguf-py (pinned) present"  (Test-Path (Join-Path $ggufPy "gguf\gguf_reader.py")) $ggufPy
$python = Get-Command python -ErrorAction SilentlyContinue
Check "python on PATH" ($null -ne $python)
if ($fail -gt 0) { Write-Host "STOP: missing prerequisites"; exit 1 }

$shards = @(Get-ChildItem $ModelDir -Filter "*-of-*.gguf" | Sort-Object Name)
Check "model shards present" ($shards.Count -ge $ExpectShards) ("count=" + $shards.Count + "/" + $ExpectShards)
if ($shards.Count -lt $ExpectShards) { Write-Host "STOP: incomplete shard set"; exit 1 }
$firstShard = $shards[0].FullName

# python + gguf-py import smoke (header-only tooling)
& python -c "import sys; sys.path.insert(0, r'$ggufPy'); from gguf.gguf_reader import GGUFReader; print('gguf-py import OK')" *> $null
Check "python gguf-py import" ($LASTEXITCODE -eq 0)

# --- header-scan artifact (regenerate if missing; header-only, few MB) ---
if (-not (Test-Path $TensorsJson)) {
    Write-Host "[INFO] $TensorsJson missing - running header-only scan (never reads tensor data)"
    & python $ScanPy $ModelDir --out $TensorsJson
    Check "header scan exit 0" ($LASTEXITCODE -eq 0)
    if ($fail -gt 0) { exit 1 }
} else {
    Check "tensor scan artifact present" $true $TensorsJson
}

New-Item -ItemType Directory -Force $OutDir | Out-Null

# --- exact commands (house quoting style) ---
function Quote-Args([string[]]$a) {
    return (($a | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }) -join " ")
}

$diagPath    = Join-Path $OutDir "diag-bench.json"
$telBench    = Join-Path $OutDir "telemetry-bench.jsonl"
$telGen      = Join-Path $OutDir "telemetry-gen.jsonl"
$goldenTxt   = Join-Path $OutDir "golden-completion.txt"
$goldenErr   = Join-Path $OutDir "golden-completion.stderr.txt"
$engramJson  = Join-Path $OutDir "engram-access.json"
$ioBenchJson = Join-Path $OutDir "io-summary-bench.json"
$ioGenJson   = Join-Path $OutDir "io-summary-gen.json"
$geomJson    = Join-Path $OutDir "engram-geometry-synthetic.json"

$benchArgs = @(
    "-m", $firstShard,
    "-dev", "none",      # live-verified 2026-12-20: "CPU" is INVALID here (common/arg.cpp:1159
                         # rejects TYPE_CPU devices); "none" = nullptr device list AND skips
                         # ggml_backend_load_all() (arg.cpp:1153-1155) -> no CUDA init at all.
    "-ngl", "$Ngl",
    "-p", "$PromptTokens",
    "-n", "$GenTokens",
    "-b", "$PromptTokens",
    "-ub", "$PromptTokens",
    "-r", "1",
    "-t", "$Threads",
    "--no-warmup"
)
$compArgs = @(
    "-m", $firstShard,
    "-ngl", "$Ngl",
    "-lzm", "on",
    "--load-mode", "mmap",
    "-c", "$CtxSize",
    "-b", "$BatchSize",
    "-ub", "$UbatchSize",
    "-t", "$Threads",
    "-n", "$GenTokens",
    "--temp", "0",
    "--seed", "$Seed",
    "-no-cnv",
    "--no-warmup",
    "--ignore-eos",
    "-f", $PromptFile
)
$engramArgs = @("engram", "--model-dir", $ModelDir, "--tensors-json", $TensorsJson, "--out", $engramJson)
$ioArgsB = @("io-summary", "--expert", ($telBench + ".expert.jsonl"), "--out", $ioBenchJson)
$ioArgsG = @("io-summary", "--expert", ($telGen + ".expert.jsonl"), "--out", $ioGenJson)

$engramEnv = @{
    "LLAMA_BEAST_TELEMETRY" = $telBench
    "LLAMA_BEAST_DIAG"      = $diagPath
    "BEAST_EXPERT_TRACE_READBACK" = "0"   # pin: never inject cb_eval (would disable cache paths + slow runs)
    "LLAMA_DSV41_SPARSE"    = "1"         # pin the sparse path (default) for reproducibility
}
$compEnv = @{
    "LLAMA_BEAST_TELEMETRY" = $telGen
    "BEAST_EXPERT_TRACE_READBACK" = "0"
    "LLAMA_DSV41_SPARSE"    = "1"
}

# --- SYNTHETIC engram geometry check (always; validates the analysis tool end-to-end
#     without inference; output is labelled synthetic and is NOT a measurement) ---
Write-Host ""
Write-Host "--- engram geometry check (SYNTHETIC 64 tokens, seed 0 - tool validation only) ---"
& python $AnalyzePy engram --model-dir $ModelDir --tensors-json $TensorsJson --synthetic 64 --seed 0 --out $geomJson
Check "engram geometry check exit 0" ($LASTEXITCODE -eq 0)
if (Test-Path $geomJson) {
    $g = Get-Content $geomJson -Raw | ConvertFrom-Json
    Write-Host ("       rows/token={0}  B/row={1}  table={2:N2} GiB  pages(4K)={3:N0}" -f `
        $g.geometry.rows_per_token_total, $g.table.bytes_per_row, ($g.table.nbytes / 1GB), $g.geometry.table_pages_4k)
}

# --- DryRun: print everything, launch no inference ---
if ($DryRun) {
    Write-Host ""
    Write-Host "=== DRY RUN - exact commands (nothing launched) ==="
    Write-Host ""
    Write-Host "Run A (diag + bench telemetry):"
    foreach ($k in $engramEnv.Keys) { Write-Host ("  set {0}={1}" -f $k, $engramEnv[$k]) }
    Write-Host ("  {0} {1}" -f $benchExe, (Quote-Args $benchArgs))
    Write-Host ("  stdout -> {0}   stderr -> {1}" -f (Join-Path $OutDir "bench-stdout.txt"), (Join-Path $OutDir "bench-stderr.txt"))
    Write-Host ""
    Write-Host "Run B (golden 32-token greedy):"
    foreach ($k in $compEnv.Keys) { Write-Host ("  set {0}={1}" -f $k, $compEnv[$k]) }
    Write-Host ("  {0} {1}" -f $compExe, (Quote-Args $compArgs))
    Write-Host ("  stdout -> {0}   stderr -> {1}" -f $goldenTxt, $goldenErr)
    if ($SkipExistingGolden) {
        Write-Host ("  [NOTE] -SkipExistingGolden: Run B will be SKIPPED if {0} (non-empty) and {1} exist" -f $goldenTxt, $ioGenJson)
    }
    Write-Host ""
    Write-Host "Run C (engram access on captured diag tokens):"
    Write-Host ("  python {0} {1} --diag {2}" -f $AnalyzePy, (Quote-Args $engramArgs), $diagPath)
    Write-Host ""
    Write-Host "Run D (IO phase summaries):"
    Write-Host ("  python {0} {1}" -f $AnalyzePy, (Quote-Args $ioArgsB))
    Write-Host ("  python {0} {1}" -f $AnalyzePy, (Quote-Args $ioArgsG))
    Write-Host ""
    Write-Host "Prereq reminder: run in a CLEAN shell (no LLAMA_ARG_* / LLAMA_BEAST_* inherited)."
    Write-Host "Est. wall time: 12-20 min (two ~72-90 s loads; 2048-token prefill ~7 min at ~5 tok/s)."
    Write-Host "Mac / oMLX / RPC: NOT involved (single Windows node, -ngl 0)."
    Write-Host ""
    if ($fail -eq 0) { Write-Host "DRYRUN-OK: all validations passed"; exit 0 }
    else { Write-Host "DRYRUN-FAIL: $fail check(s) failed"; exit 1 }
}

# --- live run ---
if (-not $OwnerApproved) { exit 2 }  # unreachable (gated above); belt-and-braces

# record provenance (BENCHMARKS.md §1 discipline)
$revEngine = (git -C $BeastEngine rev-parse --short HEAD) 2>$null
$revRuntime = (git -C $repoRoot rev-parse --short HEAD) 2>$null
$startedUtc = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")

function Invoke-Run {
    param([string]$Exe, [string[]]$ArgList, [string]$StdoutFile, [string]$StderrFile, [hashtable]$EnvVars)
    $saved = @{}
    foreach ($k in $EnvVars.Keys) {
        $saved[$k] = [Environment]::GetEnvironmentVariable($k)
        Set-Item -Path ("Env:" + $k) -Value $EnvVars[$k]
    }
    try {
        $argLine = Quote-Args $ArgList
        Write-Host ""
        Write-Host "RUN: $Exe"
        Write-Host "  $argLine"
        $p = Start-Process -FilePath $Exe -ArgumentList $argLine -NoNewWindow -PassThru `
            -RedirectStandardOutput $StdoutFile -RedirectStandardError $StderrFile
        # PS 5.1 ExitCode-$null fix (M1B Invoke-Native lineage): cache the process
        # handle BEFORE WaitForExit so .NET keeps the exit code readable. Live
        # Gate-0 2026-12-20: Run B completed (33 prefill + 31 decode, golden text
        # written) but exit= reported $null without this.
        $handle = $p.Handle
        if (-not $p.WaitForExit($TimeoutSec * 1000)) {
            $p.Kill()
            Write-Host "  TIMEOUT after $TimeoutSec s - killed"
            return $false
        }
        $exitCode = $p.ExitCode
        Write-Host "  exit=$exitCode"
        return ($exitCode -eq 0)
    } finally {
        foreach ($k in $EnvVars.Keys) {
            if ($null -eq $saved[$k]) { Remove-Item -Path ("Env:" + $k) -ErrorAction SilentlyContinue }
            else { Set-Item -Path ("Env:" + $k) -Value $saved[$k] }
        }
    }
}

# Run A: bench + diag
if (-not $SkipBench) {
    Write-Host ""
    Write-Host "=== Run A: llama-bench (diag capture; RANDOM prompt tokens are RECORDED in the diag JSON) ==="
    $ok = Invoke-Run -Exe $benchExe -ArgList $benchArgs `
        -StdoutFile (Join-Path $OutDir "bench-stdout.txt") -StderrFile (Join-Path $OutDir "bench-stderr.txt") `
        -EnvVars $engramEnv
    Check "Run A exit 0" $ok
    Check "diag-bench.json written" (Test-Path $diagPath)
    if (Test-Path $diagPath) {
        $d = Get-Content $diagPath -Raw | ConvertFrom-Json
        Check "diag input_tokens count == $PromptTokens" ($d.input_tokens.Count -eq $PromptTokens) ("got " + $d.input_tokens.Count)
        Check "diag topk == 20" ($d.topk.Count -eq 20)
        Check "diag no NaN/Inf" ((-not $d.has_nan) -and (-not $d.has_inf))
        Write-Host ("       top5 ids: {0}" -f (($d.topk | Select-Object -First 5 | ForEach-Object { "$($_.id):$([math]::Round($_.score,3))" }) -join ", "))
        Write-Host ("       eos_rank={0} eos_score={1}" -f $d.eos_rank, $d.eos_score)
    }
}

# Run B: golden greedy completion
if ($SkipGolden) {
    Write-Host "[INFO] -SkipGolden: Run B skipped by request"
} else {
    $goldenValid = (Test-Path $goldenTxt) -and ((Get-Item $goldenTxt).Length -gt 0) -and (Test-Path $ioGenJson)
    if ($SkipExistingGolden -and $goldenValid) {
        Write-Host ""
        Write-Host "[INFO] -SkipExistingGolden: valid golden artifacts found - Run B skipped"
        Write-Host "       golden: $goldenTxt ($((Get-Item $goldenTxt).Length) bytes) | io-summary: $ioGenJson"
    } else {
        if ($SkipExistingGolden) {
            Write-Host "[WARN] -SkipExistingGolden set but golden artifacts missing/invalid - running Run B anyway"
        }
        Write-Host ""
        Write-Host "=== Run B: llama-completion golden greedy ($GenTokens tokens, --temp 0 --seed $Seed --ignore-eos) ==="
        $ok = Invoke-Run -Exe $compExe -ArgList $compArgs -StdoutFile $goldenTxt -StderrFile $goldenErr -EnvVars $compEnv
        Check "Run B exit 0" $ok
        Check "golden-completion.txt written" ((Test-Path $goldenTxt) -and ((Get-Item $goldenTxt).Length -gt 0))
    }
}

# Run C: engram access on the REAL captured tokens
if ((Test-Path $diagPath) -and -not $SkipBench) {
    Write-Host ""
    Write-Host "=== Run C: Engram access pattern on captured diag tokens ==="
    $cArgs = $engramArgs + @("--diag", $diagPath)
    & python $AnalyzePy @cArgs
    Check "Run C exit 0" ($LASTEXITCODE -eq 0)
    if (Test-Path $engramJson) {
        $e = Get-Content $engramJson -Raw | ConvertFrom-Json
        Write-Host ("       floor: {0:N2} MiB unique pages over {1} tokens ({2:N0} B/token page-granularity)" -f `
            ($e.access.floor_bytes_page_granularity / 1MB), $e.n_tokens, $e.access.floor_bytes_per_token)
    }
}

# Run D: IO phase summaries
foreach ($pair in @(@(($telBench + ".expert.jsonl"), $ioBenchJson, "bench"), @(($telGen + ".expert.jsonl"), $ioGenJson, "gen"))) {
    if (Test-Path $pair[0]) {
        Write-Host ""
        Write-Host ("=== Run D: IO summary ({0}) ===" -f $pair[2])
        & python $AnalyzePy io-summary --expert $pair[0] --out $pair[1]
        Check ("io-summary {0} exit 0" -f $pair[2]) ($LASTEXITCODE -eq 0)
    } else {
        Write-Host "[WARN] expert telemetry missing for $pair[2]: $($pair[0])"
    }
}

# --- summary artifact ---
$sumPath = Join-Path $OutDir "gate0-summary.md"
$lines = @()
$lines += "# Gate 0 oracle capture summary"
$lines += ""
$lines += ("- started (UTC): {0}" -f $startedUtc)
$lines += ("- beast-engine HEAD: {0} (branch beast-m5; FROZEN oracle)" -f $revEngine)
$lines += ("- runtime HEAD: {0}" -f $revRuntime)
$lines += ("- model: {0}" -f $ModelDir)
$lines += ("- prompt: {0}" -f $PromptFile)
$lines += ("- placement: single Windows node, -ngl {0} (bench: -dev none = zero CUDA init; completion: CPU mmap + lazy -lzm on)" -f $Ngl)
$lines += ""
$lines += "## Artifacts"
$lines += ""
$lines += "| file | bytes | sha256 (first 16) |"
$lines += "|---|---|---|"
foreach ($f in @($diagPath, $goldenTxt, $goldenErr, $telBench, $telGen, $engramJson, $ioBenchJson, $ioGenJson,
                 (Join-Path $OutDir "bench-stdout.txt"), (Join-Path $OutDir "bench-stderr.txt"))) {
    if (Test-Path $f) {
        $h = (Get-FileHash $f -Algorithm SHA256).Hash.Substring(0, 16)
        $lines += ("| {0} | {1} | {2} |" -f (Split-Path $f -Leaf), (Get-Item $f).Length, $h)
    }
}
$lines += ""
$lines += "## Key numbers"
$lines += ""
if (Test-Path $diagPath) {
    $d = Get-Content $diagPath -Raw | ConvertFrom-Json
    $lines += ("- diag top-5: " + (($d.topk | Select-Object -First 5 | ForEach-Object { "$($_.id):$([math]::Round($_.score,4))" }) -join ", "))
    $lines += ("- diag EOS: rank={0} score={1}; nan={2} inf={3}" -f $d.eos_rank, $d.eos_score, $d.has_nan, $d.has_inf)
    $lines += ("- diag input_tokens: {0} ids (first 8: {1})" -f $d.input_tokens.Count, (($d.input_tokens | Select-Object -First 8) -join ","))
}
if (Test-Path $goldenTxt) {
    $txt = Get-Content $goldenTxt -Raw
    $head = $txt.Substring(0, [Math]::Min(240, $txt.Length)) -replace "`r`n", " " -replace "`n", " "
    $lines += ("- golden greedy head: " + $head)
}
if (Test-Path $engramJson) {
    $e = Get-Content $engramJson -Raw | ConvertFrom-Json
    $lines += ("- engram floor ({0} tokens): {1:N2} MiB unique 4K pages; {2:N0} B/token page-granularity; row bytes {3} B/token; reuse {4:P2}" -f `
        $e.n_tokens, ($e.access.floor_bytes_page_granularity / 1MB), $e.access.floor_bytes_per_token, `
        $e.geometry.row_bytes_per_token, $e.access.page_reuse_fraction)
}
foreach ($p in @(@($ioBenchJson, "bench"), @($ioGenJson, "gen"))) {
    if (Test-Path $p[0]) {
        $s = Get-Content $p[0] -Raw | ConvertFrom-Json
        foreach ($ph in $s.io_phases) {
            $lines += ("- io[{0}] phase={1} n_tokens={2} read_bytes={3} page_faults={4} dur_ns={5}" -f `
                $p[1], $ph.phase, $ph.n_tokens, $ph.read_bytes, $ph.page_faults, $ph.duration_ns)
        }
    }
}
$lines += ""
$lines += "## N1 replay contract"
$lines += ""
$lines += "1. beast-native replays diag-bench.json input_tokens (positions 0..N-1, single batch) -> compare top-k/EOS/NaN-Inf via `beast-check telemetry` declared tolerances (score_delta_max 1e-2, topk_overlap_min 0.9)."
$lines += "2. beast-native renders + runs the golden prompt (same flags: --temp 0 --seed $Seed --ignore-eos -no-cnv) -> 32-token greedy text must match golden-completion.txt."
$lines += "3. Engram tier design inputs: engram-access.json (exact rows/offsets/pages) + io-summary-*.json (empirical fault/byte rates)."
$lines += ""
$lines += "STOP: owner reviews artifacts + engram floor numbers, then approves N1 (docs/milestones/NATIVE-ROADMAP.md)."
Set-Content -Path $sumPath -Value ($lines -join "`r`n") -Encoding UTF8
Write-Host ""
Write-Host "wrote $sumPath"

if ($fail -eq 0) {
    Write-Host ""
    Write-Host "GATE-0 CAPTURE COMPLETE. Review $OutDir then STOP for owner approval of N1."
    exit 0
} else {
    Write-Host ""
    Write-Host "GATE-0 CAPTURE FINISHED WITH $fail FAILURE(S). See artifacts + logs above."
    exit 1
}
