# M3 increment 5 - protocol-level RPC loopback validation (4 scenarios).
#
# Drives the REAL ggml-rpc client transport against REAL ggml-rpc-server
# processes over loopback TCP, verifying worker-local tensor loading
# (RPC_CMD_LOAD_TENSOR) end to end:
#
#   S1  zero-wire HIT + byte-identical readback (sync set_tensor for t.a/t.c,
#       async set_tensor_async for t.b): hits=3, misses=0,
#       local_bytes_loaded=232, LOAD_TENSOR req=3, ZERO SET_TENSOR /
#       SET_TENSOR_HASH payload, tensor_upload_bytes=0.
#   S2  missing-tensor fallback: worker dir lacks manifest tensor t.b ->
#       worker status=1 miss -> client falls back to SET_TENSOR -> readback
#       byte-identical, misses>=1.
#   S3  wrong-hash corruption fallback: 1 byte of t.b flipped in the worker's
#       local GGUF (client holds clean bytes + valid manifest SHA-256) ->
#       worker SHA-256 check rejects -> SET_TENSOR fallback -> readback matches
#       the CLIENT's clean bytes (zero silent corruption), misses>=1.
#   S4  old-worker compat: server WITHOUT --model-dir -> HELLO omits
#       RPC_FEATURE_LOCAL_LOAD -> client never sends LOAD_TENSOR
#       (hits=0, misses=0), SET_TENSOR req=3, readback byte-identical.
#
# The manifest sidecars are produced by the REAL increment-4 tool
# (`beast-check manifest --model <tmp_gguf>`), and every scenario's emitted RPC
# telemetry is validated with `beast-check telemetry` (consistency_issues must
# be empty, including the M3 hits/bytes invariants).
#
# Fixtures: tests/test-beast-m3-loopback.cpp --emit-fixtures writes a minimal
# valid GGUF v3 (3 tensors: F32 64 B + Q4_0 72 B + F32-2d 96 B, alignment 32)
# plus the worker-dir variants (hit / missing / corrupt).
#
# Cleanup: temp dirs and spawned servers are removed even on failure (diagnostics
# are dumped inline first). -Keep preserves the tree for debugging.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File validate-loopback.ps1
#   powershell ... -Port 50080 -Keep

[CmdletBinding()]
param(
    [string]$BeastEngine = "C:\Beast\beast-engine",
    [string]$BuildDir = "build-beast-msvc",
    [string]$BeastCheckExe,
    [int]$Port = 50070,
    [switch]$Keep
)

$ErrorActionPreference = "Stop"
$script:fail = 0
function Check {
    param([string]$Name, [bool]$Cond, [string]$Detail = "")
    if ($Cond) { Write-Host "[PASS] $Name $Detail" }
    else { Write-Host "[FAIL] $Name $Detail"; $script:fail++ }
}

$server  = Join-Path $BeastEngine "$BuildDir\bin\Release\ggml-rpc-server.exe"
$harness = Join-Path $BeastEngine "$BuildDir\bin\Release\test-beast-m3-loopback.exe"
if (-not $BeastCheckExe) {
    $BeastCheckExe = @(
        "C:\Beast\runtime\target\release\beast-check.exe",
        "C:\Beast\runtime\target\debug\beast-check.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not (Test-Path $server))  { Write-Host "STOP: server missing: $server"; exit 1 }
if (-not (Test-Path $harness)) { Write-Host "STOP: harness missing: $harness (build target test-beast-m3-loopback)"; exit 1 }
if (-not $BeastCheckExe)       { Write-Host "STOP: beast-check.exe missing (cargo build -p beast-check)"; exit 1 }

$root = Join-Path $env:TEMP ("beast-m3-loopback-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
New-Item -ItemType Directory -Force $root | Out-Null

$script:serverProc = $null
function Stop-Server {
    if ($script:serverProc) {
        try { Stop-Process -Id $script:serverProc.Id -Force -ErrorAction SilentlyContinue } catch {}
        try { Wait-Process -Id $script:serverProc.Id -Timeout 5 -ErrorAction SilentlyContinue } catch {}
        $script:serverProc = $null
    }
}

function Wait-Port([int]$p) {
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 400
        try {
            $c = New-Object System.Net.Sockets.TcpClient
            $c.Connect("127.0.0.1", $p)
            $c.Close()
            return $true
        } catch { Start-Sleep -Milliseconds 100 }
    }
    return $false
}

function Get-Num([string]$text, [string]$key) {
    if (-not $text) { return -1 }
    $m = [regex]::Match($text, '"' + [regex]::Escape($key) + '":(-?\d+)')
    if ($m.Success) { return [long]$m.Groups[1].Value }
    return -1
}

try {
    # --- 1. synthetic fixtures (real harness binary) ---
    $fx = & $harness --emit-fixtures $root 2>&1
    Check "harness emit-fixtures exit 0" ($LASTEXITCODE -eq 0)
    $expected = @{}
    foreach ($l in $fx) {
        if ("$l" -match '^FIXTURE TENSOR (\S+) type=\d+ ne=[\d,]+ nbytes=(\d+)') {
            $expected[$Matches[1]] = [long]$Matches[2]
        }
    }
    Check "3 fixture tensors emitted (t.a/t.b/t.c)" ($expected.Count -eq 3)
    $total_bytes = [long]($expected.Values | Measure-Object -Sum).Sum
    Write-Host ("       fixtures: " + (($expected.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Key)=$($_.Value)B" }) -join " ") + " total=${total_bytes}B")

    # --- 2. manifest sidecars via the REAL increment-4 tool ---
    $man = & $BeastCheckExe manifest --model "$root\client\model.gguf" --out-prefix "$root\client\model" 2>&1
    Check "beast-check manifest exit 0" ($LASTEXITCODE -eq 0)
    $tsv_path  = "$root\client\model.beast-manifest.tsv"
    $json_path = "$root\client\model.beast-manifest.json"
    Check "tsv sidecar emitted" (Test-Path $tsv_path)
    Check "json sidecar emitted" (Test-Path $json_path)
    if (Test-Path $tsv_path) {
        $tsv_lines = @(Get-Content $tsv_path | Where-Object { $_.Trim() -ne "" })
        Check "tsv has 3 tensor lines" ($tsv_lines.Count -eq 3)
        $tsv_ok = $true
        foreach ($l in $tsv_lines) {
            $cols = $l.Split("`t")
            if ($cols.Count -ne 3) { $tsv_ok = $false; continue }
            if ($cols[0] -notmatch '^[0-9a-f]{64}$') { $tsv_ok = $false }
            $nb = [long]0
            if (-not [long]::TryParse($cols[1], [ref]$nb)) { $tsv_ok = $false; continue }
            if (-not $expected.ContainsKey($cols[2])) { $tsv_ok = $false; continue }
            if ($expected[$cols[2]] -ne $nb) { $tsv_ok = $false }
        }
        Check "tsv format exact (64-lc-hex TAB nbytes TAB name) + nbytes match fixtures" $tsv_ok
    }
    if (Test-Path $json_path) {
        $j = Get-Content $json_path -Raw | ConvertFrom-Json
        Check "json tensor_count=3 total_tensor_bytes=$total_bytes" ($j.tensor_count -eq 3 -and $j.total_tensor_bytes -eq $total_bytes)
    }

    # --- 3. the 4 loopback scenarios ---
    $tb = $expected["t.b"]
    $scenarios = @(
        @{ N = 1; Label = "S1 zero-wire hit + byte-identical";       Dir = "worker_hit";     Hits = 3; Misses = 0; Bytes = $total_bytes;        LoadReq = 3; SetReq = 0;  SetReqMin = -1; SetHashReq = 0 },
        @{ N = 2; Label = "S2 missing-tensor fallback";              Dir = "worker_missing"; Hits = 2; Misses = 1; Bytes = ($total_bytes - $tb); LoadReq = 3; SetReq = -1; SetReqMin = 1;  SetHashReq = 0 },
        @{ N = 3; Label = "S3 wrong-hash corruption fallback";       Dir = "worker_corrupt"; Hits = 2; Misses = 1; Bytes = ($total_bytes - $tb); LoadReq = 3; SetReq = -1; SetReqMin = 1;  SetHashReq = 0 },
        @{ N = 4; Label = "S4 old-worker compat (no --model-dir)";   Dir = $null;            Hits = 0; Misses = 0; Bytes = 0;                   LoadReq = 0; SetReq = 3;  SetReqMin = -1; SetHashReq = 0 }
    )

    foreach ($s in $scenarios) {
        $n = $s.N
        $p = $Port + $n - 1
        Write-Host "--- $($s.Label) (port $p) ---"
        $svrOut = "$root\s$n-server.out.txt"
        $svrErr = "$root\s$n-server.err.txt"
        $serverArgs = @("--host", "127.0.0.1", "--port", "$p", "--device", "CPU")
        if ($s.Dir) { $serverArgs += @("--model-dir", (Join-Path $root $s.Dir)) }
        $script:serverProc = Start-Process -FilePath $server -ArgumentList $serverArgs `
            -NoNewWindow -PassThru -RedirectStandardOutput $svrOut -RedirectStandardError $svrErr
        Check "S$n`: server listening" (Wait-Port $p)

        $env:LLAMA_BEAST_MANIFEST  = $tsv_path
        $env:LLAMA_BEAST_TELEMETRY = "$root\tel-s$n"
        $cOut = "$root\s$n-client.out.txt"
        $cErr = "$root\s$n-client.err.txt"
        $cp = Start-Process -FilePath $harness -ArgumentList @("--client", "--host", "127.0.0.1", "--port", "$p") `
            -NoNewWindow -Wait -PassThru -RedirectStandardOutput $cOut -RedirectStandardError $cErr
        $cText = Get-Content $cOut -Raw -ErrorAction SilentlyContinue
        Check "S$n`: client readback 3/3 byte-identical (exit 0)" ($cp.ExitCode -eq 0 -and "$cText" -match "CLIENT RESULT: PASS 3/3")
        if ($cp.ExitCode -ne 0) {
            Write-Host "       client exit=$($cp.ExitCode); stdout:`n$cText"
            Write-Host "       stderr:`n$(Get-Content $cErr -Raw -ErrorAction SilentlyContinue)"
        }
        Stop-Server

        # telemetry reconciliation
        $rpcTel = "$root\tel-s$n.rpc.jsonl"
        Check "S$n`: rpc telemetry emitted" (Test-Path $rpcTel)
        if (Test-Path $rpcTel) {
            $allLines = @(Get-Content $rpcTel | Where-Object { $_.Trim() -ne "" })
            $sumLine = $allLines | Where-Object { $_ -match '"kind":"rpc_summary"' } | Select-Object -First 1
            $cmdLine = $allLines | Where-Object { $_ -match '"kind":"rpc_commands"' } | Select-Object -First 1
            Check "S$n`: rpc_summary present" ($null -ne $sumLine)

            $hits     = Get-Num $sumLine "load_tensor_hits"
            $misses   = Get-Num $sumLine "load_tensor_misses"
            $bytes    = Get-Num $sumLine "local_bytes_loaded"
            $upload   = Get-Num $sumLine "tensor_upload_bytes"
            Check "S$n`: load_tensor_hits == $($s.Hits)" ($hits -eq $s.Hits) ("hits=$hits")
            Check "S$n`: load_tensor_misses == $($s.Misses)" ($misses -eq $s.Misses) ("misses=$misses")
            Check "S$n`: local_bytes_loaded == $($s.Bytes)" ($bytes -eq $s.Bytes) ("bytes=$bytes")

            $loadReq = 0; if ($cmdLine -match '"cmd":"LOAD_TENSOR","req":(\d+)') { $loadReq = [long]$Matches[1] }
            $setReq = 0;  if ($cmdLine -match '"cmd":"SET_TENSOR","req":(\d+)') { $setReq = [long]$Matches[1] }
            $setHashReq = 0; if ($cmdLine -match '"cmd":"SET_TENSOR_HASH","req":(\d+)') { $setHashReq = [long]$Matches[1] }
            Check "S$n`: LOAD_TENSOR req == $($s.LoadReq)" ($loadReq -eq $s.LoadReq) ("load_req=$loadReq")
            if ($s.SetReq -ge 0) {
                Check "S$n`: SET_TENSOR req == $($s.SetReq)" ($setReq -eq $s.SetReq) ("set_req=$setReq")
            } else {
                Check "S$n`: SET_TENSOR req >= $($s.SetReqMin)" ($setReq -ge $s.SetReqMin) ("set_req=$setReq")
            }
            Check "S$n`: SET_TENSOR_HASH req == 0 (no hash cache)" ($setHashReq -eq 0) ("sethash_req=$setHashReq")
            if ($s.Hits -gt 0) {
                Check "S$n`: tensor_upload_bytes == 0 for hit tensors (zero-wire)" ($upload -eq 0 -or $s.SetReqMin -gt 0) ("upload=$upload")
            }
        }

        # beast-check validation of the emitted telemetry (M3 invariants incl.)
        $emptyTel = "$root\empty-s$n.jsonl"
        Set-Content -Path $emptyTel -Value "" -NoNewline
        $resJson = "$root\s$n-tel-result.json"
        & $BeastCheckExe telemetry --file $emptyTel --rpc-file $rpcTel --out $resJson *> $null
        $telRc = $LASTEXITCODE
        $ciCount = -1
        if (Test-Path $resJson) {
            $r = Get-Content $resJson -Raw | ConvertFrom-Json
            if ($null -ne $r.rpc.consistency_issues) { $ciCount = @($r.rpc.consistency_issues).Count }
            else { $ciCount = 0 }
        }
        Check "S$n`: beast-check telemetry consistency_issues == []" ($telRc -eq 0 -and $ciCount -eq 0) ("rc=$telRc issues=$ciCount")
    }
}
finally {
    Stop-Server
    Remove-Item Env:LLAMA_BEAST_MANIFEST -ErrorAction SilentlyContinue
    Remove-Item Env:LLAMA_BEAST_TELEMETRY -ErrorAction SilentlyContinue
    Remove-Item Env:LLAMA_BEAST_TELEMETRY_DETAIL -ErrorAction SilentlyContinue
    if ($script:fail -gt 0) {
        Write-Host "=== FAILURE DIAGNOSTICS ==="
        Get-ChildItem $root -Filter "*-server.err.txt" -ErrorAction SilentlyContinue | ForEach-Object {
            Write-Host "--- $($_.Name) (tail)"; Get-Content $_.FullName -ErrorAction SilentlyContinue | Select-Object -Last 12
        }
        Get-ChildItem $root -Filter "*-client.out.txt" -ErrorAction SilentlyContinue | ForEach-Object {
            Write-Host "--- $($_.Name)"; Get-Content $_.FullName -ErrorAction SilentlyContinue
        }
    }
    if ($Keep) {
        Write-Host "preserved: $root"
    } else {
        Remove-Item $root -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Write-Host ""
if ($script:fail -eq 0) {
    Write-Host "M3 RPC LOOPBACK: ALL PASS"
    exit 0
} else {
    Write-Host "M3 RPC LOOPBACK: FAILURES=$script:fail"
    exit $script:fail
}