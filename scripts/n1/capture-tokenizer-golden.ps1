# D9 ground-truth capture: frozen build-m5 llama-server /tokenize + /detokenize.
#
# ONE-TIME utility capture (owner-authorized, PLAN.md D9): loads the frozen
# oracle server (mmap+lazy, -ngl 0, ~1-2 GB resident, NO generation), queries
# the tokenizer endpoints on gate0-prompt.txt + edge cases, saves the responses
# as a committed hermetic test fixture, then STOPS the server.
#
# Output: crates/beast-native/tests/golden/tokenizer-golden.json
# Usage:  powershell -NoProfile -ExecutionPolicy Bypass -File capture-tokenizer-golden.ps1

[CmdletBinding()]
param(
    [string]$BeastEngine = "C:\Beast\beast-engine",
    [string]$BuildDir = "build-m5",
    [string]$ModelDir = "C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS",
    [string]$PromptFile = "C:\Beast\runtime\scripts\native\gate0-prompt.txt",
    [int]$Port = 8765,   # 50xxx is inside Windows Hyper-V excluded port ranges (W10013)
    [int]$ReadyTimeoutSec = 420
)

$ErrorActionPreference = "Stop"
$repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$server = Join-Path $BeastEngine (Join-Path $BuildDir "bin\Release\llama-server.exe")
$out = Join-Path $repo "crates\beast-native\tests\golden\tokenizer-golden.json"
$logs = Join-Path $repo "artifacts\native\n1"
New-Item -ItemType Directory -Force $logs | Out-Null
if (-not (Test-Path $server)) { Write-Host "STOP: missing $server"; exit 1 }

$shards = @(Get-ChildItem $ModelDir -Filter "*-of-*.gguf" | Sort-Object Name)
if ($shards.Count -lt 6) { Write-Host "STOP: shards incomplete"; exit 1 }
$firstShard = $shards[0].FullName

# prompt content EXACTLY as the -f handler sees it (whole file, one trailing
# '\n' popped - common/arg.cpp:1840-1851)
$promptRaw = [System.IO.File]::ReadAllText($PromptFile)
if ($promptRaw.EndsWith("`n")) { $promptRaw = $promptRaw.Substring(0, $promptRaw.Length - 1) }

$base = "http://127.0.0.1:$Port"
$proc = $null
try {
    Write-Host "start: $server -m <shard1> -ngl 0 -c 2048 -t 4 -lzm on --load-mode mmap"
    $proc = Start-Process -FilePath $server -ArgumentList @(
        "-m", $firstShard, "-ngl", "0", "-c", "2048", "-t", "4",
        "-lzm", "on", "--load-mode", "mmap",
        "--host", "127.0.0.1", "--port", "$Port",
        "--no-webui"
    ) -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $logs "llama-server.out.txt") `
        -RedirectStandardError (Join-Path $logs "llama-server.err.txt")
    $handle = $proc.Handle  # PS 5.1 ExitCode fix pattern

    # wait for readiness
    $ready = $false
    $deadline = (Get-Date).AddSeconds($ReadyTimeoutSec)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Milliseconds 2000
        try {
            $h = Invoke-RestMethod -Uri "$base/health" -TimeoutSec 5
            if ($h.status -eq "ok") { $ready = $true; break }
        } catch { }
        if ($proc.HasExited) { Write-Host "STOP: server exited early"; exit 1 }
    }
    if (-not $ready) { Write-Host "STOP: server not ready in $ReadyTimeoutSec s"; exit 1 }
    Write-Host "[PASS] server ready"

    # ---- special-token census (which ids are CONTROL/USER_DEFINED/UNKNOWN) ----
    # NOTE: PS 5.1 native argument passing strips embedded quotes from
    # multi-line -c strings (caught 2026-12-20: r"..." -> rC:\...). Use a
    # temp .py file instead.
    $pyTmp = Join-Path $logs "special_census.py"
    @'
import sys, json
sys.path.insert(0, r"C:\Beast\llama.cpp\gguf-py")
from gguf.gguf_reader import GGUFReader
r = GGUFReader(sys.argv[1])
toks = r.fields["tokenizer.ggml.tokens"].contents()
tt = r.fields["tokenizer.ggml.token_type"].contents() if "tokenizer.ggml.token_type" in r.fields else [1]*len(toks)
out = [{"id": i, "text": t, "type": int(tt[i])} for i, t in enumerate(toks) if int(tt[i]) in (2, 3, 4)]
print(json.dumps(out))
'@ | Set-Content -Path $pyTmp -Encoding ASCII
    $specials = & python $pyTmp $firstShard | ConvertFrom-Json
    Write-Host ("[PASS] special tokens: {0}" -f $specials.Count)

    # ---- tokenize cases (ASCII-safe SOURCE: non-ASCII strings are built from
    # codepoints at runtime - PS 5.1 reads BOM-less files as cp1252) ----
    $cjk = -join ([char]0x4E2D, [char]0x6587, [char]0x6D4B, [char]0x8BD5,   # CJK ideographs (U+4E00-9FA5 block)
                  [char]0x3042, [char]0x3044, [char]0x3046, [char]0x3048, [char]0x304A,  # hiragana a-i-u-e-o
                  [char]0x30A0, [char]0x30A2, [char]0x30A4, [char]0x30A6, [char]0x30A8, [char]0x30AA, [char]0x30FF,  # katakana + edge
                  [char]0x65E5, [char]0x672C, [char]0x8A9E)                 # CJK ideographs (cont.)
    $wsCase = "a  b" + [char]9 + "c" + [char]10 + [char]10 + "d   e "      # tab + blank line
    $cases = [ordered]@{
        "gate0_prompt"     = $promptRaw
        "digits"           = "123456789 42 0.5 -7"
        "cjk"              = $cjk
        "whitespace"       = $wsCase
        "punctuation"     = "hello, world! foo-bar --baz 42% (x) [y] {z} `$1 * # @ ! ?"
        "mixed"            = "The 12 Fibonacci numbers: 0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89 - memoize!"
        "empty"            = ""
        "newline_only"     = "`n"
        "trailing_spaces"  = "abc   "
        "leading_newline"  = "`n`nabc"
    }
    # include up to 8 special-token texts (literal partition coverage)
    $specialTexts = @()
    foreach ($s in ($specials | Select-Object -First 8)) { $specialTexts += $s.text }
    if ($specialTexts.Count -gt 0) {
        $cases.Add("special_text", ($specialTexts -join " ") + " mid " + $specialTexts[0] + " end")
    }

    $tokResults = [ordered]@{}
    foreach ($k in $cases.Keys) {
        $body = @{ content = $cases[$k] } | ConvertTo-Json -Depth 3 -Compress
        $r = Invoke-RestMethod -Uri "$base/tokenize" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 60
        $tokResults[$k] = $r.tokens
        Write-Host ("  tokenize[{0}] -> {1} tokens" -f $k, $r.tokens.Count)
    }

    # ---- detokenize cases ----
    $detokIds = @(
        $tokResults.gate0_prompt,
        @(0, 1, 2, 3, 65, 16, 10),
        @($specials | ForEach-Object { $_.id }),
        @(129279, 129278, 99091)
    )
    $detokResults = @{}
    $di = 0
    foreach ($ids in $detokIds) {
        $body = @{ tokens = @($ids) } | ConvertTo-Json -Depth 3 -Compress
        $r = Invoke-RestMethod -Uri "$base/detokenize" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 60
        $detokResults["case$di"] = $r.content
        $di++
    }
    Write-Host "[PASS] detokenize: $di cases"

    # ---- save fixture ----
    $fixture = [ordered]@{
        _comment = "D9 ground truth from frozen build-m5 llama-server (beast-m5 @ 9083e4348). Prompt content = gate0-prompt.txt minus one trailing newline (common/arg.cpp:1840-1851). detok_cases: 0=gate0 prompt ids, 1=fixed ids, 2=special ids, 3=high ids."
        server = "llama-server build-m5 9083e4348 -ngl 0 -c 2048 -lzm on"
        prompt_file = $PromptFile
        special_tokens = $specials
        tokenize = $tokResults
        tokenize_inputs = $cases
        detokenize = $detokResults
        detokenize_ids = $detokIds
    }
    $json = $fixture | ConvertTo-Json -Depth 8
    [System.IO.File]::WriteAllText($out, $json, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "[PASS] wrote $out ($(($json.Length / 1KB).ToString('N0')) KB)"
} finally {
    if ($proc -and -not $proc.HasExited) {
        Write-Host "stopping server (pid $($proc.Id))"
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 2
        if (-not $proc.HasExited) { Write-Host "[WARN] server still running - check manually" }
    }
}
Write-Host "DONE"
